"""Replay a call against a real VoiceSession and check what the agent did.

The caller's side is a script of steps played in real time. The recognizer, voice and model are scripted too, so a
test needs no API keys and no network:

    from yapkit.replay import Replay, Speech, Silence, WaitFor

    replay = Replay(replies=["Your order arrives tomorrow morning, between nine and eleven."])
    result = await replay.run([
        Speech(0.6, heard="where is my order"), Silence(1.0),   # a turn: the agent answers
        WaitFor("speaking"), Speech(0.5, heard="haan"),          # a listening word: the agent goes on
        Silence(3.0),
    ])
    assert result.happened("on_backchannel") and not result.happened("on_interrupted")

`Speech` is loud audio by default, which the scripted voice detector hears as speech. Pass real audio instead with
`Speech(pcm=..., heard=...)` and `Replay(vad=SileroVAD())` to replay a recorded call through the real models.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field

from .agent import Agent
from .config import SessionConfig
from .listening import WORD
from .pcm import RATE
from .session import VoiceSession
from .transports import QueueTransport

_FRAME = 512 * 2  # 32 ms of 16 kHz PCM16, one voice-detection window


@dataclass
class Speech:
    """The caller talks for `seconds` (or plays `pcm`); the recognizer returns `heard` for it."""

    seconds: float = 0.6
    heard: str = ""
    pcm: bytes | None = None


@dataclass
class Silence:
    seconds: float = 1.0


@dataclass
class WaitFor:
    """Wait until the session shows this state ("speaking", "thinking", "listening"), at most `timeout` seconds."""

    state: str = "speaking"
    timeout: float = 10.0


@dataclass
class Pause:
    """Wall-clock wait with no audio sent (a stalled stream)."""

    seconds: float = 0.5


class ScriptedVAD:
    """Any non-zero audio is speech."""

    def process_levels(self, pcm: bytes):
        loud = any(pcm)
        return [(0.95 if loud else 0.0, -20.0 if loud else -90.0)] * (len(pcm) // _FRAME)


class ScriptedSTT:
    """Returns the text of the Speech step being heard. `preview()` shows its words once audio has arrived."""

    def __init__(self) -> None:
        self.queue: list[str] = []
        self._current = ""
        self._audio = 0

    def expect(self, text: str) -> None:
        self.queue.append(text)

    async def connect(self) -> None:
        return None

    async def send(self, pcm: bytes) -> None:
        if pcm and any(pcm):
            if not self._current and self.queue:
                self._current = self.queue.pop(0)
            self._audio += len(pcm)

    def preview(self) -> str:
        # Words show up as the audio arrives: about three words a second.
        if not self._current:
            return ""
        words = self._current.split()
        shown = max(1, int(self._audio / (RATE * 2) * 3))
        return " ".join(words[:shown])

    async def finish(self) -> str:
        text, self._current, self._audio = self._current, "", 0
        return text

    async def close(self) -> None:
        return None


class ScriptedTTS:
    """A soft tone (loud enough not to count as silence), `seconds_per_word` long per word, in 40 ms frames."""

    def __init__(self, seconds_per_word: float = 0.3) -> None:
        self.seconds_per_word = seconds_per_word
        self.lines: list[str] = []

    async def synthesize(self, text: str):
        self.lines.append(text)
        words = max(1, len(WORD.findall(text)))
        frames = int(words * self.seconds_per_word / 0.04)
        frame = b"\x00\x02" * int(RATE * 0.04)
        for _ in range(frames):
            yield frame
            await asyncio.sleep(0)

    async def close(self) -> None:
        return None


class ScriptedLLM:
    """Each reply in order, streamed word by word. A reply may be a list of items: text, ("tool", call) or
    ("end_call", "")."""

    def __init__(self, replies) -> None:
        self.replies = list(replies)
        self.requests: list[list[dict]] = []

    async def stream(self, messages, tools=None):
        self.requests.append(list(messages))
        reply = self.replies.pop(0) if self.replies else "Okay."
        items = reply if isinstance(reply, list) else [reply]
        for item in items:
            if isinstance(item, str):
                for word in item.split(" "):
                    yield "text", word + " "
                    await asyncio.sleep(0.005)
            else:
                yield item


class _Recorder:
    def __init__(self) -> None:
        self.log: list[tuple[float, str, tuple]] = []
        self.started = time.monotonic()

    def __getattr__(self, name: str):
        if not name.startswith("on_"):
            raise AttributeError(name)

        def record(*args):
            self.log.append((round(time.monotonic() - self.started, 3), name, args))

        return record


class _Transport(QueueTransport):
    def __init__(self) -> None:
        super().__init__()
        self.states: list[str] = []
        self.played = 0
        self.hung_up = False

    async def send_pcm(self, pcm: bytes) -> None:
        self.played += len(pcm)

    async def clear(self) -> None:
        return None

    async def send_json(self, payload: dict) -> None:
        if payload.get("type") == "state":
            self.states.append(payload["state"])

    async def hangup(self) -> None:
        self.hung_up = True
        await self.inbox.put(None)


@dataclass
class ReplayResult:
    events: list[tuple[float, str, tuple]]
    transcript: list[dict]
    said: list[str]
    states: list[str]
    session: VoiceSession
    hung_up: bool = False
    turns: list[dict] = field(default_factory=list)

    def happened(self, name: str) -> bool:
        return any(event == name for _, event, _ in self.events)

    def count(self, name: str) -> int:
        return sum(event == name for _, event, _ in self.events)

    def args(self, name: str) -> list[tuple]:
        return [args for _, event, args in self.events if event == name]


class Replay:
    """A session with a scripted recognizer, voice and model. Pass `vad` (e.g. SileroVAD()) for real audio."""

    def __init__(self, replies=(), *, config: SessionConfig | None = None, agent: Agent | None = None,
                 vad=None, turn_detector=None, instructions: str = "You are a helpful assistant.",
                 seconds_per_word: float = 0.3) -> None:
        self.config = config or SessionConfig(
            greet_first=False, thinking_fillers=False, turn_detection="vad", hello_check=False,
            min_endpointing_delay=0.3, max_endpointing_delay=0.8, preemptive_generation=False, record=False,
        )
        self.llm = ScriptedLLM(replies)
        self.stt = ScriptedSTT()
        self.tts = ScriptedTTS(seconds_per_word)
        self.agent = agent
        self.vad = vad if vad is not None else ScriptedVAD()
        self.turn_detector = turn_detector
        self.instructions = instructions

    async def run(self, steps, *, tail: float = 0.5) -> ReplayResult:
        transport = _Transport()
        recorder = _Recorder()
        session = VoiceSession(
            transport=transport, stt=self.stt, tts=self.tts, llm=self.llm, config=self.config, agent=self.agent,
            events=recorder, instructions=self.instructions, vad=self.vad,
            turn_detector=self.turn_detector if self.turn_detector is not None else _NoTurnModel(),
            label="replay",
        )

        async def feed() -> None:
            await asyncio.sleep(0.2)
            for step in steps:
                if isinstance(step, Speech):
                    if step.heard:
                        self.stt.expect(step.heard)
                    pcm = step.pcm if step.pcm is not None else b"\x00\x30" * int(RATE * step.seconds)
                    await _play(transport, pcm)
                elif isinstance(step, Silence):
                    await _play(transport, b"\x00\x00" * int(RATE * step.seconds))
                elif isinstance(step, WaitFor):
                    deadline = time.monotonic() + step.timeout
                    while session.ui_state != step.state and time.monotonic() < deadline:
                        await _play(transport, b"\x00\x00" * (_FRAME // 2))
                elif isinstance(step, Pause):
                    await asyncio.sleep(step.seconds)
            await _play(transport, b"\x00\x00" * int(RATE * tail))
            await transport.inbox.put(None)

        await asyncio.gather(session.run(), feed())
        return ReplayResult(
            events=recorder.log, transcript=list(session.state.transcript), said=list(self.tts.lines),
            states=transport.states, session=session, hung_up=transport.hung_up, turns=list(session.state.turns),
        )


class _NoTurnModel:
    """Replays without Smart Turn decide by silence (the "vad" turn detection) unless a model is passed."""

    async def predict(self, pcm: bytes) -> float:
        return 1.0


async def _play(transport: _Transport, pcm: bytes) -> None:
    """Send caller audio at the speed it was spoken."""
    started = time.monotonic()
    for index, start in enumerate(range(0, len(pcm), _FRAME)):
        await transport.inbox.put(pcm[start:start + _FRAME])
        ahead = started + (index + 1) * 0.032 - time.monotonic()
        if ahead > 0:
            await asyncio.sleep(ahead)
