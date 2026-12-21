"""One voice conversation: voice detection, speech recognition, end of turn, the model's reply, the voice,
interruptions, fillers and call control.

    session = VoiceSession(transport=t, stt=stt, tts=tts, llm=llm, config=SessionConfig(language="hi"),
                           instructions="You are Asha, a receptionist at ...")
    await session.run()

The session listens to 16 kHz PCM16 from the transport. It pauses the agent the moment the caller talks over it,
then either stops the reply (real words), carries on (a listening "haan", or noise), and decides when the caller has
finished with Smart Turn plus the words just heard. Replies stream from the model sentence by sentence into the voice.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import random
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime

from . import context_budget
from .agent import Agent, Turn
from .clip_cache import NoClipCache
from .config import SessionConfig
from .events import TurnMetrics, emit, emit_soon
from .fillers import (
    CUT_OFF_MARK, GOODBYE_PROMPT, HELLO_LINE, HOLD_INSTRUCTION, LANGUAGE_LOCK_NOTE, LANGUAGE_NOTE, REPLY_FAILED_LINE,
    SILENT_GOODBYE_LINE, closing_line, detect_language, drop_reflex_thanks, drop_repeat_ji, fillers_for,
    is_agent_farewell, is_bare_ack, is_goodbye_ack, is_hold_request, is_lead_in, language_request, listening_phrases,
    is_stock_english, reaction, reaction_phrases, wait_phrases,
)
from .listening import asks, endpoint_delay, is_backchannel, same_words, turn_hint, word_count
from .mixer import OutputMixer
from .pcm import RATE, trailing_silence_s, trim_clip, trim_leading_silence
from .polish import Pronunciations, add_style_note, after_filler, vary_openers
from .romanized import to_devanagari
from .speech import END_CALL_TOOL, SpeechError, sentences
from .turn_detector import DONE_THRESHOLD, SmartTurn
from .vad import CallerFilter, SileroVAD

logger = logging.getLogger("yapkit.session")

_WINDOW_S = 512 / RATE
# Speech starts at this probability and only ends once it drops below the lower one.
_SPEECH_PROB = 0.5
_SPEECH_END_PROB = 0.35
# Higher bar while the agent is audible, so leftover speaker echo does not cut it off.
_BARGE_IN_PROB = 0.65
_MIN_TURN_SPEECH_S = 0.25
# Silence after which the transcript is finalized and the turn model is asked whether the caller is done.
_EOU_CHECK_S = 0.2
_PREROLL_BYTES = int(RATE * 0.6) * 2
_TURN_AUDIO_BYTES = RATE * 8 * 2
# Browser and phone buffers keep playing slightly after the last frame is due.
_PLAYBACK_TAIL_S = 0.15
# After the agent's goodbye, the caller gets this long to say bye back (or anything else) before the line drops.
_HANGUP_GRACE_S = 2.0
# When the caller has already said they're done ("बस इतना ही था", "bye"), both sides have closed once the agent's
# goodbye plays, so the line drops sooner. Speech during either wait holds the hang-up until we hear what it is.
_HANGUP_BOTH_DONE_S = 0.8
# A pause caused by noise (no words recognized) resumes the agent this long after the noise stops.
_FALSE_INTERRUPTION_S = 1.0
_MAX_PREEMPTIVE = 3
# Words heard in the live transcript that turn a pause into a real interruption.
_INTERRUPT_WORDS = 2
# A listening word this soon after the agent finished a question answers it, so the agent stops for it.
_ANSWER_WINDOW_S = 1.0
# ...and so does one said this close to the end of a question still playing.
_ANSWER_TAIL_S = 0.6
# Warned this long before max_call_minutes, so a request is finished or saved instead of cut off.
_WRAP_UP_S = 120
# At the limit, a reply already being spoken may finish (up to this long) before the goodbye.
_DEADLINE_GRACE_S = 25
# A person on the phone checks the line after a few seconds of silence, long before the agent's away check.
_HELLO_AFTER_S = 6.5
# Listening sounds: only after the caller has talked this long in the turn, this far into their pause, at most this
# often, and this loud next to the agent's speech.
_LISTEN_AFTER_SPEECH_S = 3.5
_LISTEN_INTO_PAUSE_S = 0.45
_LISTEN_EVERY_S = 6.0
_LISTEN_VOLUME = 0.6
# Tool calls one reply may make before it must answer.
TOOL_ROUNDS = 6
CLIP_FRAME = int(RATE * 0.04) * 2  # 40 ms of 16 kHz PCM16, the size the voice streams in
_STT_CODES = {"hi": "hi-IN", "mr": "mr-IN", "en": "en-IN"}


def clip_frames(pcm: bytes):
    for start in range(0, len(pcm), CLIP_FRAME):
        yield pcm[start:start + CLIP_FRAME]


def heard_text(parts: list[list], played: int, pushed: int) -> str:
    """The part of a reply the caller actually heard, from each sentence's audio byte range."""
    out = []
    for sentence, start, end in parts:
        end = pushed if end is None else end
        if played >= end:
            out.append(sentence)
            continue
        if played <= start:
            break
        words = sentence.split()
        keep = max(1, round(len(words) * (played - start) / max(1, end - start)))
        out.append(" ".join(words[:keep]))
        break
    return " ".join(out).strip()


async def _sleep_until(deadline: float) -> None:
    delay = deadline - time.monotonic()
    if delay > 0:
        await asyncio.sleep(delay)


async def _guarded(coro) -> None:
    try:
        await coro
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.exception("reply task failed")


def _local_now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


@dataclass(kw_only=True)
class SessionState:
    """What happened on the call. Subclass it to keep your own fields on the same object."""

    end_reason: str = ""
    status: str = "completed"
    error: str = ""
    transcript: list[dict] = field(default_factory=list)
    turns: list[dict] = field(default_factory=list)
    away_count: int = 0
    hangup_after: bool = False
    wrap_up_warned: bool = False
    # The call moved to a person: the session stops answering, and doesn't hang up the line.
    transferred: bool = False
    transferred_at: float = 0.0
    # Until this time silence is expected (the caller is reading a code); the away check sends quiet_nudge instead.
    quiet_until: float = 0.0
    quiet_nudge: str = ""


class _Fillers:
    """Sounds before an answer, "one moment" lines and listening words by language, from yapkit.fillers."""

    def thinking(self, language: str) -> list[str]:
        return fillers_for(language)["thinking"]

    def reactions(self, language: str) -> dict[str, list[str]]:
        """By the kind of turn they answer: "thinking" ("हम्म"), "noted" ("जी"), "sorry" ("ओह")."""
        return reaction_phrases(language)

    def waiting(self, language: str) -> list[str]:
        return wait_phrases(language)

    def listening(self, language: str) -> list[str]:
        return listening_phrases(language)


class _ReplyLLM:
    """Wraps a model that only returns whole replies (`async reply(messages) -> str`)."""

    def __init__(self, llm) -> None:
        self.llm = llm

    async def stream(self, messages, tools=None):
        yield "text", await self.llm.reply(messages)


class VoiceSession:
    """One call. See the module docstring; every argument but transport, stt, tts and llm is optional.

    llm: an object with `stream(messages, tools=None)`, an async iterator of ("text", chunk), ("tool", call),
        ("end_call", "") and ("usage", dict) items (a bare string counts as text). Optional `warm(messages, tools=None)`
        is called once at the start to open the connection and fill the prompt cache. An object with only
        `async reply(messages) -> str` works too, without streaming.
    agent: what the agent may do (tools and notes); see yapkit.agent.
    events: see yapkit.events.
    messages / instructions: the history to start from, or just the system prompt.
    vad, turn_detector, mixer_factory: replace the built-in Silero VAD, Smart Turn and output mixer.
    clip_cache + voice_key: keep fixed lines (greeting, fillers, hello check) on disk, keyed by voice_key.
    side_tts: a function returning a second voice client, used to make filler clips off the call's connection.
    fillers: an object with thinking(language) and waiting(language) phrase lists.
    """

    def __init__(
        self, *, transport, stt, tts, llm, config: SessionConfig | None = None, agent: Agent | None = None,
        events=None, instructions: str = "", messages: list[dict] | None = None, state: SessionState | None = None,
        vad=None, turn_detector=None, mixer_factory=None, clip_cache=None, voice_key=None, side_tts=None,
        fillers=None, now=None, label: str = "",
    ) -> None:
        self.transport = transport
        self.stt = stt
        self.tts = tts
        self.llm = llm if hasattr(llm, "stream") else _ReplyLLM(llm)
        self.config = config or SessionConfig()
        self.agent = agent or Agent()
        self.events = events
        if messages is None:
            messages = [{"role": "system", "content": instructions}] if instructions else []
        self.messages: list[dict] = messages
        if self.config.spoken_style:
            add_style_note(self.messages, self.config.follow_languages if self.config.multilingual
                           else (self.config.language,))
        self.pronounce = Pronunciations(self.config.pronunciations)
        self.state = state or SessionState()
        self.label = label or "session"
        self.now = now or _local_now
        self.clip_cache = clip_cache or NoClipCache()
        self.voice_key = voice_key
        self.side_tts = side_tts
        self.fillers = fillers or _Fillers()
        self.vad = vad if vad is not None else SileroVAD()
        self.caller = CallerFilter(enabled=self.config.noise_filter)
        self.silence_only = self.config.turn_detection == "vad"
        if turn_detector is not None:
            self.smart = turn_detector
        else:
            self.smart = None if self.silence_only else SmartTurn.shared()

        self.user_audio = bytearray()
        self.agent_audio = bytearray()
        self._agent_clock = 0  # samples of user audio when the latest agent sample was written
        self.cancel = asyncio.Event()
        self.ui_state = ""
        self.reply_task: asyncio.Task | None = None
        self.user_turns = 0
        self._last_filler_turn = -10
        self._last_filler_kind = ""
        # By language, then by reaction kind ("thinking", "noted", "sorry"), so an English caller doesn't hear "जी".
        self._filler_clips: dict[str, dict[str, list[bytes]]] = {}
        self._wait_clips: dict[str, list[bytes]] = {}  # "one moment, let me check", played while a tool runs
        self._listen_clips: dict[str, list[tuple[str, bytes]]] = {}  # soft "हाँ" in the caller's pauses
        self._last_pick: dict[str, int] = {}  # the clip each kind played last, so none plays twice in a row
        self._listen_task: asyncio.Task | None = None
        self._last_listen_at = 0.0
        self.caller_lang = ""
        self.locked_lang = ""  # a language they asked for; detection from later sentences doesn't override it
        self._side_tasks: set[asyncio.Task] = set()
        # Set for goodbyes that must play out in full; caller audio is ignored meanwhile.
        self.uninterruptible = False
        # (transcript entry, message, sentence byte ranges) of the latest logged reply, to trim it if it gets cut off.
        self._last_recorded: tuple[dict, dict, list] | None = None
        # Sentence byte ranges of what the agent is saying now, to tell whether a "हाँ" over it answers a question.
        self._speaking_parts: list[list] = []
        # The agent's latest reply was a goodbye (even one the caller talked over), and how long to wait to hang up.
        self.goodbye_said = False
        self._hangup_grace = _HANGUP_GRACE_S
        self.deadline = time.monotonic() + float(self.config.max_call_minutes) * 60

        mixer_factory = mixer_factory or OutputMixer
        self.mixer = mixer_factory(
            transport.send_pcm,
            self._record_agent,
            flush=transport.clear,
            ambience=self.config.ambience,
            ambience_volume=float(self.config.ambience_volume),
            typing=bool(self.config.typing_sounds),
        )

        # Turn state
        self.in_speech = False
        self._voiced = False
        self._speech_s = 0.0
        self._silence_s = 0.0
        self._interrupt_s = 0.0
        self.quiet_s = 0.0
        self._preroll = bytearray()
        self._turn_audio = bytearray()
        self._turn_text: list[str] = []
        # (VAD probability, dBFS) per 32 ms window of the open turn, to tell the caller from background voices.
        self._turn_windows: list[tuple[float, float]] = []
        self._recent_windows: deque[tuple[float, float]] = deque(maxlen=int(_PREROLL_BYTES / 2 / 512) + 1)
        self._turn_id = 0
        self._check_started = False
        self._stt_done_at = 0.0
        self._segment_task: asyncio.Task | None = None
        self._eou_task: asyncio.Task | None = None
        self._pre_task: asyncio.Task | None = None
        self._pre_gate: asyncio.Event | None = None
        self._pre_text = ""
        self._pre_history = 0
        self._pre_metrics: TurnMetrics | None = None
        self._pre_attempts = 0
        self._hangup_at: float | None = None
        self._hello_turn = -1  # the caller turn after which the line was last checked with "हैलो?"
        # The caller asked the agent to wait ("एक मिनट रुकिए"): silence is expected until they speak again.
        self._holding = False
        self._server_windows: list[tuple[float, float]] = []
        self._endpointing_reported: tuple | None = None
        min_short = float(self.config.min_endpointing_delay)
        self._min_short = min_short
        self._long_pause = max(min_short, float(self.config.max_endpointing_delay))
        self._short_pause = min_short  # learns the caller's own pauses, never below the configured value
        self._min_interrupt = float(self.config.min_interruption_duration)

    # ---------------------------------------------------------------- small helpers

    @property
    def cancelled(self) -> bool:
        return self.cancel.is_set()

    @property
    def language(self) -> str:
        """The language the caller is using now (the agent's own until they speak)."""
        return self.caller_lang or self.config.language

    def tool_specs(self) -> list[dict]:
        """Every tool this call offers, in one fixed order: the warm-up must send exactly the same list as the
        replies, or the provider's prompt cache misses on the caller's first question."""
        specs = [END_CALL_TOOL] if self.config.allow_end_call else []
        specs.extend(self.agent.tools(self) or [])
        return specs

    async def _progress(self) -> None:
        await emit(self.events, "on_progress")

    async def _transcript(self, entry: dict) -> None:
        self.state.transcript.append(entry)
        await emit(self.events, "on_transcript", entry)

    def _record_agent(self, pcm: bytes) -> None:
        if not self.config.record:
            return
        user_samples = len(self.user_audio) // 2
        if user_samples > self._agent_clock:
            self.agent_audio.extend(b"\x00\x00" * (user_samples - self._agent_clock))
            self._agent_clock = user_samples
        self.agent_audio.extend(pcm)
        self._agent_clock += len(pcm) // 2

    async def set_ui(self, value: str) -> None:
        if self.mixer.paused and value in ("thinking", "speaking"):
            return  # the caller is talking over the agent; state catches up on resume
        self.mixer.thinking = value == "thinking"
        if value != self.ui_state:
            self.ui_state = value
            await self.transport.send_json({"type": "state", "state": value})

    def reply_running(self) -> bool:
        return self.reply_task is not None and not self.reply_task.done()

    def audible(self) -> bool:
        return self.mixer.speech_audible(_PLAYBACK_TAIL_S)

    def busy(self) -> bool:
        """The agent is writing or saying something (or holding audio while the caller talks over it)."""
        return self.reply_running() or self.audible() or (self.mixer.paused and self.mixer.has_pending_speech)

    async def drain(self) -> None:
        """Wait until everything queued has played."""
        while not self.mixer.paused and (self.mixer.has_pending_speech or self.audible()):
            await asyncio.sleep(0.05)

    async def play(self, pcm: bytes) -> None:
        if self.cancel.is_set() or not pcm:
            return
        self.mixer.push(pcm)

    def voice_text(self, text: str) -> str:
        """What the voice reads for a line: roman Hindi or Marathi in Devanagari ("Haan bilkul" → "हाँ बिल्कुल"),
        then the pronunciations (the transcript keeps the original words, "Skitre" and not "स्किट्रे")."""
        return self.pronounce(to_devanagari(text, self.language))

    def pick(self, kind: str, clips: list):
        """A random clip, never the one this kind played last time."""
        if len(clips) == 1:
            return clips[0]
        last = self._last_pick.get(kind)
        index = random.choice([i for i in range(len(clips)) if i != last])
        self._last_pick[kind] = index
        return clips[index]

    def spawn(self, coro) -> None:
        task = asyncio.create_task(_guarded(coro))
        self._side_tasks.add(task)
        task.add_done_callback(self._side_tasks.discard)

    def last_agent_line(self) -> str:
        for message in reversed(self.messages):
            if message.get("role") == "assistant" and message.get("content"):
                return str(message["content"])
        return ""

    # ---------------------------------------------------------------- pausing and stopping the agent

    async def pause_agent(self) -> None:
        """The caller started talking over the agent: hold its audio until we know whether they meant it."""
        await self.mixer.pause()
        await self.set_ui("listening")
        await emit(self.events, "on_barge_in")

    async def resume_agent(self) -> None:
        if not self.mixer.paused:
            return
        self.mixer.resume()
        if self.mixer.has_pending_speech:
            await self.set_ui("speaking")
        elif self.reply_running():
            await self.set_ui("thinking")

    async def stop_agent(self) -> None:
        """Real interruption: drop the agent's unplayed audio and abandon the reply in progress."""
        was_heard = self.audible() or self.mixer.paused
        self.cancel.set()
        await self.mixer.clear()
        self.mixer.resume()
        task = self.reply_task
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        self.reply_task = None
        last = self.state.transcript[-1] if self.state.transcript else None
        if was_heard and last and last["role"] == "assistant":
            recorded = self._last_recorded if self._last_recorded and self._last_recorded[0] is last else None
            if recorded is not None:
                # The voice usually runs ahead of playback, so the reply may be logged in full while the caller has
                # only heard part of it.
                _, message, parts = recorded
                heard = heard_text(parts, self.mixer.played_position, self.mixer.pushed_bytes)
                if heard != last["text"]:
                    if heard:
                        last["text"] = heard
                        message["content"] = heard + CUT_OFF_MARK
                    else:
                        self.state.transcript.pop()
                        for i in range(len(self.messages) - 1, -1, -1):
                            if self.messages[i] is message:
                                del self.messages[i]
                                break
            last["interrupted"] = True
            await emit(self.events, "on_interrupted", last.get("text", "") if self.state.transcript else "")
            await self._progress()
        await self.set_ui("listening")

    # ---------------------------------------------------------------- fixed lines and fillers

    async def speak_text(self, text: str, parts: list[list] | None = None, *, cache: bool = False) -> None:
        """Speak a fixed line. With `cache`, the audio is kept on disk, so the next call plays it with no voice
        synthesis at all (the greeting starts the moment the call connects)."""
        self.cancel.clear()
        await self.set_ui("speaking")
        part = [text, self.mixer.pushed_bytes, None]
        parts = [] if parts is None else parts
        parts.append(part)
        self._speaking_parts = parts
        clip_key = self.clip_cache.key(self.voice_key, text) if cache else ""
        saved = await asyncio.to_thread(self.clip_cache.load, clip_key) if clip_key else None
        heard = bytearray()
        try:
            if saved:
                for frame in clip_frames(saved):
                    if self.cancel.is_set():
                        break
                    await self.play(frame)
                return
            async for frame in self.tts.synthesize(self.voice_text(text)):
                if self.cancel.is_set():
                    break
                heard += frame
                await self.play(frame)
            else:
                if clip_key and heard:
                    self.spawn(asyncio.to_thread(self.clip_cache.save, clip_key, bytes(heard)))
        finally:
            part[2] = self.mixer.pushed_bytes

    async def prepare_fillers(self, language: str = "") -> None:
        """Sounds before an answer ("हम्म", "जी", "ओह") for this voice: from the disk cache, or made once on a separate
        voice connection. Making them on the call's own connection held it for the first seconds of every call."""
        language = language or self.config.language
        if not (self.config.thinking_fillers or self.config.listening_sounds) or language in self._filler_clips:
            return
        reactions = self._filler_clips.setdefault(language, {})  # also marks this language as prepared
        kinds = []
        if self.config.thinking_fillers:
            by_kind = getattr(self.fillers, "reactions", None)
            phrases_by_kind = by_kind(language) if by_kind else {"thinking": self.fillers.thinking(language)}
            for kind, phrases in phrases_by_kind.items():
                kinds.append((phrases, reactions.setdefault(kind, [])))
            if self.agent.uses_wait_lines:
                kinds.append((self.fillers.waiting(language), self._wait_clips.setdefault(language, [])))
        if self.config.listening_sounds:
            listening = getattr(self.fillers, "listening", None)
            phrases = list(listening(language) if listening else [])
            kinds.append((phrases, self._listen_clips.setdefault(language, [])))
        missing = []
        for phrases, clips in kinds:
            labelled = clips is self._listen_clips.get(language)
            for phrase in phrases:
                saved = await asyncio.to_thread(self.clip_cache.load, self.clip_cache.key(self.voice_key, phrase))
                if saved:
                    saved = trim_clip(saved)
                    clips.append((phrase, saved) if labelled else saved)
                else:
                    missing.append((phrase, clips))
        if not missing:
            return
        side = self.side_tts() if self.side_tts is not None else self.tts
        try:
            for phrase, clips in missing:
                try:
                    clip = b""
                    async for frame in side.synthesize(phrase):
                        clip += frame
                except Exception:
                    logger.warning("could not pre-synthesize filler %r", phrase, exc_info=True)
                    continue
                if clip:
                    clip = trim_clip(clip)
                    clips.append((phrase, clip) if clips is self._listen_clips.get(language) else clip)
                    await asyncio.to_thread(self.clip_cache.save, self.clip_cache.key(self.voice_key, phrase), clip)
        finally:
            if side is not self.tts:
                await emit(self.events, "on_tts_used", side)
                if hasattr(side, "close"):
                    with contextlib.suppress(Exception):
                        await side.close()

    def follow_language(self, text: str) -> None:
        """The caller spoke a full line in Hindi, Marathi or English: switch everything to it from now on. A
        language they asked for ("मराठीत बोला") stays until they ask for another one."""
        multilingual = self.config.multilingual
        asked = language_request(text) if multilingual else None
        if asked:
            self.locked_lang = asked
        # "Kal delivery ho jayegi na?" is Hindi; detection reads it better in Devanagari.
        heard = self.locked_lang or (
            detect_language(to_devanagari(text, self.language), min_words=2) if multilingual else None)
        if not heard or heard == self.caller_lang:
            return
        if heard == "en" and not self.locked_lang and self.language in ("hi", "mr") and is_stock_english(text):
            # "Thank you so much", "okay sorry": Hindi and Marathi callers say these all the time. Switching the call
            # to English for one of them turned the "हम्म" and "जी" into "Hmm" and "Okay".
            return
        self.caller_lang = heard
        code = _STT_CODES[heard]
        if (self.config.stt_language or "") not in ("", "unknown", "auto") and hasattr(self.stt, "request_language"):
            self.stt.request_language(code)
        if hasattr(self.tts, "prefer"):
            self.tts.prefer(code)
            if hasattr(self.tts, "connect"):
                self.spawn(self.tts.connect(code))  # open the voice socket for this language before the reply
        self.spawn(self.prepare_fillers(heard))

    # ---------------------------------------------------------------- transcript

    async def record_reply(self, spoken: str, interrupted: bool, metrics: TurnMetrics | None) -> None:
        if not spoken:
            return
        self.messages.append({"role": "assistant", "content": spoken + (CUT_OFF_MARK if interrupted else "")})
        entry = {"role": "assistant", "text": spoken, "at": self.now(), "interrupted": interrupted}
        if metrics and metrics.speech_ended_at:
            turn = metrics.as_dict()
            self.state.turns.append(turn)
            entry["metrics"] = turn
            await emit(self.events, "on_turn_metrics", turn)
        await self._transcript(entry)
        await self.transport.send_json({
            "type": "transcript", "id": f"a{len(self.state.transcript)}",
            "role": "assistant", "text": spoken, "final": True,
        })
        await self._progress()

    async def log_caller(self, text: str) -> None:
        # Recognition sometimes writes Hindi in English letters ("Boliye kya?"); the model answers in the script it
        # sees, so the history gets the Devanagari.
        text = to_devanagari(text, self.language)
        self.messages.append({"role": "user", "content": text})
        await self._transcript({"role": "user", "text": text, "at": self.now(), "interrupted": False})
        await self.transport.send_json({
            "type": "transcript", "id": f"u{len(self.state.transcript)}", "role": "user", "text": text, "final": True,
        })
        await self._progress()

    async def add_line(self, text: str, *, cache: bool = False, ui_id: str = "") -> None:
        """Put a fixed agent line in the history and say it (the greeting, a hello check)."""
        message = {"role": "assistant", "content": text}
        entry = {"role": "assistant", "text": text, "at": self.now(), "interrupted": False}
        parts: list[list] = []
        self.messages.append(message)
        await self._transcript(entry)
        self._last_recorded = (entry, message, parts)
        await self.transport.send_json({
            "type": "transcript", "id": ui_id or f"a{len(self.state.transcript)}", "role": "assistant", "text": text,
            "final": True,
        })
        return parts

    # ---------------------------------------------------------------- one reply

    async def respond(self, user_text: str = "", **options) -> None:
        """Start a reply now (any reply in progress is dropped). Options as for reply()."""
        await self.schedule(self.reply(user_text, **options))

    async def reply(
        self,
        user_text: str,
        *,
        extra: str = "",
        instruction: str = "",
        metrics: TurnMetrics | None = None,
        gate: asyncio.Event | None = None,
        use_tools: bool = True,
        filler_ok: bool = True,
    ) -> None:
        """Generate and speak one reply. With `gate`, the model starts now but nothing is committed or spoken until
        the gate opens (preemptive generation). `extra` is a user-role nudge that isn't something the caller said."""
        config = self.config
        agent = self.agent
        turn = Turn(session=self, user_text=user_text, extra=extra, instruction=instruction)
        if user_text:
            await agent.before_reply(turn)
        convo = list(self.messages)
        if user_text:
            convo.append({"role": "user", "content": user_text})
        elif extra:
            convo.append({"role": "user", "content": extra})
        turn.convo = convo
        turn.caller_done = agent.caller_done(turn)
        if not turn.instruction:
            turn.instruction = agent.instruction(turn)
        holding = bool(user_text) and is_hold_request(user_text)
        if holding and not turn.instruction:
            turn.instruction = HOLD_INSTRUCTION
        if turn.instruction:
            convo.append({"role": "system", "content": turn.instruction})
        multilingual = config.multilingual
        asked_lang = (language_request(user_text) if user_text else None) if multilingual else None
        pinned = asked_lang or self.locked_lang
        if pinned:
            convo.append({"role": "system", "content": LANGUAGE_LOCK_NOTE[pinned]})
        else:
            reply_lang = ((detect_language(user_text, min_words=2) if user_text else None) or self.caller_lang) if multilingual else ""
            if reply_lang:
                convo.append({"role": "system", "content": LANGUAGE_NOTE[reply_lang]})
        for note in agent.turn_notes(turn) or []:
            if note:
                convo.append({"role": "system", "content": note})
        if not self.state.wrap_up_warned and time.monotonic() >= self.deadline - _WRAP_UP_S:
            self.state.wrap_up_warned = True
            convo.append({"role": "system", "content": config.wrap_up_note})
        caller_done = turn.caller_done

        committed = False
        spoken = ""
        parts: list[list] = []  # [sentence, first audio byte, end byte or None while playing]
        interrupted = False
        first_audio = False
        agen = None
        threshold = int(config.thinking_filler_ms) / 1000
        filler_watch: asyncio.Future | None = None
        waited = False  # "one moment, let me check" plays at most once per reply
        # Voices that can continue one take across sentences read the whole reply as one.
        voice_reply = self.tts.open_reply() if hasattr(self.tts, "open_reply") else None
        # Otherwise each sentence's leading silence is trimmed and sentences get a chosen pause between them.
        pause_s = max(0, int(config.sentence_pause_ms)) / 1000 if voice_reply is None else 0.0
        tail_s: float | None = None  # silence the previous sentence ended in; None before the first

        def heard_something() -> None:
            if metrics:
                metrics.heard_something()

        # The sound a person would make first depends on what they just heard: "जी" after a detail, "ओह" after a
        # problem, "हम्म" after a question, and nothing before answering a bare "हाँ" or a thank you.
        filler_kind = reaction(user_text, self.last_agent_line()) if user_text else ""
        filler_said = False
        voicing = False  # the first sentence has gone to the voice, so its audio is a moment away

        async def fill_silence() -> None:
            """Nothing has played this long after their turn: a short sound while the model is still writing, the way
            a person reacts before they answer. Timed from the commit, so it also covers the model's wait, not only
            the voice's. Never once the answer is on its way: then it would only push the answer back."""
            nonlocal filler_said
            await asyncio.sleep(threshold)
            clips = (self._filler_clips.get(self.language) or {}).get(filler_kind) or []
            if (first_audio or voicing or waited or not clips or self.cancel.is_set() or self.mixer.paused
                    or self.audible()):
                return
            # A "हम्म" before every answer sounds like a habit; a "जी" for each detail the caller gives does not.
            if (filler_kind == "thinking" and self._last_filler_kind == "thinking"
                    and self.user_turns - self._last_filler_turn < 2):
                return
            filler_said = True
            self._last_filler_turn = self.user_turns
            self._last_filler_kind = filler_kind
            heard_something()
            await self.play(self.pick(f"{filler_kind}:{self.language}", clips))
            await self.set_ui("speaking")
            # Keep the keyboard going behind the filler until the real answer arrives.
            self.mixer.thinking = True
            await emit(self.events, "on_filler", filler_kind, self.language)

        async def commit() -> None:
            nonlocal committed, filler_watch
            if committed:
                return
            if gate is not None:
                await gate.wait()
            committed = True
            self._speaking_parts = parts
            if user_text:
                self.follow_language(user_text)
                await self.log_caller(user_text)
            elif extra:
                self.messages.append({"role": "user", "content": extra})
            self.cancel.clear()
            await self.set_ui("thinking")
            if filler_ok and user_text and self.user_turns >= 1 and not holding:
                filler_watch = asyncio.ensure_future(fill_silence())

        commit_task = asyncio.ensure_future(commit())
        if gate is None:
            await commit_task

        hangup_requested = False
        found_tools: list[dict] = []

        def active_tools(with_tools: bool) -> list | None:
            return (self.tool_specs() or None) if with_tools else None

        async def token_stream(history: list[dict], with_tools: bool):
            nonlocal hangup_requested
            async for item in self.llm.stream(history, tools=active_tools(with_tools)):
                kind, chunk = ("text", item) if isinstance(item, str) else item
                if kind == "usage":
                    if isinstance(chunk, dict):
                        await emit(self.events, "on_llm_usage", chunk)
                    continue
                if kind == "end_call":
                    hangup_requested = True
                elif kind == "tool":
                    found_tools.append(chunk)
                    agent.on_tool_call(chunk, turn)
                elif chunk:
                    if metrics and not metrics.llm_first_at:
                        metrics.llm_first_at = time.monotonic()
                    yield chunk

        async def say(sentence: str) -> bool:
            """Speak one sentence. Returns False once the reply has been interrupted."""
            nonlocal spoken, agen, first_audio, tail_s, voicing
            if self.cancel.is_set():
                return False
            if filler_said and not voicing:
                sentence = after_filler(sentence)  # "जी।" played: don't open with "अच्छा," as well
            # Roman Hindi in Devanagari for the transcript and the history too: a model that sees its own replies in
            # English letters keeps writing them that way.
            sentence = to_devanagari(sentence, self.language)
            voicing = True
            if not sentence:
                return True
            spoken = f"{spoken} {sentence}".strip()
            await self.transport.send_json({
                "type": "transcript", "id": f"a{len(self.state.transcript)+1}",
                "role": "assistant", "text": spoken, "final": False,
            })
            text = self.voice_text(sentence)
            if voice_reply is not None:
                voice = self.tts.synthesize(text, reply=voice_reply)
            else:
                voice = self.tts.synthesize(text)
                if pause_s:
                    voice = trim_leading_silence(voice)
            agen = voice.__aiter__()
            try:
                frame = await agen.__anext__()
            except StopAsyncIteration:
                with contextlib.suppress(Exception):
                    await agen.aclose()
                agen = None
                return True
            if self.cancel.is_set():
                return False
            if not first_audio:
                first_audio = True
                if metrics and not metrics.tts_first_at:
                    metrics.tts_first_at = time.monotonic()
                heard_something()
                await self.set_ui("speaking")
            if pause_s and tail_s is not None:
                # A person pauses between sentences; a voice leaves whatever silence it happened to make.
                gap = random.uniform(0.8, 1.2) * pause_s - tail_s - self.mixer.silent_for()
                if gap > 0.02:
                    await self.play(b"\x00\x00" * int(RATE * gap))
            part = [sentence, self.mixer.pushed_bytes, None]
            parts.append(part)
            ending = bytearray(frame)
            await self.play(frame)
            async for frame in agen:
                if self.cancel.is_set():
                    return False
                ending += frame
                if len(ending) > RATE:  # the last half second is enough to measure the silence it ends on
                    del ending[: len(ending) - RATE]
                await self.play(frame)
            part[2] = self.mixer.pushed_bytes
            tail_s = trailing_silence_s(bytes(ending))
            agen = None
            return True

        turn._say = say
        goodbye_with_notes = False
        try:
            history = convo
            previous_line = self.last_agent_line()
            for round_i in range(TOOL_ROUNDS):
                found_tools.clear()
                spoken_stream = drop_reflex_thanks(sentences(token_stream(history, use_tools)))
                spoken_stream = vary_openers(drop_repeat_ji(spoken_stream, previous_line), previous_line)
                async for sentence in spoken_stream:
                    await commit_task
                    if not await say(sentence):
                        interrupted = True
                        break
                await commit_task
                if interrupted or self.cancel.is_set() or not found_tools or round_i == TOOL_ROUNDS - 1:
                    break
                calls = list(found_tools)
                # A spoken goodbye that also wrote down the result or a note still hangs up after it.
                goodbye_with_notes = hangup_requested and bool(spoken) and agent.bookkeeping_only(calls)
                hangup_requested = goodbye_with_notes
                preamble = None
                waits_now = self._wait_clips.get(self.language) or []
                if agent.slow_tools(calls) and not spoken and not waited and waits_now and not self.cancel.is_set():
                    # It went straight to the lookup without a word: say "one moment, let me check" so the line
                    # isn't silent while the tool answers and the reply is written. The keyboard keeps going after.
                    waited = True
                    self._last_filler_turn = self.user_turns
                    self._last_filler_kind = "wait"
                    heard_something()
                    await self.set_ui("speaking")
                    await self.play(self.pick(f"wait:{self.language}", waits_now))
                    self.mixer.thinking = True
                    await emit(self.events, "on_filler", "wait", self.language)
                turn.said_before_tools = spoken
                if spoken:
                    await self.record_reply(spoken, False, None)
                    spoken = ""
                    parts.clear()
                    if self.messages and self.messages[-1].get("role") == "assistant" and "tool_calls" not in self.messages[-1]:
                        preamble = self.messages.pop().get("content")
                self.messages.append({
                    "role": "assistant",
                    "content": preamble,
                    "tool_calls": [{
                        "id": call["id"],
                        "type": "function",
                        "function": {"name": call["name"], "arguments": json.dumps(call["arguments"])},
                    } for call in calls],
                })
                results = await agent.run_tools(calls, turn) or []
                if turn.interrupted:
                    interrupted = True
                if self.state.transferred:
                    break  # the caller is with a person now; nothing more to say
                if goodbye_with_notes:
                    await self._progress()
                    break
                if (preamble and not is_lead_in(preamble) and not is_bare_ack(preamble)
                        and agent.bookkeeping_only(calls)
                        and all(isinstance(r, dict) and bool(r.get("ok")) for r in results)):
                    # It already said its line and only wrote notes: no second model round, no extra wait.
                    await self._progress()
                    break
                if interrupted:
                    break
                history = list(self.messages)
            if (
                config.allow_end_call and not hangup_requested and not interrupted and not self.cancel.is_set()
                and is_agent_farewell(spoken)
            ):
                # The model said bye but forgot end_call; a goodbye with nothing asked still ends the call.
                logger.info("%s: agent said goodbye without end_call; hanging up after it", self.label)
                hangup_requested = True
            if hangup_requested and committed:
                self.goodbye_said = True  # also when the caller talks over it: a "bye" back still ends the call
            if hangup_requested and not interrupted and not self.cancel.is_set():
                if not spoken and not goodbye_with_notes:
                    # The model hung up without a word; say goodbye before the line drops. The agent writes its own,
                    # so it uses the closing line its instructions give; the fixed line is only for when that fails.
                    heard = next((m["content"] for m in reversed(convo) if m.get("role") == "user"), "")
                    closing = list(self.messages) + [{"role": "system", "content": GOODBYE_PROMPT}]
                    said_bye = False
                    try:
                        async for sentence in sentences(token_stream(closing, False)):
                            said_bye = True
                            if not await say(sentence):
                                interrupted = True
                                break
                    except SpeechError:
                        logger.warning("goodbye failed; using the fixed line", exc_info=True)
                    if not said_bye and not interrupted:
                        fixed = closing_line(self.language, str(heard or "")) or ""
                        if fixed:
                            interrupted = not await say(fixed)
                if not interrupted:
                    self.state.hangup_after = True
                    self._hangup_grace = _HANGUP_BOTH_DONE_S if caller_done else _HANGUP_GRACE_S
                    self.state.end_reason = self.state.end_reason or "agent_hangup"
        except SpeechError as exc:
            logger.warning("%s: reply failed: %s", self.label, exc)
            self.state.error = str(exc)[:2000]
            await emit(self.events, "on_error", exc)
            await self.transport.send_json({"type": "error", "message": str(exc)})
            # A half-finished tool round must not stay in the history, or every later turn fails the same way.
            context_budget.repair(self.messages)
            if committed and not spoken and not interrupted and not self.cancel.is_set():
                # Never leave the caller in silence: a short line asking them to say it again.
                line = REPLY_FAILED_LINE.get(self.language) or REPLY_FAILED_LINE["hi"]
                with contextlib.suppress(Exception):
                    if not await say(line):
                        interrupted = True
        except asyncio.CancelledError:
            interrupted = True
            raise
        finally:
            if not commit_task.done():
                commit_task.cancel()
            if filler_watch is not None and not filler_watch.done():
                filler_watch.cancel()
            with contextlib.suppress(Exception):
                await agent.after_reply(turn)
            if agen is not None:
                with contextlib.suppress(Exception):
                    await agen.aclose()
            if voice_reply is not None:
                with contextlib.suppress(Exception):
                    await self.tts.close_reply(voice_reply)
            if interrupted:
                spoken = heard_text(parts, self.mixer.played_position, self.mixer.pushed_bytes)
            try:
                if committed:
                    count = len(self.state.transcript)
                    await self.record_reply(spoken, interrupted, metrics)
                    if len(self.state.transcript) > count:
                        self._last_recorded = (self.state.transcript[-1], self.messages[-1], parts)
            except Exception:
                logger.warning("could not record the agent reply", exc_info=True)

    async def schedule(self, coro) -> None:
        old = self.reply_task
        if old and not old.done():
            old.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await old
        self.reply_task = asyncio.create_task(_guarded(coro))

    # ---------------------------------------------------------------- turn handling

    def _reset_turn(self) -> None:
        self.in_speech = self._voiced = False
        self._speech_s = self._silence_s = 0.0
        self._turn_text.clear()
        self._turn_audio.clear()
        self._turn_windows.clear()
        self._turn_id += 1
        self._check_started = False
        self._pre_attempts = 0

    def _cancel_eou(self) -> None:
        if self._eou_task is not None and not self._eou_task.done():
            self._eou_task.cancel()
        self._eou_task = None
        self._check_started = False
        self._stop_listening_sound()

    def _stop_listening_sound(self) -> None:
        if self._listen_task is not None and not self._listen_task.done():
            self._listen_task.cancel()
        self._listen_task = None
        self.mixer.stop_overlay()

    def _maybe_listening_sound(self, tid: int, end_at: float) -> None:
        """The caller has talked a while and paused mid-thought: a soft "हाँ" a little into the pause, the way a
        person on the phone shows they're following. Played on its own layer, so it is never a reply."""
        clips = self._listen_clips.get(self.language) or []
        if (not self.config.listening_sounds or not clips or self._speech_s < _LISTEN_AFTER_SPEECH_S
                or self.busy() or self.mixer.paused or self._holding or self.uninterruptible
                or time.monotonic() - self._last_listen_at < _LISTEN_EVERY_S):
            return

        async def play() -> None:
            await _sleep_until(end_at + _LISTEN_INTO_PAUSE_S)
            if tid != self._turn_id or self._voiced or self.busy():
                return
            phrase, clip = self.pick(f"listen:{self.language}", clips)
            self._last_listen_at = time.monotonic()
            self.mixer.overlay(clip, _LISTEN_VOLUME)
            await emit(self.events, "on_listening_sound", phrase, self.language)

        if self._listen_task is not None and not self._listen_task.done():
            self._listen_task.cancel()
        self._listen_task = asyncio.create_task(_guarded(play()))

    def _forget_preemptive(self) -> None:
        self._pre_task = self._pre_gate = self._pre_metrics = None
        self._pre_text = ""

    def _cancel_preemptive(self) -> None:
        if self._pre_task is not None and not self._pre_task.done():
            self._pre_task.cancel()
        self._forget_preemptive()

    def _learn_pause(self, pause: float) -> None:
        if not self.silence_only:
            self._short_pause = min(self._long_pause, max(self._min_short, 0.9 * self._short_pause + 0.1 * pause))

    async def _open_turn(self, initial_speech: float) -> None:
        self.in_speech = self._voiced = True
        self._speech_s = initial_speech
        self._silence_s = 0.0
        self.quiet_s = 0.0
        self._turn_audio[:] = self._preroll
        self._turn_windows[:] = self._recent_windows
        # Vad mode is already streaming every frame, including this preroll. Sending it again would duplicate it.
        if getattr(self.stt, "endpointing", "manual") != "vad":
            await self.stt.send(bytes(self._preroll))

    async def _discard_turn(self) -> None:
        """A cough or click, not a turn."""
        self._reset_turn()
        with contextlib.suppress(Exception):
            await self.stt.finish()
        await self.resume_agent()

    def _answers_agent(self) -> bool:
        """The sentence the caller just heard, or the end of the one playing under their words, asked them
        something: a "हाँ" now answers it instead of only showing they're listening."""
        played = self.mixer.played_position
        window = RATE * 2 * (_ANSWER_WINDOW_S + self._min_interrupt)
        for sentence, start, end in reversed(self._speaking_parts):
            if start >= played:
                continue
            end = self.mixer.pushed_bytes if end is None else end
            if end > played:
                if asks(sentence) and end - played <= RATE * 2 * _ANSWER_TAIL_S:
                    return True
                if played - start > window:
                    return False
                continue  # it has only just started: they may be answering the sentence before it
            return asks(sentence) and played - end <= window
        return False

    def is_listening(self, text: str) -> bool:
        """Only "हाँ", "हम्म", "अच्छा" while the agent talks: the caller is following along, so the agent goes on.
        Before their first turn a "हेलो?" counts too: the line just connected and the greeting should carry on."""
        return is_backchannel(text, greeting=self.user_turns == 0) and not self._answers_agent()

    async def _keep_talking(self, text: str) -> None:
        logger.info("%s: kept talking over %r", self.label, text)
        self._cancel_eou()
        self._reset_turn()
        await self.resume_agent()
        await emit(self.events, "on_backchannel", text)

    async def _finalize_segment(self, tid: int) -> None:
        try:
            text = (await self.stt.finish()).strip()
        except Exception:
            logger.warning("stt finalize failed", exc_info=True)
            text = ""
        self._stt_done_at = time.monotonic()
        if text and tid == self._turn_id:
            if self.mixer.paused and self.busy() and not self.caller.is_background(self._turn_windows):
                if self.is_listening(text):
                    await self._keep_talking(text)
                    return
                self._turn_text.append(text)
                logger.info("%s: caller cut in with %r", self.label, text)
                await self.stop_agent()  # real words from the caller, so the pause was a real interruption
                return
            self._turn_text.append(text)

    def _maybe_preempt(self, text: str, end_at: float, eou_prob: float | None = None) -> None:
        if not self.config.preemptive_generation or self.uninterruptible or self.audible() or self.reply_running():
            return
        if self._pre_task is not None and not self._pre_task.done() and same_words(self._pre_text, text):
            return
        if self._pre_attempts >= _MAX_PREEMPTIVE:
            return
        self._cancel_preemptive()
        self._pre_attempts += 1
        self._pre_gate = asyncio.Event()
        self._pre_text = text
        self._pre_history = len(self.messages)
        self._pre_metrics = TurnMetrics(speech_ended_at=end_at, stt_done_at=self._stt_done_at, eou_prob=eou_prob)
        self._pre_task = asyncio.create_task(_guarded(self.reply(text, metrics=self._pre_metrics, gate=self._pre_gate)))

    async def _commit_turn(self, text: str, end_at: float, eou_prob: float | None = None) -> None:
        self._eou_task = None  # from here on the commit must not be cancelled by new audio
        self._stop_listening_sound()
        self._reset_turn()
        if self.state.transferred:
            return  # they're with a person now; the agent has left the call
        self.user_turns += 1
        self.quiet_s = 0.0
        self.state.away_count = 0
        now = time.monotonic()
        await emit(self.events, "on_turn_end", text, eou_prob)
        self._holding = is_hold_request(text)
        if self._holding:
            await emit(self.events, "on_caller_hold", text)
        if self.busy() or self.mixer.paused:
            await self.stop_agent()
        if (self.state.hangup_after or self.goodbye_said) and is_goodbye_ack(text):
            # The agent said goodbye and the caller said bye back: both are done, so hang up now.
            self._cancel_preemptive()
            await self.log_caller(text)
            self.state.hangup_after = True
            self.state.end_reason = "agent_hangup"
            self._hangup_at = now
            return
        self.goodbye_said = False
        if self.state.hangup_after:
            # They answered the goodbye with something real; stay on the line and let the agent respond.
            self.state.hangup_after = False
            self._hangup_at = None
            if self.state.end_reason == "agent_hangup":
                self.state.end_reason = ""
        if (
            self._pre_task is not None and not self._pre_task.done() and self._pre_gate is not None
            and self._pre_metrics is not None and self._pre_history == len(self.messages)
            and same_words(self._pre_text, text)
        ):
            self._pre_metrics.committed_at = now
            self.reply_task = self._pre_task
            self._pre_gate.set()
            self._forget_preemptive()
            return
        self._cancel_preemptive()
        metrics = TurnMetrics(speech_ended_at=end_at, stt_done_at=self._stt_done_at, committed_at=now, eou_prob=eou_prob)
        await self.schedule(self.reply(text, metrics=metrics))

    async def _decide(self, tid: int, end_at: float, audio: bytes, windows: list[tuple[float, float]]) -> None:
        """End-of-turn decision, timed from when speech stopped."""
        seg = self._segment_task
        prob_task = asyncio.ensure_future(self.smart.predict(audio)) if self.smart is not None else None
        try:
            if seg is not None:
                await asyncio.shield(seg)
            text = " ".join(self._turn_text).strip()
            if text and self.caller.is_background(windows):
                # Someone talking near the caller, not the caller: drop it like a cough.
                logger.info("ignored background speech %r (%s)", text, self.caller.describe(windows))
                await emit(self.events, "on_background_speech", text)
                text = ""
            if not text:
                if prob_task is not None:
                    prob_task.cancel()
                await _sleep_until(end_at + _FALSE_INTERRUPTION_S)
                if tid == self._turn_id:
                    self._reset_turn()
                    if self.mixer.paused:
                        await emit(self.events, "on_false_interruption")
                    await self.resume_agent()
                return
            prob = None
            if self.silence_only:
                delay = self._short_pause
            elif prob_task is not None:
                try:
                    prob = await prob_task
                    done = prob >= DONE_THRESHOLD
                except Exception:
                    logger.warning("smart turn failed", exc_info=True)
                    done = endpoint_delay(text, self._short_pause, self._long_pause) <= self._short_pause
                # The audio model hears a falling "हाँ" as unfinished and a verb-final "...और" as finished; the words
                # settle those.
                hint = turn_hint(text, self.last_agent_line())
                logger.info("%s: end of turn %s%s for %r", self.label,
                            "?" if prob is None else f"{prob:.2f}",
                            "" if hint is None or hint == done else f", words say {'done' if hint else 'not done'}",
                            text)
                if hint is not None:
                    done = hint
                delay = self._short_pause if done else self._long_pause
            else:
                delay = endpoint_delay(text, self._short_pause, self._long_pause)
            if delay > self._short_pause:
                self._maybe_listening_sound(tid, end_at)
            self._maybe_preempt(text, end_at, prob)
            await _sleep_until(end_at + delay)
        except asyncio.CancelledError:
            if prob_task is not None:
                prob_task.cancel()
            raise
        if tid == self._turn_id:
            self.caller.learn(windows)
            await self._commit_turn(text, end_at, prob)

    # ---------------------------------------------------------------- call control

    async def check_line(self) -> None:
        """A quick "हैलो? आवाज़ आ रही है?" in the agent's voice, cached like the greeting so it plays at once."""
        line = HELLO_LINE.get(self.language)
        if not line:
            return
        parts = await self.add_line(line)
        await self._progress()
        await self.schedule(self.speak_text(line, parts, cache=True))

    async def goodbye(self, instruction: str, fallback: str) -> None:
        """A goodbye that plays out in full, then the hang-up."""
        self.uninterruptible = True
        self._cancel_eou()
        self._cancel_preemptive()
        if self.busy() or self.mixer.paused:
            await self.stop_agent()
        self._reset_turn()
        before = len(self.state.transcript)
        await self.schedule(self.reply("", instruction=instruction, use_tools=False, filler_ok=False))
        if self.reply_task is not None:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self.reply_task
        if len(self.state.transcript) == before:
            await self.speak_text(fallback)
        await self.drain()
        await self.transport.hangup()

    def transfer_started(self) -> None:
        """The call is moving to a person: stop answering and don't hang up the line."""
        self.state.transferred = True
        self.state.transferred_at = time.monotonic()
        self.state.end_reason = "transferred"

    async def _sync_endpointing(self) -> None:
        """A transport override for this call, otherwise the configured mode. Sarvam applies a change at the next
        utterance."""
        stt = self.stt
        override = getattr(self.transport, "stt_endpointing", "") or ""
        saved = self.config.stt_endpointing or "manual"
        wanted = override if override in ("manual", "vad") else saved
        if wanted not in ("manual", "vad"):
            wanted = "manual"
        if not hasattr(stt, "set_endpointing"):
            signature = ("manual", False, True)
            if self._endpointing_reported != signature:
                self._endpointing_reported = signature
                await self.transport.send_json({
                    "type": "stt_endpointing", "mode": "manual", "pending": False, "unavailable": True,
                })
            return
        if wanted != stt.pending_endpointing:
            await stt.set_endpointing(wanted)
        pending = stt.endpointing != wanted
        signature = (stt.endpointing, pending, False)
        if signature != self._endpointing_reported:
            self._endpointing_reported = signature
            await self.transport.send_json({"type": "stt_endpointing", "mode": stt.endpointing, "pending": pending})

    async def _drain_server_finals(self) -> None:
        """Commit transcripts the recognizer delimited itself. The silence path must not also call finish()."""
        take = getattr(self.stt, "take_vad_final", None)
        if take is None:
            return
        while True:
            text = take()
            if not text:
                return
            windows = list(self._server_windows)
            self._server_windows.clear()
            if self.caller.is_background(windows):
                logger.info("ignored background speech %r (%s)", text, self.caller.describe(windows))
                await emit(self.events, "on_background_speech", text)
                if self.mixer.paused:
                    await self.resume_agent()
                continue
            if self.mixer.paused and self.busy() and self.is_listening(text):
                logger.info("%s: kept talking over %r", self.label, text)
                await self.resume_agent()
                await emit(self.events, "on_backchannel", text)
                continue
            self.caller.learn(windows)
            await self._commit_turn(text, time.monotonic())

    # ---------------------------------------------------------------- the call

    async def run(self) -> None:
        """Run the call until the transport ends it, the agent hangs up, or the time limit. Returns afterwards; the
        state, transcript and recorded audio stay on the session."""
        stt, tts = self.stt, self.tts
        # Both sockets open at once; one after the other added a full round trip before the call could start.
        tts_ready = asyncio.create_task(tts.connect()) if hasattr(tts, "connect") else None
        try:
            if hasattr(stt, "connect"):
                await stt.connect()
            if tts_ready is not None:
                await tts_ready
        except SpeechError as exc:
            if tts_ready is not None and not tts_ready.done():
                tts_ready.cancel()
            self.state.status = "failed"
            self.state.end_reason = "config_error"
            self.state.error = str(exc)
            await self.transport.send_json({"type": "error", "message": str(exc)})
            with contextlib.suppress(Exception):
                await stt.close()
            if hasattr(tts, "close"):
                with contextlib.suppress(Exception):
                    await tts.close()
            return

        self.deadline = time.monotonic() + float(self.config.max_call_minutes) * 60
        filler_task: asyncio.Task | None = None
        warm_task: asyncio.Task | None = None
        try:
            self.mixer.start()
            filler_task = asyncio.create_task(self.prepare_fillers())
            if hasattr(self.llm, "warm"):
                warm_task = asyncio.create_task(self.llm.warm(self.messages, tools=self.tool_specs() or None))

                def _take_warm(task):
                    if task.cancelled():
                        return
                    try:
                        usage = task.result()
                    except Exception:
                        return
                    if usage:
                        emit_soon(self.events, "on_llm_usage", usage)

                warm_task.add_done_callback(_take_warm)
            await self.transport.send_json({"type": "ready"})
            await self.set_ui("listening")
            await emit(self.events, "on_start")

            if self.config.greet_first:
                if self.config.greeting:
                    parts = await self.add_line(self.config.greeting, ui_id="greet")
                    await self.schedule(self.speak_text(self.config.greeting, parts, cache=self.config.cache_greeting))
                else:
                    await self.schedule(self.reply("", extra=self.config.greet_prompt))
            await self._loop()
        finally:
            await self.mixer.close()
            for task in (filler_task, warm_task, self._eou_task, self._pre_task, self._segment_task, self.reply_task,
                         *self._side_tasks):
                if task is not None and not task.done():
                    task.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await task
            with contextlib.suppress(Exception):
                await stt.close()
            if hasattr(tts, "close"):
                with contextlib.suppress(Exception):
                    await tts.close()

    async def _loop(self) -> None:
        config, state, stt, mixer, caller = self.config, self.state, self.stt, self.mixer, self.caller
        away_after = float(config.user_away_timeout)
        min_interrupt = self._min_interrupt
        allow_interrupt = bool(config.barge_in)
        await self._sync_endpointing()
        while True:
            await self.agent.tick(self)
            now_t = time.monotonic()
            # At the limit, let a reply or the caller's sentence that is under way finish first: cutting either off
            # mid-word is what made calls feel like they dropped.
            if now_t >= self.deadline and not state.transferred and not (
                    (self.busy() or self.in_speech) and now_t < self.deadline + _DEADLINE_GRACE_S):
                state.end_reason = "max_duration"
                await self.goodbye(
                    config.deadline_goodbye,
                    closing_line(self.language) or "Thank you, our team will follow up. Goodbye.",
                )
                break
            try:
                pcm = await asyncio.wait_for(self.transport.recv(), timeout=0.5)
            except asyncio.TimeoutError:
                pcm = b""
                if not self.in_speech and not self.busy():
                    self.quiet_s += 0.5
            if pcm is None:
                state.end_reason = state.end_reason or "hangup"
                break
            if state.transferred:
                # The stream ends once the transfer starts. Nothing to answer meanwhile.
                if time.monotonic() - state.transferred_at > 120:
                    break
                continue
            if pcm:
                if config.record:
                    self.user_audio.extend(pcm)
                self._preroll.extend(pcm)
                if len(self._preroll) > _PREROLL_BYTES:
                    del self._preroll[: len(self._preroll) - _PREROLL_BYTES]
                if self.in_speech:
                    self._turn_audio.extend(pcm)
                    if len(self._turn_audio) > _TURN_AUDIO_BYTES:
                        del self._turn_audio[: len(self._turn_audio) - _TURN_AUDIO_BYTES]
                windows = self.vad.process_levels(pcm)
            else:
                windows = []
            await self._sync_endpointing()
            server_vad = getattr(stt, "endpointing", "manual") == "vad"
            forwarded = False
            if pcm and server_vad:
                await stt.send(pcm)
                forwarded = True
            for prob, level in windows:
                self._recent_windows.append((prob, level))
                if server_vad and (self.in_speech or getattr(stt, "vad_speaking", False)):
                    self._server_windows.append((prob, level))
                    if len(self._server_windows) > 400:
                        del self._server_windows[0]
                if self.in_speech:
                    self._turn_windows.append((prob, level))
                    if len(self._turn_windows) > 400:  # ~13 s is plenty to judge a turn
                        del self._turn_windows[0]
                if self.uninterruptible and self.busy():
                    continue
                if not self.in_speech:
                    if self.audible():
                        # The agent is talking. Only a sustained interruption opens a turn.
                        if allow_interrupt and prob >= _BARGE_IN_PROB and caller.window_ok(level):
                            self._interrupt_s += _WINDOW_S
                            if self._interrupt_s >= min_interrupt:
                                await self.pause_agent()
                                await self._open_turn(self._interrupt_s)
                                self._interrupt_s = 0.0
                                forwarded = True
                        else:
                            self._interrupt_s = max(0.0, self._interrupt_s - _WINDOW_S / 2)
                        continue
                    self._interrupt_s = 0.0
                    if prob >= _SPEECH_PROB:
                        if self.reply_running() and allow_interrupt:
                            await self.pause_agent()  # still thinking: hold the reply until the caller is done
                        await self._open_turn(_WINDOW_S)
                        forwarded = True
                    elif not self.busy():
                        self.quiet_s += _WINDOW_S
                    continue
                self._voiced = prob >= _SPEECH_PROB or (self._voiced and prob > _SPEECH_END_PROB)
                if self._voiced:
                    if self._check_started:
                        # The caller carried on before the turn was committed.
                        self._learn_pause(self._silence_s)
                        self._cancel_eou()
                        self._cancel_preemptive()
                    self._speech_s += _WINDOW_S
                    self._silence_s = 0.0
                    self.quiet_s = 0.0
                    continue
                self._silence_s += _WINDOW_S
                if server_vad:
                    # Our VAD still tracks barge-in. It must not end the turn; the recognizer's final commits it.
                    if self._silence_s >= _EOU_CHECK_S:
                        short = self._speech_s < _MIN_TURN_SPEECH_S
                        quiet_preview = not stt.preview().strip()
                        self._reset_turn()
                        if short and quiet_preview:
                            await self.resume_agent()
                    continue
                if self._check_started or self._silence_s < _EOU_CHECK_S:
                    continue
                if self._speech_s < _MIN_TURN_SPEECH_S:
                    if self._silence_s >= self._long_pause:
                        await self._discard_turn()
                    continue
                if pcm and not forwarded:
                    await stt.send(pcm)
                    forwarded = True
                self._check_started = True
                end_at = time.monotonic() - self._silence_s
                self._segment_task = asyncio.create_task(self._finalize_segment(self._turn_id))
                self._eou_task = asyncio.create_task(
                    self._decide(self._turn_id, end_at, bytes(self._turn_audio), list(self._turn_windows)))
            if pcm and self.in_speech and not forwarded:
                await stt.send(pcm)
            await self._drain_server_finals()
            if not server_vad:
                self._server_windows.clear()
            if self.in_speech and mixer.paused:
                heard_now = stt.preview()
                if (
                    word_count(heard_now) >= _INTERRUPT_WORDS and not caller.is_background(self._turn_windows)
                    and not self.is_listening(heard_now)
                ):
                    logger.info("%s: caller cut in with %r", self.label, heard_now)
                    await self.stop_agent()
            if state.hangup_after and self.in_speech:
                # The caller is answering the goodbye: hold the hang-up until their turn shows whether it's a bye
                # back (hang up) or something they still need (carry on).
                self._hangup_at = None
            if not self.busy():
                if self.ui_state != "listening" and not state.hangup_after:
                    await self.set_ui("listening")
                waiting_quietly = time.monotonic() < state.quiet_until
                if self._holding:
                    # They went to fetch something: wait like a person would, then check in once, gently.
                    if not self.in_speech and self.quiet_s >= float(config.hold_wait):
                        self.quiet_s = 0.0
                        self._holding = False
                        await self.schedule(self.reply("", extra=config.hold_nudge))
                elif (
                    config.hello_check and not self.in_speech and not waiting_quietly
                    and self._hello_turn != self.user_turns and state.away_count == 0
                    and not state.hangup_after and not self.goodbye_said and not self.uninterruptible
                    and away_after >= _HELLO_AFTER_S + 2 and _HELLO_AFTER_S <= self.quiet_s < away_after
                ):
                    self._hello_turn = self.user_turns
                    await self.check_line()
                    continue
                elif not self.in_speech and self.quiet_s >= (away_after * 3 if waiting_quietly else away_after):
                    self.quiet_s = 0.0
                    if waiting_quietly:
                        # Silence is expected (they're reading a code): check in gently, never hang up on them.
                        await self.schedule(self.reply("", extra=state.quiet_nudge or config.away_nudge))
                        continue
                    state.away_count += 1
                    if state.away_count == 1:
                        await self.schedule(self.reply("", extra=config.away_nudge))
                    elif state.away_count >= 2 and config.allow_end_call:
                        state.end_reason = "caller_silent"
                        await self.goodbye(
                            config.silent_goodbye,
                            SILENT_GOODBYE_LINE.get(self.language) or SILENT_GOODBYE_LINE["en"],
                        )
                        break
            if state.hangup_after and not self.busy() and not self.in_speech:
                if self._hangup_at is None:
                    self._hangup_at = time.monotonic() + self._hangup_grace
                elif time.monotonic() >= self._hangup_at:
                    await self.transport.hangup()
                    break
