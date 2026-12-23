"""Play a call case against a real VoiceSession (through yapkit.replay) and say how its turn-taking went."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..config import SessionConfig
from ..listening import WORD
from ..pcm import RATE, resample_pcm16, strip_wav_header
from ..replay import Replay, Silence, Speech, WaitFor
from .corpus import Case, CorpusError

# The settings every case starts from: a production session, minus what a scripted call can't use (the greeting,
# the hello check, recording) and the thinking fillers, which need a voice to prepare their clips.
BASE_CONFIG = dict(greet_first=False, hello_check=False, record=False, thinking_fillers=False)

# Modes to run the corpus in. "yapkit" is the session as configured; "silence" commits every turn after a fixed
# silence, the way a voice stack without a turn model or Indian listening words does (yapkit's own fallback).
MODES = {"yapkit": {}, "silence": {"turn_detection": "vad"}}

_SECONDS_PER_WORD = 0.35


class _FixedTurnModel:
    """The audio turn model's answer in a scripted case, where there is no real audio to hear."""

    def __init__(self, prob: float) -> None:
        self.prob = prob

    async def predict(self, pcm: bytes) -> float:
        return self.prob


@dataclass
class CallResult:
    case: Case
    mode: str
    turns: list[str]  # the caller's turns as the session ended them
    interrupted: bool
    backchannel: bool
    held: bool
    eou_ms: list[float] = field(default_factory=list)
    first_sound_ms: list[float] = field(default_factory=list)
    said: list[str] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)
    outcomes: dict[str, bool] = field(default_factory=dict)  # "cut_off", "missed_end", "backchannel_misfire", ...

    @property
    def passed(self) -> bool:
        return not self.failures


def _load_audio(case: Case, name: str) -> bytes:
    path = case.audio_path(name)
    if not path.exists():
        raise CorpusError(f"{case.id}: audio file {path} not found")
    pcm, rate = strip_wav_header(path.read_bytes())
    return resample_pcm16(pcm, rate, RATE)


def _steps(case: Case) -> list:
    steps = []
    for step in case.steps:
        kind, args = step[0], step[1:]
        if kind == "say":
            if case.has_audio:
                raise CorpusError(f"{case.id}: a case with recorded audio needs audio for every caller line, not say")
            heard = args[0]
            seconds = args[1] if len(args) > 1 else max(0.4, len(WORD.findall(heard)) * _SECONDS_PER_WORD)
            steps.append(Speech(seconds, heard=heard))
        elif kind == "audio":
            steps.append(Speech(heard=args[1] if len(args) > 1 else "", pcm=_load_audio(case, args[0])))
        elif kind == "noise":
            steps.append(Speech(args[0] if args else 0.6))
        elif kind == "pause":
            steps.append(Silence(args[0] if args else 1.0))
        elif kind == "wait":
            steps.append(WaitFor(args[0] if args else "speaking"))
    return steps


def _norm(text: str) -> str:
    return " ".join(WORD.findall(text.lower()))


async def run_call_case(case: Case, mode: str = "yapkit") -> CallResult:
    settings = {**BASE_CONFIG, "language": case.language, **case.config, **MODES[mode]}
    config = SessionConfig(**settings)
    if case.has_audio:
        from ..turn_detector import SmartTurn
        from ..vad import SileroVAD

        replay = Replay(replies=case.replies, config=config, vad=SileroVAD(), turn_detector=SmartTurn.shared())
    else:
        replay = Replay(replies=case.replies, config=config, turn_detector=_FixedTurnModel(case.turn_prob))
    played = await replay.run(_steps(case), tail=1.0)

    result = CallResult(
        case=case, mode=mode, turns=[str(args[0]) for args in played.args("on_turn_end")],
        interrupted=played.happened("on_interrupted"), backchannel=played.happened("on_backchannel"),
        held=played.happened("on_caller_hold"), said=played.said,
        eou_ms=[t["eou_ms"] for t in played.turns if t.get("eou_ms") is not None],
        first_sound_ms=[t["first_sound_ms"] for t in played.turns if t.get("first_sound_ms") is not None],
    )

    def outcome(name: str, bad: bool, why: str) -> None:
        result.outcomes[name] = bad
        if bad:
            result.failures.append(why)

    if case.expect_turns is not None:
        got, want = [_norm(t) for t in result.turns], [_norm(t) for t in case.expect_turns]
        # More turns than the caller took: one was ended while they were still talking.
        outcome("cut_off", len(got) > len(want), f"turn ended mid-thought: {result.turns!r}, expected "
                f"{case.expect_turns!r}")
        outcome("missed_end", len(got) < len(want), f"a turn never ended: {result.turns!r}, expected "
                f"{case.expect_turns!r}")
        if len(got) == len(want) and got != want:
            result.failures.append(f"turns heard as {result.turns!r}, expected {case.expect_turns!r}")
    if case.over_agent == "backchannel":
        outcome("backchannel_misfire", result.interrupted, "a listening word stopped the agent")
    elif case.over_agent == "noise":
        outcome("false_barge_in", result.interrupted, "noise stopped the agent")
    elif case.over_agent == "interruption":
        outcome("missed_barge_in", not result.interrupted, "the caller's real words did not stop the agent")
    if case.hold is not None:
        outcome("hold_missed", case.hold and not result.held, "the hold request was not noticed")
        outcome("hold_false", not case.hold and result.held, "a hold was heard where there was none")
    return result

