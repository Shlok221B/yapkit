"""What a session tells the host while a call runs, and the timings of each turn.

Subclass `Events` and override what you need, or pass functions: `Events(on_turn_end=print)`. A handler may be a
plain function or a coroutine function. A handler that raises is logged and the call carries on.

    on_start()                      the line is open and the session is listening
    on_turn_end(text, eou_prob)     the caller finished a turn; eou_prob is the turn model's score (None without it)
    on_barge_in()                   the caller started talking over the agent; its audio is paused
    on_interrupted(heard)           ...and it was a real interruption: the reply stopped after `heard`
    on_backchannel(text)            ...or only a listening word ("haan"): the reply carried on
    on_false_interruption()         ...or only noise: the reply carried on
    on_background_speech(text)      speech from someone near the caller was ignored
    on_caller_hold(text)            the caller asked the agent to wait ("एक मिनट रुकिए"); no hello check until they speak
    on_filler(kind, language)       a sound before a slow answer played: "thinking" ("हम्म"), "noted" ("जी"),
                                    "sorry" ("ओह"), or a "one moment" line ("wait") while a tool runs
    on_listening_sound(text, lang)  a soft "हाँ" played in the caller's pause (SessionConfig.listening_sounds)
    on_turn_metrics(turn)           timings of one reply, in ms (see TurnMetrics.as_dict)
    on_transcript(entry)            a line was added to the transcript
    on_progress()                   a good moment to save the transcript
    on_llm_usage(usage)             token counts from one model request
    on_tts_used(tts)                a second voice client (used for fillers) is done; read its usage here
    on_error(exc)                   the model or a voice failed; the session said a fallback line
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import time
from dataclasses import dataclass

logger = logging.getLogger("yapkit.events")


def ms(start: float, end: float) -> float | None:
    if not start or not end or end < start:
        return None
    return round((end - start) * 1000, 1)


@dataclass
class TurnMetrics:
    """Monotonic times (time.monotonic()) of one turn, from the end of the caller's speech."""

    speech_ended_at: float = 0.0
    stt_done_at: float = 0.0
    committed_at: float = 0.0
    llm_first_at: float = 0.0
    tts_first_at: float = 0.0
    # The first thing the caller heard back, a thinking filler included.
    first_sound_at: float = 0.0
    eou_prob: float | None = None

    def heard_something(self) -> None:
        if not self.first_sound_at:
            self.first_sound_at = time.monotonic()

    def as_dict(self) -> dict:
        """e2e_ms: end of speech to the reply's first audio. first_sound_ms: to anything audible, a filler included.
        eou_ms: to the moment the turn was committed. llm_ttft_ms, tts_ttfb_ms and stt_ms split the wait."""
        turn = {
            "e2e_ms": ms(self.speech_ended_at, self.tts_first_at),
            "llm_ttft_ms": ms(self.speech_ended_at, self.llm_first_at),
            "tts_ttfb_ms": ms(self.llm_first_at, self.tts_first_at),
            "eou_ms": ms(self.speech_ended_at, self.committed_at),
            "stt_ms": ms(self.speech_ended_at, self.stt_done_at),
            "first_sound_ms": ms(self.speech_ended_at, self.first_sound_at),
        }
        if self.eou_prob is not None:
            turn["eou_prob"] = round(self.eou_prob, 3)
        return turn


class Events:
    """No-op handlers. Override methods, or pass handlers by name to the constructor."""

    def __init__(self, **handlers) -> None:
        for name, handler in handlers.items():
            if not name.startswith("on_"):
                raise TypeError(f"unknown event {name!r}: event names start with on_")
            setattr(self, name, handler)

    def __getattr__(self, name: str):
        if name.startswith("on_"):
            return None
        raise AttributeError(name)


async def emit(events, name: str, *args) -> None:
    handler = getattr(events, name, None) if events is not None else None
    if handler is None:
        return
    try:
        result = handler(*args)
        if inspect.isawaitable(result):
            await result
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.exception("event handler %s failed", name)


def emit_soon(events, name: str, *args) -> None:
    """From a callback that can't await: run the handler now, or schedule it if it's a coroutine."""
    handler = getattr(events, name, None) if events is not None else None
    if handler is None:
        return
    try:
        result = handler(*args)
        if inspect.isawaitable(result):
            asyncio.ensure_future(result)
    except Exception:
        logger.exception("event handler %s failed", name)
