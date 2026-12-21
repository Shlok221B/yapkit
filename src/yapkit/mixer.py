"""Real-time agent output: paced speech, looping room ambience, and keyboard typing while the agent thinks."""

from __future__ import annotations

import asyncio
import logging
import os
import random
import time
import wave
from collections import deque
from collections.abc import Awaitable, Callable
from importlib.resources import files
from pathlib import Path

import numpy as np

from .pcm import RATE

_SOUNDS = Path(str(files("yapkit").joinpath("resources/sounds")))
# Folders searched before the package's own sounds, in order. YAPKIT_SOUNDS (paths separated by os.pathsep) and
# add_sound_dir() add to it, e.g. a folder with your own room recordings under the names in AMBIENCE_FILES.
SOUND_DIRS: list[Path] = [Path(p) for p in os.environ.get("YAPKIT_SOUNDS", "").split(os.pathsep) if p]


def add_sound_dir(path) -> None:
    """Look for sound files in `path` first (before the ones shipped with yapkit)."""
    path = Path(path)
    if path not in SOUND_DIRS:
        SOUND_DIRS.insert(0, path)


def sound_path(name: str) -> Path | None:
    for folder in (*SOUND_DIRS, _SOUNDS):
        candidate = folder / name
        if candidate.is_file():
            return candidate
    return None
AMBIENCE_FILES = {
    "office": "office-ambience.wav",
    "city": "city-ambience.wav",
    "crowded": "crowded-room.wav",
}
# (file, volume, probability of being picked for a thinking pause). The remainder (25%) is a quiet pause: a person
# doesn't type before every single answer. Volumes sit the keys well under the voice, like a desk beside the phone.
_TYPING = (("keyboard-typing.wav", 0.3, 0.45), ("keyboard-typing2.wav", 0.26, 0.3))

FRAME_S = 0.04
_FRAME = int(RATE * FRAME_S)
_FRAME_BYTES = _FRAME * 2
logger = logging.getLogger("yapkit.mixer")
# Audio is sent this far ahead of the clock: enough to ride out jitter, small enough that barge-in stays quick.
_LEAD_S = 0.12
# Typing starts a random moment into the thinking pause, so quick replies don't get a click of keys and the
# rhythm isn't the same every turn.
_TYPING_DELAY_S = (0.3, 0.7)
_TYPING_FADE_IN_S = 0.12
# When the agent starts talking the keys don't stop dead: they drop under the voice at once, then trail off as if
# the agent is finishing the line they were typing.
_TYPING_DUCK = 0.4
_TYPING_TAIL_S = (0.8, 1.6)
# Thinking ended without speech (e.g. the caller spoke again): stop typing over this long.
_TYPING_STOP_S = 0.3
# Room sound is read in stretches this long from random places in the clip, crossfaded, so a 22-second recording
# doesn't repeat audibly three times a minute.
_BED_SEGMENT_S = (6.0, 14.0)
_BED_CROSSFADE_S = 0.5


def _load(name: str, *, loop: bool = False) -> np.ndarray:
    path = sound_path(name)
    if path is None:
        raise FileNotFoundError(name)
    with wave.open(str(path), "rb") as wf:
        data = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
    if loop and len(data) > RATE:
        # Equal-power crossfade of the tail into the head so the loop point neither clicks nor dips.
        xf = int(RATE * 0.2)
        t = np.linspace(0.0, np.pi / 2, xf, dtype=np.float32)
        head, tail = data[:xf].copy(), data[-xf:]
        data = data[:-xf].copy()
        data[:xf] = tail * np.cos(t) + head * np.sin(t)
    return data


def _take(clip: np.ndarray, pos: int, n: int) -> tuple[np.ndarray, int]:
    out = np.empty(n, dtype=np.float32)
    filled = 0
    while filled < n:
        step = min(n - filled, len(clip) - pos)
        out[filled : filled + step] = clip[pos : pos + step]
        filled += step
        pos = (pos + step) % len(clip)
    return out, pos


class _Bed:
    """An endless room-sound bed that jumps to a random place every few seconds with an equal-power crossfade."""

    def __init__(self, clip: np.ndarray) -> None:
        self._clip = clip
        self._pos = random.randrange(len(clip))
        self._left = self._segment()
        self._fading_from: int | None = None
        self._faded = 0
        self._fade = int(RATE * _BED_CROSSFADE_S)

    def _segment(self) -> int:
        return int(RATE * random.uniform(*_BED_SEGMENT_S))

    def take(self, n: int) -> np.ndarray:
        out, self._pos = _take(self._clip, self._pos, n)
        if self._fading_from is not None:
            old, self._fading_from = _take(self._clip, self._fading_from, n)
            t = np.clip((self._faded + np.arange(n, dtype=np.float32)) / self._fade, 0.0, 1.0) * (np.pi / 2)
            out = old * np.cos(t) + out * np.sin(t)
            self._faded += n
            if self._faded >= self._fade:
                self._fading_from = None
        self._left -= n
        if self._left <= 0 and self._fading_from is None:
            self._fading_from, self._faded = self._pos, 0
            self._pos = random.randrange(len(self._clip))
            self._left = self._segment()
        return out


class OutputMixer:
    """Sends 40 ms frames at real-time pace.

    Speech is queued with `push`. `clear` drops unplayed speech, `pause` holds it (including what was sent but not yet
    heard) until `resume`. Speech bytes are numbered in push order so callers can tell how much was actually played.
    """

    def __init__(
        self,
        send: Callable[[bytes], Awaitable[None]],
        record: Callable[[bytes], None],
        *,
        flush: Callable[[], Awaitable[None]] | None = None,
        ambience: str = "none",
        ambience_volume: float = 0.2,
        typing: bool = False,
    ) -> None:
        self._send = send
        self._record = record
        self._flush = flush
        self._lock = asyncio.Lock()
        self._speech = bytearray()
        self._queue_pos = 0  # push index of self._speech[0]
        self.pushed_bytes = 0
        self._sent: deque[tuple[float, int, bytes]] = deque()  # (frame time, push index, speech bytes)
        self._played_pos = 0
        self._speech_until = 0.0
        self._paused = False
        self._restart_clock = False
        self._ambience: _Bed | None = None
        name = AMBIENCE_FILES.get(ambience)
        if name and ambience_volume > 0:
            try:
                self._ambience = _Bed(_load(name, loop=True) * float(ambience_volume))
            except FileNotFoundError:
                # Room recordings aren't all shipped with the package; see add_sound_dir.
                logger.warning("ambience %r not found (%s); playing none", ambience, name)
        self._typing_clips = [(_load(f, loop=True) * vol, prob) for f, vol, prob in _TYPING] if typing else []
        self._thinking = False
        self._typing: np.ndarray | None = None
        self._typing_pos = 0
        self._typing_start = 0.0
        self._typing_gain = 0.0
        self._typing_tail = 1.0
        # A short sound mixed over everything else, not counted as speech (a listening "हाँ" in the caller's pause).
        self._overlay: np.ndarray | None = None
        self._overlay_pos = 0
        self._task: asyncio.Task | None = None

    def start(self) -> None:
        self._task = asyncio.create_task(self._run())

    async def close(self) -> None:
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

    @property
    def thinking(self) -> bool:
        return self._thinking

    @thinking.setter
    def thinking(self, value: bool) -> None:
        if value and not self._thinking and self._typing is None:
            # A clip still fading out (e.g. under a "hmm, one sec" filler) just picks up again instead.
            self._typing = self._pick_typing()
            if self._typing is not None:
                self._typing_pos = random.randrange(len(self._typing))
                self._typing_start = time.monotonic() + random.uniform(*_TYPING_DELAY_S)
                self._typing_gain = 0.0
                self._typing_tail = random.uniform(*_TYPING_TAIL_S)
        self._thinking = value

    @property
    def paused(self) -> bool:
        return self._paused

    @property
    def has_pending_speech(self) -> bool:
        return bool(self._speech)

    @property
    def played_position(self) -> int:
        """Push index up to which speech has been heard."""
        now = time.monotonic()
        pos = self._played_pos
        for frame_time, start, chunk in self._sent:
            if frame_time > now:
                break
            pos = start + len(chunk)
        return pos

    def push(self, pcm: bytes) -> None:
        self._speech.extend(pcm)
        self.pushed_bytes += len(pcm)

    def overlay(self, pcm: bytes, volume: float = 1.0) -> None:
        """Play a short sound on its own layer. It is not speech: it doesn't move the speech counters, isn't paused or
        cleared with speech, and doesn't make `speech_audible` true."""
        samples = np.frombuffer(pcm[: len(pcm) - len(pcm) % 2], dtype="<i2").astype(np.float32) / 32768.0
        self._overlay = samples * float(volume) if len(samples) else None
        self._overlay_pos = 0

    def stop_overlay(self) -> None:
        """Fade the overlay out over 20 ms (a hard stop clicks)."""
        clip = self._overlay
        if clip is None:
            return
        fade = int(RATE * 0.02)
        tail = clip[self._overlay_pos:self._overlay_pos + fade]
        self._overlay = tail * np.linspace(1.0, 0.0, len(tail), dtype=np.float32) if len(tail) else None
        self._overlay_pos = 0

    @property
    def overlay_playing(self) -> bool:
        return self._overlay is not None

    def silent_for(self) -> float:
        """Seconds since the last speech frame played; 0 while speech is queued or playing."""
        if self._speech and not self._paused:
            return 0.0
        return max(0.0, time.monotonic() - self._speech_until) if self._speech_until else 0.0

    def speech_audible(self, tail: float = 0.0) -> bool:
        if self._paused:
            return False
        return bool(self._speech) or time.monotonic() < self._speech_until + tail

    async def clear(self) -> None:
        """Drop all speech that hasn't been heard yet."""
        async with self._lock:
            self._drop_unplayed()
            self._speech.clear()
            self._queue_pos = self.pushed_bytes
            self._speech_until = 0.0
            await self._flush_client()

    async def pause(self) -> None:
        """Stop speaking but keep everything unheard, so `resume` continues from where the caller stopped hearing."""
        async with self._lock:
            if self._paused:
                return
            self._paused = True
            unplayed = self._drop_unplayed()
            if unplayed:
                self._speech[:0] = b"".join(chunk for _, _, chunk in unplayed)
                self._queue_pos = unplayed[0][1]
            self._speech_until = 0.0
            await self._flush_client()

    def resume(self) -> None:
        self._paused = False

    def _drop_unplayed(self) -> list[tuple[float, int, bytes]]:
        now = time.monotonic()
        unplayed = []
        while self._sent and self._sent[-1][0] > now:
            unplayed.append(self._sent.pop())
        unplayed.reverse()
        return unplayed

    async def _flush_client(self) -> None:
        # The client drops its buffer, which also held ambience; restart the clock so room sound resumes at once.
        self._restart_clock = True
        if self._flush is not None:
            await self._flush()

    async def _run(self) -> None:
        start = time.monotonic()
        n = 0
        while True:
            now = time.monotonic()
            if self._restart_clock:
                self._restart_clock = False
                start, n = now, 0
            if start + n * FRAME_S < now - 0.5:
                n = int((now - start) / FRAME_S)  # the loop stalled; don't burst old audio
            while start + n * FRAME_S < now + _LEAD_S and not self._restart_clock:
                async with self._lock:
                    if self._restart_clock:
                        break
                    await self._emit(start + n * FRAME_S)
                n += 1
            await asyncio.sleep(0.02)

    def _pick_typing(self) -> np.ndarray | None:
        if not self._typing_clips:
            return None
        total = sum(prob for _, prob in self._typing_clips)
        # Probabilities adding up to less than 1 leave the remainder as "no typing this time".
        if total <= 0 or (total < 1 and random.random() > total):
            return None
        r = random.random() * total
        acc = 0.0
        for clip, prob in self._typing_clips:
            acc += prob
            if r <= acc:
                return clip
        return self._typing_clips[-1][0]

    def _typing_frame(self, frame_time: float, has_speech: bool) -> np.ndarray | None:
        """Keyboard layer for one frame, with a per-sample gain ramp so it blends in and out without clicks."""
        clip = self._typing
        if clip is None:
            return None
        if frame_time < self._typing_start:
            if not self._thinking:
                self._typing = None  # answered before the typing even began
            return None
        g0 = self._typing_gain
        if has_speech:
            g1 = max(0.0, min(g0, _TYPING_DUCK) - FRAME_S * _TYPING_DUCK / self._typing_tail)
        elif self._thinking:
            g1 = min(1.0, g0 + FRAME_S / _TYPING_FADE_IN_S)
        else:
            g1 = max(0.0, g0 - FRAME_S / _TYPING_STOP_S)
        self._typing_gain = g1
        if g0 <= 0.0 and g1 <= 0.0:
            if not self._thinking:
                self._typing = None
            return None
        part, self._typing_pos = _take(clip, self._typing_pos, _FRAME)
        return part * np.linspace(g0, g1, _FRAME, dtype=np.float32)

    async def _emit(self, frame_time: float) -> None:
        mix = np.zeros(_FRAME, dtype=np.float32)
        audible = False
        has_speech = False
        while self._sent and self._sent[0][0] < frame_time - 1.0:
            _, start, chunk = self._sent.popleft()
            self._played_pos = start + len(chunk)
        if self._speech and not self._paused:
            chunk = bytes(self._speech[:_FRAME_BYTES])
            del self._speech[:_FRAME_BYTES]
            self._sent.append((frame_time, self._queue_pos, chunk))
            self._queue_pos += len(chunk)
            samples = np.frombuffer(chunk[: len(chunk) - len(chunk) % 2], dtype="<i2").astype(np.float32) / 32768.0
            mix[: len(samples)] += samples
            self._speech_until = frame_time + FRAME_S
            audible = has_speech = True
        if self._ambience is not None:
            mix += self._ambience.take(_FRAME)
            audible = True
        part = self._typing_frame(frame_time, has_speech)
        if part is not None:
            mix += part
            audible = True
        if self._overlay is not None:
            piece = self._overlay[self._overlay_pos:self._overlay_pos + _FRAME]
            mix[: len(piece)] += piece
            self._overlay_pos += _FRAME
            if self._overlay_pos >= len(self._overlay):
                self._overlay = None
            audible = True
        if not audible:
            return
        out = (np.clip(mix, -1.0, 1.0) * 32767).astype("<i2").tobytes()
        self._record(out)
        await self._send(out)
