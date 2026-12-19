"""Silero VAD on 16 kHz PCM, using the same ONNX window the voice loop already expects."""

from __future__ import annotations

import threading
from importlib.resources import files
from pathlib import Path

import numpy as np
import onnxruntime

from .pcm import RATE

_MODEL = Path(str(files("yapkit").joinpath("resources/silero_vad.onnx")))
_WINDOW = 512  # 32 ms at 16 kHz
_CONTEXT = 64
# Weight kept from the previous window when smoothing probabilities.
_SMOOTHING = 0.35


_session: onnxruntime.InferenceSession | None = None
_session_guard = threading.Lock()


def _shared_session() -> onnxruntime.InferenceSession:
    """One ONNX session for every call: loading it per call blocked the event loop at the start of each call.
    The model's state lives in each SileroVAD, so calls don't share anything but the weights."""
    global _session
    with _session_guard:
        if _session is None:
            if not _MODEL.is_file():
                raise FileNotFoundError(f"Silero VAD model is missing: {_MODEL}")
            opts = onnxruntime.SessionOptions()
            opts.inter_op_num_threads = 1
            opts.intra_op_num_threads = 1
            _session = onnxruntime.InferenceSession(str(_MODEL), providers=["CPUExecutionProvider"], sess_options=opts)
        return _session


def warm_up() -> None:
    """Load the model and run it once, so the first call doesn't pay for ONNX's first (slow) run."""
    SileroVAD().process(b"\0\0" * (RATE // 2))


class SileroVAD:
    def __init__(self) -> None:
        self._sess = _shared_session()
        self._context = np.zeros((1, _CONTEXT), dtype=np.float32)
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._sr = np.array(RATE, dtype=np.int64)
        self._pending = np.zeros(0, dtype=np.float32)
        self._smoothed: float | None = None

    def reset(self) -> None:
        self._context.fill(0)
        self._state.fill(0)
        self._pending = np.zeros(0, dtype=np.float32)
        self._smoothed = None

    def process(self, pcm: bytes) -> list[float]:
        """Return one smoothed speech probability per 32 ms window inside `pcm`."""
        return [prob for prob, _ in self.process_levels(pcm)]

    def process_levels(self, pcm: bytes) -> list[tuple[float, float]]:
        """Like `process`, with each window's loudness in dBFS: (probability, level)."""
        if not pcm:
            return []
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        if self._pending.size:
            samples = np.concatenate([self._pending, samples])
        probs: list[tuple[float, float]] = []
        offset = 0
        while offset + _WINDOW <= len(samples):
            window = samples[offset : offset + _WINDOW].reshape(1, _WINDOW)
            buf = np.zeros((1, _CONTEXT + _WINDOW), dtype=np.float32)
            buf[:, :_CONTEXT] = self._context
            buf[:, _CONTEXT:] = window
            out, self._state = self._sess.run(None, {"input": buf, "state": self._state, "sr": self._sr})
            self._context = buf[:, -_CONTEXT:]
            raw = float(out.item())
            if self._smoothed is None:
                self._smoothed = raw
            else:
                self._smoothed = _SMOOTHING * self._smoothed + (1 - _SMOOTHING) * raw
            rms = float(np.sqrt(np.mean(window * window)))
            probs.append((self._smoothed, 20.0 * np.log10(max(rms, 1e-6))))
            offset += _WINDOW
        self._pending = samples[offset:]
        return probs


# Background voices (people talking nearby, a TV) reach the mic quieter than the caller and score lower on the VAD.
# Measured on real calls: caller turns averaged 0.80-0.99 VAD and peaked at -15 to -25 dBFS; background turns
# averaged 0.58-0.73 and sat 8-15 dB below the caller. A turn is dropped only when it is both unsure and quiet.
_CONFIDENT = 0.75          # mean VAD of a turn's speech windows at or above which it is always the caller
_LEARN_CONFIDENT = 0.8     # turns this confident teach the caller's level
_TURN_MARGIN_DB = 8.0      # an unsure turn this far below the caller's level is background
_BARGE_MARGIN_DB = 10.0    # windows this far below the caller's level can't start an interruption
_UNCALIBRATED_DB = -32.0   # before the caller has spoken, an unsure turn quieter than this is background
_MIN_WINDOWS = 6           # ~0.2 s of speech before a turn is judged at all


class CallerFilter:
    """Tells the caller apart from voices further from the phone, using loudness and VAD confidence per turn."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self.level: float | None = None  # loud end (80th percentile) of the caller's own speech, in dBFS

    @staticmethod
    def _stats(windows: list[tuple[float, float]]) -> tuple[float, float] | None:
        speech = [(prob, level) for prob, level in windows if prob >= 0.5]
        if len(speech) < _MIN_WINDOWS:
            return None
        loud = float(np.percentile([level for _, level in speech], 80))
        confidence = float(np.mean([prob for prob, _ in speech]))
        return loud, confidence

    def window_ok(self, level: float) -> bool:
        """Whether one window is loud enough to count toward interrupting the agent."""
        return not self.enabled or self.level is None or level >= self.level - _BARGE_MARGIN_DB

    def is_background(self, windows: list[tuple[float, float]]) -> bool:
        if not self.enabled:
            return False
        stats = self._stats(windows)
        if stats is None:
            return False
        loud, confidence = stats
        if confidence >= _CONFIDENT:
            return False
        floor = _UNCALIBRATED_DB if self.level is None else self.level - _TURN_MARGIN_DB
        return loud < floor

    def learn(self, windows: list[tuple[float, float]]) -> None:
        """Update the caller's level from a turn that was accepted as theirs."""
        stats = self._stats(windows)
        if stats is None or stats[1] < _LEARN_CONFIDENT:
            return
        if self.level is None:
            self.level = stats[0]
        else:
            # The caller is the loudest voice near the mic, so a louder turn moves the estimate faster than a
            # quieter one (an early turn picked up during the greeting can be quiet).
            weight = 0.5 if stats[0] > self.level else 0.25
            self.level += weight * (stats[0] - self.level)

    def describe(self, windows: list[tuple[float, float]]) -> str:
        stats = self._stats(windows)
        if stats is None:
            return "too short"
        level = "uncalibrated" if self.level is None else f"caller {self.level:.1f} dB"
        return f"loud {stats[0]:.1f} dB, vad {stats[1]:.2f}, {level}"
