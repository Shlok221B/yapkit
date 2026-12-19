"""Smart Turn v3.2 end-of-turn model: listens to the tail of the caller's audio and says whether they sound finished."""

from __future__ import annotations

import asyncio
import logging
import threading
from importlib.resources import files
from pathlib import Path

import numpy as np
import onnxruntime

from .pcm import RATE

logger = logging.getLogger("yapkit.turn")

_MODEL = Path(str(files("yapkit").joinpath("resources/smart-turn-v3.2-cpu.onnx")))
_SECONDS = 8
_SAMPLES = RATE * _SECONDS
_N_FFT = 400
_HOP = 160
_MELS = 80
DONE_THRESHOLD = 0.5


def _hz_to_mel(f: np.ndarray) -> np.ndarray:
    f = np.asarray(f, dtype=np.float64)
    mel = 3.0 * f / 200.0
    logstep = np.log(6.4) / 27.0
    return np.where(f >= 1000.0, 15.0 + np.log(np.maximum(f, 1e-10) / 1000.0) / logstep, mel)


def _mel_to_hz(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float64)
    hz = 200.0 * m / 3.0
    logstep = np.log(6.4) / 27.0
    return np.where(m >= 15.0, 1000.0 * np.exp(logstep * (m - 15.0)), hz)


def _mel_filters() -> np.ndarray:
    """Slaney-style triangular filters, shape (freq_bins, mels), as Whisper uses."""
    fft_freqs = np.linspace(0, RATE // 2, _N_FFT // 2 + 1)
    mel_points = np.linspace(_hz_to_mel(0.0), _hz_to_mel(RATE / 2), _MELS + 2)
    filter_freqs = _mel_to_hz(mel_points)
    diff = np.diff(filter_freqs)
    slopes = filter_freqs[None, :] - fft_freqs[:, None]
    down = -slopes[:, :-2] / diff[:-1]
    up = slopes[:, 2:] / diff[1:]
    filters = np.maximum(0.0, np.minimum(down, up))
    filters *= 2.0 / (filter_freqs[2 : _MELS + 2] - filter_freqs[:_MELS])
    return filters


_FILTERS = _mel_filters()
_WINDOW = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(_N_FFT) / _N_FFT)).astype(np.float64)


def features(samples: np.ndarray) -> np.ndarray:
    """Whisper log-mel input for the last 8 s of `samples` (float, -1..1), shape (1, 80, 800)."""
    x = np.asarray(samples, dtype=np.float64)[-_SAMPLES:]
    if len(x) < _SAMPLES:
        x = np.pad(x, (_SAMPLES - len(x), 0))
    x = (x - x.mean()) / np.sqrt(x.var() + 1e-7)
    padded = np.pad(x, (_N_FFT // 2, _N_FFT // 2), mode="reflect")
    frames = 1 + (len(padded) - _N_FFT) // _HOP
    idx = np.arange(_N_FFT)[None, :] + _HOP * np.arange(frames)[:, None]
    spec = np.abs(np.fft.rfft(padded[idx] * _WINDOW, n=_N_FFT)) ** 2
    mel = np.maximum(spec @ _FILTERS, 1e-10).T
    log_spec = np.log10(mel)[:, :-1]
    log_spec = np.maximum(log_spec, log_spec.max() - 8.0)
    return ((log_spec + 4.0) / 4.0).astype(np.float32)[None, :, :]


class SmartTurn:
    """Shared ONNX session; `probability` is safe to call from worker threads."""

    _instance: SmartTurn | None = None
    _failed = False
    _guard = threading.Lock()

    def __init__(self) -> None:
        opts = onnxruntime.SessionOptions()
        opts.execution_mode = onnxruntime.ExecutionMode.ORT_SEQUENTIAL
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 2
        opts.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._sess = onnxruntime.InferenceSession(str(_MODEL), providers=["CPUExecutionProvider"], sess_options=opts)
        self._lock = threading.Lock()

    @classmethod
    def shared(cls) -> SmartTurn | None:
        """The loaded model, or None if it can't be loaded (callers then fall back to transcript rules)."""
        with cls._guard:
            if cls._instance is None and not cls._failed:
                try:
                    cls._instance = cls()
                except Exception:
                    cls._failed = True
                    logger.warning("smart turn model unavailable at %s", _MODEL, exc_info=True)
            return cls._instance

    def probability(self, pcm: bytes) -> float:
        samples = np.frombuffer(pcm[: len(pcm) - len(pcm) % 2], dtype="<i2").astype(np.float32) / 32768.0
        feats = features(samples)
        with self._lock:
            out = self._sess.run(None, {"input_features": feats})
        return float(np.asarray(out[0]).reshape(-1)[0])

    async def predict(self, pcm: bytes) -> float:
        return await asyncio.to_thread(self.probability, pcm)
