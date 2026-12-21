"""PCM16 helpers shared by the voice session, the browser, and Vobiz."""

from __future__ import annotations

import struct
import wave
from array import array
from pathlib import Path

import numpy as np

RATE = 16000

# ITU-T G.711 mu-law to linear PCM.
_MULAW = array("h")
for _i in range(256):
    _u = (~_i) & 0xFF
    _sign = -1 if (_u & 0x80) else 1
    _exponent = (_u >> 4) & 0x07
    _mantissa = _u & 0x0F
    _sample = ((_mantissa << 3) + 0x84) << _exponent
    _MULAW.append(_sign * (_sample - 0x84))


def mulaw_to_pcm16(data: bytes) -> bytes:
    out = array("h", (_MULAW[b] for b in data))
    return out.tobytes()


def pcm16_to_mulaw(pcm: bytes) -> bytes:
    """Linear PCM16 to ITU-T G.711 mu-law, for audio going back out on a phone line."""
    samples = np.frombuffer(even_pcm(pcm), dtype="<i2").astype(np.int32)
    sign = np.where(samples < 0, 0x80, 0)
    magnitude = np.minimum(np.abs(samples), 32635) + 0x84
    exponent = np.floor(np.log2(magnitude)).astype(np.int32) - 7
    exponent = np.clip(exponent, 0, 7)
    mantissa = (magnitude >> (exponent + 3)) & 0x0F
    return (~(sign | (exponent << 4) | mantissa) & 0xFF).astype(np.uint8).tobytes()


def resample_pcm16(pcm: bytes, src_rate: int, dst_rate: int = RATE) -> bytes:
    if src_rate == dst_rate or not pcm:
        return pcm
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
    if len(samples) < 2:
        return pcm
    n_dst = max(1, int(round(len(samples) * dst_rate / src_rate)))
    src_idx = np.linspace(0, len(samples) - 1, n_dst)
    i0 = np.floor(src_idx).astype(np.int32)
    i1 = np.minimum(i0 + 1, len(samples) - 1)
    frac = (src_idx - i0).astype(np.float32)
    mixed = samples[i0] * (1 - frac) + samples[i1] * frac
    return mixed.astype(np.int16).tobytes()


def pcm16_chunks(pcm: bytes, rate: int = RATE, ms: int = 40) -> list[bytes]:
    """Split raw PCM into even frames so barge-in can drop what has not played yet."""
    frame = int(rate * ms / 1000) * 2
    if frame <= 0:
        return [pcm] if pcm else []
    return [pcm[i : i + frame] for i in range(0, len(pcm), frame) if pcm[i : i + frame]]


def write_stereo_wav(path: Path, user: bytes, agent: bytes, rate: int = RATE) -> None:
    """Caller on the left channel, agent on the right. The shorter side is padded with silence."""
    user_samples = array("h")
    agent_samples = array("h")
    if user:
        user_samples.frombytes(user[: len(user) - (len(user) % 2)])
    if agent:
        agent_samples.frombytes(agent[: len(agent) - (len(agent) % 2)])
    length = max(len(user_samples), len(agent_samples))
    if length == 0:
        return
    if len(user_samples) < length:
        user_samples.extend([0] * (length - len(user_samples)))
    if len(agent_samples) < length:
        agent_samples.extend([0] * (length - len(agent_samples)))
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        interleaved = array("h")
        for i in range(length):
            interleaved.append(user_samples[i])
            interleaved.append(agent_samples[i])
        wf.writeframes(interleaved.tobytes())


def strip_wav_header(data: bytes) -> tuple[bytes, int]:
    """Return (pcm16, sample_rate) if `data` is a WAV file, otherwise the original bytes at 16 kHz."""
    if not data.startswith(b"RIFF"):
        return data, RATE
    import io

    with wave.open(io.BytesIO(data), "rb") as wf:
        rate = wf.getframerate()
        width = wf.getsampwidth()
        channels = wf.getnchannels()
        frames = wf.readframes(wf.getnframes())
    if width != 2:
        return data, rate
    if channels == 1:
        return frames, rate
    samples = array("h")
    samples.frombytes(frames[: len(frames) - (len(frames) % 2)])
    mono = array("h", (samples[i] for i in range(0, len(samples), channels)))
    return mono.tobytes(), rate


def even_pcm(data: bytes) -> bytes:
    if len(data) % 2:
        return data[:-1]
    return data


def wav_payload(buf: bytes) -> bytes | None:
    """PCM after a WAV header, the original bytes if this is not WAV, or None if the header is still incomplete.

    Streaming WAV files often put a placeholder size in the header, so this walks the chunks instead of trusting
    `wave.open`, which would try to read that placeholder as a frame count.
    """
    if len(buf) < 12:
        return None if buf[:4] == b"RIFF" or b"RIFF".startswith(buf) else buf
    if buf[:4] != b"RIFF" or buf[8:12] != b"WAVE":
        return buf
    pos = 12
    while True:
        if len(buf) < pos + 8:
            return None
        chunk_id = buf[pos : pos + 4]
        size = int.from_bytes(buf[pos + 4 : pos + 8], "little")
        if chunk_id == b"data":
            return buf[pos + 8 :]
        if size > 1_000_000:
            return buf[pos + 8 :]
        pos += 8 + size + (size & 1)
        if pos > 4096:
            return buf


# Below this a sample is silence (about -54 dBFS): voices pad sentences with exact zeros or a few bits of noise.
SILENCE_LEVEL = 64


def _first_loud(pcm: bytes, level: int) -> int | None:
    """Byte offset of the first sample at or above `level`, or None."""
    samples = np.frombuffer(even_pcm(pcm), dtype="<i2")
    loud = np.flatnonzero(np.abs(samples.astype(np.int32)) >= level)
    return int(loud[0]) * 2 if len(loud) else None


def trailing_silence_s(pcm: bytes, rate: int = RATE, level: int = SILENCE_LEVEL) -> float:
    """How long `pcm` ends in silence, in seconds."""
    samples = np.frombuffer(even_pcm(pcm), dtype="<i2")
    if not len(samples):
        return 0.0
    loud = np.flatnonzero(np.abs(samples.astype(np.int32)) >= level)
    quiet = len(samples) if not len(loud) else len(samples) - 1 - int(loud[-1])
    return quiet / rate


def trim_clip(pcm: bytes, *, rate: int = RATE, lead_s: float = 0.02, tail_s: float = 0.06,
              level: int = SILENCE_LEVEL) -> bytes:
    """A short clip ("हम्म", "जी") cut to its sound, with `lead_s` before and `tail_s` after and a 5 ms fade at each
    end. Voices pad these with up to half a second of silence on each side, which turns a quick "हम्म" before an
    answer into a pause the caller waits through."""
    samples = np.frombuffer(even_pcm(pcm), dtype="<i2")
    loud = np.flatnonzero(np.abs(samples.astype(np.int32)) >= level)
    if not len(loud):
        return pcm
    start = max(0, int(loud[0]) - int(rate * lead_s))
    end = min(len(samples), int(loud[-1]) + 1 + int(rate * tail_s))
    clip = samples[start:end].astype(np.float32)
    fade = min(int(rate * 0.005), len(clip) // 2)
    if fade:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        clip[:fade] *= ramp
        clip[-fade:] *= ramp[::-1]
    return clip.astype("<i2").tobytes()


async def trim_leading_silence(frames, *, rate: int = RATE, keep_s: float = 0.03, max_s: float = 0.5,
                               level: int = SILENCE_LEVEL):
    """The voice's frames with the silence before the first sound cut to `keep_s` (at most `max_s` is dropped).

    Voices start each sentence with 100-300 ms of silence; between sentences that is a pause nobody chose, and
    before the first one it is wait the caller hears. Closing this generator closes the voice's, so a barge-in still
    stops synthesis."""
    inner = frames.__aiter__()
    keep = int(rate * keep_s) * 2
    budget = int(rate * max_s) * 2
    pending = bytearray()
    dropped = 0
    trimming = True
    try:
        async for frame in inner:
            if not trimming:
                yield frame
                continue
            pending += frame
            start = _first_loud(pending, level)
            if start is None:
                excess = min(max(0, len(pending) - keep), budget - dropped)
                excess -= excess % 2
                if excess > 0:
                    del pending[:excess]
                    dropped += excess
                if dropped < budget:
                    continue
                start = 0
            else:
                start = max(0, start - keep)
            trimming = False
            out = bytes(pending[start:])
            pending.clear()
            if out:
                yield out
        if pending:
            yield bytes(pending)
    finally:
        if hasattr(inner, "aclose"):
            await inner.aclose()
