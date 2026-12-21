import numpy as np

from yapkit.clip_cache import ClipCache, key
from yapkit.mixer import OutputMixer
import asyncio

from yapkit.pcm import (
    mulaw_to_pcm16, pcm16_to_mulaw, resample_pcm16, trailing_silence_s, trim_leading_silence, wav_payload,
)


def _streaming_wav(pcm: bytes) -> bytes:
    # Deepgram's streaming WAV uses placeholder sizes, so the header cannot be trusted as a file length.
    header = (
        b"RIFF" + (0x7FFF0024).to_bytes(4, "little") + b"WAVE"
        + b"fmt " + (16).to_bytes(4, "little")
        + (1).to_bytes(2, "little") + (1).to_bytes(2, "little")
        + (16000).to_bytes(4, "little") + (32000).to_bytes(4, "little")
        + (2).to_bytes(2, "little") + (16).to_bytes(2, "little")
        + b"data" + (0x7FFF0000).to_bytes(4, "little")
    )
    return header + pcm


def test_wav_payload_strips_a_streaming_header_and_leaves_raw_pcm():
    pcm = b"\x01\x00\x02\x00\x03\x00\x04\x00"
    wav = _streaming_wav(pcm)
    assert wav_payload(pcm) == pcm
    assert wav_payload(wav) == pcm
    assert wav_payload(wav[:20]) is None
    assert wav_payload(b"RIFF") is None


def test_mulaw_round_trip_and_phone_resampling():
    tone = (np.sin(np.arange(1600) / 10) * 20000).astype("<i2")
    back = np.frombuffer(mulaw_to_pcm16(pcm16_to_mulaw(tone.tobytes())), dtype="<i2")
    assert np.corrcoef(tone, back)[0, 1] > 0.999
    assert len(resample_pcm16(b"\x00\x00" * 8000, 8000, 16000)) == 32000


def test_clips_are_keyed_by_text_and_voice(tmp_path):
    cache = ClipCache(tmp_path)
    voice = {"provider": "x", "voice": "a", "api_key": "secret"}
    k = cache.key(voice, "Hello")
    assert k == key({**voice, "api_key": "rotated"}, "Hello") and k != key({**voice, "voice": "b"}, "Hello")
    assert cache.load(k) is None
    cache.save(k, b"\x01\x02" * 100)
    assert cache.load(k) == b"\x01\x02" * 100


def test_missing_room_sound_plays_none():
    async def send(pcm):
        return None

    mixer = OutputMixer(send, lambda pcm: None, ambience="office", typing=True)
    assert mixer._ambience is None and mixer._typing_clips


def test_a_sentence_starts_on_its_first_sound():
    silence = b"\x00\x00" * 4000  # 250 ms the voice put before the word
    word = (np.ones(1600, dtype="<i2") * 3000).tobytes()
    frames = [silence[i:i + 1280] for i in range(0, len(silence), 1280)] + [word, silence]

    async def run():
        closed = []

        async def voice():
            try:
                for frame in frames:
                    yield frame
            finally:
                closed.append(True)

        out = b"".join([f async for f in trim_leading_silence(voice())])
        return out, closed

    out, closed = asyncio.run(run())
    assert len(out) == int(16000 * 0.03) * 2 + len(word) + len(silence)  # 30 ms kept before the word
    assert closed == [True]
    assert abs(trailing_silence_s(word + silence) - 0.25) < 0.001
    assert trailing_silence_s(word) == 0.0


def test_a_filler_clip_is_cut_to_its_sound():
    from yapkit.pcm import RATE, trim_clip
    silence = b"\x00\x00" * int(RATE * 0.45)
    word = (np.ones(int(RATE * 0.3), dtype="<i2") * 3000).tobytes()
    clip = trim_clip(silence + word + silence)
    assert 0.3 < len(clip) / 2 / RATE < 0.4
    samples = np.frombuffer(clip, dtype="<i2")
    assert samples[0] == 0 and samples[-1] == 0  # faded, so no click
    assert trim_clip(silence) == silence  # nothing to cut to
