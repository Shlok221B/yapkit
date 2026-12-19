import numpy as np

from yapkit.clip_cache import ClipCache, key
from yapkit.mixer import OutputMixer
from yapkit.pcm import mulaw_to_pcm16, pcm16_to_mulaw, resample_pcm16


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
