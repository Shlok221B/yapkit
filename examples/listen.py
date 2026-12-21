"""Hear what yapkit does to the agent's lines: each reply rendered through your Sarvam voice twice, as the model
wrote it and as a yapkit call says it, to WAV files you can play side by side.

    export SARVAM_API_KEY=...
    python examples/listen.py                      # writes listen/01-before.wav, listen/01-after.wav, ...
    SARVAM_TTS_MODEL=bulbul:v3 SARVAM_VOICE=ritu python examples/listen.py

"before" is the raw text through Sarvam. "after" is the same reply the way a call speaks it: written Hindi and
Marathi made spoken, markdown gone, phone numbers, codes and dates read the Indian way, the opener varied, each
sentence's leading silence trimmed and a natural pause between sentences. The listening sounds ("हाँ", "हो",
"mm-hmm") are written too, as listen-*.wav.
"""

import asyncio
import os
import random
import wave
from pathlib import Path

from yapkit.fillers import FILLERS, drop_repeat_ji
from yapkit.pcm import RATE, trailing_silence_s, trim_leading_silence
from yapkit.polish import vary_openers
from yapkit.speech import SarvamTTS, sentences

# (what the agent said before this, the reply as a model often writes it)
REPLIES = [
    ("अच्छा, बताइए।", "अच्छा, कृपया प्रतीक्षा करें। मैं आपके order की जानकारी देख रही हूँ।"),
    ("", "आपका pickup 21/12 को सुबह 10 से 12 के बीच होगा। Delivery boy का number 9876543210 है।"),
    ("", "क्षमा करें, अभी यह सेवा उपलब्ध नहीं है। आप हमसे शीघ्र संपर्क कर सकते हैं।"),
    ("", "तुमचा OTP 482193 आहे. कृपया तो कोणालाही सांगू नका."),
    ("Okay, tell me.", "Great question! **Your refund** of ₹1,250.50 will reach you by 05/01/2027. 😊"),
    ("", "Our helpline is 1800 123 4567, and your ticket number is ORD204518."),
]


def write_wav(path: Path, pcm: bytes) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(RATE)
        wf.writeframes(pcm)


async def as_called(tts: SarvamTTS, reply: str, previous: str, pause_s: float = 0.16) -> bytes:
    """The reply as a session speaks it: sentence by sentence, cleaned, trimmed and paced."""

    async def tokens():
        yield reply

    out = bytearray()
    tail = None
    async for sentence in vary_openers(drop_repeat_ji(sentences(tokens()), previous), previous):
        print("   says:", sentence)
        audio = b"".join([frame async for frame in trim_leading_silence(tts.synthesize(sentence))])
        if tail is not None:
            gap = random.uniform(0.8, 1.2) * pause_s - tail
            if gap > 0.02:
                out += b"\x00\x00" * int(RATE * gap)
        out += audio
        tail = trailing_silence_s(audio[-RATE:])
    return bytes(out)


async def main() -> None:
    folder = Path("listen")
    folder.mkdir(exist_ok=True)
    tts = SarvamTTS({
        "api_key": os.environ["SARVAM_API_KEY"],
        "model": os.environ.get("SARVAM_TTS_MODEL", "bulbul:v3"),
        "voice": os.environ.get("SARVAM_VOICE", "ritu"),
        "language": "hi-IN",
    }, {})
    try:
        for index, (previous, reply) in enumerate(REPLIES, 1):
            print(f"{index:02d} model wrote: {reply}")
            # The raw text, straight to Sarvam with none of yapkit's changes (the REST call the client falls back to).
            before = b"".join([frame async for frame in tts._rest(reply, tts.language_for(reply))])
            write_wav(folder / f"{index:02d}-before.wav", before)
            write_wav(folder / f"{index:02d}-after.wav", await as_called(tts, reply, previous))
        for language in ("hi", "mr", "en"):
            for index, phrase in enumerate(FILLERS[language]["listen"], 1):
                tts.prefer(language)
                clip = b"".join([frame async for frame in tts.synthesize(phrase)])
                write_wav(folder / f"listen-{language}-{index}.wav", clip)
    finally:
        await tts.close()
    print(f"Wrote {folder.resolve()}")


if __name__ == "__main__":
    asyncio.run(main())
