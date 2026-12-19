"""Talk to an agent through your microphone and speakers. Use headphones, or the agent hears itself.

    pip install "yapkit[examples]"
    export DEEPGRAM_API_KEY=... OPENAI_API_KEY=...
    python examples/microphone.py

Speech recognition and the voice are Deepgram, the model is OpenAI. Swap any of them for another provider in
yapkit.speech, or for your own object with the same methods.
"""

import asyncio
import os

import sounddevice as sd

from yapkit import Events, PCMTransport, ProviderLLM, SessionConfig, VoiceSession, open_stt, open_tts

RATE = 16000


async def main() -> None:
    loop = asyncio.get_running_loop()
    speaker = sd.RawOutputStream(samplerate=RATE, channels=1, dtype="int16")
    speaker.start()

    async def play(pcm: bytes) -> None:
        await asyncio.to_thread(speaker.write, pcm)

    transport = PCMTransport(play=play)

    def heard(indata, frames, time_info, status) -> None:
        loop.call_soon_threadsafe(transport.inbox.put_nowait, bytes(indata))

    providers = {
        "stt": {"provider": "deepgram", "model": "nova-3", "language": "en", "api_key": os.environ["DEEPGRAM_API_KEY"]},
        "tts": {"provider": "deepgram", "voice": "aura-2-thalia-en", "api_key": os.environ["DEEPGRAM_API_KEY"]},
    }
    session = VoiceSession(
        transport=transport,
        stt=open_stt(providers),
        tts=open_tts(providers),
        llm=ProviderLLM({"provider": "openai", "model": "gpt-4.1-mini", "api_key": os.environ["OPENAI_API_KEY"]}),
        config=SessionConfig(language="en", greeting="Hi, this is Maya from the front desk. How can I help?"),
        instructions="You are Maya, a friendly receptionist on a phone call. Keep every reply to one or two short "
                     "sentences.",
        events=Events(
            on_turn_end=lambda text, prob: print(f"you: {text}"),
            on_backchannel=lambda text: print(f"   (listening: {text!r}, kept talking)"),
            on_interrupted=lambda heard: print(f"   (cut off after: {heard!r})"),
            on_turn_metrics=lambda m: print(f"   first sound after {m['first_sound_ms']} ms"),
        ),
    )
    with sd.RawInputStream(samplerate=RATE, channels=1, dtype="int16", blocksize=512, callback=heard):
        print("Talking. Press Ctrl+C to stop.")
        try:
            await session.run()
        finally:
            speaker.stop()
    for entry in session.state.transcript:
        print(f"{entry['role']:>9}: {entry['text']}")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
