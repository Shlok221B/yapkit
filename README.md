# yapkit

Turn-taking for voice agents that should sound like a person on the phone.

You bring speech-to-text, a voice and a model. yapkit runs the call around them:

- **Ends a turn at the right moment.** It combines Smart Turn v3.2 (an audio model) with the words just heard. A trailing "and", "aur", or a half-read phone number keeps the turn open. A short "haan" right after the agent asked a question counts as the answer.
- **Barge-in.** When the caller talks over the agent, the agent's audio pauses at once. Real words stop the reply. Noise lets it carry on from where it paused.
- **Backchannels.** "Haan", "ji", "hmm" or "ok" while the agent talks don't cut it off, unless the agent just asked something.
- **Heard-text history.** After a cut-off, the model sees only the part of its reply that actually played, marked as cut off.
- **Fewer silences.** The reply starts during the pause after the caller stops (preemptive generation). If the answer is slow, a short sound that fits what the caller said plays first: "जी" after a detail, "ओह" after a problem, "हम्म" after a question, nothing after a bare "हाँ" or a thank you. A "one moment, let me check" plays while a tool runs.
- **Call control.** Greet first, end the call, a "hello?" after a few silent seconds, an away check, a short grace period after goodbye, and a time limit.
- **Talks like a person in India.** A short style note asks the model for everyday Hinglish, spoken Marathi or plain Indian English, in short sentences. Before the voice reads a line, roman Hindi or Marathi goes into Devanagari with its English words kept ("Haan bilkul, aapki awaaz clear aa rahi hai" is read as "हाँ बिल्कुल, आपकी आवाज़ clear आ रही है"), written-only Hindi and Marathi become spoken ("कृपया प्रतीक्षा करें" → "एक मिनट रुकिए", "सूचित करेंगे" → "बता देंगे", "आवश्यक आहे" → "गरजेचं आहे"), markdown and emojis go, and a reply doesn't open with the same "अच्छा," as the last one. The transcript keeps what the model wrote.
- **Numbers the Indian way.** "9876543210" is read "nine eight seven six five, four three two one zero", a PIN code three and three, an OTP digit by digit with "double" and "triple", "21/12" as "21 दिसंबर". Every amount is said one way, however it was written: "₹1,250", "1250 रुपये" and "बारह सौ पचास रुपये" are all "twelve fifty rupees", "₹2.5 लाख" is "two lakh fifty thousand rupees".
- **Indian names and places.** About 300 cities, neighbourhoods, states, first names and surnames ("Hyderabad", "Andheri West", "Chatterjee", "Harsh Desai") are spelled in Devanagari for the voice by default, so it doesn't read them with an English accent.
- **Paced like speech.** The voice's own silence before each sentence is trimmed (the first sound comes sooner), and sentences get a natural, slightly varied pause.
- **Optional listening sounds.** A soft "हाँ" or "अच्छा" when a caller pauses mid-thought in a long turn.
- **Optional sound.** Room ambience and keyboard sounds, each with its own volume.
- **Turn timings.** Time to first sound, end-of-turn delay, model and voice latency, all as events.

English, Hindi and Marathi listening words come built in. When the agent's language is one of the three, the session follows the caller between them.

```bash
pip install yapkit
```

Requires Python 3.12+. The Silero VAD and Smart Turn models ship inside the package.

## See it work in a minute (no keys)

This script plays a caller against a real session. The recognizer, voice and model are scripted, so it needs no microphone and no API keys:

```bash
python examples/replay.py
```

```text
  1.08s  on_turn_end      where is my order
  2.61s  on_barge_in
  3.02s  on_backchannel   haan                       <- "haan" over the agent: it carries on
  9.73s  on_turn_end      and the second order?
 11.25s  on_barge_in
 11.35s  on_interrupted   Your order left our store this morning,   <- real words: it stops
 12.16s  on_turn_end      no wait, change the address
```

The core of it:

```python
import asyncio
from yapkit.replay import Replay, Silence, Speech, WaitFor

async def main():
    replay = Replay(replies=["Your order arrives tomorrow between nine and eleven. You'll get the link on WhatsApp.",
                             "Sure, what would you like to change?"])
    result = await replay.run([
        Speech(0.6, heard="where is my order"), Silence(0.3),           # the turn ends; the agent answers
        WaitFor("speaking"), Silence(1.0), Speech(0.6, heard="haan"),   # a listening word: it carries on
        Silence(1.0),
        Speech(1.0, heard="no wait, change the address"), Silence(2.5), # real words: it stops and listens
    ])
    print(result.args("on_backchannel"), result.happened("on_interrupted"))

asyncio.run(main())
```

## A real call

```python
import os
from yapkit import Events, PCMTransport, ProviderLLM, SessionConfig, VoiceSession, open_stt, open_tts

providers = {
    "stt": {"provider": "deepgram", "model": "nova-3", "language": "en", "api_key": os.environ["DEEPGRAM_API_KEY"]},
    "tts": {"provider": "deepgram", "voice": "aura-2-thalia-en", "api_key": os.environ["DEEPGRAM_API_KEY"]},
}
transport = PCMTransport(play=my_speaker_write)        # then: await transport.feed(mic_pcm) for each chunk

session = VoiceSession(
    transport=transport,
    stt=open_stt(providers),
    tts=open_tts(providers),
    llm=ProviderLLM({"provider": "openai", "model": "gpt-4.1-mini", "api_key": os.environ["OPENAI_API_KEY"]}),
    config=SessionConfig(language="en", greeting="Hi, this is Maya. How can I help?"),
    instructions="You are Maya, a friendly receptionist. Keep replies to one or two short sentences.",
    events=Events(on_turn_end=lambda text, prob: print("caller:", text)),
)
await session.run()
print(session.state.transcript)
```

`examples/microphone.py` is the same with a real microphone and speakers (`pip install "yapkit[examples]"`, and use headphones).

## Audio in and out

A transport gives the session 16 kHz mono PCM16 and plays the agent's 16 kHz PCM16 back.

| Transport | For |
| --- | --- |
| `PCMTransport(play, flush=None)` | A sound card, a file, a test. Feed audio with `await transport.feed(pcm)` and end the call with `await transport.end()`. |
| `BrowserTransport(websocket)` | A browser on a websocket. Binary frames carry PCM16 both ways, and text frames carry JSON state and transcript messages. Run `transport.pump()` beside `session.run()`. |
| `MulawTransport(send, clear)` | An 8 kHz mu-law phone media stream. Audio is resampled to 16 kHz before voice detection and Smart Turn. |

For anything else, subclass `Transport` and implement `recv()`, `send_pcm(pcm)` and `clear()` (drop audio that hasn't played). `send_json(payload)` and `hangup()` are optional.

## Speech, voice and model

Any object with these methods works:

```python
class MySTT:
    async def connect(self): ...
    async def send(self, pcm: bytes): ...       # caller audio while they talk
    def preview(self) -> str: ...               # words so far (decides a real interruption early)
    async def finish(self) -> str: ...          # the final text of the utterance
    async def close(self): ...

class MyTTS:
    async def synthesize(self, text: str):      # async iterator of 16 kHz PCM16 chunks
        yield pcm

class MyLLM:
    async def stream(self, messages, tools=None):
        yield "text", "Hello "                  # also ("tool", {"id", "name", "arguments"}),
        yield "text", "there."                  # ("end_call", ""), ("usage", {...})
```

An LLM object with only `async reply(messages) -> str` also works, without streaming.

Built in, configured by dicts:

- `open_stt`: Sarvam, Deepgram, Soniox.
- `open_tts`: Sarvam, ElevenLabs, Cartesia, Deepgram, OpenAI, Vartalaap.
- `ProviderLLM`: OpenAI, Groq, Sarvam and Gemini.

## Tools

```python
from yapkit import Agent

async def track_order(order_id: str) -> dict:
    return {"ok": True, "status": "out for delivery"}

agent = Agent(
    tools=[{"type": "function", "function": {"name": "track_order", "description": "Track an order",
            "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}}}}],
    functions={"track_order": track_order},
    silent_tools={"save_note"},     # tools that only write something down: no "one moment" line for them
)
session = VoiceSession(..., agent=agent)
```

The model can always call `end_call` unless `allow_end_call=False`.

Subclass `Agent` to add notes to every turn (`turn_notes`), refresh the prompt before a reply (`before_reply`), start a lookup while the reply is still speaking (`on_tool_call`), or run tools your own way (`run_tools`, which can `await turn.say("...")`).

## Settings

`SessionConfig` fields, with defaults:

| Field | Default | What it does |
| --- | --- | --- |
| `language` | `"en"` | The agent's language. With `hi`, `mr` or `en`, the session follows the caller between the three. |
| `turn_detection` | `"model"` | `"model"` uses Smart Turn plus the words. `"vad"` uses silence only. |
| `min_endpointing_delay` | `0.4` | Silence before a finished-sounding turn is committed. It learns the caller's own pauses. |
| `max_endpointing_delay` | `2.5` | Silence before an unfinished-sounding turn is committed anyway. |
| `preemptive_generation` | `True` | Start the reply during that silence. |
| `barge_in` | `True` | Let the caller interrupt. |
| `min_interruption_duration` | `0.4` | Seconds of caller speech before the agent pauses. |
| `noise_filter` | `True` | Ignore a quieter voice in the caller's background. |
| `thinking_fillers` | `True` | Play a short sound when the answer is slow, chosen by what the caller said ("जी", "ओह", "हम्म"; "okay", "oh", "hmm"). The reply then doesn't open with the same acknowledgement. |
| `thinking_filler_ms` | `700` | How long after the turn ends to wait for the answer before that sound plays. |
| `ambience` | `"none"` | Room sound: `office`, `city` or `crowded`, from your own recordings (see below). |
| `ambience_volume` | `0.2` | Room sound volume. |
| `typing_sounds` | `False` | Keyboard sounds while the agent thinks. |
| `listening_sounds` | `False` | A soft "हाँ", "अच्छा", "हम्म" ("हो", "बरं"; "mm-hmm", "okay") when the caller pauses mid-thought after talking 3.5 s or more, at most every 6 s. It is never a reply and never in the transcript. Needs `turn_detection="model"`, and echo cancellation on the line. |
| `spoken_style` | `True` | Add the phone-speech style note after your instructions. Your instructions win where they differ. |
| `sentence_pause_ms` | `160` | Pause between a reply's sentences, after trimming the voice's own silence. `0` keeps the voice's timing. |
| `pronunciations` | `{}` | Words the voice says differently, e.g. `{"Skitre": "स्किट्रे", "UPI": "U P I"}`, on top of the built-in Indian names and places. The transcript keeps the original. |
| `greet_first`, `greeting` | `True`, `""` | Greet as soon as the call opens. With no greeting text, the model writes one. |
| `allow_end_call` | `True` | Let the model hang up. A spoken goodbye without the tool call also ends the call. |
| `max_call_minutes` | `10` | Warn the model two minutes before, then end the call. |
| `user_away_timeout` | `15` | Silence before "are you still there?". Twice that ends the call. |
| `hello_check` | `True` | Say "Hello? Can you hear me?" after about 6 seconds of silence. |
| `record` | `True` | Keep both sides' audio on `session.user_audio` and `session.agent_audio`. |

The lines the session sends to the model (`wrap_up_note`, `deadline_goodbye`, `away_nudge`, ...) can be replaced with your own wording.

To keep fixed lines (the greeting, fillers, the hello check) on disk so they play instantly, pass `clip_cache=ClipCache("/var/cache/yapkit")` and `voice_key=` a description of your voice.

## Events

Pass `Events(on_x=fn, ...)`, or subclass `Events`. A handler can be a plain function or `async`.

| Event | When |
| --- | --- |
| `on_start()` | The call is open and listening. |
| `on_turn_end(text, eou_prob)` | The caller finished a turn. |
| `on_barge_in()` | The caller started talking over the agent, and its audio paused. |
| `on_interrupted(heard)` | It was a real interruption. The reply stopped after `heard`. |
| `on_backchannel(text)` | It was only a listening word. The reply carried on. |
| `on_false_interruption()` | It was only noise. The reply carried on. |
| `on_background_speech(text)` | Speech from someone near the caller was ignored. |
| `on_filler(kind, language)` | A sound before a slow answer played (`"thinking"`, `"noted"` or `"sorry"`), or a `"wait"` line while a tool ran. |
| `on_listening_sound(text, language)` | A soft "हाँ" played in the caller's pause (`listening_sounds`). |
| `on_turn_metrics(turn)` | Timings of one reply: `e2e_ms`, `first_sound_ms`, `eou_ms`, `llm_ttft_ms`, `tts_ttfb_ms`, `stt_ms`, `eou_prob`. |
| `on_transcript(entry)` | A line was added to the transcript. |
| `on_progress()` | A good moment to save. |
| `on_llm_usage(usage)` | Token counts from one model request. |
| `on_error(exc)` | The model or a voice failed. The caller heard a short "say that again". |

## Hear the difference

`examples/listen.py` renders a few typical replies through your Sarvam voice twice, as the model wrote them and as a yapkit call says them, plus the listening sounds, to WAV files in `listen/`:

```bash
SARVAM_API_KEY=... SARVAM_TTS_MODEL=bulbul:v3 SARVAM_VOICE=ritu python examples/listen.py
```

Sarvam voice options are passed through when set in the TTS config: `temperature` (bulbul:v3 and later), and `pitch` and `loudness` on models that accept them. Sarvam has retired bulbul:v2.

## Test your own changes

`yapkit.replay` plays a call against a real session in real time. Pass `vad=SileroVAD()` and `Speech(pcm=..., heard=...)` to replay recorded audio through the real models. Check `result.happened("on_interrupted")`, `result.transcript` and `result.turns`. See `tests/test_session.py`.

## Measure how Indian your calls sound

`yapkit.eval` runs a corpus of Hindi, Hinglish, Marathi and Indian English cases and reports the numbers:
- how often a turn is cut off mid-thought, or a "haan" stops the agent;
- end-of-turn delay;
- whether amounts, numbers, dates and written Hindi reach the voice the way people say them.

```bash
python -m yapkit.eval run corpus/ --compare silence
```

`--compare silence` plays the same calls with turns that end after a fixed silence, the way a voice stack without a turn model or Indian listening words behaves. The cases, their format and how to add recorded phone audio are in `corpus/README.md`.

## Room sounds and licenses

- `silero_vad.onnx`: Silero VAD, MIT License, Silero Team.
- `smart-turn-v3.2-cpu.onnx`: Smart Turn v3.2, BSD 2-Clause License, Daily.
- Keyboard clips: "keyboard typing" by Anton, [freesound.org/s/137](https://freesound.org/s/137/), CC BY 4.0.

The full notices are in `NOTICE` and next to each file in `yapkit/resources/`.

Room ambience is not included. Name your own recordings `office-ambience.wav`, `city-ambience.wav` or `crowded-room.wav` (16 kHz mono). Then pass their folder to `yapkit.mixer.add_sound_dir()`, or set the `YAPKIT_SOUNDS` environment variable.

## Behavior changes

Turn timing, barge-in and the listening words decide how every call feels. A release that changes any of them says so in `CHANGELOG.md`.
