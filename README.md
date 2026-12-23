# yapkit

[![PyPI](https://img.shields.io/pypi/v/yapkit)](https://pypi.org/project/yapkit/)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)](https://pypi.org/project/yapkit/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](https://github.com/Shlok221B/yapkit/blob/main/LICENSE)

**Make your voice agent talk like a person on the phone, in Hindi, Hinglish, Marathi and Indian English.**

yapkit is an open-source Python library for AI phone and voice agents. You choose the speech-to-text, the language
model and the voice. yapkit runs the conversation between them: when to listen, when to speak, when to stop, and how
to say things the way people in India say them.

```bash
pip install yapkit
```

[Try it without API keys](#try-it-in-a-minute-no-api-keys) ·
[Make a real call](#make-a-real-call) ·
[Settings](#settings) ·
[Events](#events) ·
[Changelog](https://github.com/Shlok221B/yapkit/blob/main/CHANGELOG.md)

## The problem it solves

Connecting speech-to-text, a model and a voice gives you an agent that can talk. It still feels like a machine:

| On a call | A basic voice agent | With yapkit |
| --- | --- | --- |
| The caller pauses: "mera number hai 98765..." | Answers too early | Waits for the rest of the number |
| The caller says "haan" while the agent talks | May stop mid-sentence | Knows they're only listening, and carries on |
| The caller says "no wait, change the address" | May talk over them | Stops and listens |
| There's a cough or background noise | May lose its place | Carries on from where it paused |
| The answer takes a while | Goes silent | Says a short "जी" or "हम्म", or "one moment, let me check" |

It also fixes what the voice reads out. These are real outputs:

| The model writes | The voice says |
| --- | --- |
| Your bill is ₹1,250. | Your bill is twelve fifty rupees. |
| आपका number 9876543210 है ना? | आपका number nine eight seven six five, four three two one zero है ना? |
| Your OTP is 445566. | Your OTP is double four five, five double six. |
| कृपया प्रतीक्षा करें, मैं check करती हूँ। | एक मिनट रुकिए, मैं check करती हूँ। |
| Haan bilkul, aapki awaaz clear aa rahi hai. | हाँ बिल्कुल, आपकी आवाज़ clear आ रही है. |
| तुमची delivery 21/12 ला आहे. | तुमची delivery 21 डिसेंबर ला आहे. |

## Who it's for

Developers building voice agents for support, bookings, reminders, sales or order updates, especially for callers in
India. The turn-taking works on phone lines, in browsers and with a plain microphone.

yapkit is a library, not a hosted service. It doesn't include a phone number, a dashboard, or accounts with speech and
model providers. You bring those.

## How it works

```text
 caller's audio                                                         agent's audio
      │                                                                       ▲
      ▼                                                                       │
 ┌─────────┐   ┌────────────────┐   ┌───────────┐   ┌────────────────┐   ┌─────────┐
 │ Voice   │──▶│ Speech-to-text │──▶│ Your model│──▶│ Spoken-style   │──▶│ Voice   │
 │ and turn│   │ (yours)        │   │ and tools │   │ clean-up       │   │ (yours) │
 │ detector│   └────────────────┘   └───────────┘   └────────────────┘   └─────────┘
 └─────────┘
      └──────── yapkit decides when to wait, reply, pause, carry on or stop ────────┘
```

Voice detection (Silero VAD) and turn detection (Smart Turn v3.2) run on your own machine. Both models ship inside the
package.

## Try it in a minute (no API keys)

This plays a scripted caller against a real session. It needs no microphone, and prints what happened after about 20
seconds. The examples are in the repository, so clone it first:

```bash
git clone https://github.com/Shlok221B/yapkit.git
cd yapkit
pip install -e .
python examples/replay.py
```

```text
  1.08s  on_turn_end      where is my order
  2.61s  on_barge_in
  3.02s  on_backchannel   haan                                       <- only listening: it carries on
  9.73s  on_turn_end      and the second order?
 11.29s  on_barge_in
 11.38s  on_interrupted   Your order left our store this morning,    <- real words: it stops
 12.20s  on_turn_end      no wait, change the address
```

## Make a real call

The quickest way is your own microphone, with a [Deepgram](https://deepgram.com) key and an
[OpenAI](https://platform.openai.com) key. From the cloned folder:

```bash
pip install -e ".[examples]"
export DEEPGRAM_API_KEY=... OPENAI_API_KEY=...
python examples/microphone.py
```

Use headphones, or the agent will hear itself.

In your own code, a Hindi and Hinglish agent looks like this:

```python
import os
from yapkit import Events, PCMTransport, ProviderLLM, SessionConfig, VoiceSession, open_stt, open_tts

async def run_call(play):
    """play(pcm) is your async function that plays 16 kHz audio to the caller."""
    providers = {
        "stt": {"provider": "sarvam", "language": "hi-IN", "api_key": os.environ["SARVAM_API_KEY"]},
        "tts": {"provider": "sarvam", "model": "bulbul:v3", "voice": "ritu", "language": "hi-IN",
                "api_key": os.environ["SARVAM_API_KEY"]},
    }
    transport = PCMTransport(play=play)      # elsewhere: await transport.feed(mic_pcm) for each chunk of caller audio
    session = VoiceSession(
        transport=transport,
        stt=open_stt(providers),
        tts=open_tts(providers),
        llm=ProviderLLM({"provider": "openai", "model": "gpt-4.1-mini", "api_key": os.environ["OPENAI_API_KEY"]}),
        config=SessionConfig(language="hi", greeting="नमस्ते, मैं माया बोल रही हूँ। बताइए, क्या मदद करूँ?"),
        instructions="You are Maya, a friendly receptionist. Keep replies to one or two short sentences.",
        events=Events(on_turn_end=lambda text, prob: print("caller:", text)),
    )
    await session.run()                      # returns when the call ends
    return session.state.transcript
```

## What you get

**Natural turn-taking**

- **Knows when the caller is done.** It uses both the sound of the voice and the words. A trailing "and", "aur" or
  "आणि", or a half-read phone number, keeps the turn open.
- **Handles interruptions.** The agent pauses as soon as the caller talks over it. Real words stop the reply, and noise
  lets it carry on.
- **Understands listening words.** "Haan", "ji", "hmm" or "ok" don't cut the agent off. If it just asked a question,
  "haan" counts as the answer.
- **Remembers what was heard.** After an interruption, the model sees only the part of its reply that actually played.
- **Avoids dead air.** The reply starts being prepared while the caller pauses. If it's still slow, a short sound that
  fits what they said plays first.

**Indian speech**

- **Everyday language.** Replies are steered toward spoken Hinglish, Marathi and Indian English. Formal written words
  are swapped for the ones people say.
- **Numbers the Indian way.** This covers rupee amounts, lakhs, phone numbers, PIN codes, OTPs, dates and times.
- **Names and places.** Hundreds of common names, cities and neighbourhoods are spelled so the voice doesn't read them
  with an English accent. Add your own with `pronunciations`.
- **Follows the caller.** The session moves between Hindi, Marathi and English as they do.

**Call handling**

- Greets first, checks on a silent caller, waits after "एक मिनट रुकिए", says goodbye, and ends the call at a time limit.
- Runs your Python functions as tools, with a "one moment" line while they work.
- Reports timings, transcripts and both sides' audio.
- Optional listening sounds, keyboard sounds and room ambience.

## Does it work? Measure it

`yapkit.eval` runs a set of Hindi, Hinglish, Marathi and Indian English cases and reports the numbers. Version 0.1.3,
next to the same calls with turns that end on silence alone:

| | yapkit | Silence only |
| --- | --- | --- |
| Turn ended while the caller was mid-thought | **0 of 17** | 13 of 17 |
| Call cases passed | **39 of 39** | 26 of 39 |
| Median end-of-turn delay | 402 ms | 402 ms |

All 80 spoken-text cases pass too. Read these as a regression check, not a benchmark: yapkit was fixed against these
same cases. The calls are also scripted, so they test the word rules and not real phone audio. Recorded calls can be
added.

```bash
python -m yapkit.eval run corpus/ --only speech       # what the voice reads: about a second
python -m yapkit.eval run corpus/ --compare silence   # everything, with the comparison: a few minutes
```

The [corpus guide](https://github.com/Shlok221B/yapkit/blob/main/corpus/README.md) explains the cases and how to add your own.

To hear the difference, [`examples/listen.py`](https://github.com/Shlok221B/yapkit/blob/main/examples/listen.py) saves the same replies before and after
yapkit as WAV files in `listen/`:

```bash
SARVAM_API_KEY=... SARVAM_TTS_MODEL=bulbul:v3 SARVAM_VOICE=ritu python examples/listen.py
```

## Supported providers

Set `provider` to the name shown:

| Part | Built in |
| --- | --- |
| Speech-to-text, `open_stt` | `sarvam`, `deepgram`, `soniox` |
| Voice, `open_tts` | `sarvam`, `elevenlabs`, `cartesia`, `deepgram`, `openai`, `vartalaap` |
| Model, `ProviderLLM` | `openai`, `groq`, `sarvam`, `google` (Gemini) |

Sarvam voices also accept `temperature` (bulbul:v3 and later), and `pitch` and `loudness` on models that support them.

<details>
<summary><b>Use your own speech-to-text, voice or model</b></summary>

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

A model object with only `async reply(messages) -> str` also works, without streaming.

</details>

## Connect the audio

A transport carries audio between the caller and the session, as 16 kHz mono PCM16.

| Transport | Use it for |
| --- | --- |
| `PCMTransport(play, flush=None)` | A sound card, a file or a test. Send audio in with `await transport.feed(pcm)` and end the call with `await transport.end()`. |
| `BrowserTransport(websocket)` | A web page on a websocket. Binary frames carry audio both ways, and text frames carry JSON state and transcript messages. Run `transport.pump()` beside `session.run()`. |
| `MulawTransport(send, clear)` | An 8 kHz mu-law phone media stream. Audio is resampled for you. You connect it to your phone provider's messages. |

For anything else, subclass `Transport` and implement `recv()`, `send_pcm(pcm)` and `clear()` (drop audio that hasn't
played). `send_json(payload)` and `hangup()` are optional.

## Tools

Let the agent look things up or take actions with plain Python functions:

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

Subclass `Agent` to add notes to every turn (`turn_notes`), refresh the prompt before a reply (`before_reply`), start a
lookup while the reply is still speaking (`on_tool_call`), or run tools your own way (`run_tools`, which can
`await turn.say("...")`).

## Settings

The defaults suit most calls. Start with `language` and `greeting`, and change the rest only when a call needs it.

<details>
<summary><b>All the main <code>SessionConfig</code> fields</b></summary>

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
| `ambience` | `"none"` | Room sound: `office`, `city` or `crowded`, from your own recordings (see the note below this table). |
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

The lines the session sends to the model (`wrap_up_note`, `deadline_goodbye`, `away_nudge`, ...) can be replaced with
your own wording. The full list is in [`config.py`](https://github.com/Shlok221B/yapkit/blob/main/src/yapkit/config.py).

</details>

To keep fixed lines (the greeting, fillers, the hello check) on disk so they play instantly, pass
`clip_cache=ClipCache("/var/cache/yapkit")` and a `voice_key=` that describes your voice to `VoiceSession`.

Room ambience recordings aren't included. Name your own `office-ambience.wav`, `city-ambience.wav` or
`crowded-room.wav` (16 kHz mono), then pass their folder to `yapkit.mixer.add_sound_dir()` or set the `YAPKIT_SOUNDS`
environment variable.

## Events

Follow a call as it happens. Pass `Events(on_turn_end=fn, ...)`, or subclass `Events`. A handler can be a plain function
or `async`.

<details>
<summary><b>All events</b></summary>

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

</details>

## Test your own agent

`yapkit.replay` plays a scripted caller against a real session, so you can test conversations without a phone:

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

Pass `vad=SileroVAD()` and `Speech(pcm=..., heard=...)` to replay recorded audio through the real models. There are more
examples in [`tests/test_session.py`](https://github.com/Shlok221B/yapkit/blob/main/tests/test_session.py).

## Project status

yapkit is in alpha, so things can change between releases. Turn timing, interruptions and listening words decide how
every call feels, and a release that changes any of them says so in the [changelog](https://github.com/Shlok221B/yapkit/blob/main/CHANGELOG.md).

- The Indian speech features cover Hindi, Hinglish, Marathi and Indian English. Other Indian languages aren't
  supported yet.
- On speakers without echo cancellation, the agent can hear itself.

## Contributing

Bug reports and fixes are welcome in [GitHub issues](https://github.com/Shlok221B/yapkit/issues). The most useful report
is a line that sounded wrong or a moment when the agent cut in, with what you expected instead. Leave out callers' real
names, numbers and addresses.

```bash
pip install -e ".[dev]"
pytest
```

If you change how a call behaves, add a case to [`corpus/`](https://github.com/Shlok221B/yapkit/tree/main/corpus) that shows it.

## License

yapkit is [MIT licensed](https://github.com/Shlok221B/yapkit/blob/main/LICENSE). It includes:

- Silero VAD, MIT License, Silero Team.
- Smart Turn v3.2, BSD 2-Clause License, Daily.
- Keyboard clips: "keyboard typing" by Anton, [freesound.org/s/137](https://freesound.org/s/137/), CC BY 4.0.

The full notices are in [`NOTICE`](https://github.com/Shlok221B/yapkit/blob/main/NOTICE) and next to each file in `src/yapkit/resources/`.
