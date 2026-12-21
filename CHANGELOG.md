# Changelog

## Unreleased

- Deepgram TTS asks for raw PCM (`container=none`) and drops a WAV header if one still arrives. The default WAV
  header was played as audio, which clicked at the start of every line.

## 0.1.1

Package details only: lists the authors and links the GitHub repo. No change to how calls behave.

## 0.1.0

First release. The voice session from a production phone and browser agent, as a library:

- Silero VAD with a background-voice filter; Smart Turn v3.2 end of turn combined with the words heard (English,
  Hindi, Marathi).
- Barge-in with pause, stop or resume; listening words ("haan", "hmm") that don't cut the agent; heard-text history.
- Preemptive replies, thinking fillers, "one moment" lines, room ambience and keyboard sounds.
- Greeting, goodbye and hang-up, hello check, away timeout, time limit, per-turn timings.
- Transports for raw PCM, a browser websocket and 8 kHz mu-law phone audio; Sarvam, Deepgram, Soniox, Cartesia,
  ElevenLabs, OpenAI, Vartalaap, Groq and Gemini clients.
- `yapkit.replay` to test turn-taking against a scripted call.
