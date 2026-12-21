# Calls that sound like an Indian person on the phone: design

Date: 21 December 2026. Scope: Hindi (and Hinglish), Marathi and Indian English, on Sarvam STT and TTS. No new
languages in this round.

## Approach

Rules and word lists applied while the reply streams, the way yapkit already works (listening words, `drop_repeat_ji`,
`spell_spoken_numbers`). No second model pass: rewriting each sentence with another model costs 200–500 ms a
sentence, which a caller hears more than any wording. Sarvam-only settings are passed through only when set.

## 1. What it says

- **Phone-speech style note** (`SessionConfig.spoken_style`, on by default). A second system message right after the
  agent's instructions, written once at the start of the call so the prompt cache is not disturbed. One block per
  language the session can speak (Hindi, Marathi, English): everyday Hinglish with Hindi grammar and English for the
  words people say in English; spoken, not written, Marathi; plain Indian English without "Absolutely!" or "Great
  question!". Short sentences, one idea each, no lists, markdown or emojis, numbers as a person reads them. The
  agent's own instructions win on any conflict.
- **Clean-up before the voice** (`yapkit.polish`), always on:
  - markdown, bullets, list numbers and emojis are removed (in `_speakable`, so every TTS path gets it);
  - a short list of written-only Hindi and Marathi words become their spoken form ("कृपया" dropped, "प्रतीक्षा
    कीजिए" → "रुकिए", "सहायता" → "मदद", "उपलब्ध" → "available", "क्षमा करें" → "sorry", "संपर्क" → "contact");
  - "Great question" and similar openers are dropped;
  - an opener the previous reply also used ("अच्छा,", "ठीक है,", "Sure,", "Got it,", "जी") is dropped, which
    generalizes `drop_repeat_ji`.

## 2. How it sounds

- **Codes read the Indian way**, in English digit words in all three languages: a 10-digit mobile in 5 + 5, a
  PIN code in 3 + 3, an OTP digit by digit, "double nine" and "triple five", "+91" as "plus nine one". Only runs of
  six or more digits, phone-formatted numbers, or a code right after "OTP", "PIN" or "code"; counts and years are
  left alone.
- **Dates**: "21/12" and "21/12/2026" (day first) become "21 December" in English, "21 दिसंबर" in Hindi and "21
  डिसेंबर" in Marathi.
- **Breathing room**: the silence a voice puts before each sentence is trimmed to about 30 ms (this also makes the
  first sound come sooner), and sentences are spaced by a natural, slightly varied pause (`SessionConfig.
  sentence_pause_ms`, 160 by default) instead of whatever the voice happened to leave. Voices that read a whole
  reply as one take (Cartesia) are left alone.
- **Pronunciations** (`SessionConfig.pronunciations`): `{"Skitre": "स्किट्रे"}` rewrites a word only in what the voice
  reads, never in the transcript.
- **Fillers** never play the same clip twice in a row.
- **Sarvam voice settings**: `pitch` and `loudness` (bulbul:v2) and `temperature` (v3 and later) are sent when set
  in the TTS config, and not otherwise.

## 3. Timing

- **Listening sounds** (`SessionConfig.listening_sounds`, off by default). When the caller has talked for 3.5 s or
  more and pauses mid-thought (the turn model or the words say they are not done), the agent makes one soft "हाँ",
  "अच्छा", "हम्म" ("हो", "बरं" in Marathi; "mm-hmm", "okay", "right" in English) about 0.45 s into the pause, at
  most once every 6 s. It plays on its own layer of the mixer, not as agent speech, so it never counts as a reply,
  is never interrupted or logged, and stops at once when the caller speaks again. Event `on_listening_sound`.
- **Thinking phrases keep the turn open**: a line ending in "क्या बोलते हैं", "क्या कहते हैं", "वो क्या है ना",
  "what do you call it" or "काय म्हणतात" is the caller searching for a word.
- **Romanized Hindi** ("mujhe order cancel karna hai") counts as Hindi when the recognizer writes Hindi in English
  letters (Sarvam's translit and codemix modes), so the agent replies in Hinglish instead of switching to English.

## Testing

- Unit tests for each text step (style note placement, clean-up, openers, codes, dates, pronunciations, romanized
  Hindi, thinking phrases), in the style of `tests/test_listening.py`.
- Session tests with the scripted replay for listening sounds (plays in a long pause, not in a short turn, not when
  off, never in the transcript) and sentence pauses.
- `examples/listen.py`: renders a set of Hindi, Marathi and English lines through the caller's own Sarvam voice,
  before and after, to WAV files, so the voice changes are judged by ear.
