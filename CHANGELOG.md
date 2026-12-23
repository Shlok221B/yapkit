# Changelog

## 0.1.3

How Indian the calls sound, as numbers:

- New: `yapkit.eval` and a seed corpus in `corpus/`. Run `python -m yapkit.eval run corpus/` to see:
  - how often a turn is cut off mid-thought, never ends, or a listening word, noise or real words over the agent are
    handled wrongly;
  - the end-of-turn delay;
  - whether amounts, phone numbers, dates, times, written Hindi and Marathi and markup reach the voice the way people
    say them.

  `--compare silence` plays the same calls with silence-only turn ends. Call cases can replay recorded 8 or 16 kHz
  phone audio through the real models. `baseline.json` records what passes, and `--baseline` fails when one of
  those cases regresses.

Fixed, as found by the eval. Turn-taking:

- A line ending in roman Marathi "ani" or "mhanje", or in an unfinished "…toh" / "…तो" ("agar kal nahi aaya toh"),
  keeps the turn open. Asked as a question ("…nahi aaya toh?") it still ends the turn.
- "ho na bara", "हो ना" and "हाँ ना" over the agent no longer stop it. "na" or "ना" on its own still does: it means
  "no".

What the voice reads:

- "10 am से 1 pm" was read "रात दस से एक बजे" (ten at night). Each end now gets its own part of the day: "सुबह दस से
  दोपहर एक बजे". A lone "10 am" in a Hindi or Marathi line is "सुबह दस बजे" ("सकाळी दहा वाजता").
- "Rs. 500" was split into two lines and read "Rs." and "500". The dot of "Rs." was also read as paise ("five hundred
  rupees and fifty paise"). Both are fixed, and a sentence no longer ends at "Dr." or "Mr.".
- "#45213" and a five-digit order, booking or ticket number are read digit by digit ("number four five two one
  three"). A four-digit number after "order" may be a year and stays as it is.
- "Absolutely" and "Certainly" are dropped as an opener when more follows.
- Swapping a written word no longer breaks the grammar: "आपका विवरण मिल गया" becomes "आपकी details मिल गई" (was "मिल
  गया"), and "आपकी पुष्टि हो गई" becomes "आपका confirmation हो गया" (was "आपकी confirm").
- Marathi dates and times are recognised from more of the sentence ("21/12 ला होईल" → "21 डिसेंबर").
- The first word of a line is no longer spelled as an unknown name just because it is capitalised: "Technician कल
  आएगा" was read "तेच्निकिअन". Before "जी", "sir" or "madam" ("Miyar जी") it still is.

Fillers that fit the moment:

- The sound before a slow answer follows what the caller said: "जी।" / "ठीक है।" after a number, a name or an answer
  to the agent's question, "ओह…" / "अरे…" after a problem ("order नहीं आया", "charged twice"), "हम्म" after a question,
  and nothing before answering a bare "हाँ", a thank you or a goodbye. Marathi ("हो.", "अरे…") and English ("Okay.",
  "Oh.") the same way. `on_filler` reports the kind.
- Filler clips are cut to their sound. The voice padded "हम्म।" with up to 0.45 s of silence on each side, so a
  filler often held the answer back by a second.
- No filler once the first sentence has gone to the voice: it would only push the answer back.
- After a "जी।" the reply doesn't also open with "अच्छा," or "जी,".
- "हम्म" still plays at most every other turn; "जी" and "ओह" play whenever they fit.
- A Hindi or Marathi call no longer turns English on a stock phrase ("Thank you so much", "okay sorry", "one minute
  please"): that switched the fillers to "Hmm", "Okay" and "Got it". A full English sentence still switches. Roman
  Hindi from recognition ("Kal delivery ho jayegi na?") now counts as Hindi.
- A short Devanagari line ("हम्म।", "ओह…", "अच्छा।") is never voiced with English pronunciation, even after the
  caller spoke English (Sarvam and Cartesia).

Hindi and Marathi the way people say them:

- Roman Hindi or Marathi from the model is read from Devanagari, with its English words kept in English letters:
  "Haan bilkul, aapki awaaz clear aa rahi hai" → "हाँ बिल्कुल, आपकी आवाज़ clear आ रही है", "Tumcha order udya yeil"
  → "तुमचा order उद्या येईल". Only a clearly roman Hindi or Marathi sentence changes, and only words on the list
  (about 500): an unknown Latin word stays as written instead of being guessed. The transcript keeps the original.
  The style note now also asks for Devanagari, with an example.
- More written words become spoken, by the sentence's language: सूचित करेंगे → बता देंगे, प्रदान करते हैं → देते हैं,
  "हम आपसे अनुरोध करते हैं कि" is dropped, पुष्टि → confirm, सुनिश्चित → पक्का, प्राप्त हो गया → मिल गया, असुविधा के
  लिए खेद है → तकलीफ़ के लिए sorry, यदि → अगर, आवश्यक → ज़रूरी, and about 30 more. Marathi gets Marathi: आवश्यक आहे →
  गरजेचं आहे, सूचित करू → कळवू, and Hindi-only swaps never touch a Marathi sentence.
- One house style for amounts: "₹1,250", "1250 रुपये", "बारह सौ पचास रुपये", "बाराशे पन्नास रुपये" and "साढ़े बारह सौ"
  forms are all said in Indian English ("twelve fifty rupees"). "₹2.5 लाख" was read "two rupees and fifty paise
  लाख"; it is now "two lakh fifty thousand rupees". Crore is said as crore.
- The per-turn language note no longer says "Reply in everyday Hinglish": models took that as Hindi in English
  letters. It now asks for Devanagari with English words in English letters. The caller's line, when recognition
  wrote it in English letters ("Boliye kya?"), and the agent's own sentences go into the history in Devanagari, so the
  model stops copying the roman script from earlier turns.
- About 300 Indian cities, neighbourhoods, states, first names and surnames are spelled for the voice by default
  ("हैदराबाद", "अंधेरी वेस्ट", "चटर्जी"). Words that are also English ("harsh", "kale") count as names only when
  capitalised.

## 0.1.2

How calls with Indian callers feel. Listening words and turn-taking:

- "umm", "अ…" or "अम्म" after a question no longer ends the turn: the caller is thinking, so the agent waits. A
  "हम्म" answers a yes/no question, but to "आपका number क्या है?" the turn model decides.
- A line ending in "means", "यानी", "जैसे" or a hesitation keeps the turn open, and so does half a phone number read
  out as words ("नौ आठ सात", "double nine eight").
- These no longer cut the agent off: "haanji", "ok sir", "yes madam", "हाँ हाँ बोलिए", "जी बताइए", "correct", and
  the listening words of Bengali, Gujarati, Punjabi, Odia, Tamil, Telugu, Kannada and Malayalam ("சரி", "సరే",
  "হ্যাঁ"). A "हेलो" while the greeting plays no longer stops it. Words in those scripts are now read whole.
- "नहीं सर", "ok madam" count as a short yes or no.
- "Say that again": "हैं?", "जी?", "क्या बोला?", "फिर से बताइए", "come again", "पुन्हा सांगा". Can't hear:
  "आवाज़ टूट रही है", "voice cutting".
- After "anything else?", "नहीं बस", "बस हो गया" and "nothing, thanks" close the call; "और कोई" counts as asking it.
- New: the caller asks the agent to hold ("एक मिनट रुकिए", "hold on, let me check", "थांबा"). The agent says a
  short okay with no thinking filler, skips the "हैलो? आवाज़ आ रही है?" check, and asks once, gently, after
  `hold_wait` seconds (45). Event `on_caller_hold(text)`; the line is `SessionConfig.hold_nudge`.

How the agent talks and sounds:

- A short phone-speech style note follows the agent's instructions: everyday Hinglish, spoken Marathi, plain Indian
  English, short sentences, no lists. `SessionConfig.spoken_style` (on) turns it off.
- Before the voice reads a line: "कृपया", "प्रतीक्षा करें", "सहायता", "उपलब्ध", "क्षमा करें", "संपर्क" become what
  people say ("एक मिनट रुकिए", "मदद", "available", "sorry", "contact"); markdown, list markers and emojis go; "Great
  question!" goes; an opener the previous reply also used ("अच्छा,", "ठीक है,", "Sure,") is dropped.
- Phone numbers, PIN codes, OTPs and long codes are read as grouped English digit words with "double" and "triple"
  ("nine eight seven six five, four three two one zero"); "21/12" is "21 December" ("21 दिसंबर", "21 डिसेंबर").
- The silence a voice puts before each sentence is trimmed to 30 ms, so the first sound comes sooner, and sentences
  get a natural pause (`sentence_pause_ms`, 160). Voices that read a whole reply in one take are left alone.
- Thinking fillers and "one moment" lines never play the same clip twice in a row.
- `SessionConfig.pronunciations` changes how the voice says a word without changing the transcript.
- Sarvam TTS passes `pitch`, `loudness` and `temperature` from its config when they are set.

Turn-taking:

- New, off by default: `listening_sounds`. A soft "हाँ" / "अच्छा" / "mm-hmm" when the caller pauses mid-thought
  after talking a while. Event `on_listening_sound(text, language)`.
- "क्या बोलते हैं", "वो क्या है ना", "what do you call it", "काय म्हणतात" at the end of a line keep the turn open.
- Hindi written in English letters ("mujhe order cancel karna hai") counts as Hindi, so the agent stays in Hinglish.

Speed:

- Deepgram, ElevenLabs and OpenAI voices (and Sarvam's REST fallback) reuse one kept-alive connection instead of
  opening a new one for every sentence, and Deepgram's is opened when the call starts. From India each new
  connection to Deepgram cost 0.6-0.8 s before the first audio of every sentence (measured: about 1.0 s a sentence
  before, 0.35-0.4 s after).
- Deepgram recognition sends a KeepAlive when no audio has gone out for a few seconds. Audio is sent only during the
  caller's turns, and Deepgram closes the socket after about 10 s without any.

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
