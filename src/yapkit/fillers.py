"""How a call sounds natural: thinking fillers, "one moment" lines, listening words, goodbye detection,
language detection for Hindi, Marathi and English, and numbers spelled out for the voice.

Nothing here knows about a product or a prompt; these are the pieces of a phone conversation every agent needs.
"""

from __future__ import annotations

import re
from collections.abc import AsyncIterable, AsyncIterator

from .polish import _MARATHI as _MARATHI_SENTENCE
from .polish import _word

# Native script for Indic languages gives the most natural TTS prosody.
FILLERS: dict[str, dict[str, list[str]]] = {
    "en": {"ack": ["Got it,", "Right,", "Okay,", "Sure,", "Ah, I see,", "Makes sense,"],
           "fillers": ["um", "uh", "you know", "I mean", "hmm", "well", "so"],
           # Played before any answer, so only a hesitation: "one sec" promises a lookup that may not come. Each is
           # one short sound: a two-word filler takes a second, about as long as the answer it covers for.
           "thinking": ["Hmm.", "Umm."],
           # Before answering a detail or an answer to the agent's question ("my number is ...").
           "noted": ["Okay.", "Got it."],
           # Before answering a problem ("my order never came").
           "sorry": ["Oh.", "Oh, okay."],
           # Said while the agent looks something up (an order, a slot), so the line isn't silent meanwhile.
           "wait": ["One moment, let me check.", "Just a second, I'm checking that."],
           # Soft sounds in the caller's pauses while they're still talking (SessionConfig.listening_sounds).
           "listen": ["Mm-hmm.", "Okay.", "Right."]},
    # No "जी" in these: replies already open with it out of habit, and callers (Andes, 3 Dec 2026) heard it on
    # almost every turn.
    "hi": {"ack": ["अच्छा,", "ठीक है,", "हाँ,", "okay,"],
           # No "तो" or "वैसे": the rules forbid opening a reply with them.
           "fillers": ["अम्म", "मतलब", "देखिए"],
           # No "अच्छा" here: the reply that follows often opens with one, and "अच्छा… अच्छा" sounds broken. No
           # "एक second" either: the rules allow it only with a lookup, and that has its own wait lines.
           "thinking": ["हम्म।", "हम्म्…", "अम्म…"],
           "noted": ["जी।", "ठीक है।"],
           "sorry": ["ओह…", "अरे…"],
           # "We" forms, so they suit a male or a female voice.
           "wait": ["एक second, check करते हैं।", "एक मिनट, देख के बताते हैं।"],
           "listen": ["हाँ।", "अच्छा।", "हम्म।", "जी।"]},
    "bn": {"ack": ["আচ্ছা,", "হ্যাঁ,", "ঠিক আছে,"], "fillers": ["মানে", "আসলে", "তো"],
           "thinking": ["হুম, এক মিনিট।", "আচ্ছা, দেখছি।"]},
    "ta": {"ack": ["சரி,", "ஆமா,", "ஓகே,"], "fillers": ["அதாவது", "பாருங்க", "அப்புறம்"],
           "thinking": ["ம்ம், ஒரு நிமிஷம்.", "சரி, பார்க்கிறேன்."]},
    "te": {"ack": ["సరే,", "అవును,", "ఓకే,"], "fillers": ["అంటే", "చూడండి", "మరి"],
           "thinking": ["హ్మ్, ఒక్క నిమిషం.", "సరే, చూస్తాను."]},
    "kn": {"ack": ["ಸರಿ,", "ಹೌದು,"], "fillers": ["ಅಂದ್ರೆ", "ನೋಡಿ"], "thinking": ["ಹ್ಮ್, ಒಂದು ನಿಮಿಷ."]},
    "ml": {"ack": ["ശരി,", "അതെ,"], "fillers": ["അതായത്", "നോക്കൂ"], "thinking": ["ഹ്മ്, ഒരു നിമിഷം."]},
    "mr": {"ack": ["बरं,", "हो,", "ठीक आहे,"], "fillers": ["म्हणजे", "बघा", "तर"], "thinking": ["हम्म.", "अम्म…"],
           "noted": ["हो.", "बरं."], "sorry": ["अरे…", "ओह…"],
           "wait": ["एक मिनिट हं, बघूया.", "एक मिनिट, चेक करून सांगू."],
           "listen": ["हो.", "बरं.", "हम्म."]},
    "gu": {"ack": ["સારું,", "હા,"], "fillers": ["એટલે", "જુઓ"], "thinking": ["હમ્મ, એક મિનિટ."]},
    "pa": {"ack": ["ਠੀਕ ਹੈ,", "ਹਾਂ ਜੀ,"], "fillers": ["ਮਤਲਬ", "ਦੇਖੋ"], "thinking": ["ਹੰਮ, ਇੱਕ ਮਿੰਟ."]},
    "od": {"ack": ["ଠିକ ଅଛି,", "ହଁ,"], "fillers": ["ମାନେ"], "thinking": ["ହମ୍, ଗୋଟେ ମିନିଟ୍।"]},
    "es": {"ack": ["Vale,", "Claro,", "Entiendo,"], "fillers": ["eh", "pues", "o sea", "bueno"],
           "thinking": ["Mmm, a ver.", "Bueno, un segundo."]},
    "fr": {"ack": ["D'accord,", "Je vois,", "Ah oui,"], "fillers": ["euh", "bon", "alors", "enfin"],
           "thinking": ["Euh, voyons voir.", "Hmm, une seconde."]},
    "de": {"ack": ["Okay,", "Verstehe,", "Alles klar,"], "fillers": ["ähm", "also", "naja"],
           "thinking": ["Hmm, Moment mal.", "Also, lass mich kurz sehen."]},
    "pt": {"ack": ["Certo,", "Entendi,", "Ah, sim,"], "fillers": ["é", "tipo", "então"],
           "thinking": ["Hmm, deixa eu ver.", "Então, um segundo."]},
}


# Appended to a reply the caller cut off, in the LLM history only (the transcript keeps the clean text).
CUT_OFF_MARK = " —"

# Short caller turns that mean "I didn't catch / follow that". Models tend to read a lone "sorry" as an apology
# ("कोई बात नहीं") and carry on, so these get an explicit nudge.
# A turn made only of these words, with at least one from the first set, is a "say again?" in any mix of
# scripts ("Sorry क्या", "हाँ क्या?", "hello hello"). A bare "जी" or "हाँ" is an answer, not a request.
_REPEAT_CUES = {
    "sorry", "pardon", "what", "hello", "huh", "excuse", "kya", "kaay",
    "क्या", "सॉरी", "हेलो", "हैलो", "हलो", "काय",
}
_REPEAT_FILLER = {
    "excuse", "me", "come", "again", "did", "you", "say", "bola", "kaha", "haan", "ji", "madam", "sir", "ma", "am",
    "जी", "हाँ", "हां", "बोला", "बोले", "बोलीं", "कहा", "म्हणालात", "मैडम", "सर",
}
_REPEAT_PHRASES = (
    "समझ नहीं", "समझा नहीं", "समझी नहीं", "नहीं समझ", "नहीं समझा", "सुनाई नहीं", "नहीं सुनाई", "आवाज़ नहीं",
    "आवाज नहीं", "आवाज़ कट", "आवाज कट", "फिर से बोल", "दोबारा बोल", "क्या बोल रहे", "क्या बोल रही",
    "क्या बात कर रहे", "क्या बात कर रही", "कळलं नाही", "ऐकू येत नाही",
    "क्या बोला", "क्या बोले", "क्या बोलीं", "क्या कहा", "फिर से बताइए", "फिर से बताओ", "फिर से बताइये", "दोबारा बता",
    "एक बार और बोल", "एक बार और बता", "एक बार फिर से", "phir se bolo", "phir se boliye", "phir se batao",
    "phir se bataiye", "dobara bolo", "dobara bataiye", "kya bola", "kya kaha", "पुन्हा सांगा", "परत सांगा",
    "पुन्हा एकदा", "काय म्हणालात", "काय बोललात",
    "didn't get", "didn't catch", "did not get", "can't hear", "cannot hear", "not clear", "say that again",
    "say again", "repeat", "samajh nahi", "samjha nahi", "sunai nahi", "awaz nahi", "come again", "what was that",
    "what did you say", "once more", "one more time",
)
# A one-word "हैं?" or "जी?" with a question mark is "pardon?", the way "huh?" is in English.
_PARDON_WORDS = {"हैं", "हैँ", "हं", "जी", "hain", "huh", "ji", "kya", "क्या", "काय", "what", "sorry", "pardon"}
# Letters of every Indian script, with their vowel signs, but not the danda "।".
_WORD_RE = re.compile(r"[\w\u0900-\u0963\u0966-\u0D7F\u200C\u200D]+")

_CANT_HEAR_PHRASES = (
    "आवाज़ नहीं", "आवाज नहीं", "आवाज़ कट", "आवाज कट", "सुनाई नहीं", "नहीं सुनाई", "ऐकू येत नाही",
    "can't hear", "cannot hear", "can not hear", "not audible", "awaz nahi", "aawaz nahi", "sunai nahi",
    "voice is breaking", "voice breaking", "आवाज़ टूट", "आवाज टूट", "आवाज़ कटिंग", "आवाज कटिंग", "आवाज़ साफ़ नहीं",
    "आवाज साफ नहीं", "आवाज़ कम आ", "आवाज कम आ", "voice cutting", "voice is cutting", "cutting हो रही",
    "आवाज तुटत", "आवाज येत नाही", "awaz toot", "awaz kat", "voice not clear", "voice clear नहीं",
)
_HELLO_WORDS = {"hello", "helo", "hallo", "हेलो", "हैलो", "हलो"}


def _words(text: str) -> str:
    """Lower-case words joined by single spaces ("can't" becomes "can t"); phrases are matched in this form."""
    return " ".join(_WORD_RE.findall((text or "").lower()))


def is_cant_hear(text: str) -> bool:
    """True when the caller says they can't hear the agent ("हेलो हेलो, आवाज़ नहीं आ रही")."""
    words = _WORD_RE.findall((text or "").lower())
    if not words or len(words) > 18:
        return False
    joined = " ".join(words)
    if any(_words(phrase) in joined for phrase in _CANT_HEAR_PHRASES):
        return True
    # "hello? hello?" said twice or more is a line check, not a greeting.
    return sum(w in _HELLO_WORDS for w in words) >= 2 and len(words) <= 4


CANT_HEAR_INSTRUCTION = (
    "The caller says they can't hear you. Don't repeat your last answer. Say only a few words to check the line "
    "(\"Hello, अब आवाज़ आ रही है?\" or \"Hello, can you hear me now?\" in their language) and wait for them."
)

REPEAT_INSTRUCTION = (
    "The caller didn't hear or didn't follow your last line. This is not an apology and not an answer, so don't "
    "move on: say the same point again in fewer and simpler words. If they seem unsure who you are or why you're "
    "calling, say that plainly in one sentence first."
)


# A reply that opens with "thank you" before getting to the point ("अच्छा, thank you sir। क्या करवाना था?").
# Models do this out of habit however the prompt is worded; on a call it sounds scripted.
_REFLEX_THANKS = re.compile(
    r"^\s*(?:(?:अच्छा|ओके|okay|ok|जी|हाँ|हां|ठीक है)\s*[,।.!]?\s*)?"
    r"(?:thank\s*you|thanks|धन्यवाद|शुक्रिया|थैंक\s*यू)"
    r"(?:[\s,]*(?:so\s+much|very\s+much|sir|madam|ma'am|ji|जी|सर|मैडम)(?![^\W\u0964\u0965]|[\u0900-\u0963\u0966-\u097F]))*\s*[,।.!]*\s*",
    re.IGNORECASE,
)
_CLOSING = re.compile(r"\b(?:bye|goodbye)\b|बाय|अलविदा", re.IGNORECASE)


async def drop_reflex_thanks(sentences: AsyncIterable[str]) -> AsyncIterator[str]:
    """Remove a "thank you" that opens a reply, unless the reply is a goodbye."""
    held = ""
    first = True
    async for sentence in sentences:
        if first:
            first = False
            match = _REFLEX_THANKS.match(sentence)
            if match and not _CLOSING.search(sentence):
                rest = sentence[match.end():].strip()
                if not rest:
                    held = sentence  # only thanks so far: keep it if nothing follows (then it is the closing)
                    continue
                sentence = rest[0].upper() + rest[1:]
        elif held:
            if _CLOSING.search(sentence):
                yield held
            held = ""
        yield sentence
    if held:
        yield held


# A reply that opens with "जी" right after one that also did ("जी, बताइए।" turn after turn). The prompt asks for
# fewer; this catches the habit when the model keeps it anyway.
# Only the word "जी" (optionally "जी हाँ"), not a word that starts with it ("जीतू", "जीवन").
_JI_OPENER = re.compile(r"^\s*जी(?:\s+(?:हाँ|हां))?(?=$|[\s,।.!?])[\s,।.!]*")


def opens_with_ji(text: str) -> bool:
    return bool(_JI_OPENER.match(text or ""))


async def drop_repeat_ji(sentences: AsyncIterable[str], previous: str) -> AsyncIterator[str]:
    """Remove a "जी" that opens this reply when the previous reply opened with one too."""
    repeat = opens_with_ji(previous)
    held = ""
    first = True
    async for sentence in sentences:
        if first:
            first = False
            if repeat and opens_with_ji(sentence):
                rest = sentence[_JI_OPENER.match(sentence).end():].strip()
                if not rest:
                    held = sentence  # a bare "जी।": keep it only if nothing else follows
                    continue
                sentence = rest
        elif held:
            held = ""
        yield sentence
    if held:
        yield held


# ---- Ending the call once both sides are done -------------------------------------------------------------------
# The agent's "anything else?". A bare "नहीं, ठीक है" after it means the caller is finished.
_ANYTHING_ELSE = (
    "और कुछ", "कुछ और", "aur kuch", "kuch aur", "anything else", "something else", "any other", "anything more",
    "और कोई", "कोई और", "और किसी", "aur koi", "koi aur", "आणखी काही", "अजून काही", "बाकी काही",
)
# Said by the caller, these end the conversation whatever came before.
_CALLER_FAREWELLS = (
    "bye", "good bye", "goodbye", "बाय", "अलविदा", "रखता हूँ", "रखता हूं", "रखती हूँ", "रखती हूं", "रखते हैं",
    "rakhta hu", "rakhti hu", "ठेवतो", "ठेवते", "take care", "good night", "गुड नाइट",
)
_DONE_PHRASES = (
    "इतना ही", "बस इतना", "बस यही", "इतनाही", "itna hi", "itna hi tha", "bas itna", "बाकी कुछ नहीं", "और कुछ नहीं",
    "कुछ और नहीं", "aur kuch nahi", "that's it", "that's all", "that is it", "that is all", "nothing else",
    "nothing more", "no that's fine", "all good", "एवढंच", "एवढेच", "इतकंच", "बाकी काही नाही", "आणखी काही नाही",
    "अजून काही नाही",
)
# Words that make up a bare "no / fine / thanks" reply ("नहीं Madam, ठीक है", "no no thank you").
_NO_THANKS_CORE = {
    "नहीं", "नही", "ना", "nahi", "nahin", "no", "nope", "नाही", "nako", "नको", "thank", "thanks", "धन्यवाद",
    "शुक्रिया", "थैंक", "थैंक्स", "fine", "done", "nothing", "बस", "bas", "बास",
}
_ACK_WORDS = {
    # English and Hinglish
    "ok", "okay", "okk", "thank", "thanks", "you", "yes", "yeah", "fine", "good", "great", "sure", "bye", "goodbye",
    "take", "care", "night", "day", "nice", "have", "a", "see", "ya", "so", "much", "madam", "mam", "ma", "am", "maam",
    "sir", "ji", "haan", "han", "ha", "theek", "thik", "hai", "accha", "acha", "chalo", "hmm", "hm", "done", "all",
    "right", "alright", "perfect", "cool", "namaste",
    # Hindi
    "ठीक", "है", "हैं", "जी", "हाँ", "हां", "अच्छा", "चलो", "चलिए", "थैंक", "यू", "थैंक्स", "बाय", "धन्यवाद",
    "शुक्रिया", "मैम", "मैडम", "सर", "ओके", "हम्म", "नमस्ते", "बिल्कुल", "बढ़िया", "गया", "गई", "ho", "gaya",
    "bhaiya", "भैया", "बस", "bas",
    # Marathi
    "हो", "आहे", "बरं", "चालेल", "ठेवते", "ठेवतो",
}
# A lone "नहीं" after a goodbye can mean "wait", so negatives count only as an answer to "anything else?".
_REQUEST_CUES = ("?", "दीजिए", "दीजिये", "करिए", "बताइए", "बताओ", "भेज", "please", "can you", "could you", "द्या")


def _has_phrase(joined: str, phrases) -> bool:
    padded = f" {joined} "
    return any(f" {_words(p)} " in padded for p in phrases)


def asked_anything_else(agent_text: str) -> bool:
    """True when the agent's line asks whether the caller needs anything more."""
    joined = _words(agent_text)
    return bool(joined) and "?" in (agent_text or "") and _has_phrase(joined, _ANYTHING_ELSE)


def caller_is_done(text: str, agent_last: str = "") -> bool:
    """True when the caller says the conversation is over: a goodbye, "बस इतना ही था", or a plain "no, thanks" to the
    agent's "anything else?". A short turn that still asks for something is not a goodbye."""
    joined = _words(text)
    words = joined.split()
    if not words or len(words) > 12:
        return False
    raw = (text or "").lower()
    if any(cue in raw for cue in _REQUEST_CUES):
        return False
    if _has_phrase(joined, _CALLER_FAREWELLS):
        return True
    if _has_phrase(joined, _DONE_PHRASES) and "इतना ही नहीं" not in joined:
        return True
    return (
        asked_anything_else(agent_last) and set(words) <= _ACK_WORDS | _NO_THANKS_CORE
        and bool(set(words) & _NO_THANKS_CORE)
    )


# A caller describing something gone wrong: the first sound back is "ओह…", not "हम्म".
_PROBLEM_PHRASES = (
    # Hindi and Hinglish
    "नहीं आया", "नहीं आई", "नहीं आए", "नहीं मिला", "नहीं मिली", "नहीं मिले", "नहीं हुआ", "नहीं हुई", "नहीं हो रहा",
    "नहीं हो रही", "नहीं चल रहा", "नहीं चल रही", "काम नहीं", "खराब", "ख़राब", "गलत", "ग़लत", "परेशान", "परेशानी",
    "शिकायत", "दिक्कत", "समस्या", "टूटा", "टूटी", "टूट गया", "कट गया", "कट गए", "कट गई", "धोखा", "प्रॉब्लम",
    "प्रोब्लम", "प्रॉब्लेम", "रिफंड", "डैमेज", "nahi aaya", "nahi aayi", "nahi mila", "nahi mili", "nahi hua",
    "kharab", "galat", "pareshan", "dikkat", "kat gaya",
    # Marathi
    "आलं नाही", "आला नाही", "आली नाही", "मिळालं नाही", "मिळाला नाही", "मिळाली नाही", "झालं नाही", "चालत नाही",
    "चुकीचं", "चुकीचा", "त्रास", "तक्रार", "अडचण",
    # English
    "not working", "doesn't work", "does not work", "didn't get", "did not get", "haven't received",
    "have not received", "not received", "never received", "never came", "still waiting", "wrong", "broken",
    "damaged", "problem", "issue", "complaint", "charged twice", "double charged", "refund", "scam", "fraud", "delayed",
    "late", "देर", "लेट",
)
_THANKS_WORDS = {"thank", "thanks", "धन्यवाद", "शुक्रिया", "थैंक", "थैंक्स", "आभार", "थँक्यू", "थँक्स"}
_QUESTION_WORDS = {
    "what", "how", "when", "where", "why", "who", "which", "क्या", "कैसे", "कैसा", "कैसी", "कब", "कितना", "कितनी", "कितने", "क्यों", "कौन", "कहाँ", "कहां", "किधर",
    "kya", "kaise", "kab", "kitna", "kitni", "kyun", "kyon", "kaun", "kahan", "काय", "कसं", "कसा", "कशी", "कधी", "किती",
    "कोण", "कुठे", "कुठं", "कोणता", "कोणती",
}
# "Can you…", "is it…": English asks with the verb first; inside a sentence these words are statements.
_ASKING_VERBS = {"can", "could", "will", "would", "should", "is", "are", "do", "does", "did", "have", "has"}
_DIGITS = re.compile(r"\d{3,}")


def reaction(text: str, agent_last: str = "") -> str:
    """The sound a person makes before answering this turn, by what it says: "sorry" for a problem ("ओह…"), "noted"
    for a detail given or an answer to the agent's question ("जी।"), "thinking" for a question or a longer thought
    ("हम्म…"), and "" when the answer should simply come (a bare "हाँ", a thank you, a goodbye)."""
    joined = _words(text)
    words = joined.split()
    if not words or caller_is_done(text, agent_last):
        return ""
    if _has_phrase(joined, _PROBLEM_PHRASES):
        return "sorry"
    if set(words) & _THANKS_WORDS or set(words) <= _ACK_WORDS | _NO_THANKS_CORE:
        return ""  # "हाँ जी", "ok thank you": the reply is the answer, a sound first only delays it
    question = ("?" in text or bool(set(words) & _QUESTION_WORDS) or words[0] in _ASKING_VERBS
                or joined.endswith((" ना", " na", " का")))
    if _DIGITS.search(text) or ("?" in (agent_last or "") and not question):
        return "noted"
    if question or len(words) >= 4:
        return "thinking"
    return ""


# English that Hindi and Marathi speakers use inside their own language: polite words, yes and no, fillers.
_STOCK_ENGLISH = _ACK_WORDS | _NO_THANKS_CORE | {
    "please", "sorry", "so", "much", "very", "really", "actually", "wait", "one", "minute", "second", "hello", "hi",
    "excuse", "me", "no", "problem", "welcome", "got", "it", "understood", "correct", "exactly", "same", "ok", "na",
}


def is_stock_english(text: str) -> bool:
    """Only English set phrases ("Thank you so much", "okay sorry", "one minute please"): not a switch to English."""
    words = _words(text).split()
    return bool(words) and set(words) <= _STOCK_ENGLISH


def is_goodbye_ack(text: str) -> bool:
    """A reply to the agent's goodbye that only says bye back ("ok bye", "थैंक यू मैम", "हाँ जी"): hang up on it."""
    words = _words(text).split()
    return bool(words) and len(words) <= 7 and (set(words) <= _ACK_WORDS or _has_phrase(" ".join(words), _CALLER_FAREWELLS))


# The agent's own goodbye, when the model says it but forgets to call end_call.
_AGENT_FAREWELL = re.compile(
    r"\b(?:bye|goodbye|good\s*night|take\s+care|have\s+a\s+(?:nice|good|great)\s+day)\b|बाय|अलविदा|"
    r"दिन\s+शुभ|शुभ\s+दिन|शुभ\s+रात्रि|गुड\s*नाइट",
    re.IGNORECASE,
)


def is_agent_farewell(text: str) -> bool:
    """True when the agent's reply ends the conversation: its last sentence says bye and nothing is asked."""
    text = (text or "").strip()
    if not text or "?" in text:
        return False
    last = re.split(r"(?<=[.!।])\s+", text)[-1]
    return bool(_AGENT_FAREWELL.search(last))


CALLER_DONE_INSTRUCTION = (
    "The caller has said they're done. Don't ask whether they need anything else and don't repeat all the details. "
    "If their last line also asks something (\"order confirm हो गया है ना?\"), first answer it truthfully in a few "
    "words from what the tools returned in this call (a request that was only recorded is \"request मिल गई है, team "
    "confirm करेगी\", not confirmed). Then say goodbye in their language with the closing line your instructions give, "
    "word for word if they give one, otherwise \"ठीक है, thank you, bye\". Call end_call in this same reply."
)



def is_repeat_request(text: str) -> bool:
    """True when the caller is asking to hear the last thing again rather than answering it."""
    words = _WORD_RE.findall(text.lower())
    if not words or len(words) > 14:
        return False
    if len(words) <= 4 and set(words) & _REPEAT_CUES and set(words) <= _REPEAT_CUES | _REPEAT_FILLER:
        return True
    if len(words) == 1 and words[0] in _PARDON_WORDS and "?" in text:
        return True
    joined = " ".join(words)
    return any(_words(phrase) in joined for phrase in _REPEAT_PHRASES)



# ---- The caller asks the agent to wait ("एक मिनट रुकिए, देखता हूँ") ----------------------------------------------
# They've gone to find an order number or ask someone at home. A person says "जी, ज़रूर" and waits, without a
# "हैलो? आवाज़ आ रही है?" six seconds later.
_HOLD_PHRASES = (
    "एक मिनट", "एक मिनिट", "एक min", "एक सेकंड", "एक second", "दो मिनट", "ek minute", "ek min", "ek minit",
    "ek second", "ek sec", "do minute", "one minute", "one min", "one second", "one sec", "a minute", "a second",
    "a sec", "hold on", "please hold", "hold please", "wait", "रुकिए", "रुकिये", "रुको", "रुक", "ruko", "rukiye",
    "rukiyega", "रुकिएगा", "थांबा", "थांब", "thamba", "होल्ड", "hold",
)
# The rest of a hold request: who is checking and what for. A word outside this ("wait, I didn't order that") makes
# it something else.
_HOLD_FILL = {
    "हाँ", "हां", "जी", "हाँजी", "ok", "okay", "ओके", "please", "प्लीज़", "प्लीज", "just", "ज़रा", "जरा", "zara",
    "थोड़ा", "थोडा", "thoda", "सा", "sa", "मैं", "main", "मी", "i", "me", "let", "will", "ll", "am", "देखता",
    "देखती", "देख", "dekhta", "dekhti", "dekh", "check", "checking", "करता", "करती", "करके", "karta", "karti", "kar",
    "कर", "हूँ", "हूं", "hu", "hoon", "हूँजी", "निकालता", "निकालती", "nikalta", "nikalti", "ढूंढता", "ढूंढती", "ढूँढता",
    "ढूँढती", "बताता", "बताती", "batata", "batati", "लाता", "लाती", "लेता", "लेती", "पूछता", "पूछती", "बघतो", "बघते",
    "सांगतो", "सांगते", "विचारतो", "विचारते", "हं", "haan", "ji", "sir", "madam", "mam", "maam", "सर", "मैडम", "मैम",
    "bhaiya", "भैया", "see", "look", "find", "get", "it", "that", "ask", "line", "on", "the", "for", "बस", "bas", "अभी",
    "abhi", "आपको", "aapko", "बताता", "number", "नंबर", "order", "ऑर्डर", "details", "डिटेल्स",
} | {w for phrase in _HOLD_PHRASES for w in _WORD_RE.findall(phrase.lower())}


def is_hold_request(text: str) -> bool:
    """True when the caller only asks the agent to wait ("एक मिनट रुकिए", "hold on, let me check", "थांबा हं")."""
    raw = (text or "").lower()
    words = _WORD_RE.findall(raw)
    if not words or len(words) > 10 or "?" in raw or any(ch.isdigit() for ch in raw):
        return False
    joined = " ".join(words)
    return _has_phrase(joined, _HOLD_PHRASES) and set(words) <= _HOLD_FILL


HOLD_INSTRUCTION = (
    "The caller asked you to wait a moment while they check or fetch something. Reply with only a very short okay "
    "in their language (\"हाँ, ज़रूर।\", \"जी, आराम से।\", \"हो, नक्की.\" or \"Sure, take your time.\") and wait. "
    "Don't ask anything and don't add anything else."
)


_ORDINAL_WORDS = [
    "", "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth",
    "eleventh", "twelfth", "thirteenth", "fourteenth", "fifteenth", "sixteenth", "seventeenth", "eighteenth",
    "nineteenth", "twentieth", "twenty-first", "twenty-second", "twenty-third", "twenty-fourth", "twenty-fifth",
    "twenty-sixth", "twenty-seventh", "twenty-eighth", "twenty-ninth", "thirtieth", "thirty-first",
]
_ORDINAL_RE = re.compile(r"(?<![0-9A-Za-z])(\d{1,2})(st|nd|rd|th)(?![0-9A-Za-z])", re.IGNORECASE)
_PARTIAL_TAIL_RE = re.compile(r"\d+[A-Za-z]{0,2}$")


def _ordinal_word(match: re.Match) -> str:
    n = int(match.group(1))
    return _ORDINAL_WORDS[n] if 1 <= n < len(_ORDINAL_WORDS) else match.group(0)


def spell_ordinals(text: str) -> str:
    """Indic TTS voices garble "4th"; "fourth" is read correctly everywhere."""
    return _ORDINAL_RE.sub(_ordinal_word, text)


_ONES = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen",
]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
_DIGIT_NAMES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
# Only ₹ / Rs / INR amounts. Bare digits ("शाम 6 से 10") and Hindi counts stay as written.
_RUPEE_RE = re.compile(r"(?:₹|Rs\.?|INR)\s*(\d{1,3}(?:,\d{2,3})+|\d+)(?:\.\d+)?", re.IGNORECASE)


def _under_hundred(n: int) -> str:
    if n < 20:
        return _ONES[n]
    tens, ones = divmod(n, 10)
    return _TENS[tens] if ones == 0 else f"{_TENS[tens]} {_ONES[ones]}"


def _amount_words(n: int) -> str:
    """Spoken Indian English: 59 → fifty nine, 249 → two forty nine, 1540 → fifteen forty, 206 → two hundred and
    six (the short form would be "two six", which a caller hears as twenty six)."""
    if n < 0:
        return "minus " + _amount_words(-n)
    if n < 100:
        return _under_hundred(n)
    if n < 1000:
        hundreds, rest = divmod(n, 100)
        if rest == 0:
            return f"{_ONES[hundreds]} hundred"
        if rest < 10:
            return f"{_ONES[hundreds]} hundred and {_ONES[rest]}"
        return f"{_ONES[hundreds]} {_under_hundred(rest)}"
    if n < 10000:
        if n % 1000 == 0:
            return f"{_under_hundred(n // 1000)} thousand"
        top, rest = divmod(n, 100)
        if rest == 0:
            return f"{_under_hundred(top)} hundred"
        if rest < 10:
            thousands, below = divmod(n, 1000)
            return f"{_ONES[thousands]} thousand " + (
                f"{_ONES[below // 100]} hundred and {_ONES[rest]}" if below >= 100 else f"and {_ONES[rest]}")
        return f"{_under_hundred(top)} {_under_hundred(rest)}"
    if n < 100000:
        thousands, rest = divmod(n, 1000)
        if rest == 0:
            return f"{_under_hundred(thousands)} thousand"
        return f"{_under_hundred(thousands)} thousand {_amount_words(rest)}"
    if n < 10_000_000:
        lakhs, rest = divmod(n, 100000)
        head = f"{_amount_words(lakhs)} lakh"
        return head if rest == 0 else f"{head} {_amount_words(rest)}"
    crores, rest = divmod(n, 10_000_000)
    head = f"{_amount_words(crores)} crore"
    return head if rest == 0 else f"{head} {_amount_words(rest)}"


def _parse_int(raw: str) -> int:
    return int(raw.replace(",", ""))


def _digit_words(raw: str) -> str:
    return " ".join(_DIGIT_NAMES[int(ch)] for ch in raw if ch.isdigit())


# "89 रुपये", "1,745 rupees", "249 Rs": digits before a rupee word are an amount too. The Hindi voice reads the digits
# as a Hindi number (नवासी), which a caller who asked for English can't follow.
_RUPEE_SUFFIX_RE = re.compile(
    r"(?<![\d.,])(\d{1,3}(?:,\d{2,3})+|\d+)(\.\d+)?\s*(?:रुपये|रुपए|रुपया|रुपयांचे|रुपयांना|रुपयांत|रुपयां|"
    r"rupees|rupee|rupaye|rupay|rs\b\.?|inr\b)",
    re.IGNORECASE,
)


_RUPEE_WORDS = (r"(?:रुपये|रुपए|रुपया|रुपयों|रुपयांचे|रुपयांचा|रुपयांची|रुपयांना|रुपयांत|रुपयां|rupees|rupee|rupaye|"
                r"rupay|rs\b\.?|inr\b)")
_SCALES = {"लाख": 100_000, "lakh": 100_000, "lakhs": 100_000, "lac": 100_000, "lacs": 100_000, "हज़ार": 1000,
           "हजार": 1000, "hazaar": 1000, "hazar": 1000, "thousand": 1000, "k": 1000, "करोड़": 10_000_000,
           "करोड": 10_000_000, "crore": 10_000_000, "crores": 10_000_000, "cr": 10_000_000, "कोटी": 10_000_000}
# "₹2.5 लाख", "1.5 lakh rupees", "50 हज़ार रुपये": a scaled amount, said in full ("two lakh fifty thousand rupees")
# like any other. Without ₹ or a rupee word it stays ("2 लाख लोग").
_SCALED_RE = re.compile(
    r"(?:(₹|\bRs\.?|\bINR)\s*)?(?<![\d.,])(\d+(?:\.\d+)?)\s*("
    + "|".join(sorted(map(re.escape, _SCALES), key=len, reverse=True))
    + r")(?![A-Za-z\u0900-\u097F])(\s*" + _RUPEE_WORDS + r")?",
    re.IGNORECASE,
)


def _scaled(match: re.Match) -> str:
    if not match.group(1) and not match.group(4):
        return match.group(0)
    amount = round(float(match.group(2)) * _SCALES[match.group(3).lower()])
    return f"{_amount_words(amount)} rupees"


# Amounts the model wrote in Hindi or Marathi words ("बारह सौ पचास रुपये", "दीड हजार रुपये"), said the same way as
# "₹1,250": one house style for every amount, whatever way it was written.
_HI_NUMBERS = """एक दो तीन चार पाँच छह सात आठ नौ दस ग्यारह बारह तेरह चौदह पंद्रह सोलह सत्रह अठारह उन्नीस बीस इक्कीस
बाईस तेईस चौबीस पच्चीस छब्बीस सत्ताईस अट्ठाईस उनतीस तीस इकतीस बत्तीस तैंतीस चौंतीस पैंतीस छत्तीस सैंतीस अड़तीस
उनतालीस चालीस इकतालीस बयालीस तैंतालीस चवालीस पैंतालीस छियालीस सैंतालीस अड़तालीस उनचास पचास इक्यावन बावन तिरपन
चौवन पचपन छप्पन सत्तावन अट्ठावन उनसठ साठ इकसठ बासठ तिरसठ चौंसठ पैंसठ छियासठ सड़सठ अड़सठ उनहत्तर सत्तर इकहत्तर
बहत्तर तिहत्तर चौहत्तर पचहत्तर छिहत्तर सतहत्तर अठहत्तर उन्यासी अस्सी इक्यासी बयासी तिरासी चौरासी पचासी छियासी
सत्तासी अट्ठासी नवासी नब्बे इक्यानवे बानवे तिरानवे चौरानवे पंचानवे छियानवे सत्तानवे अट्ठानवे निन्यानवे""".split()
_MR_NUMBERS = """एक दोन तीन चार पाच सहा सात आठ नऊ दहा अकरा बारा तेरा चौदा पंधरा सोळा सतरा अठरा एकोणीस वीस एकवीस
बावीस तेवीस चोवीस पंचवीस सव्वीस सत्तावीस अठ्ठावीस एकोणतीस तीस एकतीस बत्तीस तेहतीस चौतीस पस्तीस छत्तीस सदतीस
अडतीस एकोणचाळीस चाळीस एक्केचाळीस बेचाळीस त्रेचाळीस चव्वेचाळीस पंचेचाळीस सेहेचाळीस सत्तेचाळीस अठ्ठेचाळीस
एकोणपन्नास पन्नास एक्कावन्न बावन्न त्रेपन्न चोपन्न पंचावन्न छप्पन्न सत्तावन्न अठ्ठावन्न एकोणसाठ साठ एकसष्ठ बासष्ठ
त्रेसष्ठ चौसष्ठ पासष्ठ सहासष्ठ सदुसष्ठ अडुसष्ठ एकोणसत्तर सत्तर एकाहत्तर बाहत्तर त्र्याहत्तर चौऱ्याहत्तर पंच्याहत्तर
शहात्तर सत्याहत्तर अठ्ठ्याहत्तर एकोणऐंशी ऐंशी एक्याऐंशी ब्याऐंशी त्र्याऐंशी चौऱ्याऐंशी पंच्याऐंशी शहाऐंशी सत्त्याऐंशी
अठ्ठ्याऐंशी एकोणनव्वद नव्वद एक्याण्णव ब्याण्णव त्र्याण्णव चौऱ्याण्णव पंच्याण्णव शहाण्णव सत्त्याण्णव अठ्ठ्याण्णव
नव्व्याण्णव""".split()
_NUMBER_WORDS: dict[str, float] = {
    **{w: i + 1 for i, w in enumerate(_MR_NUMBERS)}, **{w: i + 1 for i, w in enumerate(_HI_NUMBERS)},
    "पांच": 5, "छः": 6, "छे": 6, "पन्द्रह": 15, "अट्ठारह": 18, "अठ्ठाईस": 28, "इकत्तीस": 31, "चौवालीस": 44,
    "तिरेपन": 53, "चौव्वन": 54, "सरसठ": 67, "उनासी": 79, "पचानवे": 95,
    "डेढ़": 1.5, "ढाई": 2.5, "दीड": 1.5, "अडीच": 2.5,
}
_HUNDRED = {"सौ", "शंभर", "शे"}
_BIG = {"हज़ार": 1000, "हजार": 1000, "लाख": 100_000, "करोड़": 10_000_000, "करोड": 10_000_000, "कोटी": 10_000_000}
_PLUS = {"साढ़े": 0.5, "साडे": 0.5, "सवा": 0.25, "सव्वा": 0.25, "पौने": -0.25, "पावणे": -0.25}


def _number_token(word: str) -> bool:
    if word in _NUMBER_WORDS or word in _HUNDRED or word in _BIG or word in _PLUS:
        return True
    return word.endswith("शे") and word[:-2] in _NUMBER_WORDS  # Marathi "बाराशे" is twelve hundred


_WORD_AMOUNT_RE = re.compile(
    r"(?<![\u0900-\u097F\w])((?:[\u0900-\u097F]+\s+)*?[\u0900-\u097F]+)\s+" + _RUPEE_WORDS
    + r"(?![\u0900-\u097F\w])",
    re.IGNORECASE,
)


def _word_amount(words: list[str]) -> int | None:
    """"बारह सौ पचास" → 1250, "साढ़े तीन सौ" → 350, "दीड हजार" → 1500; None if a word isn't a number."""
    total, current, plus = 0.0, 0.0, 0.0
    for word in words:
        if word in _PLUS:
            plus = _PLUS[word]
        elif word in _HUNDRED:
            current = ((current or 1) + plus) * 100
            plus = 0.0
        elif word in _BIG:
            total += ((current or 1) + plus) * _BIG[word]
            current, plus = 0.0, 0.0
        elif word in _NUMBER_WORDS:
            current += _NUMBER_WORDS[word] + plus
            plus = 0.0
        elif word.endswith("शे") and word[:-2] in _NUMBER_WORDS:
            current += _NUMBER_WORDS[word[:-2]] * 100
        else:
            return None
    total += current + plus
    return round(total) if total > 0 else None


def spell_word_amounts(text: str) -> str:
    """Rupee amounts written in Hindi or Marathi number words, said as "twelve fifty rupees" like a ₹ amount."""
    if "रुप" not in text and "rup" not in text.lower():
        return text

    def one(match: re.Match) -> str:
        words = match.group(1).split()
        # The amount is the run of number words just before the rupee word ("आपको बारह सौ पचास रुपये").
        start = len(words)
        while start > 0 and _number_token(words[start - 1]):
            start -= 1
        amount = _word_amount(words[start:]) if start < len(words) else None
        if amount is None:
            return match.group(0)
        head = " ".join(words[:start])
        return f"{head} {_amount_words(amount)} rupees".strip()

    return _WORD_AMOUNT_RE.sub(one, text)


def _rupees_words(whole: str, fraction: str) -> str:
    """₹206.50 → "two hundred and six rupees and fifty paise". Never "point five zero"."""
    spoken = f"{_amount_words(_parse_int(whole))} rupees"
    digits = "".join(ch for ch in (fraction or "") if ch.isdigit())[:2]
    if digits:
        paise = int(digits.ljust(2, "0"))
        if paise:
            spoken += f" and {_under_hundred(paise)} paise"
    return spoken


# Hours as Hindi and Marathi words, for times inside a Devanagari sentence ("शाम 6 से 10" → "शाम छह से रात दस बजे").
_HINDI_HOURS = ["", "एक", "दो", "तीन", "चार", "पाँच", "छह", "सात", "आठ", "नौ", "दस", "ग्यारह", "बारह"]
_MARATHI_HOURS = ["", "एक", "दोन", "तीन", "चार", "पाच", "सहा", "सात", "आठ", "नऊ", "दहा", "अकरा", "बारा"]
_DEVANAGARI = re.compile(r"[\u0900-\u097F]")
_DAY_PART = r"(सुबह|दोपहर|शाम|रात|सकाळी|दुपारी|संध्याकाळी|रात्री)"
_HOUR = r"(\d{1,2})(?::(00|15|30|45))?"
# "शाम 6 से 10", "शाम 6 से रात 10 बजे", "संध्याकाळी 6 ते 10", "6 से 10 बजे", "6 PM से 10 PM"
_AMPM = r"(pm|p\.m\.|am|a\.m\.)"
_HI_RANGE = re.compile(
    rf"(?:{_DAY_PART}\s*)?{_HOUR}(?:\s*{_AMPM})?\s*(से|ते|to|-|–)\s*(?:{_DAY_PART}\s*)?{_HOUR}"
    rf"(?:\s*{_AMPM})?(?:\s*(बजे|वाजता|वाजे))?(?![\d:])",
    re.IGNORECASE,
)
_HI_SINGLE = re.compile(rf"{_DAY_PART}\s*{_HOUR}(?:\s*(बजे|वाजता|वाजे))?(?![\d:])")
# "10 am", "4:30 PM" alone in a Hindi or Marathi sentence → "सुबह दस बजे", "शाम साढ़े चार बजे".
_HI_CLOCK = re.compile(rf"(?<![\d:]){_HOUR}\s*{_AMPM}(?![\w.])(?:\s*(बजे|वाजता|वाजे))?", re.IGNORECASE)
# "6–10 PM", "6 to 10 PM", "6 PM - 10 PM" in an English sentence → "six PM to ten PM".
_EN_RANGE = re.compile(
    r"(?<![\d:])(\d{1,2})(?::00)?\s*(am|pm)?\s*(?:to|-|–)\s*(\d{1,2})(?::00)?\s*(am|pm)\b", re.IGNORECASE)


def _part_of_day(hour: int, said: str, evening: bool, marathi: bool) -> str:
    if said:
        return said
    if not evening:
        return ""
    if marathi:
        return "संध्याकाळी" if 4 <= hour <= 8 else "रात्री"
    return "शाम" if 4 <= hour <= 8 else "रात"


def _clock_part(hour: int, ampm: str, marathi: bool) -> str:
    """The part of the day an "am" or "pm" hour falls in: "10 am" is morning, "1 pm" afternoon, "9 pm" night."""
    morning, noon, evening, night = (("सकाळी", "दुपारी", "संध्याकाळी", "रात्री") if marathi
                                     else ("सुबह", "दोपहर", "शाम", "रात"))
    if ampm.lower().startswith("a"):
        return morning if 4 <= hour <= 11 else night
    if hour == 12 or hour <= 3:
        return noon
    return evening if hour <= 7 else night


def _hindi_hour(hour: int, minutes: str | None, marathi: bool) -> str:
    words = _MARATHI_HOURS if marathi else _HINDI_HOURS
    if not 1 <= hour <= 12:
        return str(hour) + (f":{minutes}" if minutes else "")
    if minutes == "30":
        if hour == 1:
            return "दीड" if marathi else "डेढ़"
        if hour == 2:
            return "अडीच" if marathi else "ढाई"
        return f"साडे {words[hour]}" if marathi else f"साढ़े {words[hour]}"
    if minutes == "15":
        return f"सव्वा {words[hour]}" if marathi else f"सवा {words[hour]}"
    if minutes == "45":
        nxt = words[hour % 12 + 1]
        return f"पावणे {nxt}" if marathi else f"पौने {nxt}"
    return words[hour]


def spell_times(text: str) -> str:
    """Times in words the voice reads naturally. In a Hindi or Marathi sentence, "शाम 6 से 10" was read with English
    digits in a Hindi voice; it becomes "शाम छह से रात दस बजे". In English, "6–10 PM" becomes "six PM to ten PM"."""
    if not text or not any(ch.isdigit() for ch in text):
        return text
    if _DEVANAGARI.search(text):
        marathi = is_marathi(text)
        seen_evening = [False]  # "शाम 6 से 8, या 8 से 10?": the second range is evening too

        def hi_range(m: re.Match) -> str:
            part1, h1, m1, ampm1, _sep, part2, h2, m2, ampm2, baje = m.groups()
            h1i, h2i = int(h1), int(h2)
            if h1i > 12 or h2i > 12:
                return m.group(0)
            if ampm1 or ampm2:
                # Each end by its own am or pm: "10 am से 1 pm" is morning to afternoon. "6 से 10 PM" are both pm,
                # but "11 से 2 PM" starts before noon.
                ampm2 = ampm2 or ampm1
                ampm1 = ampm1 or (ampm2 if h1i <= h2i or h1i == 12 else ("am" if ampm2.lower()[0] == "p" else "pm"))
                seen_evening[0] = seen_evening[0] or ampm2.lower()[0] == "p"
                first = part1 or _clock_part(h1i, ampm1, marathi)
                second = part2 or _clock_part(h2i, ampm2, marathi)
            else:
                evening = bool(part1 and part1 in ("शाम", "रात", "संध्याकाळी", "रात्री")) or (
                    seen_evening[0] and not part1 and h1i >= 4)
                if not (part1 or part2 or baje or evening):
                    return m.group(0)  # "2 से 3 kg": a count, not a time
                seen_evening[0] = seen_evening[0] or evening
                first = _part_of_day(h1i, part1 or "", evening, marathi)
                second = part2 or (_part_of_day(h2i, "", evening, marathi) if evening else "")
            if second == first:
                second = ""
            joiner = "ते" if marathi else "से"
            end = "वाजता" if marathi else "बजे"
            out = " ".join(w for w in (first, _hindi_hour(h1i, m1, marathi), joiner, second,
                                       _hindi_hour(h2i, m2, marathi), end) if w)
            return out

        def hi_single(m: re.Match) -> str:
            part, h, mins, _baje = m.groups()
            hour = int(h)
            if hour > 12:
                return m.group(0)
            end = "वाजता" if marathi else "बजे"
            return f"{part} {_hindi_hour(hour, mins, marathi)} {end}"

        def hi_clock(m: re.Match) -> str:
            h, mins, ampm, _baje = m.groups()
            hour = int(h)
            if not 1 <= hour <= 12:
                return m.group(0)
            end = "वाजता" if marathi else "बजे"
            return f"{_clock_part(hour, ampm, marathi)} {_hindi_hour(hour, mins, marathi)} {end}"

        text = _HI_RANGE.sub(hi_range, text)
        text = _HI_CLOCK.sub(hi_clock, text)
        return _HI_SINGLE.sub(hi_single, text)

    def en_range(m: re.Match) -> str:
        h1, ampm1, h2, ampm2 = m.groups()
        if int(h1) > 12 or int(h2) > 12:
            return m.group(0)
        first = (ampm1 or ampm2).upper()
        return f"{_ONES[int(h1)]} {first} to {_ONES[int(h2)]} {ampm2.upper()}"

    return _EN_RANGE.sub(en_range, text)


# ---- Codes and dates, the way they're said on an Indian call -----------------------------------------------------
# Phone numbers, PIN codes and OTPs are read in English digit words in Hindi and Marathi calls too, in groups, with
# "double" and "triple": "nine eight seven six five, four three two one zero".
_PHONE_RE = re.compile(r"(?<![\w.,₹+])(\+91[\s-]?|0)?([6-9]\d{4})[\s-]?(\d{5})(?![\w]|[.,]\d)")
# A long number written in spaced groups ("1234 5678 9012", "1800 123 4567"): said group by group, as written.
_SPACED_CODE_RE = re.compile(r"(?<![\d.,₹])\d{3,5}(?:[ -]\d{3,5}){1,3}(?!\d|[.,]\d)")
# Six digits or more (a PIN code, an OTP, an order or Aadhaar number). Shorter runs are counts and years.
_CODE_RE = re.compile(r"(?<![\d.,₹])\d{6,}(?!\d|[.,]\d)")
# A four- or five-digit code right after its name: "OTP 4821", "PIN: 5521", "कोड 12345".
_NAMED_CODE_RE = re.compile(r"(?i)(\b(?:otp|pin|code)\b|कोड|ओटीपी|पिन)([^\d\n]{0,12}?)(\d{4,5})(?!\d|[.,]\d)")
# "#45213" is an order or ticket number, read digit by digit ("#" itself is never said).
_HASH_CODE_RE = re.compile(r"(?<!\w)#\s*(\d{3,})(?!\d|[.,]\d)")
_NUMBER_WORD = re.compile(r"(?i)(?:\bnumber|\bno\.?|नंबर|नम्बर|क्रमांक)\s*$")
# A five-digit order, booking or ticket number ("order 45213"). Four digits after "order" may be a year.
_ID_CODE_RE = re.compile(
    r"(?i)(\b(?:order|booking|ticket|awb|complaint|reference|ref)\b|ऑर्डर|बुकिंग|टिकट)"
    r"((?:\s*(?:id|no\.?|number|नंबर|नम्बर))?\s*)(\d{5})(?!\d|[.,]\d)")


def _spoken_digits(digits: str) -> str:
    """"99887" → "double nine double eight seven"."""
    out = []
    i = 0
    while i < len(digits):
        run = 1
        while i + run < len(digits) and digits[i + run] == digits[i]:
            run += 1
        name = _DIGIT_NAMES[int(digits[i])]
        left = run
        while left > 0:
            if left == 3:
                out.append(f"triple {name}")
                left = 0
            elif left >= 2:
                out.append(f"double {name}")
                left -= 2
            else:
                out.append(name)
                left = 0
        i += run
    return " ".join(out)


def _code_groups(digits: str) -> list[str]:
    """A 10-digit mobile 5 + 5, a PIN code 3 + 3, Aadhaar 4 + 4 + 4, anything else in fours (never a lone digit)."""
    n = len(digits)
    if n == 10:
        sizes = [5, 5]
    elif n == 6:
        sizes = [3, 3]
    else:
        sizes = [4] * (n // 4) + ([n % 4] if n % 4 else [])
        if len(sizes) > 1 and sizes[-1] == 1:
            sizes[-2:] = [3, 2]
    groups, at = [], 0
    for size in sizes:
        groups.append(digits[at:at + size])
        at += size
    return groups


def spell_codes(text: str) -> str:
    """Phone numbers, PIN codes, OTPs and long codes as grouped English digit words."""
    if not text or not any(ch.isdigit() for ch in text):
        return text

    def phone(m: re.Match) -> str:
        prefix = (m.group(1) or "").strip(" -")
        head = "plus nine one, " if prefix.startswith("+") else ("zero " if prefix == "0" else "")
        return head + f"{_spoken_digits(m.group(2))}, {_spoken_digits(m.group(3))}"

    def named(m: re.Match) -> str:
        return f"{m.group(1)}{m.group(2)}{_spoken_digits(m.group(3))}"

    def code(m: re.Match) -> str:
        spoken = ", ".join(_spoken_digits(g) for g in _code_groups(m.group(0)))
        # "ORD123456" → "ORD one two three, four five six", not "ORDone".
        return (" " + spoken) if m.start() and m.string[m.start() - 1].isalpha() else spoken

    def spaced(m: re.Match) -> str:
        groups = re.split(r"[ -]", m.group(0))
        if len(groups) < 3 and sum(len(g) for g in groups) < 10:
            return m.group(0)  # "2026 1500": two numbers, not a code
        return ", ".join(_spoken_digits(g) for g in groups)

    def hashed(m: re.Match) -> str:
        digits = m.group(1)
        spoken = _spoken_digits(digits) if len(digits) < 6 else ", ".join(
            _spoken_digits(g) for g in _code_groups(digits))
        return spoken if _NUMBER_WORD.search(m.string, 0, m.start()) else f"number {spoken}"

    def order_id(m: re.Match) -> str:
        return f"{m.group(1)}{m.group(2)}{_spoken_digits(m.group(3))}"

    text = _PHONE_RE.sub(phone, text)
    text = _SPACED_CODE_RE.sub(spaced, text)
    text = _HASH_CODE_RE.sub(hashed, text)
    text = _NAMED_CODE_RE.sub(named, text)
    text = _ID_CODE_RE.sub(order_id, text)
    return _CODE_RE.sub(code, text)


_MONTHS = {
    "en": ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
           "November", "December"],
    "hi": ["जनवरी", "फ़रवरी", "मार्च", "अप्रैल", "मई", "जून", "जुलाई", "अगस्त", "सितंबर", "अक्टूबर", "नवंबर", "दिसंबर"],
    "mr": ["जानेवारी", "फेब्रुवारी", "मार्च", "एप्रिल", "मे", "जून", "जुलै", "ऑगस्ट", "सप्टेंबर", "ऑक्टोबर", "नोव्हेंबर",
           "डिसेंबर"],
}
# Day first, as written in India. With a year "/" or "-"; without one only "dd/mm", so "6-10 PM" stays a range and
# "1/2 kg" a fraction.
_DATE_RE = re.compile(
    r"(?<![\d/.-])(\d{1,2})([/.-])(\d{1,2})\2(\d{4}|\d{2})(?![\d/-]|\.\d)|(?<![\d/.-])(\d{2})/(\d{2})(?![\d/-]|\.\d)")
_MARATHI_HINT = re.compile(r"\bते\b|वाज|संध्याकाळी|सकाळी|रात्री|आहे|आहेत|तारखेला|पर्यंत")
# Words only Hindi has: with one of them, a "ला" is "ला दो" (bring it), not Marathi.
_HINDI_HINT = _word(r"(?:है|हैं|को|तक|में|होगा|होगी|होंगे|दो|दीजिए|था|थी)")


def is_marathi(text: str) -> bool:
    """A Devanagari line in Marathi rather than Hindi, for how its times and dates are said ("21/12 ला होईल",
    "उद्या 10 am ला येईल")."""
    return bool(_MARATHI_HINT.search(text) or (_MARATHI_SENTENCE.search(text) and not _HINDI_HINT.search(text)))


def spell_dates(text: str) -> str:
    """"21/12" → "21 December" ("21 दिसंबर" in a Hindi sentence, "21 डिसेंबर" in Marathi). The voice says the day
    and year as numbers; "21/12" was read as "twenty one slash twelve"."""
    if not text or "/" not in text and "-" not in text and "." not in text:
        return text
    if _DEVANAGARI.search(text):
        months = _MONTHS["mr" if is_marathi(text) else "hi"]
    else:
        months = _MONTHS["en"]

    def date(m: re.Match) -> str:
        if m.group(1):
            day, month, year = int(m.group(1)), int(m.group(3)), m.group(4)
        else:
            day, month, year = int(m.group(5)), int(m.group(6)), ""
        if not (1 <= day <= 31 and 1 <= month <= 12):
            return m.group(0)
        if len(year) == 2:
            year = "20" + year
        return f"{day} {months[month - 1]}" + (f" {year}" if year else "")

    return _DATE_RE.sub(date, text)


def spell_spoken_numbers(text: str) -> str:
    """Hindi TTS reads '₹59' or '59 रुपये' as उनसठ. Expand amounts (₹ before or a rupee word after) to English words,
    with paise for a decimal; dates to "21 December"; phone numbers, PIN codes and OTPs to grouped digit words; and
    times to words the voice reads naturally."""
    if not text:
        return text

    def rupee(match: re.Match) -> str:
        after = match.string[match.end(1):match.end()]  # the decimals, never the dot of "Rs."
        return _rupees_words(match.group(1), after[1:] if after.startswith(".") else "")

    def suffixed(match: re.Match) -> str:
        return _rupees_words(match.group(1), (match.group(2) or "")[1:])

    text = _SCALED_RE.sub(_scaled, text)
    text = _RUPEE_SUFFIX_RE.sub(suffixed, _RUPEE_RE.sub(rupee, text))
    text = spell_word_amounts(text)
    return spell_times(spell_codes(spell_dates(text)))


async def spell_ordinals_stream(chunks: AsyncIterable[str]) -> AsyncIterator[str]:
    pending = ""
    async for chunk in chunks:
        pending += chunk
        # "4" and "th" can arrive in separate chunks, so hold back a trailing number until the next chunk.
        tail = _PARTIAL_TAIL_RE.search(pending)
        cut = tail.start() if tail else len(pending)
        if cut:
            yield spell_ordinals(pending[:cut])
            pending = pending[cut:]
    if pending:
        yield spell_ordinals(pending)



_DEVANAGARI = re.compile(r"[\u0900-\u097F]")
_LATIN_WORD = re.compile(r"[A-Za-z]{2,}")


# Words that only (or almost only) occur in Marathi. "हो" is left out: Hindi uses it too ("हो गया").
_MARATHI_WORDS = set("""
आहे आहेत आहात नाही नाहीत नको काय कधी कुठे कसं कसा कशी किती तुम्ही तुम्हाला तुमचा तुमची तुमचे तुमच्या मला मी
आम्ही आम्हाला आमचा आमची आमचे माझा माझी माझे करायचं करायचे करायचा करायची हवं हवा हवी हवेत होईल होतं होता
होती झालं झाला झाली चालेल बरं सांगा सांगते सांगतो द्या घ्या उद्या परवा सकाळी संध्याकाळी पाहिजे आणि पण म्हणजे
होय ठेवा येईल येतील जाईल गेलं केलं दिलं घेतलं कपडे धुवायला द्यायचे घ्यायचे पत्ता तोच तीच इथे तिथे
aahe ahe nahi kay kadhi tumhi mala udya sakali sandhyakali chalel bara
""".split()) - {"nahi"}
_HINDI_WORDS = set("""
है हैं था थी थे नहीं मुझे मेरा मेरी मेरे क्या कब कहाँ कैसे कितना कितने चाहिए करना करवाना करवाने कराना
कल हाँ हां जी आप आपका आपकी हम हमें वो वह ये यह और लेकिन तो भी गया गई दो दीजिए बताइए कपड़े पता वही
""".split())
# Hindi function words and verbs as written in English letters. Not "to", "me", "main", "par", "ho": English words
# or names too.
_ROMAN_HINDI_WORDS = set("""
hai hain tha thi nahi nahin nhi mujhe mujhko mera meri mere hamara hamari humko kya kab kahan kaise kitna kitne
kitni kyun kyon chahiye chahte chahta chahti karna karni karne karo kariye kijiye karwana karwani aap aapka aapki
aapke aapko hum haan ji gaya gayi gaye raha rahi rahe hoga hogi wala wali wale abhi bhi aur lekin kal parso bata
batao bataiye bataye dijiye diya dena dekh dekhiye samajh ruko rukiye accha achha theek thik matlab yeh woh ki ka ke
ko mein se kuch koi bahut
""".split())
# Codes read out as English digit-words, and "oh" for zero. Not English speech by themselves.
_DIGIT_WORDS = {
    "zero", "oh", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "double", "triple",
}
# Closed-class English: a Latin-only name or address ("Miyar Test Building") has none of these.
_ENGLISH_FUNCTION_WORDS = set("""
a an the this that these those is are was were be been being am
i we you they he she it me us them my our your their
what which who whom whose where when why how
can could will would shall should may might must do does did have has had
to of in on at for with from by about as into like through
and or but if then than so because not no yes
please want need just actually really also still even
ok okay sure right well hello hi hey thanks thank sorry
let get got make take give tell ask know think see
already anything else
""".split())


def detect_language(text: str, *, min_words: int = 1) -> str | None:
    """"hi", "mr" or "en" for one caller turn or one agent sentence; None when it's too short to tell.

    Speech recognition writes Hindi and Marathi in Devanagari and English in Latin letters (in codemix mode English
    words inside a Hindi sentence stay in Latin too), so script plus a few Marathi-only words is enough. A name,
    landmark or a code said as digit-words is not English speech."""
    words = _WORD_RE.findall((text or "").lower())
    if len(words) < max(1, min_words):
        return None
    devanagari = [w for w in words if _DEVANAGARI.search(w)]
    latin = [
        w for w in words
        if (w not in _DIGIT_WORDS) and (_LATIN_WORD.fullmatch(w) or (w.isascii() and w.isalpha()))
    ]
    marathi = sum(w in _MARATHI_WORDS for w in words)
    hindi = sum(w in _HINDI_WORDS for w in words)
    if marathi and marathi >= hindi:
        return "mr"
    if devanagari and len(devanagari) >= len(latin) / 2:
        return "hi" if (hindi or len(devanagari) >= 2) else None
    # Hindi in English letters ("mujhe order cancel karna hai"), as a recognizer in translit or codemix mode writes
    # it: still Hindi, so the agent answers in Hinglish instead of switching to English.
    roman_hindi = sum(w in _ROMAN_HINDI_WORDS for w in latin)
    if roman_hindi >= 2 and roman_hindi > sum(w in _ENGLISH_FUNCTION_WORDS for w in latin):
        return "hi"
    if (
        len(latin) >= 3
        and len(latin) >= 3 * len(devanagari)
        and any(w in _ENGLISH_FUNCTION_WORDS for w in latin)
    ):
        return "en"
    return None


# A caller who asks for a language ("मराठीत बोला", "Marathi mein baat karo", "English please") keeps it: detection
# from their next sentence must not switch it back.
_LANGUAGE_NAMES = {
    "mr": ("marathi", "मराठी", "मराठीत", "मराठीमध्ये", "मराठीतून"),
    "hi": ("hindi", "हिंदी", "हिन्दी", "हिंदीत", "हिंदीमध्ये", "hinglish", "हिंग्लिश"),
    "en": ("english", "इंग्लिश", "इंग्लिशमध्ये", "इंग्रजी", "इंग्रजीत", "अंग्रेजी", "अंग्रेज़ी", "angrezi"),
}
_LANGUAGE_CUES = (
    "speak", "talk", "reply", "continue", "please", "only", "in", "bolo", "boliye", "bola", "bol", "baat", "mein",
    "me", "madhe", "madhye", "karo", "kara", "kijiye", "sirf", "fakt", "बोलो", "बोलिए", "बोलिये", "बोला", "बोल",
    "बात", "में", "मे", "मध्ये", "करो", "करा", "कीजिए", "करिए", "सिर्फ", "फक्त", "ही", "च", "please",
)
_LANGUAGE_NOT = ("नहीं", "नही", "नाही", "nahi", "nahin", "not", "dont", "don't", "no", "मत", "नको", "nako", "समझ", "समजत")


def language_request(text: str) -> str | None:
    """"mr", "hi" or "en" when the caller asks the agent to speak that language; None otherwise.

    One language named with a speak cue ("Marathi mein bolo", "मराठीत बोला", "English please"), or the name alone
    as a short reply ("मराठी"). Not "मला मराठी येत नाही" (a negation), and not two languages at once."""
    raw = (text or "").lower()
    words = _WORD_RE.findall(raw)
    if not words or len(words) > 14:
        return None
    named = {code for code, names in _LANGUAGE_NAMES.items() if any(n in words or n in raw for n in names)}
    if len(named) != 1 or any(w in _LANGUAGE_NOT for w in words):
        return None
    if len(words) <= 3 or any(w in _LANGUAGE_CUES for w in words):
        return named.pop()
    return None


# A reply that only announces what it's about to do ("मैं अभी details save कर देती हूँ", "let me check"): the
# answer still has to follow, so the turn can't end on it.
_LEAD_IN = re.compile(
    r"(?:कर|देख|check|save|note|बता|भेज|register|दर्ज|confirm|ले|दे|सुना)\s*(?:कर\s*)?"
    r"(?:लेती|देती|करती|लेता|देता|करता|रही|रहा)\s*(?:हूँ|हूं|आहे|हूँ जी)"
    r"|let me\b|i'?ll\s+(?:just\s+)?(?:check|save|note|tell|read|give)|i\s+will\s+(?:check|save|note|tell)"
    r"|एक\s*second|ek\s*second|one\s*(?:second|moment)|थोड़ा\s*रुकिए|बस\s*एक\s*मिनट"
    r"|करते\s*आहे|पाहते|सांगते",
    re.IGNORECASE,
)


def is_lead_in(text: str) -> bool:
    """True when the last sentence only says what the agent is about to do, not the answer itself."""
    parts = [p for p in re.split(r"(?<=[.!?।])\s+", (text or "").strip()) if p.strip()]
    return bool(parts) and bool(_LEAD_IN.search(parts[-1]))


def is_bare_ack(text: str) -> bool:
    """True when the reply is only a short acknowledgement and asks nothing.

    After save_details this is unfinished: the next booking question still has to be asked.
    A full line or a question is already the reply, so the tool loop can stop.
    """
    spoken = (text or "").strip()
    if not spoken or "?" in spoken:
        return False
    words = _WORD_RE.findall(spoken)
    return 0 < len(words) <= 3


LANGUAGE_LOCK_NOTE = {
    "hi": "They asked you to speak Hindi: reply only in everyday spoken Hindi until they ask for another language. "
          "Hindi words in Devanagari, English words in English letters (\"हाँ, आपका order confirm है\"), never "
          "Hindi in English letters.",
    "mr": "They asked you to speak Marathi: reply only in simple spoken Marathi, in Devanagari, until they ask for "
          "another language, even if they mix in Hindi or English words.",
    "en": "They asked you to speak English: reply only in plain Indian English, all in English letters, until they "
          "ask for another language. Say amounts as English words.",
}


LANGUAGE_NOTE = {
    # Not "Hinglish": models read it as Hindi in English letters ("Haan, aapka order..."), which the voice reads badly.
    "hi": "The caller is speaking Hindi. Reply in everyday spoken Hindi: Hindi words in Devanagari, English words in "
          "English letters (\"हाँ, आपका order confirm है\"), never Hindi in English letters, even if the caller's "
          "words came out that way.",
    "mr": "The caller is speaking Marathi. Reply in simple spoken Marathi, in Devanagari (\"हो, ठीक आहे.\"), never "
          "Marathi in English letters.",
    "en": "The caller is speaking English. Reply in plain Indian English, all in English letters, names and places too.",
}

# Spoken when the model calls end_call without a word, so the caller hears a goodbye at once instead of waiting
# for another LLM request. Other languages fall back to asking the model for one.
_CLOSING_LINES = {"hi": "ठीक है, thank you, bye।", "mr": "ठीक आहे, thank you, bye.", "en": "Okay, thank you, bye."}
# On WhatsApp a reply is in one script, so no English letters inside a Devanagari goodbye.
_CHAT_CLOSING_LINES = {"hi": "ठीक है, धन्यवाद!", "mr": "ठीक आहे, धन्यवाद!", "en": "Okay, thank you, bye!"}


def closing_line(language: str, last_heard: str = "", *, chat: bool = False) -> str | None:
    """A short goodbye in the language the caller is using now, for agents that speak Hindi, Marathi or English."""
    lines = _CHAT_CLOSING_LINES if chat else _CLOSING_LINES
    if language in lines and last_heard:
        heard = detect_language(last_heard)
        if heard is None and not _DEVANAGARI.search(last_heard) and _LATIN_WORD.search(last_heard):
            heard = "en"  # "thanks bye" is too short to detect, but it's English
        if heard:
            return lines[heard]
    return lines.get(language)


def fillers_for(language: str) -> dict[str, list[str]]:
    return FILLERS.get(language, FILLERS["en"])


REACTIONS = ("thinking", "noted", "sorry")


def reaction_phrases(language: str) -> dict[str, list[str]]:
    """The sounds before an answer, by `reaction` kind. Languages with only a thinking list get only that."""
    words = fillers_for(language)
    return {kind: list(words[kind]) for kind in REACTIONS if words.get(kind)}


def listening_phrases(language: str) -> list[str]:
    """Soft "हाँ", "अच्छा", "mm-hmm" for the caller's pauses mid-thought; none for languages without a list."""
    return list(FILLERS.get(language, {}).get("listen") or [])


def wait_phrases(language: str) -> list[str]:
    """What the agent says while it fetches something ("one moment, let me check"), in the caller's language."""
    words = fillers_for(language)
    return words.get("wait") or words["thinking"]


# Spoken when the model fails to answer (provider error after retries), so the line is never silent.
REPLY_FAILED_LINE = {
    "hi": "माफ़ कीजिए, एक second आवाज़ कट गई। क्या आप एक बार फिर से बता सकते हैं?",
    "mr": "माफ करा, एक second आवाज तुटला. पुन्हा एकदा सांगाल का?",
    "en": "Sorry, I missed that for a second. Could you say it once more?",
}
# A person on the phone checks the line after a few seconds of silence, long before the agent's away check.
HELLO_LINE = {
    "hi": "हैलो? आवाज़ आ रही है?",
    "mr": "हॅलो? आवाज येतोय का?",
    "en": "Hello? Can you hear me?",
}
# Said when the caller stays silent after the away check and the model's own goodbye didn't come through.
SILENT_GOODBYE_LINE = {
    "hi": "लगता है आवाज़ नहीं आ रही। हम बाद में बात करते हैं, thank you, bye.",
    "mr": "आवाज येत नाहीये असं वाटतंय. आपण नंतर बोलू, thank you, bye.",
    "en": "I'll let you go. Goodbye.",
}
# When the model hangs up without a word, it is asked once more for the goodbye itself.
GOODBYE_PROMPT = (
    "You are ending the call now. If their last line asks something, first answer it truthfully in a few words from "
    "this conversation and its tool results. Then say goodbye in the language the caller is using, with the closing "
    "line your instructions give if they give one. Nothing else."
)
