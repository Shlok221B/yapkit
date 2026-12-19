"""How a call sounds natural: thinking fillers, "one moment" lines, listening words, goodbye detection,
language detection for Hindi, Marathi and English, and numbers spelled out for the voice.

Nothing here knows about a product or a prompt; these are the pieces of a phone conversation every agent needs.
"""

from __future__ import annotations

import re
from collections.abc import AsyncIterable, AsyncIterator

# Native script for Indic languages gives the most natural TTS prosody.
FILLERS: dict[str, dict[str, list[str]]] = {
    "en": {"ack": ["Got it,", "Right,", "Okay,", "Sure,", "Ah, I see,", "Makes sense,"],
           "fillers": ["um", "uh", "you know", "I mean", "hmm", "well", "so"],
           # Played before any answer, so only a hesitation: "one sec" promises a lookup that may not come.
           "thinking": ["Hmm.", "Umm, okay.", "Right, so."],
           # Said while the agent looks something up (an order, a slot), so the line isn't silent meanwhile.
           "wait": ["One moment, let me check.", "Just a second, I'm checking that."]},
    # No "जी" in these: replies already open with it out of habit, and callers (Andes, 3 Dec 2026) heard it on
    # almost every turn.
    "hi": {"ack": ["अच्छा,", "ठीक है,", "हाँ,", "okay,"],
           # No "तो" or "वैसे": the rules forbid opening a reply with them.
           "fillers": ["अम्म", "मतलब", "देखिए"],
           # No "अच्छा" here: the reply that follows often opens with one, and "अच्छा… अच्छा" sounds broken. No
           # "एक second" either: the rules allow it only with a lookup, and that has its own wait lines.
           "thinking": ["हम्म।", "हम्म, देखिए।", "अम्म।"],
           # "We" forms, so they suit a male or a female voice.
           "wait": ["एक second, check करते हैं।", "एक मिनट, देख के बताते हैं।"]},
    "bn": {"ack": ["আচ্ছা,", "হ্যাঁ,", "ঠিক আছে,"], "fillers": ["মানে", "আসলে", "তো"],
           "thinking": ["হুম, এক মিনিট।", "আচ্ছা, দেখছি।"]},
    "ta": {"ack": ["சரி,", "ஆமா,", "ஓகே,"], "fillers": ["அதாவது", "பாருங்க", "அப்புறம்"],
           "thinking": ["ம்ம், ஒரு நிமிஷம்.", "சரி, பார்க்கிறேன்."]},
    "te": {"ack": ["సరే,", "అవును,", "ఓకే,"], "fillers": ["అంటే", "చూడండి", "మరి"],
           "thinking": ["హ్మ్, ఒక్క నిమిషం.", "సరే, చూస్తాను."]},
    "kn": {"ack": ["ಸರಿ,", "ಹೌದು,"], "fillers": ["ಅಂದ್ರೆ", "ನೋಡಿ"], "thinking": ["ಹ್ಮ್, ಒಂದು ನಿಮಿಷ."]},
    "ml": {"ack": ["ശരി,", "അതെ,"], "fillers": ["അതായത്", "നോക്കൂ"], "thinking": ["ഹ്മ്, ഒരു നിമിഷം."]},
    "mr": {"ack": ["बरं,", "हो,", "ठीक आहे,"], "fillers": ["म्हणजे", "बघा", "तर"], "thinking": ["हम्म.", "हम्म, बघा."],
           "wait": ["एक मिनिट हं, बघूया.", "एक मिनिट, चेक करून सांगू."]},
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
    "didn't get", "didn't catch", "did not get", "can't hear", "cannot hear", "not clear", "say that again",
    "say again", "repeat", "samajh nahi", "samjha nahi", "sunai nahi", "awaz nahi",
)
_WORD_RE = re.compile(r"[\w\u0900-\u0963\u0966-\u097F]+")  # Devanagari letters, not the danda "।"

_CANT_HEAR_PHRASES = (
    "आवाज़ नहीं", "आवाज नहीं", "आवाज़ कट", "आवाज कट", "सुनाई नहीं", "नहीं सुनाई", "ऐकू येत नाही",
    "can't hear", "cannot hear", "can not hear", "not audible", "awaz nahi", "aawaz nahi", "sunai nahi",
    "voice is breaking", "voice breaking",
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
    "और कुछ", "कुछ और", "aur kuch", "kuch aur", "anything else", "something else", "any other",
    "आणखी काही", "अजून काही", "बाकी काही",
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
    "शुक्रिया", "थैंक", "थैंक्स", "fine", "done",
}
_ACK_WORDS = {
    # English and Hinglish
    "ok", "okay", "okk", "thank", "thanks", "you", "yes", "yeah", "fine", "good", "great", "sure", "bye", "goodbye",
    "take", "care", "night", "day", "nice", "have", "a", "see", "ya", "so", "much", "madam", "mam", "ma", "am", "maam",
    "sir", "ji", "haan", "han", "ha", "theek", "thik", "hai", "accha", "acha", "chalo", "hmm", "hm", "done", "all",
    "right", "alright", "perfect", "cool", "namaste",
    # Hindi
    "ठीक", "है", "हैं", "जी", "हाँ", "हां", "अच्छा", "चलो", "चलिए", "थैंक", "यू", "थैंक्स", "बाय", "धन्यवाद",
    "शुक्रिया", "मैम", "मैडम", "सर", "ओके", "हम्म", "नमस्ते", "बिल्कुल", "बढ़िया",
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
    joined = " ".join(words)
    return any(_words(phrase) in joined for phrase in _REPEAT_PHRASES)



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
    lakhs, rest = divmod(n, 100000)
    head = f"{_amount_words(lakhs)} lakh"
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
_HI_RANGE = re.compile(
    rf"(?:{_DAY_PART}\s*)?{_HOUR}(?:\s*(?:pm|p\.m\.|am|a\.m\.))?\s*(से|ते|to|-|–)\s*(?:{_DAY_PART}\s*)?{_HOUR}"
    r"(?:\s*(pm|p\.m\.|am|a\.m\.))?(?:\s*(बजे|वाजता|वाजे))?(?![\d:])",
    re.IGNORECASE,
)
_HI_SINGLE = re.compile(rf"{_DAY_PART}\s*{_HOUR}(?:\s*(बजे|वाजता|वाजे))?(?![\d:])")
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
        marathi = bool(re.search(r"\bते\b|वाज|संध्याकाळी|सकाळी|रात्री|आहे", text))
        seen_evening = [False]  # "शाम 6 से 8, या 8 से 10?": the second range is evening too

        def hi_range(m: re.Match) -> str:
            part1, h1, m1, _sep, part2, h2, m2, ampm, baje = m.groups()
            h1i, h2i = int(h1), int(h2)
            if h1i > 12 or h2i > 12:
                return m.group(0)
            evening = bool(part1 and part1 in ("शाम", "रात", "संध्याकाळी", "रात्री")) or (
                (ampm or "").lower().startswith("p")) or "pm" in m.group(0).lower() or (
                seen_evening[0] and not part1 and h1i >= 4)
            if not (part1 or part2 or baje or ampm or evening):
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

        text = _HI_RANGE.sub(hi_range, text)
        return _HI_SINGLE.sub(hi_single, text)

    def en_range(m: re.Match) -> str:
        h1, ampm1, h2, ampm2 = m.groups()
        if int(h1) > 12 or int(h2) > 12:
            return m.group(0)
        first = (ampm1 or ampm2).upper()
        return f"{_ONES[int(h1)]} {first} to {_ONES[int(h2)]} {ampm2.upper()}"

    return _EN_RANGE.sub(en_range, text)


def spell_spoken_numbers(text: str) -> str:
    """Hindi TTS reads '₹59' or '59 रुपये' as उनसठ. Expand amounts (₹ before or a rupee word after) to English words,
    with paise for a decimal, and times to words the voice reads naturally."""
    if not text:
        return text

    def rupee(match: re.Match) -> str:
        full = match.group(0)
        return _rupees_words(match.group(1), full.split(".", 1)[1] if "." in full else "")

    def suffixed(match: re.Match) -> str:
        return _rupees_words(match.group(1), (match.group(2) or "")[1:])

    return spell_times(_RUPEE_SUFFIX_RE.sub(suffixed, _RUPEE_RE.sub(rupee, text)))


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
    "hi": "They asked you to speak Hindi: reply only in everyday Hindi/Hinglish until they ask for another language.",
    "mr": "They asked you to speak Marathi: reply only in simple spoken Marathi, in Devanagari, until they ask for "
          "another language, even if they mix in Hindi or English words.",
    "en": "They asked you to speak English: reply only in plain Indian English, all in English letters, until they "
          "ask for another language. Say amounts as English words.",
}


LANGUAGE_NOTE = {
    "hi": "The caller is speaking Hindi. Reply in everyday Hinglish.",
    "mr": "The caller is speaking Marathi. Reply in simple spoken Marathi, in Devanagari (\"हो, ठीक आहे.\").",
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
