"""What the caller's words say about the turn: a listening "हाँ" over the agent, a finished answer, or a sentence
that is still going ("...और", "अ...", half a phone number). English and Indian English, Hindi (Devanagari and
Roman) and Marathi, plus the listening words and short yes/no of Bengali, Gujarati, Punjabi, Odia, Tamil, Telugu,
Kannada and Malayalam."""

from __future__ import annotations

import re

# Letters of every Indian script, with their vowel signs and joiners (Python's \w alone splits "சரி" in two), but not
# the danda "।" that ends a sentence in all of them.
WORD = re.compile(r"[\w\u0900-\u0963\u0966-\u0D7F\u200C\u200D]+")
_QUESTION_TAIL = re.compile(r"(?:^|\s)(?:ना|न|क्या|na|kya)\s*[?।.!]*\s*$", re.IGNORECASE)

SHORT_REPLIES = {
    "yes", "yeah", "yep", "no", "nope", "ok", "okay", "sure", "right", "fine", "done", "correct", "thanks", "thank you",
    "haan", "han", "ha", "haa", "ji", "haan ji", "ha ji", "nahi", "nahin", "theek", "theek hai", "thik hai", "achha",
    "acha", "bilkul", "ho", "nako", "nahi ji",
    "हाँ", "हां", "जी", "हाँ जी", "हां जी", "जी हाँ", "नहीं", "ना", "ठीक", "ठीक है", "ओके", "अच्छा", "बिल्कुल",
    "सही", "धन्यवाद", "हो", "होय", "नाही", "बरं", "चालेल", "हो ना",
    # Indian English and Hinglish
    "haanji", "hanji", "ji haan", "correct", "exactly", "absolutely", "of course", "sahi hai", "nahi nahi", "no no",
    "जी नहीं", "नहीं नहीं", "हाँ सही है", "सही है", "हाँ बिल्कुल", "जी बिल्कुल", "कोई बात नहीं",
    # Bengali, Gujarati, Punjabi, Odia
    "হ্যাঁ", "হ্যা", "না", "ঠিক আছে", "আচ্ছা", "હા", "ના", "નહીં", "બરાબર", "ਹਾਂ", "ਹਾਂ ਜੀ", "ਨਹੀਂ", "ਠੀਕ ਹੈ",
    "ହଁ", "ନା", "ନାହିଁ", "ଠିକ ଅଛି",
    # Tamil, Telugu, Kannada, Malayalam
    "ஆமா", "ஆமாம்", "இல்ல", "இல்லை", "சரி", "வேண்டாம்", "అవును", "లేదు", "సరే", "వద్దు", "ಹೌದು", "ಇಲ್ಲ", "ಸರಿ",
    "ಬೇಡ", "അതെ", "ഇല്ല", "ശരി", "വേണ്ട",
}
# "Sir", "madam", "भैया" added to a reply ("नहीं सर", "ok madam") don't change what it says.
HONORIFICS = {
    "sir", "madam", "mam", "maam", "ma", "am", "bhaiya", "bhai", "didi", "boss", "ji", "jee",
    "सर", "मैडम", "मैम", "मॅडम", "भैया", "भाई", "दीदी", "जी", "साहब", "ਜੀ", "ਸਰ", "சார்", "మేడం", "సార్", "ಸರ್",
}
TRAILING_WORDS = {
    # English
    "and", "or", "but", "so", "because", "the", "a", "an", "to", "of", "for", "with", "in", "on", "at", "my", "your",
    "our", "is", "are", "was", "i", "we", "that", "which", "if", "when", "then", "like", "um", "uh", "hmm", "er",
    # Hinglish
    "aur", "ki", "ke", "ka", "ko", "mein", "me", "se", "to", "toh", "par", "lekin", "ya", "matlab", "jaise", "woh",
    "wo", "yeh", "ye", "jo", "abhi", "bhi", "main",
    # Hindi
    "और", "कि", "की", "के", "का", "को", "में", "से", "तो", "पर", "लेकिन", "या", "मतलब", "जैसे", "वो", "वह", "ये",
    "यह", "जो", "अभी", "भी", "मैं", "हम", "आप", "मेरा", "मेरी", "मेरे", "क्योंकि", "अगर", "जब",
    # Marathi
    "आणि", "पण", "म्हणजे", "तर", "ला", "चा", "ची", "चे", "मी", "आम्ही", "की", "कारण", "जर",
}

# Thinking aloud, not words: a turn that stops on one is still going ("मेरा order number है, अ...").
HESITATIONS = {"um", "umm", "ummm", "uh", "uhh", "uhm", "er", "erm", "अ", "अं", "अम", "अम्म", "उम", "उम्म", "अऽ"}
# A murmur means "yes" to a yes/no question, but only "I'm thinking" to "what's your name?".
MURMURS = {"hmm", "hm", "hmmm", "mm", "mmm", "mhm", "हम्म", "हम", "हम्मम", "हूँ", "हूं", "ம்ம்", "మ్మ్", "ಹೂಂ", "ഉം", "হুম"}
# What a caller says while the agent talks to show they're listening, not to take the turn ("हाँ", "हम्म", "अच्छा,
# ठीक है", "ok sir", "हाँ हाँ बोलिए"). Anything else in the line, such as "नहीं", a number or a day, makes it a real
# interruption.
BACKCHANNEL_WORDS = {
    "haan", "han", "haa", "ha", "ji", "jee", "jii", "haanji", "hanji", "haanjee", "hanjee", "achha", "acha", "accha",
    "achcha", "acchha", "theek", "thik", "hai", "ok", "okay", "okk", "sahi", "right", "yes", "yeah", "yep", "yup",
    "sure", "ho", "hoy", "correct", "exactly", "alright", "fine", "got", "it", "i", "see", "uh",
    "हाँ", "हां", "हा", "जी", "उम्म", "अच्छा", "ठीक", "है", "ओके", "सही", "हो", "होय", "बरं", "हाँजी", "हांजी",
    # "Go on": said over the agent, it asks it to carry on.
    "बोलिए", "बोलिये", "बोलो", "बताइए", "बताइये", "बताओ", "bolo", "boliye", "bataiye", "batao", "go", "ahead",
    "continue", "सांगा", "बोला",
    # Marathi बरं in English letters
    "bara", "baraa", "barr",
    # Bengali, Gujarati, Punjabi, Odia
    "হ্যাঁ", "হ্যা", "আচ্ছা", "ঠিক", "আছে", "ওকে", "জি", "હા", "હાં", "બરાબર", "સારું", "ઓકે", "જી", "ਹਾਂ", "ਜੀ",
    "ਹਾਂਜੀ", "ਠੀਕ", "ਹੈ", "ਅੱਛਾ", "ਓਕੇ", "ହଁ", "ଠିକ", "ଅଛି", "ହଉ", "ଆଜ୍ଞା",
    # Tamil, Telugu, Kannada, Malayalam (and how they're often written in English letters)
    "ஆமா", "ஆமாம்", "சரி", "சரிங்க", "ஆமாங்க", "ஓகே", "అవును", "సరే", "ఓకే", "హా", "ఆ", "ಹೌದು", "ಸರಿ", "ಹಾ", "ಓಕೆ",
    "അതെ", "ശരി", "ഓക്കെ", "ആ", "aama", "aamam", "sari", "seri", "avunu", "sare", "haudu", "athe", "shari", "sheri",
} | MURMURS | HONORIFICS | {"umm", "ummm"}
# "ना" alone is "no", but after a listening word it is a tag: "हो ना", "हाँ ना", "ho na bara".
TAG_WORDS = {"na", "naa", "ना"}
# "हाँ जी हाँ जी" is still listening; five "हाँ" in a row is "got it, move on", so the agent stops.
BACKCHANNEL_MAX_WORDS = 4
# While the greeting plays, a "हेलो?" means the line just connected and they're listening, not a new question.
HELLO_WORDS = {"hello", "helo", "hallo", "hullo", "हेलो", "हैलो", "हलो", "हॅलो", "হ্যালো", "ஹலோ", "హలో", "ಹಲೋ", "ഹലോ"}
# The caller hasn't finished when the line stops on one of these, even if the turn model says they have.
HOLD_WORDS = {
    "and", "or", "but", "because", "means", "aur", "lekin", "ya", "matlab", "kyunki", "ki", "yani", "jaise", "taaki",
    "और", "लेकिन", "या", "मतलब", "क्योंकि", "कि", "अगर", "जब", "यानी", "यानि", "जैसे", "ताकि", "आणि", "पण", "म्हणजे",
    "कारण", "जर",
    # Marathi in English letters ("cancel karaycha aahe ani")
    "ani", "aani", "mhanje", "mhanaje",
} | HESITATIONS
# "…toh" ("agar kal nahi aaya toh") is the first half of an if-then: unfinished, unless it is asked ("नहीं आया तो?").
THEN_WORDS = {"toh", "to", "तो"}
# Digits read out as words, in groups ("नौ आठ सात", "double nine eight"): half a phone number keeps the turn open
# however it is written.
_DIGIT_WORDS = {
    "zero", "oh", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "शून्य", "ज़ीरो", "जीरो", "एक", "दो", "तीन", "चार", "पाँच", "पांच", "छह", "छः", "छे", "सात", "आठ", "नौ",
    "दोन", "पाच", "सहा", "नऊ", "ek", "do", "teen", "char", "paanch", "panch", "chhe", "chhah", "saat", "aath", "nau",
}
_REPEATERS = {"double": 2, "triple": 3, "डबल": 2, "ट्रिपल": 3}
# The caller searching for a word ("वो जो, क्या बोलते हैं"): they're mid-sentence, not asking.
THINKING_TAILS = (
    "क्या बोलते हैं", "क्या कहते हैं", "क्या बोलते", "क्या कहते", "वो क्या है ना", "क्या नाम है उसका",
    "kya bolte hain", "kya kehte hain", "kya bolte", "kya kehte", "wo kya hai na", "woh kya hai na",
    "what do you call it", "what is it called", "what's it called", "काय म्हणतात", "काय म्हणतात ते", "काय बोलतात",
)
_THINKING_TAIL_WORDS = [tuple(WORD.findall(p.lower())) for p in THINKING_TAILS]
# The agent asked for a detail, not a yes or no: a "हम्म" back is them thinking.
_OPEN_QUESTION = re.compile(
    r"\b(?:what|which|when|where|who|how|why|name|number|address)\b|क्या\s*है|कौन|कब|कहाँ|कहां|कितन|कैसे|"
    r"नाम|नंबर|number|पता|address|काय|कधी|कुठे|किती|कसं|कोण",
    re.IGNORECASE,
)


def asks(text: str) -> bool:
    """The line is a question ("order confirm हो गया ना?"), so a canned goodbye would ignore it."""
    text = (text or "").strip()
    return "?" in text or bool(_QUESTION_TAIL.search(text))


def is_backchannel(text: str, *, greeting: bool = False) -> bool:
    """Only listening words ("हाँ", "हम्म", "ok sir", "हाँ हाँ बोलिए"): the caller is following along, not taking
    the turn. With `greeting`, a "हेलो" counts too: during the opening line it only says the call connected."""
    words = WORD.findall((text or "").lower())
    allowed = BACKCHANNEL_WORDS | HELLO_WORDS if greeting else BACKCHANNEL_WORDS
    return 0 < len(words) <= BACKCHANNEL_MAX_WORDS and all(
        w in allowed or (i and w in TAG_WORDS) for i, w in enumerate(words))


def _digits_at_end(words: list[str]) -> int:
    """How many digits the line ends on, written as digits or read out as words ("double nine eight" is 3)."""
    count = 0
    for word in reversed(words):
        if word.isdigit():
            count += len(word)
        elif word in _DIGIT_WORDS:
            count += 1
        elif word in _REPEATERS:
            count += _REPEATERS[word] - 1  # "double" repeats the digit after it, already counted once
        else:
            break
    return count


def _short_reply(words: list[str]) -> bool:
    """A plain yes, no or okay, with or without "sir" or "जी" ("नहीं सर", "हाँ जी", "correct madam")."""
    core = [w for w in words if w not in HONORIFICS] or words
    return " ".join(core) in SHORT_REPLIES or " ".join(words) in SHORT_REPLIES


def turn_hint(text: str, agent_line: str) -> bool | None:
    """True when the words clearly finish the turn (a bare "हाँ" to a question the agent just asked), False when
    clearly not (a trailing "और", digits still being read out), None when the words can't tell and the turn model
    decides."""
    text = text.strip()
    words = WORD.findall(text.lower())
    if not words:
        return None
    if text.endswith(("...", "…", ",", "-")) or words[-1] in HOLD_WORDS:
        return False
    if words[-1] in THEN_WORDS and len(words) > 1 and not text.endswith("?"):
        return False
    if "?" not in text and any(len(words) > len(t) and tuple(words[-len(t):]) == t for t in _THINKING_TAIL_WORDS):
        return False  # "वो जो, क्या बोलते हैं": searching for a word; alone, it could be a real question
    if (words[-1].isdigit() or words[-1] in _DIGIT_WORDS) and 3 <= _digits_at_end(words) < 10:
        return False  # part of a phone number or an order number, read out in groups
    if (_short_reply(words) or is_backchannel(text)) and asks(agent_line):
        if all(w in MURMURS or w in HONORIFICS for w in words) and _OPEN_QUESTION.search(agent_line):
            return None  # "हम्म" to "आपका नाम?" is them thinking; the turn model decides
        return True
    return None


def endpoint_delay(text: str, short: float, long: float) -> float:
    """Silence needed before committing the turn, judged from the transcript (used without the turn model)."""
    text = text.strip()
    if not text:
        return long
    if text.endswith(("...", "…", ",", "-")):
        return long
    if text[-1] in ".?!।॥":
        return short
    words = WORD.findall(text.lower())
    if not words:
        return long
    if _short_reply(words):
        return short
    if words[-1] in TRAILING_WORDS or words[-1] in HOLD_WORDS:
        return long
    return min(long, max(short, short * 2))


def same_words(a: str, b: str) -> bool:
    return WORD.findall(a.lower()) == WORD.findall(b.lower())


def word_count(text: str) -> int:
    return len(WORD.findall(text or ""))
