"""What the caller's words say about the turn: a listening "हाँ" over the agent, a finished answer, or a sentence
that is still going ("...और", half a phone number). English, Hindi (Devanagari and Roman) and Marathi."""

from __future__ import annotations

import re

WORD = re.compile(r"[\w\u0900-\u0963\u0966-\u097F]+")  # Devanagari letters, not the danda "।"
_QUESTION_TAIL = re.compile(r"(?:^|\s)(?:ना|न|क्या|na|kya)\s*[?।.!]*\s*$", re.IGNORECASE)
_DIGIT = re.compile(r"\d")

SHORT_REPLIES = {
    "yes", "yeah", "yep", "no", "nope", "ok", "okay", "sure", "right", "fine", "done", "correct", "thanks", "thank you",
    "haan", "han", "ha", "haa", "ji", "haan ji", "ha ji", "nahi", "nahin", "theek", "theek hai", "thik hai", "achha",
    "acha", "bilkul", "ho", "nako", "nahi ji",
    "हाँ", "हां", "जी", "हाँ जी", "हां जी", "जी हाँ", "नहीं", "ना", "ठीक", "ठीक है", "ओके", "अच्छा", "बिल्कुल",
    "सही", "धन्यवाद", "हो", "होय", "नाही", "बरं", "चालेल", "हो ना",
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

# What a caller says while the agent talks to show they're listening, not to take the turn ("हाँ", "हम्म", "अच्छा,
# ठीक है"). Anything else in the line, such as "नहीं", a number or a day, makes it a real interruption.
BACKCHANNEL_WORDS = {
    "haan", "han", "haa", "ha", "ji", "jee", "hmm", "hm", "hmmm", "mm", "mhm", "umm", "achha", "acha", "accha",
    "theek", "thik", "hai", "ok", "okay", "sahi", "right", "yes", "yeah", "yep", "sure", "ho", "hoy",
    "हाँ", "हां", "हा", "जी", "हम्म", "हम", "हम्मम", "हूँ", "हूं", "उम्म", "अच्छा", "ठीक", "है", "ओके", "सही", "हो", "होय", "बरं",
}
BACKCHANNEL_MAX_WORDS = 4
# The caller hasn't finished when the line stops on one of these, even if the turn model says they have.
HOLD_WORDS = {
    "and", "or", "but", "because", "um", "uh", "er", "aur", "lekin", "ya", "matlab", "kyunki", "ki",
    "और", "लेकिन", "या", "मतलब", "क्योंकि", "कि", "अगर", "जब", "आणि", "पण", "म्हणजे", "कारण", "जर",
}


def asks(text: str) -> bool:
    """The line is a question ("order confirm हो गया ना?"), so a canned goodbye would ignore it."""
    text = (text or "").strip()
    return "?" in text or bool(_QUESTION_TAIL.search(text))


def is_backchannel(text: str) -> bool:
    """Only listening words ("हाँ", "हम्म", "ok ji"): the caller is following along, not taking the turn."""
    words = WORD.findall((text or "").lower())
    return 0 < len(words) <= BACKCHANNEL_MAX_WORDS and all(w in BACKCHANNEL_WORDS for w in words)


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
    if words[-1].isdigit() and 3 <= len(_DIGIT.findall(text)) < 10:
        return False  # part of a phone number or an order number, read out in groups
    if (" ".join(words) in SHORT_REPLIES or is_backchannel(text)) and asks(agent_line):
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
    if " ".join(words) in SHORT_REPLIES:
        return short
    if words[-1] in TRAILING_WORDS:
        return long
    return min(long, max(short, short * 2))


def same_words(a: str, b: str) -> bool:
    return WORD.findall(a.lower()) == WORD.findall(b.lower())


def word_count(text: str) -> int:
    return len(WORD.findall(text or ""))
