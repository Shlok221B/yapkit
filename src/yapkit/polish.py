"""What the agent says, shaped for an Indian phone call: a style note for the model, written-only Hindi and Marathi
words swapped for the ones people say, markdown and emojis removed, varied openers, and a pronunciation list.

All of it works on text, before the voice reads it. Nothing here knows about a product or a prompt.
"""

from __future__ import annotations

import re
from collections.abc import AsyncIterable, AsyncIterator

# ---- The style note --------------------------------------------------------------------------------------------
# Sent once, as a second system message after the agent's own instructions, so the prompt cache stays warm.

_STYLE_COMMON = (
    "How to talk on this call. Where your instructions above say otherwise, follow them.\n"
    "- This is a phone call. Talk the way a person in India talks on the phone, not the way people write.\n"
    "- One idea per sentence, usually under 15 words. Answer first, then at most one short question.\n"
    "- No lists, headings, markdown, emojis or brackets. Say several items in one sentence "
    "(\"Monday, Wednesday aur Friday\").\n"
    "- Write phone numbers, OTPs and codes as digits (\"98765 43210\"), amounts with ₹ (\"₹1,250\") and dates as "
    "\"21 December\": the voice reads them the way people say them.\n"
    "- Don't open every reply with the same word, and never with \"Great question\", \"Absolutely\" or "
    "\"Certainly\"."
)
_STYLE_BY_LANGUAGE = {
    "hi": (
        "- Hindi: everyday Hinglish, the way people in Indian cities speak. Hindi words in Devanagari; the English "
        "words people really use on calls (order, payment, address, slot, confirm, cancel, details, time) in "
        "English letters. Always \"आप\". Not written Hindi: never कृपया, प्रतीक्षा, सहायता, उपलब्ध, सूचित, संपर्क."
    ),
    "mr": (
        "- Marathi: spoken Marathi as people say it (\"हो, करतो\", \"बरं\", \"सांगा ना\"), in Devanagari, with the "
        "same everyday English words. Not formal written Marathi."
    ),
    "en": "- English: simple Indian English. \"Sir\" or \"ma'am\" only if the caller uses them first.",
}
STYLE_MARK = "How to talk on this call."


def spoken_style_note(languages) -> str:
    """The style note for an agent that may speak these languages (ISO codes)."""
    blocks = [_STYLE_COMMON] + [_STYLE_BY_LANGUAGE[code] for code in dict.fromkeys(languages) if code in _STYLE_BY_LANGUAGE]
    return "\n".join(blocks)


def add_style_note(messages: list[dict], languages) -> None:
    """Put the style note right after the first system message (the agent's instructions), once."""
    if any(m.get("role") == "system" and str(m.get("content") or "").startswith(STYLE_MARK) for m in messages):
        return
    note = {"role": "system", "content": spoken_style_note(languages)}
    at = 1 if messages and messages[0].get("role") == "system" else 0
    messages.insert(at, note)


# ---- Written words to spoken ones ------------------------------------------------------------------------------
# Only words that are always formal on a call, and whose spoken form keeps the grammar ("सहायता" and "मदद" are both
# feminine). "उत्तर" (also "north") and "आरक्षण" ("booking" is feminine in Hinglish) are left alone.

# Devanagari letters and signs, without the danda "।" and "॥" that end a sentence.
_DEV = "\u0900-\u0963\u0966-\u097F"
_START = rf"(?<![{_DEV}\w])"
_END = rf"(?![{_DEV}\w])"


def _word(pattern: str) -> re.Pattern:
    return re.compile(_START + pattern + _END)


_SPOKEN_SWAPS: list[tuple[re.Pattern, str]] = [
    (_word(r"कृपया\s+प्रतीक्षा\s+(?:करें|कीजिए|कीजिये)"), "एक मिनट रुकिए"),
    (_word(r"प्रतीक्षा\s+(?:करें|कीजिए|कीजिये)"), "रुकिए"),
    (_word(r"प्रतीक्षा\s+करा"), "थांबा"),
    (_word(r"क्षमा\s+(?:करें|कीजिए|कीजिये|करा)"), "sorry"),
    (_word(r"क्षमस्व"), "sorry"),
    (_word(r"सहायता"), "मदद"),
    (_word(r"सहाय्य"), "मदत"),
    (_word(r"उपलब्ध"), "available"),
    (_word(r"संपर्क"), "contact"),
    (_word(r"भुगतान"), "payment"),
    (_word(r"दूरभाष"), "phone"),
    (_word(r"भ्रमणध्वनी"), "mobile"),
    (_word(r"शीघ्र"), "जल्दी"),
    (_word(r"तत्काल"), "तुरंत"),
    (_word(r"प्रश्न"), "सवाल"),
    (_word(r"अवश्य"), "ज़रूर"),
    (_word(r"निःसंदेह"), "बिल्कुल"),
    # Last: the verb after it is already polite ("कृपया अपना नाम बताइए" → "अपना नाम बताइए").
    (re.compile(_START + r"कृपया" + _END + r"\s*,?\s*"), ""),
]


def spoken_words(text: str) -> str:
    """Swap written-only Hindi and Marathi words for the ones people say on the phone."""
    if not text or not re.search("[\u0900-\u097F]", text):
        return text
    for pattern, spoken in _SPOKEN_SWAPS:
        text = pattern.sub(spoken, text)
    text = re.sub(r"\s{2,}", " ", text).strip()
    return text[0].upper() + text[1:] if text[:1].islower() else text  # "Sorry, ..." at the start


# ---- Markdown and emojis ----------------------------------------------------------------------------------------
_LIST_MARKER = re.compile(r"^\s*(?:[-*•▪◦]|\d{1,2}[.)])\s+", re.MULTILINE)
_HEADING = re.compile(r"^\s*#{1,6}\s*", re.MULTILINE)
_EMPHASIS = re.compile(r"(\*\*|__|\*|`+)")
# Not the zero-width joiner: Devanagari uses it for half letters.
_EMOJI = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B50\u2B55\u2190-\u21FF\uFE0F]")


def plain_speech(text: str) -> str:
    """Markdown, list markers and emojis removed: a voice reads "**" and "1." aloud or stumbles on them."""
    if not text:
        return text
    text = _LIST_MARKER.sub("", text)
    text = _HEADING.sub("", text)
    text = _EMPHASIS.sub("", text)
    text = _EMOJI.sub("", text)
    return re.sub(r"[ \t]{2,}", " ", text).strip()


# ---- Openers ----------------------------------------------------------------------------------------------------
# "Great question!" never sounds like a person on an Indian support line.
_PRAISE_OPENER = re.compile(
    r"^\s*(?:that'?s\s+(?:a\s+)?|what\s+a\s+)?(?:great|good|excellent|wonderful)\s+question\s*[,.!]*\s*", re.IGNORECASE)
# An opener counts when punctuation follows it ("अच्छा, ..."), so "अच्छा लगा" or "Sure thing" stay as they are.
_OPENER = re.compile(
    r"^\s*(जी हाँ|जी हां|हाँ जी|हां जी|अच्छा जी|ठीक है जी|ठीक है|ठीक आहे|अच्छा|हाँ|हां|ओके|बरं|हो|"
    r"okay|ok|sure|got it|right|alright|absolutely|certainly|of course|perfect|great|achha|acha|theek hai)"
    r"\s*[,।.!]+\s*",
    re.IGNORECASE,
)
_SAME_OPENER = {"okay": "ok", "ओके": "ok", "हां": "हाँ", "जी हां": "जी हाँ", "हां जी": "हाँ जी", "acha": "अच्छा",
                "achha": "अच्छा", "theek hai": "ठीक है"}


def opener(text: str) -> str:
    """The opening word of a reply ("अच्छा", "ok", "sure"), normalized; "" when it has none."""
    match = _OPENER.match(text or "")
    if not match:
        return ""
    word = match.group(1).lower()
    return _SAME_OPENER.get(word, word)


# After a "जी।" or "ओह…" has played, a reply opening with "अच्छा," or "जी," says the same thing twice.
_AFTER_SOUND = re.compile(
    r"^\s*(?:जी हाँ|जी हां|हाँ जी|हां जी|अच्छा जी|ठीक है जी|ठीक है|ठीक आहे|अच्छा|हाँ|हां|ओके|बरं|हो|जी|ओह|अरे|हम्म|"
    r"okay|ok|sure|got it|right|alright|oh|ah|hmm|achha|acha|theek hai)\s*[,।.!…]+\s*",
    re.IGNORECASE,
)


def after_filler(sentence: str) -> str:
    """The reply's first sentence without an acknowledgement the filler already made ("अच्छा, आपका order…" after
    "जी।" becomes "आपका order…"). "" when the sentence was only that."""
    match = _AFTER_SOUND.match(sentence or "")
    if not match:
        return sentence
    rest = sentence[match.end():].strip()
    return rest[:1].upper() + rest[1:] if rest else ""


async def vary_openers(sentences: AsyncIterable[str], previous: str) -> AsyncIterator[str]:
    """Drop "Great question" always, and an opener the previous reply also started with ("अच्छा, ..." twice in a
    row). An opener alone is kept if nothing follows it."""
    repeat = opener(previous)
    held = ""
    first = True
    async for sentence in sentences:
        if first:
            first = False
            praise = _PRAISE_OPENER.match(sentence)
            if praise:
                sentence = sentence[praise.end():].strip()
                if not sentence:
                    continue
            match = _OPENER.match(sentence)
            if repeat and match and opener(sentence) == repeat:
                rest = sentence[match.end():].strip()
                if not rest:
                    held = sentence
                    continue
                sentence = rest[0].upper() + rest[1:]
        elif held:
            held = ""
        yield sentence
    if held:
        yield held


# ---- Pronunciations ---------------------------------------------------------------------------------------------
class Pronunciations:
    """{"Skitre": "स्किट्रे", "UPI": "U P I"}: whole words, any case, rewritten only in what the voice reads."""

    def __init__(self, table: dict[str, str] | None = None) -> None:
        self.table = {k.lower(): v for k, v in (table or {}).items() if k and v is not None}
        if self.table:
            words = sorted(self.table, key=len, reverse=True)
            self._pattern = re.compile(
                rf"(?<![{_DEV}\w.])(?:{'|'.join(re.escape(w) for w in words)})(?![{_DEV}\w]|\.\w)", re.IGNORECASE)
        else:
            self._pattern = None

    def __call__(self, text: str) -> str:
        if self._pattern is None or not text:
            return text
        return self._pattern.sub(lambda m: self.table[m.group(0).lower()], text)
