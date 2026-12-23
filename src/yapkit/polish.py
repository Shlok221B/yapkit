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
    "- Write phone numbers, OTPs and codes as digits (\"98765 43210\"), amounts with ₹ (\"₹1,250\", \"₹2.5 लाख\"), "
    "never in words (not \"बारह सौ पचास रुपये\"), and dates as \"21 December\": the voice reads them the way people "
    "say them.\n"
    "- Don't open every reply with the same word, and never with \"Great question\", \"Absolutely\" or "
    "\"Certainly\"."
)
_STYLE_BY_LANGUAGE = {
    "hi": (
        "- Hindi: everyday Hinglish, the way people in Indian cities speak. Hindi words in Devanagari; the English "
        "words people really use on calls (order, payment, address, slot, confirm, cancel, details, time) in "
        "English letters. Never write Hindi in English letters: \"हाँ बिल्कुल, आपकी आवाज़ clear आ रही है\", not "
        "\"Haan bilkul, aapki awaaz clear aa rahi hai\". Always \"आप\". Not written Hindi: never कृपया, प्रतीक्षा, "
        "सहायता, उपलब्ध, सूचित, प्रदान, अनुरोध, पुष्टि, सुनिश्चित, असुविधा, यदि."
    ),
    "mr": (
        "- Marathi: spoken Marathi as people say it (\"हो, करतो\", \"बरं\", \"सांगा ना\"), in Devanagari, with the "
        "same everyday English words, never Marathi in English letters (\"तुमचा order उद्या येईल\", not "
        "\"Tumcha order udya yeil\"). Not formal written Marathi."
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
# feminine; a "करना" verb after the noun changes with it). "उत्तर" (also "north") and "आरक्षण" ("booking" is
# feminine in Hinglish) are left alone.

# Devanagari letters and signs, without the danda "।" and "॥" that end a sentence.
_DEV = "\u0900-\u0963\u0966-\u097F"
_START = rf"(?<![{_DEV}\w])"
_END = rf"(?![{_DEV}\w])"


def _word(pattern: str) -> re.Pattern:
    return re.compile(_START + pattern + _END)


# The forms of "करना" after a formal noun ("सूचित करेंगे", "प्रदान किया"), and what each becomes with the spoken
# verb instead: "बता" (to tell) for सूचित, "दे" (to give) for प्रदान.
_KAR_FORMS = {
    "बता": {
        "करता": "बताता", "करती": "बताती", "करते": "बताते", "करेंगे": "बता देंगे", "करेंगी": "बता देंगी",
        "करेगा": "बता देगा", "करेगी": "बता देगी", "करूँगा": "बता दूँगा", "करूंगा": "बता दूँगा", "करूँगी": "बता दूँगी",
        "करूंगी": "बता दूँगी", "करें": "बताएँ", "कीजिए": "बताइए", "कीजिये": "बताइए", "करिए": "बताइए",
        "करिये": "बताइए", "किया": "बताया", "कर": "बता", "करना": "बताना", "करने": "बताने",
    },
    "दे": {
        "करता": "देता", "करती": "देती", "करते": "देते", "करेंगे": "देंगे", "करेंगी": "देंगी", "करेगा": "देगा",
        "करेगी": "देगी", "करूँगा": "दूँगा", "करूंगा": "दूँगा", "करूँगी": "दूँगी", "करूंगी": "दूँगी", "करें": "दें",
        "कीजिए": "दीजिए", "कीजिये": "दीजिए", "करिए": "दीजिए", "करिये": "दीजिए", "किया": "दिया", "की": "दी",
        "किए": "दिए", "किये": "दिए", "कर": "दे", "करना": "देना", "करने": "देने",
    },
}


_FEMININE = {"आपका": "आपकी", "आपके": "आपकी", "मेरा": "मेरी", "मेरे": "मेरी", "हमारा": "हमारी", "हमारे": "हमारी",
             "उसका": "उसकी", "उसके": "उसकी", "इसका": "इसकी", "इसके": "इसकी", "उनका": "उनकी", "उनके": "उनकी",
             "अपना": "अपनी", "अपने": "अपनी"}


_MASCULINE = {v: k for k, v in _FEMININE.items() if k.endswith("ा")}  # "आपकी" → "आपका"
# A swap that changes a noun's gender changes the verb after it: "आपका विवरण मिल गया" → "आपकी details मिल गई",
# "आपकी पुष्टि हो गई" → "आपका confirmation हो गया". Only these verb words change, and only up to the end of the clause.
_TO_FEMININE = {"गया": "गई", "गए": "गई", "हुआ": "हुई", "हुए": "हुई", "था": "थी", "थे": "थी", "मिला": "मिली",
                "मिले": "मिली", "आया": "आई", "आए": "आई", "भेजा": "भेजी", "भेजे": "भेजी", "दिया": "दी", "दिए": "दी",
                "किया": "की", "रहा": "रही", "रहे": "रही", "जाएगा": "जाएगी", "जाएँगे": "जाएगी", "होगा": "होगी"}
_TO_MASCULINE = {"गई": "गया", "गईं": "गया", "हुई": "हुआ", "थी": "था", "मिली": "मिला", "आई": "आया", "भेजी": "भेजा",
                 "दी": "दिया", "रही": "रहा", "जाएगी": "जाएगा", "होगी": "होगा"}
_CLAUSE_END = {"और", "कि", "लेकिन", "पर", "तो", "या", "क्योंकि", "जब", "अगर"}


def _agree(rest: str, forms: dict[str, str]) -> str:
    """The words after a swapped noun, with the ones that agree with it in its new gender."""
    parts = re.split(r"(\s+)", rest)
    for i, word in enumerate(parts):
        if word in _CLAUSE_END:
            break
        parts[i] = forms.get(word, word)
    return "".join(parts)


_VERB_RUN = r"((?:\s+[^\s।.!?,]+){0,5})"


def _kar_swap(noun: str, verb: str) -> tuple[re.Pattern, object]:
    forms = _KAR_FORMS[verb]
    alternatives = "|".join(sorted(map(re.escape, forms), key=len, reverse=True))
    return _word(rf"{noun}\s+({alternatives})"), lambda m: forms[m.group(1)]


# (pattern, spoken form, language): "hi" swaps only in a Hindi sentence, "mr" only in a Marathi one, "" in both. A
# Hindi word in a Marathi sentence ("ज़रूरी आहे") is as wrong as a written one.
_SWAPS: list[tuple[re.Pattern, object, str]] = [
    (_word(r"कृपया\s+प्रतीक्षा\s+(?:करें|कीजिए|कीजिये)"), "एक मिनट रुकिए", "hi"),
    (_word(r"प्रतीक्षा\s+(?:करें|कीजिए|कीजिये)"), "रुकिए", "hi"),
    (_word(r"प्रतीक्षा\s+करा"), "थांबा", "mr"),
    (_word(r"प्रतीक्षा"), "इंतज़ार", "hi"),  # "प्रतीक्षा कर रहे हैं" → "इंतज़ार कर रहे हैं"
    (_word(r"असुविधा\s+के\s+लिए\s+(?:हमें\s+)?खेद\s+है"), "तकलीफ़ के लिए sorry", "hi"),
    (_word(r"(?:हमें\s+)?खेद\s+है"), "sorry", "hi"),
    (_word(r"क्षमा\s+(?:करें|कीजिए|कीजिये|करा|चाहते\s+हैं|चाहती\s+हूँ|चाहती\s+हूं|चाहता\s+हूँ|चाहता\s+हूं)"), "sorry", ""),
    (_word(r"क्षमस्व"), "sorry", "mr"),
    (_word(r"क्षमा"), "माफ़ी", "hi"),
    (_word(r"असुविधा"), "तकलीफ़", "hi"),
    # "हम आपसे अनुरोध करते हैं कि आप…" → "आप…": the polite verb that follows already asks.
    (_word(r"(?:हम\s+)?आपसे\s+(?:अनुरोध|निवेदन)\s+(?:है|करते\s+हैं|करती\s+हूँ|करती\s+हूं|करता\s+हूँ|करता\s+हूं)\s+कि")
     , "", "hi"),
    (_word(r"अनुरोध|निवेदन"), "request", "hi"),
    (_word(r"सूचित\s+(?:कर\s+)?(?:किया|दिया)\s+जाएगा"), "बता दिया जाएगा", "hi"),
    (_word(r"सूचित\s+कर\s+(दिया|दी|दिए|देंगे|देंगी|दूँगा|दूँगी|दूंगा|दूंगी|देगा|देगी)"), r"बता \1", "hi"),
    _kar_swap("सूचित", "बता") + ("hi",),
    (_word(r"सूचित\s+करू"), "कळवू", "mr"),
    (_word(r"सूचित\s+करा"), "कळवा", "mr"),
    (_word(r"सूचित\s+करतो"), "कळवतो", "mr"),
    (_word(r"सूचित\s+केले\s+जाईल"), "कळवलं जाईल", "mr"),
    _kar_swap("प्रदान", "दे") + ("hi",),
    # "आपकी पुष्टि हो गई" → "आपका confirmation हो गया": "confirm हो गई" after "आपकी" doesn't parse.
    (re.compile(_START + r"(आपकी|मेरी|हमारी|उसकी|इसकी|उनकी|अपनी)\s+पुष्टि(?!\s+(?:कर|की|किया))" + _END + _VERB_RUN),
     lambda m: f"{_MASCULINE[m.group(1)]} confirmation{_agree(m.group(2), _TO_MASCULINE)}", "hi"),
    (_word(r"की\s+पुष्टि"), "पुष्टि", "hi"),  # "booking की पुष्टि हो गई" → "booking confirm हो गई"
    (re.compile(_START + r"पुष्टि\s+(?=कर|हो|की|किया)"), "confirm ", "hi"),
    (_word(r"ची\s+पुष्टी"), "पुष्टी", "mr"),
    (re.compile(_START + r"पुष्टी\s+(?=कर|झाल|केल)"), "confirm ", "mr"),
    (re.compile(_START + r"सुनिश्चित\s+(?=कर|किया)"), "पक्का ", "hi"),
    (_word(r"प्राप्त\s+हो\s+गया"), "मिल गया", "hi"),
    (_word(r"प्राप्त\s+हो\s+गई"), "मिल गई", "hi"),
    (_word(r"प्राप्त\s+हो\s+गए"), "मिल गए", "hi"),
    (_word(r"प्राप्त\s+हुआ"), "मिला", "hi"),
    (_word(r"प्राप्त\s+हुई"), "मिली", "hi"),
    (_word(r"प्राप्त\s+हुए"), "मिले", "hi"),
    (_word(r"प्राप्त\s+होगा"), "मिलेगा", "hi"),
    (_word(r"प्राप्त\s+होगी"), "मिलेगी", "hi"),
    (_word(r"प्राप्त\s+होंगे"), "मिलेंगे", "hi"),
    (_word(r"प्राप्त\s+करें"), "लें", "hi"),
    (_word(r"प्राप्त\s+कर(?=\s+(?:सकते|सकती|सकता|लें|लीजिए))"), "ले", "hi"),
    (_word(r"सहायता"), "मदद", "hi"),
    (_word(r"सहाय्य"), "मदत", "mr"),
    (_word(r"उपलब्ध"), "available", ""),
    (_word(r"संपर्क"), "contact", ""),
    (_word(r"भुगतान"), "payment", "hi"),
    (_word(r"दूरभाष"), "phone", ""),
    (_word(r"भ्रमणध्वनी"), "mobile", "mr"),
    (_word(r"शीघ्र"), "जल्दी", "hi"),
    (_word(r"तत्काल"), "तुरंत", "hi"),
    (_word(r"प्रश्न"), "सवाल", "hi"),  # Marathi says प्रश्न
    (_word(r"अवश्य"), "ज़रूर", "hi"),
    (_word(r"निःसंदेह"), "बिल्कुल", "hi"),
    (_word(r"आवश्यकता"), "ज़रूरत", "hi"),
    (_word(r"आवश्यक"), "ज़रूरी", "hi"),
    (_word(r"आवश्यक\s+आहे"), "गरजेचं आहे", "mr"),
    (_word(r"केवल"), "सिर्फ़", "hi"),
    (_word(r"यदि"), "अगर", "hi"),
    (_word(r"किंतु|किन्तु|परंतु|परन्तु"), "लेकिन", "hi"),
    (_word(r"तथा|एवं"), "और", "hi"),
    (_word(r"अतः"), "तो", "hi"),
    (_word(r"के\s+हेतु|हेतु"), "के लिए", "hi"),
    (_word(r"वर्तमान\s+में"), "अभी", "hi"),
    (_word(r"अत्यंत"), "बहुत", "hi"),
    (_word(r"अधिक"), "ज़्यादा", "hi"),
    (_word(r"अधिक\s+माहिती"), "जास्त माहिती", "mr"),
    (_word(r"कार्य"), "काम", "hi"),
    (_word(r"प्रयास"), "कोशिश", "hi"),
    (_word(r"उचित"), "सही", "hi"),
    (_word(r"असंभव"), "possible नहीं", "hi"),
    (_word(r"संभव"), "possible", "hi"),
    (_word(r"निःशुल्क|नि:शुल्क"), "free", ""),
    (_word(r"शुल्क"), "charge", "hi"),
    (_word(r"ग्राहक"), "customer", "hi"),
    (_word(r"दिनांक"), "date", "hi"),
    (_word(r"सूचना"), "जानकारी", "hi"),
    # "details" is feminine in Hinglish: "आपका विवरण" → "आपकी details".
    (re.compile(_START + r"(आपका|आपके|मेरा|मेरे|हमारा|हमारे|उसका|उसके|इसका|इसके|उनका|उनके|अपना|अपने)\s+विवरण"
                + _END + _VERB_RUN),
     lambda m: f"{_FEMININE[m.group(1)]} details{_agree(m.group(2), _TO_FEMININE)}", "hi"),
    (re.compile(_START + r"विवरण" + _END + _VERB_RUN), lambda m: "details" + _agree(m.group(1), _TO_FEMININE), "hi"),
    (_word(r"समस्या"), "दिक्कत", "hi"),
    (_word(r"पूर्ण"), "पूरा", "hi"),
    (_word(r"आरंभ|प्रारंभ"), "शुरू", "hi"),
    (_word(r"समाप्त"), "ख़त्म", "hi"),
    # Last: the verb after it is already polite ("कृपया अपना नाम बताइए" → "अपना नाम बताइए").
    (re.compile(_START + r"कृपया" + _END + r"\s*,?\s*"), "", ""),
]
# A Marathi sentence: these words and endings don't occur in Hindi.
_MARATHI = re.compile(
    _START + r"(?:आहे|आहेत|नाही|नाहीये|आम्ही|तुम्ही|तुम्हाला|मला|आपण|करा|करतो|करते\s+आहे|सांगा|झालं|झाला|झाली|"
    r"होईल|येईल|उद्या|आणि|पण|म्हणजे|थांबा|बघा|कळवू|करू|द्या|घ्या|माहिती|ला|चा|ची|चे)" + _END
)


def spoken_words(text: str) -> str:
    """Swap written-only Hindi and Marathi words for the ones people say on the phone, by the sentence's language."""
    if not text or not re.search("[\u0900-\u097F]", text):
        return text
    language = "mr" if _MARATHI.search(text) else "hi"
    for pattern, spoken, only in _SWAPS:
        if not only or only == language:
            text = pattern.sub(spoken, text)
    text = re.sub(r"\s{2,}", " ", text).strip()
    text = re.sub(r"^\s*[,،]\s*", "", text)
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
# Words the style note forbids as an opener ("Absolutely! मैं check करती हूँ"): call-centre English, not how a person
# answers. The rest of the reply already says yes.
_STOCK_OPENER = re.compile(
    r"^\s*(?:absolutely|certainly|definitely)(?:\s+(?:sir|ma'?am|madam|जी))?\s*[,.!।]+\s*", re.IGNORECASE)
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
    """Drop "Great question" always, "Absolutely" and "Certainly" when more follows, and an opener the previous reply
    also started with ("अच्छा, ..." twice in a row). An opener alone is kept if nothing follows it."""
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
            stock = _STOCK_OPENER.match(sentence)
            if stock:
                rest = sentence[stock.end():].strip()
                if not rest:
                    held = sentence  # "Absolutely!" on its own: kept only if nothing follows
                    continue
                sentence = rest[0].upper() + rest[1:]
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
