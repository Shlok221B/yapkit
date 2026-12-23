"""What the voice reads for a line the model wrote, and the checks on it.

`voice_lines` runs the same steps a session runs on a reply (VoiceSession.reply in session.py): sentences and their
clean-up, the reflex "thank you" and repeated "जी" and opener drops, Devanagari for roman Hindi and Marathi, the
pronunciations, and the built-in Indian names every voice applies. tests/test_eval.py checks it against a real
session, so the two can't drift apart unnoticed.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..fillers import drop_reflex_thanks, drop_repeat_ji
from ..polish import Pronunciations, vary_openers
from ..romanized import to_devanagari
from ..speech import sentences
from ..tts_names import names_for_tts
from .corpus import Case

# Written-only Hindi and Marathi the style note forbids (polish.py, _STYLE_BY_LANGUAGE): none should reach the voice.
WRITTEN_WORDS = ("कृपया", "प्रतीक्षा", "सहायता", "उपलब्ध", "सूचित", "प्रदान", "अनुरोध", "पुष्टि", "सुनिश्चित", "असुविधा",
                 "यदि")
_MARKUP = re.compile(r"[*#`•_]{1,}|[\U0001F000-\U0001FAFF\u2600-\u27BF]")
_UNSPOKEN_NUMBER = re.compile(r"₹|\bRs\.?\s*\d|\d{6,}")


async def _stream(text: str):
    # The model streams words; the session groups them into sentences.
    for word in text.split(" "):
        yield word + " "


async def voice_lines(reply: str, language: str = "hi", previous: str = "",
                      pronunciations: dict[str, str] | None = None) -> list[str]:
    """The sentences the voice is given for `reply`, in order."""
    pronounce = Pronunciations(pronunciations)
    spoken = drop_reflex_thanks(sentences(_stream(reply)))
    spoken = vary_openers(drop_repeat_ji(spoken, previous), previous)
    lines = []
    async for sentence in spoken:
        sentence = to_devanagari(sentence, language)  # what the transcript keeps
        if sentence:
            # VoiceSession.voice_text, then the names step inside every built-in voice.
            lines.append(names_for_tts(pronounce(to_devanagari(sentence, language))))
    return lines


@dataclass
class SpeechResult:
    case: Case
    lines: list[str]
    failures: list[str] = field(default_factory=list)  # what was wrong, in words
    checks: dict[str, bool] = field(default_factory=dict)  # check name -> passed

    @property
    def passed(self) -> bool:
        return not self.failures


async def run_speech_case(case: Case) -> SpeechResult:
    pronunciations = case.config.get("pronunciations")
    lines = await voice_lines(case.reply, case.language, case.previous, pronunciations)
    result = SpeechResult(case, lines)
    joined = " ".join(lines)

    def check(name: str, ok: bool, why: str) -> None:
        result.checks[name] = result.checks.get(name, True) and ok
        if not ok:
            result.failures.append(why)

    if case.expect_lines is not None:
        check("expected", [_norm(x) for x in lines] == [_norm(x) for x in case.expect_lines],
              f"voice got {lines!r}, expected {case.expect_lines!r}")
    for text in case.contains:
        check("expected", text in joined, f"{text!r} missing from {joined!r}")
    for text in case.absent:
        check("expected", text not in joined, f"{text!r} should not be in {joined!r}")
    # Checks every line gets, whatever the case asked for.
    written = [w for w in WRITTEN_WORDS if w in joined]
    check("spoken_words", not written, f"written-only words reach the voice: {', '.join(written)}")
    check("no_markup", not _MARKUP.search(joined), f"markdown or emoji reaches the voice: {joined!r}")
    check("numbers_spoken", not _UNSPOKEN_NUMBER.search(joined), f"an amount or long number is not spoken: {joined!r}")
    return result


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()
