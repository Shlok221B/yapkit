"""The Indian-call eval: its corpus loads, its text path matches a real session, and nothing that passed regresses."""

import json
from pathlib import Path

import pytest

from yapkit.eval import CorpusError, load, markdown, run_call_case, run_cases, voice_lines
from yapkit.eval.corpus import _case
from yapkit.replay import Replay, Silence, Speech
from yapkit.config import SessionConfig
from yapkit.tts_names import names_for_tts

CORPUS = Path(__file__).resolve().parent.parent / "corpus"


def test_the_corpus_loads():
    cases = load(CORPUS)
    assert {c.kind for c in cases} == {"speech", "call"}
    assert len({c.id for c in cases}) == len(cases)


def test_bad_cases_are_refused():
    with pytest.raises(CorpusError):
        _case({"id": "x", "kind": "speech"}, None)  # no reply
    with pytest.raises(CorpusError):
        _case({"id": "x", "kind": "call", "steps": [["shout", "hi"]], "expect": {"turns": []}}, None)
    with pytest.raises(CorpusError):
        _case({"id": "x", "kind": "call", "steps": [["say", "hi"]], "expect": {"over_agent": "maybe"}}, None)


async def test_voice_lines_match_what_a_session_sends_to_the_voice():
    reply = "Thank you! Aapka order kal aayega. Bill ₹1,250 hai, aur number 9876543210 hai."
    config = SessionConfig(greet_first=False, thinking_fillers=False, turn_detection="vad", hello_check=False,
                           min_endpointing_delay=0.3, max_endpointing_delay=0.8, preemptive_generation=False,
                           record=False, language="hi")
    result = await Replay(replies=[reply], config=config).run([Speech(0.6, heard="order kab aayega"), Silence(2.5)])
    # The built-in voices apply the Indian names themselves; the scripted voice doesn't.
    assert [names_for_tts(line) for line in result.said] == await voice_lines(reply, "hi")


async def test_no_speech_case_that_passed_in_the_baseline_fails_now():
    baseline = json.loads((CORPUS / "baseline.json").read_text(encoding="utf-8"))
    report = await run_cases(load(CORPUS), only="speech", baseline=baseline)
    assert report["regressions"] == [], markdown(report)


async def test_a_call_case_reports_a_cut_off():
    case = _case({"id": "cut", "kind": "call", "language": "hi", "replies": ["जी।", "जी।"],
                  "steps": [["say", "mera number hai nau aath saat"], ["pause", 1.2], ["say", "chhe paanch"],
                            ["pause", 3]],
                  "expect": {"turns": ["mera number hai nau aath saat chhe paanch"]}}, None)
    held = await run_call_case(case)
    assert held.passed and held.outcomes["cut_off"] is False
    # Silence-only endpointing ends the turn in the pause between the groups.
    cut = await run_call_case(case, mode="silence")
    assert cut.outcomes["cut_off"] is True and len(cut.turns) == 2
