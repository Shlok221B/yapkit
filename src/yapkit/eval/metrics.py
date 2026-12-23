"""Turn case results into the numbers the eval reports, as JSON and as a markdown table."""

from __future__ import annotations

from collections import defaultdict

from .calls import CallResult
from .speech_text import SpeechResult

# How each call outcome is named in the report. All of them are failures: lower is better.
CALL_OUTCOMES = {
    "cut_off": "Turn ended while the caller was mid-thought",
    "missed_end": "A turn never ended",
    "backchannel_misfire": "A listening word (\"haan\", \"हो\") stopped the agent",
    "false_barge_in": "Noise stopped the agent",
    "missed_barge_in": "Real words did not stop the agent",
    "hold_missed": "\"एक मिनट रुकिए\" was not heard as a hold",
    "hold_false": "A hold was heard where there was none",
}
SPEECH_CHECKS = {
    "expected": "Reads as expected",
    "spoken_words": "No written-only Hindi or Marathi",
    "no_markup": "No markdown or emoji",
    "numbers_spoken": "Amounts and long numbers spoken",
}


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(p / 100 * (len(ordered) - 1))))
    return round(ordered[index])


def speech_report(results: list[SpeechResult]) -> dict:
    by_tag: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    checks: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for r in results:
        for tag in r.case.tags or ["untagged"]:
            by_tag[tag][0] += r.passed
            by_tag[tag][1] += 1
        for name, ok in r.checks.items():
            checks[name][0] += ok
            checks[name][1] += 1
    return {
        "cases": len(results),
        "passed": sum(r.passed for r in results),
        "by_tag": dict(sorted(by_tag.items())),
        "checks": {k: checks[k] for k in SPEECH_CHECKS if k in checks},
        "failures": [{"id": r.case.id, "why": r.failures} for r in results if not r.passed],
        "passing_ids": sorted(r.case.id for r in results if r.passed),
    }


def call_report(results: list[CallResult]) -> dict:
    rates: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    by_tag: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    eou: list[float] = []
    first: list[float] = []
    for r in results:
        for name, bad in r.outcomes.items():
            rates[name][0] += bad
            rates[name][1] += 1
        for tag in r.case.tags or ["untagged"]:
            by_tag[tag][0] += r.passed
            by_tag[tag][1] += 1
        eou += r.eou_ms
        first += r.first_sound_ms
    return {
        "cases": len(results),
        "passed": sum(r.passed for r in results),
        "rates": {k: rates[k] for k in CALL_OUTCOMES if k in rates},
        "by_tag": dict(sorted(by_tag.items())),
        "eou_ms": {"p50": percentile(eou, 50), "p95": percentile(eou, 95), "n": len(eou)},
        "first_sound_ms": {"p50": percentile(first, 50), "p95": percentile(first, 95), "n": len(first)},
        "failures": [{"id": r.case.id, "why": r.failures} for r in results if not r.passed],
        "passing_ids": sorted(r.case.id for r in results if r.passed),
    }


def regressions(report: dict, baseline: dict) -> list[str]:
    """Cases that passed in the baseline and fail now ("speech:id" or "calls:id")."""
    lost = []
    now_speech = set(report.get("speech", {}).get("passing_ids", []))
    lost += [f"speech:{i}" for i in baseline.get("speech", []) if i not in now_speech and _ran(report, "speech", i)]
    calls = report.get("calls", {}).get("yapkit", {})
    now_calls = set(calls.get("passing_ids", []))
    lost += [f"calls:{i}" for i in baseline.get("calls", []) if i not in now_calls and _ran(report, "calls", i)]
    return lost


def _ran(report: dict, section: str, case_id: str) -> bool:
    return case_id in report.get("ran", {}).get(section, [])


def _pct(part: int, whole: int) -> str:
    return f"{100 * part / whole:.0f}% ({part}/{whole})" if whole else "–"


def markdown(report: dict) -> str:
    out = ["# yapkit Indian-call eval", ""]
    speech = report.get("speech")
    if speech and speech["cases"]:
        out += [f"## What the voice reads: {_pct(speech['passed'], speech['cases'])} of lines pass", "",
                "| Check | Pass |", "| --- | --- |"]
        out += [f"| {SPEECH_CHECKS[k]} | {_pct(*v)} |" for k, v in speech["checks"].items()]
        out += ["", "| Tag | Pass |", "| --- | --- |"]
        out += [f"| {tag} | {_pct(*v)} |" for tag, v in speech["by_tag"].items()]
        out.append("")
    calls = report.get("calls") or {}
    if calls:
        modes = list(calls)
        out += ["## Turn-taking (lower is better)", "", "| | " + " | ".join(modes) + " |",
                "| --- |" + " --- |" * len(modes)]
        names = [k for k in CALL_OUTCOMES if any(k in calls[m]["rates"] for m in modes)]
        for name in names:
            cells = [_pct(*calls[m]["rates"][name]) if name in calls[m]["rates"] else "–" for m in modes]
            out.append(f"| {CALL_OUTCOMES[name]} | " + " | ".join(cells) + " |")
        out.append("| Cases passed (higher is better) | "
                   + " | ".join(_pct(calls[m]["passed"], calls[m]["cases"]) for m in modes) + " |")
        out.append("| End-of-turn delay p50 / p95 | "
                   + " | ".join(f"{calls[m]['eou_ms']['p50']} / {calls[m]['eou_ms']['p95']} ms" for m in modes) + " |")
        out.append("")
        if report.get("scripted_only"):
            out += ["Scripted cases (no recorded audio) assume the audio turn model hears every pause as finished, so "
                    "they measure what the words decide.", ""]
    failures = [("speech", f) for f in (speech or {}).get("failures", [])]
    failures += [(f"calls/{m}", f) for m in calls for f in calls[m]["failures"]]
    if failures:
        out += ["## Failures", ""]
        out += [f"- `{where}` **{f['id']}**: " + "; ".join(f["why"]) for where, f in failures]
        out.append("")
    if report.get("regressions"):
        out += ["## Regressions against the baseline", ""] + [f"- {r}" for r in report["regressions"]] + [""]
    return "\n".join(out)
