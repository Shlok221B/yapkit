"""The Indian-call eval: how natural yapkit's calls are for Hindi, Hinglish, Marathi and Indian English callers, as
numbers.

    python -m yapkit.eval run corpus/                    # every case, report in markdown
    python -m yapkit.eval run corpus/ --compare silence  # and the same calls with silence-only turn ends
    python -m yapkit.eval run corpus/ --only speech      # just what the voice reads (fast, no audio)

From code:

    from yapkit.eval import run
    report = await run("corpus/", modes=("yapkit", "silence"))
    print(report["calls"]["yapkit"]["rates"]["cut_off"])

The corpus format is in yapkit.eval.corpus.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from .calls import MODES, CallResult, run_call_case
from .corpus import Case, CorpusError, load
from .metrics import call_report, markdown, regressions, speech_report
from .speech_text import SpeechResult, run_speech_case, voice_lines

__all__ = ["Case", "CallResult", "CorpusError", "MODES", "SpeechResult", "load", "markdown", "run", "run_cases",
           "run_call_case", "run_speech_case", "voice_lines"]


async def run_cases(cases: list[Case], *, modes=("yapkit",), only: str = "", jobs: int = 4,
                    baseline: dict | None = None, progress=None) -> dict:
    """Run cases and return the report (see yapkit.eval.metrics). Call cases play in real time, `jobs` at a time;
    ones with recorded audio run one at a time, so the models' timing isn't skewed."""
    speech_cases = [c for c in cases if c.kind == "speech" and only in ("", "speech")]
    call_cases = [c for c in cases if c.kind == "call" and only in ("", "calls")]
    report: dict = {"ran": {"speech": [c.id for c in speech_cases], "calls": [c.id for c in call_cases]},
                    "scripted_only": bool(call_cases) and not any(c.has_audio for c in call_cases)}
    if speech_cases:
        report["speech"] = speech_report([await run_speech_case(c) for c in speech_cases])
    if call_cases:
        report["calls"] = {}
        scripted = asyncio.Semaphore(max(1, jobs))
        recorded = asyncio.Semaphore(1)

        async def one(case: Case, mode: str) -> CallResult:
            async with recorded if case.has_audio else scripted:
                result = await run_call_case(case, mode)
            if progress:
                progress(result)
            return result

        for mode in modes:
            results = await asyncio.gather(*(one(c, mode) for c in call_cases))
            report["calls"][mode] = call_report(list(results))
    if baseline is not None:
        report["regressions"] = regressions(report, baseline)
    return report


async def run(path: str | Path, **options) -> dict:
    """Load a corpus folder or file and run it. Options as for run_cases."""
    return await run_cases(load(path), **options)
