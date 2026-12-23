"""The eval corpus: JSON files of cases, read from a folder.

A file holds one case or a list of them. Two kinds:

A **speech** case checks what the voice reads for a line the model wrote:

    {"id": "amount-lakh", "kind": "speech", "language": "hi", "tags": ["amounts"],
     "reply": "आपका loan ₹2.5 लाख का है।",
     "expect": ["आपका loan two lakh fifty thousand rupees का है।"]}

`expect` is the exact sentences the voice gets. Instead (or as well), `contains` and `absent` list text that must or
must not be in them. `previous` is the agent's line before this one (openers are varied against it).

A **call** case plays a caller against a real session and checks the turn-taking:

    {"id": "number-pause", "kind": "call", "language": "hi", "tags": ["numbers"],
     "replies": ["जी, नोट कर लिया।"],
     "steps": [["say", "mera number hai nau aath saat"], ["pause", 1.0], ["say", "chhe paanch chaar"], ["pause", 3]],
     "expect": {"turns": ["mera number hai nau aath saat chhe paanch chaar"]}}

Steps:
- `["say", heard, seconds?]`: the caller talks; the recognizer returns `heard`. Seconds default to the words' length.
- `["audio", "clips/x.wav", heard]`: recorded caller audio (8 or 16 kHz WAV, relative to the case file). A case with
  audio runs through the real Silero VAD and Smart Turn models.
- `["noise", seconds]`: loud audio with no words in it (a cough, a horn).
- `["pause", seconds]`: silence.
- `["wait", state]`: wait until the agent is "speaking", "thinking" or "listening".

`expect` for a call:
- `turns`: the caller's turns as the session should end them, in order (on_turn_end texts).
- `over_agent`: what the caller's speech over the agent was: "backchannel" (the agent should go on), "interruption"
  (it should stop) or "noise" (it should go on).
- `hold`: the caller asked the agent to wait.

`config` holds SessionConfig overrides; `turn_prob` is what the stand-in audio turn model says in a scripted case
(1.0, "finished", by default: the words then decide whether the turn stays open).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

KINDS = ("speech", "call")
OVER_AGENT = ("backchannel", "interruption", "noise")
STEP_KINDS = ("say", "audio", "noise", "pause", "wait")


class CorpusError(ValueError):
    pass


@dataclass
class Case:
    id: str
    kind: str
    language: str = "hi"
    tags: list[str] = field(default_factory=list)
    note: str = ""
    source: Path | None = None
    # speech
    reply: str = ""
    previous: str = ""
    expect_lines: list[str] | None = None
    contains: list[str] = field(default_factory=list)
    absent: list[str] = field(default_factory=list)
    # call
    steps: list[list] = field(default_factory=list)
    replies: list = field(default_factory=list)
    expect_turns: list[str] | None = None
    over_agent: str | None = None
    hold: bool | None = None
    config: dict = field(default_factory=dict)
    turn_prob: float = 1.0

    @property
    def has_audio(self) -> bool:
        return any(step[0] == "audio" for step in self.steps)

    def audio_path(self, name: str) -> Path:
        base = self.source.parent if self.source else Path.cwd()
        return (base / name).resolve()


def _case(raw: dict, source: Path | None) -> Case:
    where = f"{source}: {raw.get('id', '?')}" if source else str(raw.get("id", "?"))
    if not isinstance(raw, dict) or not raw.get("id"):
        raise CorpusError(f"{where}: a case needs an id")
    kind = raw.get("kind")
    if kind not in KINDS:
        raise CorpusError(f"{where}: kind must be one of {', '.join(KINDS)}")
    case = Case(id=str(raw["id"]), kind=kind, language=raw.get("language", "hi"), tags=list(raw.get("tags", [])),
                note=raw.get("note", ""), source=source, config=dict(raw.get("config", {})))
    if kind == "speech":
        if not raw.get("reply"):
            raise CorpusError(f"{where}: a speech case needs a reply")
        case.reply = raw["reply"]
        case.previous = raw.get("previous", "")
        expect = raw.get("expect")
        case.expect_lines = [expect] if isinstance(expect, str) else expect
        case.contains = list(raw.get("contains", []))
        case.absent = list(raw.get("absent", []))
        if case.expect_lines is None and not case.contains and not case.absent:
            raise CorpusError(f"{where}: a speech case needs expect, contains or absent")
        return case
    steps = raw.get("steps")
    if not steps:
        raise CorpusError(f"{where}: a call case needs steps")
    for step in steps:
        if not isinstance(step, list) or not step or step[0] not in STEP_KINDS:
            raise CorpusError(f"{where}: bad step {step!r}; steps start with one of {', '.join(STEP_KINDS)}")
    case.steps = steps
    case.replies = list(raw.get("replies", []))
    case.turn_prob = float(raw.get("turn_prob", 1.0))
    expect = raw.get("expect", {})
    case.expect_turns = expect.get("turns")
    case.over_agent = expect.get("over_agent")
    case.hold = expect.get("hold")
    if case.over_agent is not None and case.over_agent not in OVER_AGENT:
        raise CorpusError(f"{where}: over_agent must be one of {', '.join(OVER_AGENT)}")
    if case.expect_turns is None and case.over_agent is None and case.hold is None:
        raise CorpusError(f"{where}: a call case needs expect.turns, expect.over_agent or expect.hold")
    return case


def load(path: str | Path) -> list[Case]:
    """Every case in a JSON file, or in all JSON files under a folder (sorted by path). Ids must be unique."""
    path = Path(path)
    files = sorted(path.rglob("*.json")) if path.is_dir() else [path]
    cases: list[Case] = []
    for file in files:
        if file.name == "baseline.json":
            continue
        try:
            data = json.loads(file.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise CorpusError(f"{file}: {exc}") from exc
        for raw in data if isinstance(data, list) else [data]:
            cases.append(_case(raw, file))
    seen: set[str] = set()
    for case in cases:
        if case.id in seen:
            raise CorpusError(f"duplicate case id {case.id!r}")
        seen.add(case.id)
    return cases
