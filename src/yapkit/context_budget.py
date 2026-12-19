"""Keep every LLM request inside the model's context window.

A call's history only grows: each tool result is raw API JSON, and nothing used to remove it. On Sarvam's 32k
window a long call (order lookups, a quote, a cancel, a new booking) ran out mid-call, the request came back 422,
and the caller heard silence for the rest of the call. `fit` runs before every request:

1. Tool results from earlier turns are shrunk to their useful fields: the turn that asked for them already used
   the full answer, and the facts worth keeping are also in the call notes.
2. If the request is still too big, the oldest turns go first, a tool call always with its results, until it fits.
   The system prompt and the caller's latest turn are never dropped.

Tokens are estimated from characters (no tokenizer for every provider): Latin text at about 3.5 characters a token,
Devanagari and other scripts at about 2, both on the safe side.
"""
from __future__ import annotations

import json
import re

# Models whose window is small enough to need trimming. Others are only cleaned of stale tool output.
CONTEXT_WINDOWS = {
    "sarvam-105b-conversations": 32000,
    "sarvam-105b": 32000,
    "sarvam-m": 32000,
    "sarvam-30b": 32000,
}
# Room left for the provider's own formatting (role tags, tool schema wrapping) and for estimate error.
SAFETY_TOKENS = 1500
# An earlier turn's tool result keeps at most this much after slimming.
OLD_RESULT_CHARS = 700

_LATIN = re.compile(r"[\x00-\x7f]")
# Fields that never help the agent answer: timestamps, payment plumbing, duplicate flags, internal expiry counters.
_DROP_KEYS = {
    "createdAt", "updatedAt", "promisedBy", "paymentStatus", "paymentMethod", "walletUsed", "duplicate",
    "expiresInSeconds", "originalPrice", "id", "category_id", "requestId", "idempotencyKey", "raw",
}


def context_window(section: dict) -> int | None:
    """The window for this LLM config: an explicit `context_window`, else a known model's, else None (no trim)."""
    explicit = section.get("context_window")
    if explicit:
        return int(explicit)
    return CONTEXT_WINDOWS.get(str(section.get("model") or ""))


def estimate_text(text: str) -> int:
    if not text:
        return 0
    latin = len(_LATIN.findall(text))
    other = len(text) - latin
    return int(latin / 3.5 + other / 2) + 1


def estimate_message(message: dict) -> int:
    total = 4 + estimate_text(str(message.get("content") or ""))
    for call in message.get("tool_calls") or []:
        total += estimate_text(json.dumps(call, ensure_ascii=False, default=str))
    return total


def estimate(messages: list[dict], tools: list[dict] | None = None) -> int:
    total = sum(estimate_message(m) for m in messages)
    if tools:
        total += estimate_text(json.dumps(tools, ensure_ascii=False, default=str))
    return total


def _strip(value):
    if isinstance(value, dict):
        return {k: _strip(v) for k, v in value.items() if k not in _DROP_KEYS and v not in (None, "", [], {})}
    if isinstance(value, list):
        return [_strip(v) for v in value]
    return value


def slim_result(content: str, limit: int = OLD_RESULT_CHARS) -> str:
    """A tool result reduced to what is worth remembering: its JSON without noise fields, then cut to `limit`."""
    text = str(content or "")
    if len(text) <= limit:
        return text
    try:
        data, _end = json.JSONDecoder().raw_decode(text.lstrip())
        text = json.dumps(_strip(data), ensure_ascii=False, separators=(",", ":"), default=str)
    except (ValueError, TypeError):
        pass
    return text if len(text) <= limit else text[:limit] + "…(trimmed)"


def _last_user_index(messages: list[dict]) -> int:
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].get("role") == "user":
            return i
    return len(messages)


def _groups(messages: list[dict], start: int, stop: int) -> list[tuple[int, int]]:
    """Index ranges [a, b) in messages[start:stop] that must be dropped together: an assistant message with tool
    calls and the tool results that answer it, or any single other message."""
    out = []
    i = start
    while i < stop:
        j = i + 1
        if messages[i].get("tool_calls"):
            while j < stop and messages[j].get("role") == "tool":
                j += 1
        elif messages[i].get("role") == "tool":
            # A result whose call was already dropped: it goes with whatever came before, so drop it alone.
            pass
        out.append((i, j))
        i = j
    return out


def fit(messages: list[dict], tools: list[dict] | None, budget: int) -> list[dict]:
    """A copy of `messages` that fits `budget` tokens together with `tools`. Never edits the input."""
    out = [dict(m) for m in messages]
    latest_user = _last_user_index(out)
    for i, message in enumerate(out):
        if message.get("role") == "tool" and i < latest_user:
            message["content"] = slim_result(message.get("content") or "")
    if estimate(out, tools) <= budget:
        return out
    # The system prompt (and any system notes right after it) stay, and so does everything from the caller's
    # latest turn on. Older turns go oldest first.
    head = 1 if out and out[0].get("role") == "system" else 0
    tail = _last_user_index(out)
    groups = _groups(out, head, tail)
    drop: set[int] = set()
    total = estimate(out, tools) + estimate_message({"content": _DROPPED_NOTE})
    for a, b in groups:
        if total <= budget:
            break
        if all(out[k].get("role") == "system" for k in range(a, b)):
            continue  # per-turn notes (language, clock, saved details) are small and current
        for k in range(a, b):
            drop.add(k)
            total -= estimate_message(out[k])
    kept = [m for k, m in enumerate(out) if k not in drop]
    if drop:
        kept.insert(head, {"role": "system", "content": _DROPPED_NOTE})
    if estimate(kept, tools) > budget:
        # Still too big: the current turn's own tool results are the last thing to shrink.
        for message in kept:
            if message.get("role") == "tool":
                message["content"] = slim_result(message.get("content") or "", 2500)
    return _drop_orphans(kept)


_DROPPED_NOTE = (
    "Earlier parts of this call were left out to save space. The saved details still hold; if you need an order or "
    "a price again, look it up with the tool instead of guessing."
)


def _drop_orphans(messages: list[dict]) -> list[dict]:
    """Remove tool results whose call is gone and tool calls whose results are missing: providers reject both."""
    answered = {m.get("tool_call_id") for m in messages if m.get("role") == "tool"}
    calls = {c.get("id") for m in messages for c in (m.get("tool_calls") or [])}
    out = []
    for message in messages:
        if message.get("role") == "tool" and message.get("tool_call_id") not in calls:
            continue
        if message.get("tool_calls") and not all(c.get("id") in answered for c in message["tool_calls"]):
            if message.get("content"):
                out.append({"role": "assistant", "content": message["content"]})
            continue
        out.append(message)
    return out


def repair(messages: list[dict]) -> None:
    """In place: drop a trailing tool call that never got all its results, so a failed round doesn't poison every
    later turn of the call."""
    while messages and messages[-1].get("role") == "tool":
        # walk back to the call these results belong to and check it is complete
        k = len(messages) - 1
        while k > 0 and messages[k].get("role") == "tool":
            k -= 1
        call = messages[k]
        ids = {c.get("id") for c in call.get("tool_calls") or []}
        got = {m.get("tool_call_id") for m in messages[k + 1:]}
        if call.get("tool_calls") and ids <= got:
            return
        preamble = call.get("content") if call.get("role") == "assistant" else None
        del messages[k if call.get("role") in ("assistant", "tool") else k + 1:]
        if preamble:
            messages.append({"role": "assistant", "content": preamble})
        return
    if messages and messages[-1].get("tool_calls"):
        preamble = messages[-1].get("content")
        messages.pop()
        if preamble:
            messages.append({"role": "assistant", "content": preamble})


def is_context_error(exc: BaseException) -> bool:
    text = str(exc).lower()
    return ("context window" in text or "context length" in text or "maximum context" in text
            or ("prompt_tokens" in text and "exceeds" in text) or "too many tokens" in text)
