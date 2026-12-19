"""What the agent may do on a call: its tools, the notes it adds to each turn, and how it runs a tool.

The session decides when to listen, speak, pause and stop. An `Agent` decides what goes to the model and what a
tool call does. The default one runs plain Python functions as tools:

    async def track_order(order_id: str) -> dict:
        return {"status": "out for delivery"}

    agent = Agent(
        tools=[{"type": "function", "function": {"name": "track_order", "description": "...",
                "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}}}}],
        functions={"track_order": track_order},
    )

Subclass it to change any step. Each hook gets a `Turn`, which carries the message list being built for this reply
(`turn.convo`), the caller's words (`turn.user_text`) and the session (`turn.session`).
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
from dataclasses import dataclass, field

from .fillers import CALLER_DONE_INSTRUCTION, CANT_HEAR_INSTRUCTION, REPEAT_INSTRUCTION, caller_is_done, is_cant_hear, is_repeat_request

logger = logging.getLogger("yapkit.agent")


@dataclass(eq=False)
class Turn:
    """One reply being written. `say(text)` speaks a line inside it (False once the caller has cut in)."""

    session: object
    user_text: str = ""
    extra: str = ""
    instruction: str = ""
    convo: list[dict] = field(default_factory=list)
    caller_done: bool = False
    # What the reply had already said aloud before its tools ran ("एक second, check करती हूँ").
    said_before_tools: str = ""
    interrupted: bool = False
    # Free for the agent's own use during this reply (early lookups, flags).
    data: dict = field(default_factory=dict)
    _say: object = None

    async def say(self, text: str) -> bool:
        ok = await self._say(text)
        if not ok:
            self.interrupted = True
        return ok

    @property
    def cancelled(self) -> bool:
        return self.interrupted or self.session.cancelled


class Agent:
    """Tools run as Python functions. `silent_tools` only write something down: after a reply that already said its
    line, they don't need a second model round, and they never trigger a "one moment" line."""

    def __init__(self, tools: list[dict] | None = None, functions: dict | None = None, silent_tools=()) -> None:
        self._tools = list(tools or [])
        self.functions = dict(functions or {})
        self.silent_tools = set(silent_tools)

    # What the model may call, besides end_call (the session adds that when the config allows it). Keep the order
    # fixed: the warm-up sends the same list, so the provider's prompt cache holds.
    def tools(self, session) -> list[dict]:
        return list(self._tools)

    @property
    def uses_wait_lines(self) -> bool:
        """Prepare "one moment, let me check" clips: only worth it when a tool may take a while."""
        return any(self._name(spec) not in self.silent_tools for spec in self._tools)

    async def before_reply(self, turn: Turn) -> None:
        """Called first, before the message list is copied (refresh the system prompt here)."""

    def caller_done(self, turn: Turn) -> bool:
        """The caller is closing the conversation ("bas itna hi", "bye")."""
        last = turn.session.last_agent_line()
        return bool(turn.user_text) and caller_is_done(turn.user_text, last)

    def instruction(self, turn: Turn) -> str:
        """A one-off instruction for this reply, added after the history."""
        text = turn.user_text
        if not text:
            return ""
        if is_cant_hear(text):
            return CANT_HEAR_INSTRUCTION
        if is_repeat_request(text):
            return REPEAT_INSTRUCTION
        if turn.caller_done and turn.session.config.allow_end_call:
            return CALLER_DONE_INSTRUCTION
        return ""

    def turn_notes(self, turn: Turn) -> list[str]:
        """System notes added after the history and the language note (the clock, notes taken so far)."""
        return []

    def on_tool_call(self, call: dict, turn: Turn) -> None:
        """A tool call arrived in the model's stream; the reply may still be speaking. Start a read-only lookup here
        to save time, and pick up its result in run_tools."""

    def slow_tools(self, calls: list[dict]) -> bool:
        """These calls may take a while, so a reply that said nothing first plays a "one moment" line."""
        return any(call["name"] not in self.silent_tools for call in calls)

    def bookkeeping_only(self, calls: list[dict]) -> bool:
        return bool(calls) and all(call["name"] in self.silent_tools for call in calls)

    async def run_tools(self, calls: list[dict], turn: Turn) -> list:
        """Run each call and append its result to the history as a "tool" message. Returns the results."""
        results = []
        for call in calls:
            result = await self.call_tool(call, turn)
            results.append(result)
            turn.session.messages.append({
                "role": "tool", "tool_call_id": call["id"], "content": self.result_text(result, call["name"]),
            })
        return results

    async def call_tool(self, call: dict, turn: Turn):
        fn = self.functions.get(call["name"])
        if fn is None:
            return {"ok": False, "error": f"Unknown tool {call['name']}"}
        try:
            if inspect.iscoroutinefunction(fn):
                return await fn(**(call.get("arguments") or {}))
            return await asyncio.to_thread(fn, **(call.get("arguments") or {}))
        except Exception as exc:  # the model hears what went wrong and can say so
            logger.warning("tool %s failed", call["name"], exc_info=True)
            return {"ok": False, "error": str(exc)[:300]}

    def result_text(self, result, name: str) -> str:
        if isinstance(result, str):
            return result
        return json.dumps(result, ensure_ascii=False, default=str)

    async def after_reply(self, turn: Turn) -> None:
        """The reply is over (finished, failed or cut off)."""

    async def tick(self, session) -> None:
        """Called about every half second while the call runs: answer a message from another channel here."""

    @staticmethod
    def _name(spec: dict) -> str:
        return (spec.get("function") or {}).get("name") or spec.get("name") or ""
