"""A whole session, replayed in real time with a scripted recognizer, voice and model."""

import pytest

from yapkit import Agent, SessionConfig
from yapkit.replay import Replay, Silence, Speech, WaitFor

LONG = ("Your order left our store this morning and the delivery partner will reach you tomorrow between nine "
        "and eleven, and you will get a message with the tracking link before that.")


async def test_a_turn_ends_and_the_agent_answers():
    result = await Replay(replies=["It arrives tomorrow."]).run([Speech(0.6, heard="where is my order"), Silence(1.5)])
    assert result.args("on_turn_end")[0][0] == "where is my order"
    assert result.said == ["It arrives tomorrow."]
    assert [e["role"] for e in result.transcript] == ["user", "assistant"]
    assert result.turns and result.turns[0]["e2e_ms"] is not None


async def test_a_listening_word_does_not_stop_the_agent():
    result = await Replay(replies=[LONG]).run([
        Speech(0.6, heard="where is my order"), Silence(0.3),
        WaitFor("speaking"), Silence(1.0), Speech(0.5, heard="haan"), Silence(6.0),
    ])
    assert result.happened("on_barge_in")
    assert result.args("on_backchannel") == [("haan",)]
    assert not result.happened("on_interrupted")
    reply = result.transcript[-1]
    assert reply["role"] == "assistant" and not reply["interrupted"] and reply["text"] == LONG


async def test_real_words_stop_the_agent_and_the_history_keeps_what_was_heard():
    result = await Replay(replies=[LONG, "Sure, tell me."]).run([
        Speech(0.6, heard="where is my order"), Silence(0.3),
        WaitFor("speaking"), Silence(1.0), Speech(1.0, heard="nahi nahi ruko ek minute"), Silence(2.0),
    ])
    assert result.happened("on_barge_in") and result.happened("on_interrupted")
    cut = next(e for e in result.transcript if e["role"] == "assistant")
    assert cut["interrupted"] and 0 < len(cut["text"]) < len(LONG)
    # The model's history has only what was heard, marked as cut off.
    history = result.session.messages
    assert any(m["role"] == "assistant" and m["content"].endswith(" —") for m in history)
    assert [e["text"] for e in result.transcript if e["role"] == "user"][-1] == "nahi nahi ruko ek minute"


async def test_a_yes_right_after_a_question_answers_it():
    result = await Replay(replies=["Shall I book it for tomorrow?", "Done, it's booked."]).run([
        Speech(0.6, heard="I need a pickup"), Silence(0.3),
        WaitFor("speaking"), WaitFor("listening"), Silence(0.2), Speech(0.4, heard="haan"), Silence(2.5),
    ])
    assert not result.happened("on_backchannel")
    assert [args[0] for args in result.args("on_turn_end")] == ["I need a pickup", "haan"]
    assert result.said[-1] == "Done, it's booked."


async def test_noise_over_the_agent_resumes_it():
    result = await Replay(replies=[LONG]).run([
        Speech(0.6, heard="where is my order"), Silence(0.3),
        WaitFor("speaking"), Silence(0.6), Speech(0.6), Silence(6.0),  # loud, but no words recognized
    ])
    assert result.happened("on_barge_in") and result.happened("on_false_interruption")
    assert not result.happened("on_interrupted")
    assert result.transcript[-1]["text"] == LONG


async def test_tools_run_and_goodbye_hangs_up():
    calls = []

    async def track_order(order_id: str) -> dict:
        calls.append(order_id)
        return {"ok": True, "status": "out for delivery"}

    agent = Agent(
        tools=[{"type": "function", "function": {"name": "track_order", "description": "Track an order",
                "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}}}}],
        functions={"track_order": track_order},
    )
    replay = Replay(agent=agent, replies=[
        [("tool", {"id": "t1", "name": "track_order", "arguments": {"order_id": "A1"}})],
        "It is out for delivery.",
        ["Thank you, bye.", ("end_call", "")],
    ])
    result = await replay.run([
        Speech(0.6, heard="where is order A1"), Silence(2.0),
        Speech(0.6, heard="ok that's all thanks"), Silence(4.0),
    ])
    assert calls == ["A1"]
    assert "It is out for delivery." in result.said
    assert result.hung_up
    assert result.session.state.end_reason == "agent_hangup"
    tool_message = next(m for m in result.session.messages if m["role"] == "tool")
    assert "out for delivery" in tool_message["content"]


def test_config_reads_saved_behavior():
    config = SessionConfig.from_behavior({"allow_interruptions": False, "ambience": "office", "turn_detection": "vad"},
                                         language="hi")
    assert not config.barge_in and config.ambience == "office" and config.turn_detection == "vad"
    assert config.language == "hi" and config.multilingual
    with pytest.raises(TypeError):
        SessionConfig.from_behavior({}, no_such_field=1)
