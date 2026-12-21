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
    # Recognition wrote the Hindi in English letters; the history has it in Devanagari.
    assert [e["text"] for e in result.transcript if e["role"] == "user"][-1] == "नहीं नहीं रुको एक minute"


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


async def test_a_hold_request_gets_a_short_okay_and_no_hello_check():
    config = SessionConfig(
        greet_first=False, thinking_fillers=False, turn_detection="vad", hello_check=True, hold_wait=8,
        min_endpointing_delay=0.3, max_endpointing_delay=0.8, preemptive_generation=False, record=False,
    )
    replay = Replay(replies=["Sure, take your time.", "Found it?"], config=config)
    result = await replay.run([Speech(0.8, heard="ek minute ruko main dekhta hoon"), Silence(11.0)])
    assert result.args("on_caller_hold") == [("ek minute ruko main dekhta hoon",)]
    asked = replay.llm.requests[0]
    assert any(m["role"] == "system" and "asked you to wait" in m["content"] for m in asked)
    # No "Hello? Can you hear me?" at 6.5 s: they said they'd be a minute. One gentle check after hold_wait.
    assert result.said == ["Sure, take your time.", "Found it?"]


async def test_hello_over_the_greeting_does_not_stop_it():
    greeting = "Namaste, main Asha bol rahi hoon Andes laundry se, aapka pickup kal subah ke liye book hai."
    config = SessionConfig(
        greet_first=True, greeting=greeting, cache_greeting=False, thinking_fillers=False, turn_detection="vad",
        hello_check=False, min_endpointing_delay=0.3, max_endpointing_delay=0.8, preemptive_generation=False,
        record=False,
    )
    result = await Replay(config=config).run([WaitFor("speaking"), Silence(0.5), Speech(0.6, heard="हेलो"),
                                              Silence(6.0)])
    assert result.args("on_backchannel") == [("हेलो",)]
    assert not result.happened("on_interrupted")
    assert result.transcript[0]["text"] == greeting and not result.transcript[0]["interrupted"]


class _NotDone:
    """A turn model that always hears the caller as mid-sentence."""

    async def predict(self, pcm: bytes) -> float:
        return 0.1


def _listening_config(**overrides) -> SessionConfig:
    values = dict(
        language="hi", greet_first=False, thinking_fillers=False, turn_detection="model", hello_check=False,
        min_endpointing_delay=0.3, max_endpointing_delay=1.5, preemptive_generation=False, record=False,
        listening_sounds=True,
    )
    values.update(overrides)
    return SessionConfig(**values)


async def test_a_soft_haan_in_a_long_turn_is_not_a_reply():
    replay = Replay(replies=["ठीक है, address note कर लिया।"], config=_listening_config(), turn_detector=_NotDone())
    result = await replay.run([
        Speech(4.0, heard="मेरा address है flat number बारह"), Silence(1.0),   # a pause mid-thought: "हाँ"
        Speech(1.0, heard="MG road पुणे"), Silence(3.0),                       # too soon for a second one
    ])
    sounds = result.args("on_listening_sound")
    assert len(sounds) == 1 and sounds[0][1] == "hi" and sounds[0][0] in ("हाँ।", "अच्छा।", "हम्म।", "जी।")
    assert [args[0] for args in result.args("on_turn_end")] == ["मेरा address है flat number बारह MG road पुणे"]
    assert [e["role"] for e in result.transcript] == ["user", "assistant"]  # never in the transcript
    assert not result.happened("on_interrupted")


async def test_no_listening_sound_when_off_or_in_a_short_turn():
    script = [Speech(4.0, heard="मेरा address है flat number बारह"), Silence(2.5)]
    off = await Replay(config=_listening_config(listening_sounds=False), turn_detector=_NotDone()).run(script)
    assert not off.happened("on_listening_sound")
    short = await Replay(config=_listening_config(), turn_detector=_NotDone()).run(
        [Speech(1.5, heard="मेरा address है"), Silence(2.5)])
    assert not short.happened("on_listening_sound")


async def test_the_voice_gets_pronunciations_and_the_model_gets_the_style_note():
    config = SessionConfig(
        greet_first=False, thinking_fillers=False, turn_detection="vad", hello_check=False, min_endpointing_delay=0.3,
        max_endpointing_delay=0.8, preemptive_generation=False, record=False, pronunciations={"Skitre": "स्किट्रे"},
    )
    replay = Replay(replies=["Welcome to Skitre. How can I help?"], config=config)
    result = await replay.run([Speech(0.6, heard="hello"), Silence(3.0)])
    assert result.said == ["Welcome to स्किट्रे.", "How can I help?"]
    assert result.transcript[-1]["text"] == "Welcome to Skitre. How can I help?"
    system = [m["content"] for m in replay.llm.requests[0] if m["role"] == "system"]
    assert system[0] == "You are a helpful assistant." and system[1].startswith("How to talk on this call.")


class _SlowLLM:
    """A model that takes `delay` seconds before its first word, so a filler has a gap to fill."""

    def __init__(self, replies, delay: float) -> None:
        self.replies = list(replies)
        self.delay = delay
        self.requests: list[list[dict]] = []

    async def stream(self, messages, tools=None):
        import asyncio
        self.requests.append(list(messages))
        await asyncio.sleep(self.delay)
        for word in (self.replies.pop(0) if self.replies else "ठीक है।").split(" "):
            yield "text", word + " "


def _filler_config(**overrides):
    values = dict(
        language="hi", greet_first=False, thinking_fillers=True, thinking_filler_ms=300, turn_detection="vad",
        hello_check=False, min_endpointing_delay=0.3, max_endpointing_delay=0.8, preemptive_generation=False,
        record=False,
    )
    values.update(overrides)
    return SessionConfig(**values)


async def test_a_slow_answer_gets_a_sound_that_fits_and_does_not_repeat_it():
    replay = Replay(config=_filler_config())
    replay.llm = _SlowLLM(["अरे, sorry, मैं अभी check करती हूँ।"], delay=1.2)
    result = await replay.run([Speech(0.8, heard="मेरा order अभी तक नहीं आया"), Silence(3.5)])
    assert result.args("on_filler") == [("sorry", "hi")]
    assert result.said[-1] == "Sorry, मैं अभी check करती हूँ।"  # the "अरे" already played
    assert result.transcript[-1]["text"] == "Sorry, मैं अभी check करती हूँ।"


async def test_no_filler_before_a_quick_answer_or_a_bare_yes():
    quick = Replay(config=_filler_config())
    quick.llm = _SlowLLM(["कल आएगा।"], delay=0.0)
    result = await quick.run([Speech(0.8, heard="मेरा order कब आएगा?"), Silence(2.0)])
    assert not result.happened("on_filler")
    yes = Replay(config=_filler_config())
    yes.llm = _SlowLLM(["ठीक है, कल भेज देंगे।"], delay=1.2)
    result = await yes.run([Speech(0.5, heard="हाँ जी"), Silence(3.0)])
    assert not result.happened("on_filler")


async def test_roman_hindi_goes_into_devanagari_for_the_voice_and_the_history():
    config = SessionConfig(
        language="hi", greet_first=False, thinking_fillers=False, turn_detection="vad", hello_check=False,
        min_endpointing_delay=0.3, max_endpointing_delay=0.8, preemptive_generation=False, record=False,
    )
    replay = Replay(replies=["Haan bilkul, aapki awaaz clear aa rahi hai.", "ठीक है।"], config=config)
    result = await replay.run([
        Speech(0.6, heard="Meri awaaz aa rahi hai?"), Silence(3.0),  # recognition wrote it in English letters
        Speech(0.6, heard="अच्छा ठीक है"), Silence(2.0),
    ])
    assert result.said[0] == "हाँ बिल्कुल, आपकी आवाज़ clear आ रही है."
    assert [e["text"] for e in result.transcript[:2]] == ["मेरी आवाज़ आ रही है?", "हाँ बिल्कुल, आपकी आवाज़ clear आ रही है."]
    # The model sees both sides in Devanagari, and the note asks for Devanagari, not "Hinglish".
    second = replay.llm.requests[1]
    assert {"role": "user", "content": "मेरी आवाज़ आ रही है?"} in second
    assert {"role": "assistant", "content": "हाँ बिल्कुल, आपकी आवाज़ clear आ रही है."} in second
    notes = " ".join(m["content"] for m in second if m["role"] == "system")
    assert "never Hindi in English letters" in notes and "Reply in everyday Hinglish" not in notes


async def test_a_thank_you_does_not_turn_a_hindi_call_english():
    config = SessionConfig(
        language="hi", greet_first=False, thinking_fillers=False, turn_detection="vad", hello_check=False,
        min_endpointing_delay=0.3, max_endpointing_delay=0.8, preemptive_generation=False, record=False,
    )
    replay = Replay(replies=["जी, बताइए।", "जी।", "Sure, it is two forty nine."], config=config)
    result = await replay.run([
        Speech(0.6, heard="Kal delivery ho jayegi na?"), Silence(2.5),
        Speech(0.6, heard="Thank you so much"), Silence(2.5),
    ])
    assert result.session.language == "hi"
    english = await Replay(replies=["Sure."], config=config).run(
        [Speech(0.8, heard="Okay so what is the price of this"), Silence(2.5)])
    assert english.session.language == "en"  # a real English sentence still switches
