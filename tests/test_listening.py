"""The words that keep a turn open, end it, or only show the caller is listening."""

from yapkit.fillers import caller_is_done, detect_language, is_goodbye_ack, language_request
from yapkit.listening import asks, endpoint_delay, is_backchannel, turn_hint

ASKED = "आपका order कल आएगा, ठीक है?"


def test_listening_words_are_backchannels():
    for line in ("हाँ", "हम्म", "अच्छा, ठीक है", "ok ji", "haan haan", "mhm"):
        assert is_backchannel(line), line
    for line in ("नहीं", "हाँ कल सुबह", "ruko ek minute", "", "haan haan haan haan haan"):
        assert not is_backchannel(line), line


def test_words_settle_the_end_of_a_turn():
    assert turn_hint("हाँ", ASKED) is True  # a bare yes to a question just asked
    assert turn_hint("हाँ", "आपका order कल आएगा।") is None  # not a question: the turn model decides
    assert turn_hint("कल सुबह और", ASKED) is False  # trailing "and"
    assert turn_hint("मेरा number 98765", ASKED) is False  # half a phone number
    assert turn_hint("मेरा number 9876543210", ASKED) is None
    assert turn_hint("I want to book a pickup and", "") is False


def test_questions_and_endpointing_without_the_model():
    assert asks("order confirm हो गया ना?") and asks("ho gaya na") and not asks("ठीक है।")
    assert endpoint_delay("okay.", 0.4, 2.5) == 0.4
    assert endpoint_delay("I was going to say that", 0.4, 2.5) == 2.5
    assert endpoint_delay("", 0.4, 2.5) == 2.5


def test_call_language_and_goodbyes():
    assert detect_language("मला उद्या pickup हवा आहे") == "mr"
    assert detect_language("मुझे कल pickup चाहिए") == "hi"
    assert detect_language("I need a pickup tomorrow please") == "en"
    assert language_request("Marathi mein bolo") == "mr"
    assert language_request("मला मराठी येत नाही") is None
    assert caller_is_done("बस इतना ही था, thank you")
    assert is_goodbye_ack("ok bye")
    assert not is_goodbye_ack("नहीं रुकिए, एक और बात है मेरे पास बताने को")
