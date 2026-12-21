"""The words that keep a turn open, end it, or only show the caller is listening."""

from yapkit.fillers import (
    caller_is_done, detect_language, is_cant_hear, is_goodbye_ack, is_hold_request, is_repeat_request, language_request,
)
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


def test_indian_listening_words():
    # Hinglish, Indian English with "sir"/"madam", "go on" continuers, and other Indian languages.
    for line in ("haanji", "ok sir", "yes madam", "हाँ हाँ बोलिए", "जी बताइए", "haan bolo", "correct", "हाँ जी हाँ जी",
                 "ठीक है ठीक है", "சரி சரி", "ஆமா", "సరే", "అవును", "হ্যাঁ", "ಹೌದು", "ശരി", "હા", "ਹਾਂ ਜੀ"):
        assert is_backchannel(line), line
    # "हेलो" only while the greeting plays; "huh?" alone means "what?".
    assert not is_backchannel("हाँ हेलो") and is_backchannel("हाँ हेलो", greeting=True)
    for line in ("huh", "नहीं सर", "ok sir kal aana", "रुकिए"):
        assert not is_backchannel(line), line


def test_indian_speech_keeps_the_turn_open():
    for line in ("umm", "मेरा order number है अ", "my order was late means", "मेरा number है नौ आठ सात छह",
                 "double nine eight seven", "वो क्या है कि", "मतलब"):
        assert turn_hint(line, "आपका नाम?") is False, line
    assert turn_hint("नौ आठ सात छह पाँच चार तीन दो एक शून्य", "आपका number?") is None  # all ten digits
    # A murmur answers a yes/no question, but to "what's your number?" it's them thinking.
    assert turn_hint("हम्म", ASKED) is True
    assert turn_hint("हम्म", "आपका number क्या है?") is None
    assert turn_hint("नहीं सर", ASKED) is True and turn_hint("ok madam", ASKED) is True


def test_say_again_and_cant_hear():
    for line in ("हैं?", "जी?", "क्या बोला आपने?", "फिर से बताइए", "एक बार और बोलिए", "come again", "पुन्हा सांगा"):
        assert is_repeat_request(line), line
    for line in ("जी", "हाँ", "कल फिर से order करना है"):
        assert not is_repeat_request(line), line
    assert is_cant_hear("आवाज़ टूट रही है") and is_cant_hear("sir voice cutting ho rahi hai")
    assert not is_cant_hear("hair cutting book karna hai")


def test_done_after_anything_else():
    asked = "और कुछ help चाहिए?"
    for line in ("नहीं बस", "नहीं जी बस हो गया", "बस बस thank you", "nothing ji thanks", "no sir thank you"):
        assert caller_is_done(line, asked), line
    assert not caller_is_done("नहीं बस", "आपका order कल आएगा।")  # not after "anything else?"
    assert caller_is_done("नहीं जी", "और कोई सवाल?")  # "और कोई" asks "anything else?" too


def test_caller_asks_to_hold():
    for line in ("एक मिनट रुकिए", "हाँ एक second", "एक मिनट मैं देखता हूँ", "hold on let me check", "ruko ek minute",
                 "थांबा हं", "just a sec sir", "रुकिए"):
        assert is_hold_request(line), line
    for line in ("wait I didn't order that", "एक मिनट में आएगा?", "रुकिए मेरा number 98765 है", "नहीं रुको गलत है"):
        assert not is_hold_request(line), line


def test_the_caller_searching_for_a_word_keeps_the_turn():
    for line in ("मुझे वो जो, क्या बोलते हैं", "wo cheez kya kehte hain", "I need the what do you call it", "ते काय म्हणतात"):
        assert turn_hint(line, "आपको क्या चाहिए?") is False, line
    assert turn_hint("क्या बोलते हैं", "x") is None  # alone it may be a real question
    assert turn_hint("आप इसको क्या बोलते हैं?", "x") is None


def test_hindi_in_english_letters_is_hindi():
    assert detect_language("mujhe order cancel karna hai") == "hi"
    assert detect_language("kal pickup ho jayega kya") == "hi"
    assert detect_language("I want to cancel my order") == "en"


# ---- What the voice is given ------------------------------------------------------------------------------------
import asyncio  # noqa: E402

from yapkit.fillers import spell_spoken_numbers  # noqa: E402
from yapkit.polish import Pronunciations, add_style_note, vary_openers  # noqa: E402
from yapkit.speech import _speakable  # noqa: E402


def test_codes_are_read_in_groups_of_digits():
    assert spell_spoken_numbers("आपका number 9876543210 है ना?") == (
        "आपका number nine eight seven six five, four three two one zero है ना?")
    assert spell_spoken_numbers("Call +91 98765 43210.") == (
        "Call plus nine one, nine eight seven six five, four three two one zero.")
    assert spell_spoken_numbers("pincode 411038") == "pincode four double one, zero three eight"
    assert spell_spoken_numbers("Your OTP is 4821.") == "Your OTP is four eight two one."
    assert spell_spoken_numbers("99887 11122") == "double nine double eight seven, triple one double two"
    assert spell_spoken_numbers("Order ORD123456") == "Order ORD one two three, four five six"
    assert spell_spoken_numbers("1800 123 4567, any time") == (
        "one eight double zero, one two three, four five six seven, any time")
    assert spell_spoken_numbers("1,00,000 log") == "1,00,000 log"
    # Counts, years, amounts, ranges and fractions are not codes.
    for line in ("in 2026 we had 50000 users", "2026 1500", "2.5 kg", "1/2 kg", "between 10-12"):
        assert spell_spoken_numbers(line) == line, line
    assert spell_spoken_numbers("₹1,250.50") == "twelve fifty rupees and fifty paise"


def test_dates_are_said_with_the_month():
    assert spell_spoken_numbers("pickup 21/12 को होगा") == "pickup 21 दिसंबर को होगा"
    assert spell_spoken_numbers("तारीख 21/12 आहे") == "तारीख 21 डिसेंबर आहे"
    assert spell_spoken_numbers("by 05/01/2027.") == "by 5 January 2027."
    assert spell_spoken_numbers("6-10 PM") == "six PM to ten PM"  # a range, not a date
    assert spell_spoken_numbers("31/13") == "31/13"


def test_written_words_and_markdown_become_speech():
    assert _speakable("कृपया प्रतीक्षा करें।") == "एक मिनट रुकिए।"
    assert _speakable("कृपया अपना नाम बताइए।") == "अपना नाम बताइए।"
    assert _speakable("हमारी सहायता उपलब्ध है।") == "हमारी मदद available है।"
    assert _speakable("क्षमस्व, प्रतीक्षा करा.") == "Sorry, थांबा."
    assert _speakable("उत्तर प्रदेश से?") == "उत्तर प्रदेश से?"
    assert _speakable("**Order** is ready 😊") == "Order is ready"
    assert _speakable("1. Monday") == "Monday" and _speakable("- आपका order") == "आपका order"


def _vary(sentences, previous):
    async def gen():
        for s in sentences:
            yield s

    async def collect():
        return [s async for s in vary_openers(gen(), previous)]

    return asyncio.run(collect())


def test_a_reply_does_not_open_like_the_last_one():
    assert _vary(["अच्छा, आपका order कल आएगा।"], "अच्छा, बताइए।") == ["आपका order कल आएगा।"]
    assert _vary(["अच्छा।", "कल आएगा।"], "अच्छा, बताइए।") == ["कल आएगा।"]
    assert _vary(["अच्छा।"], "अच्छा, बताइए।") == ["अच्छा।"]  # nothing else to say: keep it
    assert _vary(["Okay, done."], "ok, sure.") == ["Done."]
    assert _vary(["अच्छा, कल आएगा।"], "ठीक है, बताइए।") == ["अच्छा, कल आएगा।"]
    assert _vary(["अच्छा लगा।"], "अच्छा, ठीक।") == ["अच्छा लगा।"]  # "अच्छा लगा" isn't an opener
    assert _vary(["Great question! It ships tomorrow."], "") == ["It ships tomorrow."]


def test_pronunciations_and_the_style_note():
    say = Pronunciations({"Skitre": "स्किट्रे", "UPI": "U P I"})
    assert say("Skitre app pe upi se pay karo।") == "स्किट्रे app pe U P I se pay karo।"
    assert say("skitre.ai") == "skitre.ai"
    messages = [{"role": "system", "content": "You are Asha."}, {"role": "user", "content": "hi"}]
    add_style_note(messages, ("hi", "en"))
    add_style_note(messages, ("hi", "en"))  # once only
    assert [m["role"] for m in messages] == ["system", "system", "user"]
    note = messages[1]["content"]
    assert "Hinglish" in note and "Indian English" in note and "Marathi" not in note


def test_the_sound_before_an_answer_fits_what_was_said():
    from yapkit.fillers import reaction
    asked_number = "आपका mobile number बताइए?"
    assert reaction("मेरा order अभी तक नहीं आया") == "sorry"
    assert reaction("my payment got charged twice") == "sorry"
    assert reaction("माझं पार्सल अजून आलं नाही") == "sorry"
    assert reaction("98765 43210", asked_number) == "noted"
    assert reaction("राहुल शर्मा", "आपका नाम क्या है?") == "noted"
    assert reaction("मेरा order कब तक आएगा?") == "thinking"
    assert reaction("can you change the delivery address") == "thinking"
    assert reaction("delivery कितने दिन में होती है") == "thinking"
    # A bare yes, a thank you, a goodbye: the answer just comes.
    assert reaction("हाँ जी", "कल ठीक रहेगा?") == ""
    assert reaction("ok thank you") == ""
    assert reaction("बस इतना ही, bye") == ""
    assert reaction("hello") == ""
    # "is" inside a statement isn't a question
    assert reaction("my name is Priya and I live in Pune") == "thinking"


def test_the_reply_does_not_repeat_the_filler():
    from yapkit.polish import after_filler
    assert after_filler("अच्छा, आपका order कल आएगा।") == "आपका order कल आएगा।"
    assert after_filler("जी, नोट कर लिया।") == "नोट कर लिया।"
    assert after_filler("Oh, sorry about that.") == "Sorry about that."
    assert after_filler("ठीक है।") == ""
    assert after_filler("अच्छा लगा सुनकर।") == "अच्छा लगा सुनकर।"
    assert after_filler("आपका order कल आएगा।") == "आपका order कल आएगा।"
