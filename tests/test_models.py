"""Both ONNX models load from the installed package and tell silence from speech."""

import shutil
import subprocess
import wave
from importlib.resources import files

import pytest

from yapkit.turn_detector import SmartTurn
from yapkit.vad import SileroVAD

SILENCE = b"\x00\x00" * 16000


def test_resources_ship_with_the_package():
    root = files("yapkit").joinpath("resources")
    for name in ("silero_vad.onnx", "smart-turn-v3.2-cpu.onnx", "silero_vad.NOTICE", "smart-turn-v3.2-cpu.NOTICE",
                 "english_words.txt", "sounds/keyboard-typing.wav", "sounds/keyboard-typing2.wav", "sounds/NOTICE"):
        assert root.joinpath(name).is_file(), name


def test_vad_hears_no_speech_in_silence():
    windows = SileroVAD().process_levels(SILENCE)
    assert len(windows) == 31
    assert max(prob for prob, _ in windows) < 0.2


def test_smart_turn_loads_and_scores_a_window():
    model = SmartTurn.shared()
    assert model is not None
    assert 0.0 <= model.probability(SILENCE) <= 1.0


@pytest.fixture(scope="module")
def spoken(tmp_path_factory):
    """A sentence in the system voice (macOS `say`), made on the fly; nothing recorded ships with the tests."""
    if not (shutil.which("say") and shutil.which("afconvert")):
        pytest.skip("needs macOS say and afconvert to make a speech sample")
    folder = tmp_path_factory.mktemp("speech")
    aiff, wav = folder / "s.aiff", folder / "s.wav"
    subprocess.run(["say", "-o", str(aiff), "Hello, I would like to book a pickup for tomorrow morning."], check=True)
    subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(aiff), str(wav)], check=True)
    with wave.open(str(wav)) as w:
        return w.readframes(w.getnframes())


def test_vad_hears_speech(spoken):
    probs = [prob for prob, _ in SileroVAD().process_levels(spoken)]
    assert sum(p > 0.5 for p in probs) > len(probs) / 2


def test_smart_turn_hears_a_finished_and_an_unfinished_sentence(spoken):
    model = SmartTurn.shared()
    assert model.probability(spoken) > 0.5
    assert model.probability(spoken[: len(spoken) // 2]) < 0.5
