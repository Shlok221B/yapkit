"""How a session behaves: turn-taking, barge-in, fillers, background sound and call control."""

from __future__ import annotations

from dataclasses import dataclass, field, fields

WRAP_UP_NOTE = (
    "About two minutes are left on this call. Finish what you're doing now, say what will happen next, then close."
)
DEADLINE_GOODBYE = (
    "The call time is up. In the caller's language, say in one or two short sentences that you have to end the call "
    "now, then a polite goodbye. Don't ask anything."
)
AWAY_NUDGE = (
    "(The caller has gone quiet.) In a few words, check whether they're still there. Say nothing else, "
    "and don't say that anything was done, booked or sent."
)
SILENT_GOODBYE = "The caller is still silent. Say a short, polite goodbye."
HOLD_NUDGE = (
    "(The caller asked you to wait and has been quiet for a while.) In a few words, gently check whether they're "
    "still there or found it (\"जी, मिल गया?\" or \"Hello, are you there?\"). Say nothing else."
)
GREET_PROMPT = "Greet the caller briefly and naturally, then ask how you can help."


@dataclass
class SessionConfig:
    # The agent's language (ISO code). With "hi", "mr" or "en" the session follows the caller between those three:
    # the model gets a language note, speech recognition and the voice switch with them.
    language: str = "en"
    follow_languages: tuple[str, ...] = ("hi", "mr", "en")
    # The language speech recognition was opened with. "", "auto" or "unknown" means it detects by itself, so the
    # session doesn't ask it to switch.
    stt_language: str = ""
    # "manual": the session decides when a turn ends. "vad": the recognizer's own end of speech commits the turn
    # (Sarvam). A transport's `stt_endpointing` attribute overrides it for one call.
    stt_endpointing: str = "manual"

    # Turn-taking
    turn_detection: str = "model"  # "model": Smart Turn v3.2 plus the words; "vad": silence only
    min_endpointing_delay: float = 0.4  # silence before a finished turn is committed (learns the caller's pauses)
    max_endpointing_delay: float = 2.5  # silence before an unfinished-sounding turn is committed anyway
    preemptive_generation: bool = True  # start the reply during that silence
    noise_filter: bool = True  # ignore a quieter voice in the caller's background

    # Barge-in
    barge_in: bool = True
    min_interruption_duration: float = 0.4  # seconds of the caller's speech before the agent pauses

    # How the agent talks. `spoken_style` adds a short phone-speech note (everyday Hinglish, spoken Marathi, plain
    # Indian English, short sentences, no lists) after the instructions; the instructions win where they differ.
    spoken_style: bool = True
    # Pause between the sentences of a reply, in ms (varied a little). The voice's own silence before each sentence
    # is trimmed first. 0 leaves the voice's timing as it is.
    sentence_pause_ms: int = 160
    # Words the voice should say differently, e.g. {"Skitre": "स्किट्रे", "UPI": "U P I"}. Only what is spoken
    # changes; the transcript keeps the original word.
    pronunciations: dict[str, str] = field(default_factory=dict)

    # Sound
    thinking_fillers: bool = True
    thinking_filler_ms: int = 700  # silence after a turn before a "hmm" plays
    ambience: str = "none"  # none, office, city, crowded
    ambience_volume: float = 0.2
    typing_sounds: bool = False  # keyboard while the agent is thinking
    # A soft "हाँ" / "अच्छा" / "mm-hmm" when the caller pauses mid-thought after talking a while, the way a person
    # on the phone shows they're following. Never counted as a reply, never in the transcript.
    listening_sounds: bool = False

    # Call control
    greet_first: bool = True
    greeting: str = ""  # said as is; empty asks the model for a greeting
    cache_greeting: bool = True  # keep the greeting's audio on disk (turn off when it carries a name)
    allow_end_call: bool = True
    max_call_minutes: float = 10
    user_away_timeout: float = 15  # silence before "are you still there?", and twice that before goodbye
    hello_check: bool = True  # a quick "Hello? Can you hear me?" after a few seconds of silence
    # After "एक मिनट रुकिए" / "hold on", silence this long before one gentle "मिल गया?" (no hello check meanwhile).
    hold_wait: float = 45
    record: bool = True  # keep both sides' audio on session.user_audio / session.agent_audio

    # Lines the session sends to the model; replace them with your own wording.
    greet_prompt: str = GREET_PROMPT
    wrap_up_note: str = WRAP_UP_NOTE
    deadline_goodbye: str = DEADLINE_GOODBYE
    away_nudge: str = AWAY_NUDGE
    silent_goodbye: str = SILENT_GOODBYE
    hold_nudge: str = HOLD_NUDGE

    @property
    def multilingual(self) -> bool:
        return self.language in self.follow_languages

    @classmethod
    def from_behavior(cls, behavior: dict, **overrides) -> "SessionConfig":
        """Read an agent's behavior settings (the keys this library's first user stores per agent)."""
        b = behavior or {}
        values = dict(
            turn_detection="vad" if b.get("turn_detection") == "vad" else "model",
            min_endpointing_delay=float(b.get("min_endpointing_delay", 0.4)),
            max_endpointing_delay=float(b.get("max_endpointing_delay", 2.5)),
            preemptive_generation=bool(b.get("preemptive_generation", True)),
            noise_filter=bool(b.get("noise_cancellation", True)),
            barge_in=bool(b.get("allow_interruptions", True)),
            min_interruption_duration=float(b.get("min_interruption_duration", 0.4)),
            thinking_fillers=bool(b.get("thinking_fillers")),
            thinking_filler_ms=int(b.get("thinking_filler_ms", 700)),
            ambience=str(b.get("ambience") or "none"),
            ambience_volume=float(b.get("ambience_volume", 0.2)),
            typing_sounds=bool(b.get("typing_sounds")),
            listening_sounds=bool(b.get("listening_sounds")),
            spoken_style=bool(b.get("spoken_style", True)),
            greet_first=bool(b.get("greet_first", True)),
            allow_end_call=bool(b.get("allow_end_call", True)),
            max_call_minutes=float(b.get("max_call_minutes", 10)),
            user_away_timeout=float(b.get("user_away_timeout", 15)),
        )
        known = {f.name for f in fields(cls)}
        unknown = set(overrides) - known
        if unknown:
            raise TypeError(f"unknown SessionConfig fields: {', '.join(sorted(unknown))}")
        values.update(overrides)
        return cls(**values)
