"""yapkit: turn-taking, barge-in and the other behaviors that make a voice agent sound like a person on the phone.

    from yapkit import VoiceSession, SessionConfig

    session = VoiceSession(transport=t, stt=stt, tts=tts, llm=llm, config=SessionConfig(language="hi"))
    await session.run()
"""

from .agent import Agent, Turn
from .clip_cache import ClipCache, NoClipCache
from .config import SessionConfig
from .events import Events, TurnMetrics
from .mixer import OutputMixer
from .session import SessionState, VoiceSession
from .speech import ProviderLLM, SpeechError, open_stt, open_tts
from .transports import BrowserTransport, MulawTransport, PCMTransport, QueueTransport, Transport
from .turn_detector import SmartTurn
from .vad import CallerFilter, SileroVAD

__version__ = "0.1.0"

__all__ = [
    "Agent", "BrowserTransport", "CallerFilter", "ClipCache", "Events", "MulawTransport", "NoClipCache", "OutputMixer",
    "PCMTransport", "ProviderLLM", "QueueTransport", "SessionConfig", "SessionState", "SileroVAD", "SmartTurn", "SpeechError",
    "Transport", "Turn", "TurnMetrics", "VoiceSession", "__version__", "open_stt", "open_tts",
]
