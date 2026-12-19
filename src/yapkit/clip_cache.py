"""Audio for fixed lines (the greeting, thinking fillers), kept on disk between calls and restarts.

A clip is keyed by the exact text and the voice settings that made it, so a changed greeting, voice, speed or
language gets a fresh clip. The audio is raw 16 kHz PCM16, the same frames the call plays.

    cache = ClipCache("/var/cache/yapkit")
    clip_key = cache.key({"provider": "cartesia", "voice": "..."}, "Hello!")
    cache.save(clip_key, pcm)
    cache.load(clip_key)
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path

logger = logging.getLogger("yapkit.clips")

MAX_CLIP_BYTES = 16000 * 2 * 30  # 30 s; anything longer isn't a fixed line


def key(voice, text: str) -> str:
    """A stable name for `text` said by `voice` (any JSON-able description of the voice; an "api_key" is ignored)."""
    if isinstance(voice, dict):
        voice = {k: v for k, v in voice.items() if k != "api_key"}
    raw = json.dumps({"voice": voice, "text": (text or "").strip()}, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(raw.encode()).hexdigest()


class ClipCache:
    """Clips in one folder. `directory` may be a callable, read on every access, so a host can move it at runtime."""

    def __init__(self, directory) -> None:
        self._directory = directory

    @property
    def directory(self) -> Path:
        value = self._directory() if callable(self._directory) else self._directory
        return Path(value)

    def key(self, voice, text: str) -> str:
        return key(voice, text)

    def load(self, clip_key: str) -> bytes | None:
        try:
            data = (self.directory / f"{clip_key}.pcm").read_bytes()
        except OSError:
            return None
        return data or None

    def save(self, clip_key: str, pcm: bytes) -> None:
        if not pcm or len(pcm) > MAX_CLIP_BYTES:
            return
        folder = self.directory
        try:
            folder.mkdir(parents=True, exist_ok=True)
            tmp = folder / f"{clip_key}.{os.getpid()}.tmp"
            tmp.write_bytes(pcm)
            tmp.replace(folder / f"{clip_key}.pcm")  # atomic, so a call never reads half a clip
        except OSError:
            logger.warning("could not cache a voice clip in %s", folder, exc_info=True)


class NoClipCache:
    """Keeps nothing: every fixed line is synthesized each time."""

    def key(self, voice, text: str) -> str:
        return key(voice, text)

    def load(self, clip_key: str) -> bytes | None:
        return None

    def save(self, clip_key: str, pcm: bytes) -> None:
        return None
