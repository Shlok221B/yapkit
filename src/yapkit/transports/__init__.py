"""Audio in and out for one call.

A transport gives the session 16 kHz mono PCM16 from the caller (`recv`, None when the call ends), plays the agent's
16 kHz PCM16 (`send_pcm`), and drops audio that has not played yet (`clear`) when the caller cuts in. `send_json`
(state and transcript messages for a screen) and `hangup` are optional.
"""

from __future__ import annotations

import asyncio


class Transport:
    async def recv(self) -> bytes | None:
        raise NotImplementedError

    async def send_pcm(self, pcm: bytes) -> None:
        raise NotImplementedError

    async def clear(self) -> None:
        raise NotImplementedError

    async def send_json(self, payload: dict) -> None:
        return None

    async def hangup(self) -> None:
        return None


class QueueTransport(Transport):
    """Caller audio arrives on `inbox` (put None to end the call). Subclass it and implement send_pcm and clear."""

    def __init__(self) -> None:
        self.inbox: asyncio.Queue[bytes | None] = asyncio.Queue()

    async def recv(self) -> bytes | None:
        return await self.inbox.get()


from .browser import BrowserTransport  # noqa: E402
from .mulaw import MulawTransport  # noqa: E402
from .pcm import PCMTransport  # noqa: E402

__all__ = ["Transport", "QueueTransport", "PCMTransport", "BrowserTransport", "MulawTransport"]
