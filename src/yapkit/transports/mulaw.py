"""A phone line: 8 kHz mu-law in and out, as most telephony media streams send it.

Caller audio is decoded and resampled to 16 kHz before voice detection and Smart Turn; the agent's 16 kHz audio is
resampled to 8 kHz and encoded. Wire it to your provider's stream:

    transport = MulawTransport(send=lambda ulaw: ws.send(json.dumps({"event": "media", "payload": b64(ulaw)})),
                               clear=lambda: ws.send(json.dumps({"event": "clear"})))
    # for each media message from the provider:
    await transport.feed(ulaw_bytes)
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from ..pcm import RATE, mulaw_to_pcm16, pcm16_to_mulaw, resample_pcm16
from . import QueueTransport

PHONE_RATE = 8000


class MulawTransport(QueueTransport):
    def __init__(self, send: Callable[[bytes], Awaitable[None]], clear: Callable[[], Awaitable[None]] | None = None,
                 hangup: Callable[[], Awaitable[None]] | None = None, rate: int = PHONE_RATE) -> None:
        super().__init__()
        self._send = send
        self._clear = clear
        self._hangup = hangup
        self.rate = rate

    async def feed(self, ulaw: bytes) -> None:
        pcm = mulaw_to_pcm16(ulaw)
        if self.rate != RATE:
            pcm = resample_pcm16(pcm, self.rate, RATE)
        await self.inbox.put(pcm)

    async def end(self) -> None:
        await self.inbox.put(None)

    async def send_pcm(self, pcm: bytes) -> None:
        if self.rate != RATE:
            pcm = resample_pcm16(pcm, RATE, self.rate)
        await self._send(pcm16_to_mulaw(pcm))

    async def clear(self) -> None:
        if self._clear is not None:
            await self._clear()

    async def hangup(self) -> None:
        if self._hangup is not None:
            await self._hangup()
        await self.inbox.put(None)
