"""Raw 16 kHz PCM16 in and out, through two async callables. Use it for a sound card, a file or a test."""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from . import QueueTransport


class PCMTransport(QueueTransport):
    """Feed caller audio with `await transport.feed(pcm)` (any frame size) and `await transport.end()`.

    `play(pcm)` gets the agent's audio in real time; `flush()` (optional) drops whatever your output still buffers.
    """

    def __init__(self, play: Callable[[bytes], Awaitable[None]], flush: Callable[[], Awaitable[None]] | None = None,
                 on_json: Callable[[dict], Awaitable[None]] | None = None) -> None:
        super().__init__()
        self._play = play
        self._flush = flush
        self._on_json = on_json
        self.hung_up = False

    async def feed(self, pcm: bytes) -> None:
        await self.inbox.put(pcm)

    async def end(self) -> None:
        await self.inbox.put(None)

    async def send_pcm(self, pcm: bytes) -> None:
        await self._play(pcm)

    async def clear(self) -> None:
        if self._flush is not None:
            await self._flush()

    async def send_json(self, payload: dict) -> None:
        if self._on_json is not None:
            await self._on_json(payload)

    async def hangup(self) -> None:
        self.hung_up = True
        await self.inbox.put(None)
