"""A browser on a websocket: binary frames are 16 kHz PCM16 both ways, text frames are JSON.

The page sends microphone audio as binary frames and may send {"type": "end"}. It receives the agent's audio as
binary frames, {"type": "clear"} when queued audio must be dropped (the caller cut in), and the session's state and
transcript messages ({"type": "state", "state": "speaking"}, {"type": "transcript", ...}).

    async def handler(ws):                     # websockets.serve(handler, ...)
        transport = BrowserTransport(ws)
        session = VoiceSession(transport=transport, ...)
        await asyncio.gather(transport.pump(), session.run())
"""

from __future__ import annotations

import json
import logging

from . import QueueTransport

logger = logging.getLogger("yapkit.transport")


class BrowserTransport(QueueTransport):
    def __init__(self, websocket) -> None:
        super().__init__()
        self.ws = websocket
        self.closed = False

    async def pump(self) -> None:
        """Read the websocket into the session until it closes."""
        try:
            async for message in self.ws:
                if isinstance(message, bytes):
                    await self.inbox.put(message)
                    continue
                try:
                    payload = json.loads(message)
                except ValueError:
                    continue
                if payload.get("type") in ("end", "hangup"):
                    break
        except Exception:
            logger.info("browser socket closed", exc_info=True)
        finally:
            self.closed = True
            await self.inbox.put(None)

    async def send_pcm(self, pcm: bytes) -> None:
        if not self.closed:
            try:
                await self.ws.send(pcm)
            except Exception:
                self.closed = True

    async def clear(self) -> None:
        await self.send_json({"type": "clear"})

    async def send_json(self, payload: dict) -> None:
        if not self.closed:
            try:
                await self.ws.send(json.dumps(payload, ensure_ascii=False))
            except Exception:
                self.closed = True

    async def hangup(self) -> None:
        await self.send_json({"type": "hangup"})
        await self.inbox.put(None)
