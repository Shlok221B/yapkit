"""Speech-to-text, model and text-to-speech clients a session can use, plus the sentence splitter.

Each provider is configured by a plain dict, the same shape for every one: `{"stt": {...}, "llm": {...}, "tts": {...}}`
with `provider`, `model`, `api_key` and the provider's options. `open_stt(cfg)`, `open_tts(cfg)` and `stream_llm(cfg, ...)`
pick the client. Any object with the same methods works in their place.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import inspect
import json
import logging
import re
import time
import uuid
import weakref
from collections.abc import AsyncIterator
from urllib.parse import urlencode

import httpx
import websockets

from .fillers import detect_language, spell_ordinals, spell_spoken_numbers
from .polish import plain_speech, spoken_words
from .tts_names import names_for_tts
from . import context_budget
from .pcm import RATE, even_pcm, pcm16_chunks, resample_pcm16, strip_wav_header, wav_payload

logger = logging.getLogger("yapkit.speech")

# Called (in a thread) with every request sent to the model: kind ("turn" or "warm"), cfg, messages, tools, error and
# usage as keyword arguments. Set it with set_llm_logger to keep a record of what the model saw.
_write_llm_turn = None


def set_llm_logger(writer) -> None:
    """Keep a record of each model request: `writer(kind=, cfg=, messages=, tools=, error=, usage=)` runs in a thread
    and a failure in it never drops the call. None turns it off."""
    global _write_llm_turn
    _write_llm_turn = writer


def base_language(code: str) -> str:
    """"hi-IN" -> "hi", "hi,en" -> "hi", "multi" -> "en"."""
    if not code or code in ("multi", "unknown", "auto"):
        return "en"
    return code.split(",")[0].split("-")[0].lower()

_OPENAI_TTS_STYLE = {
    "warm": "Speak warmly and naturally, like a friendly person on a phone call. Relaxed pace, smiling voice.",
    "professional": "Speak clearly and confidently, like a polished customer service professional.",
    "energetic": "Speak with upbeat energy and enthusiasm, lively but not rushed.",
    "calm": "Speak slowly, softly and reassuringly, like a calm and patient helper.",
}

END_CALL_TOOL = {
    "type": "function",
    "function": {
        "name": "end_call",
        "description": (
            "Hang up the call once the conversation is complete. It says nothing itself: write your short goodbye "
            "in the same reply as this call."
        ),
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    },
}


class SpeechError(RuntimeError):
    pass


def _require_key(section: dict, kind: str) -> str:
    key = section.get("api_key")
    if not key:
        raise SpeechError(f"No API key configured for {section['provider']} ({kind})")
    return key


def _ws_connect(url: str, headers: dict[str, str]):
    params = inspect.signature(websockets.connect).parameters
    header_kw = "additional_headers" if "additional_headers" in params else "extra_headers"
    return websockets.connect(url, max_size=8_000_000, **{header_kw: headers})


class StreamingSTT:
    """One live transcript. `finish` returns the utterance and clears it.

    Audio sent while `finish` is still waiting for the final is held back and opens the next utterance afterwards,
    so a caller who resumes mid-finalize loses nothing.
    """

    def __init__(self) -> None:
        self.partial_text = ""
        self.audio_bytes = 0
        self._io_lock = asyncio.Lock()
        self._finishing = False
        self._backlog = bytearray()

    async def connect(self) -> None:
        raise NotImplementedError

    async def send(self, pcm: bytes) -> None:
        self.audio_bytes += len(pcm or b"")
        if self._finishing:
            self._backlog.extend(pcm)
            return
        async with self._io_lock:
            if self._backlog:
                pcm = bytes(self._backlog) + pcm
                self._backlog.clear()
            await self._send(pcm)

    async def finish(self) -> str:
        async with self._io_lock:
            if self._backlog:
                await self._send(bytes(self._backlog))
                self._backlog.clear()
            self._finishing = True
            try:
                return await self._finish()
            finally:
                self._finishing = False

    async def _send(self, pcm: bytes) -> None:
        raise NotImplementedError

    async def _finish(self) -> str:
        raise NotImplementedError

    def preview(self) -> str:
        """Best current transcript of the open utterance, without closing it."""
        return self.partial_text

    async def close(self) -> None:
        return None

    def request_language(self, code: str) -> None:
        """Ask for a different recognition language from the next utterance on. Providers that can't, ignore it."""
        return None


# The saved agent model (saaras:v3 or saaras:v4) is not sent. v3-realtime is legacy; every live socket is v4.
SARVAM_REALTIME_MODEL = "saaras:v4"
# ~100 ms of 16 kHz mono PCM16. One audio_input frame must stay under the 500 ms / 16000-byte cap.
_SARVAM_AUDIO_CHUNK = 3200
_SARVAM_KEYTERM_LIMIT = 50
_SARVAM_KEYTERM_MAX_LEN = 64


def _normalize_keyterms(raw) -> list[str]:
    """Saaras v4 keyterms: up to 50 distinct strings, 64 characters each."""
    if not isinstance(raw, list):
        return []
    seen: set[str] = set()
    out: list[str] = []
    for item in raw:
        if not isinstance(item, str):
            continue
        term = item.strip()[:_SARVAM_KEYTERM_MAX_LEN]
        if not term or term in seen:
            continue
        seen.add(term)
        out.append(term)
        if len(out) >= _SARVAM_KEYTERM_LIMIT:
            break
    return out


class SarvamSTT(StreamingSTT):
    """Sarvam saaras:v4 realtime socket.

    endpointing=manual (the default): our VAD sends speech_start / speech_end, and only the turn audio is sent.
    endpointing=vad: audio, including silence, streams continuously and Sarvam delimits the utterance.
    A mid-call change is a config.update, which Sarvam applies at the next utterance boundary.
    """

    def __init__(self, cfg: dict) -> None:
        super().__init__()
        self._key = _require_key(cfg, "STT")
        language = cfg.get("language") or "en-IN"
        self._language = "auto" if language in ("unknown", "auto", "") else language
        self._mode = cfg.get("mode") or "transcribe"
        self._ws = None
        self._reader = None
        self._ping_task: asyncio.Task | None = None
        self._open = False
        self._final = ""
        self._final_ready = asyncio.Event()
        self._wanted = self._language
        self._switch_task: asyncio.Task | None = None
        self._last_send = 0.0
        saved = cfg.get("endpointing") or "manual"
        saved = saved if saved in ("manual", "vad") else "manual"
        self._endpointing = saved
        self._pending_endpointing = saved
        self._config_endpointing = saved
        self._pcm_buf = bytearray()
        self._vad_open = False
        self._vad_speaking = False
        self._vad_finals: list[str] = []
        self._keyterms = _normalize_keyterms(cfg.get("keyterms"))

    @property
    def endpointing(self) -> str:
        return self._endpointing

    @property
    def pending_endpointing(self) -> str:
        return self._pending_endpointing

    @property
    def vad_speaking(self) -> bool:
        """True while Sarvam's own VAD says the caller is still talking."""
        return self._endpointing == "vad" and self._vad_speaking

    def _url(self, language: str) -> str:
        params = {
            "language_code": language,
            "stream_type": "balanced",
            "endpointing": self._pending_endpointing,
            "encoding": "linear16",
            "sample_rate": "16000",
            "model": SARVAM_REALTIME_MODEL,
            "mode": self._mode,
            "return_timestamps": "false",
        }
        if self._keyterms:
            params["keyterms"] = json.dumps(self._keyterms, separators=(",", ":"), ensure_ascii=False)
        return f"wss://api.sarvam.ai/speech-to-text-realtime/ws?{urlencode(params)}"

    async def connect(self) -> None:
        self._ws = await _ws_connect(self._url(self._language), {"Api-Subscription-Key": self._key})
        self._config_endpointing = self._pending_endpointing
        self._endpointing = self._pending_endpointing
        self._final_ready = asyncio.Event()
        self._reader = asyncio.create_task(self._read(self._ws))
        if self._ping_task is None or self._ping_task.done():
            self._ping_task = asyncio.create_task(self._ping())

    def _utterance_busy(self) -> bool:
        """An utterance Sarvam has not finalized yet. endpointing changes wait for that boundary.

        `_finishing` is not included: the final (or the timeout) is the boundary, and finish() still holds that
        flag while it applies the deferred mode.
        """
        if self._open:
            return True
        return self._endpointing == "vad" and self._vad_open

    def _adopt_pending_endpointing(self) -> None:
        if self._utterance_busy():
            return
        if self._pending_endpointing != self._endpointing:
            self._endpointing = self._pending_endpointing

    async def set_endpointing(self, mode: str) -> str:
        """Switch manual/vad. Returns 'now', or 'next' when the current utterance must finish first.

        Sarvam applies config.update at the next utterance boundary, so the local send path waits too.
        """
        mode = "vad" if mode == "vad" else "manual"
        async with self._io_lock:
            if mode != self._pending_endpointing:
                self._pending_endpointing = mode
                if self._ws is not None and mode != self._config_endpointing:
                    await self._ws.send(json.dumps({"event": "config.update", "endpointing": mode}))
                    self._config_endpointing = mode
            self._adopt_pending_endpointing()
            return "now" if self._endpointing == mode else "next"

    def take_vad_final(self) -> str:
        """One Sarvam-delimited transcript, or '' when none is waiting. Manual mode never queues these."""
        if not self._vad_finals:
            return ""
        return self._vad_finals.pop(0)

    async def _ping(self) -> None:
        """v4 closes the socket after 60 s with no audio. Manual mode sends audio only inside a turn."""
        try:
            while True:
                await asyncio.sleep(20)
                ws = self._ws
                if ws is None or time.monotonic() - self._last_send < 15:
                    continue
                try:
                    async with self._io_lock:
                        if self._ws is ws:
                            await ws.send(json.dumps({"event": "ping"}))
                except Exception:
                    logger.debug("sarvam stt ping failed", exc_info=True)
        except asyncio.CancelledError:
            raise

    def request_language(self, code: str) -> None:
        """Switch between Hindi, Marathi and English recognition as the caller does.

        A Hindi socket turns a short Marathi "हो, ठीक आहे" into Hindi and writes English words in Devanagari; a
        Marathi one turns Hindi "है" into "आहे". So the socket follows the caller, reopened between utterances."""
        if not code or code == self._wanted:
            return
        self._wanted = code
        if self._switch_task is None or self._switch_task.done():
            self._switch_task = asyncio.create_task(self._switch())

    async def _switch(self) -> None:
        while self._wanted != self._language:
            target = self._wanted
            try:
                fresh = await _ws_connect(self._url(target), {"Api-Subscription-Key": self._key})
            except Exception as exc:  # noqa: BLE001
                logger.warning("sarvam stt could not switch to %s: %s", target, exc)
                self._wanted = self._language
                return
            swapped = False
            # The pipeline keeps streaming the silence after a turn until the turn is committed, so an utterance
            # is usually "open" here. Swap once no audio has arrived for a moment; mid-speech, wait (up to ~15 s).
            for _ in range(60):
                async with self._io_lock:
                    # Vad mode streams silence the whole time, so "no audio" never happens. Wait until Sarvam's
                    # utterance has closed. Manual mode swaps in the quiet after speech_end.
                    if self._endpointing == "vad":
                        busy = self._finishing or self._vad_open
                    else:
                        busy = self._finishing or (self._open and time.monotonic() - self._last_send < 0.3)
                    if not busy and target == self._wanted:
                        old, old_reader = self._ws, self._reader
                        self._ws, self._language = fresh, target
                        self._open = False  # whatever was open on the old socket was silence
                        self._vad_open = self._vad_speaking = False
                        self._config_endpointing = self._pending_endpointing
                        self._endpointing = self._pending_endpointing
                        self._final, self.partial_text = "", ""
                        self._final_ready = asyncio.Event()
                        self._reader = asyncio.create_task(self._read(fresh))
                        swapped = True
                if swapped or target != self._wanted:
                    break
                await asyncio.sleep(0.25)
            if not swapped:
                with contextlib.suppress(Exception):
                    await fresh.close()
                if target == self._wanted:
                    return
                continue
            logger.info("sarvam stt now %s", target)
            if old is not None:
                with contextlib.suppress(Exception):
                    await old.send(json.dumps({"event": "end"}))
                    await old.close()
            if old_reader is not None:
                old_reader.cancel()

    async def _read(self, ws) -> None:
        try:
            async for raw in ws:
                if isinstance(raw, bytes) or ws is not self._ws:
                    continue
                data = json.loads(raw)
                event = data.get("event")
                if event == "transcript.partial":
                    self.partial_text = (data.get("text") or "").strip()
                elif event == "vad.speech_start" and self._endpointing == "vad":
                    self._vad_speaking = True
                    self._vad_open = True
                elif event == "vad.speech_end":
                    self._vad_speaking = False
                elif event == "transcript.final":
                    text = (data.get("text") or "").strip()
                    if self._endpointing == "vad":
                        if text:
                            self._vad_finals.append(text)
                        self.partial_text = ""
                        self._vad_open = False
                        self._vad_speaking = False
                    else:
                        if text:
                            self._final = text
                        self._final_ready.set()
                    if not self._utterance_busy():
                        self._adopt_pending_endpointing()
                elif event == "error":
                    logger.warning("sarvam stt error: %s", data.get("message") or data)
                    self._final_ready.set()
                    self._vad_open = False
                    self._vad_speaking = False
                    self._adopt_pending_endpointing()
        except asyncio.CancelledError:
            raise
        except Exception:
            if ws is self._ws:
                logger.warning("sarvam stt socket closed", exc_info=True)
                self._final_ready.set()

    async def _emit_audio(self, *, flush: bool) -> None:
        """JSON audio_input frames of about 100 ms. An odd trailing byte stays buffered so a sample is never split."""
        assert self._ws is not None
        while self._pcm_buf:
            if len(self._pcm_buf) >= _SARVAM_AUDIO_CHUNK:
                take = _SARVAM_AUDIO_CHUNK
            elif flush:
                take = len(self._pcm_buf) - (len(self._pcm_buf) % 2)
                if take <= 0:
                    return
            else:
                return
            chunk = bytes(self._pcm_buf[:take])
            del self._pcm_buf[:take]
            await self._ws.send(json.dumps({
                "event": "audio_input",
                "audio": base64.b64encode(chunk).decode("ascii"),
            }))
            if take < _SARVAM_AUDIO_CHUNK:
                return

    async def _send(self, pcm: bytes) -> None:
        assert self._ws is not None
        self._last_send = time.monotonic()
        self._adopt_pending_endpointing()
        if self._endpointing != "vad":
            if not self._open:
                self._final = ""
                self.partial_text = ""
                self._final_ready.clear()
                await self._ws.send(json.dumps({"event": "speech_start"}))
                self._open = True
        if pcm:
            self._pcm_buf.extend(pcm)
        await self._emit_audio(flush=False)

    async def _finish(self) -> str:
        if self._endpointing == "vad" or self._ws is None:
            # Vad mode finalizes itself. speech_end here would close a turn Sarvam still owns.
            self._adopt_pending_endpointing()
            return ""
        if not self._open:
            self._adopt_pending_endpointing()
            return ""
        self._open = False
        await self._emit_audio(flush=True)
        await self._ws.send(json.dumps({"event": "speech_end"}))
        try:
            await asyncio.wait_for(self._final_ready.wait(), timeout=3)
        except asyncio.TimeoutError:
            logger.info("sarvam stt final timed out; using the partial")
        text = (self._final or self.partial_text).strip()
        self._final = ""
        self.partial_text = ""
        self._adopt_pending_endpointing()
        if self._wanted != self._language and (self._switch_task is None or self._switch_task.done()):
            self._switch_task = asyncio.create_task(self._switch())
        return text

    async def close(self) -> None:
        if self._switch_task is not None and not self._switch_task.done():
            self._switch_task.cancel()
        if self._ping_task is not None and not self._ping_task.done():
            self._ping_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._ping_task
        ws = self._ws
        self._ws = None
        if ws is not None:
            try:
                await ws.send(json.dumps({"event": "end"}))
            except Exception:
                pass
            await ws.close()
        if self._reader:
            self._reader.cancel()


class DeepgramSTT(StreamingSTT):
    def __init__(self, cfg: dict) -> None:
        super().__init__()
        self._key = _require_key(cfg, "STT")
        self._model = cfg["model"]
        self._language = cfg.get("language") or "en"
        self._ws = None
        self._reader = None
        self._finals = ""
        self._speech_final = asyncio.Event()
        self._last_send = 0.0
        self._keepalive_task: asyncio.Task | None = None

    async def _keepalive(self) -> None:
        """Deepgram closes the socket after about 10 s with no audio, and audio is sent only inside a caller's turn,
        so a long agent reply or a quiet caller dropped recognition for the rest of the call."""
        while True:
            await asyncio.sleep(3)
            ws = self._ws
            if ws is None or time.monotonic() - self._last_send < 4:
                continue
            try:
                async with self._io_lock:
                    if self._ws is ws:
                        await ws.send(json.dumps({"type": "KeepAlive"}))
                        self._last_send = time.monotonic()
            except Exception:
                logger.debug("deepgram keepalive failed", exc_info=True)

    async def connect(self) -> None:

        query = urlencode({
            "model": self._model,
            "language": self._language,
            "encoding": "linear16",
            "sample_rate": "16000",
            "channels": "1",
            "interim_results": "true",
            "punctuate": "true",
            "smart_format": "false",
            "filler_words": "true",
            "vad_events": "true",
            "endpointing": "300",
        })
        self._ws = await _ws_connect(
            f"wss://api.deepgram.com/v1/listen?{query}",
            {"Authorization": f"Token {self._key}"},
        )
        self._speech_final = asyncio.Event()
        self._reader = asyncio.create_task(self._read())
        self._last_send = time.monotonic()
        if self._keepalive_task is None or self._keepalive_task.done():
            self._keepalive_task = asyncio.create_task(self._keepalive())

    async def _read(self) -> None:
        assert self._ws is not None
        try:
            async for raw in self._ws:
                if isinstance(raw, bytes):
                    continue
                data = json.loads(raw)
                if data.get("type") != "Results":
                    continue
                alts = (data.get("channel") or {}).get("alternatives") or [{}]
                text = (alts[0].get("transcript") or "").strip()
                if data.get("is_final"):
                    if text:
                        self._finals = f"{self._finals} {text}".strip()
                    self.partial_text = ""
                    if data.get("speech_final") or data.get("from_finalize"):
                        self._speech_final.set()
                elif text:
                    self.partial_text = text
        except Exception:
            logger.warning("deepgram stt socket closed", exc_info=True)
            self._speech_final.set()

    async def _send(self, pcm: bytes) -> None:
        assert self._ws is not None
        await self._ws.send(pcm)
        self._last_send = time.monotonic()

    def preview(self) -> str:
        return f"{self._finals} {self.partial_text}".strip()

    async def _finish(self) -> str:
        if self._ws is None:
            return ""
        self._speech_final.clear()
        await self._ws.send(json.dumps({"type": "Finalize"}))
        self._last_send = time.monotonic()
        try:
            await asyncio.wait_for(self._speech_final.wait(), timeout=2)
        except asyncio.TimeoutError:
            pass
        text = f"{self._finals} {self.partial_text}".strip()
        self._finals = ""
        self.partial_text = ""
        return text

    async def close(self) -> None:
        if self._keepalive_task is not None:
            self._keepalive_task.cancel()
        if self._ws is not None:
            try:
                await self._ws.send(json.dumps({"type": "CloseStream"}))
            except Exception:
                pass
            await self._ws.close()
        if self._reader:
            self._reader.cancel()


class SonioxSTT(StreamingSTT):
    def __init__(self, cfg: dict) -> None:
        super().__init__()
        self._key = _require_key(cfg, "STT")
        self._model = cfg["model"]
        language = cfg.get("language") or ""
        self._hints = None if language in ("auto", "") else [p.strip() for p in language.split(",") if p.strip()]
        # Soniox: language_hints_strict restricts recognition to language_hints.
        self._hints_strict = bool(cfg.get("language_hints_strict"))
        self._ws = None
        self._reader = None
        self._finals = ""
        self._non_final = ""
        self._fin = asyncio.Event()

    async def connect(self) -> None:
        import asyncio

        self._ws = await _ws_connect("wss://stt-rt.soniox.com/transcribe-websocket", {})
        config = {
            "api_key": self._key,
            "model": self._model,
            "audio_format": "pcm_s16le",
            "sample_rate": 16000,
            "num_channels": 1,
            "enable_endpoint_detection": False,
            "enable_language_identification": True,
        }
        if self._hints:
            config["language_hints"] = self._hints
        if self._hints_strict:
            config["language_hints_strict"] = True
        await self._ws.send(json.dumps(config))
        self._fin = asyncio.Event()
        self._reader = asyncio.create_task(self._read())

    async def _read(self) -> None:
        assert self._ws is not None
        try:
            async for raw in self._ws:
                if isinstance(raw, bytes):
                    continue
                data = json.loads(raw)
                if data.get("error_message") or data.get("error_code"):
                    logger.warning("soniox stt error: %s", data.get("error_message") or data)
                    self._fin.set()
                    continue
                non_final = []
                saw_fin = False
                for token in data.get("tokens") or []:
                    text = token.get("text") or ""
                    if text in ("<end>", "<fin>"):
                        saw_fin = True
                        continue
                    if token.get("is_final"):
                        self._finals += text
                    else:
                        non_final.append(text)
                self._non_final = "".join(non_final)
                self.partial_text = f"{self._finals}{self._non_final}".strip()
                if saw_fin or data.get("finished"):
                    self._fin.set()
        except Exception:
            logger.warning("soniox stt socket closed", exc_info=True)
            self._fin.set()

    async def _send(self, pcm: bytes) -> None:
        assert self._ws is not None
        await self._ws.send(pcm)

    async def _finish(self) -> str:
        if self._ws is None:
            return ""
        self._fin.clear()
        try:
            await self._ws.send(json.dumps({"type": "finalize"}))
        except Exception:
            pass
        try:
            await asyncio.wait_for(self._fin.wait(), timeout=2)
        except asyncio.TimeoutError:
            pass
        text = f"{self._finals}{self._non_final}".strip()
        self._finals = ""
        self._non_final = ""
        self.partial_text = ""
        return text

    async def close(self) -> None:
        if self._ws is not None:
            try:
                await self._ws.send("")
            except Exception:
                pass
            await self._ws.close()
        if self._reader:
            self._reader.cancel()


def open_stt(cfg: dict) -> StreamingSTT:
    provider = cfg["stt"]["provider"]
    if provider == "sarvam":
        return SarvamSTT(cfg["stt"])
    if provider == "deepgram":
        return DeepgramSTT(cfg["stt"])
    if provider == "soniox":
        return SonioxSTT(cfg["stt"])
    raise SpeechError(f"Unsupported STT provider: {provider}")


def pcm_ms(pcm_bytes: int) -> int:
    """Milliseconds of 16 kHz 16-bit mono PCM."""
    if pcm_bytes <= 0:
        return 0
    return (int(pcm_bytes) * 1000) // (RATE * 2)


def _openai_usage(usage: dict) -> dict:
    details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {}
    return {
        "input_tokens": int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0),
        "output_tokens": int(usage.get("completion_tokens") or usage.get("output_tokens") or 0),
        "cached_input_tokens": int(details.get("cached_tokens") or usage.get("cached_tokens") or 0),
    }


def _gemini_usage(meta: dict) -> dict:
    return {
        "input_tokens": int(meta.get("promptTokenCount") or 0),
        "output_tokens": int(meta.get("candidatesTokenCount") or 0),
        "cached_input_tokens": int(meta.get("cachedContentTokenCount") or 0),
    }


def _estimate_llm_usage(messages: list[dict], output_chars: int) -> dict:
    input_chars = 0
    for message in messages or []:
        input_chars += len(str(message.get("content") or ""))
        for call in message.get("tool_calls") or []:
            input_chars += len(json.dumps(call, ensure_ascii=False, default=str))
    return {
        "input_tokens": max(1, input_chars // 4),
        "output_tokens": max(0, int(output_chars) // 4),
        "cached_input_tokens": 0,
        "estimated": True,
    }


class LLMRetryable(SpeechError):
    """A provider error worth one quick retry: rate limit, overload, gateway error."""


_RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504, 529}
_LLM_ATTEMPTS = 2


def _http_error(provider: str, status: int, detail: str) -> SpeechError:
    cls = LLMRetryable if status in _RETRY_STATUS else SpeechError
    return cls(f"{provider} LLM HTTP {status}: {detail}")


async def _store_llm_turn(
    cfg: dict, messages: list[dict], tools: list[dict] | None, *, kind: str, error: str = "", usage: dict | None = None,
) -> None:
    """Write the request that went to the model. A logging failure must not drop the call."""
    if _write_llm_turn is None:
        return
    try:
        await asyncio.to_thread(
            _write_llm_turn, kind=kind, cfg=cfg, messages=messages, tools=tools, error=error, usage=usage,
        )
    except Exception:
        logger.warning("could not store llm turn", exc_info=True)


async def stream_llm(cfg: dict, messages: list[dict], *, tools: list[dict] | None = None) -> AsyncIterator[tuple[str, object]]:
    """Yield ('text', chunk), then ('tool', call) for each tool, then ('end_call', '') to hang up.

    A rate limit, overload or dropped connection before the first token is retried once after a short pause, so
    one bad response from the provider doesn't leave the caller in silence. Once anything has been yielded it is
    never retried (the caller may already be hearing it). Network errors come out as SpeechError."""
    usage = None
    error = ""
    sent = messages
    try:
        section = cfg["llm"]
        key = _require_key(section, "LLM")
        provider = section["provider"]
        window = context_budget.context_window(section)
        budget = None
        if window:
            budget = window - int(section.get("max_tokens", 250) or 250) - context_budget.SAFETY_TOKENS
        shrunk_for_window = False
        attempt = 0
        while attempt < _LLM_ATTEMPTS:
            attempt += 1
            started = False
            sent = context_budget.fit(messages, tools, budget) if budget else context_budget.fit(messages, tools, 10**9)
            try:
                stream = (_gemini if provider == "google" else _openai_compatible)(section, key, sent, tools=tools)
                saw_usage = False
                output_chars = 0
                async for item in stream:
                    started = True
                    kind, chunk = item
                    if kind == "text":
                        output_chars += len(str(chunk or ""))
                    elif kind == "usage":
                        saw_usage = True
                        if isinstance(chunk, dict):
                            usage = chunk
                    yield item
                if not saw_usage:
                    usage = _estimate_llm_usage(sent, output_chars)
                    yield ("usage", usage)
                return
            except SpeechError as exc:
                if not started and not shrunk_for_window and context_budget.is_context_error(exc):
                    # Our estimate was low for this prompt: cut a quarter more and try again at once.
                    shrunk_for_window = True
                    attempt -= 1
                    estimated = context_budget.estimate(sent, tools)
                    budget = int(min(budget or estimated, estimated) * 0.75)
                    logger.warning("%s LLM context too long (~%s tokens sent); retrying at %s", provider, estimated, budget)
                    continue
                if not isinstance(exc, LLMRetryable) or started or attempt >= _LLM_ATTEMPTS:
                    raise
                logger.warning("%s LLM failed before the first token (%r); retrying once", provider, exc)
                await asyncio.sleep(0.25)
            except httpx.TransportError as exc:
                if started or attempt >= _LLM_ATTEMPTS:
                    if isinstance(exc, SpeechError):
                        raise
                    raise SpeechError(f"{provider} LLM connection failed: {exc!r}"[:500]) from exc
                logger.warning("%s LLM failed before the first token (%r); retrying once", provider, exc)
                await asyncio.sleep(0.25)
    except Exception as exc:
        error = str(exc)[:4000]
        raise
    finally:
        await _store_llm_turn(cfg, sent, tools, kind="turn", error=error, usage=usage)


# One HTTP client per event loop for LLM requests, so a call's turns reuse an open TLS connection instead of paying
# DNS, TCP and TLS on every turn. warm_llm opens it while the greeting plays, so the first answer reuses it too.
_LLM_CLIENTS: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, httpx.AsyncClient]" = weakref.WeakKeyDictionary()


def _llm_client() -> httpx.AsyncClient:
    loop = asyncio.get_running_loop()
    client = _LLM_CLIENTS.get(loop)
    if client is None or client.is_closed:
        client = httpx.AsyncClient(
            timeout=httpx.Timeout(60, connect=10),
            # Shorter than the providers' own idle timeout, so a pooled connection is never one they already
            # closed (that showed up as "Server disconnected" on the first turn after a pause).
            limits=httpx.Limits(max_connections=50, max_keepalive_connections=20, keepalive_expiry=50),
        )
        _LLM_CLIENTS[loop] = client
    return client


def _http_client() -> httpx.AsyncClient:
    """The pooled client for every provider request, voices included. A new client per sentence paid DNS, TCP and
    TLS each time: from India to a US voice API that was 0.6-0.8 s before the first byte of every sentence."""
    return _llm_client()


async def _warm_connection(url: str) -> None:
    """Open a pooled connection to a voice API before its first sentence. Never fails the call."""
    with contextlib.suppress(Exception):
        await asyncio.wait_for(_http_client().get(url), 3)


async def close_llm_client() -> None:
    """Close this event loop's LLM client. For short-lived loops (asyncio.run per WhatsApp message), so their
    sockets are released at once instead of whenever the garbage collector gets to them."""
    client = _LLM_CLIENTS.pop(asyncio.get_running_loop(), None)
    if client is not None and not client.is_closed:
        with contextlib.suppress(Exception):
            await client.aclose()


async def warm_llm(cfg: dict, messages: list[dict], *, tools: list[dict] | None = None) -> dict | None:
    """Send a one-token request with the call's system prompt and tools while the greeting plays.

    The provider caches the prompt prefix for a few minutes. Without this the caller's first answer pays for a
    cold cache (measured 1.9-2.3 s to first audio on turn one versus 1.0-1.6 s on later turns). The tool list is
    part of that prefix: warmed without it, the first real turn got 0 of 14,400 tokens from the cache; with it,
    14,336, and the first word came about 0.45 s sooner.
    """
    section = cfg["llm"]
    if section.get("provider") not in ("openai", "groq") or not section.get("api_key"):
        return
    body: dict = {
        "model": section["model"],
        "messages": [m for m in messages if m["role"] == "system"] + [{"role": "user", "content": "."}],
        "max_completion_tokens": 1,
    }
    if tools:
        body["tools"] = tools
        body["tool_choice"] = "auto"
    _cache_hint(section, body)
    if str(section["model"]).startswith("gpt-5"):
        body["reasoning_effort"] = "minimal"
        body["max_completion_tokens"] = 16
    url = _openai_base(section["provider"], section["model"]) + "/chat/completions"
    stored_messages = body.get("messages") or messages
    error = ""
    usage = None
    try:
        resp = await _llm_client().post(url, json=body, headers={"Authorization": f"Bearer {section['api_key']}"}, timeout=15)
        data = resp.json() if resp is not None else {}
        raw = data.get("usage") if isinstance(data, dict) else None
        if raw:
            usage = _openai_usage(raw)
        else:
            usage = _estimate_llm_usage(stored_messages, 0)
        return usage
    except Exception as exc:
        error = str(exc)[:4000]
        logger.info("llm warm-up failed", exc_info=True)
        return None
    finally:
        await _store_llm_turn(cfg, stored_messages, tools, kind="warm", error=error, usage=usage)


def _cache_hint(section: dict, body: dict) -> None:
    """OpenAI routes requests with the same prompt_cache_key to the same cache, so every call of one agent (and its
    warm-up) shares the cached instructions and tools. Other providers don't take the field."""
    if section.get("provider") == "openai" and section.get("cache_key"):
        body["prompt_cache_key"] = str(section["cache_key"])[:64]


def _openai_base(provider: str, model: str) -> str:
    if provider == "groq":
        return "https://api.groq.com/openai/v1"
    if provider == "sarvam":
        return "https://api.sarvam.ai/v1" if model == "sarvam-105b-conversations" else "https://api.sarvam.ai/v2"
    return "https://api.openai.com/v1"


def _finish_tools(calls: dict) -> list[tuple[str, object]]:
    """Turn accumulated tool-call fragments into end_call or complete tool events."""
    events = []
    for index in sorted(calls):
        slot = calls[index]
        name = slot.get("name") or ""
        if not name:
            continue
        if name == "end_call":
            events.append(("end_call", ""))
            continue
        raw = slot.get("arguments") or "{}"
        try:
            arguments = json.loads(raw) if isinstance(raw, str) else raw
        except json.JSONDecodeError:
            arguments = {}
        if not isinstance(arguments, dict):
            arguments = {}
        events.append(("tool", {"id": slot.get("id") or uuid.uuid4().hex, "name": name, "arguments": arguments}))
    return events


async def _openai_compatible(section: dict, key: str, messages: list[dict], *, tools: list[dict] | None) -> AsyncIterator[tuple[str, object]]:
    body: dict = {
        "model": section["model"],
        "messages": messages,
        "stream": True,
        "max_completion_tokens": section.get("max_tokens", 250),
    }
    if section.get("provider") != "openai":
        # Sarvam (and other OpenAI-compatible APIs) read only max_tokens; without it Sarvam reserved 2048 tokens of
        # the 32k window for every reply.
        body["max_tokens"] = body.pop("max_completion_tokens")
    if not str(section["model"]).startswith("gpt-5"):
        body["temperature"] = section.get("temperature", 0.7)
    else:
        body["reasoning_effort"] = "minimal"
    if tools:
        body["tools"] = tools
        body["tool_choice"] = "auto"
    body["stream_options"] = {"include_usage": True}
    _cache_hint(section, body)
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    url = _openai_base(section["provider"], section["model"]) + "/chat/completions"
    pending: dict[int, dict] = {}
    async with _llm_client().stream("POST", url, json=body, headers=headers) as resp:
        if resp.status_code >= 400:
            detail = (await resp.aread()).decode()[:500]
            raise _http_error(section["provider"], resp.status_code, detail)
        async for line in resp.aiter_lines():
            if not line.startswith("data:"):
                continue
            payload = line.removeprefix("data:").strip()
            if payload == "[DONE]":
                break
            try:
                data = json.loads(payload)
            except json.JSONDecodeError:
                continue
            usage = data.get("usage")
            if usage:
                yield ("usage", _openai_usage(usage))
            choice = (data.get("choices") or [{}])[0]
            delta = choice.get("delta") or {}
            if delta.get("content"):
                yield ("text", delta["content"])
            for call in delta.get("tool_calls") or []:
                slot = pending.setdefault(call.get("index", 0), {"id": "", "name": "", "arguments": ""})
                if call.get("id"):
                    slot["id"] = call["id"]
                function = call.get("function") or {}
                slot["name"] += function.get("name") or ""
                slot["arguments"] += function.get("arguments") or ""
    for event in _finish_tools(pending):
        yield event


async def _gemini(section: dict, key: str, messages: list[dict], *, tools: list[dict] | None) -> AsyncIterator[tuple[str, object]]:
    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
    contents = []
    for message in messages:
        if message["role"] == "system":
            continue
        text = message.get("content") or ""
        if message["role"] == "tool":
            role = "user"
        elif message.get("tool_calls") and not text:
            continue
        else:
            role = "user" if message["role"] == "user" else "model"
        if not text:
            continue
        # A barge-in can leave two caller turns in a row; Gemini expects alternating roles.
        if contents and contents[-1]["role"] == role:
            contents[-1]["parts"].append({"text": text})
        else:
            contents.append({"role": role, "parts": [{"text": text}]})
    if not contents:
        contents = [{"role": "user", "parts": [{"text": "Hello"}]}]
    body: dict = {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": contents,
        "generationConfig": {
            "temperature": section.get("temperature", 0.7),
            "maxOutputTokens": section.get("max_tokens", 250),
        },
    }
    if str(section["model"]).startswith("gemini-2.5"):
        body["generationConfig"]["thinkingConfig"] = {"thinkingBudget": 0}
    if tools:
        body["tools"] = [{"functionDeclarations": [{
            "name": tool["function"]["name"],
            "description": tool["function"]["description"],
            "parameters": tool["function"]["parameters"],
        } for tool in tools]}]
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{section['model']}:streamGenerateContent?alt=sse"
    )
    pending: dict[int, dict] = {}
    last_usage = None
    async with _llm_client().stream("POST", url, json=body, headers={"x-goog-api-key": key}) as resp:
        if resp.status_code >= 400:
            detail = (await resp.aread()).decode()[:500]
            raise _http_error("google", resp.status_code, detail)
        async for line in resp.aiter_lines():
            if not line.startswith("data:"):
                continue
            try:
                data = json.loads(line.removeprefix("data:").strip())
            except json.JSONDecodeError:
                continue
            meta = data.get("usageMetadata")
            if meta:
                last_usage = _gemini_usage(meta)
            parts = (((data.get("candidates") or [{}])[0].get("content") or {}).get("parts")) or []
            for part in parts:
                if part.get("text"):
                    yield ("text", part["text"])
                call = part.get("functionCall") or {}
                if call.get("name"):
                    pending[len(pending)] = {"id": "", "name": call["name"], "arguments": call.get("args") or {}}
    if last_usage:
        yield ("usage", last_usage)
    for event in _finish_tools(pending):
        yield event


_DASH = re.compile(r"\s*[—–]\s*|\s+-\s+")


def _speakable(text: str) -> str:
    """Models like em-dashes ("बस ये पूछना था — आप…"); voices read them oddly, a comma is a natural pause. Markdown and
    emojis go, and written-only Hindi and Marathi words ("कृपया", "प्रतीक्षा") become the spoken ones."""
    text = spoken_words(plain_speech(text))
    text = spell_ordinals(text)
    text = spell_spoken_numbers(text)
    text = _DASH.sub(", ", text)
    return re.sub(r",\s*([,.?!।])", r"\1", text).strip().strip(",").strip()


_BOUNDARY = re.compile(r"(?<=[^\d])[.?!।](?=\s|$)|\n")
# A dot after these ends a word, not a sentence: "Rs. 500" is one amount, "Dr. Mehta" one name.
_ABBREVIATION = re.compile(r"(?:^|(?<=[\s(]))(?:rs|mr|mrs|ms|dr|st|sr|jr|vs|approx|dept|govt)$", re.IGNORECASE)


def _sentence_end(buf: str):
    start = 0
    while (match := _BOUNDARY.search(buf, start)) is not None:
        if match.group(0) == "." and _ABBREVIATION.search(buf, 0, match.start()):
            start = match.end()
            continue
        return match
    return None


async def sentences(chunks: AsyncIterator[str]) -> AsyncIterator[str]:
    """Group streamed tokens into speakable sentences."""
    buf = ""
    async for chunk in chunks:
        buf += chunk
        while True:
            match = _sentence_end(buf)
            if not match:
                break
            piece = _speakable(buf[: match.end()])
            buf = buf[match.end() :]
            if piece:
                yield piece
    tail = _speakable(buf)
    if tail:
        yield tail


class TTS:
    async def synthesize(self, text: str) -> AsyncIterator[bytes]:
        """Yield 16 kHz PCM16, in small frames."""
        raise NotImplementedError
        yield b""  # pragma: no cover


class MeteredTTS(TTS):
    """Counts characters submitted and PCM that came back, including a sentence cut off mid-stream."""

    def __init__(self, inner: TTS) -> None:
        self._inner = inner
        self.usage_events: list[dict] = []

    def __getattr__(self, name: str):
        return getattr(self._inner, name)

    async def synthesize(self, text: str, **options) -> AsyncIterator[bytes]:
        chars = len(text or "")
        pcm = 0
        try:
            async for frame in self._inner.synthesize(text, **options):
                pcm += len(frame or b"")
                yield frame
        finally:
            self.usage_events.append({"characters": chars, "audio_ms": pcm_ms(pcm)})


def _frames(pcm: bytes, rate: int) -> list[bytes]:
    return pcm16_chunks(resample_pcm16(even_pcm(pcm), rate, RATE), RATE, 40)


_FRAME = int(RATE * 0.04) * 2


async def _pcm_chunks(chunks: AsyncIterator[bytes]) -> AsyncIterator[bytes]:
    """Yield PCM16, dropping a WAV header if the provider wrapped the stream in one."""
    pending = b""
    header_done = False
    async for chunk in chunks:
        if header_done:
            if chunk:
                yield chunk
            continue
        pending += chunk
        payload = wav_payload(pending)
        if payload is None:
            continue
        header_done = True
        pending = b""
        if payload:
            yield payload
    if not header_done and pending and not pending.startswith(b"RIFF"):
        yield pending


async def _paced(chunks: AsyncIterator[bytes], rate: int) -> AsyncIterator[bytes]:
    """Buffer provider audio and yield 40 ms frames at 16 kHz."""
    pending = b""
    async for chunk in chunks:
        pending += chunk
        if rate == RATE:
            pending = even_pcm(pending)
            while len(pending) >= _FRAME:
                yield pending[:_FRAME]
                pending = pending[_FRAME:]
        elif len(pending) >= int(rate * 0.2) * 2:
            # Resample a block and keep a short tail so the next block joins cleanly.
            keep = int(rate * 0.02) * 2
            head, pending = pending[:-keep], pending[-keep:]
            for frame in _frames(head, rate):
                yield frame
    if pending:
        for frame in _frames(pending, rate):
            yield frame


_DEVANAGARI_CHAR = re.compile(r"[\u0900-\u097F]")

# Agent languages whose voice can switch per sentence, and the code each detected language uses.
_SARVAM_SWITCHABLE = {"hi-IN": "hi-IN", "mr-IN": "mr-IN", "en-IN": "en-IN", "hi": "hi-IN", "mr": "mr-IN", "en": "en-IN"}


class _SarvamSession:
    def __init__(self, ws, language: str) -> None:
        self.ws = ws
        self.language = language
        self.reader: asyncio.Task | None = None
        self.queue: asyncio.Queue | None = None
        self.dead = False


class SarvamTTS(TTS):
    """Streams over Sarvam's TTS WebSocket, one socket reused between sentences.

    The REST endpoint only answers once the whole sentence is synthesized (measured 0.9-1.0 s, up to 2.3 s on calls
    for long sentences); the socket sends the first audio after about 0.2 s. If the socket can't be opened or drops
    before any audio, that sentence goes through REST instead. Closing the socket is how barge-in stops synthesis.
    """

    _WS = "wss://api.sarvam.ai/text-to-speech/ws"
    _MAX_SOCKET_FAILURES = 3

    def __init__(self, cfg: dict, behavior: dict) -> None:
        self._key = _require_key(cfg, "TTS")
        self._model = cfg["model"]
        self._speaker = cfg["voice"]
        self._language = cfg.get("language") or "en-IN"
        self._pace = float(cfg.get("speed") or 1.0)
        # Sent only when set: pitch and loudness exist on bulbul:v2, temperature on v3 and later.
        self._voice_options = {k: float(cfg[k]) for k in ("pitch", "loudness", "temperature") if cfg.get(k) is not None}
        self._pool: dict[str, _SarvamSession] = {}
        self._pool_lock = asyncio.Lock()
        self._preferred = ""
        self._socket_failures = 0
        self._refill: asyncio.Task | None = None
        self._closed = False

    @property
    def _streaming(self) -> bool:
        return self._socket_failures < self._MAX_SOCKET_FAILURES

    def language_for(self, text: str) -> str:
        """Hindi, Marathi or English per sentence, for an agent whose voice is set to one of them.

        The language code sets pronunciation and how numbers and dates are read, so a Marathi or English reply
        from a Hindi agent is sent as mr-IN or en-IN."""
        if self._language not in _SARVAM_SWITCHABLE:
            return self._language
        detected = detect_language(text)
        if detected in (None, "en") and _DEVANAGARI_CHAR.search(text):
            # "Same address, Paud Road वरून?" is Marathi with English words, not English. And a short "हम्म।" or
            # "अच्छा।" is too short to tell, but read with English pronunciation it sounds foreign: never en-IN.
            fallback = self._preferred if self._preferred != "en-IN" else self._language
            return fallback if fallback != "en-IN" else "hi-IN"
        if detected:
            return _SARVAM_SWITCHABLE[detected]
        return self._preferred or self._language  # "Anything else?" follows the language of the call

    def prefer(self, code: str) -> None:
        """The language the caller is speaking now, used for sentences too short to tell."""
        if self._language in _SARVAM_SWITCHABLE and code in _SARVAM_SWITCHABLE:
            self._preferred = _SARVAM_SWITCHABLE[code]

    async def connect(self, language: str = "") -> None:
        """Open a socket before the first sentence. Never fails the call: REST is the fallback."""
        language = language or self._language
        if not self._streaming or self._closed:
            return
        try:
            async with self._pool_lock:
                session = self._pool.get(language)
                if session is None or session.dead:
                    self._pool[language] = await self._open_session(language)
        except Exception as exc:  # noqa: BLE001
            self._socket_failures += 1
            logger.warning("sarvam tts socket unavailable, using REST: %s", exc)

    async def _open_session(self, language: str) -> _SarvamSession:
        query = urlencode({"model": self._model, "send_completion_event": "true"})
        ws = await asyncio.wait_for(_ws_connect(f"{self._WS}?{query}", {"api-subscription-key": self._key}), 5)
        await ws.send(json.dumps({"type": "config", "data": {
            "speaker": self._speaker,
            "language_code": language,
            "pace": self._pace,
            "speech_sample_rate": str(RATE),
            "output_audio_codec": "linear16",
            "enable_preprocessing": True,
            "min_buffer_size": 30,
            "max_chunk_length": 150,
            **self._voice_options,
        }}))
        session = _SarvamSession(ws, language)
        session.reader = asyncio.create_task(self._read(session))
        return session

    async def _read(self, session: _SarvamSession) -> None:
        try:
            async for raw in session.ws:
                queue = session.queue
                if queue is None or isinstance(raw, bytes):
                    continue
                try:
                    data = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                kind = data.get("type")
                body = data.get("data") or {}
                if kind == "audio" and body.get("audio"):
                    await queue.put(base64.b64decode(body["audio"]))
                elif kind == "event" and body.get("event_type") == "final":
                    await queue.put(None)
                elif kind == "error":
                    await queue.put(SpeechError(f"Sarvam TTS: {body.get('message') or body}"))
        except Exception as exc:  # noqa: BLE001
            if not session.dead and not isinstance(exc, websockets.exceptions.ConnectionClosed):
                logger.warning("sarvam tts socket closed", exc_info=True)
        finally:
            session.dead = True
            if session.queue is not None:
                await session.queue.put(None)

    async def _take(self, language: str) -> _SarvamSession:
        async with self._pool_lock:
            session = self._pool.pop(language, None)
        if session is not None and session.dead:
            await self._close_session(session)
            session = None
        return session or await self._open_session(language)

    async def _give(self, session: _SarvamSession) -> None:
        if not session.dead and not self._closed:
            async with self._pool_lock:
                if session.language not in self._pool:
                    self._pool[session.language] = session
                    return
        await self._close_session(session)

    async def _close_session(self, session: _SarvamSession) -> None:
        session.dead = True
        session.queue = None
        ws, session.ws = session.ws, None
        if ws is not None:
            with contextlib.suppress(Exception):
                await ws.close()
        if session.reader is not None:
            session.reader.cancel()
            session.reader = None

    def _reopen_later(self, language: str) -> None:
        """After barge-in closed the socket, open the next one now so the next reply doesn't wait for it."""
        if self._closed or (self._refill is not None and not self._refill.done()):
            return
        with contextlib.suppress(RuntimeError):
            self._refill = asyncio.get_running_loop().create_task(self.connect(language))

    async def _stream(self, session: _SarvamSession, text: str) -> AsyncIterator[bytes]:
        session.queue = asyncio.Queue()
        await session.ws.send(json.dumps({"type": "text", "data": {"text": text}}))
        await session.ws.send(json.dumps({"type": "flush"}))
        while True:
            try:
                item = await asyncio.wait_for(session.queue.get(), timeout=15)
            except asyncio.TimeoutError as exc:
                raise SpeechError("Sarvam TTS timed out") from exc
            if isinstance(item, Exception):
                raise item
            if item is None:
                if session.dead:
                    raise SpeechError("Sarvam TTS connection closed")
                return
            yield item

    async def synthesize(self, text: str) -> AsyncIterator[bytes]:
        text = spell_spoken_numbers((text or "").strip())
        if not text:
            return
        # Language is chosen from the original line. Names are rewritten after that, so an English
        # sentence that mentions Kothrud stays an English voice while the name itself is said in Hindi.
        language = self.language_for(text)
        text = names_for_tts(text)
        session = None
        if self._streaming:
            try:
                session = await self._take(language)
            except Exception as exc:  # noqa: BLE001
                self._socket_failures += 1
                logger.warning("sarvam tts socket unavailable, using REST: %s", exc)
        if session is None:
            async for frame in self._rest(text, language):
                yield frame
            return
        started = False
        try:
            async for frame in _paced(self._stream(session, text), RATE):
                started = True
                yield frame
        except (SpeechError, websockets.exceptions.ConnectionClosed, OSError) as exc:
            await self._close_session(session)
            if started:
                raise SpeechError(str(exc)) from exc
            # Usually a socket the server closed while idle. Say this sentence through REST.
            self._socket_failures += 1
            logger.info("sarvam tts socket failed before audio, using REST: %s", exc)
            async for frame in self._rest(text, language):
                yield frame
            return
        except BaseException:
            # Barge-in (the generator was closed mid-sentence) or cancellation: drop this socket's leftover audio.
            await self._close_session(session)
            self._reopen_later(language)
            raise
        self._socket_failures = 0
        session.queue = None
        await self._give(session)

    async def close(self) -> None:
        self._closed = True
        if self._refill is not None and not self._refill.done():
            self._refill.cancel()
        async with self._pool_lock:
            sessions, self._pool = list(self._pool.values()), {}
        for session in sessions:
            await self._close_session(session)

    async def _rest(self, text: str, language: str = "") -> AsyncIterator[bytes]:
        # v4 Flash takes language_code. v2 and v3 still take target_language_code.
        language_field = "language_code" if str(self._model).startswith("bulbul:v4") else "target_language_code"
        payload = {
            language_field: language or self._language,
            "text": text,
            "speaker": self._speaker,
            "pace": self._pace,
            "speech_sample_rate": RATE,
            "model": self._model,
            "output_audio_codec": "linear16",
            "enable_preprocessing": True,
            **self._voice_options,
        }
        async with contextlib.nullcontext(_http_client()) as client:
            resp = await client.post(
                "https://api.sarvam.ai/text-to-speech",
                json=payload,
                headers={"api-subscription-key": self._key},
            )
        if resp.status_code >= 400:
            raise SpeechError(f"Sarvam TTS HTTP {resp.status_code}: {resp.text[:300]}")
        audios = resp.json().get("audios") or []
        if not audios:
            raise SpeechError("Sarvam TTS returned no audio")
        raw = base64.b64decode(audios[0])
        pcm, rate = strip_wav_header(raw)
        for frame in _frames(pcm, rate):
            yield frame


class ElevenLabsTTS(TTS):
    def __init__(self, cfg: dict, behavior: dict) -> None:
        self._key = _require_key(cfg, "TTS")
        self._voice = cfg["voice"]
        self._model = cfg["model"]
        # Only when set: base_language("") is "en", which made every Hindi line be read as English. Unset, the model
        # follows each sentence's own language, Hinglish included.
        self._language = base_language(cfg["language"]) if cfg.get("language") else ""
        self._speed = float(cfg.get("speed") or 1.0)

    async def connect(self) -> None:
        await _warm_connection("https://api.elevenlabs.io/v1/models")

    async def synthesize(self, text: str) -> AsyncIterator[bytes]:
        text = names_for_tts(text)
        settings = {"stability": 0.45, "similarity_boost": 0.8}
        if self._speed != 1.0:
            settings["speed"] = self._speed
        body = {"text": text, "model_id": self._model, "voice_settings": settings}
        if self._language:
            body["language_code"] = self._language
        url = f"https://api.elevenlabs.io/v1/text-to-speech/{self._voice}/stream?output_format=pcm_16000"

        async def _chunks():
            async with contextlib.nullcontext(_http_client()) as client:
                async with client.stream(
                    "POST", url, json=body, headers={"xi-api-key": self._key, "Content-Type": "application/json"}
                ) as resp:
                    if resp.status_code >= 400:
                        detail = (await resp.aread()).decode()[:300]
                        raise SpeechError(f"ElevenLabs TTS HTTP {resp.status_code}: {detail}")
                    async for chunk in resp.aiter_bytes():
                        yield chunk

        async for frame in _paced(_chunks(), RATE):
            yield frame


_CARTESIA_SWITCHABLE = ("hi", "mr", "en")
# Cartesia drops a context about a second after its last audio, so a sentence that comes later (after a lookup)
# starts a new one.
_CARTESIA_CONTINUE_S = 0.8
_CONTEXT_DONE = object()


class CartesiaReply:
    """The context one spoken reply's sentences share, so the voice carries its intonation from one sentence into
    the next instead of starting fresh each time."""

    def __init__(self) -> None:
        self.context = ""
        self.language = ""
        self.sentences = 0
        self.last_audio_at = 0.0


class CartesiaTTS(TTS):
    """Sonic over one WebSocket. Sentences of one reply (`open_reply`) continue one context, with a flush after each
    so its audio ends at `flush_done`; a sentence in another language opens a new context, since a context keeps
    the language it started with."""

    def __init__(self, cfg: dict, behavior: dict) -> None:
        self._key = _require_key(cfg, "TTS")
        self._model = cfg["model"]
        self._voice = cfg["voice"]
        self._language = base_language(cfg.get("language") or "") or "en"
        self._speed = float(cfg.get("speed") or 1.0)
        self._preferred = ""
        self._ws = None
        self._reader = None
        self._queues: dict[str, object] = {}
        # Contexts a reply continues across sentences: there a sentence's audio ends at its flush, not at "done".
        self._reply_contexts: set[str] = set()

    async def connect(self, language: str = "") -> None:
        import asyncio

        if self._ws is not None:
            return
        self._ws = await _ws_connect(
            "wss://api.cartesia.ai/tts/websocket?cartesia_version=2025-04-16",
            {"X-API-Key": self._key, "Cartesia-Version": "2025-04-16"},
        )
        self._reader = asyncio.create_task(self._read())

    def language_for(self, text: str) -> str:
        """Hindi, Marathi or English per sentence, for an agent whose voice is set to one of them, so a Marathi
        reply isn't read with Hindi pronunciation and number reading."""
        if self._language not in _CARTESIA_SWITCHABLE:
            return self._language
        detected = detect_language(text)
        if detected in (None, "en") and _DEVANAGARI_CHAR.search(text):
            fallback = self._preferred if self._preferred != "en" else self._language
            return fallback if fallback != "en" else "hi"
        return detected or self._preferred or self._language

    def prefer(self, code: str) -> None:
        """The language the caller is speaking now, used for sentences too short to tell."""
        code = base_language(code)
        if self._language in _CARTESIA_SWITCHABLE and code in _CARTESIA_SWITCHABLE:
            self._preferred = code

    def open_reply(self) -> CartesiaReply:
        return CartesiaReply()

    async def close_reply(self, reply: CartesiaReply) -> None:
        if reply.context and self._ws is not None:
            with contextlib.suppress(Exception):
                await self._ws.send(json.dumps(self._packet(reply.context, "", reply.language, more=False)))
        self._reply_contexts.discard(reply.context)
        reply.context = ""

    def _packet(self, ctx: str, text: str, language: str, *, more: bool) -> dict:
        packet = {
            "model_id": self._model,
            "transcript": text,
            "voice": {"mode": "id", "id": self._voice},
            "language": language,
            "output_format": {"container": "raw", "encoding": "pcm_s16le", "sample_rate": RATE},
            "context_id": ctx,
            "continue": more,
        }
        if self._speed != 1.0 and self._model.startswith("sonic-3"):
            packet["generation_config"] = {"speed": self._speed}
        return packet

    async def _read(self) -> None:
        import asyncio

        assert self._ws is not None
        try:
            async for raw in self._ws:
                if isinstance(raw, bytes):
                    continue
                data = json.loads(raw)
                ctx = data.get("context_id")
                queue = self._queues.get(ctx)
                if queue is None:
                    continue
                if data.get("error"):
                    await queue.put(SpeechError(str(data.get("error"))))
                    continue
                if data.get("data"):
                    await queue.put(base64.b64decode(data["data"]))
                if data.get("done"):
                    await queue.put(_CONTEXT_DONE)
                elif data.get("flush_done") and ctx in self._reply_contexts:
                    await queue.put(None)
        except Exception:
            logger.warning("cartesia socket closed", exc_info=True)
            for queue in self._queues.values():
                await queue.put(None)

    async def synthesize(self, text: str, reply: CartesiaReply | None = None) -> AsyncIterator[bytes]:
        import asyncio

        text = names_for_tts(text)
        if self._ws is None:
            await self.connect()
        assert self._ws is not None
        language = self.language_for(text)
        for attempt in range(2):
            if reply is None:
                ctx = uuid.uuid4().hex
                packets = [self._packet(ctx, text, language, more=False)]
            else:
                stale = time.monotonic() - reply.last_audio_at > _CARTESIA_CONTINUE_S
                if reply.context and (reply.language != language or stale or attempt):
                    await self.close_reply(reply)
                if not reply.context:
                    reply.context, reply.language, reply.sentences = uuid.uuid4().hex, language, 0
                    self._reply_contexts.add(reply.context)
                ctx = reply.context
                # Joined, the pieces must read as one transcript, so every sentence after the first keeps its space.
                spoken = f" {text}" if reply.sentences else text
                reply.sentences += 1
                packets = [self._packet(ctx, spoken, language, more=True),
                           {**self._packet(ctx, "", language, more=True), "flush": True}]
            queue: asyncio.Queue = asyncio.Queue()
            self._queues[ctx] = queue
            for packet in packets:
                await self._ws.send(json.dumps(packet))
            heard = {"audio": False, "expired": False}

            async def _chunks(queue=queue, heard=heard):
                while True:
                    item = await asyncio.wait_for(queue.get(), timeout=20)
                    if isinstance(item, Exception):
                        raise item
                    if item is _CONTEXT_DONE and reply is not None and not heard["audio"]:
                        heard["expired"] = True  # the context lapsed before this sentence reached it
                        break
                    if item is None or item is _CONTEXT_DONE:
                        break
                    heard["audio"] = True
                    yield item

            try:
                async for frame in _paced(_chunks(), RATE):
                    yield frame
            finally:
                if self._queues.get(ctx) is queue:
                    self._queues.pop(ctx, None)
                if reply is not None:
                    reply.last_audio_at = time.monotonic()
            if not heard["expired"]:
                return
            logger.info("cartesia context ended before a sentence; reading it on a new one")

    async def close(self) -> None:
        if self._ws is not None:
            await self._ws.close()
        if self._reader:
            self._reader.cancel()


class DeepgramTTS(TTS):
    def __init__(self, cfg: dict, behavior: dict) -> None:
        self._key = _require_key(cfg, "TTS")
        self._model = cfg["voice"]

    async def connect(self) -> None:
        await _warm_connection("https://api.deepgram.com/v1/speak")

    async def synthesize(self, text: str) -> AsyncIterator[bytes]:
        text = names_for_tts(text)
        # REST defaults to a WAV container. Those header bytes played as PCM click at the start of every line.
        url = (
            f"https://api.deepgram.com/v1/speak?model={self._model}"
            f"&encoding=linear16&container=none&sample_rate={RATE}"
        )

        async def _chunks():
            async with contextlib.nullcontext(_http_client()) as client:
                async with client.stream(
                    "POST", url, json={"text": text}, headers={"Authorization": f"Token {self._key}"}
                ) as resp:
                    if resp.status_code >= 400:
                        detail = (await resp.aread()).decode()[:300]
                        raise SpeechError(f"Deepgram TTS HTTP {resp.status_code}: {detail}")
                    async for chunk in _pcm_chunks(resp.aiter_bytes()):
                        yield chunk

        async for frame in _paced(_chunks(), RATE):
            yield frame


# Saanvi and Sahil are the only voices that accept excited / sad / whisper.
_VARTALAAP_EXPRESSIVE = {"saanvi", "sahil"}
_VARTALAAP_STYLE = {"energetic": "excited"}


class _VartalaapBusy(SpeechError):
    def __init__(self, retry_after: float) -> None:
        super().__init__("Vartalaap TTS is busy")
        self.retry_after = retry_after


class _VartalaapSession:
    def __init__(self, ws) -> None:
        self.ws = ws
        self.reader: asyncio.Task | None = None
        self.queue: asyncio.Queue | None = None
        self.dead = False


class VartalaapTTS(TTS):
    """Streaming PCM over one WebSocket per utterance, reused between sentences.

    A second synthesize() that starts while one is in flight (greeting plus filler
    pre-roll) opens its own socket. Closing the socket is how barge-in stops synthesis.
    """

    _URL = "wss://api.vartalaap.si/v1/tts/stream"
    _RATE = 24000

    def __init__(self, cfg: dict, behavior: dict) -> None:
        self._key = _require_key(cfg, "TTS")
        self._model = cfg.get("model") or "hinglish"
        self._voice = cfg.get("voice") or ("kiara" if self._model == "en-us" else "saanvi")
        self._speed = min(2.0, max(0.5, float(cfg.get("speed") or 1.0)))
        self._profile = cfg.get("profile") or "default"
        style = _VARTALAAP_STYLE.get(behavior.get("speaking_style", ""))
        self._style = style if self._voice in _VARTALAAP_EXPRESSIVE else ""
        self._pool: _VartalaapSession | None = None
        self._pool_lock = asyncio.Lock()

    async def connect(self) -> None:
        async with self._pool_lock:
            if self._pool is None or self._pool.dead:
                self._pool = await self._open_session()

    async def _open_session(self) -> _VartalaapSession:
        ws = await _ws_connect(self._URL, {"x-api-key": self._key})
        session = _VartalaapSession(ws)
        session.reader = asyncio.create_task(self._read(session))
        return session

    async def _read(self, session: _VartalaapSession) -> None:
        assert session.ws is not None
        try:
            async for raw in session.ws:
                queue = session.queue
                if queue is None:
                    continue
                if isinstance(raw, bytes):
                    await queue.put(raw)
                    continue
                try:
                    data = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                kind = data.get("type")
                if kind == "error":
                    status = data.get("status")
                    message = data.get("error") or "request failed"
                    if status == 503:
                        await queue.put(_VartalaapBusy(float(data.get("retry_after") or 1)))
                    else:
                        await queue.put(SpeechError(f"Vartalaap TTS: {message}"))
                elif kind == "end":
                    await queue.put(None)
        except websockets.exceptions.ConnectionClosed:
            initiated = session.dead
            session.dead = True
            if not initiated:
                logger.warning("vartalaap socket closed")
            if session.queue is not None:
                await session.queue.put(None)
        except Exception:
            logger.warning("vartalaap socket closed", exc_info=True)
            session.dead = True
            if session.queue is not None:
                await session.queue.put(None)

    async def _take(self) -> _VartalaapSession:
        async with self._pool_lock:
            session = self._pool
            self._pool = None
        if session is not None and session.dead:
            await self._close_session(session)
            session = None
        if session is None:
            session = await self._open_session()
        return session

    async def _give(self, session: _VartalaapSession) -> None:
        if session.dead or session.ws is None:
            await self._close_session(session)
            return
        async with self._pool_lock:
            if self._pool is None:
                self._pool = session
                return
        await self._close_session(session)

    async def _close_session(self, session: _VartalaapSession) -> None:
        session.dead = True
        session.queue = None
        ws = session.ws
        session.ws = None
        if ws is not None:
            with contextlib.suppress(Exception):
                await ws.close()
        if session.reader is not None:
            session.reader.cancel()
            session.reader = None

    async def _utterance(self, session: _VartalaapSession, packet: dict) -> AsyncIterator[bytes]:
        session.queue = asyncio.Queue()
        assert session.ws is not None
        await session.ws.send(json.dumps(packet))

        async def _chunks() -> AsyncIterator[bytes]:
            while True:
                try:
                    item = await asyncio.wait_for(session.queue.get(), timeout=45)
                except asyncio.TimeoutError as exc:
                    raise SpeechError("Vartalaap TTS timed out") from exc
                if isinstance(item, Exception):
                    raise item
                if item is None:
                    if session.dead:
                        raise SpeechError("Vartalaap TTS connection closed")
                    return
                yield item

        async for frame in _paced(_chunks(), self._RATE):
            yield frame

    async def synthesize(self, text: str) -> AsyncIterator[bytes]:
        text = names_for_tts((text or "").strip())
        if not text:
            return
        packet = {
            "text": text,
            "voice": self._voice,
            "format": "pcm16",
            "request_id": uuid.uuid4().hex,
            "profile": self._profile if self._profile in ("default", "telephony") else "default",
            "speed": round(self._speed, 2),
        }
        if self._style:
            packet["style"] = self._style
        session = await self._take()
        reuse = True
        try:
            for attempt in range(2):
                started = False
                try:
                    async for frame in self._utterance(session, packet):
                        started = True
                        yield frame
                    return
                except _VartalaapBusy as busy:
                    if started or attempt == 1:
                        raise SpeechError("Vartalaap TTS is busy") from busy
                    await asyncio.sleep(min(busy.retry_after, 5))
        except BaseException:
            reuse = False
            await self._close_session(session)
            raise
        finally:
            if reuse:
                session.queue = None
                await self._give(session)

    async def close(self) -> None:
        async with self._pool_lock:
            session = self._pool
            self._pool = None
        if session is not None:
            await self._close_session(session)


class OpenAITTS(TTS):
    def __init__(self, cfg: dict, behavior: dict) -> None:
        self._key = _require_key(cfg, "TTS")
        self._model = cfg["model"]
        self._voice = cfg["voice"]
        self._speed = float(cfg.get("speed") or 1.0)
        style = behavior.get("speaking_style", "warm")
        self._instructions = _OPENAI_TTS_STYLE.get(style, "") if self._model == "gpt-4o-mini-tts" else ""

    async def synthesize(self, text: str) -> AsyncIterator[bytes]:
        text = names_for_tts(text)
        body = {
            "model": self._model,
            "voice": self._voice,
            "input": text,
            "response_format": "pcm",
            "speed": self._speed,
        }
        if self._instructions:
            body["instructions"] = self._instructions
        async with contextlib.nullcontext(_http_client()) as client:
            async with client.stream(
                "POST",
                "https://api.openai.com/v1/audio/speech",
                json=body,
                headers={"Authorization": f"Bearer {self._key}"},
            ) as resp:
                if resp.status_code >= 400:
                    detail = (await resp.aread()).decode()[:300]
                    raise SpeechError(f"OpenAI TTS HTTP {resp.status_code}: {detail}")

                async def _chunks():
                    async for chunk in resp.aiter_bytes():
                        yield chunk

                async for frame in _paced(_chunks(), 24000):
                    yield frame


def open_tts(cfg: dict) -> TTS:
    section = cfg["tts"]
    provider = section["provider"]
    behavior = cfg.get("behavior") or {}
    if provider == "sarvam":
        tts: TTS = SarvamTTS(section, behavior)
    elif provider == "elevenlabs":
        tts = ElevenLabsTTS(section, behavior)
    elif provider == "cartesia":
        tts = CartesiaTTS(section, behavior)
    elif provider == "deepgram":
        tts = DeepgramTTS(section, behavior)
    elif provider == "openai":
        tts = OpenAITTS(section, behavior)
    elif provider == "vartalaap":
        tts = VartalaapTTS(section, behavior)
    else:
        raise SpeechError(f"Unsupported TTS provider: {provider}")
    return MeteredTTS(tts)


class ProviderLLM:
    """One of the built-in model providers as a session's `llm`: `ProviderLLM({"provider": "openai",
    "model": "gpt-4.1-mini", "api_key": "..."})`. Providers: openai, groq, sarvam (OpenAI-compatible) and gemini.
    Options: max_tokens (250), temperature (0.7), cache_key (OpenAI prompt cache), context_window."""

    def __init__(self, section: dict) -> None:
        self.cfg = {"llm": dict(section)}

    def stream(self, messages: list[dict], tools: list[dict] | None = None):
        return stream_llm(self.cfg, messages, tools=tools)

    async def warm(self, messages: list[dict], tools: list[dict] | None = None):
        return await warm_llm(self.cfg, messages, tools=tools)
