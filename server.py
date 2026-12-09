"""Локальный HTTP-сервер голосового контура для бота в голосовом канале.

Бот на Node присылает фразу собеседника сырым PCM (s16le, 48 кГц, стерео),
сервер распознаёт её, получает ответ модели и возвращает озвученный ответ в OGG/Opus.

    uv run python server.py
"""

from __future__ import annotations

import asyncio
import logging
import os
from urllib.parse import quote

from aiohttp import web
from dotenv import load_dotenv

from voice import ensure_cuda_libs, Pipeline, spend_summary

load_dotenv()
if os.getenv("WHISPER_DEVICE", "cpu") == "cuda":
    ensure_cuda_libs()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
log = logging.getLogger("server")

pipeline: Pipeline | None = None
lock = asyncio.Lock()  # модели на одной машине, ходы идут по очереди


async def turn(request: web.Request) -> web.Response:
    assert pipeline is not None
    # история общая на голосовой канал; без channel_id разговор идёт один на один
    conversation_id = int(request.query.get("channel_id") or request.query.get("user_id", "0"))
    name = request.query.get("name", "собеседник")
    pcm = await request.read()
    if os.getenv("VOICE_DEBUG"):
        import numpy as np

        samples = np.frombuffer(pcm, dtype=np.int16)
        rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2))) if len(samples) else 0.0
        log.info("пришло %.2f с, громкость rms=%.0f, пик=%d", len(pcm) / 192000, rms, int(np.abs(samples).max(initial=0)))
        with open("out/last_turn.raw", "wb") as f:
            f.write(pcm)
    async with lock:
        heard = await asyncio.to_thread(pipeline.recognizer.transcribe_pcm, pcm)
        if len(heard) < 2:
            return web.Response(status=204)
        log.info("%s сказал: %s", name, heard)
        text, note = await asyncio.to_thread(pipeline.answer, conversation_id, name, heard)
    log.info("ответ %s: %s", name, text)
    return web.Response(
        body=note.ogg,
        content_type="audio/ogg",
        headers={"X-Heard": quote(heard), "X-Answer": quote(text)},
    )


async def forget(request: web.Request) -> web.Response:
    assert pipeline is not None
    pipeline.brain.forget(int(request.query.get("channel_id") or request.query.get("user_id", "0")))
    return web.Response(status=204)


async def spend(_request: web.Request) -> web.Response:
    return web.Response(text=spend_summary() + "\n")


def main() -> None:
    global pipeline
    log.info("гружу модели…")
    pipeline = Pipeline()
    app = web.Application(client_max_size=50 * 1024 * 1024)
    app.add_routes([web.post("/turn", turn), web.post("/forget", forget), web.get("/spend", spend)])
    port = int(os.getenv("VOICE_SERVER_PORT", "8765"))
    web.run_app(app, host="127.0.0.1", port=port)


if __name__ == "__main__":
    main()
