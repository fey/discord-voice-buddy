"""Локальный HTTP-сервер голосового контура для бота в голосовом канале.

Бот на Node присылает фразу собеседника сырым PCM (s16le, 48 кГц, стерео),
сервер распознаёт её, получает ответ модели и возвращает озвученный ответ в OGG/Opus.

    uv run python server.py
"""

from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path
from urllib.parse import quote

from aiohttp import web
from dotenv import load_dotenv

from voice import Pipeline, ensure_cuda_libs, spend_summary

load_dotenv()
if os.getenv("WHISPER_DEVICE", "cpu") == "cuda":
    ensure_cuda_libs()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
log = logging.getLogger("server")

PIPELINE = web.AppKey("pipeline", Pipeline)
lock = asyncio.Lock()  # модели на одной машине, ходы идут по очереди


async def turn(request: web.Request) -> web.StreamResponse:
    pipeline = request.app[PIPELINE]
    # история общая на голосовой канал; без channel_id разговор идёт один на один
    conversation_id = int(request.query.get("channel_id") or request.query.get("user_id", "0"))
    name = request.query.get("name", "собеседник")
    pcm = await request.read()
    if os.getenv("VOICE_DEBUG"):
        import numpy as np

        samples = np.frombuffer(pcm, dtype=np.int16)
        rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2))) if len(samples) else 0.0
        log.info(
            "пришло %.2f с, громкость rms=%.0f, пик=%d",
            len(pcm) / 192000,
            rms,
            int(np.abs(samples).max(initial=0)),
        )
        Path("out/last_turn.raw").write_bytes(pcm)
    async with lock:
        heard = await asyncio.to_thread(pipeline.recognizer.transcribe_pcm, pcm)
        if len(heard) < 2:
            return web.Response(status=204)
        log.info("%s сказал: %s", name, heard)
        response = web.StreamResponse(
            headers={"Content-Type": "audio/ogg", "X-Heard": quote(heard)}
        )
        await response.prepare(request)
        await stream_turn(pipeline, response, conversation_id, name, heard)
    answer = pipeline.brain.histories.get(conversation_id, [{}])[-1].get("content", "")
    log.info("ответ %s: %s", name, answer)
    return response


async def stream_turn(
    pipeline: Pipeline,
    response: web.StreamResponse,
    conversation_id: int,
    name: str,
    heard: str,
) -> None:
    """Модель и синтез работают в потоке, ffmpeg на лету кодирует звук в Ogg/Opus.

    Страницы Ogg сразу уходят боту.
    """
    speed = float(os.getenv("TTS_SPEED", "1.0"))
    tempo = ["-af", f"atempo={speed}"] if speed != 1.0 else []
    ffmpeg = await asyncio.create_subprocess_exec(
        "ffmpeg",
        "-loglevel",
        "error",
        "-f",
        "s16le",
        "-ar",
        str(pipeline.speaker.sample_rate),
        "-ac",
        "1",
        "-i",
        "pipe:0",
        *tempo,
        "-c:a",
        "libopus",
        "-b:a",
        "48k",
        "-ar",
        "48000",
        # мелкие страницы Ogg и сброс после каждого пакета, иначе ffmpeg копит звук по секунде
        "-f",
        "ogg",
        "-page_duration",
        "20000",
        "-flush_packets",
        "1",
        "pipe:1",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
    )
    stdin, stdout = ffmpeg.stdin, ffmpeg.stdout
    if stdin is None or stdout is None:
        raise RuntimeError("ffmpeg запущен без каналов stdin/stdout")
    loop = asyncio.get_running_loop()
    chunks: asyncio.Queue[bytes | None] = asyncio.Queue()

    def produce() -> None:
        try:
            for pcm in pipeline.stream_answer(conversation_id, name, heard):
                loop.call_soon_threadsafe(chunks.put_nowait, pcm.tobytes())
        except Exception:
            log.exception("ответ оборвался")
        finally:
            loop.call_soon_threadsafe(chunks.put_nowait, None)

    async def feed() -> None:
        while (chunk := await chunks.get()) is not None:
            stdin.write(chunk)
            await stdin.drain()
        stdin.close()

    async def pump() -> None:
        while data := await stdout.read(4096):
            await response.write(data)

    await asyncio.gather(asyncio.to_thread(produce), feed(), pump())
    await ffmpeg.wait()
    await response.write_eof()


# что бот «слышит», когда кто-то заходит или выходит: модель отвечает на это как на реплику
EVENTS = {"join": "(зашёл в голосовой канал)", "leave": "(вышел из голосового канала)"}


async def event(request: web.Request) -> web.StreamResponse:
    """Событие в канале (вход или выход собеседника): модель реагирует на него вслух."""
    pipeline = request.app[PIPELINE]
    text = EVENTS.get(request.query.get("kind", ""))
    if text is None:
        return web.Response(status=400, text="kind должен быть join или leave\n")
    conversation_id = int(request.query.get("channel_id", "0"))
    name = request.query.get("name", "собеседник")
    async with lock:
        log.info("%s %s", name, text)
        response = web.StreamResponse(headers={"Content-Type": "audio/ogg"})
        await response.prepare(request)
        await stream_turn(pipeline, response, conversation_id, name, text)
    answer = pipeline.brain.histories.get(conversation_id, [{}])[-1].get("content", "")
    log.info("ответ %s: %s", name, answer)
    return response


async def forget(request: web.Request) -> web.Response:
    request.app[PIPELINE].brain.forget(
        int(request.query.get("channel_id") or request.query.get("user_id", "0"))
    )
    return web.Response(status=204)


async def persona(request: web.Request) -> web.Response:
    """GET показывает характер канала и список файлов, POST с текстом в теле переключает его."""
    personas = request.app[PIPELINE].brain.personas
    conversation_id = int(request.query.get("channel_id") or request.query.get("user_id", "0"))
    if request.method == "POST":
        value = (await request.text()).strip()
        if value:
            personas.choose(conversation_id, value)
    current = personas.current(conversation_id)
    shown = current if current in personas.names() else f"свой: «{current[:120]}»"
    return web.Response(
        text=f"Сейчас характер: {shown}\nЕсть файлы: {', '.join(personas.names())}\n"
    )


async def spend(_request: web.Request) -> web.Response:
    return web.Response(text=spend_summary() + "\n")


def main() -> None:
    log.info("гружу модели…")
    app = web.Application(client_max_size=50 * 1024 * 1024)
    app[PIPELINE] = Pipeline()
    app.add_routes(
        [
            web.post("/turn", turn),
            web.post("/event", event),
            web.post("/forget", forget),
            web.get("/spend", spend),
            web.get("/persona", persona),
            web.post("/persona", persona),
        ]
    )
    port = int(os.getenv("VOICE_SERVER_PORT", "8765"))
    web.run_app(app, host="127.0.0.1", port=port)


if __name__ == "__main__":
    main()
