"""Discord-бот, который слушает голосовые и отвечает голосовыми.

uv run python bot.py
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import os
import tempfile
from pathlib import Path

import aiohttp
import discord
from dotenv import load_dotenv

from voice import Pipeline, VoiceNote, ensure_cuda_libs

load_dotenv()
if os.getenv("WHISPER_DEVICE", "cpu") == "cuda":
    ensure_cuda_libs()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
log = logging.getLogger("bot")

TOKEN = os.environ["DISCORD_TOKEN"]
CHANNEL_IDS = {int(x) for x in os.getenv("CHANNEL_IDS", "").replace(" ", "").split(",") if x}
API = "https://discord.com/api/v10"
VOICE_MESSAGE_FLAG = 1 << 13

intents = discord.Intents.default()
intents.message_content = True
client = discord.Client(intents=intents)
pipeline: Pipeline | None = None
gpu_lock = asyncio.Lock()  # модели на одной видеокарте, ходы идут по очереди


def should_answer(message: discord.Message) -> bool:
    if message.author.bot:
        return False
    if isinstance(message.channel, discord.DMChannel) or message.channel.id in CHANNEL_IDS:
        return True
    if client.user in message.mentions:
        return True
    ref = message.reference.resolved if message.reference else None
    return isinstance(ref, discord.Message) and ref.author == client.user


def voice_attachment(message: discord.Message) -> discord.Attachment | None:
    for a in message.attachments:
        if (a.content_type or "").startswith("audio/") or a.filename.endswith(
            (".ogg", ".mp3", ".wav", ".m4a")
        ):
            return a
    return None


async def send_voice_note(message: discord.Message, note: VoiceNote) -> None:
    """discord.py не умеет отправлять голосовые с волной, поэтому идём в API напрямую."""
    payload = {
        "flags": VOICE_MESSAGE_FLAG,
        "attachments": [
            {
                "id": "0",
                "filename": "voice-message.ogg",
                "duration_secs": round(note.duration, 2),
                "waveform": note.waveform,
            }
        ],
        "message_reference": {"message_id": str(message.id), "fail_if_not_exists": False},
    }
    form = aiohttp.FormData()
    form.add_field("payload_json", json.dumps(payload), content_type="application/json")
    form.add_field("files[0]", note.ogg, filename="voice-message.ogg", content_type="audio/ogg")
    async with (
        aiohttp.ClientSession() as session,
        session.post(
            f"{API}/channels/{message.channel.id}/messages",
            data=form,
            headers={"Authorization": f"Bot {TOKEN}"},
        ) as resp,
    ):
        if resp.status >= 300:
            body = await resp.text()
            log.warning("голосовое не ушло (%s): %s, шлю обычным файлом", resp.status, body[:300])
            await message.reply(file=discord.File(fp=io.BytesIO(note.ogg), filename="reply.ogg"))


@client.event
async def on_ready() -> None:
    log.info(
        "вошёл как %s, каналы для разговора: %s",
        client.user,
        CHANNEL_IDS or "только личка и упоминания",
    )


@client.event
async def on_message(message: discord.Message) -> None:
    if not should_answer(message):
        return
    if pipeline is None:  # модели грузятся в main() до входа в Discord
        raise RuntimeError("модели ещё не загружены")
    user = message.author

    if message.content.strip().lower() in {"!забудь", "!reset"}:
        pipeline.brain.forget(user.id)
        await message.reply("Всё, начинаем с чистого листа.")
        return

    async with message.channel.typing(), gpu_lock:
        attachment = voice_attachment(message)
        if attachment:
            with tempfile.NamedTemporaryFile(
                suffix=Path(attachment.filename).suffix or ".ogg"
            ) as f:
                await attachment.save(Path(f.name))
                heard = await asyncio.to_thread(pipeline.recognizer.transcribe, f.name)
            log.info("%s сказал: %s", user.display_name, heard)
            if not heard:
                await message.reply("Не расслышал, повтори, пожалуйста.")
                return
        else:
            me = client.user.display_name if client.user else ""
            heard = message.clean_content.replace(f"@{me}", "").strip()
            if not heard:
                return
            log.info("%s написал: %s", user.display_name, heard)

        try:
            text, note = await asyncio.to_thread(pipeline.answer, user.id, user.display_name, heard)
        except Exception:
            log.exception("контур упал")
            await message.reply("Что-то у меня в голове закоротило, попробуй ещё раз.")
            return

    log.info("ответ %s: %s", user.display_name, text)
    await send_voice_note(message, note)


async def main() -> None:
    global pipeline  # noqa: PLW0603 — модели грузятся один раз при запуске
    log.info("гружу модели…")
    pipeline = await asyncio.to_thread(Pipeline)
    await client.start(TOKEN)


if __name__ == "__main__":
    asyncio.run(main())
