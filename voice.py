"""Голосовой контур: распознавание (faster-whisper) -> LLM (Ollama) -> синтез (Piper) -> OGG/Opus.

Модуль не знает про Discord, поэтому его можно гонять из консоли:

    uv run python voice.py путь/к/голосовому.ogg
"""

from __future__ import annotations

import base64
import logging
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import requests
from num2words import num2words

log = logging.getLogger("voice")


def ensure_cuda_libs() -> None:
    """Whisper на видеокарте ищет libcublas и cuDNN через LD_LIBRARY_PATH.

    Библиотеки стоят колёсами nvidia-* в окружении, а загрузчик читает переменную
    только при старте процесса, поэтому процесс перезапускает сам себя с нужным путём.
    """
    import nvidia.cublas
    import nvidia.cudnn

    libs = [str(Path(next(iter(m.__path__))) / "lib") for m in (nvidia.cublas, nvidia.cudnn)]
    current = os.environ.get("LD_LIBRARY_PATH", "")
    if all(lib in current.split(":") for lib in libs):
        return
    os.environ["LD_LIBRARY_PATH"] = ":".join([*libs, current] if current else libs)
    os.execv(sys.executable, [sys.executable, *sys.argv])


# --- распознавание ---------------------------------------------------------


class Recognizer:
    def __init__(self, model: str, device: str):
        from faster_whisper import WhisperModel

        try:
            self.model = WhisperModel(model, device=device, compute_type="int8_float16" if device == "cuda" else "int8")
            # прогрев: на CUDA ошибка библиотек вылезает только при первом вызове
            list(self.model.transcribe(np.zeros(16000, dtype=np.float32), language="ru")[0])
            log.info("Whisper %s на %s", model, device)
        except Exception as e:  # noqa: BLE001
            if device == "cpu":
                raise
            log.warning("Whisper на %s не поднялся (%s), переключаюсь на cpu", device, e)
            self.model = WhisperModel(model, device="cpu", compute_type="int8")

    def transcribe(self, path: str | Path) -> str:
        return self._transcribe(["-i", str(path)])

    def transcribe_pcm(self, pcm: bytes, rate: int = 48000, channels: int = 2) -> str:
        """Сырой s16le, как его отдаёт голосовой канал Discord после декодирования Opus."""
        return self._transcribe(["-f", "s16le", "-ar", str(rate), "-ac", str(channels), "-i", "pipe:0"], pcm)

    def _transcribe(self, input_args: list[str], stdin: bytes | None = None) -> str:
        # декодируем ffmpeg'ом в 16 кГц моно: встроенный в faster-whisper PyAV капризен к версиям
        raw = subprocess.run(
            ["ffmpeg", "-loglevel", "error", *input_args, "-f", "f32le", "-ac", "1", "-ar", "16000", "pipe:1"],
            input=stdin,
            capture_output=True,
            check=True,
        ).stdout
        audio = np.frombuffer(raw, dtype=np.float32)
        segments, _info = self.model.transcribe(
            audio,
            language="ru",
            vad_filter=True,
            # звук из Discord после шумоподавления тихий, порог 0.5 выкидывал целые фразы
            vad_parameters={"threshold": 0.35},
            condition_on_previous_text=False,
        )
        kept = []
        for seg in segments:
            text = seg.text.strip()
            # на шуме Whisper выдаёт строки из субтитров, на которых учился
            if not text or _is_hallucination(text):
                log.info("отброшено как галлюцинация: %s", text)
                continue
            # сама модель считает, что речи тут нет, и не уверена в словах
            if seg.no_speech_prob > 0.6 and seg.avg_logprob < -0.8:
                log.info("отброшено как шум (no_speech %.2f): %s", seg.no_speech_prob, text)
                continue
            kept.append(text)
        return " ".join(kept).strip()


_HALLUCINATIONS = (
    "продолжение следует",
    "субтитры",
    "спасибо за просмотр",
    "подписывайтесь на канал",
    "редактор субтитров",
    "корректор",
    "dimatorzok",
)


def _is_hallucination(text: str) -> bool:
    low = text.lower()
    return any(h in low for h in _HALLUCINATIONS)


# --- модель ----------------------------------------------------------------


@dataclass
class Brain:
    url: str
    model: str
    persona: str
    history_messages: int = 30
    histories: dict[int, list[dict]] = field(default_factory=dict)

    # Дописывается к характеру: история общая на канал, и модель должна понимать, кто говорит
    GROUP_NOTE = (
        " В канале несколько людей, их реплики приходят в виде «имя: текст»."
        " Отвечай тому, кто говорил последним, обращайся по имени, когда это к месту."
        " Свой ответ не начинай с имени или подписи."
    )

    def reply(self, conversation_id: int, user_name: str, text: str) -> str:
        """conversation_id это голосовой канал (общая история) или собеседник в личке."""
        history = self.histories.setdefault(conversation_id, [])
        history.append({"role": "user", "content": f"{user_name}: {text}"})
        del history[: -self.history_messages]
        # обрезка могла оставить первым ответ бота, а диалог для модели начинается с реплики человека
        while history and history[0]["role"] != "user":
            history.pop(0)
        answer = self._ask_claude(history) if self.model.startswith("claude-") else self._ask_ollama(history)
        answer = re.sub(r"^\s*(бот|ассистент|assistant)\s*:\s*", "", answer, flags=re.I)
        history.append({"role": "assistant", "content": answer})
        return answer

    def _ask_claude(self, history: list[dict]) -> str:
        """Claude через OpenCode Console: тот же Messages API, что у Anthropic, другой адрес и ключ."""
        import anthropic

        if not hasattr(self, "_claude"):
            self._claude = anthropic.Anthropic(
                api_key=os.environ["OPENCODE_API_KEY"],
                base_url=os.getenv("CLAUDE_BASE_URL", "https://opencode.ai/inference/anthropic"),
            )
        response = self._claude.messages.create(
            model=self.model,
            max_tokens=300,
            # размышления добавляют секунды к каждому ответу, а для болтовни они не нужны
            thinking={"type": "disabled"},
            system=self.persona + self.GROUP_NOTE,
            messages=history,
        )
        _record_spend(self.model, response.usage)
        if response.stop_reason == "refusal":
            return "Об этом я, пожалуй, промолчу."
        return "".join(b.text for b in response.content if b.type == "text").strip()

    def _ask_ollama(self, history: list[dict]) -> str:
        resp = requests.post(
            f"{self.url}/api/chat",
            json={
                "model": self.model,
                "messages": [{"role": "system", "content": self.persona + self.GROUP_NOTE}, *history],
                "stream": False,
                # Ollama выгружает модель после 5 минут простоя, и первый ответ после паузы ждал загрузку
                "keep_alive": -1,
                "think": False,
                "options": {"temperature": 0.8, "num_predict": 120},
            },
            timeout=120,
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"].strip()

    def forget(self, user_id: int) -> None:
        self.histories.pop(user_id, None)


# Цена за миллион токенов (вход, выход) у OpenCode Console, совпадает с ценой Anthropic.
# У Haiku 5.5 она действует для запросов до 100K токенов, реплики бота намного короче.
PRICES = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-5": (2.00, 10.00), "claude-opus-5-5": (4.00, 20.00)}
SPEND_LOG = Path("out/spend.jsonl")


def _record_spend(model: str, usage) -> None:
    """Пишет токены и цену каждого ответа в out/spend.jsonl, итог считает spend_summary()."""
    import json
    from datetime import datetime

    price_in, price_out = PRICES.get(model, (0.0, 0.0))
    cost = (usage.input_tokens * price_in + usage.output_tokens * price_out) / 1_000_000
    SPEND_LOG.parent.mkdir(exist_ok=True)
    with SPEND_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps({
            "time": datetime.now().isoformat(timespec="seconds"), "model": model,
            "input": usage.input_tokens, "output": usage.output_tokens, "usd": round(cost, 8),
        }) + "\n")
    log.info("стоимость ответа $%.6f (%d вход, %d выход)", cost, usage.input_tokens, usage.output_tokens)


def spend_summary() -> str:
    import json
    from collections import defaultdict
    from datetime import date

    if not SPEND_LOG.exists():
        return "Ответов через платную модель ещё не было."
    rows = [json.loads(line) for line in SPEND_LOG.read_text(encoding="utf-8").splitlines() if line]
    by_day: dict[str, list[float]] = defaultdict(lambda: [0, 0.0])
    for r in rows:
        day = by_day[r["time"][:10]]
        day[0] += 1
        day[1] += r["usd"]
    lines = [f"{d}: {n} ответов, ${usd:.6f}" for d, (n, usd) in sorted(by_day.items())]
    total = sum(r["usd"] for r in rows)
    today = by_day.get(date.today().isoformat(), [0, 0.0])
    lines.append(f"Сегодня ${today[1]:.6f}, всего ${total:.6f} за {len(rows)} ответов")
    return "\n".join(lines)


# --- подготовка текста к синтезу ------------------------------------------

_EMOJI = re.compile("[\U0001f000-\U0001faff☀-➿️]")


def normalize(text: str) -> str:
    """Piper не читает цифры и разметку, поэтому превращаем их в слова и убираем."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = _EMOJI.sub("", text)
    text = re.sub(r"[*_#`>~|]", "", text)
    text = re.sub(r"(\d+)\s*%", lambda m: num2words(int(m.group(1)), lang="ru") + " процентов", text)
    text = text.replace("+", " плюс ").replace("=", " равно ").replace("—", ",")
    text = re.sub(r"\d+", lambda m: num2words(int(m.group(0)), lang="ru"), text)
    text = re.sub(r"\s+", " ", text)
    return re.sub(r"\s+([,.!?])", r"\1", text).strip()


# --- синтез ----------------------------------------------------------------


class Speaker:
    def __init__(self, voice_path: str):
        from piper import PiperVoice

        self.voice = PiperVoice.load(voice_path)
        self.sample_rate = self.voice.config.sample_rate

    def synth(self, text: str) -> np.ndarray:
        chunks = list(self.voice.synthesize(text))
        if not chunks:
            return np.zeros(0, dtype=np.int16)
        return np.concatenate([np.frombuffer(c.audio_int16_bytes, dtype=np.int16) for c in chunks])


class SileroSpeaker:
    """Silero TTS v4: голоса aidar, baya, kseniya, xenia, eugene. На процессоре фраза за ~0,1 с."""

    URL = "https://models.silero.ai/models/tts/ru/v4_ru.pt"

    def __init__(self, speaker: str):
        import torch

        torch.set_num_threads(int(os.getenv("SILERO_THREADS", "4")))
        path = Path.home() / ".cache/silero/v4_ru.pt"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.hub.download_url_to_file(self.URL, str(path))
        self.model = torch.package.PackageImporter(str(path)).load_pickle("tts_models", "model")
        self.speaker = speaker
        self.sample_rate = 48000
        # TorchScript оптимизирует граф на первых вызовах: первая фраза идёт секунду, дальше 0,05 с
        for _ in range(2):
            self.synth("Привет! Как прошёл твой день, что нового?")

    def synth(self, text: str) -> np.ndarray:
        # Silero не читает латиницу и падает на строке без русских букв
        text = re.sub(r"[A-Za-z]+", "", text).strip()
        if not re.search("[А-Яа-яЁё]", text):
            return np.zeros(0, dtype=np.int16)
        audio = self.model.apply_tts(
            text=text, speaker=self.speaker, sample_rate=self.sample_rate, put_accent=True, put_yo=True
        )
        return (audio.numpy() * 32767).astype(np.int16)


def make_speaker() -> Speaker | SileroSpeaker:
    if os.getenv("TTS_ENGINE", "piper") == "silero":
        return SileroSpeaker(os.getenv("SILERO_SPEAKER", "baya"))
    return Speaker(os.getenv("PIPER_VOICE", "models/ru_RU-denis-medium.onnx"))


# --- упаковка в голосовое сообщение Discord --------------------------------


@dataclass
class VoiceNote:
    ogg: bytes
    duration: float
    waveform: str  # base64, до 256 значений громкости 0..255


def to_voice_note(pcm: np.ndarray, sample_rate: int, speed: float = 1.0) -> VoiceNote:
    """Discord принимает голосовое как OGG/Opus с длительностью и формой волны.

    speed ускоряет речь фильтром atempo: темп растёт, высота голоса остаётся прежней.
    """
    tempo = ["-af", f"atempo={speed}"] if speed != 1.0 else []
    ogg = subprocess.run(
        [
            "ffmpeg", "-loglevel", "error",
            "-f", "s16le", "-ar", str(sample_rate), "-ac", "1", "-i", "pipe:0",
            *tempo,
            "-c:a", "libopus", "-b:a", "48k", "-ar", "48000", "-f", "ogg", "pipe:1",
        ],
        input=pcm.tobytes(),
        capture_output=True,
        check=True,
    ).stdout
    samples = np.abs(pcm.astype(np.float32))
    buckets = np.array_split(samples, min(256, max(1, len(samples))))
    peaks = np.array([b.max() if len(b) else 0 for b in buckets])
    peaks = (peaks / max(peaks.max(), 1) * 255).astype(np.uint8)
    return VoiceNote(ogg, len(pcm) / sample_rate / speed, base64.b64encode(peaks.tobytes()).decode())


# --- весь контур -----------------------------------------------------------


class Pipeline:
    def __init__(self) -> None:
        self.recognizer = Recognizer(os.getenv("WHISPER_MODEL", "small"), os.getenv("WHISPER_DEVICE", "cuda"))
        self.brain = Brain(
            url=os.getenv("OLLAMA_URL", "http://localhost:11434"),
            model=os.getenv("LLM_MODEL", "qwen3:4b-instruct"),
            persona=os.getenv("PERSONA", "Ты дружелюбный собеседник. Отвечай коротко по-русски."),
            history_messages=int(os.getenv("HISTORY_MESSAGES", "30")),
        )
        self.speaker = make_speaker()

    def answer(self, conversation_id: int, user_name: str, heard: str) -> tuple[str, VoiceNote]:
        t0 = time.perf_counter()
        text = self.brain.reply(conversation_id, user_name, heard)
        t1 = time.perf_counter()
        pcm = self.speaker.synth(normalize(text) or "Хм.")
        if len(pcm) == 0:
            pcm = self.speaker.synth("Хм.")
        note = to_voice_note(pcm, self.speaker.sample_rate, float(os.getenv("TTS_SPEED", "1.0")))
        t2 = time.perf_counter()
        log.info("LLM %.1f с, синтез %.1f с, ответ %.1f с аудио", t1 - t0, t2 - t1, note.duration)
        return text, note


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    pipe = Pipeline()
    if len(sys.argv) > 1:
        heard = pipe.recognizer.transcribe(sys.argv[1])
    else:
        heard = "Привет! Как дела, что расскажешь?"
    print(f"услышал: {heard}")
    text, note = pipe.answer(0, "Тест", heard)
    print(f"ответ:   {text}")
    out = Path("out/reply.ogg")
    out.parent.mkdir(exist_ok=True)
    out.write_bytes(note.ogg)
    print(f"аудио:   {out} ({note.duration:.1f} с)")
