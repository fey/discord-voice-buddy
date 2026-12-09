# discord-voice-buddy

Discord-бот, который разговаривает голосовыми сообщениями. Ему отправляют голосовое или текст, и он отвечает голосовым.

Контур собран как в модуле 5 «Голосовой контур». Голосовое распознаёт faster-whisper, ответ пишет локальная модель в Ollama, озвучивает его Piper, а ffmpeg упаковывает звук в OGG/Opus, который Discord показывает как голосовое с волной.

## Что нужно на машине

- [uv](https://docs.astral.sh/uv/) и ffmpeg с libopus;
- Ollama с моделью: `ollama pull qwen3:4b-instruct`;
- голос Piper уже лежит в `models/`.

## Бот в Discord

1. Открой <https://discord.com/developers/applications> и нажми **New Application**, имя любое.
2. Во вкладке **Bot** нажми **Reset Token** и скопируй токен. Ниже на той же странице включи **Message Content Intent** и сохрани.
3. Во вкладке **OAuth2 → URL Generator** отметь scope `bot`, а в правах `View Channels`, `Send Messages`, `Send Voice Messages`, `Attach Files`, `Read Message History`.
4. Открой сгенерированную ссылку и добавь бота на сервер, где сидит друг.

В личке бот отвечает на всё. На сервере он отвечает на упоминание, на ответ на своё сообщение и на всё подряд в каналах из `CHANNEL_IDS`. ID канала копируется правой кнопкой по каналу, когда в настройках Discord включён режим разработчика.

## Запуск

```sh
cp .env.example .env   # вписать DISCORD_TOKEN
uv sync
ollama serve           # если Ollama ещё не запущена
uv run python bot.py
```

Бот работает, пока запущен процесс и включён компьютер.

Команда `!забудь` очищает память бота о собеседнике. Характер задаётся строкой `PERSONA` в `.env`.

## Проверка без Discord

```sh
uv run python voice.py путь/к/голосовому.ogg
```

Скрипт распознаёт файл, получает ответ модели и кладёт озвученный ответ в `out/reply.ogg`. Без аргумента он отвечает на заготовленную фразу.
