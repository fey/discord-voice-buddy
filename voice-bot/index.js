// Бот в голосовом канале. Слушает собеседников, отправляет каждую фразу
// в Python-контур (server.py) и проигрывает озвученный ответ.
//
//   npm start            (из каталога voice-bot, рядом должен работать server.py)
//
// Команды в текстовом чате сервера:
//   !зайди   бот заходит в твой голосовой канал
//   !выйди   бот выходит
//   !забудь  бот забывает разговор с тобой

import fs from 'node:fs';
import { Readable } from 'node:stream';
import { Client, GatewayIntentBits, Events } from 'discord.js';
import {
  joinVoiceChannel,
  getVoiceConnection,
  entersState,
  createAudioPlayer,
  createAudioResource,
  AudioPlayerStatus,
  VoiceConnectionStatus,
  EndBehaviorType,
  StreamType,
} from '@discordjs/voice';
import prism from 'prism-media';

const TOKEN = process.env.DISCORD_TOKEN;
const SERVER = `http://127.0.0.1:${process.env.VOICE_SERVER_PORT ?? 8765}`;
// сколько тишины считать концом фразы
const SILENCE_MS = Number(process.env.VOICE_SILENCE_MS ?? 600);
// фразы короче этого считаем шумом: кашель, щелчок, «м-м»
const MIN_SPEECH_MS = 400;
// фраза длиннее этого обрезается: открытый микрофон без паузы иначе держит очередь минутами
const MAX_SPEECH_MS = Number(process.env.VOICE_MAX_SPEECH_MS ?? 15_000);
const BYTES_PER_MS = (48000 * 2 * 2) / 1000; // s16le, 48 кГц, стерео
// живая речь в логах шла с громкостью 95-1300, тихий мусор 0-30
const MIN_RMS = Number(process.env.VOICE_MIN_RMS ?? 50);
// реагировать ли вслух на вход и выход собеседников
const GREET_JOIN = process.env.VOICE_GREET_JOIN !== '0';
const GREET_LEAVE = process.env.VOICE_GREET_LEAVE === '1';
// человек с плохой связью перезаходит по кругу: здороваемся с ним не чаще раза в минуту
const GREET_COOLDOWN_MS = 60_000;

function rms(pcm) {
  let sum = 0;
  let n = 0;
  for (let i = 0; i + 1 < pcm.length; i += 8) {
    const v = pcm.readInt16LE(i);
    sum += v * v;
    n += 1;
  }
  return n ? Math.sqrt(sum / n) : 0;
}

const client = new Client({
  intents: [
    GatewayIntentBits.Guilds,
    GatewayIntentBits.GuildVoiceStates,
    GatewayIntentBits.GuildMessages,
    GatewayIntentBits.MessageContent,
  ],
});

// на каждый сервер свой проигрыватель и своя очередь ходов
const sessions = new Map();

function log(...args) {
  console.log(new Date().toISOString().slice(11, 19), ...args);
}

async function askBrain(channelId, userId, name, pcm) {
  const url = `${SERVER}/turn?channel_id=${channelId}&user_id=${userId}&name=${encodeURIComponent(name)}`;
  const res = await fetch(url, { method: 'POST', body: pcm });
  if (res.status === 204) return null;
  if (!res.ok) throw new Error(`server.py ответил ${res.status}`);
  log(`${name}: ${decodeURIComponent(res.headers.get('x-heard') ?? '')}`);
  // ответ идёт потоком: первое предложение играет, пока модель дописывает остальные
  return Readable.fromWeb(res.body);
}

// вход или выход собеседника: модель отвечает на событие так же, как на реплику
async function askEvent(channelId, userId, name, kind) {
  const url = `${SERVER}/event?channel_id=${channelId}&user_id=${userId}&name=${encodeURIComponent(name)}&kind=${kind}`;
  const res = await fetch(url, { method: 'POST' });
  if (!res.ok) throw new Error(`server.py ответил ${res.status}`);
  return Readable.fromWeb(res.body);
}

async function play(session, ogg) {
  const resource = createAudioResource(ogg, { inputType: StreamType.OggOpus });
  session.player.play(resource);
  try {
    // первый звук ждёт ответа модели на первое предложение
    await entersState(session.player, AudioPlayerStatus.Playing, 15_000);
    // ответ короткий; если проигрыватель не закончил за 30 с, он завис (например, бота отключили)
    await entersState(session.player, AudioPlayerStatus.Idle, 30_000);
  } catch {
    log(`проигрывание зависло в состоянии ${session.player.state.status}, останавливаю`);
    session.player.stop(true);
  }
}

// бот занят, только пока реально звучит ответ; пауза из-за отключения от канала сюда не входит
function isSpeaking(player) {
  return [AudioPlayerStatus.Playing, AudioPlayerStatus.Buffering].includes(player.state.status);
}

// ходы идут строго по одному: бот не отвечает двоим сразу и не перебивает сам себя
function enqueue(session, task) {
  session.queue = session.queue.then(task).catch((e) => log('ход упал:', e.message));
}

function listen(session, guild, userId) {
  const { receiver } = session.connection;
  if (process.env.VOICE_DEBUG)
    log(`заговорил ${userId}, проигрыватель ${session.player.state.status}`);
  if (receiver.subscriptions.has(userId)) return;
  // пока бот говорит, он не слушает: иначе каждая реплика соседей прерывала бы ответ
  if (isSpeaking(session.player)) return;

  const opus = receiver.subscribe(userId, {
    end: { behavior: EndBehaviorType.AfterSilence, duration: SILENCE_MS },
  });
  const decoder = new prism.opus.Decoder({ rate: 48000, channels: 2, frameSize: 960 });
  const chunks = [];
  let packets = 0;
  const started = Date.now();
  opus.on('data', () => {
    packets += 1;
  });
  opus.on('end', () => {
    if (process.env.VOICE_DEBUG)
      log(`поток ${userId}: ${packets} пакетов за ${Date.now() - started} мс`);
  });
  let total = 0;
  let cut = false;
  decoder.on('data', (c) => {
    if (cut) return;
    chunks.push(c);
    total += c.length;
    if (total >= MAX_SPEECH_MS * BYTES_PER_MS) {
      cut = true;
      opus.unpipe(decoder);
      decoder.end();
      opus.destroy();
    }
  });
  decoder.on('error', () => {}); // битый пакет не повод ронять фразу
  opus.on('error', (e) => {
    log('приём оборвался:', e.message);
    if (e.message.includes('DecryptionFailed')) rejoin(session, guild);
  });
  opus.pipe(decoder);

  decoder.on('end', () => {
    const pcm = Buffer.concat(chunks);
    const level = rms(pcm);
    if (level < MIN_RMS) {
      // почти тишина: щелчок, дыхание или звук до получения ключа шифрования
      if (process.env.VOICE_DEBUG) log(`отбросил ${userId}: громкость ${level.toFixed(0)}`);
      return;
    }
    if (pcm.length < MIN_SPEECH_MS * BYTES_PER_MS) {
      if (process.env.VOICE_DEBUG)
        log(
          `отбросил ${userId}: ${(pcm.length / BYTES_PER_MS).toFixed(0)} мс звука после декодера`,
        );
      return;
    }
    const member = guild.members.cache.get(userId);
    const name = member?.displayName ?? 'собеседник';
    log(`услышал ${name}, ${(pcm.length / BYTES_PER_MS / 1000).toFixed(1)} с`);
    enqueue(session, async () => {
      // бот мог выйти из канала, пока фраза ждала очереди: тогда отвечать уже некому
      if (session.closed) return;
      const ogg = await askBrain(session.channelId, userId, name, pcm);
      if (ogg && session.closed) ogg.destroy();
      if (ogg && !session.closed) await play(session, ogg);
    });
  });
}

// каналы, где бот сидел, переживают перезапуск: при старте он возвращается туда сам
const CHANNELS_FILE = new URL('../out/voice-channels.json', import.meta.url);

function loadChannels() {
  try {
    return JSON.parse(fs.readFileSync(CHANNELS_FILE, 'utf8'));
  } catch {
    return {};
  }
}

function saveChannel(guildId, channelId) {
  const channels = loadChannels();
  if (channelId) channels[guildId] = channelId;
  else delete channels[guildId];
  fs.mkdirSync(new URL('.', CHANNELS_FILE), { recursive: true });
  fs.writeFileSync(CHANNELS_FILE, JSON.stringify(channels, null, 2));
}

let shuttingDown = false;

async function joinChannel(channel) {
  const connection = joinVoiceChannel({
    channelId: channel.id,
    guildId: channel.guild.id,
    adapterCreator: channel.guild.voiceAdapterCreator,
    selfDeaf: false,
    selfMute: false,
  });
  try {
    await entersState(connection, VoiceConnectionStatus.Ready, 20_000);
  } catch {
    connection.destroy();
    return null;
  }

  const player = createAudioPlayer();
  connection.subscribe(player);
  const session = { connection, player, channelId: channel.id, queue: Promise.resolve() };
  sessions.set(channel.guild.id, session);
  saveChannel(channel.guild.id, channel.id);
  connection.receiver.speaking.on('start', (userId) => listen(session, channel.guild, userId));
  connection.on(VoiceConnectionStatus.Destroyed, () => {
    if (session.closed) return; // библиотека присылает это событие дважды
    session.closed = true;
    sessions.delete(channel.guild.id);
    session.player.stop(true);
    // при остановке процесса канал остаётся в файле, чтобы после запуска вернуться в него
    if (!shuttingDown && !session.rejoining) saveChannel(channel.guild.id, null);
    log('вышел из голосового канала');
  });
  connection.on(VoiceConnectionStatus.Disconnected, async () => {
    // при переносе в другой канал соединение само переподключается за пару секунд
    try {
      await Promise.race([
        entersState(connection, VoiceConnectionStatus.Signalling, 5_000),
        entersState(connection, VoiceConnectionStatus.Connecting, 5_000),
      ]);
      log('переподключаюсь к каналу');
    } catch {
      log('меня отключили от канала');
      connection.destroy();
    }
  });

  log(`зашёл в «${channel.name}»`);
  return session;
}

// когда клиент собеседника и бот по-разному считают, включено ли шифрование DAVE, звук
// перестаёт доходить в обе стороны; лечится только новым соединением
const REJOIN_COOLDOWN_MS = 30_000;
const lastRejoin = new Map();

async function rejoin(session, guild) {
  if (session.rejoining || session.closed) return;
  // если шифрование ломается сразу после перезахода, не дёргаем канал по кругу
  if (Date.now() - (lastRejoin.get(guild.id) ?? 0) < REJOIN_COOLDOWN_MS) return;
  lastRejoin.set(guild.id, Date.now());
  session.rejoining = true;
  // бота могли перетащить в другой канал: берём тот, где он сейчас
  const channelId = session.connection.joinConfig.channelId ?? session.channelId;
  const channel = guild.channels.cache.get(channelId);
  log('шифрование с собеседником разъехалось, перезахожу в канал');
  session.connection.destroy();
  if (!channel || !(await joinChannel(channel))) {
    log('перезайти не получилось');
    saveChannel(guild.id, null);
  }
}

async function join(message) {
  const channel = message.member?.voice.channel;
  if (!channel) {
    await message.reply('Зайди в голосовой канал, и я подтянусь.');
    return;
  }
  const session = await joinChannel(channel);
  await message.reply(
    session ? `Я в «${channel.name}», говори.` : 'Не получилось подключиться к каналу.',
  );
}

async function rejoinSavedChannels(c) {
  for (const [guildId, channelId] of Object.entries(loadChannels())) {
    const channel = await c.channels.fetch(channelId).catch(() => null);
    const people = channel?.members?.filter((m) => !m.user.bot).size ?? 0;
    if (!channel?.isVoiceBased() || people === 0) {
      // канала нет или в нём никого: возвращаться некуда
      saveChannel(guildId, null);
      continue;
    }
    log(`возвращаюсь в «${channel.name}» после перезапуска`);
    await joinChannel(channel);
  }
}

// при остановке процесса бот выходит из каналов сам, иначе Discord ещё долго показывает его там
async function shutdown(signal) {
  if (shuttingDown) return;
  shuttingDown = true;
  log(`получил ${signal}, выхожу из каналов`);
  for (const { connection } of sessions.values()) connection.destroy();
  await client.destroy();
  process.exit(0);
}
process.on('SIGTERM', () => shutdown('SIGTERM'));
process.on('SIGINT', () => shutdown('SIGINT'));
process.on('SIGHUP', () => shutdown('SIGHUP'));

const lastGreet = new Map();

client.on(Events.VoiceStateUpdate, (oldState, newState) => {
  const member = newState.member ?? oldState.member;
  if (!member || member.user.bot || oldState.channelId === newState.channelId) return;
  const session = sessions.get(newState.guild.id);
  if (!session || session.closed || session.rejoining) return;
  // бота могли перетащить в другой канал: сравниваем с тем, где он сейчас
  const botChannelId = session.connection.joinConfig.channelId ?? session.channelId;
  let kind = null;
  if (newState.channelId === botChannelId && GREET_JOIN) kind = 'join';
  else if (oldState.channelId === botChannelId && GREET_LEAVE) {
    // прощаться в пустом канале не с кем
    const left = oldState.channel?.members.filter((m) => !m.user.bot).size ?? 0;
    if (left > 0) kind = 'leave';
  }
  if (!kind) return;
  const key = `${member.id}:${kind}`;
  if (Date.now() - (lastGreet.get(key) ?? 0) < GREET_COOLDOWN_MS) return;
  lastGreet.set(key, Date.now());
  const name = member.displayName;
  log(`${name} ${kind === 'join' ? 'зашёл в канал' : 'вышел из канала'}`);
  enqueue(session, async () => {
    if (session.closed) return;
    const ogg = await askEvent(session.channelId, member.id, name, kind);
    if (session.closed) ogg.destroy();
    else await play(session, ogg);
  });
});

client.on(Events.MessageCreate, async (message) => {
  if (message.author.bot || !message.guild) return;
  const text = message.content.trim();
  const command = text.toLowerCase();
  if (/^!(характер|persona)(\s|$)/i.test(text)) {
    // характер общий на голосовой канал бота; без канала берём текстовый, чтобы команда тоже работала
    const target = sessions.get(message.guild.id)?.channelId ?? message.channel.id;
    const value = text.replace(/^!\S+\s*/, '');
    const res = await fetch(`${SERVER}/persona?channel_id=${target}`, {
      method: value ? 'POST' : 'GET',
      body: value || undefined,
    });
    await message.reply(await res.text());
    return;
  }
  if (command === '!зайди' || command === '!join') {
    await join(message);
  } else if (command === '!выйди' || command === '!leave') {
    getVoiceConnection(message.guild.id)?.destroy();
    await message.reply('Пока!');
  } else if (command === '!расход' || command === '!spend') {
    const res = await fetch(`${SERVER}/spend`);
    await message.reply(await res.text());
  } else if (command === '!забудь' || command === '!reset') {
    // история общая на канал, поэтому !забудь очищает её для всех
    const channelId = sessions.get(message.guild.id)?.channelId;
    const target = channelId ? `channel_id=${channelId}` : `user_id=${message.author.id}`;
    await fetch(`${SERVER}/forget?${target}`, { method: 'POST' });
    await message.reply('Всё, начинаем с чистого листа.');
  }
});

client.once(Events.ClientReady, async (c) => {
  log(`вошёл как ${c.user.tag}, жду !зайди`);
  await rejoinSavedChannels(c);
});
client.login(TOKEN);
