"""Telegram bot entry point: aiogram polling + aiohttp healthcheck server.

Commands: /start, /help, /solve, /note, /or, /models, /id.
Any request can pick a model with a leading flag: ``/solve @deepseek ...``.
Private chats: any text / photo / voice / audio is processed automatically.
Groups: only explicit commands (also as photo/audio caption or as a reply).
Under every PDF there are buttons to re-run the same request with another model.
"""

from __future__ import annotations

import asyncio
import contextlib
import ctypes
import gc
import logging
import os
import re
import secrets
import sys
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from html import escape
from io import BytesIO
from typing import Awaitable, Callable

from aiogram import Bot, Dispatcher, F, Router
from aiogram.enums import ChatType, ParseMode
from aiogram.exceptions import TelegramBadRequest
from aiogram.filters import Command, CommandObject, CommandStart
from aiogram.types import (
    BufferedInputFile,
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
)
from aiogram.utils.chat_action import ChatActionSender
from aiohttp import ClientSession, ClientTimeout, web
from dotenv import load_dotenv

from access import AccessControl, AccessMiddleware, handle_bot_added, parse_ids
from figures import Figure, crop_figures, figures_prompt
from llm_service import (
    DEFAULT_FALLBACK_MODELS,
    DEFAULT_FIX_MODEL,
    DEFAULT_NOTE_MODEL,
    DEFAULT_OPENROUTER_MAX_TOKENS,
    DEFAULT_OWNER_ONLY_MODELS,
    DEFAULT_SOLVE_MODEL,
    DEFAULT_TIME_BUDGET_S,
    DEFAULT_USER_PROMPT,
    LLMError,
    LLMResult,
    LLMService,
    MediaPart,
    Mode,
    track_spend,
)
from model_registry import DEFAULT_MODELS, DEFAULT_PDF_PARSER, ModelRegistry, media_kind
from pdf_builder import build_pdf

logger = logging.getLogger("bot")

TELEGRAM_MSG_LIMIT = 4000
MAX_FILE_BYTES = 20 * 1024 * 1024  # Bot API getFile limit
RATE_LIMIT_SECONDS = 15
MAX_CONCURRENT_JOBS = 2
JOB_TTL_S = 3600          # how long "re-solve" buttons keep working
MAX_STORED_JOBS = 300
ALBUM_WAIT_S = 1.5        # quiet time after the last album part before processing
ALBUM_CACHE_TTL_S = 3600  # albums remembered for "/note" replies
MAX_ALBUM_ITEMS = 10      # Telegram's own album limit
MAX_TOTAL_BYTES = 18 * 1024 * 1024  # keep one LLM request under Gemini's ~20 MB inline limit
DEFAULT_ALBUM_MODEL = "flash"
DEFAULT_FIGURES_MODE = "note"  # cut drawings out of photos for: off | note | all
_ALBUM_COMMAND_RE = re.compile(r"^/(solve|note|or)(?:@(\w+))?(?:\s+(.*))?$", re.DOTALL | re.IGNORECASE)
SUPPORTED_DOC_MIME_PREFIXES = ("image/", "audio/")
SUPPORTED_DOC_MIME_EXACT = ("application/pdf",)
DEPRECATED_ENV = ("PRIMARY_GEMINI_MODEL", "GEMINI_FALLBACK_MODELS", "GEMINI_TIME_BUDGET_S", "OPENROUTER_FALLBACK_MODELS")

HELP_TEXT = (
    "<b>Бот по высшей математике</b> 📐\n\n"
    "Решаю задачи и делаю конспекты, отвечаю готовым PDF (LaTeX).\n\n"
    "<b>Команды</b>\n"
    "/solve &lt;задача&gt; — подробное решение\n"
    "/note &lt;тема&gt; — структурированный конспект\n"
    "/models — список моделей и цены\n"
    "/or &lt;запрос&gt; — только через OpenRouter, минуя Gemini API\n"
    "/id — показать ваш ID и ID группы\n"
    "/help — эта справка\n\n"
    "<b>Выбор модели</b>\n"
    "Добавьте <code>@модель</code> сразу после команды:\n"
    "<code>/solve @deepseek найти предел …</code>\n"
    "Под каждым PDF есть кнопки 🔁 — перерешать той же задачей другой моделью.\n\n"
    "<b>Вложения</b>\n"
    "• Фото/скрин задачи → решение\n"
    "• Голосовое или аудио лекции → конспект\n"
    "• Можно ответить командой на сообщение с фото/аудио\n\n"
    "В личке просто пришлите текст, фото или голосовое. "
    "В группах я реагирую только на команды.\n"
    f"Лимит: 1 запрос в {RATE_LIMIT_SECONDS} секунд."
)

_SOLVE_HINT_RE = re.compile(
    r"(реши|решить|решение|найд|вычисл|докаж|доказать|проинтегр|продиффер|упрост|"
    r"исследуй|определи|составь уравнение|сколько|чему равн|lim|\\int|\\frac|∫|"
    r"\d\s*[-+*/^=]\s*\d|[a-zA-Z]\s*\^\s*\d|\bdx\b|y'|y''|=)",
    re.IGNORECASE,
)
_NOTE_HINT_RE = re.compile(r"(конспект|объясни|расскажи|что такое|теори|лекци|определение)", re.IGNORECASE)


def detect_mode(text: str | None, has_image: bool = False, has_audio: bool = False) -> Mode:
    """Guess whether the user wants a solution or notes."""
    text = text or ""
    if _NOTE_HINT_RE.search(text):
        return Mode.NOTE
    if has_audio:
        return Mode.NOTE
    if has_image or _SOLVE_HINT_RE.search(text):
        return Mode.SOLVE
    return Mode.NOTE


def split_text(text: str, limit: int = TELEGRAM_MSG_LIMIT) -> list[str]:
    """Split text into Telegram-sized chunks, preferring newline boundaries."""
    chunks: list[str] = []
    while len(text) > limit:
        cut = text.rfind("\n", 0, limit)
        if cut < limit // 2:
            cut = limit
        chunks.append(text[:cut])
        text = text[cut:].lstrip("\n")
    if text:
        chunks.append(text)
    return chunks


try:  # glibc only (Linux / Docker); a no-op elsewhere
    _LIBC = ctypes.CDLL("libc.so.6") if sys.platform.startswith("linux") else None
except OSError:
    _LIBC = None


def release_memory() -> None:
    """Collect garbage and ask glibc to return freed heap pages to the OS (Render has 512 MB)."""
    gc.collect()
    if _LIBC is not None:
        try:
            _LIBC.malloc_trim(0)
        except Exception:  # noqa: BLE001
            pass


def _usd(value: float) -> str:
    return f"${value:.2f}" if value >= 1 else f"${value:.4f}" if value < 0.01 else f"${value:.3f}"


def format_request_cost(cost: float) -> str:
    """What this one request cost on OpenRouter (Gemini API calls are free and not counted)."""
    if cost <= 0:
        return "💳 Этот запрос: бесплатно"
    return f"💳 Этот запрос: {_usd(cost)} (OpenRouter)"


def format_limit(info: dict | None) -> str | None:
    """One caption line about the OpenRouter key's weekly budget."""
    if not info:
        return None
    limit, remaining, weekly = info.get("limit"), info.get("limit_remaining"), info.get("usage_weekly")
    if isinstance(limit, (int, float)) and isinstance(remaining, (int, float)):
        spent = f"потрачено {_usd(weekly)}, " if isinstance(weekly, (int, float)) else ""
        return f"📊 OpenRouter за неделю: {spent}осталось ${max(remaining, 0):.2f} из ${limit:.2f}"
    if isinstance(weekly, (int, float)):
        return f"📊 OpenRouter за неделю: потрачено {_usd(weekly)} (лимит не задан)"
    return None


def _env_list(name: str, default: list[str]) -> list[str]:
    raw = os.getenv(name)
    if raw is None:
        return list(default)
    return [x.strip().lower().lstrip("@") for x in raw.split(",") if x.strip()]


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #


@dataclass(slots=True)
class Settings:
    telegram_token: str
    gemini_api_key: str | None
    openrouter_api_key: str | None
    models: str
    solve_model: str
    note_model: str
    fix_model: str
    fallback_models: list[str]
    owner_only_models: list[str]
    album_model: str
    figures_mode: str
    pdf_parser: str
    time_budget_s: float
    openrouter_max_tokens: int
    port: int
    self_ping_url: str | None
    self_ping_interval: float
    allowed_user_ids: set[int]
    allowed_chat_ids: set[int]

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv()
        token = os.getenv("TELEGRAM_TOKEN", "").strip()
        if not token:
            raise RuntimeError("TELEGRAM_TOKEN is not set")
        return cls(
            telegram_token=token,
            gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip() or None,
            openrouter_api_key=os.getenv("OPENROUTER_API_KEY", "").strip() or None,
            models=os.getenv("MODELS", "").strip() or DEFAULT_MODELS,
            solve_model=(os.getenv("SOLVE_MODEL") or DEFAULT_SOLVE_MODEL).strip().lower().lstrip("@"),
            note_model=(os.getenv("NOTE_MODEL") or DEFAULT_NOTE_MODEL).strip().lower().lstrip("@"),
            fix_model=(os.getenv("FIX_MODEL") or DEFAULT_FIX_MODEL).strip().lower().lstrip("@"),
            fallback_models=_env_list("FALLBACK_MODELS", DEFAULT_FALLBACK_MODELS),
            owner_only_models=_env_list("OWNER_ONLY_MODELS", DEFAULT_OWNER_ONLY_MODELS),
            album_model=(os.getenv("ALBUM_MODEL") or DEFAULT_ALBUM_MODEL).strip().lower().lstrip("@"),
            figures_mode=(os.getenv("FIGURES") or DEFAULT_FIGURES_MODE).strip().lower(),
            pdf_parser=(os.getenv("PDF_PARSER") or DEFAULT_PDF_PARSER).strip().lower(),
            time_budget_s=float(os.getenv("LLM_TIME_BUDGET_S", str(DEFAULT_TIME_BUDGET_S))),
            openrouter_max_tokens=int(os.getenv("OPENROUTER_MAX_TOKENS", str(DEFAULT_OPENROUTER_MAX_TOKENS))),
            port=int(os.getenv("PORT", "10000")),
            # Render sets RENDER_EXTERNAL_URL automatically for web services.
            self_ping_url=(os.getenv("SELF_PING_URL") or os.getenv("RENDER_EXTERNAL_URL") or "").strip() or None,
            self_ping_interval=float(os.getenv("SELF_PING_INTERVAL", "600")),
            allowed_user_ids=parse_ids(os.getenv("ALLOWED_USER_IDS")),
            allowed_chat_ids=parse_ids(os.getenv("ALLOWED_CHAT_IDS")),
        )


# --------------------------------------------------------------------------- #
# Rate limiting, media, stored jobs
# --------------------------------------------------------------------------- #


@dataclass
class RateLimiter:
    interval: float = RATE_LIMIT_SECONDS
    _last: dict[int, float] = field(default_factory=dict)

    def check(self, user_id: int) -> float:
        """Return 0 if allowed (and record the hit), else seconds to wait."""
        now = time.monotonic()
        last = self._last.get(user_id)
        if last is not None and now - last < self.interval:
            return self.interval - (now - last)
        self._last[user_id] = now
        if len(self._last) > 10_000:  # prune stale entries
            self._last = {uid: ts for uid, ts in self._last.items() if now - ts < self.interval}
        return 0.0


@dataclass(slots=True)
class MediaRef:
    file_id: str
    mime_type: str
    size: int | None
    kind: str  # "image" | "audio" | "pdf"


def extract_media(message: Message | None) -> MediaRef | None:
    if message is None:
        return None
    if message.photo:
        p = message.photo[-1]
        return MediaRef(p.file_id, "image/jpeg", p.file_size, "image")
    if message.voice:
        v = message.voice
        return MediaRef(v.file_id, v.mime_type or "audio/ogg", v.file_size, "audio")
    if message.audio:
        a = message.audio
        return MediaRef(a.file_id, a.mime_type or "audio/mpeg", a.file_size, "audio")
    if message.document and message.document.mime_type:
        d = message.document
        mime = d.mime_type
        if mime.startswith(SUPPORTED_DOC_MIME_PREFIXES) or mime in SUPPORTED_DOC_MIME_EXACT:
            kind = "image" if mime.startswith("image/") else "audio" if mime.startswith("audio/") else "pdf"
            return MediaRef(d.file_id, mime, d.file_size, kind)
    return None


@dataclass(slots=True)
class Job:
    """Everything needed to run a request again with another model."""
    mode: Mode
    text: str
    media_refs: list[MediaRef]
    force_openrouter: bool
    kinds: set[str] = field(default_factory=set)  # precise kinds (text PDF vs scan) once downloaded
    created: float = field(default_factory=time.monotonic)


AlbumCallback = Callable[[list[Message]], Awaitable[None]]


class AlbumCollector:
    """Telegram delivers an album as separate messages sharing ``media_group_id``.

    Parts are buffered per (chat, album) until no new part arrives for ALBUM_WAIT_S,
    then handed to the callback as one list. Finished albums are remembered for an
    hour so that a command sent as a reply to any of their photos gets the whole album.
    """

    def __init__(self, wait_s: float = ALBUM_WAIT_S) -> None:
        self.wait_s = wait_s
        self._parts: dict[tuple[int, str], list[Message]] = {}
        self._timers: dict[tuple[int, str], asyncio.Task] = {}
        self._recent: OrderedDict[tuple[int, str], tuple[float, list[MediaRef]]] = OrderedDict()
        self._by_message: dict[tuple[int, int], tuple[int, str]] = {}

    def add(self, message: Message, on_complete: AlbumCallback) -> None:
        key = (message.chat.id, message.media_group_id or "")
        self._parts.setdefault(key, []).append(message)
        timer = self._timers.pop(key, None)
        if timer is not None:
            timer.cancel()
        self._timers[key] = asyncio.create_task(self._flush_later(key, on_complete))

    async def _flush_later(self, key: tuple[int, str], on_complete: AlbumCallback) -> None:
        try:
            await asyncio.sleep(self.wait_s)
        except asyncio.CancelledError:
            return
        self._timers.pop(key, None)
        parts = sorted(self._parts.pop(key, []), key=lambda m: m.message_id)
        refs = [ref for ref in (extract_media(m) for m in parts) if ref is not None]
        self._remember(key, parts, refs)
        try:
            await on_complete(parts)
        except Exception:  # noqa: BLE001 — a failing album must not kill the collector
            logger.exception("Album %s processing failed", key)

    def _remember(self, key: tuple[int, str], parts: list[Message], refs: list[MediaRef]) -> None:
        now = time.monotonic()
        while self._recent:
            old_key, (ts, _) = next(iter(self._recent.items()))
            if now - ts < ALBUM_CACHE_TTL_S and len(self._recent) < 500:
                break
            self._recent.pop(old_key)
            self._by_message = {k: v for k, v in self._by_message.items() if v != old_key}
        if refs:
            self._recent[key] = (now, refs)
            for m in parts:
                self._by_message[(m.chat.id, m.message_id)] = key

    def lookup(self, message: Message | None) -> list[MediaRef] | None:
        """All media of the album that ``message`` belongs to, if it was seen recently."""
        if message is None or not message.media_group_id:
            return None
        key = self._by_message.get((message.chat.id, message.message_id)) or (message.chat.id, message.media_group_id)
        entry = self._recent.get(key)
        if entry is None or time.monotonic() - entry[0] > ALBUM_CACHE_TTL_S:
            return None
        return list(entry[1])


class JobStore:
    """In-memory store for re-solve buttons (lost on restart, expires after JOB_TTL_S)."""

    def __init__(self) -> None:
        self._jobs: OrderedDict[str, Job] = OrderedDict()

    def put(self, job: Job) -> str:
        self._prune()
        job_id = secrets.token_hex(4)
        self._jobs[job_id] = job
        while len(self._jobs) > MAX_STORED_JOBS:
            self._jobs.popitem(last=False)
        return job_id

    def get(self, job_id: str) -> Job | None:
        self._prune()
        return self._jobs.get(job_id)

    def _prune(self) -> None:
        now = time.monotonic()
        while self._jobs:
            oldest_id, oldest = next(iter(self._jobs.items()))
            if now - oldest.created < JOB_TTL_S:
                break
            self._jobs.pop(oldest_id)


# --------------------------------------------------------------------------- #
# Core processing
# --------------------------------------------------------------------------- #


class TaskProcessor:
    def __init__(
        self, llm: LLMService, access: AccessControl, album_model: str = DEFAULT_ALBUM_MODEL,
        figures_mode: str = DEFAULT_FIGURES_MODE,
    ) -> None:
        self.llm = llm
        self.access = access
        self.album_model = album_model
        self.figures_mode = figures_mode if figures_mode in ("off", "note", "all") else DEFAULT_FIGURES_MODE
        self.semaphore = asyncio.Semaphore(MAX_CONCURRENT_JOBS)
        self.rate_limiter = RateLimiter()
        self.jobs = JobStore()
        self.albums = AlbumCollector()
        self.bot_username: str | None = None
        self.reads_all_group_messages = False  # privacy mode off → albums fully visible in groups

    def _wants_figures(self, mode: Mode) -> bool:
        return self.figures_mode == "all" or (self.figures_mode == "note" and mode is Mode.NOTE)

    def is_owner(self, user_id: int | None) -> bool:
        return not self.access.allowed_users or self.access.is_owner(user_id)

    async def handle(
        self,
        message: Message,
        bot: Bot,
        text: str | None,
        mode: Mode | None = None,
        force_openrouter: bool = False,
        media_override: list[MediaRef] | None = None,
        notice: str | None = None,
    ) -> None:
        alias, text, unknown = self.llm.registry.split_flag(text)
        if unknown:
            await message.reply(
                f"Неизвестная модель @{unknown}. Доступны: "
                + ", ".join(f"@{a}" for a in self.llm.registry.aliases) + "\nПодробнее — /models"
            )
            return

        # Media: the album itself, else the message, else the replied-to message (whole album if known).
        reply = message.reply_to_message
        own = extract_media(message)
        if media_override is not None:
            media_refs = media_override
        elif own is not None:
            media_refs = [own]
        else:
            media_refs = self.albums.lookup(reply) or ([r] if (r := extract_media(reply)) else [])
        if not text and reply is not None and own is None and media_override is None:
            text = (reply.text or reply.caption or "").strip()
            text = self.llm.registry.split_flag(text)[1]

        if not text and not media_refs:
            await message.reply(
                "Пришлите задачу текстом, фото или голосовым. Например:\n"
                "/solve найти предел lim (sin x)/x при x→0\n"
                "/solve @deepseek найти предел …"
            )
            return
        media_refs = media_refs[:MAX_ALBUM_ITEMS]
        if any(r.size and r.size > MAX_FILE_BYTES for r in media_refs):
            await message.reply("Файл больше 20 МБ — Telegram не даёт ботам скачивать такие файлы.")
            return
        if sum(r.size or 0 for r in media_refs) > MAX_TOTAL_BYTES:
            await message.reply("Вложения в сумме больше 18 МБ — отправьте их меньшими частями.")
            return

        kinds = {r.kind for r in media_refs}
        if mode is None:
            if len(media_refs) > 1:  # several pages: notes unless the text asks to solve
                mode = Mode.SOLVE if _SOLVE_HINT_RE.search(text) and not _NOTE_HINT_RE.search(text) else Mode.NOTE
            else:
                mode = detect_mode(text, has_image=bool(kinds & {"image", "pdf"}), has_audio="audio" in kinds)
        if alias is None and len(media_refs) > 1:
            album_spec = self.llm.registry.get(self.album_model)
            if album_spec is not None and album_spec.usable:
                alias = album_spec.alias

        user_id = message.from_user.id if message.from_user else message.chat.id
        if not await self._admit(message, user_id):
            return
        if notice:
            await message.reply(notice)
        job = Job(mode=mode, text=text, media_refs=media_refs, force_openrouter=force_openrouter)
        async with self.semaphore:
            await self._run_job(message, bot, job, alias, user_id)

    async def handle_album(self, parts: list[Message], bot: Bot) -> None:
        """Process a complete album: one request with all of its photos/files."""
        captioned = next((m for m in parts if m.caption), None)
        anchor = captioned or parts[0]
        caption = (captioned.caption if captioned else "") or ""
        is_group = anchor.chat.type in (ChatType.GROUP, ChatType.SUPERGROUP)
        refs = [r for r in (extract_media(m) for m in parts) if r is not None]
        if not refs:
            return

        mode: Mode | None = None
        force_openrouter = False
        text = caption
        match = _ALBUM_COMMAND_RE.match(caption.strip())
        if match:
            command, mention, rest = match.group(1).lower(), match.group(2), match.group(3) or ""
            if mention and self.bot_username and mention.lower() != self.bot_username.lower():
                return  # addressed to another bot
            mode = {"solve": Mode.SOLVE, "note": Mode.NOTE}.get(command)
            force_openrouter = command == "or"
            text = rest
        elif is_group or caption.startswith("/"):
            return  # groups: no command → just remember the album for later replies

        notice = None
        if is_group and len(refs) == 1 and not self.reads_all_group_messages:
            notice = (
                "ℹ️ Из альбома я вижу только фото с подписью: в группе включён режим приватности. "
                "Чтобы я видел все фото, отключите его: @BotFather → /setprivacy → Disable, "
                "затем удалите бота из группы и добавьте снова."
            )
        logger.info("Album of %d item(s) in chat %s", len(refs), anchor.chat.id)
        await self.handle(anchor, bot, text, mode=mode, force_openrouter=force_openrouter,
                          media_override=refs, notice=notice)

    async def rerun(self, callback: CallbackQuery, bot: Bot, job: Job, alias: str) -> None:
        target = callback.message
        user_id = callback.from_user.id
        wait = self.rate_limiter.check(user_id)
        if wait > 0:
            await callback.answer(f"⏱ Подождите {int(wait) + 1} сек.", show_alert=True)
            return
        spec = self.llm.registry.get(alias)
        await callback.answer(f"🔁 Решаю моделью {spec.title if spec else alias}…")
        if self.semaphore.locked():
            await target.reply("⏳ Все слоты заняты, запрос в очереди…")
        async with self.semaphore:
            await self._run_job(target, bot, job, alias, user_id)

    async def _admit(self, message: Message, user_id: int) -> bool:
        wait = self.rate_limiter.check(user_id)
        if wait > 0:
            await message.reply(f"⏱ Не так быстро: следующий запрос через {int(wait) + 1} сек.")
            return False
        if self.semaphore.locked():
            await message.reply("⏳ Все слоты заняты, ваш запрос в очереди…")
        return True

    async def _run_job(self, reply_to: Message, bot: Bot, job: Job, alias: str | None, user_id: int) -> None:
        try:
            with track_spend() as spend:  # collects the OpenRouter cost of every call made for this job
                await self._run_job_tracked(reply_to, bot, job, alias, user_id, spend)
        finally:
            release_memory()  # photos, crops and PDFs of this job are gone: give the RAM back

    async def _run_job_tracked(
        self, reply_to: Message, bot: Bot, job: Job, alias: str | None, user_id: int, spend: list[float],
    ) -> None:
        is_owner = self.is_owner(user_id)
        kinds = {r.kind for r in job.media_refs}
        planned = self.llm.choose(job.mode, alias, kinds, is_owner).spec
        action = "🧠 Решаю задачу" if job.mode is Mode.SOLVE else "📝 Составляю конспект"
        if len(job.media_refs) > 1:
            action += f" по {len(job.media_refs)} файлам"
        status_text = f"{action} · {planned.title}…"
        status = await reply_to.reply(status_text)
        started = time.monotonic()
        try:
            thread_id = reply_to.message_thread_id if reply_to.is_topic_message else None
            async with ChatActionSender.upload_document(
                bot=bot, chat_id=reply_to.chat.id, message_thread_id=thread_id,
            ):
                media: list[MediaPart] = []
                for ref in job.media_refs:
                    buffer = await bot.download(ref.file_id, destination=BytesIO())
                    media.append(MediaPart(data=buffer.getvalue(), mime_type=ref.mime_type))
                    buffer.close()
                job.kinds = {media_kind(m.mime_type, m.data) for m in media}

                figs: list[Figure] = []
                if self._wants_figures(job.mode) and "image" in kinds:
                    await _safe_edit(status, f"{status_text}\n🖼 Ищу рисунки на фото…")
                    images = [m for m in media if m.mime_type.startswith("image/")]
                    boxes = await self.llm.detect_figures(images)
                    if boxes:
                        figs = await asyncio.to_thread(crop_figures, [m.data for m in images], boxes)
                        logger.info("Cut %d figure(s) out of %d photo(s)", len(figs), len(images))
                    await _safe_edit(status, status_text)

                prompt = job.text
                if figs:
                    prompt = (job.text or DEFAULT_USER_PROMPT[job.mode]) + "\n" + figures_prompt(figs)
                result = await self.llm.generate(
                    job.mode, prompt, media, model=alias, is_owner=is_owner,
                    force_openrouter=job.force_openrouter,
                )
                await _safe_edit(status, f"{status_text}\n🛠 Собираю PDF…")

                async def fixer(body: str, log: str) -> str:
                    await _safe_edit(status, f"{status_text}\n🔧 Исправляю LaTeX…")
                    return await self.llm.fix_latex(body, log)

                pdf_result = await build_pdf(result.text, fixer=fixer, figures=figs)

            elapsed = time.monotonic() - started
            keyboard = self._rerun_keyboard(self.jobs.put(job), exclude=result.alias, kinds=job.kinds,
                                            is_owner=is_owner)
            extra = []
            if figs and pdf_result.ok:
                extra.append(f"🖼 Рисунков из фото: {len(figs)}")
            extra.append(format_request_cost(sum(spend)))
            limit_line = format_limit(await self.llm.openrouter_limit())
            if limit_line:
                extra.append(limit_line)
            if extra:
                result.note = "\n".join(([result.note] if result.note else []) + extra)
            if pdf_result.ok:
                await self._send_pdf(reply_to, job.mode, result, pdf_result.pdf, elapsed, keyboard)
            else:
                await self._send_text_fallback(reply_to, result, pdf_result.latex, keyboard)
        except LLMError as exc:
            await reply_to.reply(f"⚠️ {exc}")
        except Exception:  # noqa: BLE001 — never let one job crash the bot
            logger.exception("Job failed for chat %s", reply_to.chat.id)
            await reply_to.reply("⚠️ Внутренняя ошибка при обработке запроса. Попробуйте ещё раз.")
        finally:
            try:
                await status.delete()
            except TelegramBadRequest:
                pass

    def _rerun_keyboard(
        self, job_id: str, exclude: str, kinds: set[str] | None = None, is_owner: bool = True,
    ) -> InlineKeyboardMarkup | None:
        """Buttons only for models that can really take this request (no silent substitution)."""
        kinds = kinds or set()
        buttons = [
            InlineKeyboardButton(text=f"🔁 {spec.alias}", callback_data=f"rs:{job_id}:{spec.alias}")
            for spec in self.llm.registry.all()
            if spec.alias != exclude and spec.usable and spec.accepts(kinds)
            and (is_owner or spec.alias not in self.llm.owner_only)
        ]
        if not buttons:
            return None
        rows = [buttons[i:i + 2] for i in range(0, len(buttons), 2)]
        return InlineKeyboardMarkup(inline_keyboard=rows)

    @staticmethod
    def _caption(label: str, result: LLMResult, elapsed: float) -> str:
        caption = f"✅ {label} · {result.model} · {elapsed:.0f} с"
        if result.provider == "Gemini API":
            caption += " · через Gemini API (бесплатно)"
        if result.note:
            caption += f"\n{result.note}"
        return caption[:1024]

    async def _send_pdf(
        self, message: Message, mode: Mode, result: LLMResult, pdf: bytes, elapsed: float,
        keyboard: InlineKeyboardMarkup | None,
    ) -> None:
        prefix = "Solution" if mode is Mode.SOLVE else "Conspect"
        filename = f"{prefix}_{message.message_id}_{result.alias}.pdf"
        label = "Решение готово" if mode is Mode.SOLVE else "Конспект готов"
        await message.reply_document(
            BufferedInputFile(pdf, filename=filename),
            caption=self._caption(label, result, elapsed),
            reply_markup=keyboard,
        )
        logger.info("Sent %s (%d bytes) to chat %s", filename, len(pdf), message.chat.id)

    async def _send_text_fallback(
        self, message: Message, result: LLMResult, latex: str, keyboard: InlineKeyboardMarkup | None,
    ) -> None:
        header = f"⚠️ Не удалось скомпилировать PDF ({result.model}). Отправляю решение текстом (LaTeX):"
        if result.note:
            header += f"\n{result.note}"
        await message.reply(header)
        chunks = split_text(latex)
        for i, chunk in enumerate(chunks):
            await message.reply(chunk, reply_markup=keyboard if i == len(chunks) - 1 else None)


async def _safe_edit(message: Message, text: str) -> None:
    try:
        await message.edit_text(text)
    except TelegramBadRequest:
        pass


# --------------------------------------------------------------------------- #
# Handlers
# --------------------------------------------------------------------------- #

router = Router(name="main")


# Registered first: every part of an album goes to the collector, never to the
# single-message handlers below (otherwise the captioned photo would run alone).
@router.message(F.media_group_id)
async def on_album_part(message: Message, bot: Bot, processor: TaskProcessor) -> None:
    if extract_media(message) is None:
        return  # videos etc. are not supported
    processor.albums.add(message, lambda parts: processor.handle_album(parts, bot))


@router.message(CommandStart())
@router.message(Command("help"))
async def cmd_help(message: Message) -> None:
    await message.reply(HELP_TEXT, parse_mode=ParseMode.HTML)


@router.message(Command("id"))
async def cmd_id(message: Message) -> None:
    user_id = message.from_user.id if message.from_user else "?"
    text = f"Ваш ID: <code>{user_id}</code>"
    if message.chat.type != ChatType.PRIVATE:
        text += f"\nID этой группы: <code>{message.chat.id}</code>"
    await message.reply(text, parse_mode=ParseMode.HTML)


@router.message(Command("models"))
async def cmd_models(message: Message, processor: TaskProcessor) -> None:
    llm = processor.llm
    lines = ["<b>Модели</b> — выбор: <code>/solve @имя …</code>\n"]
    for spec in sorted(llm.registry.all(), key=lambda s: -(s.smartness or 0)):
        tags = []
        if llm.defaults[Mode.SOLVE] == spec.alias:
            tags.append("решений (/solve)")
        if llm.defaults[Mode.NOTE] == spec.alias:
            tags.append("конспектов (/note), в том числе по фото и альбомам")
        elif processor.album_model == spec.alias:
            tags.append("альбомов")
        names = []
        if "image" in spec.effective_inputs:
            names.append("фото")
        if "audio" in spec.effective_inputs:
            names.append("аудио")
        if "pdf_scan" in spec.effective_inputs:
            names.append("PDF (и сканы)")
        elif "pdf" in spec.effective_inputs:
            names.append("PDF (с текстом, не сканы)")
        inputs = ", ".join(names)
        line = f"• <code>@{spec.alias}</code> — <b>{escape(spec.title)}</b>"
        if spec.alias in llm.owner_only:
            line += " 🔒 только владелец"
        if not spec.usable:
            line += " ❌ сейчас недоступна"
        if spec.smartness:
            line += f"\n   Ум: {'🧠' * spec.smartness}{'▫️' * (5 - spec.smartness)}"
        if spec.purpose:
            line += f"\n   {escape(spec.purpose)}"
        line += f"\n   Понимает: текст{', ' + inputs if inputs else ''}"
        if tags:
            line += f"\n   ⭐ по умолчанию для {', '.join(tags)}"
        lines.append(line)
    await message.reply("\n".join(lines), parse_mode=ParseMode.HTML)


router.my_chat_member.register(handle_bot_added)


@router.message(Command("solve"))
async def cmd_solve(message: Message, command: CommandObject, bot: Bot, processor: TaskProcessor) -> None:
    await processor.handle(message, bot, command.args, mode=Mode.SOLVE)


@router.message(Command("note"))
async def cmd_note(message: Message, command: CommandObject, bot: Bot, processor: TaskProcessor) -> None:
    await processor.handle(message, bot, command.args, mode=Mode.NOTE)


@router.message(Command("or"))
async def cmd_or(message: Message, command: CommandObject, bot: Bot, processor: TaskProcessor) -> None:
    await processor.handle(message, bot, command.args, force_openrouter=True)


@router.callback_query(F.data.startswith("rs:"))
async def on_rerun(callback: CallbackQuery, bot: Bot, processor: TaskProcessor, access: AccessControl) -> None:
    if not isinstance(callback.message, Message):
        await callback.answer("Сообщение слишком старое — отправьте запрос заново.", show_alert=True)
        return
    chat = callback.message.chat
    allowed = (
        await access.is_user_allowed(bot, callback.from_user.id)
        if chat.type == ChatType.PRIVATE else access.is_chat_allowed(chat.id)
    )
    if not allowed:
        await callback.answer("⛔ Нет доступа.", show_alert=True)
        return
    _, job_id, alias = (callback.data or "").split(":", 2)
    job = processor.jobs.get(job_id)
    if job is None:
        await callback.answer("Кнопка устарела (бот перезапускался или прошёл час) — отправьте запрос заново.",
                              show_alert=True)
        return
    await processor.rerun(callback, bot, job, alias)


# Private chats only: free-form input without commands.
_private = Router(name="private")
_private.message.filter(F.chat.type == ChatType.PRIVATE)


@_private.message(F.text.startswith("/"))
async def unknown_command(message: Message) -> None:
    await message.reply("Неизвестная команда. Список команд — /help")


@_private.message(F.text | F.photo | F.voice | F.audio | F.document)
async def private_any(message: Message, bot: Bot, processor: TaskProcessor) -> None:
    if message.document and extract_media(message) is None:
        await message.reply("Поддерживаются изображения, аудио и PDF.")
        return
    await processor.handle(message, bot, message.text or message.caption)


router.include_router(_private)


# --------------------------------------------------------------------------- #
# Healthcheck server & entry point
# --------------------------------------------------------------------------- #


async def health(_: web.Request) -> web.Response:
    return web.Response(text="OK")


async def start_health_server(port: int) -> web.AppRunner:
    app = web.Application()
    app.router.add_get("/", health)  # GET (and HEAD, used by UptimeRobot)
    app.router.add_get("/health", health)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    await web.TCPSite(runner, host="0.0.0.0", port=port).start()
    logger.info("Healthcheck server listening on :%d", port)
    return runner


async def self_ping_loop(url: str, interval: float) -> None:
    """Keep a Render free instance awake by hitting its own public URL.

    Requests to the public ``*.onrender.com`` address pass through Render's
    proxy and count as inbound traffic. This is a backup for an external
    monitor (UptimeRobot): a sleeping instance cannot wake itself up.
    """
    target = url.rstrip("/") + "/health"
    logger.info("Self-ping enabled: %s every %.0fs", target, interval)
    timeout = ClientTimeout(total=30)
    async with ClientSession(timeout=timeout) as session:
        while True:
            await asyncio.sleep(interval)
            try:
                async with session.get(target) as resp:
                    if resp.status != 200:
                        logger.warning("Self-ping got HTTP %s", resp.status)
                    else:
                        logger.debug("Self-ping OK")
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 — never let the pinger die
                logger.warning("Self-ping failed: %s", exc)


def start_self_ping(settings: "Settings") -> asyncio.Task | None:
    if not settings.self_ping_url or settings.self_ping_interval <= 0:
        logger.info("Self-ping disabled (no RENDER_EXTERNAL_URL / SELF_PING_URL, or SELF_PING_INTERVAL=0)")
        return None
    # Render sleeps after 15 min idle; keep the interval well below that.
    interval = min(max(settings.self_ping_interval, 60.0), 840.0)
    return asyncio.create_task(self_ping_loop(settings.self_ping_url, interval), name="self-ping")


async def main() -> None:
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        stream=sys.stdout,
    )
    for noisy in ("httpx", "httpx2", "httpcore", "httpcore2", "google_genai.models"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    settings = Settings.from_env()
    stale = [name for name in DEPRECATED_ENV if os.getenv(name)]
    if stale:
        logger.warning("Ignoring old variables (replaced by MODELS/SOLVE_MODEL/NOTE_MODEL/FALLBACK_MODELS): %s", stale)

    llm = LLMService(
        gemini_api_key=settings.gemini_api_key,
        openrouter_api_key=settings.openrouter_api_key,
        registry=ModelRegistry(settings.models, pdf_parser=settings.pdf_parser),
        defaults={Mode.SOLVE: settings.solve_model, Mode.NOTE: settings.note_model, Mode.FIX: settings.fix_model},
        fallback_models=settings.fallback_models,
        owner_only_models=settings.owner_only_models,
        openrouter_max_tokens=settings.openrouter_max_tokens,
        time_budget_s=settings.time_budget_s,
    )
    logger.info("Providers: Gemini API=%s, OpenRouter=%s",
                bool(settings.gemini_api_key), bool(settings.openrouter_api_key))

    access = AccessControl(settings.allowed_user_ids, settings.allowed_chat_ids)
    if access.enabled:
        logger.info(
            "Access restricted: owners=%s, groups=%s",
            sorted(access.allowed_users), sorted(access.allowed_chats),
        )
    else:
        logger.warning("Access is OPEN to everyone: set ALLOWED_USER_IDS / ALLOWED_CHAT_IDS to restrict")

    bot = Bot(token=settings.telegram_token)
    processor = TaskProcessor(llm, access, album_model=settings.album_model, figures_mode=settings.figures_mode)
    dp = Dispatcher(processor=processor, access=access)
    dp.message.outer_middleware(AccessMiddleware(access))
    dp.include_router(router)

    # Start healthcheck first so Render sees an open port quickly.
    runner = await start_health_server(settings.port)
    ping_task = start_self_ping(settings)
    try:
        await llm.prepare()
        me = await bot.get_me()
        processor.bot_username = me.username
        processor.reads_all_group_messages = bool(me.can_read_all_group_messages)
        logger.info(
            "Group privacy mode: %s (album model: %s)",
            "OFF — albums fully visible in groups" if processor.reads_all_group_messages
            else "ON — in groups only the captioned album photo is visible",
            settings.album_model,
        )
        await bot.delete_webhook(drop_pending_updates=False)
        await dp.start_polling(bot, allowed_updates=dp.resolve_used_update_types())
    finally:
        if ping_task is not None:
            ping_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await ping_task
        await runner.cleanup()
        await llm.close()
        await bot.session.close()
        logger.info("Bot stopped")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except (KeyboardInterrupt, SystemExit):
        pass
