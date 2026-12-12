"""LLM routing around a registry of user-selectable models.

* Each request targets a model: chosen with ``@alias`` or the default for its mode
  (SOLVE_MODEL / NOTE_MODEL / FIX_MODEL).
* ``google/gemini-*`` models are called natively through the Gemini API first
  (free tier / Cloud credits), then through OpenRouter. Other models go to OpenRouter.
* If the chosen model fails, FALLBACK_MODELS are tried, then the free OpenRouter router.
* A failing (route, model) pair is skipped for a few minutes so later requests
  don't wait on it again.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import re
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from enum import Enum
from typing import Iterator

import aiohttp
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from openai import APIStatusError, AsyncOpenAI, OpenAIError

import figures
from model_registry import KIND_NAMES, ModelRegistry, ModelSpec, media_kind

logger = logging.getLogger(__name__)

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_OPENROUTER_MAX_TOKENS = 24000
DEFAULT_TIME_BUDGET_S = 300

DEFAULT_SOLVE_MODEL = "qwen"
DEFAULT_NOTE_MODEL = "flash"
DEFAULT_FIX_MODEL = "deepseek"
DEFAULT_FALLBACK_MODELS = ["flash", "deepseek", "qwen"]
DEFAULT_OWNER_ONLY_MODELS: list[str] = []

# How long a failing (route, model) pair is skipped, by error kind.
COOLDOWN_OVERLOADED_S = 180      # 5xx / timeout / network
COOLDOWN_RATE_LIMIT_S = 300      # 429 quota
COOLDOWN_NO_CREDITS_S = 600      # 402 OpenRouter key limit / balance
COOLDOWN_NOT_FOUND_S = 6 * 3600  # 404 model does not exist

REQUEST_TIMEOUT_S = 240
MIN_ATTEMPT_S = 20
DETECT_TIMEOUT_S = 45

ROUTE_NATIVE = "Gemini API"
ROUTE_OPENROUTER = "OpenRouter"


class Mode(str, Enum):
    SOLVE = "solve"  # math problem: deep reasoning
    NOTE = "note"    # structured lecture notes / general questions: fast
    FIX = "fix"      # repair broken LaTeX: fast


@dataclass(slots=True)
class MediaPart:
    data: bytes
    mime_type: str


@dataclass(slots=True)
class LLMResult:
    text: str
    provider: str          # "Gemini API" | "OpenRouter"
    model: str             # display title
    alias: str             # registry alias that answered
    cost: float | None = None   # USD, when the provider reports it
    note: str | None = None     # user-facing remark about substitutions


@dataclass(slots=True)
class ModelChoice:
    spec: ModelSpec
    note: str | None = None


class LLMError(Exception):
    """Raised when no model could produce an answer. Message is user-facing."""


# Per-job spend: every OpenRouter call records its reported cost here, so the bot can
# show what one request really cost (answer + figure detection + LaTeX fixes).
_job_spend: ContextVar[list[float] | None] = ContextVar("job_spend", default=None)


@contextmanager
def track_spend() -> Iterator[list[float]]:
    bucket: list[float] = []
    token = _job_spend.set(bucket)
    try:
        yield bucket
    finally:
        _job_spend.reset(token)


def _record_cost(usage: object | None) -> float | None:
    cost = getattr(usage, "cost", None) if usage is not None else None
    if not isinstance(cost, (int, float)):
        return None
    bucket = _job_spend.get()
    if bucket is not None:
        bucket.append(float(cost))
    return float(cost)


# --------------------------------------------------------------------------- #
# Prompts
# --------------------------------------------------------------------------- #

_LATEX_RULES = r"""
ФОРМАТ ВЫВОДА (обязательно):
- Выводи ТОЛЬКО чистый LaTeX-код, который будет вставлен между \begin{document} и \end{document}.
- НЕ пиши преамбулу: никаких \documentclass, \usepackage, \begin{document}, \end{document}.
- НЕ используй Markdown, НЕ оборачивай ответ в ```latex ... ``` и не добавляй пояснений вне LaTeX.
- Доступны только пакеты: amsmath, amssymb, mathtools, amsthm, geometry, graphicx, indentfirst.
- Готовые окружения: theorem, lemma, corollary, definition, example, remark, proof.
- Нельзя: \input, \include, \includegraphics, TikZ, \tableofcontents, \bibliography, пакеты не из списка.
- Рисунки вставляй ТОЛЬКО командой \botfigure{имя}{подпись} и только если в запросе есть список
  доступных рисунков. Уже стоящие в тексте \botfigure{...}{...} сохраняй как есть.
- Текст на русском. Формулы: $...$ внутри строки, \[ ... \] или align*/gather* для выключных.
- Экранируй спецсимволы в тексте: \%, \&, \_, \#, \$.
- Не используй Unicode-символы математики (≤, ∞, α и т.п.) — только команды LaTeX (\leq, \infty, \alpha).
- Заголовки: \section*{...}, \subsection*{...}. Списки: itemize / enumerate.
"""

SYSTEM_PROMPTS: dict[Mode, str] = {
    Mode.SOLVE: (
        "Ты — опытный преподаватель высшей математики. Реши задачу пользователя "
        "строго, подробно и по шагам: матанализ, линейная алгебра, дифференциальные "
        "уравнения, теория вероятностей, комплексный анализ и т.д. Внимательно прочитай, "
        "что именно требуется найти, и проверь ответ.\n"
        "Структура: \\section*{Условие} (переформулируй задачу), \\section*{Решение} "
        "(пронумерованные шаги с обоснованием), \\section*{Ответ} (итог в рамке "
        "\\boxed{...} внутри формулы).\n"
        "Если на изображении несколько задач — реши все, каждую в своём разделе. "
        "Если приложено несколько фото, это могут быть разные задачи или продолжение одной; "
        "порядок фото может быть нарушен — определи по содержанию, что к чему относится."
        + _LATEX_RULES
    ),
    Mode.NOTE: (
        "Ты — преподаватель высшей математики, составляющий качественные структурированные "
        "конспекты. По запросу, теме, фото или аудиозаписи лекции составь конспект: "
        "\\section*{} с названием темы, ключевые определения (definition), теоремы "
        "(theorem) с краткими доказательствами или идеями доказательств, формулы, "
        "разобранные примеры (example), типичные ошибки (remark). Если на входе "
        "аудио — сначала пойми его содержание, затем составь конспект (без дословной "
        "расшифровки). Если это просто вопрос — дай чёткий структурированный ответ.\n"
        "НЕСКОЛЬКО ФОТО: страницы конспекта или доски могут быть сфотографированы и отправлены "
        "в ПРОИЗВОЛЬНОМ порядке. Сначала мысленно восстанови правильную последовательность: по "
        "номерам страниц, параграфов и задач, нумерации формул (например, (3.4) идёт после (3.3)), "
        "заголовкам, датам, продолжению незаконченных выкладок с одной страницы на другой и "
        "логике изложения (определения → теоремы → доказательства → примеры). Затем составь ОДИН "
        "связный конспект в восстановленном порядке, без повторов и без упоминания номеров фото. "
        "Если порядок однозначно восстановить нельзя, упорядочь материал по смыслу. Рукописный "
        "текст расшифровывай внимательно, зачёркнутое игнорируй, неразборчивое помечай "
        "\\textit{[неразборчиво]}; явные описки в формулах исправляй."
        + _LATEX_RULES
    ),
    Mode.FIX: (
        "Ты — эксперт по LaTeX. Тебе дан фрагмент тела документа и лог ошибки pdflatex. "
        "Исправь ВСЕ синтаксические ошибки, сохранив содержание полностью. "
        "Верни ПОЛНЫЙ исправленный фрагмент целиком."
        + _LATEX_RULES
    ),
}

DEFAULT_USER_PROMPT: dict[Mode, str] = {
    Mode.SOLVE: "Реши задачу (или задачи) из вложения.",
    Mode.NOTE: "Составь подробный структурированный конспект по вложению.",
    Mode.FIX: "",
}

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def _strip_reasoning(text: str) -> str:
    """Some reasoning models leak <think> blocks into content."""
    text = _THINK_RE.sub("", text)
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    return text.strip()


# --------------------------------------------------------------------------- #
# Service
# --------------------------------------------------------------------------- #


class LLMService:
    def __init__(
        self,
        gemini_api_key: str | None,
        openrouter_api_key: str | None,
        registry: ModelRegistry | None = None,
        defaults: dict[Mode, str] | None = None,
        fallback_models: list[str] | None = None,
        owner_only_models: list[str] | None = None,
        openrouter_max_tokens: int = DEFAULT_OPENROUTER_MAX_TOKENS,
        time_budget_s: float = DEFAULT_TIME_BUDGET_S,
    ) -> None:
        self.registry = registry or ModelRegistry()
        self.defaults = {
            Mode.SOLVE: DEFAULT_SOLVE_MODEL, Mode.NOTE: DEFAULT_NOTE_MODEL, Mode.FIX: DEFAULT_FIX_MODEL,
            **(defaults or {}),
        }
        for mode, alias in list(self.defaults.items()):
            if self.registry.get(alias) is None:
                replacement = self.registry.aliases[0]
                logger.warning("Default model %r for %s is not in MODELS, using %r", alias, mode.value, replacement)
                self.defaults[mode] = replacement
        self.fallback_models = [
            a for a in (fallback_models if fallback_models is not None else DEFAULT_FALLBACK_MODELS)
            if self.registry.get(a)
        ]
        self.owner_only = {
            a.lower() for a in (owner_only_models if owner_only_models is not None else DEFAULT_OWNER_ONLY_MODELS)
        }
        self.openrouter_max_tokens = openrouter_max_tokens
        self.time_budget_s = time_budget_s
        self._cooldown: dict[tuple[str, str], float] = {}

        self._gemini: genai.Client | None = None
        if gemini_api_key:
            self._gemini = genai.Client(
                api_key=gemini_api_key,
                http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_S * 1000),
            )
        self._openrouter_key = openrouter_api_key
        self._openrouter: AsyncOpenAI | None = None
        if openrouter_api_key:
            self._openrouter = AsyncOpenAI(
                api_key=openrouter_api_key,
                base_url=OPENROUTER_BASE_URL,
                timeout=REQUEST_TIMEOUT_S,
                max_retries=1,
                default_headers={"X-Title": "Math Notes Telegram Bot"},
            )
        if not self._gemini and not self._openrouter:
            raise RuntimeError("Set at least one of GEMINI_API_KEY / OPENROUTER_API_KEY")

    # ------------------------------------------------------------------ setup

    async def prepare(self) -> None:
        """Load both catalogs once at startup: names, prices, inputs, native availability."""
        if self._openrouter is not None:
            try:
                page = await self._openrouter.models.list()
                self.registry.apply_openrouter_catalog({m.id: m for m in page.data})
            except Exception as exc:  # noqa: BLE001
                logger.warning("Could not fetch OpenRouter catalog: %s", exc)
        else:
            for spec in self.registry.all():
                spec.on_openrouter = False

        if self._gemini is not None:
            try:
                pager = await self._gemini.aio.models.list()
                ids: set[str] = set()
                async for model in pager:
                    actions = model.supported_actions or []
                    if model.name and (not actions or "generateContent" in actions):
                        ids.add(model.name.removeprefix("models/"))
                self.registry.apply_gemini_catalog(ids)
            except Exception as exc:  # noqa: BLE001
                # Catalog unreachable: still try native calls for google/* models.
                logger.warning("Could not fetch Gemini catalog (%s): %s", _describe_error(exc), exc)
                self.registry.apply_gemini_catalog({s.gemini_id for s in self.registry.all() if s.gemini_id})

        missing = [s.alias for s in self.registry.all() if not s.usable]
        if missing:
            logger.warning("Models unavailable on every route: %s", missing)
        logger.info("Models: %s", self.registry.describe())
        logger.info(
            "Defaults: solve=%s note=%s fix=%s; fallback=%s; owner-only=%s; budget=%.0fs; max_tokens=%d",
            self.defaults[Mode.SOLVE], self.defaults[Mode.NOTE], self.defaults[Mode.FIX],
            self.fallback_models, sorted(self.owner_only), self.time_budget_s, self.openrouter_max_tokens,
        )

    # ------------------------------------------------------------------ planning

    def choose(self, mode: Mode, requested: str | None, kinds: set[str], is_owner: bool) -> ModelChoice:
        """Pick the model to try first, explaining any substitution."""
        spec = self.registry.get(requested) or self.registry.get(self.defaults[mode])
        reason = None
        if spec.alias in self.owner_only and not is_owner:
            reason = f"🔒 @{spec.alias} доступна только владельцу бота"
        elif not spec.usable:
            reason = f"⚠️ @{spec.alias} сейчас недоступна"
        elif not spec.accepts(kinds):
            what = ", ".join(KIND_NAMES[k] for k in sorted(kinds - spec.effective_inputs))
            reason = f"📎 @{spec.alias} не понимает {what}"
        if reason is None:
            return ModelChoice(spec=spec)
        replacement = self._first_capable(mode, kinds, is_owner, exclude=spec)
        if replacement is None:
            return ModelChoice(spec=spec)  # nothing better; generate() will report the failure
        return ModelChoice(spec=replacement, note=f"{reason} — отвечает {replacement.title}")

    def _first_capable(self, mode: Mode, kinds: set[str], is_owner: bool, exclude: ModelSpec) -> ModelSpec | None:
        order = [self.defaults[mode], *self.fallback_models, *self.registry.aliases]
        for alias in order:
            spec = self.registry.get(alias)
            if spec and spec is not exclude and spec.usable and spec.accepts(kinds) and (
                is_owner or spec.alias not in self.owner_only
            ):
                return spec
        return None

    def _candidates(self, first: ModelSpec, kinds: set[str], is_owner: bool) -> list[ModelSpec]:
        out: list[ModelSpec] = []
        for spec in [first, *(self.registry.get(a) for a in self.fallback_models), self.registry.free_fallback]:
            if spec is None or spec in out or not spec.usable or not spec.accepts(kinds):
                continue
            if spec.alias in self.owner_only and not is_owner and spec is not first:
                continue
            out.append(spec)
        return out

    # ------------------------------------------------------------------ public

    async def generate(
        self,
        mode: Mode,
        prompt: str | None,
        media: list[MediaPart] | None = None,
        model: str | None = None,
        is_owner: bool = True,
        force_openrouter: bool = False,
    ) -> LLMResult:
        media = media or []
        prompt = (prompt or "").strip() or DEFAULT_USER_PROMPT[mode]
        if len(media) > 1:
            prompt = (
                f"Приложено файлов: {len(media)}. Их порядок может не совпадать с логическим — "
                f"восстанови его по содержанию.\n\n{prompt}"
            )
        kinds = {media_kind(m.mime_type, m.data) for m in media}
        choice = self.choose(mode, model, kinds, is_owner)
        candidates = self._candidates(choice.spec, kinds, is_owner)
        if not candidates:
            raise LLMError("Ни одна из настроенных моделей не принимает такие вложения.")

        started = time.monotonic()
        for spec in candidates:
            for route in self._routes(spec, force_openrouter):
                key = (route, spec.model_id)
                now = time.monotonic()
                if self._cooldown.get(key, 0.0) > now:
                    logger.info("Skipping %s via %s (cooling down)", spec.alias, route)
                    continue
                remaining = self.time_budget_s - (now - started)
                if remaining < MIN_ATTEMPT_S:
                    logger.warning("Time budget exhausted after %.0fs", now - started)
                    raise LLMError("Модели не успели ответить. Попробуйте ещё раз через минуту.")
                timeout = min(REQUEST_TIMEOUT_S, remaining)
                try:
                    if route == ROUTE_NATIVE:
                        result = await self._gemini_generate(mode, prompt, media, spec, timeout)
                    else:
                        result = await self._openrouter_generate(mode, prompt, media, spec, timeout)
                except Exception as exc:  # noqa: BLE001 — move on to the next route/model
                    cooldown = _cooldown_for(exc)
                    if cooldown:
                        self._cooldown[key] = time.monotonic() + cooldown
                    logger.warning(
                        "%s via %s failed (%s)%s: %s", spec.alias, route, _describe_error(exc),
                        f", cooling down {cooldown}s" if cooldown else "", str(exc)[:300],
                    )
                    continue
                note = choice.note
                if spec is not choice.spec:
                    note = (note + "\n" if note else "") + f"⚠️ {choice.spec.title} недоступна — ответила {spec.title}"
                result.note = note
                return result
        raise LLMError("Все модели сейчас недоступны. Попробуйте через пару минут.")

    async def openrouter_limit(self) -> dict | None:
        """Spending info of the OpenRouter key: limit, limit_remaining, usage_weekly... None on failure."""
        if not self._openrouter_key:
            return None
        try:
            timeout = aiohttp.ClientTimeout(total=10)
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.get(
                    f"{OPENROUTER_BASE_URL}/key", headers={"Authorization": f"Bearer {self._openrouter_key}"},
                ) as resp:
                    if resp.status != 200:
                        logger.warning("OpenRouter /key returned HTTP %s", resp.status)
                        return None
                    data = (await resp.json()).get("data")
                    return data if isinstance(data, dict) else None
        except Exception as exc:  # noqa: BLE001 — the report is optional
            logger.warning("Could not read OpenRouter limit: %s", exc)
            return None

    async def detect_figures(self, media: list[MediaPart], detector: str = "flash") -> list[dict]:
        """Ask a Gemini model where drawings are on the photos. Never raises: [] on any failure."""
        images = [m for m in media if m.mime_type.startswith("image/")]
        if not images:
            return []
        spec = self.registry.get(detector)
        if spec is None or not spec.gemini_id:
            spec = next((s for s in self.registry.all() if s.gemini_id and s.usable), None)
        if spec is None:
            return []
        for route in self._routes(spec, force_openrouter=False):
            key = (route, spec.model_id)
            if self._cooldown.get(key, 0.0) > time.monotonic():
                continue
            try:
                if route == ROUTE_NATIVE:
                    text = await self._gemini_detect(images, spec)
                else:
                    text = await self._openrouter_detect(images, spec)
                boxes = figures.parse_boxes(text)
                logger.info("Figure detection via %s/%s: %d box(es)", route, spec.alias, len(boxes))
                return boxes
            except Exception as exc:  # noqa: BLE001
                cooldown = _cooldown_for(exc)
                if cooldown:
                    self._cooldown[key] = time.monotonic() + cooldown
                logger.warning("Figure detection via %s failed (%s): %s", route, _describe_error(exc), str(exc)[:200])
        return []

    async def _gemini_detect(self, images: list[MediaPart], spec: ModelSpec) -> str:
        assert self._gemini is not None and spec.gemini_id
        contents: list[types.Part] = []
        for i, m in enumerate(images, 1):
            contents.append(types.Part.from_text(text=f"Изображение {i}:"))
            contents.append(types.Part.from_bytes(data=m.data, mime_type=m.mime_type))
        contents.append(types.Part.from_text(text=figures.DETECT_PROMPT))
        # Finding boxes needs no deep reasoning: minimal thinking keeps detection fast.
        if "gemini-2" in spec.gemini_id:
            thinking = types.ThinkingConfig(thinking_budget=128 if "pro" in spec.gemini_id else 0)
        else:
            thinking = types.ThinkingConfig(thinking_level="MINIMAL")
        config = types.GenerateContentConfig(
            temperature=0.0,
            response_mime_type="application/json",
            thinking_config=thinking,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        try:
            response = await asyncio.wait_for(
                self._gemini.aio.models.generate_content(model=spec.gemini_id, contents=contents, config=config),
                timeout=DETECT_TIMEOUT_S,
            )
        except genai_errors.ClientError as exc:
            if exc.code != 400:
                raise
            # Model rejected minimal thinking: retry once with its regular low setting.
            logger.info("Detection: %s rejected minimal thinking, retrying with LOW", spec.gemini_id)
            config.thinking_config = self._thinking_config(Mode.NOTE, spec.gemini_id)
            response = await asyncio.wait_for(
                self._gemini.aio.models.generate_content(model=spec.gemini_id, contents=contents, config=config),
                timeout=DETECT_TIMEOUT_S,
            )
        return response.text or ""

    async def _openrouter_detect(self, images: list[MediaPart], spec: ModelSpec) -> str:
        assert self._openrouter is not None
        content: list[dict] = []
        for i, m in enumerate(images, 1):
            content.append({"type": "text", "text": f"Изображение {i}:"})
            content.append({"type": "image_url", "image_url": {
                "url": f"data:{m.mime_type};base64,{base64.b64encode(m.data).decode()}"}})
        content.append({"type": "text", "text": figures.DETECT_PROMPT})
        response = await asyncio.wait_for(
            self._openrouter.chat.completions.create(
                model=spec.model_id, messages=[{"role": "user", "content": content}],
                temperature=0.0, max_tokens=4000, extra_body={"reasoning": {"effort": "minimal"}},
            ),
            timeout=DETECT_TIMEOUT_S,
        )
        _record_cost(response.usage)
        if not response.choices:
            return ""
        return response.choices[0].message.content or ""

    async def fix_latex(self, latex_body: str, error_log: str) -> str:
        prompt = (
            "Лог ошибки pdflatex (хвост):\n"
            f"{error_log}\n\n"
            "Фрагмент LaTeX с ошибкой:\n"
            f"{latex_body}"
        )
        return (await self.generate(Mode.FIX, prompt, model=self.defaults[Mode.FIX])).text

    def _routes(self, spec: ModelSpec, force_openrouter: bool) -> list[str]:
        routes = []
        if spec.native and self._gemini is not None and not force_openrouter:
            routes.append(ROUTE_NATIVE)
        if spec.on_openrouter and self._openrouter is not None:
            routes.append(ROUTE_OPENROUTER)
        return routes

    async def close(self) -> None:
        if self._openrouter is not None:
            await self._openrouter.close()
        if self._gemini is not None:
            aclose = getattr(self._gemini.aio, "aclose", None)
            if aclose is not None:
                try:
                    await aclose()
                except Exception:  # noqa: BLE001
                    logger.debug("Gemini client close failed", exc_info=True)

    # ------------------------------------------------------------------ gemini

    @staticmethod
    def _thinking_config(mode: Mode, model: str) -> types.ThinkingConfig:
        deep = mode is Mode.SOLVE
        model = model.lower()
        if "gemini-2" not in model:
            # Gemini 3+ models use discrete thinking levels.
            return types.ThinkingConfig(thinking_level="HIGH" if deep else "LOW")
        if "pro" in model:  # Gemini 2.5 Pro cannot disable thinking entirely
            return types.ThinkingConfig(thinking_budget=32768 if deep else 128)
        return types.ThinkingConfig(thinking_budget=24576 if deep else 0)

    async def _gemini_generate(
        self, mode: Mode, prompt: str, media: list[MediaPart], spec: ModelSpec, timeout: float,
    ) -> LLMResult:
        assert self._gemini is not None and spec.gemini_id
        contents: list[types.Part] = [types.Part.from_bytes(data=m.data, mime_type=m.mime_type) for m in media]
        contents.append(types.Part.from_text(text=prompt))
        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPTS[mode],
            thinking_config=self._thinking_config(mode, spec.gemini_id),
            temperature=0.2 if mode is not Mode.NOTE else 0.4,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        response = await asyncio.wait_for(
            self._gemini.aio.models.generate_content(model=spec.gemini_id, contents=contents, config=config),
            timeout=timeout,
        )
        text = (response.text or "").strip()
        if not text:
            reason = response.candidates[0].finish_reason if response.candidates else None
            raise RuntimeError(f"Gemini returned an empty response (finish_reason={reason})")
        logger.info("Gemini API ok: model=%s mode=%s usage=%s", spec.gemini_id, mode.value,
                    getattr(response, "usage_metadata", None))
        return LLMResult(text=text, provider=ROUTE_NATIVE, model=spec.title, alias=spec.alias)

    # -------------------------------------------------------------- openrouter

    async def _openrouter_generate(
        self, mode: Mode, prompt: str, media: list[MediaPart], spec: ModelSpec, timeout: float,
    ) -> LLMResult:
        assert self._openrouter is not None
        user_content: str | list[dict] = prompt
        if media:
            user_content = [{"type": "text", "text": prompt}]
            for m in media:
                b64 = base64.b64encode(m.data).decode()
                if m.mime_type.startswith("image/"):
                    user_content.append({"type": "image_url", "image_url": {"url": f"data:{m.mime_type};base64,{b64}"}})
                elif m.mime_type.startswith("audio/"):
                    fmt = m.mime_type.split("/", 1)[1].split(";")[0].replace("mpeg", "mp3")
                    user_content.append({"type": "input_audio", "input_audio": {"data": b64, "format": fmt}})
                else:
                    user_content.append({"type": "file", "file": {
                        "filename": "document.pdf", "file_data": f"data:{m.mime_type};base64,{b64}"}})

        extra_body: dict = {"reasoning": {"effort": "high" if mode is Mode.SOLVE else "low"}}
        kinds = {media_kind(m.mime_type, m.data) for m in media}
        if spec.needs_pdf_parser(kinds):
            # The model can't read PDFs itself: OpenRouter extracts the text for it.
            extra_body["plugins"] = [{"id": "file-parser", "pdf": {"engine": spec.pdf_parser}}]

        response = await asyncio.wait_for(
            self._openrouter.chat.completions.create(
                model=spec.model_id,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPTS[mode]},
                    {"role": "user", "content": user_content},
                ],
                temperature=0.2,
                max_tokens=self.openrouter_max_tokens,
                extra_body=extra_body,
            ),
            timeout=timeout,
        )
        if not response.choices:
            raise RuntimeError("OpenRouter returned no choices")
        if response.choices[0].finish_reason == "length":
            logger.warning("%s hit max_tokens=%d, answer may be truncated", spec.alias, self.openrouter_max_tokens)
        text = _strip_reasoning(response.choices[0].message.content or "")
        if not text:
            raise RuntimeError("OpenRouter returned an empty answer")
        cost = _record_cost(response.usage)
        logger.info("OpenRouter ok: model=%s mode=%s cost=%s usage=%s", response.model or spec.model_id,
                    mode.value, cost, response.usage)
        return LLMResult(text=text, provider=ROUTE_OPENROUTER, model=spec.title, alias=spec.alias, cost=cost)


# --------------------------------------------------------------------------- #
# Error helpers
# --------------------------------------------------------------------------- #


def _status_code(exc: BaseException) -> int | None:
    if isinstance(exc, genai_errors.APIError):
        return exc.code
    if isinstance(exc, APIStatusError):
        return exc.status_code
    return None


def _cooldown_for(exc: BaseException) -> int:
    """How long to skip a (route, model) after this error (0 = don't skip)."""
    code = _status_code(exc)
    if code is not None:
        if code == 429:
            return COOLDOWN_RATE_LIMIT_S
        if code == 402:
            return COOLDOWN_NO_CREDITS_S
        if code == 404:
            return COOLDOWN_NOT_FOUND_S
        if code in (408, 500, 502, 503, 504):
            return COOLDOWN_OVERLOADED_S
        return 0  # 400/401/403: request- or key-specific
    if isinstance(exc, (asyncio.TimeoutError, OSError)):
        return COOLDOWN_OVERLOADED_S
    name = type(exc).__name__
    if isinstance(exc, OpenAIError) and any(k in name for k in ("Connection", "Timeout")):
        return COOLDOWN_OVERLOADED_S
    return 0


def _describe_error(exc: BaseException) -> str:
    code = _status_code(exc)
    if code is not None:
        return f"HTTP {code}"
    if isinstance(exc, asyncio.TimeoutError):
        return "timeout"
    name = type(exc).__name__
    if isinstance(exc, OSError) or any(k in name for k in ("Connect", "Timeout", "Network", "Transport")):
        return f"network {name}"
    return name
