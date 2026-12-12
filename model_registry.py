"""Registry of user-selectable models.

Models are configured with the ``MODELS`` env var as ``alias=openrouter_id`` pairs.
At startup the OpenRouter catalog fills in display names, prices and accepted
inputs (image / audio / pdf). Models whose ID starts with ``google/gemini`` are
also called natively through the Gemini API (free tier / Cloud credits) when the
key can see them; OpenRouter is then only their backup route.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

DEFAULT_MODELS = (
    "minimax=minimax/minimax-m4,"
    "flash=google/gemini-3.8-flash,"
    "deepseek=deepseek/deepseek-v4.1-flash-1017,"
    "qwen=qwen/qwen4-35b-a3b"
)

# What each known model is best for and a rough 1–5 "smartness" score, shown by /models.
# Models missing here are listed without a description.
MODEL_PROFILES: dict[str, tuple[str, int]] = {
    "minimax/minimax-m4": ("Сложные задачи, доказательства, многошаговые выкладки; понимает фото", 5),
    "google/gemini-3.8-flash": ("Фото и рукописи, альбомы конспектов, голосовые и PDF", 4),
    "deepseek/deepseek-v4.1-flash-1017": ("Конспекты и объяснение теории, типовые задачи — быстро", 3),
    "qwen/qwen4-35b-a3b": ("Простые и типовые задачи, быстрые ответы", 2),
    "deepseek/deepseek-v4-pro-0813": ("Сложные задачи и доказательства (только текст)", 5),
}
# Last-resort free router, used internally when every configured model failed.
FREE_FALLBACK_ID = "openrouter/free"

_ALIAS_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,31}$")
_FLAG_RE = re.compile(r"^\s*@([A-Za-z0-9_.-]+)\b\s*", re.DOTALL)


@dataclass
class ModelSpec:
    alias: str
    model_id: str
    title: str
    inputs: set[str] = field(default_factory=set)  # subset of {"image", "audio", "pdf"}
    price_in: float | None = None   # USD per 1M input tokens (OpenRouter)
    price_out: float | None = None  # USD per 1M output tokens (OpenRouter)
    on_openrouter: bool = True      # present in the OpenRouter catalog
    native: bool = False            # callable directly through the Gemini API

    @property
    def gemini_id(self) -> str | None:
        if self.model_id.startswith("google/gemini"):
            return self.model_id.removeprefix("google/")
        return None

    def accepts(self, kinds: set[str]) -> bool:
        return kinds <= self.inputs

    @property
    def usable(self) -> bool:
        return self.on_openrouter or self.native

    @property
    def purpose(self) -> str | None:
        profile = MODEL_PROFILES.get(self.model_id)
        return profile[0] if profile else None

    @property
    def smartness(self) -> int | None:
        profile = MODEL_PROFILES.get(self.model_id)
        return profile[1] if profile else None


def _guess_inputs(model_id: str) -> set[str]:
    """Best guess until the catalog answers: Gemini is fully multimodal, others take images."""
    return {"image", "audio", "pdf"} if model_id.startswith("google/gemini") else {"image"}


class ModelRegistry:
    def __init__(self, spec: str | None = None) -> None:
        self._models: dict[str, ModelSpec] = {}
        for chunk in (spec or DEFAULT_MODELS).split(","):
            chunk = chunk.strip()
            if not chunk:
                continue
            alias, sep, model_id = chunk.partition("=")
            alias, model_id = alias.strip().lower(), model_id.strip()
            if not sep or not model_id or not _ALIAS_RE.match(alias):
                logger.warning("Ignoring bad MODELS entry %r (expected alias=provider/model)", chunk)
                continue
            self._models[alias] = ModelSpec(
                alias=alias, model_id=model_id, title=model_id.split("/")[-1], inputs=_guess_inputs(model_id),
            )
        if not self._models:
            raise RuntimeError("MODELS contains no valid entries")
        self.free_fallback = ModelSpec(
            alias="free", model_id=FREE_FALLBACK_ID, title="OpenRouter Free", inputs={"image"},
        )

    # ------------------------------------------------------------ lookups

    def get(self, alias: str | None) -> ModelSpec | None:
        return self._models.get((alias or "").lower().lstrip("@"))

    def all(self) -> list[ModelSpec]:
        return list(self._models.values())

    @property
    def aliases(self) -> list[str]:
        return list(self._models)

    def split_flag(self, text: str | None) -> tuple[str | None, str, str | None]:
        """Extract a leading ``@alias`` flag.

        Returns ``(alias, rest_of_text, unknown)``: ``unknown`` is set when the text
        starts with ``@something`` that is not a configured model.
        """
        text = text or ""
        match = _FLAG_RE.match(text)
        if not match:
            return None, text.strip(), None
        word = match.group(1).lower()
        if word in self._models:
            return word, text[match.end():].strip(), None
        return None, text.strip(), word

    # ------------------------------------------------------------ catalog

    def apply_openrouter_catalog(self, catalog: dict[str, object]) -> None:
        for spec in [*self._models.values(), self.free_fallback]:
            entry = catalog.get(spec.model_id)
            if entry is None:
                spec.on_openrouter = False
                continue
            spec.on_openrouter = True
            name = getattr(entry, "name", None)
            if isinstance(name, str) and name:
                spec.title = name.split(": ", 1)[-1]  # "Google: Gemini 3.8 Flash" -> "Gemini 3.8 Flash"
            arch = getattr(entry, "architecture", None)
            if isinstance(arch, dict):
                mods = set(arch.get("input_modalities") or [])
                spec.inputs = {k for k in ("image", "audio") if k in mods} | ({"pdf"} if "file" in mods else set())
            pricing = getattr(entry, "pricing", None)
            if isinstance(pricing, dict):
                try:
                    spec.price_in = float(pricing.get("prompt", 0)) * 1e6
                    spec.price_out = float(pricing.get("completion", 0)) * 1e6
                except (TypeError, ValueError):
                    pass

    def apply_gemini_catalog(self, available_ids: set[str]) -> None:
        for spec in self._models.values():
            spec.native = bool(spec.gemini_id and spec.gemini_id in available_ids)
            if spec.native and not spec.on_openrouter:
                spec.inputs = _guess_inputs(spec.model_id)

    def describe(self) -> str:
        return ", ".join(
            f"{s.alias}={s.model_id}[{'native+' if s.native else ''}{'OR' if s.on_openrouter else '-'}"
            f" {'/'.join(sorted(s.inputs)) or 'text'}]"
            for s in self._models.values()
        )


def media_kind(mime_type: str) -> str:
    if mime_type.startswith("image/"):
        return "image"
    if mime_type.startswith("audio/"):
        return "audio"
    return "pdf"
