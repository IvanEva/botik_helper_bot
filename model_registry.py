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

# OpenRouter can turn PDFs into text for models that cannot read files themselves
# ("file-parser" plugin). "pdf-text" is free but needs a text layer; "mistral-ocr"
# also reads scans (paid per page). "off" disables it.
PDF_PARSER_ENGINES = ("pdf-text", "mistral-ocr", "off")
DEFAULT_PDF_PARSER = "pdf-text"

# Media kinds: "image", "audio", "pdf" (has a text layer), "pdf_scan" (image-only PDF).
KIND_NAMES = {"image": "фото", "audio": "аудио", "pdf": "PDF", "pdf_scan": "сканы PDF"}

_ALIAS_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,31}$")
_FLAG_RE = re.compile(r"^\s*@([A-Za-z0-9_.-]+)\b\s*", re.DOTALL)


@dataclass
class ModelSpec:
    alias: str
    model_id: str
    title: str
    inputs: set[str] = field(default_factory=set)  # native inputs: image / audio / pdf / pdf_scan
    price_in: float | None = None   # USD per 1M input tokens (OpenRouter)
    price_out: float | None = None  # USD per 1M output tokens (OpenRouter)
    on_openrouter: bool = True      # present in the OpenRouter catalog
    native: bool = False            # callable directly through the Gemini API
    pdf_parser: str = "off"         # OpenRouter PDF engine used when the model can't read PDFs natively

    @property
    def gemini_id(self) -> str | None:
        if self.model_id.startswith("google/gemini"):
            return self.model_id.removeprefix("google/")
        return None

    @property
    def parsed_pdf_kinds(self) -> set[str]:
        """PDF kinds this model gets through OpenRouter's parser (not natively)."""
        if not self.on_openrouter or self.pdf_parser == "off" or "pdf" in self.inputs:
            return set()
        return {"pdf", "pdf_scan"} if self.pdf_parser == "mistral-ocr" else {"pdf"}

    @property
    def effective_inputs(self) -> set[str]:
        return self.inputs | self.parsed_pdf_kinds

    def accepts(self, kinds: set[str]) -> bool:
        return kinds <= self.effective_inputs

    def needs_pdf_parser(self, kinds: set[str]) -> bool:
        return bool(kinds & self.parsed_pdf_kinds)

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
    return {"image", "audio", "pdf", "pdf_scan"} if model_id.startswith("google/gemini") else {"image"}


class ModelRegistry:
    def __init__(self, spec: str | None = None, pdf_parser: str = DEFAULT_PDF_PARSER) -> None:
        if pdf_parser not in PDF_PARSER_ENGINES:
            logger.warning("Unknown PDF_PARSER %r, using %r", pdf_parser, DEFAULT_PDF_PARSER)
            pdf_parser = DEFAULT_PDF_PARSER
        self.pdf_parser = pdf_parser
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
                pdf_parser=pdf_parser,
            )
        if not self._models:
            raise RuntimeError("MODELS contains no valid entries")
        self.free_fallback = ModelSpec(
            alias="free", model_id=FREE_FALLBACK_ID, title="OpenRouter Free", inputs={"image"},
            pdf_parser=pdf_parser,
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
                native_pdf = {"pdf", "pdf_scan"} if "file" in mods else set()
                spec.inputs = {k for k in ("image", "audio") if k in mods} | native_pdf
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
            f" {'/'.join(sorted(s.inputs)) or 'text'}{'+pdf:' + s.pdf_parser if s.parsed_pdf_kinds else ''}]"
            for s in self._models.values()
        )


def media_kind(mime_type: str, data: bytes | None = None) -> str:
    """Kind of an attachment; with ``data`` a PDF without fonts is classed as a scan."""
    if mime_type.startswith("image/"):
        return "image"
    if mime_type.startswith("audio/"):
        return "audio"
    if data is not None and not pdf_has_text(data):
        return "pdf_scan"
    return "pdf"


def pdf_has_text(data: bytes) -> bool:
    """Cheap heuristic: PDFs with a text layer reference fonts; pure scans usually don't.

    PDFs that hide their font dictionaries in compressed object streams look like
    scans here — that only means they go to a model that reads PDFs natively.
    """
    return b"/Font" in data
