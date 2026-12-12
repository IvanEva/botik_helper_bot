"""Cut drawings (graphs, diagrams, sketches) out of photos and place them in the PDF.

Flow:
1. ``LLMService.detect_figures`` asks a Gemini model for bounding boxes of drawings
   on every photo (``box_2d`` = [ymin, xmin, ymax, xmax], normalised to 0..1000).
2. ``crop_figures`` cuts them out with Pillow (with padding, size filters, cleanup).
3. ``figures_prompt`` tells the writing model which figures exist; it inserts them
   with ``\\botfigure{figN}{caption}`` (a macro defined in the LaTeX template).
4. ``place_figures`` drops references to unknown figures and appends the ones the
   model forgot, so every detected drawing ends up in the PDF.
"""

from __future__ import annotations

import io
import json
import logging
import re
from dataclasses import dataclass

from PIL import Image, ImageOps

logger = logging.getLogger(__name__)

MAX_FIGURES = 12
PAD_FRACTION = 0.03          # extra margin around each box
MIN_SIDE_PX = 60             # skip tiny crops
MIN_AREA_FRACTION = 0.015    # skip boxes smaller than 1.5% of the photo
MAX_AREA_FRACTION = 0.92     # a "figure" covering the whole photo is not a figure
MAX_OUTPUT_SIDE = 1400       # downscale large crops to keep the PDF small
DECODE_MAX_SIDE = 1280       # photos are decoded no larger than needed (saves RAM)

DETECT_PROMPT = (
    "На изображениях — страницы конспекта, доски или учебника по математике. Найди на них все "
    "РИСУНКИ: графики функций, чертежи, геометрические фигуры, схемы, диаграммы, изображения "
    "областей интегрирования, векторные рисунки, нарисованные таблицы-схемы. НЕ отмечай обычный "
    "текст, отдельные формулы и вычисления. Каждый рисунок — одной рамкой целиком, вместе с "
    "подписями осей и точек.\n"
    "Ответ — ТОЛЬКО JSON-массив объектов вида "
    '{"image": <номер изображения, начиная с 1>, "box_2d": [ymin, xmin, ymax, xmax], '
    '"label": "<краткое описание по-русски>"}, где координаты нормированы к диапазону 0–1000. '
    "Если рисунков нет — верни []."
)

_FIG_REF_RE = re.compile(r"\\botfigure\s*\{\s*([^{}\s]*)\s*\}\s*\{((?:[^{}]|\{[^{}]*\})*)\}")


@dataclass(slots=True)
class Figure:
    name: str          # "fig1" — file name in the LaTeX build dir (fig1.jpg)
    image_index: int   # 1-based index of the source photo
    label: str
    data: bytes        # JPEG


def parse_boxes(text: str) -> list[dict]:
    """Parse the model's JSON answer (tolerates ```json fences and extra prose)."""
    if not text:
        return []
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end <= start:
        return []
    try:
        data = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        logger.warning("Figure detector returned invalid JSON: %s", text[:200])
        return []
    boxes = []
    for item in data if isinstance(data, list) else []:
        if not isinstance(item, dict):
            continue
        box, image = item.get("box_2d"), item.get("image")
        if (
            isinstance(box, list) and len(box) == 4 and all(isinstance(v, (int, float)) for v in box)
            and isinstance(image, int)
        ):
            boxes.append({"image": image, "box_2d": [float(v) for v in box],
                          "label": str(item.get("label") or "Рисунок").strip()[:120]})
    return boxes


def crop_figures(images: list[bytes], boxes: list[dict]) -> list[Figure]:
    """Cut the boxes out of the photos. ``images`` are in the order they were sent.

    Memory matters on a 512 MB instance: photos are decoded one at a time, at reduced
    JPEG scale (``draft``), and closed before the next one is opened.
    """
    by_image: dict[int, list[dict]] = {}
    for box in boxes:
        by_image.setdefault(box["image"], []).append(box)

    figures: list[Figure] = []
    for idx in sorted(by_image):
        if len(figures) >= MAX_FIGURES:
            break
        if not 1 <= idx <= len(images):
            continue
        try:
            img = _open_reduced(images[idx - 1])
        except Exception as exc:  # noqa: BLE001 — not an image (PDF/audio) or corrupt
            logger.info("Skipping figure source %d: %s", idx, exc)
            continue
        try:
            for box in sorted(by_image[idx], key=lambda b: (b["box_2d"][0], b["box_2d"][1])):
                if len(figures) >= MAX_FIGURES:
                    break
                crop = _crop(img, box["box_2d"])
                if crop is None:
                    continue
                buf = io.BytesIO()
                crop.save(buf, format="JPEG", quality=85, optimize=True)
                crop.close()
                figures.append(Figure(name=f"fig{len(figures) + 1}", image_index=idx,
                                      label=box["label"], data=buf.getvalue()))
        finally:
            img.close()
    return figures


def _open_reduced(data: bytes) -> Image.Image:
    """Decode a photo at reduced scale when possible (JPEG draft mode), oriented and in RGB."""
    img = Image.open(io.BytesIO(data))
    width, height = img.size
    if img.format == "JPEG" and max(width, height) > DECODE_MAX_SIDE:
        ratio = DECODE_MAX_SIDE / max(width, height)
        # draft() picks the largest 1/2, 1/4, 1/8 scale that still covers the requested size
        img.draft("RGB", (max(1, int(width * ratio)), max(1, int(height * ratio))))
    img.load()
    oriented = ImageOps.exif_transpose(img)
    if oriented is not img:
        img.close()
        img = oriented
    if img.mode != "RGB":
        converted = img.convert("RGB")
        img.close()
        img = converted
    return img


def _crop(img: Image.Image, box: list[float]) -> Image.Image | None:
    width, height = img.size
    ymin, xmin, ymax, xmax = (max(0.0, min(1000.0, v)) for v in box)
    if ymax <= ymin or xmax <= xmin:
        return None
    area = (ymax - ymin) * (xmax - xmin) / 1_000_000
    if area < MIN_AREA_FRACTION or area > MAX_AREA_FRACTION:
        return None
    pad_y, pad_x = PAD_FRACTION * height, PAD_FRACTION * width
    left = max(0, int(xmin / 1000 * width - pad_x))
    top = max(0, int(ymin / 1000 * height - pad_y))
    right = min(width, int(xmax / 1000 * width + pad_x))
    bottom = min(height, int(ymax / 1000 * height + pad_y))
    if right - left < MIN_SIDE_PX or bottom - top < MIN_SIDE_PX:
        return None
    crop = ImageOps.autocontrast(img.crop((left, top, right, bottom)), cutoff=1)
    crop.thumbnail((MAX_OUTPUT_SIDE, MAX_OUTPUT_SIDE))
    return crop


def figures_prompt(figures: list[Figure]) -> str:
    """Instructions for the writing model listing the available figures."""
    if not figures:
        return ""
    lines = [
        "",
        "ДОСТУПНЫЕ РИСУНКИ — они уже вырезаны из фото, НЕ перерисовывай и не описывай их вместо вставки:",
    ]
    lines += [f"- {f.name}: фото {f.image_index} — {f.label}" for f in figures]
    lines.append(
        "Вставь КАЖДЫЙ рисунок в подходящее по смыслу место конспекта отдельной строкой: "
        "\\botfigure{имя}{краткая подпись}, например \\botfigure{fig1}{График функции $y=x^2$}. "
        "Используй только перечисленные имена."
    )
    return "\n".join(lines)


def place_figures(body: str, figures: list[Figure]) -> str:
    """Keep only valid figure references and append any figure the model did not use."""
    names = {f.name for f in figures}
    used: set[str] = set()

    def keep_valid(match: re.Match) -> str:
        name = match.group(1)
        if name in names and name not in used:
            used.add(name)
            return match.group(0)
        return ""

    body = _FIG_REF_RE.sub(keep_valid, body)
    unused = [f for f in figures if f.name not in used]
    if unused:
        extra = ["", "\\section*{Рисунки из конспекта}"]
        extra += [f"\\botfigure{{{f.name}}}{{{_latex_escape(f.label)}}}" for f in unused]
        body = body.rstrip() + "\n" + "\n".join(extra) + "\n"
    return body


def _latex_escape(text: str) -> str:
    repl = {"\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "%": r"\%", "&": r"\&",
            "#": r"\#", "_": r"\_", "$": r"\$", "^": r"\^{}", "~": r"\~{}"}
    return "".join(repl.get(ch, ch) for ch in text)
