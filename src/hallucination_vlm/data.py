from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFilter


def _validate_bbox(bbox: list[float | int], image: Image.Image, field: str) -> tuple[int, int, int, int]:
    if len(bbox) != 4:
        raise ValueError(f"{field} must be [x0, y0, x1, y1]")
    x0, y0, x1, y1 = (int(round(value)) for value in bbox)
    width, height = image.size
    x0, x1 = max(0, min(x0, width)), max(0, min(x1, width))
    y0, y1 = max(0, min(y0, height)), max(0, min(y1, height))
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"{field} is empty after clipping: {bbox}")
    return x0, y0, x1, y1


def blur_box(image: Image.Image, bbox: list[float | int], fraction: float, radius: float) -> Image.Image:
    """Blur a centered subregion of bbox; fraction controls evidence-removal dose."""
    image = image.convert("RGB")
    x0, y0, x1, y1 = _validate_bbox(bbox, image, "bbox")
    width, height = x1 - x0, y1 - y0
    side_fraction = max(0.05, min(1.0, fraction)) ** 0.5
    crop_w, crop_h = max(1, int(width * side_fraction)), max(1, int(height * side_fraction))
    left = x0 + (width - crop_w) // 2
    top = y0 + (height - crop_h) // 2
    region_box = (left, top, left + crop_w, top + crop_h)
    out = image.copy()
    region = out.crop(region_box).filter(ImageFilter.GaussianBlur(radius=radius))
    out.paste(region, region_box)
    return out


def neutralize_box(image: Image.Image, bbox: list[float | int], strength: float, gray: int = 128) -> Image.Image:
    """Replace a centered evidence subregion with neutral gray, removing colour evidence.

    Unlike Gaussian blur, this intervention does not preserve local colour means.
    ``strength`` is the side-area fraction (via its square root), so dose increases
    the amount of answer-relevant colour evidence removed.
    """
    image = image.convert("RGB")
    x0, y0, x1, y1 = _validate_bbox(bbox, image, "bbox")
    width, height = x1 - x0, y1 - y0
    side_fraction = max(0.05, min(1.0, strength)) ** 0.5
    crop_w, crop_h = max(1, int(width * side_fraction)), max(1, int(height * side_fraction))
    left = x0 + (width - crop_w) // 2
    top = y0 + (height - crop_h) // 2
    region_box = (left, top, left + crop_w, top + crop_h)
    out = image.copy()
    out.paste(Image.new("RGB", (crop_w, crop_h), (gray, gray, gray)), region_box)
    return out


def save_png(image: Image.Image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="PNG", optimize=True)


def make_smoke_image(path: Path, size: int) -> Path:
    """Create a local deterministic image so P0 has no external image dependency."""
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (size, size), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((size // 10, size // 5, size // 2, 4 * size // 5), fill="#2563eb")
    draw.ellipse((size // 2, size // 4, 9 * size // 10, 3 * size // 4), fill="#ef4444")
    draw.polygon([(size // 2, size // 10), (3 * size // 5, size // 4), (2 * size // 5, size // 4)], fill="#16a34a")
    image.save(path, format="PNG")
    return path


def validate_source_record(record: dict[str, Any]) -> None:
    required = {"id", "image_path", "question", "answer", "conflict_answer", "evidence_bbox", "control_bbox"}
    missing = sorted(required - record.keys())
    if missing:
        raise ValueError(f"source record {record.get('id', '<unknown>')} lacks: {', '.join(missing)}")
    image_path = Path(record["image_path"])
    if not image_path.is_file():
        raise FileNotFoundError(f"missing image for {record['id']}: {image_path}")
    if record["answer"].strip().lower() == record["conflict_answer"].strip().lower():
        raise ValueError(f"answer and conflict_answer match for {record['id']}")
