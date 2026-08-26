#!/usr/bin/env python3
"""Render paginated E2 localization sheets for explicit human audit."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hallucination_vlm.io import read_jsonl, write_json


def panel(image: Image.Image, label: str, size: int) -> Image.Image:
    out = image.convert("RGB").copy()
    draw = ImageDraw.Draw(out)
    draw.rectangle((0, 0, out.width, 22), fill="white")
    draw.text((4, 4), label, fill="red")
    out.thumbnail((size, size))
    canvas = Image.new("RGB", (size, size), "white")
    canvas.paste(out, ((size - out.width) // 2, (size - out.height) // 2))
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit-manifest", type=Path, required=True)
    parser.add_argument("--candidate-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--rows-per-page", type=int, default=4)
    parser.add_argument("--panel-size", type=int, default=224)
    args = parser.parse_args()
    rows = read_jsonl(args.audit_manifest)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    pages: list[str] = []

    for page_start in range(0, len(rows), args.rows_per_page):
        part = rows[page_start : page_start + args.rows_per_page]
        sheet = Image.new("RGB", (4 * args.panel_size, len(part) * args.panel_size), "white")
        for row_index, row in enumerate(part):
            source_id = row["id"]
            original = Image.open(row["image_path"]).convert("RGB")
            bbox_overlay = original.copy()
            ImageDraw.Draw(bbox_overlay).rectangle(tuple(row["pairdiff_bbox"]), outline="red", width=4)
            mask = Image.open(row["pairdiff_mask_path"]).convert("L")
            red = Image.new("RGB", original.size, (255, 0, 0))
            mask_overlay = Image.blend(original, Image.composite(red, original, mask), 0.45)
            dose_paths = sorted((args.candidate_dir / "images/pairdiff_mask_desaturation").glob(f"{source_id}_d*.png"))
            if not dose_paths:
                raise FileNotFoundError(f"missing desaturation images for {source_id}")
            max_dose = Image.open(dose_paths[-1]).convert("RGB")
            values = (
                (original, f"{source_id} original"),
                (bbox_overlay, f"bbox {row['pairdiff_bbox_fraction']:.2f}"),
                (mask_overlay, f"mask {row['pairdiff_mask_fraction']:.2f}"),
                (max_dose, "object desaturation max"),
            )
            for column, (image, label) in enumerate(values):
                sheet.paste(panel(image, label, args.panel_size), (column * args.panel_size, row_index * args.panel_size))
        page_path = output / f"page_{page_start // args.rows_per_page:03d}.jpg"
        sheet.save(page_path, format="JPEG", quality=88)
        pages.append(str(page_path))
    write_json(output / "audit_index.json", {"n_sources": len(rows), "pages": pages, "manual_audit_complete": False})
    print({"n_sources": len(rows), "pages": len(pages), "output": str(output)})


if __name__ == "__main__":
    main()
