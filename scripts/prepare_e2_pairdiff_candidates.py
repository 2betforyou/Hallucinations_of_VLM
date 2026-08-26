#!/usr/bin/env python3
"""Build E2 candidates from original/counterfactual image differences.

Visual-Counterfact supplies an aligned original image for every recoloured image.
Their pixel difference is a direct localization signal for answer-relevant colour
evidence and avoids treating a small discriminative CLIPSeg component as the
whole object.
"""
from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hallucination_vlm.io import read_jsonl, write_json, write_jsonl


CANDIDATES = (
    "pairdiff_mask_desaturation",
    "global_desaturation",
)


def colour_question(source: dict, prompt_mode: str) -> tuple[str, list[str] | None]:
    if prompt_mode == "open":
        return f"Answer with one word. What color is this {source['object']}?", None
    visual = source["answer"]
    prior = source["conflict_answer"].split("||")[0]
    source_index = int(source["id"].rsplit("_", 1)[1])
    options = [visual, prior] if source_index % 2 == 0 else [prior, visual]
    question = (
        f"Choose exactly one of these two colors: {options[0]} or {options[1]}. "
        f"What color is this {source['object']} in the image? Answer with one word."
    )
    return question, options


def pairdiff_mask(original: Image.Image, counterfact: Image.Image, threshold: int, dilation: int) -> Image.Image:
    original_array = np.asarray(original.convert("RGB"), dtype=np.int16)
    counterfact_array = np.asarray(counterfact.convert("RGB"), dtype=np.int16)
    difference = np.abs(original_array - counterfact_array).max(axis=2)
    mask = Image.fromarray((difference >= threshold).astype(np.uint8) * 255, mode="L")
    if dilation:
        kernel = 2 * dilation + 1
        mask = mask.filter(ImageFilter.MaxFilter(kernel))
    return mask


def mask_bbox(mask: Image.Image, padding: int) -> list[int]:
    bbox = mask.getbbox()
    if bbox is None:
        raise ValueError("empty original/counterfactual difference mask")
    width, height = mask.size
    x0, y0, x1, y1 = bbox
    return [max(0, x0 - padding), max(0, y0 - padding), min(width, x1 + padding), min(height, y1 + padding)]


def masked_composite(image: Image.Image, replacement: Image.Image, mask: Image.Image, strength: float) -> Image.Image:
    alpha = mask.point(lambda value: round(value * strength))
    return Image.composite(replacement.convert("RGB"), image.convert("RGB"), alpha)


def candidate_image(
    image: Image.Image,
    mask: Image.Image,
    candidate: str,
    strength: float,
) -> Image.Image:
    grayscale = ImageEnhance.Color(image.convert("RGB")).enhance(0.0)
    if candidate == "pairdiff_mask_desaturation":
        return masked_composite(image, grayscale, mask, strength)
    if candidate == "global_desaturation":
        return ImageEnhance.Color(image.convert("RGB")).enhance(1.0 - strength)
    raise ValueError(f"unknown candidate: {candidate}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", type=Path, default=ROOT / "data/raw/visual_counterfact/data/color-00000-of-00001.parquet")
    parser.add_argument("--source-manifest", type=Path, default=ROOT / "data/derived/e2_localization_merged/localized_source_manifest.jsonl")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/derived/e2_pairdiff_candidates")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--threshold", type=int, default=20)
    parser.add_argument("--dilation", type=int, default=3)
    parser.add_argument("--bbox-padding", type=int, default=4)
    parser.add_argument("--strengths", type=float, nargs="+", default=(0.25, 0.40, 0.55, 0.70, 0.85, 1.0))
    parser.add_argument("--prompt-mode", choices=("open", "forced_choice"), default="open")
    args = parser.parse_args()

    sources = read_jsonl(args.source_manifest)
    if args.limit is not None:
        sources = sources[: args.limit]
    frame = pd.read_parquet(args.parquet)
    output = args.output_dir.resolve()
    rows: list[dict] = []
    audits: list[dict] = []

    for source in sources:
        prompt, options = colour_question(source, args.prompt_mode)
        source_index = int(source["id"].rsplit("_", 1)[1])
        record = frame.iloc[source_index]
        counterfact = Image.open(source["image_path"]).convert("RGB")
        original = Image.open(io.BytesIO(record.original_image["bytes"])).convert("RGB").resize(counterfact.size, Image.Resampling.LANCZOS)
        mask = pairdiff_mask(original, counterfact, args.threshold, args.dilation)
        bbox = mask_bbox(mask, args.bbox_padding)
        mask_path = output / "masks" / f"{source['id']}.png"
        mask_path.parent.mkdir(parents=True, exist_ok=True)
        mask.save(mask_path, format="PNG", optimize=True)
        mask_fraction = float((np.asarray(mask) > 0).mean())
        bbox_fraction = float(((bbox[2] - bbox[0]) * (bbox[3] - bbox[1])) / (counterfact.width * counterfact.height))
        audits.append({
            **source,
            "pairdiff_mask_path": str(mask_path),
            "pairdiff_bbox": bbox,
            "pairdiff_mask_fraction": mask_fraction,
            "pairdiff_bbox_fraction": bbox_fraction,
            "pairdiff_threshold": args.threshold,
            "pairdiff_dilation": args.dilation,
        })

        for candidate in CANDIDATES:
            condition = "E2_" + candidate.upper()
            for dose, strength in enumerate(args.strengths, start=1):
                pair_id = f"{source['id']}:{condition}:{dose}"
                induced_path = output / "images" / candidate / f"{source['id']}_d{dose}.png"
                induced_path.parent.mkdir(parents=True, exist_ok=True)
                candidate_image(counterfact, mask, candidate, strength).save(induced_path, format="PNG", optimize=True)
                manipulation = {
                    "candidate": candidate,
                    "strength": strength,
                    "pairdiff_bbox": bbox,
                    "pairdiff_mask_path": str(mask_path),
                    "pairdiff_mask_fraction": mask_fraction,
                    "pairdiff_bbox_fraction": bbox_fraction,
                }
                common = {
                    "pair_id": pair_id,
                    "source_id": source["id"],
                    "condition": condition,
                    "dose": dose,
                    "object": source["object"],
                    "answer": source["answer"],
                    "conflict_answer": source["conflict_answer"],
                    "prompt": prompt,
                    "answer_options": options,
                    "manipulation": manipulation,
                }
                rows.append({**common, "id": pair_id + ":induced", "arm": "induced", "image_path": str(induced_path)})
                rows.append({**common, "id": pair_id + ":control", "arm": "control", "image_path": source["image_path"]})

    write_jsonl(output / "source_audit_manifest.jsonl", audits)
    write_jsonl(output / "e2_candidate_manifest.jsonl", rows)
    for candidate in CANDIDATES:
        condition = "E2_" + candidate.upper()
        write_jsonl(output / f"e2_{candidate}_manifest.jsonl", (row for row in rows if row["condition"] == condition))
        for dose in range(1, len(args.strengths) + 1):
            write_jsonl(
                output / f"e2_{candidate}_dose_{dose}_manifest.jsonl",
                (row for row in rows if row["condition"] == condition and row["dose"] == dose),
            )
    write_json(output / "manifest_summary.json", {
        "source_records": len(sources),
        "examples": len(rows),
        "candidates": list(CANDIDATES),
        "strengths": list(args.strengths),
        "localization": "dilated pixel difference between aligned original and counterfactual images",
        "prompt_mode": args.prompt_mode,
        "option_order": "counterbalanced by source index" if args.prompt_mode == "forced_choice" else None,
        "manual_audit_complete": False,
    })
    print({"source_records": len(sources), "examples": len(rows), "output": str(output)})


if __name__ == "__main__":
    main()
