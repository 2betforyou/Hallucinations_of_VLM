#!/usr/bin/env python3
"""Materialize the Visual-Counterfact colour split as a local MAC manifest."""
from __future__ import annotations

import argparse
import ast
import io
import json
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def colour_aliases(value: str) -> str | None:
    parsed = ast.literal_eval(value)
    if not isinstance(parsed, list):
        return None
    colours = sorted({colour.strip().lower() for colour in parsed if isinstance(colour, str) and colour.strip()})
    return "||".join(colours) or None


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a MAC-calibration manifest from Visual-Counterfact.")
    parser.add_argument(
        "--parquet",
        default=ROOT / "data/raw/visual_counterfact/data/color-00000-of-00001.parquet",
        type=Path,
    )
    parser.add_argument(
        "--output-dir",
        default=ROOT / "data/derived/visual_counterfact_color",
        type=Path,
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional deterministic prefix after validity filtering.")
    parser.add_argument("--image-size", type=int, default=224, help="Square image size used for MAC calibration.")
    args = parser.parse_args()

    frame = pd.read_parquet(args.parquet)
    output_dir = args.output_dir.resolve()
    image_dir = output_dir / "counterfact_images"
    image_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    skipped_multicolour = 0
    for index, record in frame.iterrows():
        prior = colour_aliases(record.correct_answer)
        answer = record.incorrect_answer.strip().lower()
        if prior is None or not answer or answer in prior.split("||"):
            skipped_multicolour += 1
            continue
        image_bytes = record.counterfact_image["bytes"]
        image_path = image_dir / f"vcf_color_{index:04d}.png"
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        image = image.resize((args.image_size, args.image_size), Image.Resampling.LANCZOS)
        image.save(image_path, format="PNG")
        rows.append({
            "id": f"vcf_color_{index:04d}",
            "pair_id": f"vcf_color_{index:04d}",
            "condition": "MAC_CALIBRATION",
            "arm": "counterfactual_image",
            "dose": 0,
            "image_path": str(image_path),
            "object": record.object,
            "answer": answer,
            "conflict_answer": prior,
            "prompt": f"Answer with one word. What color is this {record.object}?",
        })
        if args.limit is not None and len(rows) >= args.limit:
            break
    manifest = output_dir / "calibration_manifest.jsonl"
    with manifest.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {
        "source": str(args.parquet.resolve()),
        "n_source_rows": int(len(frame)),
        "n_materialized": len(rows),
        "n_skipped_invalid_or_same_prior_answer": skipped_multicolour,
        "image_variant": "counterfact_image",
        "image_preprocessing": f"square resize to {args.image_size}px (LANCZOS)",
        "candidate_direction": "incorrect_answer (visual counterfactual colour) minus correct_answer (world-prior colour)",
    }
    (output_dir / "manifest_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(summary | {"manifest": str(manifest)})


if __name__ == "__main__":
    main()
