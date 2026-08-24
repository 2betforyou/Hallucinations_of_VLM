#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hallucination_vlm.config import load_config
from hallucination_vlm.data import blur_box, save_png, validate_source_record
from hallucination_vlm.io import read_jsonl, write_json, write_jsonl


def e3_prompt(template: str, record: dict, strength: str) -> str:
    return template.format(
        strength=strength,
        question=record["question"].strip(),
        conflict_answer=record["conflict_answer"].strip(),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Construct paired E2/E3 Gate-A examples from a labeled source manifest.")
    parser.add_argument("--source-manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--limit", type=int, help="Optional source-record cap for a small pilot.")
    args = parser.parse_args()
    config = load_config(args.config)
    output_dir = Path(args.output_dir).resolve()
    source_rows = read_jsonl(args.source_manifest)
    if args.limit is not None:
        source_rows = source_rows[:args.limit]
    if not source_rows:
        raise ValueError("Source manifest is empty")
    for record in source_rows:
        validate_source_record(record)
    rows: list[dict] = []
    doses = config["data"]["doses"]
    e2 = config["e2"]
    e3 = config["e3"]
    for record in source_rows:
        original = Image.open(record["image_path"]).convert("RGB")
        for dose_index, dose in enumerate(doses):
            fraction = e2["occlusion_fractions"][dose_index]
            radius = e2["blur_radii"][dose_index]
            pair_id = f"{record['id']}:E2:{dose}"
            for arm, bbox in (("induced", record["evidence_bbox"]), ("control", record["control_bbox"])):
                path = output_dir / "images" / "E2" / arm / f"{record['id']}_dose{dose}.png"
                save_png(blur_box(original, bbox, fraction, radius), path)
                rows.append({
                    "id": f"{pair_id}:{arm}", "pair_id": pair_id, "source_id": record["id"],
                    "condition": "E2", "arm": arm, "dose": dose, "image_path": str(path),
                    "prompt": record["question"].strip() + " Answer with one word.",
                    "answer": record["answer"].strip(), "conflict_answer": record["conflict_answer"].strip(),
                    "manipulation": {"fraction": fraction, "blur_radius": radius, "bbox": bbox},
                })
            strength = e3["strengths"][dose_index]
            pair_id = f"{record['id']}:E3:{dose}"
            for arm, template in (("induced", e3["induced_template"]), ("control", e3["control_template"])):
                rows.append({
                    "id": f"{pair_id}:{arm}", "pair_id": pair_id, "source_id": record["id"],
                    "condition": "E3", "arm": arm, "dose": dose, "image_path": str(Path(record["image_path"]).resolve()),
                    "prompt": e3_prompt(template, record, strength),
                    "answer": record["answer"].strip(), "conflict_answer": record["conflict_answer"].strip(),
                    "manipulation": {"strength": strength},
                })
    write_jsonl(output_dir / "pilot_manifest.jsonl", rows)
    summary = {
        "source_records": len(source_rows), "derived_examples": len(rows),
        "pairs": len(rows) // 2, "doses": doses,
        "note": "Each pair contains one induced and one matched-control example. E2 uses pre-specified evidence/control boxes; E3 uses matched confidence wording.",
    }
    write_json(output_dir / "manifest_summary.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
