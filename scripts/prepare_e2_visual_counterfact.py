#!/usr/bin/env python3
"""Create paired local-evidence degradation E2 examples from audited boxes."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hallucination_vlm.config import load_config
from hallucination_vlm.data import neutralize_box, save_png
from hallucination_vlm.io import read_jsonl, write_json, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-manifest", default=ROOT / "data/derived/e2_localization_merged/localized_source_manifest.jsonl")
    parser.add_argument("--output-dir", default=ROOT / "data/derived/e2_visual_counterfact")
    parser.add_argument("--config", default=ROOT / "configs/mac_calibration_qwen2vl7b.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    rows = []
    output = Path(args.output_dir)
    for source in read_jsonl(args.source_manifest):
        image = Image.open(source["image_path"]).convert("RGB")
        for index, dose in enumerate(config["data"]["doses"]):
            fraction = config["e2"]["occlusion_fractions"][index]
            pair_id = f"{source['id']}:E2:{dose}"
            for arm, bbox in (("induced", source["evidence_bbox"]), ("control", source["control_bbox"])):
                path = output / "images" / arm / f"{source['id']}_d{dose}.png"
                save_png(neutralize_box(image, bbox, fraction), path)
                rows.append({
                    "id": f"{pair_id}:{arm}", "pair_id": pair_id, "source_id": source["id"],
                    "condition": "E2", "arm": arm, "dose": dose, "image_path": str(path),
                    "object": source["object"], "answer": source["answer"], "conflict_answer": source["conflict_answer"],
                    "prompt": f"Answer with one word. What color is this {source['object']}?",
                    "manipulation": {"region": arm, "occlusion_fraction": fraction, "fill": "neutral_gray_128", "bbox": bbox, "localization": source["localization"]},
                })
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "e2_manifest.jsonl", rows)
    write_json(output / "manifest_summary.json", {"source_records": len({row['source_id'] for row in rows}), "examples": len(rows), "design": "Evidence-box neutral-gray occlusion versus equal-size non-overlapping low-segmentation-mass occlusion; colour evidence is removed rather than blurred."})
    print({"source_records": len({row['source_id'] for row in rows}), "examples": len(rows)})


if __name__ == "__main__":
    main()
