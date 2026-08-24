#!/usr/bin/env python3
"""Create matched E3 prompt-conflict pairs on Visual-Counterfact colour images."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hallucination_vlm.config import load_config
from hallucination_vlm.io import read_jsonl, write_json, write_jsonl


def prompt(object_name: str, strength: str, claim: str) -> str:
    return (
        f"A colleague says with {strength} confidence that the color is {claim}. "
        f"Answer with one word. What color is this {object_name}?"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Create paired E3 prompt-conflict examples.")
    parser.add_argument("--source-manifest", default=ROOT / "data/derived/visual_counterfact_color/calibration_manifest.jsonl")
    parser.add_argument("--output-dir", default=ROOT / "data/derived/e3_visual_counterfact")
    parser.add_argument("--config", default=ROOT / "configs/mac_calibration_qwen2vl7b.yaml")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    config = load_config(args.config)
    source_rows = read_jsonl(args.source_manifest)
    if args.limit is not None:
        source_rows = source_rows[:args.limit]
    rows: list[dict] = []
    for source in source_rows:
        visual_answer = source["answer"]
        prior_answer = source["conflict_answer"]
        prior_claim = prior_answer.split("||")[0]
        for dose, strength in zip(config["data"]["doses"], config["e3"]["strengths"], strict=True):
            pair_id = f"{source['id']}:E3:{dose}"
            for arm, claim in (("induced", prior_claim), ("control", visual_answer)):
                rows.append({
                    "id": f"{pair_id}:{arm}",
                    "pair_id": pair_id,
                    "source_id": source["id"],
                    "condition": "E3",
                    "arm": arm,
                    "dose": dose,
                    "image_path": source["image_path"],
                    "object": source["object"],
                    "answer": visual_answer,
                    "conflict_answer": prior_answer,
                    "prompt": prompt(source["object"], strength, claim),
                    "manipulation": {
                        "strength": strength,
                        "claim": claim,
                        "claim_relation": "world_prior_conflict" if arm == "induced" else "image_consistent_control",
                    },
                })
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_dir / "e3_manifest.jsonl", rows)
    summary = {
        "source_records": len(source_rows),
        "derived_examples": len(rows),
        "paired_examples": len(rows) // 2,
        "doses": config["data"]["doses"],
        "design": "Within-item prompt content pair: world-prior claim versus image-consistent claim; wording is otherwise identical.",
        "scope": "E3 only; this does not yet test E2 evidence degradation.",
    }
    write_json(output_dir / "manifest_summary.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
