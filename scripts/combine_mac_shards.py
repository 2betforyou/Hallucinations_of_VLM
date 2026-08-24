#!/usr/bin/env python3
"""Combine non-overlapping MAC shards into one reproducible report."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from hallucination_vlm.io import read_jsonl, write_json, write_jsonl
from run_mac_pilot import summarize


def main() -> None:
    parser = argparse.ArgumentParser(description="Combine completed MAC shard outputs.")
    parser.add_argument("--run-names", nargs="+", required=True)
    parser.add_argument("--output-run-name", required=True)
    args = parser.parse_args()

    rows: list[dict] = []
    source_paths: list[str] = []
    for name in args.run_names:
        path = ROOT / "results" / "mac" / name / "per_item_layerwise_logits.jsonl"
        if not path.exists():
            raise FileNotFoundError(path)
        source_paths.append(str(path))
        rows.extend(read_jsonl(path))
    ids = [row["id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Shard outputs contain duplicate IDs")

    output_dir = ROOT / "results" / "mac" / args.output_run_name
    output_dir.mkdir(parents=True, exist_ok=False)
    write_jsonl(output_dir / "per_item_layerwise_logits.jsonl", rows)
    report = summarize(rows)
    report["source_shards"] = source_paths
    report["combination_note"] = "Rows are a disjoint union of independently loaded model shards."
    write_json(output_dir / "gate_a_report.json", report)
    print({"run_dir": str(output_dir), "n_examples": len(rows), "report": report})


if __name__ == "__main__":
    main()
