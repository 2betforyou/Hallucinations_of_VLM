#!/usr/bin/env python3
"""Freeze the source set after pair-difference localization quality checks."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hallucination_vlm.io import read_jsonl, write_json, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--min-mask-fraction", type=float, default=0.05)
    parser.add_argument("--max-mask-fraction", type=float, default=0.75)
    args = parser.parse_args()
    rows = read_jsonl(args.audit_manifest)
    accepted = [
        row for row in rows
        if args.min_mask_fraction <= row["pairdiff_mask_fraction"] <= args.max_mask_fraction
    ]
    accepted_ids = {row["id"] for row in accepted}
    rejected = [
        {"id": row["id"], "object": row["object"], "pairdiff_mask_fraction": row["pairdiff_mask_fraction"]}
        for row in rows if row["id"] not in accepted_ids
    ]
    output = args.output_dir.resolve()
    write_jsonl(output / "source_manifest.jsonl", accepted)
    write_jsonl(output / "rejected.jsonl", rejected)
    write_json(output / "summary.json", {
        "source_n": len(rows),
        "accepted_n": len(accepted),
        "rejected_n": len(rejected),
        "min_mask_fraction": args.min_mask_fraction,
        "max_mask_fraction": args.max_mask_fraction,
        "rule": "Exclude near-empty masks and globally changed original/counterfactual pairs before behavioral or MAC outcomes are inspected.",
    })
    print({"source_n": len(rows), "accepted_n": len(accepted), "rejected_n": len(rejected)})


if __name__ == "__main__":
    main()
