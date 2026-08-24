#!/usr/bin/env python3
"""Select a fixed random Gate-A sample once and reuse it across E2 and E3."""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hallucination_vlm.io import read_jsonl, write_json, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=ROOT / "data/derived/visual_counterfact_color/calibration_manifest.jsonl")
    parser.add_argument("--output-dir", default=ROOT / "data/derived/gate_a_sample_400")
    parser.add_argument("--n", type=int, default=400)
    parser.add_argument("--seed", type=int, default=20260901)
    args = parser.parse_args()
    source = read_jsonl(args.source)
    if args.n > len(source):
        raise ValueError(f"Requested {args.n}, but only {len(source)} records are available")
    rows = random.Random(args.seed).sample(source, args.n)
    rows.sort(key=lambda row: row["id"])
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_dir / "source_manifest.jsonl", rows)
    write_json(output_dir / "sample_metadata.json", {
        "n": len(rows), "seed": args.seed, "source": str(Path(args.source).resolve()),
        "ids_sha256": __import__("hashlib").sha256("\n".join(row["id"] for row in rows).encode()).hexdigest(),
    })
    print({"n": len(rows), "output": str(output_dir / "source_manifest.jsonl")})


if __name__ == "__main__":
    main()
