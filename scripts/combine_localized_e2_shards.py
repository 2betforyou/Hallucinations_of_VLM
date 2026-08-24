#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hallucination_vlm.io import read_jsonl, write_json, write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dirs", nargs="+", required=True)
    parser.add_argument("--output-dir", default=ROOT / "data/derived/e2_localization_merged")
    args = parser.parse_args()
    accepted = []
    rejected = []
    for directory in args.input_dirs:
        accepted.extend(read_jsonl(Path(directory) / "localized_source_manifest.jsonl"))
        rejected.extend(read_jsonl(Path(directory) / "rejected.jsonl"))
    ids = [row["id"] for row in accepted]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate accepted IDs")
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "localized_source_manifest.jsonl", accepted)
    write_jsonl(output / "rejected.jsonl", rejected)
    write_json(output / "summary.json", {"accepted_n": len(accepted), "rejected_n": len(rejected), "source_shards": args.input_dirs})
    print({"accepted": len(accepted), "rejected": len(rejected)})


if __name__ == "__main__":
    main()
