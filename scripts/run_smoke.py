#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hallucination_vlm.config import load_config
from hallucination_vlm.data import make_smoke_image
from hallucination_vlm.io import write_json
from hallucination_vlm.modeling import chat_inputs, load_qwen2vl
from hallucination_vlm.seed import seed_everything


def main() -> None:
    parser = argparse.ArgumentParser(description="P0 BF16 GPU smoke test for Qwen2-VL-7B.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--image", help="Optional local image. A deterministic image is created if omitted.")
    args = parser.parse_args()
    config = load_config(args.config)
    seed_everything(config["run"]["seed"])
    root = Path(config["project_root"])
    image_path = Path(args.image) if args.image else make_smoke_image(
        root / "artifacts" / "benchmarks" / "smoke_image.png", config["image"]["smoke_image_size"]
    )
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    model, processor = load_qwen2vl(config)
    load_seconds = time.perf_counter() - start
    inputs, _ = chat_inputs(
        processor, image_path,
        "Describe the colors and shapes in this image in one short sentence.",
        config["model"]["device"],
    )
    forward_start = time.perf_counter()
    with torch.inference_mode():
        outputs = model(**inputs, output_hidden_states=True, use_cache=False, return_dict=True)
    forward_seconds = time.perf_counter() - forward_start
    payload = {
        "model": config["model"]["id"],
        "dtype": config["model"]["dtype"],
        "device": torch.cuda.get_device_name(0),
        "image": str(image_path),
        "load_seconds": round(load_seconds, 3),
        "forward_seconds": round(forward_seconds, 3),
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
        "reserved_vram_gib": round(torch.cuda.max_memory_reserved() / 2**30, 3),
        "input_sequence_length": int(inputs["input_ids"].shape[1]),
        "hidden_state_count": len(outputs.hidden_states or []),
        "hidden_state_shape": list(outputs.hidden_states[-1].shape) if outputs.hidden_states else None,
        "status": "pass" if outputs.hidden_states else "fail",
    }
    write_json(root / "results" / "smoke" / "qwen2vl7b_smoke.json", payload)
    print(payload)


if __name__ == "__main__":
    main()
