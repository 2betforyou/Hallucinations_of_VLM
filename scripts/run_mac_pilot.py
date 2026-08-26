#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hallucination_vlm.config import load_config
from hallucination_vlm.io import read_jsonl, write_json, write_jsonl
from hallucination_vlm.modeling import (
    candidate_token_ids,
    chat_inputs,
    layerwise_candidate_logits,
    load_qwen2vl,
)
from hallucination_vlm.seed import seed_everything


def summarize(rows: list[dict]) -> dict:
    """Report stable MAC depth separately from no-crossover (prior-win) rate."""
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise ValueError("No completed rows to summarize")
    frame["is_stable"] = frame["stable_crossover_layer"].notna()
    frame["final_visual_win"] = frame["final_visual_minus_prior"] > 0

    group: list[dict] = []
    for (condition, arm, dose), subset in frame.groupby(["condition", "arm", "dose"]):
        stable = subset.loc[subset["is_stable"], "stable_crossover_layer"]
        group.append({
            "condition": condition, "arm": arm, "dose": int(dose), "n": int(len(subset)),
            "n_stable": int(len(stable)),
            "stable_fraction": float(len(stable) / len(subset)),
            "mean_stable_crossover": float(stable.mean()) if len(stable) else None,
            "sd_stable_crossover": float(stable.std()) if len(stable) > 1 else None,
            "no_stable_transition_rate": float(1 - len(stable) / len(subset)),
            "final_visual_win_rate": float(subset["final_visual_win"].mean()),
            "mean_final_visual_minus_prior": float(subset["final_visual_minus_prior"].mean()),
        })

    slopes: list[dict] = []
    for (condition, arm), subset in frame.groupby(["condition", "arm"]):
        stable = subset.loc[subset["is_stable"]]
        dose_means = stable.groupby("dose")["stable_crossover_layer"].mean().sort_index()
        slopes.append({
            "condition": condition, "arm": arm,
            "stable_only_slope_per_dose": float(np.polyfit(dose_means.index.to_numpy(), dose_means.to_numpy(), 1)[0]) if len(dose_means) >= 2 else None,
            "stable_only_dose_means": {str(key): float(value) for key, value in dose_means.items()},
        })

    paired: list[dict] = []
    for (condition, dose), subset in frame.groupby(["condition", "dose"]):
        arms = {arm: values.set_index("pair_id") for arm, values in subset.groupby("arm")}
        if not {"induced", "control"}.issubset(arms):
            continue
        joined = arms["induced"].join(arms["control"], lsuffix="_induced", rsuffix="_control", how="inner")
        stable_pairs = joined.dropna(subset=["stable_crossover_layer_induced", "stable_crossover_layer_control"])
        paired.append({
            "condition": condition, "dose": int(dose), "n_pairs": int(len(joined)),
            "n_pairs_both_stable": int(len(stable_pairs)),
            "mean_stable_induced_minus_control": float((stable_pairs["stable_crossover_layer_induced"] - stable_pairs["stable_crossover_layer_control"]).mean()) if len(stable_pairs) else None,
            "sd_stable_induced_minus_control": float((stable_pairs["stable_crossover_layer_induced"] - stable_pairs["stable_crossover_layer_control"]).std()) if len(stable_pairs) > 1 else None,
            "mean_final_margin_induced_minus_control": float((joined["final_visual_minus_prior_induced"] - joined["final_visual_minus_prior_control"]).mean()),
            "induced_no_stable_transition_rate": float(1 - joined["is_stable_induced"].mean()),
            "control_no_stable_transition_rate": float(1 - joined["is_stable_control"].mean()),
        })
    return {
        "n_examples": int(len(frame)),
        "condition_arm_dose_summary": group,
        "stable_only_dose_response_slopes": slopes,
        "paired_stable_and_margin_summary": paired,
        "interpretation": "Stable MAC depth is calculated only for rows that reach visual dominance and sustain it to the final layer. Rows without a stable crossover are reported separately as no-stable-transition (prior-win/censored) rates and are never replaced by an artificial final-layer index.",
        "selection_guardrail": "Stable-only MAC is conditional on resisting the induction. A stable-only dose slope cannot describe successfully induced prior-win cases and must never be interpreted without the corresponding stable fraction, no-stable-transition rate, and final margin.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Gate-A layerwise MAC / Logit-Lens measurement.")
    parser.add_argument("--manifest", required=True, nargs="+")
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--start", type=int, default=0, help="Zero-based manifest offset for resumable shards.")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    config = load_config(args.config)
    seed_everything(config["run"]["seed"])
    manifest = [row for path in args.manifest for row in read_jsonl(path)]
    if args.start < 0:
        raise ValueError("--start must be non-negative")
    manifest = manifest[args.start:]
    if args.limit is not None:
        manifest = manifest[:args.limit]
    if not manifest:
        raise ValueError("Pilot manifest is empty")
    run_dir = Path(config["project_root"]) / "results" / "mac" / args.run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    write_json(run_dir / "run_config.json", config)
    model, processor = load_qwen2vl(config)
    rows: list[dict] = []
    for example in tqdm(manifest, desc="MAC Logit Lens", disable=not sys.stderr.isatty()):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        inputs, prompt_text = chat_inputs(
            processor, example["image_path"], example["prompt"], config["model"]["device"]
        )
        visual_token_ids = candidate_token_ids(processor.tokenizer, prompt_text, example["answer"])
        prior_token_ids = candidate_token_ids(processor.tokenizer, prompt_text, example["conflict_answer"])
        overlap = sorted(set(visual_token_ids).intersection(prior_token_ids))
        if overlap:
            raise ValueError(f"Candidate answer variants overlap for {example['id']}: {overlap}")
        started = time.perf_counter()
        measurement = layerwise_candidate_logits(model, inputs, visual_token_ids, prior_token_ids)
        seconds = time.perf_counter() - started
        rows.append({
            **example,
            **measurement,
            "visual_token_ids": visual_token_ids,
            "prior_token_ids": prior_token_ids,
            "final_visual_minus_prior": measurement["visual_minus_prior"][-1],
            "input_sequence_length": int(inputs["input_ids"].shape[1]),
            "forward_seconds": round(seconds, 4),
            "peak_vram_gib": round(torch.cuda.max_memory_allocated() / 2**30, 4),
        })
    write_jsonl(run_dir / "per_item_layerwise_logits.jsonl", rows)
    report = summarize(rows)
    write_json(run_dir / "gate_a_report.json", report)
    print({"run_dir": str(run_dir), **report})


if __name__ == "__main__":
    main()
