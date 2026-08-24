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


def crossover_for_summary(value: int | None, num_states: int) -> int:
    # No crossover means visual evidence remains preferred through the final layer.
    return num_states if value is None else value


def summarize(rows: list[dict]) -> dict:
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise ValueError("No completed rows to summarize")
    frame["crossover_summary"] = [
        crossover_for_summary(value, count)
        for value, count in zip(frame["stable_crossover_layer"], frame["num_states"])
    ]
    group = (
        frame.groupby(["condition", "arm", "dose"], as_index=False)
        .agg(
            n=("id", "count"),
            mean_crossover=("crossover_summary", "mean"),
            sd_crossover=("crossover_summary", "std"),
            mean_final_visual_minus_prior=("final_visual_minus_prior", "mean"),
        )
        .to_dict(orient="records")
    )
    slopes: list[dict] = []
    for (condition, arm), subset in frame.groupby(["condition", "arm"]):
        dose_means = subset.groupby("dose")["crossover_summary"].mean().sort_index()
        slope = float(np.polyfit(dose_means.index.to_numpy(), dose_means.to_numpy(), 1)[0]) if len(dose_means) >= 2 else None
        slopes.append({
            "condition": condition,
            "arm": arm,
            "crossover_slope_per_dose": slope,
            "dose_means": {str(key): float(value) for key, value in dose_means.items()},
        })
    pairs = frame.pivot_table(
        index=["pair_id", "condition", "dose"],
        columns="arm",
        values="crossover_summary",
        aggfunc="first",
    ).reset_index()
    paired: list[dict] = []
    if {"induced", "control"}.issubset(pairs.columns):
        pairs["induced_minus_control"] = pairs["induced"] - pairs["control"]
        paired = (
            pairs.groupby(["condition", "dose"], as_index=False)
            .agg(
                n=("pair_id", "count"),
                mean_induced_minus_control=("induced_minus_control", "mean"),
                sd_induced_minus_control=("induced_minus_control", "std"),
            )
            .to_dict(orient="records")
        )
    induced_final = (
        frame.loc[frame["arm"] == "induced"]
        .groupby(["condition", "dose"], as_index=False)["crossover_summary"]
        .mean()
    )
    agreement: dict[str, float] = {}
    for dose, subset in induced_final.groupby("dose"):
        by_condition = dict(zip(subset["condition"], subset["crossover_summary"]))
        if {"E2", "E3"}.issubset(by_condition):
            agreement[str(dose)] = float(abs(by_condition["E2"] - by_condition["E3"]))
    return {
        "n_examples": int(len(frame)),
        "condition_arm_dose_summary": group,
        "dose_response_slopes": slopes,
        "paired_induced_minus_control": paired,
        "e2_e3_mean_crossover_distance_by_dose": agreement,
        "interpretation": (
            "Rows use a case/whitespace-invariant visual-vs-prior score and a strict persistence rule. "
            "Positive induced-minus-control values mean the induced arm reaches stable visual dominance later; "
            "negative values mean it reaches it earlier. The expected direction must be preregistered per induction. "
            "No automatic pass/fail is issued: preregistered effect and agreement thresholds are required."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Gate-A layerwise MAC / Logit-Lens measurement.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--start", type=int, default=0, help="Zero-based manifest offset for resumable shards.")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    config = load_config(args.config)
    seed_everything(config["run"]["seed"])
    manifest = read_jsonl(args.manifest)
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
