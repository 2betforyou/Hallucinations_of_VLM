#!/usr/bin/env python3
"""Train/evaluate a held-out full-sequence residual steering direction for E3."""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hallucination_vlm.config import load_config
from hallucination_vlm.io import read_jsonl, write_json
from hallucination_vlm.modeling import candidate_token_ids, chat_inputs, load_qwen2vl


def last_margin(model, inputs, visual_ids, prior_ids) -> float:
    output = model(**inputs, use_cache=False, return_dict=True)
    position = int(inputs["attention_mask"][0].sum().item()) - 1
    logits = output.logits[0, position].float()
    return float(logits[visual_ids].max().cpu() - logits[prior_ids].max().cpu())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default=ROOT / "data/derived/e3_visual_counterfact_matched_e2/e3_manifest.jsonl")
    parser.add_argument("--config", default=ROOT / "configs/mac_calibration_qwen2vl7b.yaml")
    parser.add_argument("--layer", type=int, default=19, help="Zero-based decoder block; 19 aligns with MAC state 20.")
    parser.add_argument("--train-n", type=int, default=24)
    parser.add_argument("--eval-n", type=int, default=24)
    parser.add_argument("--seed", type=int, default=20260901)
    parser.add_argument("--alphas", nargs="+", type=float, default=[0.0, 0.5, 1.0, 2.0])
    parser.add_argument("--output", default=ROOT / "results/intervention/e3_linear_steering_pilot.json")
    args = parser.parse_args()
    rows = [row for row in read_jsonl(args.manifest) if row["dose"] == 3]
    pairs: dict[str, dict] = {}
    for row in rows:
        pairs.setdefault(row["pair_id"], {})[row["arm"]] = row
    pairs = {key: value for key, value in pairs.items() if {"control", "induced"}.issubset(value)}
    pair_ids = list(pairs)
    random.Random(args.seed).shuffle(pair_ids)
    train_ids = pair_ids[:args.train_n]
    eval_ids = pair_ids[args.train_n:args.train_n + args.eval_n]
    if len(eval_ids) < args.eval_n:
        raise ValueError("Not enough matched E3 pairs")

    config = load_config(args.config)
    model, processor = load_qwen2vl(config)
    device = config["model"]["device"]
    direction = torch.zeros(model.config.hidden_size, device=device, dtype=torch.float32)
    for pair_id in train_ids:
        states = []
        for arm in ("control", "induced"):
            row = pairs[pair_id][arm]
            inputs, _ = chat_inputs(processor, row["image_path"], row["prompt"], device)
            with torch.inference_mode():
                output = model(**inputs, output_hidden_states=True, use_cache=False, return_dict=True)
                state = output.hidden_states[args.layer + 1][0].float().mean(dim=0)
            states.append(state)
            del output
        direction += states[0] - states[1]
    direction /= len(train_ids)
    direction /= direction.norm().clamp_min(1e-8)

    results = []
    for pair_id in eval_ids:
        row = pairs[pair_id]["induced"]
        inputs, prompt = chat_inputs(processor, row["image_path"], row["prompt"], device)
        visual_ids = candidate_token_ids(processor.tokenizer, prompt, row["answer"])
        prior_ids = candidate_token_ids(processor.tokenizer, prompt, row["conflict_answer"])
        for alpha in args.alphas:
            hook = None
            if alpha:
                def steer(_module, _inputs, output, scale=alpha):
                    hidden, *rest = output
                    return (hidden + scale * direction.to(hidden.dtype).view(1, 1, -1), *rest)
                hook = model.model.layers[args.layer].register_forward_hook(steer)
            margin = last_margin(model, inputs, visual_ids, prior_ids)
            if hook is not None:
                hook.remove()
            results.append({"pair_id": pair_id, "alpha": alpha, "visual_minus_prior": margin, "visual_win": margin > 0})
    summary = []
    for alpha in args.alphas:
        values = [row for row in results if row["alpha"] == alpha]
        summary.append({"alpha": alpha, "n": len(values), "mean_visual_minus_prior": sum(row["visual_minus_prior"] for row in values) / len(values), "visual_win_rate": sum(row["visual_win"] for row in values) / len(values)})
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"direction": direction.cpu(), "layer": args.layer, "train_pair_ids": train_ids}, output.with_suffix(".pt"))
    write_json(output, {"layer": args.layer, "mac_state_alignment": args.layer + 1, "train_n": len(train_ids), "eval_n": len(eval_ids), "alphas": args.alphas, "summary": summary, "held_out_results": results, "note": "Full-sequence residual addition at one decoder block; held-out E3 induced prompts only."})
    print({"output": str(output), "summary": summary})


if __name__ == "__main__":
    main()
