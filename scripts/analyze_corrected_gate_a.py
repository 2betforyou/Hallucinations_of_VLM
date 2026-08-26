#!/usr/bin/env python3
"""Paired, selection-aware analysis for the corrected matched-OP Gate A."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


E2 = "E2_PAIRDIFF_MASK_DESATURATION"
E3 = "E3_TITRATION"


def estimate(values: pd.Series | np.ndarray, rng: np.random.Generator, draws: int) -> dict:
    array = np.asarray(values, dtype=float)
    if len(array) == 0:
        return {"n": 0, "mean": None, "bootstrap_ci95": [None, None]}
    means = np.empty(draws, dtype=float)
    for index in range(draws):
        means[index] = rng.choice(array, size=len(array), replace=True).mean()
    return {
        "n": int(len(array)),
        "mean": float(array.mean()),
        "bootstrap_ci95": [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mac-jsonl", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-draws", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20260901)
    args = parser.parse_args()
    frame = pd.DataFrame(json.loads(line) for line in args.mac_jsonl.open(encoding="utf-8"))
    frame["is_stable"] = frame["stable_crossover_layer"].notna()
    wide = frame.pivot(
        index="source_id",
        columns=["condition", "arm"],
        values=["stable_crossover_layer", "final_visual_minus_prior", "is_stable"],
    )
    rng = np.random.default_rng(args.seed)
    condition_reports: dict[str, dict] = {}
    for condition in (E2, E3):
        control_stable = wide[("is_stable", condition, "control")].astype(bool)
        induced_stable = wide[("is_stable", condition, "induced")].astype(bool)
        both = control_stable & induced_stable
        margin_delta = (
            wide[("final_visual_minus_prior", condition, "induced")]
            - wide[("final_visual_minus_prior", condition, "control")]
        )
        mac_delta = (
            wide.loc[both, ("stable_crossover_layer", condition, "induced")]
            - wide.loc[both, ("stable_crossover_layer", condition, "control")]
        )
        condition_reports[condition] = {
            "n_sources": int(len(wide)),
            "control_no_stable_transition_rate": float(1 - control_stable.mean()),
            "induced_no_stable_transition_rate": float(1 - induced_stable.mean()),
            "paired_final_margin_delta": estimate(margin_delta, rng, args.bootstrap_draws),
            "paired_stable_mac_delta_conditional_on_both_stable": estimate(mac_delta, rng, args.bootstrap_draws),
        }

    all_four = np.logical_and.reduce([
        wide[("is_stable", condition, arm)].astype(bool).to_numpy()
        for condition in (E2, E3) for arm in ("control", "induced")
    ])
    selected = wide.loc[all_four]
    e2_shift = (
        selected[("stable_crossover_layer", E2, "induced")]
        - selected[("stable_crossover_layer", E2, "control")]
    )
    e3_shift = (
        selected[("stable_crossover_layer", E3, "induced")]
        - selected[("stable_crossover_layer", E3, "control")]
    )
    e2_margin = wide[("final_visual_minus_prior", E2, "induced")] - wide[("final_visual_minus_prior", E2, "control")]
    e3_margin = wide[("final_visual_minus_prior", E3, "induced")] - wide[("final_visual_minus_prior", E3, "control")]
    e2_censor = (~wide[("is_stable", E2, "induced")].astype(bool)).astype(float)
    e3_censor = (~wide[("is_stable", E3, "induced")].astype(bool)).astype(float)
    cross = {
        "paired_final_margin_effect_difference_e3_minus_e2": estimate(e3_margin - e2_margin, rng, args.bootstrap_draws),
        "paired_induced_censoring_difference_e3_minus_e2": estimate(e3_censor - e2_censor, rng, args.bootstrap_draws),
        "all_four_stable_n": int(all_four.sum()),
        "all_four_stable_e2_mac_shift": estimate(e2_shift, rng, args.bootstrap_draws),
        "all_four_stable_e3_mac_shift": estimate(e3_shift, rng, args.bootstrap_draws),
        "all_four_stable_mac_shift_difference_e3_minus_e2": estimate(e3_shift - e2_shift, rng, args.bootstrap_draws),
    }
    report = {
        "n_sources": int(len(wide)),
        "conditions": condition_reports,
        "cross_condition": cross,
        "estimand_warning": (
            "Stable MAC effects condition on resistance to induction. The all-four-stable comparison "
            "removes changing membership across conditions but still describes resistant items only."
        ),
        "gate_interpretation": (
            "Final-margin attenuation and censoring are similar at the behaviorally matched operating point, "
            "but equality of the conditional stable-MAC shift requires a prespecified equivalence margin; "
            "a CI excluding zero for the E3-minus-E2 shift difference is evidence against a common shift magnitude."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
