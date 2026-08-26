#!/usr/bin/env python3
"""Select behaviorally matched P1 operating points before any MAC run."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("summary", type=Path)
    parser.add_argument("--low", type=float, default=0.40)
    parser.add_argument("--high", type=float, default=0.60)
    parser.add_argument("--max-other", type=float, default=0.20)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    payload = json.loads(args.summary.read_text(encoding="utf-8"))
    rows = payload["summary"]
    conditions = sorted({row["condition"] for row in rows})
    reports: list[dict] = []

    for condition in conditions:
        induced = sorted(
            (row for row in rows if row["condition"] == condition and row["arm"] == "induced"),
            key=lambda row: row["dose"],
        )
        control_by_dose = {
            row["dose"]: row for row in rows if row["condition"] == condition and row["arm"] == "control"
        }
        target = [
            row for row in induced
            if args.low <= row["prior_rate"] <= args.high and row["other_rate"] <= args.max_other
        ]
        nearest = min(
            induced,
            key=lambda row: (abs(row["prior_rate"] - 0.5), row["other_rate"], row["dose"]),
        )
        selected = min(
            target,
            key=lambda row: (abs(row["prior_rate"] - 0.5), row["other_rate"], row["dose"]),
        ) if target else None
        reports.append({
            "condition": condition,
            "prior_rate_monotonic_nondecreasing": all(
                left["prior_rate"] <= right["prior_rate"]
                for left, right in zip(induced, induced[1:])
            ),
            "target_candidates": target,
            "selected": selected,
            "selected_control": control_by_dose.get(selected["dose"]) if selected else None,
            "nearest_even_if_failed": nearest,
            "phenotype_pass": selected is not None,
        })

    passed = [report for report in reports if report["selected"] is not None]
    matched_pair = None
    if len(passed) >= 2:
        left, right = passed[:2]
        matched_pair = {
            "conditions": [left["condition"], right["condition"]],
            "doses": [left["selected"]["dose"], right["selected"]["dose"]],
            "prior_rates": [left["selected"]["prior_rate"], right["selected"]["prior_rate"]],
            "absolute_prior_rate_gap": abs(left["selected"]["prior_rate"] - right["selected"]["prior_rate"]),
        }
    report = {
        "source_summary": str(args.summary.resolve()),
        "target_prior_rate": [args.low, args.high],
        "maximum_other_rate": args.max_other,
        "conditions": reports,
        "matched_pair": matched_pair,
        "gate_ready": len(passed) == len(conditions) and len(conditions) >= 2,
        "mac_interpretation_guardrail": (
            "Stable MAC is conditional on final visual dominance. Report it jointly with "
            "no-stable-transition rate; never interpret stable-only invariance as evidence "
            "that successfully induced prior-win cases have the same crossover."
        ),
    }
    output = args.output or args.summary.with_name("titration_report.json")
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
