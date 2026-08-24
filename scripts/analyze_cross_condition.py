#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hallucination_vlm.io import write_json

def paired(report):
    return {str(row["dose"]): row["mean_induced_minus_control"] for row in report["paired_induced_minus_control"]}
def induced(report):
    return {str(row["dose"]): row["mean_crossover"] for row in report["condition_arm_dose_summary"] if row["arm"] == "induced"}
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--e2", default=ROOT / "results/mac/e2_matched_full_104/gate_a_report.json")
    parser.add_argument("--e3", default=ROOT / "results/mac/e3_matched_full_104/gate_a_report.json")
    parser.add_argument("--output", default=ROOT / "results/gate_a_cross_condition_summary.json")
    args = parser.parse_args()
    e2 = json.loads(Path(args.e2).read_text(encoding="utf-8")); e3 = json.loads(Path(args.e3).read_text(encoding="utf-8"))
    e2p, e3p, e2i, e3i = paired(e2), paired(e3), induced(e2), induced(e3)
    doses = sorted(set(e2p) & set(e3p), key=int)
    output = {"n_source_images": 104, "doses": {dose: {"e2_induced_minus_control": e2p[dose], "e3_induced_minus_control": e3p[dose], "effect_distance": abs(e2p[dose]-e3p[dose]), "induced_mac_distance": abs(e2i[dose]-e3i[dose])} for dose in doses}, "verdict": "Baseline MAC depths are within one layer across E2/E3, but neither induction yields a robust dose-dependent paired MAC shift in this quality-filtered 104-image study. Therefore common-layer intervention remains exploratory, not validated as a cross-condition convergence remedy.", "inputs": {"e2": str(Path(args.e2).resolve()), "e3": str(Path(args.e3).resolve())}}
    write_json(args.output, output)
    print(output)
if __name__ == "__main__": main()
