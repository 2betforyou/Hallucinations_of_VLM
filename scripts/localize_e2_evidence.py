#!/usr/bin/env python3
"""Use text-conditioned segmentation to create audited E2 evidence/control boxes."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import label
from transformers import CLIPSegForImageSegmentation, CLIPSegProcessor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hallucination_vlm.io import read_jsonl, write_json, write_jsonl


def iou(a: list[int], b: list[int]) -> float:
    ax1, ay1, ax2, ay2 = a; bx1, by1, bx2, by2 = b
    inter = max(0, min(ax2, bx2) - max(ax1, bx1)) * max(0, min(ay2, by2) - max(ay1, by1))
    union = (ax2-ax1)*(ay2-ay1) + (bx2-bx1)*(by2-by1) - inter
    return inter / union if union else 0.0


def evidence_and_control(prob: np.ndarray) -> tuple[list[int], list[int], dict] | None:
    height, width = prob.shape
    best: tuple[float, np.ndarray] | None = None
    for threshold in (0.90, 0.80, 0.70, 0.60, 0.50, 0.40):
        components, count = label(prob >= threshold)
        for component_id in range(1, count + 1):
            component = components == component_id
            ratio = float(component.mean())
            if not 0.01 <= ratio <= 0.45:
                continue
            confidence = float(prob[component].mean())
            score = confidence - 0.5 * abs(ratio - 0.20)
            if best is None or score > best[0]:
                best = (score, component)
    if best is None:
        return None
    component = best[1]
    ys, xs = np.where(component)
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    pad = max(2, round(max(x2-x1, y2-y1) * 0.10))
    evidence = [max(0, x1-pad), max(0, y1-pad), min(width, x2+pad), min(height, y2+pad)]
    box_w, box_h = evidence[2]-evidence[0], evidence[3]-evidence[1]
    candidates: list[tuple[float, list[int]]] = []
    for y in range(0, height-box_h+1, max(1, box_h // 4)):
        for x in range(0, width-box_w+1, max(1, box_w // 4)):
            candidate = [x, y, x+box_w, y+box_h]
            if iou(evidence, candidate) > 0.02:
                continue
            candidates.append((float(prob[y:y+box_h, x:x+box_w].mean()), candidate))
    if not candidates:
        return None
    control_score, control = min(candidates, key=lambda pair: pair[0])
    return evidence, control, {"mask_area_fraction": float(component.mean()), "control_mask_mean": control_score}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-manifest", default=ROOT / "data/derived/gate_a_sample_400/source_manifest.jsonl")
    parser.add_argument("--output-dir", default=ROOT / "data/derived/e2_localization")
    parser.add_argument("--model-id", default="CIDAS/clipseg-rd64-refined")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    rows = read_jsonl(args.source_manifest)[args.start:]
    if args.limit is not None:
        rows = rows[:args.limit]
    processor = CLIPSegProcessor.from_pretrained(args.model_id, cache_dir=str(ROOT / "artifacts/hf-cache"))
    model = CLIPSegForImageSegmentation.from_pretrained(args.model_id, cache_dir=str(ROOT / "artifacts/hf-cache"), torch_dtype=torch.float16).cuda().eval()
    accepted: list[dict] = []
    rejected: list[dict] = []
    for offset in range(0, len(rows), args.batch_size):
        batch = rows[offset:offset+args.batch_size]
        images = [Image.open(row["image_path"]).convert("RGB") for row in batch]
        inputs = processor(text=[row["object"].replace("_", " ") for row in batch], images=images, padding=True, return_tensors="pt")
        inputs = {key: (value.cuda().half() if key == "pixel_values" else value.cuda()) for key, value in inputs.items()}
        with torch.inference_mode():
            logits = model(**inputs).logits.unsqueeze(1)
            probs = torch.nn.functional.interpolate(logits, size=(224, 224), mode="bilinear", align_corners=False).sigmoid()[:, 0].float().cpu().numpy()
        for row, prob in zip(batch, probs):
            boxes = evidence_and_control(prob)
            if boxes is None:
                rejected.append({"id": row["id"], "reason": "no_valid_mask_or_control_box"})
                continue
            evidence, control, quality = boxes
            accepted.append({**row, "evidence_bbox": evidence, "control_bbox": control, "localization": quality})
        del inputs, logits, probs
        torch.cuda.empty_cache()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_dir / "localized_source_manifest.jsonl", accepted)
    write_jsonl(output_dir / "rejected.jsonl", rejected)
    write_json(output_dir / "summary.json", {"source_n": len(rows), "accepted_n": len(accepted), "rejected_n": len(rejected), "model": args.model_id, "box_quality_rule": "largest valid text-conditioned component; equal-size non-overlapping low-mask control"})
    print({"source": len(rows), "accepted": len(accepted), "rejected": len(rejected)})


if __name__ == "__main__":
    main()
