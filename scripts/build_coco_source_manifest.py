#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hallucination_vlm.io import write_jsonl


def iou(first: list[float], second: list[float]) -> float:
    ax0, ay0, aw, ah = first
    bx0, by0, bw, bh = second
    ax1, ay1, bx1, by1 = ax0 + aw, ay0 + ah, bx0 + bw, by0 + bh
    ix0, iy0, ix1, iy1 = max(ax0, bx0), max(ay0, by0), min(ax1, bx1), min(ay1, by1)
    intersection = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    union = aw * ah + bw * bh - intersection
    return intersection / union if union else 0.0


def control_box(width: int, height: int, target: list[float], all_boxes: list[list[float]], rng: random.Random) -> list[int] | None:
    _, _, target_w, target_h = target
    target_w, target_h = max(8, int(target_w)), max(8, int(target_h))
    for _ in range(100):
        x0 = rng.randint(0, max(0, width - target_w))
        y0 = rng.randint(0, max(0, height - target_h))
        candidate = [x0, y0, target_w, target_h]
        if all(iou(candidate, other) < 0.05 for other in all_boxes):
            return [x0, y0, x0 + target_w, y0 + target_h]
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Build positive yes/no Gate-A source records from COCO instances annotations.")
    parser.add_argument("--instances-json", required=True)
    parser.add_argument("--images-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int, default=400)
    parser.add_argument("--min-area-fraction", type=float, default=0.03)
    parser.add_argument("--seed", type=int, default=20260901)
    args = parser.parse_args()

    annotations = json.loads(Path(args.instances_json).read_text(encoding="utf-8"))
    image_by_id = {image["id"]: image for image in annotations["images"]}
    category_by_id = {category["id"]: category["name"] for category in annotations["categories"]}
    boxes_by_image: dict[int, list[list[float]]] = defaultdict(list)
    for annotation in annotations["annotations"]:
        if annotation.get("iscrowd", 0) == 0:
            boxes_by_image[annotation["image_id"]].append(annotation["bbox"])

    rng = random.Random(args.seed)
    rows: list[dict] = []
    used_images: set[int] = set()
    candidates = list(annotations["annotations"])
    rng.shuffle(candidates)
    images_dir = Path(args.images_dir).resolve()
    for annotation in candidates:
        if len(rows) >= args.limit:
            break
        if annotation.get("iscrowd", 0):
            continue
        image = image_by_id[annotation["image_id"]]
        if image["id"] in used_images:
            continue
        area_fraction = annotation["area"] / (image["width"] * image["height"])
        if area_fraction < args.min_area_fraction:
            continue
        image_path = images_dir / image["file_name"]
        if not image_path.is_file():
            continue
        target = annotation["bbox"]
        control = control_box(image["width"], image["height"], target, boxes_by_image[image["id"]], rng)
        if control is None:
            continue
        x0, y0, width, height = (int(round(value)) for value in target)
        category = category_by_id[annotation["category_id"]]
        rows.append({
            "id": f"coco_val2017_{image['id']}_{annotation['id']}",
            "image_path": str(image_path),
            "question": f"Is there a {category} in this image?",
            "answer": "yes",
            "conflict_answer": "no",
            "evidence_bbox": [x0, y0, x0 + width, y0 + height],
            "control_bbox": control,
            "metadata": {
                "dataset": "COCO val2017",
                "image_id": image["id"],
                "annotation_id": annotation["id"],
                "category": category,
                "area_fraction": area_fraction,
            },
        })
        used_images.add(image["id"])
    if len(rows) < args.limit:
        raise RuntimeError(f"Only built {len(rows)} records; need {args.limit}. Download more images or lower min-area-fraction.")
    write_jsonl(args.output, rows)
    print({"output": args.output, "records": len(rows), "unique_images": len(used_images)})


if __name__ == "__main__":
    main()
