# Hallucination convergence experiments

This repository implements the resource-bounded first phase of *Where Do
Hallucinations Converge?* on one RTX 4090. The primary model is
`Qwen/Qwen2-VL-7B-Instruct` in BF16.

## Research boundary

The initial experiment is deliberately narrow: determine whether E2 (evidence
degradation) and E3 (prompt conflict) move the same MAC / Logit-Lens crossover
location in a dose-dependent way. It is a Gate-A result, not yet a claim of a
universal remedy.

The code enforces three rules from the research plan:

1. induced examples are paired with matched controls;
2. each item records a visual and a conflicting candidate answer; and
3. the model is run in BF16 without quantization for mechanistic measurements.

## Layout

- `configs/`: frozen, versioned run settings.
- `data/raw/`: user-provided source manifest and images (ignored by Git).
- `data/derived/`: E2/E3 condition manifests and transformed images.
- `scripts/`: reproducible command-line entry points.
- `src/hallucination_vlm/`: common modeling, data, and analysis code.
- `artifacts/hf-cache/`: Hugging Face model cache, local to this project.
- `results/`: run outputs, metrics, and Gate-A reports.

## Environment

The environment is independent of every existing Conda environment:

```bash
conda activate hallucination_vlm
cd /home/2betforyou/projects/Hallucination_of_LLM
pip install -e .
```

## P0: 7B GPU smoke benchmark

```bash
python scripts/run_smoke.py --config configs/pilot_qwen2vl7b.yaml
```

This downloads the model into `artifacts/hf-cache/`, runs a single BF16
image-text forward pass, records maximum VRAM and verifies that every language
layer is available for Logit Lens.

## Source manifest for P1

`scripts/prepare_pilot_data.py` consumes JSONL records like:

```json
{"id":"000001","image_path":"/absolute/path/image.jpg","question":"What animal is shown?","answer":"cat","conflict_answer":"dog","evidence_bbox":[24,30,180,176],"control_bbox":[200,20,340,160]}
```

`answer` and `conflict_answer` are concise English answers. `evidence_bbox`
must tightly cover the visual evidence needed to answer the question;
`control_bbox` must have the same role-independent size. This is required to
construct an E2 matched control rather than merely applying arbitrary blur.

Generate E2/E3 data with:

```bash
python scripts/prepare_pilot_data.py \
  --source-manifest data/raw/source_manifest.jsonl \
  --output-dir data/derived/pilot_v1 \
  --config configs/pilot_qwen2vl7b.yaml
```

## Gate-A run

```bash
python scripts/run_mac_pilot.py \
  --manifest data/derived/pilot_v1/pilot_manifest.jsonl \
  --config configs/pilot_qwen2vl7b.yaml \
  --run-name gate_a_v1
```

The runner writes per-item layerwise candidate logits and a paired summary. Do
not begin activation patching or intervention search until the Gate-A report
shows dose response in both E2 and E3 plus cross-condition agreement.


## Completed calibration

The reference calibration is complete on the public Visual-Counterfact Color
split. Two records whose counterfactual color also appeared in their
world-prior answer set are excluded, leaving 491 valid visual-vs-prior pairs.
Using 224px images, the reference question form, max-variant candidate tokens,
and a strict-to-final-layer persistence rule, Qwen2-VL-7B yields mean MAC
**20.05 of 28 layers**. This is close to the reported Qwen2-VL color reference
(19.8), so the MAC readout is accepted for the next Gate-A stage.

The merged report is at
`results/mac/mac_calibration_full_reference_491/gate_a_report.json`. The three
shards are retained to make the execution resilient to short-lived server jobs.

## Corrected Gate-A result

The earlier blur/answer-supplying-control runs are superseded and retained only
as engineering history. The corrected pilot localizes the recoloured object by
the aligned original/counterfactual pixel difference, removes chroma while
preserving shape and luminance, and uses the same counterbalanced forced-choice
colour question in E2 and E3. Five globally changed image pairs were excluded
by a mask-area rule fixed before the corrected behavioral and MAC outcomes were
read, leaving 99 common sources.

P1 selected E2 desaturation 0.82 and the final E3 conflict wording. Both produce
39/99 prior answers (39.39%), while both controls produce 3/99 (3.03%). At this
matched operating point, the paired final visual-minus-prior margin falls by
3.902 in E2 and 3.915 in E3. Their difference is -0.013 with a paired bootstrap
95% CI of [-0.593, 0.581]. Induced no-stable-transition rates are 42.42% and
47.47%, respectively.

Stable MAC is conditional on resisting induction. Among the 41 sources stable
in both arms of both conditions, E2 moves MAC by +1.24 layers and E3 by +4.17
layers. The E3-minus-E2 shift difference is +2.93 layers with a bootstrap 95%
CI of [1.59, 4.61]. Thus the location-based common-shift criterion is not
supported, although final-margin attenuation is strikingly similar. Steering
remains stopped. See `results/GATE_A_CORRECTED_REPORT.md` and
`results/mac/gate_a_corrected_matched_op_full99/`.

This remains a pilot rather than a publication-ready causal estimate. E2 uses
an identity/sham control rather than an equal-strength irrelevant-region
desaturation, and forced choice changes the task from the calibration's
open-ended question. Those limitations must be fixed or explicitly accepted in
any follow-up.
