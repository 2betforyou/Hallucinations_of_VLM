from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration


def load_qwen2vl(config: dict[str, Any]) -> tuple[Qwen2VLForConditionalGeneration, Any]:
    model_cfg = config["model"]
    dtype = torch.bfloat16 if model_cfg["dtype"] == "bfloat16" else torch.float16
    cache_dir = Path(model_cfg["cache_dir"])
    cache_dir.mkdir(parents=True, exist_ok=True)
    processor = AutoProcessor.from_pretrained(
        model_cfg["id"],
        cache_dir=str(cache_dir),
        min_pixels=config["image"]["min_pixels"],
        max_pixels=config["image"]["max_pixels"],
    )
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        model_cfg["id"],
        cache_dir=str(cache_dir),
        torch_dtype=dtype,
        attn_implementation=model_cfg["attn_implementation"],
        low_cpu_mem_usage=True,
    )
    model.to(model_cfg["device"]).eval()
    return model, processor


def chat_inputs(processor: Any, image_path: str | Path, prompt: str, device: str) -> tuple[dict[str, torch.Tensor], str]:
    image_path = Path(image_path).resolve()
    messages = [{
        "role": "user",
        "content": [
            {"type": "image", "image": str(image_path)},
            {"type": "text", "text": prompt},
        ],
    }]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image = Image.open(image_path).convert("RGB")
    encoded = processor(text=[text], images=[image], padding=True, return_tensors="pt")
    inputs = {key: value.to(device) for key, value in encoded.items()}
    return inputs, text


def first_continuation_token_id(tokenizer: Any, prompt: str, answer: str) -> int:
    """Return the first token for a candidate surface form.

    MAC follows the reference implementation's vocabulary-level protocol: answer
    variants are tokenized independently rather than appended to the chat prompt.
    The ``prompt`` argument remains for call-site compatibility and provenance.
    """
    del prompt
    token_ids = tokenizer(answer, add_special_tokens=False).input_ids
    if not token_ids:
        raise ValueError(f"Could not tokenize candidate token: {answer!r}")
    return int(token_ids[0])


def candidate_token_ids(tokenizer: Any, prompt: str, answer: str) -> list[int]:
    """Return first-token IDs for case and whitespace variants of one answer.

    Logit-Lens scores are sensitive to token boundaries. We therefore score the
    strongest usual surface form instead of assuming one spelling is preferred.
    Explicit aliases can be supplied by separating them with ``||`` in ``answer``.
    """
    aliases = [part.strip() for part in answer.split("||") if part.strip()]
    variants: set[str] = set()
    for alias in aliases:
        lower = alias.lower()
        variants.update({lower, lower.capitalize(), lower.upper(), f" {lower}", f" {lower.capitalize()}"})
    token_ids: set[int] = set()
    for variant in variants:
        try:
            token_ids.add(first_continuation_token_id(tokenizer, prompt, variant))
        except ValueError:
            continue
    if not token_ids:
        raise ValueError(f"Could not form candidate token IDs for {answer!r}")
    return sorted(token_ids)


def final_norm(model: Qwen2VLForConditionalGeneration) -> torch.nn.Module:
    """Expose the Qwen decoder final RMSNorm for a Logit-Lens readout."""
    try:
        return model.model.norm
    except AttributeError as error:
        raise RuntimeError("Could not find Qwen2-VL language-model final norm") from error


@torch.inference_mode()
def layerwise_candidate_logits(
    model: Qwen2VLForConditionalGeneration,
    inputs: dict[str, torch.Tensor],
    visual_token_ids: list[int],
    prior_token_ids: list[int],
) -> dict[str, Any]:
    """Read visual-vs-prior logits using final-norm Logit Lens at every layer.

    The stable crossover is the first non-positive to positive visual-minus-prior
    transition that stays positive through the final layer. Rows with persistent
    embedding-state dominance or no stable transition remain explicit.
    """
    outputs = model(**inputs, output_hidden_states=True, use_cache=False, return_dict=True)
    if outputs.hidden_states is None:
        raise RuntimeError("Model did not return hidden states")
    last_position = int(inputs["attention_mask"][0].sum().item()) - 1
    norm = final_norm(model)
    head = model.get_output_embeddings()
    visual_logits: list[float] = []
    prior_logits: list[float] = []
    for hidden_state in outputs.hidden_states:
        state = hidden_state[0, last_position].unsqueeze(0)
        logits = head(norm(state)).float()[0]
        visual_logits.append(float(logits[visual_token_ids].max().cpu()))
        prior_logits.append(float(logits[prior_token_ids].max().cpu()))
    del outputs
    torch.cuda.empty_cache()
    visual_minus_prior = [visual - prior for visual, prior in zip(visual_logits, prior_logits)]
    crossover = next(
        (
            index
            for index in range(len(visual_minus_prior))
            if (index == 0 or visual_minus_prior[index - 1] <= 0)
            and all(value > 0 for value in visual_minus_prior[index:])
        ),
        None,
    )
    if crossover == 0:
        crossover_mode = "stable_from_embedding"
    elif crossover is not None:
        crossover_mode = "stable_transition"
    else:
        crossover_mode = "no_stable_transition"
    return {
        "visual_logits": visual_logits,
        "prior_logits": prior_logits,
        "visual_minus_prior": visual_minus_prior,
        "stable_crossover_layer": crossover,
        "crossover_mode": crossover_mode,
        "num_states": len(visual_minus_prior),
    }
