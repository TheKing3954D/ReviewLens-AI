"""Offline inference over synthetic examples with the frozen best checkpoint."""

import argparse
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from recovery import atomic_json, require, sha
from task07_restore import check_config, PAYLOAD
import json

SYNTHETIC = {
    "positive": "The food arrived hot, the staff were kind, and I would happily return.",
    "negative": "We waited an hour, the meal arrived cold, and the staff ignored our request.",
    "neutral": "We ordered lunch at the counter and sat by the window.",
    "mixed": "The pasta was excellent, but the wait was long and the dining room was noisy.",
}


def smoke(model_dir, device, output):
    best = json.loads((model_dir / "best.json").read_text())
    require(
        all(
            sha(model_dir / name) == digest for name, digest in best["checkpoint"]["files"].items()
        ),
        "Inference checkpoint or tokenizer fingerprint changed.",
    )
    check_config(json.loads((model_dir / "config.json").read_text()))
    manifest_path = Path("data/interim/phase3c-kaggle-private/manifest.json")
    require(sha(manifest_path) == PAYLOAD, "Configuration provenance changed.")
    identity = json.loads(Path("artifacts/phase3c/restored/identity.json").read_text())
    require(identity["cap"] == 256, "Unexpected deployed token cap.")
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable in this process.")
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model, info = AutoModelForSequenceClassification.from_pretrained(
        model_dir, local_files_only=True, use_safetensors=True, output_loading_info=True
    )
    require(
        not any(
            info.get(k)
            for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
        )
        and model.config.num_labels == 5
        and len(tokenizer) == model.config.vocab_size
        and tokenizer.pad_token_id == model.config.pad_token_id,
        "Incomplete model load or tokenizer mismatch.",
    )
    require(
        model.config.id2label == {i: str(i + 1) for i in range(5)}, "Loaded rating mapping differs."
    )
    torch.set_num_threads(2)
    model.to(device).eval()
    inputs = tokenizer(
        list(SYNTHETIC.values()), max_length=256, truncation=True, padding=True, return_tensors="pt"
    ).to(device)
    with torch.inference_mode():
        logits = model(**inputs).logits
        probabilities = logits.softmax(-1).cpu()
    require(
        logits.shape == (len(SYNTHETIC), 5)
        and torch.isfinite(logits).all()
        and torch.isfinite(probabilities).all()
        and (probabilities >= 0).all()
        and torch.allclose(probabilities.sum(-1), torch.ones(len(SYNTHETIC)), atol=1e-6),
        "Invalid inference outputs.",
    )
    atomic_json(
        output,
        {
            "status": "passed",
            "device": device,
            "torch": str(torch.__version__),
            "best_epoch": best["epoch"],
            "model_sha256": best["checkpoint"]["files"]["model.safetensors"],
            "training_token_cap": 256,
            "architecture_position_limit": 512,
            "label_to_rating": model.config.id2label,
            "cases": {
                key: {"prediction": int(prob.argmax()) + 1, "probabilities": prob.tolist()}
                for key, prob in zip(SYNTHETIC, probabilities, strict=True)
            },
            "purpose": "Synthetic API smoke only; no accuracy claim.",
        },
    )
    print(f"Gate C synthetic smoke passed on {device}.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=("cpu", "mps"), required=True)
    p.add_argument("--model", type=Path, default=Path("models/distilbert-200k"))
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    require(not a.output.exists(), "Preserve existing smoke report.")
    smoke(a.model, a.device, a.output)
