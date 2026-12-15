"""Run training-only token and real Metal performance checks."""

import argparse
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from reviewlens.data.prepare_archive import sha256_file
from reviewlens.data.profile_archive import peak_bytes
from reviewlens.supervised.development import read_json, require
from reviewlens.supervised.transformer_data import TransformerData

CONFIG_PATH = Path("configs/phase3b-distilbert.json")
WEIGHTS = Path("runs/phase3b/pretrained")
ROOT = Path("runs/phase3b")
CACHE = Path("data/interim/phase3a-development")


def data():
    return TransformerData(CACHE, Path("configs/phase3a-gate.json"), Path("data/interim/phase2"))


def initialise(seed):
    require(torch.backends.mps.is_available(), "MPS is unavailable in this process.")
    require(
        os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "1", "Disable implicit MPS CPU fallback."
    )
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.mps.manual_seed(seed)
    torch.set_num_threads(2)


def pretrained(path):
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        path,
        num_labels=5,
        id2label={i: str(i + 1) for i in range(5)},
        label2id={str(i + 1): i for i in range(5)},
        local_files_only=True,
        attn_implementation="sdpa",
    )
    return tokenizer, model


def encode(tokenizer, texts):
    return tokenizer(texts, padding=False, truncation=False, verbose=False)["input_ids"]


def truncated(ids, limit):
    return ids if len(ids) <= limit else [*ids[: limit - 1], ids[-1]]


def collate(tokenizer, tokens, limit, *, multiple=16):
    return tokenizer.pad(
        {"input_ids": [truncated(ids, limit) for ids in tokens]},
        padding=True,
        pad_to_multiple_of=multiple,
        return_attention_mask=True,
        return_tensors="pt",
    ).to("mps")


def labels(stars, device="mps"):
    require(
        all(1 <= star <= 5 and isinstance(star, int) for star in stars),
        "Invalid 1–5 training label.",
    )
    return torch.tensor(stars, dtype=torch.long, device=device) - 1


def decode(logits):
    return (logits.argmax(-1) + 1).cpu().numpy()


def allocation():
    return {
        "mps_driver_bytes": torch.mps.driver_allocated_memory(),
        "mps_tensor_bytes": torch.mps.current_allocated_memory(),
        "process_peak_rss_bytes": peak_bytes(),
    }


def checked_memory(config):
    sample = allocation()
    require(
        sample["mps_driver_bytes"] <= config["mps_memory_budget_bytes"],
        "MPS driver exceeded its memory budget.",
    )
    return sample


def fetch(config):
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=config["model_id"],
        revision=config["revision"],
        local_dir=WEIGHTS,
        allow_patterns=[
            "config.json",
            "model.safetensors",
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.txt",
        ],
    )


def pilot(config, output):
    initialise(config["seed"])
    training = data()
    tokenizer, model = pretrained(WEIGHTS)
    texts, stars = training.training(10_000)
    tokens = [
        ids for i in range(0, len(texts), 256) for ids in encode(tokenizer, texts[i : i + 256])
    ]
    lengths = np.array(list(map(len, tokens)))
    audit = {
        "rows": len(tokens),
        "min": int(lengths.min()),
        "median": float(np.median(lengths)),
        "p90": float(np.percentile(lengths, 90)),
        "p95": float(np.percentile(lengths, 95)),
        "p99": float(np.percentile(lengths, 99)),
        "max": int(lengths.max()),
        "truncation": {
            str(n): {"count": int((lengths > n).sum()), "share": float((lengths > n).mean())}
            for n in (128, 256, 512)
        },
    }
    model = model.to("mps").train()
    optimiser = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], foreach=False)
    reviews = list(range(len(tokens)))
    random.Random(config["seed"]).shuffle(reviews)
    benchmarks = []
    for length, size in ((128, 16), (128, 32), (256, 8), (256, 16), (512, 4)):
        print(f"Benchmarking MPS forward/backward at {length} tokens, batch {size}", flush=True)
        batches = [reviews[i * size : (i + 1) * size] for i in range(8)]
        padded_tokens = 0
        losses, memories = [], []
        for index, keys in enumerate(batches):
            if index == 2:
                torch.mps.synchronize()
                started = time.perf_counter()
            inputs = collate(tokenizer, [tokens[i] for i in keys], length, multiple=1)
            targets = labels([stars[i] for i in keys])
            optimiser.zero_grad(set_to_none=True)
            before = model.classifier.weight.detach().clone() if index == 0 else None
            loss = model(**inputs, labels=targets).loss
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), config["clip_norm"], error_if_nonfinite=True
            )
            optimiser.step()
            torch.mps.synchronize()
            require(
                math.isfinite(loss.item()) and math.isfinite(norm.item()), "Non-finite Metal step."
            )
            if before is not None:
                require(
                    not torch.equal(before.cpu(), model.classifier.weight.detach().cpu()),
                    "MPS optimizer did not update classifier weights.",
                )
            memories.append(checked_memory(config))
            if index >= 2:
                losses.append(loss.item())
                padded_tokens += inputs["input_ids"].numel()
        elapsed = time.perf_counter() - started
        benchmarks.append(
            {
                "maximum_tokens": length,
                "batch": size,
                "warmup_steps": 2,
                "timed_steps": 6,
                "seconds": elapsed,
                "reviews_per_second": 6 * size / elapsed,
                "padded_tokens_per_second": padded_tokens / elapsed,
                "loss_range": [min(losses), max(losses)],
                "peak_sampled_memory": {
                    k: max(sample[k] for sample in memories) for k in memories[0]
                },
            }
        )
    del optimiser
    model.zero_grad(set_to_none=True)
    model.eval()
    torch.mps.empty_cache()
    inference = []
    with torch.inference_mode():
        first = collate(tokenizer, [tokens[i] for i in reviews[:32]], 128, multiple=1)
        reference = model(**first).logits.float().cpu()
        model.half()
        half = model(**first).logits.float().cpu()
        require(
            torch.isfinite(half).all() and torch.max(torch.abs(reference - half)).item() < 0.05,
            "Half-precision inference failed the numerical check.",
        )
        for length in (128, 256):
            for size in (32, 64, 96):
                group = sorted(reviews[: size * 4], key=lambda i: len(tokens[i]))
                inputs = [
                    collate(tokenizer, [tokens[i] for i in group[j : j + size]], length, multiple=1)
                    for j in range(0, len(group), size)
                ]
                model(**inputs[0])
                torch.mps.synchronize()
                started = time.perf_counter()
                for batch in inputs:
                    logits = model(**batch).logits
                    require(
                        bool(torch.isfinite(logits).all().item()), "Non-finite inference logits."
                    )
                torch.mps.synchronize()
                inference.append(
                    {
                        "maximum_tokens": length,
                        "batch": size,
                        "dtype": "float16",
                        "reviews_per_second": len(group) / (time.perf_counter() - started),
                        "memory": checked_memory(config),
                    }
                )
    result = {
        "status": "passed",
        "tokenizer_revision": config["revision"],
        "token_audit": audit,
        "training": benchmarks,
        "inference": inference,
        "half_check_max_logit_delta": torch.max(torch.abs(reference - half)).item(),
        "half_check_disagreements": int((reference.argmax(1) != half.argmax(1)).sum()),
        "mps_cpu_fallback": False,
        "seed": config["seed"],
        "checkpoint_files_sha256": {
            p.name: sha256_file(p) for p in WEIGHTS.iterdir() if p.is_file()
        },
        "versions": {
            name: importlib.metadata.version(name)
            for name in (
                "torch",
                "transformers",
                "tokenizers",
                "huggingface-hub",
                "safetensors",
                "numpy",
            )
        },
    }
    with output.open("x") as out:
        json.dump(result, out, indent=2)
        out.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    for name in ("gate-a.json", "gate-b.json"):
        require(read_json(ROOT / name)["status"] == "passed", f"Prerequisite not passed: {name}.")
    config = read_json(CONFIG_PATH)
    if args.fetch:
        fetch(config)
    pilot(config, ROOT / "gate-c.json")


if __name__ == "__main__":
    main()
