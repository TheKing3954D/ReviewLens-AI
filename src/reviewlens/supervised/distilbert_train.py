"""Train and select a DistilBERT checkpoint using verified development data."""

import argparse
from collections import Counter
from contextlib import nullcontext
import hashlib
import json
import math
from pathlib import Path
import random
import tempfile
import time

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, get_linear_schedule_with_warmup

from reviewlens.data.prepare_archive import sha256_file
from reviewlens.evaluation.rating_metrics import confusion, scores
from reviewlens.supervised.development import read_json, require
from reviewlens.supervised.distilbert_pilot import (
    CONFIG_PATH,
    ROOT,
    WEIGHTS,
    checked_memory,
    collate,
    data,
    decode,
    encode,
    initialise,
    labels,
    pretrained,
)


def write_json(path, data):
    with path.open("x", encoding="utf-8") as out:
        json.dump(data, out, indent=2)
        out.write("\n")


def verify_gates():
    records = {letter: read_json(ROOT / f"gate-{letter}.json") for letter in "abc"}
    require(
        all(row["status"] == "passed" for row in records.values()),
        "A mandatory gate has not passed.",
    )
    for name, digest in records["c"]["checkpoint_files_sha256"].items():
        require(sha256_file(WEIGHTS / name) == digest, "Pinned pretrained files changed.")
    return records


def training_batches(tokens, rows, size, rng):
    shuffled = list(range(rows))
    rng.shuffle(shuffled)
    batches = []
    for start in range(0, rows, size * 16):
        block = sorted(shuffled[start : start + size * 16], key=lambda i: len(tokens[i]))
        batches.extend(block[i : i + size] for i in range(0, len(block), size))
    rng.shuffle(batches)
    return batches


def predict(model, tokenizer, tokens, maximum, batch_size, dtype="float16"):
    result = np.empty(len(tokens), dtype=np.int8)
    indices = sorted(range(len(tokens)), key=lambda i: min(len(tokens[i]), maximum))
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(indices), batch_size):
            keys = indices[start : start + batch_size]
            inputs = collate(tokenizer, [tokens[i] for i in keys], maximum)
            context = (
                torch.autocast("mps", dtype=torch.float16) if dtype == "autocast" else nullcontext()
            )
            with context:
                output = model(**inputs).logits
            require(bool(torch.isfinite(output).all().item()), "Non-finite validation logits.")
            result[keys] = decode(output)
    return result


def selection(data_source, count, seed):
    chosen = sorted(random.Random(seed).sample(range(data_source.identity_count), count))
    cursor = 0
    offset = 0
    texts, stars = [], []
    for batch in data_source.validation(4096):
        end = offset + batch.num_rows
        local = []
        while cursor < len(chosen) and chosen[cursor] < end:
            local.append(chosen[cursor] - offset)
            cursor += 1
        if local:
            selected = batch.take(local)
            texts.extend(selected.column(0).to_pylist())
            stars.extend(selected.column(1).to_pylist())
        offset = end
        if cursor == len(chosen):
            break
    require(len(stars) == count, "Fixed validation slice is incomplete.")
    fingerprint = hashlib.sha256(np.array(chosen, dtype="<i8").tobytes()).hexdigest()
    return texts, stars, fingerprint


def choose_checkpoint(metrics):
    """Use macro-F1, with ties resolved by earliest epoch."""
    return max(range(len(metrics)), key=lambda i: metrics[i]["macro_f1"])


def save_checkpoint(model, tokenizer, path):
    path.mkdir()
    model.save_pretrained(path)
    tokenizer.save_pretrained(path)


def run(output, *, size, maximum, batch_size, accumulation, inference_batch, smoke=False):
    gates = verify_gates()
    config = read_json(CONFIG_PATH)
    require(
        any(
            run["maximum_tokens"] == maximum and run["batch"] == batch_size
            for run in gates["c"]["training"]
        ),
        "Training configuration was not benchmarked.",
    )
    require(
        any(
            run["maximum_tokens"] == maximum and run["batch"] == inference_batch
            for run in gates["c"]["inference"]
        ),
        "Inference configuration was not benchmarked.",
    )
    require(accumulation > 0, "Accumulation must be positive.")
    if output.exists():
        raise FileExistsError(output)
    initialise(config["seed"])
    started = time.perf_counter()
    dev = data()
    texts, stars = dev.training(size)
    if smoke:
        texts, stars = (
            texts[: batch_size * max(accumulation, 2)],
            stars[: batch_size * max(accumulation, 2)],
        )
    tokenizer, model = pretrained(WEIGHTS)
    model.to("mps")
    tokens = [
        ids for n in range(0, len(texts), 256) for ids in encode(tokenizer, texts[n : n + 256])
    ]
    del texts
    n_select = min(256 if smoke else config["selection_rows"], dev.identity_count)
    selected_text, selected_stars, selection_hash = selection(dev, n_select, config["seed"] + 501)
    selection_ids = [
        ids
        for n in range(0, len(selected_text), 256)
        for ids in encode(tokenizer, selected_text[n : n + 256])
    ]
    del selected_text
    optimiser = torch.optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
        foreach=False,
    )
    epochs = 1 if smoke else config["epochs"]
    updates = epochs * math.ceil(math.ceil(len(stars) / batch_size) / accumulation)
    schedule = get_linear_schedule_with_warmup(
        optimiser, int(updates * config["warmup_fraction"]), updates
    )
    rng = random.Random(config["seed"])
    history = []
    memory = []
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".distilbert-", dir=output.parent) as temporary:
        stage = Path(temporary) / "train"
        stage.mkdir(mode=0o700)
        for epoch in range(1, epochs + 1):
            epoch_start = time.perf_counter()
            batches = training_batches(tokens, len(stars), batch_size, rng)
            model.train()
            total_loss = 0.0
            seen = 0
            for offset in range(0, len(batches), accumulation):
                group = batches[offset : offset + accumulation]
                group_count = sum(map(len, group))
                optimiser.zero_grad(set_to_none=True)
                for keys in group:
                    inp = collate(tokenizer, [tokens[i] for i in keys], maximum)
                    loss = model(**inp, labels=labels([stars[i] for i in keys])).loss
                    value = loss.detach().item()
                    require(math.isfinite(value), "Training loss was non-finite.")
                    (loss * (len(keys) / group_count)).backward()
                    total_loss += value * len(keys)
                    seen += len(keys)
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), config["clip_norm"], error_if_nonfinite=True
                )
                optimiser.step()
                schedule.step()
                if offset % (accumulation * 5) == 0:
                    torch.mps.synchronize()
                    current = checked_memory(config)
                    memory.append(current)
                    if current["mps_driver_bytes"] >= config["mps_memory_budget_bytes"] * 0.62:
                        torch.mps.empty_cache()
                if offset % (accumulation * 25) == 0:
                    print(
                        f"Epoch {epoch}, {seen:,}/{len(stars):,}, mean loss {total_loss / seen:.4f}",
                        flush=True,
                    )
            memory.append(checked_memory(config))
            torch.mps.synchronize()
            torch.mps.empty_cache()
            training_seconds = time.perf_counter() - epoch_start
            select_start = time.perf_counter()
            # Score in FP32 on the fixed selection subset. The final MPS pass uses the
            # explicitly checked float16 checkpoint copy.
            predictions = predict(
                model, tokenizer, selection_ids, maximum, inference_batch, dtype="float32"
            )
            memory.append(checked_memory(config))
            torch.mps.empty_cache()
            metric = scores(confusion(selected_stars, predictions))
            history.append(
                {
                    "epoch": epoch,
                    "loss": total_loss / seen,
                    "training_seconds": training_seconds,
                    "selection_seconds": time.perf_counter() - select_start,
                    "selection": metric,
                }
            )
            checkpoint = stage / f"epoch-{epoch}"
            save_checkpoint(model, tokenizer, checkpoint)
            print(f"Epoch {epoch} selection macro-F1 {metric['macro_f1']:.4f}", flush=True)
        best = choose_checkpoint([row["selection"] for row in history]) + 1
        # Compare the saved checkpoint against the last in-memory epoch when selected.
        check_tokens = selection_ids[:32]
        reference = (
            predict(model, tokenizer, check_tokens, maximum, inference_batch, dtype="float32")
            if best == epochs
            else None
        )
        del model, optimiser, schedule
        torch.mps.empty_cache()
        reload = AutoModelForSequenceClassification.from_pretrained(
            stage / f"epoch-{best}", local_files_only=True, attn_implementation="sdpa"
        ).to("mps")
        actual = predict(reload, tokenizer, check_tokens, maximum, inference_batch, dtype="float32")
        require(
            reference is None or np.array_equal(reference, actual),
            "Checkpoint reload changed predictions.",
        )
        require(all(1 <= item <= 5 for item in actual), "Checkpoint predictions are out of range.")
        result = {
            "scope": "smoke" if smoke else "training",
            "requested_cohort": size,
            "training_rows": len(stars),
            "training_ratings": dict(Counter(stars)),
            "seed": config["seed"],
            "maximum_tokens": maximum,
            "batch_size": batch_size,
            "gradient_accumulation": accumulation,
            "inference_batch": inference_batch,
            "padding_multiple": 16,
            "allocator_reclamation_threshold_fraction": 0.62,
            "epochs": history,
            "selected_epoch": best,
            "selection_rows": n_select,
            "selection_ordinals_sha256": selection_hash,
            "checkpoint_reload_prediction_check": True,
            "checkpoint_sha256": sha256_file(stage / f"epoch-{best}/model.safetensors"),
            "gate_sha256": {key: sha256_file(ROOT / f"gate-{key}.json") for key in gates},
            "split_lock_sha256": dev.gate["split_lock_sha256"],
            "selector_sha256": dev.gate["selector_sha256"],
            "configuration": config,
            "versions": gates["c"]["versions"],
            "peak_sampled_memory": {key: max(x[key] for x in memory) for key in memory[0]},
            "total_seconds": time.perf_counter() - started,
            "test_accessed": False,
        }
        write_json(stage / "training.json", result)
        stage.rename(output)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--size", type=int, required=True)
    parser.add_argument("--maximum", type=int, required=True)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--accumulation", type=int, default=2)
    parser.add_argument("--inference-batch", type=int, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    run(
        args.output,
        size=args.size,
        maximum=args.maximum,
        batch_size=args.batch,
        accumulation=args.accumulation,
        inference_batch=args.inference_batch,
        smoke=args.smoke,
    )


if __name__ == "__main__":
    main()
