"""Verify the locked 200k cohort and measure sustained Metal feasibility."""

import argparse
from collections import Counter
import hashlib
import math
from pathlib import Path
import random
import subprocess
import time

import torch
from transformers import get_linear_schedule_with_warmup

from reviewlens.data.prepare_archive import MANIFEST, QUARANTINE, RANKED, sha256_file
from reviewlens.data.prepare_splits import nested_ranks
from reviewlens.supervised.development import (
    TestAccessError,
    checked_parquet,
    ordered,
    read_json,
    require,
    rows,
)
from reviewlens.supervised.distilbert_pilot import (
    CONFIG_PATH,
    WEIGHTS,
    allocation,
    checked_memory,
    collate,
    data,
    encode,
    initialise,
    labels,
    pretrained,
)
from reviewlens.supervised.distilbert_train import training_batches, verify_gates, write_json

SIZE = 200_000
PHASE2 = Path("data/interim/phase2")
OUTPUT = Path("runs/phase3c")


def prove_cohort(candidate_rows, training_rows, excluded_ids, *, size, train_count, seed):
    expected = nested_ranks(train_count, (size,), seed + 1)
    by_source, ids = {}, set()
    for source, review_id, rank in candidate_rows:
        require(
            source not in by_source and review_id not in ids and review_id not in excluded_ids,
            "Repeated or excluded candidate identity.",
        )
        by_source[source] = (review_id, rank)
        ids.add(review_id)
    require(len(ids) == size, "Candidate count differs from requested cohort.")
    matched = []
    for ordinal, (source, review_id) in enumerate(training_rows):
        rank = expected.get(ordinal)
        observed = by_source.get(source)
        require(
            observed == ((review_id, rank) if rank is not None else None),
            "Candidate differs from locked training rank or identity.",
        )
        if rank is not None:
            matched.append((rank, review_id))
    require(len(matched) == size, "Incomplete candidate proof.")
    matched.sort()
    return hashlib.sha256(b"".join(key.encode() + b"\0" for _, key in matched)).hexdigest()


def verify():
    gates = verify_gates()
    dev = data()
    baseline = read_json(Path("runs/phase3a/200000/metrics.json"))
    prior = read_json(Path("runs/phase3b/distilbert-10000/training.json"))
    gate_hash = sha256_file(dev.path / "gate.json")
    require(
        baseline["training_rows"] == SIZE
        and baseline["gate_sha256"] == gate_hash
        and baseline["selector_sha256"] == dev.gate["selector_sha256"]
        and baseline["split_lock_sha256"] == dev.gate["split_lock_sha256"]
        and sha256_file(Path("runs/phase3a/200000/pipeline.joblib")) == baseline["pipeline_sha256"],
        "Baseline cohort or artifact provenance differs.",
    )
    config = read_json(CONFIG_PATH)
    require(
        prior["configuration"] == config and gates["c"]["tokenizer_revision"] == config["revision"],
        "Pretrained revision or pipeline configuration differs.",
    )
    try:
        dev.test()
    except TestAccessError:
        pass
    else:
        raise ValueError("Development loader allowed test access.")
    train_path = PHASE2 / "development/train.parquet"
    require(
        sha256_file(train_path) == baseline["selector_sha256"]["train"],
        "Training selector hash changed.",
    )
    excluded = {review for _, review in ordered(checked_parquet(dev.selector, MANIFEST))}
    excluded.update(
        review for _, review, _ in rows(checked_parquet(PHASE2 / "quarantine.parquet", QUARANTINE))
    )
    train = checked_parquet(train_path, MANIFEST)
    digest = prove_cohort(
        rows(checked_parquet(PHASE2 / "development/q1_train_candidates.parquet", RANKED)),
        ordered(train),
        excluded,
        size=SIZE,
        train_count=train.metadata.num_rows,
        seed=read_json(PHASE2 / "split-lock.json")["seed"],
    )
    _, stars = dev.training(SIZE)
    counts = {str(k): v for k, v in Counter(stars).items()}
    require(counts == baseline["training_ratings"], "Candidate rating distribution changed.")
    return {
        "gate_a": "passed",
        "gate_b": "passed",
        "training_rows": SIZE,
        "rating_distribution": counts,
        "ordered_training_ids_sha256": digest,
        "selector_sha256": baseline["selector_sha256"],
        "split_lock_sha256": baseline["split_lock_sha256"],
        "development_gate_sha256": gate_hash,
        "pretrained": str(WEIGHTS),
        "pretrained_files_sha256": gates["c"]["checkpoint_files_sha256"],
        "revision": config["revision"],
        "test_accessed": False,
        "test_exclusion": "Rechecked candidate membership against the byte-verified training selector and reused Phase 2/3A split isolation.",
    }


def system_memory():
    result = {}
    for key, command in (
        ("pressure_level", ["/usr/sbin/sysctl", "-n", "kern.memorystatus_vm_pressure_level"]),
        ("swap", ["/usr/sbin/sysctl", "-n", "vm.swapusage"]),
        ("pressure_summary", ["/usr/bin/memory_pressure", "-Q"]),
    ):
        out = subprocess.run(command, text=True, capture_output=True, check=False, timeout=5)
        result[key] = out.stdout.strip() if out.returncode == 0 else None
    return result


def benchmark(seconds):
    config = read_json(CONFIG_PATH)
    verification = read_json(OUTPUT / "verification.json")
    require(
        verification["gate_a"] == verification["gate_b"] == "passed",
        "Cohort verification is incomplete.",
    )
    verify_gates()
    initialise(config["seed"])
    initial_memory = system_memory()
    start = time.perf_counter()
    texts, stars = data().training(SIZE)
    tokenizer, model = pretrained(WEIGHTS)
    require(
        model.config.num_labels == 5 and model.config.id2label == {i: str(i + 1) for i in range(5)},
        "Fresh classifier architecture or star mapping differs.",
    )
    tokens = [
        ids
        for offset in range(0, SIZE, 256)
        for ids in encode(tokenizer, texts[offset : offset + 256])
    ]
    del texts
    batches = training_batches(tokens, SIZE, 16, random.Random(config["seed"]))
    preparation_seconds = time.perf_counter() - start
    model.to("mps").train()
    optim = torch.optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
        foreach=False,
    )
    updates = 2 * math.ceil(len(batches) / 2)
    schedule = get_linear_schedule_with_warmup(
        optim, int(updates * config["warmup_fraction"]), updates
    )
    memory, windows, os_samples = [], [], []
    losses = []
    weights = model.classifier.weight.detach().cpu().clone()
    seen = 0
    window_seen = 0
    status, reason = "measured", None
    started = time.perf_counter()
    window_start = started
    try:
        for offset in range(0, len(batches), 2):
            optim.zero_grad(set_to_none=True)
            group = batches[offset : offset + 2]
            denominator = sum(map(len, group))
            for keys in group:
                inputs = collate(tokenizer, [tokens[i] for i in keys], 256)
                loss = model(**inputs, labels=labels([stars[i] for i in keys])).loss
                value = loss.detach().item()
                require(math.isfinite(value), "Non-finite loss.")
                (loss * len(keys) / denominator).backward()
                losses.append(value)
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), config["clip_norm"], error_if_nonfinite=True
            )
            optim.step()
            schedule.step()
            seen += denominator
            window_seen += denominator
            if offset % 10 == 0:
                torch.mps.synchronize()
                sample = allocation()
                memory.append(sample)
                checked_memory(config)
                if sample["mps_driver_bytes"] >= config["mps_memory_budget_bytes"] * 0.62:
                    torch.mps.empty_cache()
            now = time.perf_counter()
            if now - window_start >= 30:
                torch.mps.synchronize()
                now = time.perf_counter()
                rate = window_seen / (now - window_start)
                windows.append(rate)
                os_samples.append(system_memory())
                print(f"Benchmark {seen:,} reviews, recent {rate:.1f} reviews/sec", flush=True)
                window_start, window_seen = now, 0
            if now - started >= seconds:
                break
        require(
            not torch.equal(weights, model.classifier.weight.detach().cpu()),
            "Optimizer did not update weights.",
        )
    except (RuntimeError, ValueError) as exc:
        status, reason = "failed", str(exc)
    elapsed = time.perf_counter() - started
    latest = windows[-2:] or [seen / elapsed]
    sustained = sum(latest) / len(latest)
    prior_train = read_json(Path("runs/phase3b/distilbert-10000/training.json"))
    prior_validation = read_json(Path("runs/phase3b/validation/comparison.json"))
    overhead = sum(epoch["selection_seconds"] for epoch in prior_train["epochs"]) + 10
    return {
        "status": status,
        "failure": reason,
        "configuration": config,
        "microbatch": 16,
        "accumulation": 2,
        "padding_multiple": 16,
        "cap": 256,
        "training_population_loaded": len(tokens),
        "benchmarked_rows": seen,
        "elapsed_seconds": elapsed,
        "preparation_seconds": preparation_seconds,
        "window_reviews_per_second": windows,
        "sustained_reviews_per_second": sustained,
        "loss_range": [min(losses), max(losses)] if losses else None,
        "peak_sampled_memory": {key: max(x[key] for x in memory) for key in memory[0]}
        if memory
        else {},
        "initial_system_memory": initial_memory,
        "window_system_memory": os_samples,
        "final_system_memory": system_memory(),
        "projected_two_epoch_training_seconds": 2 * SIZE / sustained if sustained else None,
        "projected_epoch_selection_and_checkpoint_seconds": overhead,
        "previous_full_validation_seconds": prior_validation["total_seconds"],
        "projected_end_to_end_seconds": preparation_seconds
        + 2 * SIZE / sustained
        + overhead
        + prior_validation["total_seconds"]
        if sustained
        else None,
        "test_accessed": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("verify", "benchmark"))
    parser.add_argument("--seconds", type=int, default=180)
    args = parser.parse_args()
    OUTPUT.mkdir(mode=0o700, exist_ok=True)
    if args.action == "verify":
        write_json(OUTPUT / "verification.json", verify())
    else:
        write_json(OUTPUT / "benchmark.json", benchmark(args.seconds))


if __name__ == "__main__":
    main()
