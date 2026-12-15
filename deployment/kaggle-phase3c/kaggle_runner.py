"""Offline, single-GPU DistilBERT scaling for the locked development cohorts."""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import random
import tempfile
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from rating_metrics import confusion, scores
from recovery import Store, cutoff, drill, kaggle_input, persistent_location, verify_live_receipt


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def digest_ids(ids):
    h = hashlib.sha256()
    for key in ids:
        h.update(key.encode() + b"\0")
    return h.hexdigest()


def atomic_json(path, content):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False, encoding="utf-8") as file:
        temporary = Path(file.name)
        json.dump(content, file, indent=2)
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())
    os.replace(temporary, path)


def parquet_batches(path, size=2048):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=size):
        yield batch.to_pydict()


def verify(root, expected_manifest):
    path = root / "manifest.json"
    check(len(expected_manifest) == 64 and digest(path) == expected_manifest, "Manifest fingerprint mismatch.")
    m = json.loads(path.read_text())
    check(all(m["configuration"].get(key) == value for key, value in {
        "model_id": "distilbert/distilbert-base-uncased",
        "revision": "12040accade4e8a0f71eabdb258fecc2e7e948be",
        "seed": 42, "learning_rate": 2e-5, "epochs": 2, "selection_rows": 8192,
        "weight_decay": 0.01, "warmup_fraction": 0.06, "clip_norm": 1.0,
    }.items()), "Research protocol mismatch.")
    fixed = {"train.parquet", "selection.parquet", "validation.parquet",
             "pretrained/config.json", "pretrained/model.safetensors", "pretrained/tokenizer.json",
             "pretrained/tokenizer_config.json", "pretrained/vocab.txt"}
    check(set(m["files"]) == fixed, "Unexpected payload manifest entries.")
    check({p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
          == fixed | {"manifest.json"}, "Unexpected payload contents.")
    for name, item in m["files"].items():
        file = root / name
        check(not file.is_symlink() and file.stat().st_size == item["bytes"] and digest(file) == item["sha256"],
              f"Payload integrity failure: {name}")
    spec = {"train": (200_000, "train_ids_sha256"),
            "validation": (708_045, "validation_ids_sha256"),
            "selection": (8192, "selection_ids_sha256")}
    identities = {}
    reference = np.zeros((5, 5), dtype=np.int64)
    for key, (count, fingerprint) in spec.items():
        ids, rating_counts = [], Counter()
        for b in parquet_batches(root / f"{key}.parquet"):
            expected = {"review_id", "text", "stars"} | ({"logistic_prediction"} if key != "train" else set())
            check(set(b) == expected and all(isinstance(x, str) and x for x in b["review_id"])
                  and all(isinstance(x, str) and x.strip() for x in b["text"]), "Unexpected cohort columns or values.")
            check(all(x in range(1, 6) for x in b["stars"]), "Invalid rating.")
            ids.extend(b["review_id"])
            rating_counts.update(b["stars"])
            if key == "validation":
                reference += confusion(b["stars"], b["logistic_prediction"])
        check(len(ids) == len(set(ids)) == count and digest_ids(ids) == m[fingerprint], f"Identity drift: {key}")
        if key == "train":
            check({str(k): v for k, v in rating_counts.items()} == m["training_ratings"], "Training label drift.")
        identities[key] = ids
    expected_positions = sorted(random.Random(m["configuration"]["seed"]+501).sample(range(708045), 8192))
    check(m["selection_positions"] == expected_positions and
          identities["selection"] == [identities["validation"][i] for i in expected_positions] and
          not set(identities["train"]).intersection(identities["validation"]), "Cohort isolation or selection drift.")
    check(reference.tolist() == m["logistic"]["confusion_matrix_true_rows_predicted_columns"],
          "Logistic reference matrix drift.")
    return m


def torch_runtime():
    import torch
    check(torch.cuda.is_available(), "A CUDA GPU is required.")
    torch.cuda.set_device(0)
    return torch


def model_from(root, seed):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True)
    net = AutoModelForSequenceClassification.from_pretrained(
        root, local_files_only=True, attn_implementation="sdpa", num_labels=5,
        id2label={i: str(i+1) for i in range(5)}, label2id={str(i+1): i for i in range(5)})
    return tokenizer, net.to("cuda:0")


def pack(tokenizer, batches, count, cap):
    tokens = np.full((count, cap), tokenizer.pad_token_id, dtype=np.int32)
    lengths = np.empty(count, dtype=np.int32)
    labels = np.empty(count, dtype=np.int8)
    offset = 0
    for batch in batches:
        encoded = tokenizer(batch["text"], truncation=False, padding=False, verbose=False)["input_ids"]
        for ids, stars in zip(encoded, batch["stars"], strict=True):
            if offset == count:
                return tokens, lengths, labels
            lengths[offset] = len(ids)
            row = ids if len(ids) <= cap else ids[:cap-1] + ids[-1:]
            tokens[offset, :len(row)] = row
            labels[offset] = stars - 1
            offset += 1
    check(offset == count, "Token cache row count mismatch.")
    return tokens, lengths, labels


def batches_for(lengths, size, seed, epoch=0):
    rng = random.Random(seed)
    for _ in range(epoch+1):
        order = list(range(len(lengths)))
        rng.shuffle(order)
        groups = []
        for start in range(0, len(order), size * 16):
            block = sorted(order[start:start+size*16], key=lambda i: lengths[i])
            groups.extend(block[i:i+size] for i in range(0, len(block), size))
        rng.shuffle(groups)
    return groups


def batch_tensors(torch, packed, indexes):
    tokens, lengths, labels = packed
    cap = tokens.shape[1]
    width = min(cap, math.ceil(int(lengths[indexes].max())/16)*16)
    mask = np.arange(width) < lengths[indexes, None]
    return {"input_ids": torch.as_tensor(tokens[indexes,:width], dtype=torch.long, device="cuda:0"),
            "attention_mask": torch.as_tensor(mask, dtype=torch.long, device="cuda:0"),
            "labels": torch.as_tensor(labels[indexes], dtype=torch.long, device="cuda:0")}


def update(torch, model, optimizer, scheduler, scaler, packed, group, config):
    optimizer.zero_grad(set_to_none=True)
    count = sum(map(len, group))
    total = 0
    for indexes in group:
        with torch.autocast("cuda", dtype=torch.float16, enabled=scaler.is_enabled()):
            loss = model(**batch_tensors(torch, packed, indexes)).loss
        value = loss.item()
        check(math.isfinite(value), "Non-finite training loss.")
        scaler.scale(loss * len(indexes)/count).backward()
        total += value * len(indexes)
    scaler.unscale_(optimizer)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config["clip_norm"])
    if not scaler.is_enabled():
        check(bool(torch.isfinite(norm).item()), "Non-finite gradient.")
    previous = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    if scaler.get_scale() >= previous:
        scheduler.step()
    return total, count


def infer(torch, model, packed, size, *, fp16=True):
    model.eval()
    predictions = np.empty(len(packed[2]), dtype=np.int8)
    order = np.argsort(packed[1], kind="stable")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=fp16):
        for start in range(0, len(order), size):
            keys = order[start:start+size]
            inputs = batch_tensors(torch, packed, keys)
            inputs.pop("labels")
            logits = model(**inputs).logits.float().cpu().numpy()
            check(np.isfinite(logits).all(), "Non-finite validation logits.")
            predictions[keys] = logits.argmax(axis=1) + 1
    return predictions


def save_state(torch, output, state):
    staging = Path(tempfile.mkdtemp(dir=output, prefix=".state-"))
    path = staging / "checkpoint.pt"
    try:
        torch.save(state, path)
        with path.open("rb") as stream:
            os.fsync(stream.fileno())
        # Publish the pointer after the checkpoint is complete. A prior pointer remains valid
        # if a session stops during serialization.
        previous = json.loads((output/"latest.json").read_text()) if (output/"latest.json").exists() else None
        target = output / staging.name.removeprefix(".")
        fingerprint = digest(path)
        staging.rename(target)
        atomic_json(output/"latest.json", {"directory": target.name, "sha256": fingerprint})
        if previous:
            import shutil
            name = safe_state_name(previous["directory"])
            shutil.rmtree(output/name)
    except BaseException:
        # A staged checkpoint may remain. Only latest.json authorizes loading.
        raise


def safe_state_name(name):
    check(name.startswith("state-") and Path(name).name == name and len(name) > 7, "Invalid checkpoint pointer.")
    return name


def restore(torch, output, identity, model, optimizer, scheduler, scaler):
    p = output/"latest.json"
    if not p.exists():
        return {"epoch": 0, "step": 0, "loss": 0.0, "seen": 0, "history": []}
    record = json.loads(p.read_text())
    ckpt = output/safe_state_name(record["directory"])/"checkpoint.pt"
    check(digest(ckpt) == record["sha256"], "Resume checkpoint fingerprint mismatch.")
    # Only restore this run's privately generated state and trusted pointer.
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    check(state["identity"] == identity, "Checkpoint protocol or payload differs.")
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    scaler.load_state_dict(state["scaler"])
    random.setstate(state["python"])
    numpy_state = list(state["numpy"])
    numpy_state[1] = np.asarray(numpy_state[1], dtype=np.uint32)
    np.random.set_state(tuple(numpy_state))
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state(state["cuda"], device=0)
    return state["progress"]


def persist(torch, output, identity, progress, model, optimizer, scheduler, scaler):
    numpy_state = list(np.random.get_state())
    numpy_state[1] = numpy_state[1].tolist()
    save_state(torch, output, {"identity": identity, "progress": progress,
                               "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                               "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                               "python": random.getstate(), "numpy": numpy_state,
                               "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state(0)})


def environment(torch):
    import importlib.metadata
    import sys
    versions = {p: importlib.metadata.version(p) for p in
                ("transformers", "tokenizers", "huggingface-hub", "safetensors", "pyarrow", "numpy")}
    for line in Path(__file__).with_name("requirements.txt").read_text().splitlines():
        if "==" in line:
            package, expected = line.split("==")
            check(versions[package] == expected, f"Pinned dependency mismatch: {package}")
            import importlib
            imported = importlib.import_module(package.replace("-", "_"))
            check(str(imported.__version__) == expected, f"Imported dependency mismatch: {package}")
    return {"python": sys.version.split()[0], "gpu": torch.cuda.get_device_name(0),
            "cuda": torch.version.cuda, "torch": str(torch.__version__),
            "packages": versions}


def backup(args, identity, *, final=False):
    if not args.store:
        return
    root = args.output
    names = {"identity.json"}
    for name in ("training.json", "comparison.json", "latest.json", "best.json", "confusion.csv"):
        if (root/name).is_file():
            names.add(name)
    if "latest.json" in names:
        pointer = json.loads((root/"latest.json").read_text())
        checkpoint = f"{safe_state_name(pointer['directory'])}/checkpoint.pt"
        check(digest(root/checkpoint) == pointer["sha256"], "Local checkpoint failed backup verification.")
        names.add(checkpoint)
    for directory in root.glob("epoch-*"):
        names.update(path.relative_to(root).as_posix() for path in directory.iterdir() if path.is_file())
    progress = root/"predictions"
    if (progress/"identity.json").exists():
        names.add("predictions/identity.json")
        for proof in progress.glob("[0-9]*.json"):
            names.add(proof.relative_to(root).as_posix())
            names.add(proof.with_suffix(".parquet").relative_to(root).as_posix())
    elapsed = args.backup.publish(root, names, identity)
    if final:
        args.backup.verify(identity)
    print(f"Verified local backup committed in {elapsed:.1f}s", flush=True)
    if args.publish_dataset:
        from kaggle_publication import KaggleTransport, Publisher
        pointer = args.store/"publication-verified.json"
        previous = json.loads(pointer.read_text())["version"] if pointer.exists() else args.publish_base
        check(previous >= args.publish_base, "Invalid remote publication anchor.")
        publisher = Publisher(KaggleTransport(args.publish_dataset), previous, args.deadline)
        verified = publisher.publish(args.backup, identity)
        atomic_json(pointer, verified)
        print("Verified private publication:", json.dumps(verified), flush=True)


def training_complete(path, identity):
    trained = json.loads(path.read_text())
    check(trained["identity"] == identity and [e["epoch"] for e in trained["epochs"]] == [1, 2]
          and all(e["training_rows"] == 200000 and e["selection"]["reviews"] == 8192 for e in trained["epochs"])
          and trained["selected"] == max(trained["epochs"], key=lambda e: e["selection"]["macro_f1"]),
          "Training report is incomplete or belongs to another run.")
    return trained


def run(args):
    from transformers import get_linear_schedule_with_warmup
    torch = torch_runtime()
    started = time.perf_counter()
    manifest = verify(args.data, args.manifest_sha256)
    if args.mode == "verify":
        print(json.dumps({**environment(torch), "cuda_free_and_total_bytes": torch.cuda.mem_get_info(0)}))
        return
    config = manifest["configuration"]
    identity = {"manifest_sha256": args.manifest_sha256, "runner_sha256": digest(Path(__file__)),
                "metrics_sha256": digest(Path(__file__).with_name("rating_metrics.py")),
                "recovery_sha256": digest(Path(__file__).with_name("recovery.py")),
                "requirements_sha256": digest(Path(__file__).with_name("requirements.txt")),
                "batch": args.batch, "accumulation": args.accumulation, "inference_batch": args.inference_batch,
                "cap": 256, "fp16_training": args.fp16, "environment": environment(torch)}
    if args.mode in {"train", "evaluate"}:
        check((args.batch, args.accumulation, args.inference_batch, args.fp16) == (16, 2, 64, False),
              "Phase 3C protocol requires FP32 training and batch settings 16/2/64.")
        check(args.store and args.approve_full and args.deadline, "An approved persistent run and shared deadline are required.")
        if args.publish_dataset:
            from kaggle_publication import drill_receipt
            check(args.publish_receipt and args.publish_base >= 1, "Publication receipt and version anchor required.")
            drill_receipt(args.publish_receipt, args.publish_dataset)
            destination = args.store.resolve()
            check(destination.is_relative_to("/kaggle/working") and destination.name == "interactive-backup"
                  and args.output.resolve().parent == destination.parent, "Invalid interactive staging path.")
        elif args.native_segment:
            check(args.native_drill_input is not None, "A saved native drill input is required.")
            drill("confirm", kaggle_input(args.native_drill_input), "native-preflight", args.challenge, version_only=True)
            destination = args.store.resolve()
            check(destination.is_relative_to("/kaggle/working") and destination.name == "segment-backup"
                  and args.output.resolve().parent == destination.parent, "Invalid native output staging path.")
        else:
            destination = persistent_location(args.store, args.output)
            verify_live_receipt(destination, args.challenge)
        args.backup = Store(destination/"research")
        if not args.output.exists() and (args.backup.path/"latest.json").exists():
            args.backup.restore(args.output, identity)
        elif args.output.exists() and (args.backup.path/"latest.json").exists():
            remote = args.backup.read()
            local = args.output/"latest.json"
            check(remote["identity"] == identity and
                  ("latest.json" not in remote["files"] or (local.exists() and digest(local) == remote["files"]["latest.json"])),
                  "Local progress differs from committed backup. Resume into a fresh work directory.")
    args.output.mkdir(parents=True, exist_ok=True)
    atomic_path = args.output/"identity.json"
    if atomic_path.exists():
        check(json.loads(atomic_path.read_text()) == identity, "Output directory belongs to a different run.")
    else:
        atomic_json(atomic_path, identity)
    if args.mode == "evaluate":
        if cutoff(args.deadline, args.reserve_seconds):
            return
        return evaluate(args, torch, manifest, identity)
    if args.mode == "train":
        check(args.approve_full, "Explicit full-run approval is required.")
        check(args.benchmark is not None, "A completed benchmark is required.")
        bench = json.loads(args.benchmark.read_text())
        if args.native_segment or (args.output/"latest.json").exists():
            check(bench["status"] == "measured" and bench["identity"] == identity and bench["memory_ok"],
                  "Resumed GPU failed the benchmark safety gate.")
        else:
            assert_feasible(bench, identity, args.session_hours)
        check(args.smoke_report is not None, "A completed smoke test is required.")
        smoke = json.loads(args.smoke_report.read_text())
        check(smoke["status"] == "passed" and smoke["identity"] == identity, "Smoke test settings differ.")
        if (args.output/"training.json").exists():
            training_complete(args.output/"training.json", identity)
            backup(args, identity)
            return
        if cutoff(args.deadline, args.reserve_seconds):
            return
    tokenizer, model = model_from(args.data/"pretrained", config["seed"])
    training_rows = 200000 if args.mode in {"train", "benchmark"} else args.batch*args.accumulation*2
    packed = pack(tokenizer, parquet_batches(args.data/"train.parquet"), training_rows, 256)
    selection_rows = 256 if args.mode == "smoke" else 8192
    selection = pack(tokenizer, parquet_batches(args.data/"selection.parquet"), selection_rows, 256)
    steps = 2 * math.ceil(math.ceil(training_rows / args.batch)/args.accumulation)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"], foreach=False)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(steps*config["warmup_fraction"]), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=args.fp16)
    torch.cuda.reset_peak_memory_stats()
    if args.mode in {"smoke", "benchmark"}:
        return probe(args, torch, model, tokenizer, optimizer, scheduler, scaler, packed, selection, config, identity, started)
    progress = restore(torch, args.output, identity, model, optimizer, scheduler, scaler)
    if progress["history"]:
        atomic_json(args.output/"best.json", max(progress["history"], key=lambda e: e["selection"]["macro_f1"]))
    for epoch in range(progress["epoch"], 2):
        order = batches_for(packed[1], args.batch, config["seed"], epoch)
        groups = [order[i:i+args.accumulation] for i in range(0, len(order), args.accumulation)]
        model.train()
        tick = time.perf_counter()
        for step in range(progress["step"], len(groups)):
            value, seen = update(torch, model, optimizer, scheduler, scaler, packed, groups[step], config)
            progress["loss"] += value
            progress["seen"] += seen
            progress["step"] = step + 1
            pause = cutoff(args.deadline, args.reserve_seconds)
            if pause or progress["step"] % 500 == 0:
                progress["training_seconds"] = progress.get("training_seconds", 0) + time.perf_counter()-tick
                persist(torch, args.output, identity, progress, model, optimizer, scheduler, scaler)
                backup(args, identity)
                tick = time.perf_counter()
                if pause:
                    print("Paused at a verified optimizer boundary. Persist output before ending the session.")
                    return
                print(f"Epoch {epoch+1}, optimizer batches {progress['step']}/{len(groups)}", flush=True)
        progress["training_seconds"] = progress.get("training_seconds", 0) + time.perf_counter()-tick
        check(progress["seen"] == 200000, "Epoch coverage failed.")
        if cutoff(args.deadline, args.reserve_seconds):
            persist(torch, args.output, identity, progress, model, optimizer, scheduler, scaler)
            backup(args, identity)
            return
        prediction = infer(torch, model, selection, args.inference_batch, fp16=False)
        metric = scores(confusion(selection[2]+1, prediction))
        checkpoint = save_epoch(model, tokenizer, args.output, epoch+1)
        progress["history"].append({"epoch": epoch+1, "loss": progress["loss"]/progress["seen"],
                                    "selection": metric, "training_seconds": progress["training_seconds"],
                                    "checkpoint": checkpoint, "training_rows": progress["seen"], "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved()})
        atomic_json(args.output/"best.json", max(progress["history"], key=lambda e: e["selection"]["macro_f1"]))
        progress.update(epoch=epoch+1, step=0, loss=0.0, seen=0, training_seconds=0)
        persist(torch, args.output, identity, progress, model, optimizer, scheduler, scaler)
        backup(args, identity)
        if epoch == 0 and cutoff(args.deadline, args.reserve_seconds):
            return
    best = max(progress["history"], key=lambda m: m["selection"]["macro_f1"])
    atomic_json(args.output/"training.json", {"identity": identity, "epochs": progress["history"], "selected": best})
    backup(args, identity)


def save_epoch(model, tokenizer, output, epoch):
    with tempfile.TemporaryDirectory(dir=output, prefix=".epoch-") as temporary:
        stage = Path(temporary) / "files"
        stage.mkdir()
        model.save_pretrained(stage)
        tokenizer.save_pretrained(stage)
        fingerprint = digest(stage / "model.safetensors")
        files = {path.name: digest(path) for path in stage.iterdir() if path.is_file()}
        name = f"epoch-{epoch}-{fingerprint}"
        published = output/name
        if not published.exists():
            stage.rename(published)
        check(all(digest(published/key) == value for key, value in files.items()), "Epoch files changed.")
        return {"directory": name, "files": files}


def probe(args, torch, model, tokenizer, optimizer, scheduler, scaler, packed, selection, config, identity, started):
    clock = time.perf_counter()
    seen, steps, minimum = 0, 0, math.inf
    before = model.classifier.weight.detach().clone()
    order = batches_for(packed[1], args.batch, config["seed"])
    model.train()
    for start in range(0, len(order), args.accumulation):
        value, count = update(torch, model, optimizer, scheduler, scaler, packed,
                              order[start:start+args.accumulation], config)
        steps += 1
        minimum = min(value/count, minimum)
        if steps == 3 and args.mode == "benchmark":
            torch.cuda.synchronize()
            clock, seen = time.perf_counter(), 0
        else:
            seen += count
        if (args.mode == "benchmark" and steps > 3 and time.perf_counter()-clock >= args.seconds):
            break
    torch.cuda.synchronize()
    seconds = time.perf_counter()-clock
    check(not torch.equal(before, model.classifier.weight), "Smoke/benchmark optimizer did not change weights.")
    clock = time.perf_counter()
    prediction = infer(torch, model, selection, args.inference_batch, fp16=False)
    selection_seconds = time.perf_counter()-clock
    clock = time.perf_counter()
    infer(torch, model, selection, args.inference_batch)
    inference_seconds = time.perf_counter()-clock
    device_memory = torch.cuda.get_device_properties(0).total_memory
    reserved = torch.cuda.max_memory_reserved()
    if args.mode == "smoke":
        entry = save_epoch(model, tokenizer, args.output, 0)
        loaded_tokenizer, loaded = model_from(args.output/entry["directory"], config["seed"])
        check(loaded_tokenizer.pad_token_id == tokenizer.pad_token_id and
              np.array_equal(prediction, infer(torch, loaded, selection, args.inference_batch, fp16=False)),
              "Smoke checkpoint reload changed predictions.")
        atomic_json(args.output/"smoke.json", {"status": "passed", "identity": identity, "checkpoint": entry,
                                             "selection": scores(confusion(selection[2]+1,prediction))})
        print("Smoke passed.")
        return
    check(steps > 3 and seen and seconds >= 60, "Benchmark sample was too short.")
    throughput = seen / seconds
    estimate = (400000/throughput + selection_seconds*2 + inference_seconds*708045/8192
                + max(0, time.perf_counter()-started-seconds-selection_seconds-inference_seconds))
    report = {"status": "measured", "identity": identity, "timed_reviews": seen,
              "timed_seconds": seconds, "training_reviews_per_second": throughput,
              "selection_seconds": selection_seconds, "inference_reviews_per_second": 8192/inference_seconds,
              "projected_total_seconds": estimate, "budgeted_seconds_with_margin": estimate*1.25,
              "device_memory_bytes": device_memory, "peak_cuda_reserved_bytes": reserved,
              "minimum_batch_mean_loss": minimum, "memory_ok": reserved <= 0.85*device_memory}
    atomic_json(args.output/"benchmark.json", report)
    print(json.dumps(report, indent=2))


def assert_feasible(bench, identity, session_hours):
    check(bench["status"] == "measured" and bench["identity"] == identity and bench["memory_ok"]
          and session_hours > 0 and bench["budgeted_seconds_with_margin"] <= session_hours*3600,
          "Benchmark provenance, memory headroom, or available runtime failed the full-run gate.")


def verified_predictions(shard, proof, batch):
    check(json.loads(proof.read_text()) == {"sha256": digest(shard)}, "Prediction shard integrity failed.")
    records = pq.read_table(shard).to_pydict()
    check(records["review_id"] == batch["review_id"] and records["stars"] == batch["stars"]
          and records["logistic"] == batch["logistic_prediction"]
          and len(records["distilbert"]) == len(batch["stars"]), "Resumed prediction alignment failed.")
    return records


def evaluate(args, torch, manifest, identity):
    start = time.perf_counter()
    trained = training_complete(args.output/"training.json", identity)
    entry = trained["selected"]["checkpoint"]
    directory = entry["directory"]
    check(Path(directory).name == directory and directory.startswith("epoch-"), "Invalid epoch path.")
    checkpoint = args.output/directory
    check(all(digest(checkpoint/name) == value for name, value in entry["files"].items()), "Epoch integrity mismatch.")
    tokenizer, model = model_from(checkpoint, manifest["configuration"]["seed"])
    shards = args.output/"predictions"
    shards.mkdir(exist_ok=True)
    eval_identity = {"training_sha256": digest(args.output/"training.json"),
                     "validation_sha256": manifest["files"]["validation.parquet"]["sha256"]}
    marker = shards/"identity.json"
    if marker.exists():
        check(json.loads(marker.read_text()) == eval_identity, "Prediction shards belong to a different evaluation.")
    else:
        atomic_json(marker, eval_identity)
    matrix = np.zeros((5,5), dtype=np.int64)
    h = hashlib.sha256()
    n = 0
    expected_files = set()
    for index, batch in enumerate(parquet_batches(args.data/"validation.parquet")):
        size = len(batch["stars"])
        shard = shards/f"{index:05d}.parquet"
        proof = shard.with_suffix(".json")
        expected_files.update((shard.name, proof.name))
        if not proof.exists():
            packed = pack(tokenizer, [batch], size, 256)
            pred = infer(torch, model, packed, args.inference_batch)
            with tempfile.TemporaryDirectory(dir=shards) as tmp:
                p = Path(tmp)/shard.name
                pq.write_table(pa.table({"review_id": batch["review_id"], "stars": batch["stars"],
                                         "distilbert": pred, "logistic": batch["logistic_prediction"]}), p,
                               compression="zstd")
                os.replace(p, shard)
                atomic_json(proof, {"sha256": digest(shard)})
        records = verified_predictions(shard, proof, batch)
        matrix += confusion(records["stars"], records["distilbert"])
        for key in records["review_id"]:
            h.update(key.encode() + b"\0")
        n += size
        if cutoff(args.deadline, args.reserve_seconds):
            backup(args, identity)
            print("Paused after an aligned, backed-up prediction shard.")
            return
        if (index + 1) % 32 == 0:
            backup(args, identity)
        if index % 16 == 0:
            print(f"Validation {n:,}/708,045", flush=True)
    check({p.name for p in shards.iterdir() if p.is_file()} == expected_files | {"identity.json"}
          and n == 708045 and h.hexdigest() == manifest["validation_ids_sha256"], "Incomplete or extra predictions.")
    neural, logistic = scores(matrix), manifest["logistic"]
    atomic_json(args.output/"comparison.json", {"identity": identity, "validation_identity": eval_identity,
                "review_ids_sha256": h.hexdigest(), "reviews": n, "distilbert": neural, "logistic": logistic,
                "macro_f1_delta": neural["macro_f1"]-logistic["macro_f1"],
                "accuracy_delta": neural["accuracy"]-logistic["accuracy"],
                "ordinal_mae_delta": neural["ordinal_mae"]-logistic["ordinal_mae"],
                "this_session_seconds": time.perf_counter()-start,
                "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(), "test_accessed": False})
    import csv
    with tempfile.NamedTemporaryFile(mode="w", dir=args.output, delete=False, newline="") as tmp:
        writer = csv.writer(tmp)
        writer.writerow(["true/predicted", 1, 2, 3, 4, 5])
        writer.writerows([[i+1, *row] for i, row in enumerate(matrix.tolist())])
        tmp_path = Path(tmp.name)
    os.replace(tmp_path, args.output/"confusion.csv")
    backup(args, identity, final=True)
    print(f"Full-validation macro-F1: {neural['macro_f1']:.5f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("verify", "smoke", "benchmark", "train", "evaluate"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--accumulation", type=int, default=2)
    parser.add_argument("--inference-batch", type=int, default=64)
    parser.add_argument("--fp16", action="store_true", help="Explicit change to FP16 autocast training with scaling.")
    parser.add_argument("--seconds", type=int, default=180)
    parser.add_argument("--benchmark", type=Path)
    parser.add_argument("--smoke-report", type=Path)
    parser.add_argument("--store", type=Path)
    parser.add_argument("--native-segment", action="store_true")
    parser.add_argument("--publish-dataset")
    parser.add_argument("--publish-base", type=int, default=0)
    parser.add_argument("--publish-receipt", type=Path)
    parser.add_argument("--native-drill-input", type=Path)
    parser.add_argument("--challenge")
    parser.add_argument("--deadline", type=float, default=0)
    parser.add_argument("--reserve-seconds", type=float, default=900)
    parser.add_argument("--session-hours", type=float, default=0)
    parser.add_argument("--approve-full", action="store_true")
    args = parser.parse_args()
    check(min(args.batch, args.accumulation, args.inference_batch, args.seconds) > 0, "Batch and time settings must be positive.")
    check(args.mode != "benchmark" or args.seconds >= 60, "Use at least 60 timed benchmark seconds.")
    run(args)
