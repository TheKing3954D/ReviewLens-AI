"""Run resumable, bounded Q2 extraction and embedding checks."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import tempfile
from time import perf_counter

import pyarrow as pa
import pyarrow.parquet as pq

from .cohort import open_subset, require, sha256_file
from .extraction import Instruct, Linguistic

MINILM = "sentence-transformers/all-MiniLM-L6-v2"
MINILM_REV = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
SPAN = pa.struct([("start", pa.int64()), ("end", pa.int64()), ("aspect", pa.string()),
                  ("context_start", pa.int64()), ("context_end", pa.int64()), ("context", pa.string())])
EVENT = pa.struct([("kind", pa.string()), ("term", pa.string()),
                   ("window_start", pa.int64()), ("window_end", pa.int64())])
EXTRACTION = pa.schema([("review_id", pa.string()), ("business_id", pa.string()), ("text", pa.string()),
                        ("text_sha256", pa.string()), ("spans", pa.list_(SPAN)),
                        ("events", pa.list_(EVENT)), ("windows", pa.int32()),
                        ("split_sentences", pa.int32()), ("extractor", pa.string()),
                        ("revision", pa.string())])
EMBEDDINGS = pa.schema([("review_id", pa.string()), ("text_sha256", pa.string()), ("mode", pa.string()),
                        ("start", pa.int64()), ("end", pa.int64()),
                        ("embedding", pa.list_(pa.float32(), 384))])


def peak_bytes():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def checkpoint(root, index, fingerprint, schema, produce):
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    target = root / f"{index:07}"
    if target.exists():
        record = json.loads((target / "receipt.json").read_text())
        require(record["key"] == fingerprint and sha256_file(target / "rows.parquet") == record["sha256"],
                "Existing checkpoint differs or is corrupt")
        return pq.read_table(target / "rows.parquet", schema=schema).to_pylist(), True
    with tempfile.TemporaryDirectory(dir=root) as staging:
        stage = Path(staging) / "commit"
        stage.mkdir()
        rows = produce()
        parquet = stage / "rows.parquet"
        pq.write_table(pa.Table.from_pylist(rows, schema=schema), parquet, compression="zstd")
        record = stage / "receipt.json"
        record.write_text(json.dumps({"key": fingerprint, "sha256": sha256_file(parquet)}))
        for file in (parquet, record):
            with file.open("rb") as stream:
                os.fsync(stream.fileno())
        stage.rename(target)
        parent = os.open(root, os.O_RDONLY)
        try:
            os.fsync(parent)
        finally:
            os.close(parent)
    return rows, False


class MiniLM:
    def __init__(self, path, device, batch=16):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch, self.device, self.batch = torch, device, batch
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        self.model = AutoModel.from_pretrained(path, local_files_only=True, trust_remote_code=False,
                                               use_safetensors=True).eval().to(device)

    def encode_tokens(self, sequences):
        torch = self.torch
        result = []
        for start in range(0, len(sequences), self.batch):
            inputs = self.tokenizer.pad([{"input_ids": [self.tokenizer.cls_token_id, *ids, self.tokenizer.sep_token_id]}
                                         for ids in sequences[start:start + self.batch]],
                                        return_tensors="pt").to(self.device)
            with torch.inference_mode():
                hidden = self.model(**inputs).last_hidden_state
                mask = inputs.attention_mask.unsqueeze(-1)
                pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
                norms = torch.linalg.vector_norm(pooled, dim=1)
                require(torch.isfinite(pooled).all().item() and (norms > 0).all().item(),
                        "Invalid MiniLM vectors")
                result.extend((pooled / norms[:, None]).cpu().tolist())
        require(all(len(vector) == 384 for vector in result), "Unexpected embedding dimension")
        return result

    def transform(self, records):
        import numpy as np

        inputs, metadata = [], []
        for row in records:
            ids = self.tokenizer.encode(row["text"], add_special_tokens=False, verbose=False)
            review = [ids[i:i + 254] for i in range(0, len(ids), 254)] or [[]]
            groups = [("review", None, None, review)]
            for span in row["spans"]:
                term = self.tokenizer.encode(span["aspect"], add_special_tokens=False, verbose=False)
                start, end = span["start"], span["end"]
                left = self.tokenizer.encode(row["text"][span["context_start"]:start],
                                             add_special_tokens=False, verbose=False)
                right = self.tokenizer.encode(row["text"][end:span["context_end"]],
                                              add_special_tokens=False, verbose=False)
                target = term[:252]
                budget = 253 - len(target)
                left_count = min(len(left), max(budget // 2, budget - len(right)))
                context = (left[-left_count:] if left_count else []) + target + [
                    self.tokenizer.sep_token_id] + right[:budget - left_count]
                groups.extend([("aspect", start, end, [term[:254]]), ("context", start, end, [context])])
            for mode, start, end, windows in groups:
                first = len(inputs)
                inputs.extend(windows)
                metadata.append((row, mode, start, end, first, len(inputs), [max(len(w), 1) for w in windows]))
        vectors = self.encode_tokens(inputs)
        result = []
        for row, mode, start, end, first, last, weights in metadata:
            vector = np.average(vectors[first:last], axis=0, weights=weights)
            norm = np.linalg.norm(vector)
            require(np.isfinite(norm) and norm > 0, "Invalid aggregated embedding")
            result.append({"review_id": row["review_id"], "text_sha256": row["text_sha256"], "mode": mode,
                           "start": start, "end": end, "embedding": (vector / norm).tolist()})
        return result


def run(args):
    file, count = open_subset(args.cohort, "pilot", args.manifest)
    require(1 <= args.limit <= min(count, 100), "Pilot must contain at most 100 preregistered reviews")
    return run_batches(args, file, count)


def run_batches(args, file, verified_count):
    """Process a caller-verified input stream and checkpoint each completed batch."""
    import importlib.metadata as distribution

    require(1 <= args.limit <= verified_count, "Requested reviews exceed the verified input")
    require(1 <= args.batch <= 16, "Pilot batch must be between 1 and 16")
    metrics = Counter()
    baseline = peak_bytes()
    started = perf_counter()
    model = None
    if args.device != "cpu" or args.kind != "spacy":
        import torch
        require(args.device != "mps" or torch.backends.mps.is_available(), "MPS is unavailable")
        require(args.device != "cuda" or torch.cuda.is_available(), "CUDA is unavailable")
    if args.kind == "spacy":
        require(args.device == "cpu", "spaCy baseline is CPU-only")
    code = {name: sha256_file(Path(__file__).with_name(name))
            for name in ("pilot.py", "extraction.py", "cohort.py")}
    packages = {name: distribution.version(name) for name in
                (("spacy", "en-core-web-sm") if args.kind == "spacy" else ("torch", "transformers"))}
    assets = {}
    if args.kind != "spacy":
        require(args.assets is not None, "Local checkpoint files are required")
        assets = {path.name: sha256_file(path) for path in sorted(args.assets.iterdir()) if path.is_file()}
        expected_assets = {
            "instruct": ("pytorch_model.bin", "04fc88e7bef79a41fda3ae215eb11f219dc504c6f35b1c7b33f77e7ed9348826"),
            "embedding": ("model.safetensors", "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db"),
        }
        filename, checksum = expected_assets[args.kind]
        require(assets.get(filename) == checksum, "Pinned model weight fingerprint mismatch")
    settings = digest([args.kind, args.device, args.manifest, args.batch, code, packages, assets])
    load = infer = 0.0
    reproducibility = None
    mps_allocated = mps_driver = 0

    def load_model():
        nonlocal model, load
        if model is None:
            start = perf_counter()
            if args.kind == "spacy":
                model = Linguistic()
            elif args.kind == "instruct":
                model = Instruct(args.assets, args.device, args.batch)
            else:
                model = MiniLM(args.assets, args.device, args.batch)
            load = perf_counter() - start
        return model

    for index, batch in enumerate(file.iter_batches(batch_size=args.batch)):
        remaining = args.limit - metrics["reviews"]
        if remaining <= 0:
            break
        reviews = batch.slice(0, remaining).to_pylist()
        metrics["reviews"] += len(reviews)
        metadata = [(row["review_id"], row["text_sha256"]) for row in reviews]
        if args.kind == "embedding":
            require(args.source is not None and args.source_kind in {"spacy", "instruct"},
                    "Embedding requires a verified extraction source")
            folder = args.source / f"{index:07}"
            extraction = folder / "rows.parquet"
            receipt = json.loads((folder / "receipt.json").read_text())
            require(receipt["sha256"] == sha256_file(extraction), "Extraction checkpoint corrupt")
            source = pq.read_table(extraction, schema=EXTRACTION).to_pylist()
            require([(row["review_id"], row["text_sha256"]) for row in source][:len(metadata)] == metadata,
                    "Extraction rows do not match the pilot")
            source = source[:len(metadata)]
            expected = Linguistic if args.source_kind == "spacy" else Instruct
            require(all((row["extractor"], row["revision"]) == (expected.name, expected.revision)
                        for row in source), "Extraction source identity mismatch")
            fingerprint = digest([settings, metadata, receipt["sha256"]])
        else:
            fingerprint = digest([settings, metadata])

        def produce():
            nonlocal infer, reproducibility, mps_allocated, mps_driver
            extractor = load_model()
            before = perf_counter()
            if args.kind == "embedding":
                result = extractor.transform(source)
            else:
                result = [{**row, **prediction, "extractor": extractor.name, "revision": extractor.revision}
                          for row, prediction in zip(reviews, extractor.extract(reviews), strict=True)]
            if args.device == "mps":
                torch.mps.synchronize()
                mps_allocated = max(mps_allocated, torch.mps.current_allocated_memory())
                mps_driver = max(mps_driver, torch.mps.driver_allocated_memory())
            if args.device == "cuda":
                torch.cuda.synchronize()
            infer += perf_counter() - before
            if args.kind == "embedding" and reproducibility is None:
                import numpy as np
                repeat = extractor.transform(source)
                reproducibility = float(np.max(np.abs(np.array([r["embedding"] for r in result]) -
                                                      np.array([r["embedding"] for r in repeat]))))
                require(reproducibility <= 1e-5, "Repeated embedding exceeded tolerance")
            return result

        rows, cached = checkpoint(args.output, index, fingerprint,
                                  EMBEDDINGS if args.kind == "embedding" else EXTRACTION, produce)
        metrics["cached_batches"] += cached
        metrics["computed_reviews"] += 0 if cached else len(reviews)
        for row in rows:
            if args.kind == "embedding":
                metrics[row["mode"]] += 1
            else:
                metrics["spans"] += len(row["spans"])
                metrics["empty_reviews"] += not row["spans"]
                metrics["windows"] += row["windows"]
                metrics["split_sentences"] += row["split_sentences"]
                metrics["reviews_with_invalid_output"] += bool(row["events"])
                for event in row["events"]:
                    metrics[event["kind"]] += 1
    require(metrics["reviews"] == args.limit, "Input ended before the verified target")
    return {"counts": dict(metrics), "device": args.device, "kind": args.kind,
            "asset_sha256": assets, "versions": packages, "load_seconds": load, "inference_seconds": infer,
            "job_seconds": perf_counter() - started, "peak_rss_bytes": peak_bytes(),
            "initial_peak_rss_bytes": baseline, "mps_max_sampled_model_bytes": mps_allocated,
            "mps_max_sampled_driver_bytes": mps_driver, "repeat_max_absolute_difference": reproducibility,
            "reviews_per_second": metrics["computed_reviews"] / infer if infer else None,
            "checkpoint_bytes": sum(path.stat().st_size for path in args.output.glob("*/rows.parquet"))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["instruct", "spacy", "embedding"])
    for name in ("cohort", "output", "assets", "source"):
        parser.add_argument(f"--{name}", type=Path, required=name in {"cohort", "output"})
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--source-kind", choices=["spacy", "instruct"])
    print(json.dumps(run(parser.parse_args()), sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
