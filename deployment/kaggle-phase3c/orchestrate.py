"""Run the approved Kaggle workflow under one end-to-end session budget."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
import sys
import time

from recovery import (
    Store,
    cutoff,
    kaggle_input,
    persistent_location,
    require,
    sha,
    verify_live_receipt,
)


@contextmanager
def writer_lock(destination):
    lock = destination / "writer.lock"
    try:
        lock.mkdir()
    except FileExistsError as error:
        raise ValueError(
            "A writer lock exists. Confirm the prior process is gone before clearing it."
        ) from error
    try:
        yield
    finally:
        lock.rmdir()


def execute(args, invoke=None):
    require(args.approve, "Explicit Phase 3C approval is required.")
    require(
        0 < args.session_hours <= 6 and args.reserve_seconds >= 900,
        "Use up to six available hours and reserve at least 900 seconds.",
    )
    deadline = min(args.deadline or float("inf"), time.time() + args.session_hours * 3600)
    require(
        not cutoff(deadline, args.reserve_seconds),
        "The session has already reached its backup reserve.",
    )
    native = getattr(args, "native_drill_input", None)
    interactive = getattr(args, "publish_dataset", None)
    if interactive:
        from kaggle_publication import KaggleTransport, download, drill_receipt
        from recovery import atomic_json

        require(
            not native
            and args.publish_receipt
            and args.publish_base >= 1
            and args.work.resolve().is_relative_to("/kaggle/working"),
            "Use a verified interactive publication configuration.",
        )
        drill_receipt(args.publish_receipt, interactive)
        destination = args.work / "interactive-backup"
        require(
            not destination.exists(),
            "Use a fresh work directory and a pinned remote recovery version.",
        )
        transport = KaggleTransport(interactive)
        require(transport.status(30) == args.publish_base, "The remote version anchor differs.")
        require(
            bool(args.resume_sha256) != args.fresh,
            "Choose explicit initial run or a pinned recovery digest.",
        )
        destination.mkdir(parents=True)
        if args.resume_sha256:
            marker = download(
                transport,
                args.publish_base,
                args.resume_sha256,
                destination / "research",
                deadline=min(deadline - args.reserve_seconds, time.time() + 900),
            )
            atomic_json(
                destination / "publication-verified.json",
                {"dataset": interactive, "version": args.publish_base, **marker},
            )
    elif native:
        from recovery import drill

        drill(
            "confirm", kaggle_input(native), "native-preflight", args.challenge, version_only=True
        )
        require(
            bool(args.resume_store) != args.fresh,
            "Choose explicit first segment or a pinned restore input.",
        )
        require(
            args.work.resolve().is_relative_to("/kaggle/working"),
            "Use Kaggle working for segment outputs.",
        )
        destination = args.work / "segment-backup"
        destination.mkdir(parents=True, exist_ok=True)
        if args.resume_store:
            source = kaggle_input(args.resume_store)
            require(
                sha(source / "latest.json") == args.resume_sha256,
                "Saved version manifest fingerprint mismatch.",
            )
            require(
                not (args.work / "run").exists()
                and not (destination / "research/latest.json").exists(),
                "Restore a saved version into a fresh working directory.",
            )
            import shutil

            prior = Store(source, read_only=True)
            prior.verify(prior.read()["identity"])
            shutil.copytree(source, destination / "research")
    else:
        require(args.store is not None, "Supply an approved live store or use native segments.")
        destination = persistent_location(args.store, args.work)
        verify_live_receipt(destination, args.challenge)
    require(
        not cutoff(deadline, args.reserve_seconds),
        "The session has already reached its backup reserve.",
    )
    runner = Path(__file__).with_name("kaggle_runner.py")

    def child(mode, output, *extra):
        if invoke is not None:
            return invoke(mode, output, *extra)
        subprocess.run(
            [
                sys.executable,
                str(runner),
                mode,
                "--data",
                str(args.data),
                "--manifest-sha256",
                args.manifest_sha256,
                "--output",
                str(output),
                *extra,
            ],
            check=True,
            timeout=max(1, deadline - time.time()),
        )

    def orchestration():
        child("verify", args.work)
        for mode, filename in (("smoke", "smoke.json"), ("benchmark", "benchmark.json")):
            if cutoff(deadline, args.reserve_seconds):
                print("Stopped before starting the next stage to preserve the shared reserve.")
                return "paused"
            # Each new session measures its own device. Previously benchmarked settings
            # and output files can be reused within this same working directory.
            path = args.work / mode
            if not (path / filename).exists():
                child(mode, path)
        common = (
            "--approve-full",
            "--store",
            str(destination),
            "--challenge",
            args.challenge,
            "--deadline",
            str(deadline),
            "--reserve-seconds",
            str(args.reserve_seconds),
        )
        if interactive:
            common += (
                "--publish-dataset",
                interactive,
                "--publish-base",
                str(args.publish_base),
                "--publish-receipt",
                str(args.publish_receipt),
            )
        if native:
            common += ("--native-segment", "--native-drill-input", str(native))
        remaining = (deadline - time.time() - args.reserve_seconds) / 3600
        if remaining <= 0:
            return "paused"
        run = args.work / "run"
        child(
            "train",
            run,
            *common,
            "--smoke-report",
            str(args.work / "smoke/smoke.json"),
            "--benchmark",
            str(args.work / "benchmark/benchmark.json"),
            "--session-hours",
            str(remaining),
        )
        if not (run / "training.json").exists() or cutoff(deadline, args.reserve_seconds):
            return "paused"
        child("evaluate", run, *common)
        if not (run / "comparison.json").exists():
            return "paused"
        identity = json.loads((run / "identity.json").read_text())
        evidence = Store(destination / "research").verify(identity)
        if interactive:
            remote = json.loads((destination / "publication-verified.json").read_text())
            require(
                remote["dataset"] == interactive
                and remote["snapshot_sha256"] == sha(destination / "research/latest.json"),
                "Final remote publication is unverified.",
            )
        for name in ("training.json", "comparison.json"):
            require(
                evidence["files"][name] == sha(run / name),
                "Final backup does not match local output.",
            )
        if native:
            print(
                "Final output staged and verified locally. Verify the saved private Version before calling it persistent."
            )
            return "staged"
        else:
            print("Training and full validation finished. Final private backup verified.")
        return "complete"

    with writer_lock(destination):
        outcome = orchestration()
        if native and (destination / "research/latest.json").exists():
            print("Staged segment manifest SHA-256:", sha(destination / "research/latest.json"))
        return outcome


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--store", type=Path)
    parser.add_argument("--publish-dataset")
    parser.add_argument("--publish-base", type=int, default=0)
    parser.add_argument("--publish-receipt", type=Path)
    parser.add_argument("--native-drill-input", type=Path)
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--resume-store", type=Path)
    parser.add_argument("--resume-sha256")
    parser.add_argument("--challenge", required=True)
    parser.add_argument("--session-hours", type=float, default=6)
    parser.add_argument("--deadline", type=float)
    parser.add_argument("--reserve-seconds", type=float, default=900)
    parser.add_argument("--approve", action="store_true")
    print(execute(parser.parse_args()))
