"""Measure resource use without logging commands, review text or identities."""

import json
from pathlib import Path
import re
import shutil
import signal
import subprocess
from time import sleep, time

root = Path("artifacts/task10")


def swap_used():
    line = subprocess.run(
        ["/usr/sbin/sysctl", "-n", "vm.swapusage"], capture_output=True, text=True
    ).stdout
    match = re.search(r"used\s*=\s*([\d.]+)([KMG])", line)
    return (
        round(float(match[1]) * {"K": 1024, "M": 1024**2, "G": 1024**3}[match[2]])
        if match
        else None
    )


def sample():
    processes = subprocess.run(
        ["/bin/ps", "-ax", "-o", "pid=,rss=,command="], capture_output=True, text=True, check=True
    ).stdout
    stages = ("phase4c instruct", "phase4c spacy", "phase4c embedding", "clustering.compare4c")
    active = []
    for line in processes.splitlines():
        pid, rss, command = line.strip().split(maxsplit=2)
        if " -m reviewlens.clustering." in command and not command.startswith(
            ("/bin/zsh", "/bin/bash")
        ):
            for stage in stages:
                if stage in command:
                    active.append({"pid": int(pid), "rss_bytes": int(rss) * 1024, "stage": stage})
                    break
    return active


initial = swap_used()
streak = 0
with (root / "telemetry.jsonl").open("a", buffering=1) as log:
    while True:
        active = sample()
        if not active:
            break
        free = shutil.disk_usage(root).free
        swap = swap_used()
        streak = (
            streak + 1
            if initial is not None and swap is not None and swap - initial > 2 * 1024**3
            else 0
        )
        counts = {
            name: sum(path.is_dir() and path.name.isdecimal() for path in (root / name).glob("*"))
            for name in ("instruct", "spacy", "instruct-embeddings", "spacy-embeddings")
        }
        log.write(
            json.dumps(
                {
                    "epoch": time(),
                    "swap_bytes": swap,
                    "disk_free_bytes": free,
                    "committed_shards": counts,
                    "active": active,
                }
            )
            + "\n"
        )
        stop = [
            p for p in active if p["rss_bytes"] > 6 * 1024**3 or free < 5 * 1024**3 or streak >= 3
        ]
        for process in stop:
            try:
                import os

                os.kill(process["pid"], signal.SIGTERM)
            except ProcessLookupError:
                pass
        if stop:
            log.write(
                json.dumps({"epoch": time(), "resource_stop": [p["stage"] for p in stop]}) + "\n"
            )
            break
        sleep(15)
