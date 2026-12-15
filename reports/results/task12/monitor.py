"""Sample Task 12 resources without printing or collecting review content."""

import json
from pathlib import Path
import re
import shutil
import subprocess
from time import sleep, time

root = Path("artifacts/task12")
with (root / "telemetry.jsonl").open("a", buffering=1) as out:
    while True:
        ps = subprocess.check_output(["/bin/ps", "-ax", "-o", "pid=,rss=,command="], text=True)
        proc = []
        for line in ps.splitlines():
            p, r, command = line.strip().split(maxsplit=2)
            if " -m reviewlens.explain.phase5 run " in command and "python" in command.split()[0]:
                proc.append({"pid": int(p), "rss_bytes": int(r) * 1024})
        swap = subprocess.check_output(["/usr/sbin/sysctl", "-n", "vm.swapusage"], text=True)
        match = re.search(r"used\s*=\s*([\d.]+)([KMG])", swap)
        amount = (
            float(match[1]) * {"K": 1024, "M": 1024**2, "G": 1024**3}[match[2]] if match else None
        )
        out.write(
            json.dumps(
                {
                    "epoch": time(),
                    "swap_bytes": amount,
                    "disk_free": shutil.disk_usage(root).free,
                    "processes": proc,
                    "committed": len(list((root / "explanations").glob("*.json"))),
                }
            )
            + "\n"
        )
        if not proc:
            break
        sleep(10)
