"""Exercise the loopback interface with disposable synthetic records only."""

import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from reviewlens.explain.study import Sessions, serve

ROOT = Path("artifacts/task12")
PORT = 18772
BASE = f"http://127.0.0.1:{PORT}"
BLOCKS = [["SYN-A"], ["SYN-B"], ["SYN-C"]]
VISIBLE = {
    key: {
        "text": "Synthetic practice review. 🍛",
        "prediction": 3,
        "confidence": 0.55,
        "alternate": "Synthetic practice.",
        "truncated": False,
        "visible_end": 28,
        "highlights": {"shap": [], "lime": []},
        "ground_truth_unsafe_field": 5,
    }
    for keys in BLOCKS
    for key in keys
}


def fixture(path):
    sessions = Sessions(path, "synthetic", "smoke-test")
    code = sessions.conn.execute("SELECT code FROM people").fetchone()
    print(code[0] if code else sessions.codes(1)[0], flush=True)
    serve(sessions, BLOCKS, VISIBLE, PORT)


def start(path):
    proc = subprocess.Popen(
        [sys.executable, __file__, str(path)], stdout=subprocess.PIPE, text=True
    )
    code = proc.stdout.readline().strip()
    require(code and BASE in proc.stdout.readline(), "Synthetic server failed to start")
    return proc, code


def require(v, message):
    if not v:
        raise ValueError(message)


def scenario():
    with tempfile.TemporaryDirectory(dir=ROOT) as work:
        path = Path(work) / "synthetic.sqlite"
        proc, code = start(path)
        try:
            with urlopen(BASE, timeout=5) as r:
                nonce = re.search(r'const nonce="([^"]+)"', r.read().decode())[1]

            def post(route, payload):
                request = Request(
                    BASE + route,
                    data=json.dumps(payload).encode(),
                    headers={
                        "Content-Type": "application/json",
                        "Origin": BASE,
                        "X-Study-Nonce": nonce,
                    },
                )
                with urlopen(request, timeout=5) as response:
                    return json.load(response)

            first = post("/enter", {"code": code, "consent": True})
            assert (
                first["condition"] == "control"
                and not first["highlights"]
                and "ground_truth_unsafe_field" not in first
            )
            try:
                urlopen(BASE + "/ground-truth.json", timeout=5)
            except HTTPError as exc:
                assert exc.code == 404
            else:
                raise RuntimeError("Ground truth route exists")
            after = post(
                "/answer",
                {
                    "code": code,
                    "index": 0,
                    "triage": 1,
                    "understanding": 3,
                    "confidence": 70,
                    "usefulness": None,
                },
            )
            assert after["index"] == 1
        finally:
            proc.terminate()
            proc.wait(timeout=5)
        proc, code2 = start(path)
        try:
            assert code == code2
            with urlopen(BASE, timeout=5) as r:
                nonce = re.search(r'const nonce="([^"]+)"', r.read().decode())[1]
            assert post("/enter", {"code": code, "consent": True})["index"] == 1
        finally:
            proc.terminate()
            proc.wait(timeout=5)
    print(
        "PASS: loopback consent, blinded payload, autosave, process restart, synthetic-only response."
    )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        fixture(Path(sys.argv[1]))
    else:
        scenario()
