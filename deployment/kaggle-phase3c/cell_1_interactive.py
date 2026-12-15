# Cell 1 — setup, secure authentication, and preflight. Copy into a private notebook.
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

CODE = Path("/kaggle/input/your-pinned-private-code-version")
DATA = Path("/kaggle/input/your-pinned-authorised-payload")
WORK = Path("/kaggle/working/phase3c-06e")
MANIFEST = "72e1c9df5aea49ce7b7c3f4612024282477c0f2f555c686b88192bbf79290450"
MODE = "disabled"  # disabled, drill-seed, drill-confirm, or train
DRILL_DATASET = "your-owner/reviewlens-synthetic-drill"
RESEARCH_DATASET = "your-owner/reviewlens-phase3c-checkpoints"
DRILL_BASE = 0  # Current private synthetic dataset version for Session A.
DRILL_VERSION = 0  # Verified version printed by Session A.
DRILL_SNAPSHOT = ""  # snapshot_sha256 printed by Session A.
DRILL_CHALLENGE = ""  # challenge printed by Session A.
RESEARCH_BASE = 0  # Existing private placeholder version, or verified resume version.
RESUME_SNAPSHOT = ""  # Blank only for an explicitly approved fresh run.
FRESH_RUN = False
AUTHORISE_SYNTHETIC_PUBLICATION = False
AUTHORISE_PRIVATE_RESEARCH_TRANSFER = False
APPROVE_FULL_TRAINING = False
SESSION_HOURS = 6.0  # Lower to the actual available allocation.
WHEELS = None  # Optional path to a compatible wheelhouse.
assert MODE in {"disabled", "drill-seed", "drill-confirm", "train"}
assert 0 < SESSION_HOURS <= 6
DEADLINE = time.time() + 3600 * SESSION_HOURS

if MODE != "disabled":
    if MODE == "train":
        assert AUTHORISE_PRIVATE_RESEARCH_TRANSFER and APPROVE_FULL_TRAINING
        assert DRILL_VERSION > 0 and len(DRILL_SNAPSHOT) == 64 and DRILL_CHALLENGE
        assert RESEARCH_BASE > 0 and FRESH_RUN != bool(RESUME_SNAPSHOT)
    else:
        assert AUTHORISE_SYNTHETIC_PUBLICATION
    assert DRILL_DATASET != RESEARCH_DATASET
    target = Path(tempfile.mkdtemp(prefix="reviewlens-06e-deps-"))
    flags = ["--no-index", "--find-links", str(WHEELS)] if WHEELS else []
    requirements = ["kaggle==2.2.5"]
    if MODE == "train":
        requirements.extend(["-r", str(CODE / "requirements.txt")])
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "--target", str(target), *flags, *requirements],
        check=True,
        timeout=max(1, DEADLINE - time.time() - 900),
    )
    assert not (target / "torch").exists() and not list(target.glob("torch-*.dist-info"))
    from kaggle_secrets import UserSecretsClient

    ENV = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join((str(target), str(CODE))),
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="false",
    )
    ENV["KAGGLE_API_TOKEN"] = UserSecretsClient().get_secret("KAGGLE_API_TOKEN")

    def execute(program, *args):
        subprocess.run(
            [sys.executable, *program, *map(str, args)],
            env=ENV,
            check=True,
            timeout=max(1, DEADLINE - time.time()),
        )

    if MODE == "train":
        execute(
            [str(CODE / "kaggle_runner.py")],
            "verify",
            "--data",
            DATA,
            "--manifest-sha256",
            MANIFEST,
            "--output",
            WORK,
        )
    print("Preflight completed. Cell 2 executes the selected mode.")
else:
    print("Disabled. Review the setup guide before configuring a drill.")
