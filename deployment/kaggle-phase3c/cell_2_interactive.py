# Cell 2 — synthetic publication or the explicitly approved interactive experiment.
if MODE == "drill-seed":
    assert DRILL_BASE > 0
    execute(
        [
            "-c",
            "import sys; from pathlib import Path; from kaggle_publication import KaggleTransport, seed_drill; "
            "seed_drill(KaggleTransport(sys.argv[1]), int(sys.argv[2]), sys.argv[3], Path(sys.argv[4]), float(sys.argv[5]))",
        ],
        DRILL_DATASET,
        DRILL_BASE,
        RESEARCH_DATASET,
        WORK / "synthetic",
        DEADLINE,
    )
elif MODE in {"drill-confirm", "train"}:
    assert DRILL_VERSION > 0 and DRILL_SNAPSHOT and DRILL_CHALLENGE
    WORK.mkdir(mode=0o700, parents=True, exist_ok=True)
    receipt = WORK / "api-drill-receipt.json"
    execute(
        [
            "-c",
            "import sys; from pathlib import Path; from kaggle_publication import KaggleTransport, confirm_drill; "
            "confirm_drill(KaggleTransport(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4], "
            "sys.argv[5], Path(sys.argv[6]), float(sys.argv[7]))",
        ],
        DRILL_DATASET,
        DRILL_VERSION,
        DRILL_SNAPSHOT,
        DRILL_CHALLENGE,
        RESEARCH_DATASET,
        receipt,
        DEADLINE,
    )
    if MODE == "train":
        assert AUTHORISE_PRIVATE_RESEARCH_TRANSFER and APPROVE_FULL_TRAINING
        resume = ["--fresh"] if FRESH_RUN else ["--resume-sha256", RESUME_SNAPSHOT]
        execute(
            [str(CODE / "orchestrate.py")],
            "--data",
            DATA,
            "--work",
            WORK,
            "--manifest-sha256",
            MANIFEST,
            "--publish-dataset",
            RESEARCH_DATASET,
            "--publish-base",
            RESEARCH_BASE,
            "--publish-receipt",
            receipt,
            "--challenge",
            DRILL_CHALLENGE,
            "--deadline",
            DEADLINE,
            "--session-hours",
            SESSION_HOURS,
            "--approve",
            *resume,
        )
else:
    print("Disabled. No Kaggle publication or training requested.")
