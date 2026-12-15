"""Link only the exact private inputs needed for local Explorer inference."""

import argparse
import ast
from pathlib import Path
from reviewlens.explain.phase5 import verify_models

ROOT = Path(__file__).resolve().parents[1]
FILES = [
    "models/distilbert-200k/" + name
    for name in (
        "best.json",
        "model.safetensors",
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
    )
] + [
    "runs/phase3a/200000/metrics.json",
    "runs/phase3a/200000/pipeline.joblib",
    "artifacts/task12/locked.json",
    "artifacts/task12/background.json",
    "data/interim/phase3c-kaggle-private/manifest.json",
    "data/interim/phase3c-kaggle-private/train.parquet",
    "data/interim/phase3c-kaggle-private/validation.parquet",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path, help="Trusted original research root")
    parser.add_argument(
        "--prompt",
        action="store_true",
        help="Also extract the authorised third-party instruction from original source",
    )
    args = parser.parse_args()
    source = args.workspace.resolve(strict=True)
    if Path.cwd() != ROOT or source == ROOT:
        parser.error("Run from the publication root with a separate research workspace")
    for name in FILES:
        target = ROOT / name
        if not (source / name).is_file():
            parser.error(f"Missing input: {name}")
        if (target.exists() or target.is_symlink()) and target.resolve() != (
            source / name
        ).resolve():
            parser.error(f"Refusing to overwrite {name}")
    for name in FILES:
        target = ROOT / name
        target.parent.mkdir(exist_ok=True, parents=True)
        if not target.exists():
            target.symlink_to(source / name)
    verify_models()
    if args.prompt:
        from reviewlens.clustering.extraction import instruction_prompt

        tree = ast.parse((source / "src/reviewlens/clustering/extraction.py").read_text())
        prompt = next(
            ast.literal_eval(n.value)
            for n in tree.body
            if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "PROMPT"
        )
        path = ROOT / "artifacts/task09/assets/instruct-prompt.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            with path.open("x") as stream:
                stream.write(prompt)
        instruction_prompt()
    print("Private model and payload hashes verified.")


if __name__ == "__main__":
    main()
