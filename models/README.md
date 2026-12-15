# Private model setup

Request the approved frozen research bundle from the project owner. Public base checkpoints cannot reproduce fine-tuned predictions. Only load trusted joblib files. Deserialisation can execute code.

From the installed checkout run

```sh
python scripts/configure_local.py "$HOME/Desktop/ReviewLense"
python app/launch_xai.py
```

The helper creates ignored links to specific files in the original directory layout. It verifies the model and payload hashes. Explorer checks the background and explanation source on first analysis. The lock contains private review data. Keep the source available and use a separate workspace for experiments.

* Logistic regression requires runs/phase3a/200000 with pipeline.joblib and metrics.json. It scores full text with five classes ordered 1–5.
* DistilBERT requires models/distilbert-200k with best.json, model.safetensors, config.json, tokenizer.json and tokenizer_config.json. The encoder sees at most 256 tokens including special tokens.
* The original integrity gate also needs artifacts/task12/{locked,background}.json and data/interim/phase3c-kaggle-private with manifest.json, train.parquet and validation.parquet. The launcher cannot run inference with weights alone.

Both models predict recorded restaurant ratings. Confidence can be high on errors. Keep CSV exports local. No generalisation claim applies to other domains.
