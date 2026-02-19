# Technique Inference Engine (TIE)

[![MITRE ATT&CK® v15](https://img.shields.io/badge/MITRE%20ATT%26CK®-v15-red)](https://attack.mitre.org/versions/v15/)

The **Technique Inference Engine (TIE)** predicts associated [MITRE ATT&CK](https://attack.mitre.org/) techniques from previously observed techniques, helping cyber defenders forecast an adversary's next steps.

This repository is a fork/extension of the [MITRE CTID TIE project](https://github.com/center-for-threat-informed-defense/technique-inference-engine) with trained models, evaluation scripts, and inference utilities added.

---

## Project Structure

```
TIE/
├── data/                          # Training dataset and MITRE ATT&CK STIX data
│   ├── combined_dataset_full_frequency.json
│   ├── combined_dataset_parent_only.json
│   └── stix/enterprise-attack.json
├── models/                        # Trained model files (.npz)
│   ├── trained_model_wals.npz     # Quick-trained WALS model (c=0.001, reg=0.00001, epochs=25)
│   └── best_model_search.npz     # Best model from hyperparameter search (c=0.1, reg=0.01)
├── notebooks/
│   └── main.ipynb                 # Jupyter notebook for experimentation
├── scripts/                       # Standalone training, evaluation, and inference scripts
│   ├── create_model.py            # Train and export a model quickly (no HP search)
│   ├── train_and_evaluate.py      # Train and evaluate model metrics (Precision/Recall/NDCG)
│   └── run_inference.py           # Run inference from any saved .npz model (CLI)
├── src/
│   ├── tie/                       # Core Python package (engine, recommenders, etc.)
│   └── tie-web-interface/         # Vue.js web application
│
├── evaluation_results.csv         # Evaluation results from our training run
└── pyproject.toml                 # Python dependency config (Poetry)
```

---

## Getting Started

### Prerequisites
- Python 3.10 or 3.11
- [Poetry](https://python-poetry.org/) for dependency management

### Installation

```bash
poetry install
```

> Poetry will automatically find a compatible Python version (3.11) if your default is higher.

---

## Usage

### 1. Quick-Train a Model

Trains a WALS model with known-good hyperparameters and saves to `models/trained_model_wals.npz`:

```bash
poetry run python scripts/create_model.py
```

### 2. Train with Full Hyperparameter Search (Best Model)

Trains 32 models across a hyperparameter grid and saves the best one. Takes ~1 hour on CPU:

```bash
poetry run python src/tie/cli.py \
  -r data/combined_dataset_full_frequency.json \
  -a data/stix/enterprise-attack.json \
  -o models/best_model_search.npz
```

### 3. Evaluate Model Performance

Calculates Precision, Recall, and NDCG at k={10, 20, 50}:

```bash
poetry run python scripts/train_and_evaluate.py
```

**Results (WALS, dim=4, epochs=25):**

| k  | Precision | Recall | NDCG  |
|----|-----------|--------|-------|
| 10 | 3.63%     | 26.2%  | 0.171 |
| 20 | 2.93%     | 40.1%  | 0.225 |
| 50 | 1.90%     | 63.0%  | 0.297 |

### 4. Run Inference

Load a saved model and predict the next most-likely ATT&CK techniques from a set of observed ones.
`run_inference.py` is a unified CLI that replaces the old `test_inference.py` and `test_best_model_inference.py` scripts.

```bash
# Default: quick-trained model (models/trained_model_wals.npz), top 10 results
poetry run python scripts/run_inference.py

# Use the best hyperparameter-searched model
poetry run python scripts/run_inference.py --best

# Use a custom model path
poetry run python scripts/run_inference.py --model path/to/your_model.npz

# Control how many recommendations are shown
poetry run python scripts/run_inference.py --best --top-k 20
```

| Flag | Description | Default |
|---|---|---|
| `--model PATH` | Path to any `.npz` model file | `models/trained_model_wals.npz` |
| `--best` | Use the best HP-search model (`models/best_model_search.npz`) | — |
| `--top-k N` | Number of ranked technique recommendations to show | `10` |

**Example Input:** OilRig threat actor techniques (hardcoded test case)

**Example Output (Top 5 predictions):**
- T1140 — Deobfuscate/Decode Files or Information
- T1547.001 — Boot or Logon Autostart Execution: Registry Run Keys
- T1204.002 — User Execution: Malicious File
- T1566.001 — Phishing: Spearphishing Attachment
- T1083 — File and Directory Discovery

---

## Model Details

The engine uses **Weighted Alternating Least Squares (WALS)** matrix factorization to learn latent embeddings for CTI reports and ATT&CK techniques from co-occurrence data.

| Property | Value |
|---|---|
| Training Data | 43,899 technique observations across 6,236 CTI reports |
| ATT&CK Coverage | 96% of Enterprise ATT&CK v15.0 (611 techniques) |
| Embedding Dimension | 4 |
| Best Hyperparameters | c=0.1, regularization=0.01, epochs=25 |

---

## License

Licensed under the Apache License 2.0. Original project by [MITRE Center for Threat-Informed Defense](https://ctid.mitre.org/).
