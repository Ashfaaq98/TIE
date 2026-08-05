<div align="center">

# tie-hunt

**Predict the ATT&CK techniques you have not found yet.**

[![MITRE ATT&CK v14.1](https://img.shields.io/badge/MITRE%20ATT%26CK-v14.1-E23C3C?style=flat-square)](https://attack.mitre.org/versions/v14/)
[![Python 3.10 | 3.11](https://img.shields.io/badge/python-3.10%20%7C%203.11-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![License Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-4C9A2A?style=flat-square)](LICENSE.txt)
[![Linter: ruff](https://img.shields.io/badge/linter-ruff-261230?style=flat-square&logo=ruff&logoColor=white)](https://docs.astral.sh/ruff/)
[![Model: WALS](https://img.shields.io/badge/model-WALS%20matrix%20factorization-6E4C9F?style=flat-square)](#how-it-works)
[![Status: phase 0](https://img.shields.io/badge/status-phase%200%20complete-E28413?style=flat-square)](#where-this-is-going)
[![Built on MITRE CTID TIE](https://img.shields.io/badge/built%20on-MITRE%20CTID%20TIE-6C757D?style=flat-square)](https://github.com/center-for-threat-informed-defense/technique-inference-engine)

</div>

Give it a few [MITRE ATT&CK](https://attack.mitre.org/) techniques you have already found in an
incident. It ranks the techniques most likely to be there but not yet discovered.

Built on the [MITRE CTID Technique Inference Engine](https://github.com/center-for-threat-informed-defense/technique-inference-engine).
This repo adds trained models, a numpy-only serving layer, and work toward an automated hunt
pipeline. The core model in `src/tie/` is CTID's. See [License](#license).

**Status:** serving layer done and verified. Hunt pipeline not started.

---

## Quick start

```bash
poetry install
```

```python
from tie_serve import TIEModel

model = TIEModel.load("models/best_model_search.npz")

for p in model.predict({"T1059.003", "T1105", "T1082"}, k=5):
    print(f"{p.rank}. {p.technique_id}  {p.score:.4f}")
```

```
1. T1140      0.2738
2. T1547.001  0.2620
3. T1204.002  0.2577
4. T1566.001  0.2468
5. T1083      0.2445
```

Or from the command line:

```bash
poetry run python scripts/run_inference.py --best --top-k 20
```

| Flag | Description | Default |
|---|---|---|
| `--model PATH` | Path to any `.npz` model file | `models/trained_model_wals.npz` |
| `--best` | Use the hyperparameter search winner | |
| `--top-k N` | How many results to show | `10` |

### Reading the output

`score` is a raw dot product. It is not a probability. Only the ordering means anything, and the
gap between two scores has no calibrated interpretation.

Every `Prediction` carries `technique_id`, `score` and `rank` together on purpose. Anything
consuming these predictions (a report, an LLM, a hunt query) should carry the uncertainty with
the claim rather than dropping it.

---

## How it works

The model treats this as a recommender problem. Reports are users, techniques are items,
"reports mentioning X also mention Y" replaces "people who watched X also watched Y".

It uses Weighted Alternating Least Squares matrix factorization to compress a 6,236 x 611
co-occurrence grid (98.75% empty) into two small tables of 4 numbers each. Multiplying a
report's numbers by a technique's numbers gives a score for that pair, including pairs never
observed. Those unobserved pairs are the predictions.

Two packages:

- `src/tie/` is the upstream core. Training only. Needs TensorFlow.
- `src/tie_serve/` is inference only. Pure numpy, 84 ms to import, sub-millisecond predictions.

`tie_serve` was verified against the upstream TensorFlow path. Maximum absolute difference
across all 611 scores was exactly 0.0 on both shipped models, with identical top-50 rankings.
That equivalence is pinned in `tests/test_tie_serve.py`.

---

## Project structure

```
├── data/
│   ├── collection/                        # OpenCTI report gathering notes
│   ├── enrichment/attack_enrichment.json  # per technique: tactics, platforms, groups
│   ├── stix/enterprise-attack.json        # ATT&CK 14.1 STIX bundle
│   ├── combined_dataset_full_frequency.json   # 611 techniques, what the models use
│   └── combined_dataset_parent_only.json      # 200 techniques, sub-techniques collapsed
├── models/
│   ├── trained_model_wals.npz             # quick train (c=0.001, reg=1e-5, 25 epochs)
│   └── best_model_search.npz              # search winner (c=0.1, reg=0.01, 25 epochs)
├── notebooks/main.ipynb                   # CTID's experimentation notebook
├── reference/
│   ├── ts-inference/                      # CTID's TypeScript implementation, kept as a
│   │                                      #   second opinion on the maths
│   └── enrichment-build/                  # node scripts that regenerate the enrichment file
├── scripts/
│   ├── create_model.py                    # quick train, no search
│   ├── train_and_evaluate.py              # precision, recall, NDCG
│   └── run_inference.py                   # CLI prediction
├── src/
│   ├── tie/                               # upstream core, training
│   └── tie_serve/                         # serving layer, inference
└── tests/
```

---

## Training

Quick train with known good hyperparameters:

```bash
poetry run python scripts/create_model.py
```

Full hyperparameter search, 32 combinations, roughly an hour on CPU:

```bash
poetry run export-tie \
  -r data/combined_dataset_full_frequency.json \
  -a data/stix/enterprise-attack.json \
  -o models/best_model_search.npz
```

Evaluate:

```bash
poetry run python scripts/train_and_evaluate.py
```

---

## Results

WALS, dim 4, 25 epochs:

| k | Precision | Recall | NDCG |
|---|---|---|---|
| 10 | 3.63% | 26.2% | 0.171 |
| 20 | 2.93% | 40.1% | 0.225 |
| 50 | 1.90% | 63.0% | 0.297 |

The precision figures look bad. They are close to the maximum possible.

Reports average 7.6 techniques. With a 20% test split there are only about 1.5 correct answers
to find, so precision@50 cannot exceed roughly 3% no matter how good the model is. The observed
1.90% is 63% of that ceiling, which matches the 63% recall exactly (it has to, since
`precision@k = recall@k * relevant / k`).

Recall is the number that matters. The design assumes something downstream filters the noise
cheaply.

### Model details

| Property | Value |
|---|---|
| Training data | 47,586 technique observations across 6,236 CTI reports |
| Vocabulary | 611 techniques (~98% of non-deprecated techniques in the ATT&CK 14.1 bundle) |
| Matrix density | 1.25% |
| Embedding dimension | 4 |
| Best hyperparameters | c=0.1, regularization=0.01, 25 epochs |

The two dataset files are not interchangeable. `combined_dataset_full_frequency.json` keeps
sub-techniques (611 distinct, 47,586 observations). `combined_dataset_parent_only.json`
collapses them to parents (200 distinct, 43,899 observations). The shipped models use the first.

---

## Known limitations

Honest list. Some are being worked on.

1. **Frequency data is discarded.** The dataset stores how many times each technique appeared
   in a report, then `matrix_builder.py` keeps only the keys and writes a literal `1`. WALS
   confidence weighting is designed for exactly this signal.
2. **The evaluation split is over cells, not reports.** Every report appears in both train and
   test, so `predict_for_new_report`, the path actually used in production, is never what gets
   measured. The real cold start number is unknown and will be lower.
3. **Tactics are invisible to the model.** ATT&CK's kill chain structure (Initial Access through
   to Impact) is unused. A co-occurrence model has no concept of "next", so "predicts the next
   step" is looser than it sounds. It predicts what tends to appear alongside.
4. **The sub-technique hierarchy is unused.** `T1003.003` and `T1003.006` are siblings under
   `T1003` but the model treats them as unrelated.
5. **No semantics.** A technique is only its co-occurrence pattern. The model has no idea what
   any technique actually does, despite full ATT&CK descriptions sitting in the enrichment file.
6. **ATT&CK 14.1.** Upstream is on 19.1. Refreshing invalidates the trained models and every
   number above, so it gets done as its own change.

---

## Where this is going

The precision problem above is why this repo exists. One in fifty suggestions being right is
useless to a human analyst. Nobody chases fifty leads. It is workable for something that can
check fifty leads cheaply.

The plan is a loop: predict candidates, query an EDR for each, feed whatever confirms back in,
predict again. Each pass knows more than the last. Small open weights models running locally, so
incident data stays in house.

Built in phases with a gate at each one, so a bad answer stops the work early rather than late.

---

## Development

```bash
make test     # pytest with coverage
make lint     # ruff format --check, ruff check, mypy
make help     # all targets
```

`tests/test_tie_serve.py` needs only numpy and runs in well under a second. The rest of the
suite needs the full environment.

---

## License

Apache 2.0. See [LICENSE.txt](LICENSE.txt).

The Technique Inference Engine, the core model in `src/tie/`, the CTI dataset, and the
TypeScript implementation in `reference/ts-inference/` are the work of the
[MITRE Center for Threat-Informed Defense](https://ctid.mitre.org/).
