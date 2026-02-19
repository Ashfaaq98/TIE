
import argparse
import os
import sys

import numpy as np
import pandas as pd
import tensorflow as tf

from tie.recommender import WalsRecommender
from tie.constants import PredictionMethod

# ---------------------------------------------------------------------------
# Default model paths
# ---------------------------------------------------------------------------
DEFAULT_MODEL      = "models/trained_model_wals.npz"
BEST_MODEL         = "models/best_model_search.npz"

# ---------------------------------------------------------------------------
# Hardcoded test input: OilRig threat-actor techniques
# ---------------------------------------------------------------------------
OILRIG_TECHNIQUES = {
    "T1047", "T1059.005", "T1124", "T1082",
    "T1497.001", "T1053.005", "T1027", "T1105",
    "T1070.004", "T1059.003", "T1071.001",
}


def run_inference(model_path: str, top_k: int = 10) -> None:
    """Load a saved WALS model and predict the top-k next ATT&CK techniques."""

    print(f"\nTechnique Inference Engine — Inference")
    print(f"======================================")
    print(f"Model : {model_path}")
    print(f"Top-K : {top_k}")

    # ------------------------------------------------------------------
    # 1. Validate model file
    # ------------------------------------------------------------------
    if not os.path.exists(model_path):
        print(f"\nError: Model not found at '{model_path}'")
        sys.exit(1)

    # ------------------------------------------------------------------
    # 2. Load model weights
    # ------------------------------------------------------------------
    print("\nLoading model parameters...")
    try:
        data = np.load(model_path, allow_pickle=True)
        U                  = data["U"]
        V                  = data["V"]
        technique_ids      = data["technique_ids"]
        hyperparameters_arr = data["hyperparameters"]

        hp      = hyperparameters_arr[0]
        c       = float(hp["c"])       if "c"       in hp.dtype.names else 0.001
        reg     = float(hp["regularization_coefficient"]) \
                  if "regularization_coefficient" in hp.dtype.names else 0.00001

        print(f"  Dimensions : U={U.shape}, V={V.shape}")
        print(f"  Techniques : {len(technique_ids)}")
        print(f"  Hyper-params : c={c}, regularization={reg}")

    except Exception as exc:
        print(f"\nFailed to load model: {exc}")
        sys.exit(1)

    # ------------------------------------------------------------------
    # 3. Reconstruct recommender with learned embeddings
    # ------------------------------------------------------------------
    m, k = U.shape
    n    = V.shape[0]

    model    = WalsRecommender(m=m, n=n, k=k)
    model._U = U
    model._V = V

    # ------------------------------------------------------------------
    # 4. Map input techniques to vocabulary indices
    # ------------------------------------------------------------------
    tech_id_to_idx = {tid: i for i, tid in enumerate(technique_ids)}

    print(f"\nInput techniques ({len(OILRIG_TECHNIQUES)}):")
    input_indices = []
    for tid in sorted(OILRIG_TECHNIQUES):
        if tid in tech_id_to_idx:
            input_indices.append(tech_id_to_idx[tid])
            print(f"  ✓ {tid}")
        else:
            print(f"  ✗ {tid}  (not in model vocabulary — skipped)")

    if not input_indices:
        print("\nNo valid input techniques found. Aborting.")
        sys.exit(1)

    input_indices.sort()

    # ------------------------------------------------------------------
    # 5. Build sparse input tensor and predict
    # ------------------------------------------------------------------
    entity_tensor = tf.SparseTensor(
        indices    = [[i] for i in input_indices],
        values     = [1.0] * len(input_indices),
        dense_shape= [n],
    )

    print("\nRunning prediction...")
    try:
        scores = model.predict_new_entity(
            entity                   = entity_tensor,
            c                        = c,
            regularization_coefficient = reg,
            method                   = PredictionMethod.DOT,
        )
    except Exception as exc:
        import traceback
        print(f"\nError during prediction: {exc}")
        traceback.print_exc()
        sys.exit(1)

    # ------------------------------------------------------------------
    # 6. Rank and display results
    # ------------------------------------------------------------------
    df = pd.DataFrame({"technique_id": technique_ids, "score": scores})

    # Exclude techniques that were part of the input
    df_recs = (
        df[~df["technique_id"].isin(OILRIG_TECHNIQUES)]
        .sort_values("score", ascending=False)
        .reset_index(drop=True)
    )
    df_recs.index += 1   # 1-based rank

    print(f"\n--- Top {top_k} Recommended Techniques ---")
    print(df_recs.head(top_k).to_string())
    print()


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run TIE inference from a saved WALS model.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    model_group = parser.add_mutually_exclusive_group()
    model_group.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="Path to the .npz model file to load.",
    )
    model_group.add_argument(
        "--best",
        action="store_true",
        help=f"Use the best hyperparameter-searched model ({BEST_MODEL}).",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Number of top technique recommendations to display.",
    )

    args = parser.parse_args()

    model_path = BEST_MODEL if args.best else args.model
    run_inference(model_path=model_path, top_k=args.top_k)
