
import pandas as pd
import numpy as np
from tie.matrix_builder import ReportTechniqueMatrixBuilder
from tie.engine import TechniqueInferenceEngine
from tie.recommender import WalsRecommender
from tie.constants import PredictionMethod
import os

def evaluate():
    print("Training and Evaluating Technique Inference Engine (WALS)")
    print("-------------------------------------------------------")

    # 1. Setup Data Paths
    data_dir = "data"
    dataset_filepath = os.path.join(data_dir, "combined_dataset_full_frequency.json")
    enterprise_attack_filepath = os.path.join(data_dir, "stix/enterprise-attack.json")

    if not os.path.exists(dataset_filepath):
        print(f"Error: Dataset not found at {dataset_filepath}")
        return

    print("Loading and splitting data...")
    # 2. Build Matrices
    validation_ratio = 0.1
    test_ratio = 0.2

    data_builder = ReportTechniqueMatrixBuilder(
        combined_dataset_filepath=dataset_filepath,
        enterprise_attack_filepath=enterprise_attack_filepath,
    )

    training_data, test_data, validation_data = data_builder.build_train_test_validation(test_ratio, validation_ratio)
    print(f"Data ready. Training samples: {training_data.to_numpy().sum()}")

    # 3. Setup Model (WALS Recommender)
    # Using best parameters found in notebook for WALS
    embedding_dimension = 4
    hyperparameters = {
        'regularization_coefficient': 0.00001,
        'c': 0.001,
        "epochs": 25
    }

    print(f"Initializing WALS Recommender (dim={embedding_dimension})...")
    model = WalsRecommender(
        m=training_data.m,
        n=training_data.n,
        k=embedding_dimension
    )

    tie = TechniqueInferenceEngine(
        training_data=training_data,
        validation_data=validation_data,
        test_data=test_data,
        model=model,
        prediction_method=PredictionMethod.DOT,
        enterprise_attack_filepath=enterprise_attack_filepath,
    )

    # 4. Train Model
    print("Training model...")
    mse = tie.fit(**hyperparameters)
    print(f"Training complete. Mean Squared Error: {mse:.4f}")

    # 5. Evaluate
    print("\n--- Evaluation Metrics ---")
    k_values = [10, 20, 50]

    results = []
    for k in k_values:
        print(f"Evaluating @ k={k}...")
        p = tie.precision(k=k)
        r = tie.recall(k=k)
        ndcg = tie.normalized_discounted_cumulative_gain(k=k)

        results.append({
            "k": k,
            "Precision": p,
            "Recall": r,
            "NDCG": ndcg
        })
        print(f"  Precision@{k}: {p:.4f}")
        print(f"  Recall@{k}:    {r:.4f}")
        print(f"  NDCG@{k}:      {ndcg:.4f}")

    # 6. Save results to CSV (optional, good for user)
    df = pd.DataFrame(results)
    df.to_csv("evaluation_results.csv", index=False)
    print("\nResults saved to evaluation_results.csv")

if __name__ == "__main__":
    evaluate()
