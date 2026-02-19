
import numpy as np
import os
import argparse
from tie.matrix_builder import ReportTechniqueMatrixBuilder
from tie.engine import TechniqueInferenceEngine
from tie.recommender import WalsRecommender
from tie.constants import PredictionMethod

def create_model(dataset_filepath: str, enterprise_attack_filepath: str, outfile: str):
    print("Training Technique Inference Engine (WALS)")
    print("------------------------------------------")

    # 1. Setup Data Paths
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
    m, n = training_data.shape
    print(f"Data ready. (m={m}, n={n})")

    # 3. Setup Model (WALS Recommender)
    embedding_dimension = 4
    hyperparameters = {
        'regularization_coefficient': 0.00001,
        'c': 0.001,
        "epochs": 25 # Reverted to 25 as per user edit
    }

    print(f"Initializing WALS Recommender (dim={embedding_dimension})...")
    model = WalsRecommender(m=m, n=n, k=embedding_dimension)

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
    tie.fit(**hyperparameters)
    print("Training complete.")

    # 5. Export Model (Save as .npz)
    print(f"Exporting model to {outfile}...")

    hyperparameters_array = np.array(
        [(hyperparameters["c"], hyperparameters["epochs"], hyperparameters["regularization_coefficient"])],
        dtype=np.dtype([("c", "<f4"), ("epochs", "<f4"), ("regularization_coefficient", "<f4")])
    )

    U = tie.get_U().astype("float32")
    V = tie.get_V().astype("float32")

    report_ids = np.array(training_data.report_ids)
    technique_ids = np.array(training_data.technique_ids)

    np.savez_compressed(
        outfile,
        U=U,
        V=V,
        technique_ids=technique_ids,
        hyperparameters=hyperparameters_array,
    )

    if not outfile.endswith(".npz"):
        os.rename(outfile + ".npz", outfile)

    print(f"Successfully saved model to: {outfile}")

if __name__ == "__main__":
    dataset_filepath = "data/combined_dataset_full_frequency.json"
    enterprise_attack_filepath = "data/stix/enterprise-attack.json"
    outfile = "models/trained_model_wals.npz"

    create_model(dataset_filepath, enterprise_attack_filepath, outfile)
