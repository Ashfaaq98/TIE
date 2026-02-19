
import numpy as np
import tensorflow as tf
import os
import pandas as pd
from tie.recommender import WalsRecommender
from tie.constants import PredictionMethod

def test_inference(model_path: str):
    print(f"Testing Inference with Model: {model_path}")
    print("---------------------------------------")

    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}")
        return

    # 1. Load Model
    print("Loading model parameters...")
    try:
        data = np.load(model_path, allow_pickle=True)
        U = data['U']
        V = data['V']
        technique_ids = data['technique_ids']
        hyperparameters_array = data['hyperparameters']

        # Extract hyperparameters
        # Structured array access might vary, assuming it's the first element
        hp = hyperparameters_array[0]
        c = hp['c'] if 'c' in hp.dtype.names else 0.001
        reg_coeff = hp['regularization_coefficient'] if 'regularization_coefficient' in hp.dtype.names else 0.00001

        print(f"Model loaded.")
        print(f"Dimensions: Users (m)={U.shape[0]}, Techniques (n)={V.shape[0]}, Embedding (k)={V.shape[1]}")
        print(f"Hyperparameters: c={c}, reg={reg_coeff}")

    except Exception as e:
        print(f"Failed to load model: {e}")
        return

    # 2. Setup Recommender
    # We instantiate the class and manually inject the learned embeddings
    m, k = U.shape
    n = V.shape[0]

    model = WalsRecommender(m=m, n=n, k=k)
    # Inject learned weights
    model._U = U
    model._V = V

    # 3. Prepare Test Data (OilRig)
    oilrig_techniques = {
        "T1047", "T1059.005", "T1124", "T1082",
        "T1497.001", "T1053.005", "T1027", "T1105",
        "T1070.004", "T1059.003", "T1071.001"
    }
    print(f"\nInput Techniques: {oilrig_techniques}")

    # Map technique IDs to indices
    tech_id_to_index = {tid: i for i, tid in enumerate(technique_ids)}

    input_indices = []
    for tid in oilrig_techniques:
        if tid in tech_id_to_index:
            input_indices.append(tech_id_to_index[tid])
        else:
            print(f"Warning: Technique {tid} not found in model vocabulary.")

    input_indices.sort()

    if not input_indices:
        print("No valid techniques found in input.")
        return

    # Create SparseTensor for input
    # indices: 2D array [num_entries, 2]. Here we are creating a vector, so dim 0 is index, but SparseTensor expects coords.
    # Actually, predict_new_entity logic expects a tensor of shape (n,) that essentially represents the row.
    # convert to dense inside the method: entity = tf.sparse.to_dense(tf.sparse.reorder(entity)).numpy()
    # So we need to provide a SparseTensor compatible with shape (n,).
    # Indices should be [[index1], [index2], ...]

    indices = [[i] for i in input_indices]
    values = [1.0] * len(input_indices)
    dense_shape = [n]

    entity_tensor = tf.SparseTensor(
        indices=indices,
        values=values,
        dense_shape=dense_shape
    )

    # 4. Predict
    print("Running prediction...")
    try:
        # predict_new_entity returns a dense array of scores for all techniques
        predictions = model.predict_new_entity(
            entity=entity_tensor,
            c=c,
            regularization_coefficient=reg_coeff,
            method=PredictionMethod.DOT
        )

        # 5. Process Results
        # Create a DataFrame
        df = pd.DataFrame({
            'technique_id': technique_ids,
            'score': predictions
        })

        # Filter out techniques that were in the input (optional, but good for recommendation)
        df_input = df[df['technique_id'].isin(oilrig_techniques)]
        df_recommendations = df[~df['technique_id'].isin(oilrig_techniques)]

        df_recommendations = df_recommendations.sort_values(by='score', ascending=False)

        print("\n--- Top 10 Recommended Techniques ---")
        print(df_recommendations.head(10).to_string(index=False))

        # Add technique names if possible (would need to load STIX data again, skipping for speed unless requested)

    except Exception as e:
        print(f"Error during prediction: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_inference("models/trained_model_wals.npz")
