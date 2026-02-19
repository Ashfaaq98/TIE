from test_inference import test_inference

if __name__ == "__main__":
    print("Testing the model from hyperparameter search: models/best_model_search.npz")
    test_inference("models/best_model_search.npz")
