"""Numpy-only serving layer for trained Technique Inference Engine models.

Loads a `.npz` produced by `tie.cli` or `scripts/create_model.py` and predicts
ranked ATT&CK techniques for a new report, without importing TensorFlow.

    >>> from tie_serve import TIEModel
    >>> model = TIEModel.load("models/best_model_search.npz")
    >>> model.predict({"T1059.003", "T1105", "T1082"}, k=5)

The prediction math is ported from `tie.recommender.wals_recommender`; the
training path still lives in `tie` and still needs TensorFlow.
"""

from tie_serve.model import (
    Hyperparameters,
    Prediction,
    TIEModel,
    UnknownTechniqueError,
)

__all__ = [
    "TIEModel",
    "Prediction",
    "Hyperparameters",
    "UnknownTechniqueError",
]
