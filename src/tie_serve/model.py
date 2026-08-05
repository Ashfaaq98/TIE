"""Numpy-only loading and inference for trained TIE models."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

_REQUIRED_KEYS = ("U", "V", "technique_ids", "hyperparameters")
_REQUIRED_HYPERPARAMETERS = ("c", "epochs", "regularization_coefficient")


class UnknownTechniqueError(KeyError):
    """Raised when a requested technique is not in the model's vocabulary."""

    def __init__(self, unknown: tuple[str, ...]):
        self.unknown = unknown
        super().__init__(f"model was not trained on: {', '.join(unknown)}")


@dataclass(frozen=True)
class Hyperparameters:
    """The hyperparameters a model was trained with, read back from its .npz."""

    c: float
    epochs: int
    regularization_coefficient: float


@dataclass(frozen=True)
class Prediction:
    """A single ranked technique prediction.

    `score` is an uncalibrated dot product: only the *ordering* is meaningful, and
    the gap between two scores has no probabilistic interpretation. It is bundled
    with `rank` deliberately, so that no consumer can restate a prediction without
    carrying its uncertainty alongside.
    """

    technique_id: str
    score: float
    rank: int
    """1-based position in the ranked list."""


class TIEModel:
    """A trained WALS model, ready to predict for new reports.

    Loads the `U`/`V` embeddings from a `.npz` written by `tie.cli.export_model` or
    `scripts/create_model.py`, and reproduces the cold-start prediction path of
    `tie.engine.TechniqueInferenceEngine.predict_for_new_report` without importing
    TensorFlow.

    Example:
        >>> model = TIEModel.load("models/best_model_search.npz")
        >>> for p in model.predict({"T1059.003", "T1105"}, k=5):
        ...     print(p.rank, p.technique_id, round(p.score, 4))
    """

    def __init__(
        self,
        U: np.ndarray,
        V: np.ndarray,
        technique_ids: tuple[str, ...],
        hyperparameters: Hyperparameters,
    ):
        if V.shape[0] != len(technique_ids):
            raise ValueError(
                f"V has {V.shape[0]} rows but {len(technique_ids)} technique ids"
            )
        if U.shape[1] != V.shape[1]:
            raise ValueError(
                f"embedding dimension mismatch: U is {U.shape}, V is {V.shape}"
            )
        if not 0.0 < hyperparameters.c < 1.0:
            # Upstream asserts alpha = (1/c) - 1 > 0, which is this condition.
            raise ValueError(f"c must be in (0, 1); got {hyperparameters.c}")

        self._U = U
        self._V = V
        self._technique_ids = technique_ids
        self._index = {tid: i for i, tid in enumerate(technique_ids)}
        self._hp = hyperparameters

    @classmethod
    def load(cls, path: str | Path) -> "TIEModel":
        """Loads a model from a `.npz` file.

        Raises:
            FileNotFoundError: if `path` does not exist.
            ValueError: if the file is missing required arrays or hyperparameters.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"no model at {path}")

        # allow_pickle stays off deliberately: a model file is untrusted input, and
        # none of the arrays we need require it.
        with np.load(path) as data:
            missing = [key for key in _REQUIRED_KEYS if key not in data]
            if missing:
                raise ValueError(f"{path} is missing arrays: {', '.join(missing)}")

            hp_row = data["hyperparameters"][0]
            hp_fields = hp_row.dtype.names or ()
            absent = [f for f in _REQUIRED_HYPERPARAMETERS if f not in hp_fields]
            if absent:
                # Defaulting here would silently change predictions, so refuse.
                raise ValueError(
                    f"{path} is missing hyperparameters: {', '.join(absent)}"
                )

            return cls(
                U=np.asarray(data["U"], dtype=np.float64),
                V=np.asarray(data["V"], dtype=np.float64),
                technique_ids=tuple(str(t) for t in data["technique_ids"]),
                hyperparameters=Hyperparameters(
                    c=float(hp_row["c"]),
                    epochs=int(hp_row["epochs"]),
                    regularization_coefficient=float(
                        hp_row["regularization_coefficient"]
                    ),
                ),
            )

    @property
    def technique_ids(self) -> tuple[str, ...]:
        """The model's vocabulary, in embedding-row order."""
        return self._technique_ids

    @property
    def hyperparameters(self) -> Hyperparameters:
        return self._hp

    @property
    def k(self) -> int:
        """Embedding dimension."""
        return self._V.shape[1]

    def __contains__(self, technique_id: str) -> bool:
        return technique_id in self._index

    def __repr__(self) -> str:
        return (
            f"TIEModel(techniques={len(self._technique_ids)}, k={self.k}, "
            f"c={self._hp.c}, reg={self._hp.regularization_coefficient})"
        )

    def _solve_embedding(self, indices: np.ndarray) -> np.ndarray:
        """Solves for a new report's k-dimensional embedding.

        Ported from `WalsRecommender._update_factor` specialised to a single entity.
        Given item factors V held fixed, this is the ordinary least-squares step:

            u = (VᵀV + Vᵀ(C−I)V + λI)⁻¹ Vᵀp

        where p is the binary observation vector and C the confidence weighting.

        Note:
            Upstream builds the `Vᵀ(C−I)V` term by summing `vᵢvᵢᵀ` over observed
            indices *unweighted*, rather than scaling each by `alpha`
            (`wals_recommender.py:126-142`). That is reproduced verbatim here — this
            is a port, not a fix. See `.local/STUDY.md` §10.3.
        """
        V = self._V
        n, k = V.shape

        p = np.zeros(n, dtype=np.float64)
        p[indices] = 1.0

        V_observed = V[indices]
        confidence_term = V_observed.T @ V_observed

        A = (
            V.T @ V
            + confidence_term
            + self._hp.regularization_coefficient * np.identity(k)
        )
        return np.linalg.inv(A) @ V.T @ p

    def predict(
        self,
        techniques: Iterable[str],
        k: int = 10,
        *,
        ignore_unknown: bool = False,
    ) -> list[Prediction]:
        """Predicts the most likely additional techniques for a new report.

        Args:
            techniques: MITRE ATT&CK technique ids already observed.
            k: how many ranked predictions to return.
            ignore_unknown: if True, silently drop ids outside the model's
                vocabulary instead of raising.

        Returns:
            Up to `k` predictions, highest score first, excluding the inputs.

        Raises:
            UnknownTechniqueError: if any input is outside the vocabulary and
                `ignore_unknown` is False.
            ValueError: if `k` is not positive, or no known techniques remain.
        """
        if k <= 0:
            raise ValueError(f"k must be positive; got {k}")

        # dict.fromkeys de-duplicates while preserving caller order, which keeps
        # error messages deterministic.
        requested = tuple(dict.fromkeys(techniques))
        unknown = tuple(t for t in requested if t not in self._index)
        if unknown and not ignore_unknown:
            raise UnknownTechniqueError(unknown)

        known = [t for t in requested if t in self._index]
        if not known:
            raise ValueError("no known techniques supplied")

        indices = np.array(sorted(self._index[t] for t in known), dtype=int)

        embedding = self._solve_embedding(indices)
        scores = embedding @ self._V.T

        # Rank everything except what the caller already told us about.
        candidates = np.setdiff1d(np.arange(len(self._technique_ids)), indices)
        ordered = candidates[np.argsort(-scores[candidates], kind="stable")][:k]

        return [
            Prediction(
                technique_id=self._technique_ids[i],
                score=float(scores[i]),
                rank=rank,
            )
            for rank, i in enumerate(ordered, start=1)
        ]
