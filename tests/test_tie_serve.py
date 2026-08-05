"""Tests for the numpy-only serving layer.

The golden values in `EXPECTED_TOP_10` were verified bit-for-bit against the
upstream TensorFlow path (`WalsRecommender._update_factor`): max absolute
difference across all 611 scores was exactly 0.0 for both shipped models. They
are pinned here so any future change to the prediction math has to be deliberate.
"""

import sys

import numpy as np
import pytest

from tie_serve import (
    Hyperparameters,
    Prediction,
    TIEModel,
    UnknownTechniqueError,
)

BEST_MODEL = "models/best_model_search.npz"
QUICK_MODEL = "models/trained_model_wals.npz"

# OilRig threat-actor techniques — the long-standing manual test case.
OILRIG = [
    "T1027",
    "T1047",
    "T1053.005",
    "T1059.003",
    "T1059.005",
    "T1070.004",
    "T1071.001",
    "T1082",
    "T1105",
    "T1124",
    "T1497.001",
]

EXPECTED_TOP_10 = [
    ("T1140", 0.27380722503067045),
    ("T1547.001", 0.2620288114365201),
    ("T1204.002", 0.2576682836124822),
    ("T1566.001", 0.24675657534371806),
    ("T1083", 0.24454170145260248),
    ("T1057", 0.21620679332684645),
    ("T1112", 0.19274046098825842),
    ("T1033", 0.1906252872709088),
    ("T1113", 0.18992534028225222),
    ("T1059.001", 0.18793696558058853),
]


@pytest.fixture(scope="module")
def model() -> TIEModel:
    return TIEModel.load(BEST_MODEL)


class TestLoad:
    def test_loads_shipped_models(self):
        for path in (BEST_MODEL, QUICK_MODEL):
            m = TIEModel.load(path)
            assert len(m.technique_ids) == 611
            assert m.k == 4

    def test_reads_hyperparameters(self, model: TIEModel):
        hp = model.hyperparameters
        assert isinstance(hp, Hyperparameters)
        assert hp.c == pytest.approx(0.1)
        assert hp.regularization_coefficient == pytest.approx(0.01)
        assert hp.epochs == 25

    def test_missing_file(self):
        with pytest.raises(FileNotFoundError):
            TIEModel.load("models/does_not_exist.npz")

    def test_rejects_incomplete_npz(self, tmp_path):
        path = tmp_path / "partial.npz"
        np.savez(path, U=np.zeros((2, 4)))
        with pytest.raises(ValueError, match="missing arrays"):
            TIEModel.load(path)

    def test_rejects_out_of_range_c(self):
        # c outside (0, 1) makes alpha non-positive; upstream asserts against it.
        with pytest.raises(ValueError, match="c must be in"):
            TIEModel(
                U=np.zeros((3, 4)),
                V=np.zeros((2, 4)),
                technique_ids=("T1000", "T1001"),
                hyperparameters=Hyperparameters(1.0, 25, 0.01),
            )

    def test_rejects_shape_mismatch(self):
        with pytest.raises(ValueError, match="technique ids"):
            TIEModel(
                U=np.zeros((3, 4)),
                V=np.zeros((5, 4)),
                technique_ids=("T1000", "T1001"),
                hyperparameters=Hyperparameters(0.1, 25, 0.01),
            )


class TestPredict:
    def test_matches_upstream_output(self, model: TIEModel):
        """The regression gate: identical to the TensorFlow path."""
        predictions = model.predict(OILRIG, k=10)
        assert len(predictions) == 10
        for prediction, (technique_id, score) in zip(predictions, EXPECTED_TOP_10):
            assert prediction.technique_id == technique_id
            assert prediction.score == pytest.approx(score, rel=1e-12)

    def test_ranks_are_sequential_and_scores_descend(self, model: TIEModel):
        predictions = model.predict(OILRIG, k=20)
        assert [p.rank for p in predictions] == list(range(1, 21))
        scores = [p.score for p in predictions]
        assert scores == sorted(scores, reverse=True)

    def test_excludes_input_techniques(self, model: TIEModel):
        returned = {p.technique_id for p in model.predict(OILRIG, k=50)}
        assert returned.isdisjoint(OILRIG)

    def test_order_independent(self, model: TIEModel):
        forward = model.predict(OILRIG, k=10)
        backward = model.predict(list(reversed(OILRIG)), k=10)
        assert forward == backward

    def test_duplicates_ignored(self, model: TIEModel):
        assert model.predict(OILRIG, k=10) == model.predict(OILRIG * 2, k=10)

    def test_k_caps_results(self, model: TIEModel):
        assert len(model.predict(OILRIG, k=3)) == 3

    def test_rejects_non_positive_k(self, model: TIEModel):
        with pytest.raises(ValueError, match="k must be positive"):
            model.predict(OILRIG, k=0)

    def test_returns_prediction_objects(self, model: TIEModel):
        prediction = model.predict(OILRIG, k=1)[0]
        assert isinstance(prediction, Prediction)
        # score and rank must travel with the id, by construction
        assert prediction.technique_id and prediction.rank == 1
        assert isinstance(prediction.score, float)


class TestUnknownTechniques:
    def test_raises_by_default(self, model: TIEModel):
        with pytest.raises(UnknownTechniqueError) as excinfo:
            model.predict(["T1059.003", "T9999", "T8888"])
        assert excinfo.value.unknown == ("T9999", "T8888")

    def test_ignore_unknown_drops_them(self, model: TIEModel):
        with_junk = model.predict(["T1059.003", "T9999"], k=5, ignore_unknown=True)
        clean = model.predict(["T1059.003"], k=5)
        assert with_junk == clean

    def test_all_unknown_is_an_error(self, model: TIEModel):
        with pytest.raises(ValueError, match="no known techniques"):
            model.predict(["T9999"], ignore_unknown=True)

    def test_membership_check(self, model: TIEModel):
        assert "T1059.003" in model
        assert "T9999" not in model


def test_no_tensorflow_on_the_serving_path():
    """The whole point of this package: prediction without TensorFlow."""
    assert "tensorflow" not in sys.modules, (
        "tensorflow was imported on the serving path — something in tie_serve "
        "is pulling in the training stack"
    )
