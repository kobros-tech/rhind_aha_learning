"""The implementation follows docs/experimental_protocol.md (synthetic data only)."""
import json
from pathlib import Path

import numpy as np
import pytest

from rhind_aha import datasets as ds, experiments as ex

ROOT = Path(__file__).resolve().parents[1]


def config(name):
    cfg = json.loads((ROOT / f"configs/{name}.json").read_text())
    cfg.update({k: v for k, v in ex.SMOKE.items() if k in cfg})
    return cfg


def test_frozen_configurations():
    d, m = (json.loads((ROOT / f"configs/{n}.json").read_text())
            for n in ("diabetes", "mnist"))
    grid = [1.0, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005]
    assert d["mu_grid"] == m["mu_grid"] == grid
    assert d["seeds"] == m["seeds"] == list(range(10))
    assert (d["epochs"], d["folds"], d["gd_iterations"]) == (50, 5, 20000)
    assert (m["epochs"], m["C_grid"]) == (10, [0.01, 0.1, 1.0])
    assert (m["validation_seed"], m["tuning_seed"]) == (12345, 100)


def test_inner_folds_are_identical_for_every_mu(monkeypatch):
    calls = []

    def fake(Z, Y, mu, epochs, seed, on_epoch=None):
        calls.append((mu, Z.copy(), Y.copy(), seed))
        return np.zeros(Z.shape[1]), 0.0

    monkeypatch.setattr(ex, "_train_nlms", fake)
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(353, 10)), rng.normal(size=353)
    ex._cv_mu(X, y, config("diabetes"), seed=3)
    first, second = calls[:5], calls[5:]
    assert [len(c[2]) for c in first] == [282, 282, 282, 283, 283]
    for a, b in zip(first, second):
        np.testing.assert_array_equal(a[1], b[1])
        np.testing.assert_array_equal(a[2], b[2])
        assert a[3] == b[3] == 3


def test_diabetes_selection_ignores_outer_test_rows():
    cfg = config("diabetes")
    X, y = ex._synthetic("diabetes")
    _, test = ds.split_indices(len(y), cfg["test_fraction"], 0)
    X2, y2 = X.copy(), y.copy()
    X2[test] += 50.0
    y2[test] -= 80.0
    a = ex.run_diabetes(cfg, X, y)[2]["cv_scores"][0]
    b = ex.run_diabetes(cfg, X2, y2)[2]["cv_scores"][0]
    assert a == b


def test_mnist_selection_ignores_test_data_and_logistic_has_no_bias_column(monkeypatch):
    seen = []

    class Spy(ex.LogisticRegression):
        def fit(self, X, y):
            seen.append((X.shape[1], self.fit_intercept))
            return super().fit(X, y)

    monkeypatch.setattr(ex, "LogisticRegression", Spy)
    Xtr, ytr, Xte, yte = ex._synthetic("mnist")
    a = ex.run_mnist(config("mnist"), Xtr, ytr, Xte, yte)[2]
    b = ex.run_mnist(config("mnist"), Xtr, ytr, 1.0 - Xte, (yte + 1) % 10)[2]
    assert a["selected"] == b["selected"]
    assert a["validation_accuracy"] == b["validation_accuracy"]
    assert seen and set(seen) == {(Xtr.shape[1], True)}


def test_untestable_hypotheses_are_not_marked_supported():
    cfg = config("diabetes") | {"mu_grid": [1.0]}
    tests = ex.run_diabetes(cfg, *ex._synthetic("diabetes"))[2]["planned_tests"]
    h3 = tests["H3_nlms_mu1_minus_nlms_tuned"]
    assert (h3["testable"], h3["supported"], h3["mean_difference"]) == (False, None, 0.0)

    cfg = config("mnist") | {"mu_grid": [1.0]}
    analysis = ex.run_mnist(cfg, *ex._synthetic("mnist"))[2]
    h4a = analysis["planned_comparisons"]["nlms_mu1_minus_nlms_tuned"]
    assert (h4a["testable"], h4a["supported"]) == (False, None)


def test_run_refuses_to_mix_with_old_results(tmp_path):
    (tmp_path / "old.csv").write_text("x")
    with pytest.raises(FileExistsError):
        ex.run([ROOT / "configs/diabetes.json"], tmp_path, smoke=True)
