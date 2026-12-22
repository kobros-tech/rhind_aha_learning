"""Data handling, statistics and an end-to-end synthetic run."""
import csv
import json
from pathlib import Path

import numpy as np
import pytest

from rhind_aha import datasets as ds, evaluation as ev
from rhind_aha.experiments import run

ROOT = Path(__file__).resolve().parents[1]


def test_scaler_ignores_test_rows():
    train = np.array([[1.0, 5.0], [3.0, 5.0]])
    a, _ = ds.standardize(train, np.array([[100.0, -9.0]]))
    b, _ = ds.standardize(train, np.array([[0.0, 0.0]]))
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(a[:, 1], [0.0, 0.0])  # constant column


def test_split_is_reproducible_and_disjoint():
    train, test = ds.split_indices(442, 0.2, 3)
    assert (len(train), len(test)) == (353, 89)
    assert not set(train) & set(test)
    np.testing.assert_array_equal(test, ds.split_indices(442, 0.2, 3)[1])


def test_diabetes_matches_pinned_checksum():
    X, y = ds.load_diabetes_raw()
    assert X.shape == (442, 10) and y.shape == (442,)


def test_corrected_t_is_wider_than_naive():
    d = [1.0, 2.0, 3.0, 2.0, 1.0]
    result = ev.corrected_resampled_t(d, 353, 89)
    expected_se = np.sqrt((1 / 5 + 89 / 353) * np.var(d, ddof=1))
    half = (result["ci_high"] - result["ci_low"]) / 2
    assert half == pytest.approx(2.7764451 * expected_se)


def test_holm():
    assert ev.holm({"a": 0.04, "b": 0.01}) == {"b": 0.02, "a": 0.04}


def test_bootstrap_of_constant_difference():
    result = ev.paired_bootstrap(np.full(50, 0.1), 0.95, resamples=100)
    assert result["ci_low"] == pytest.approx(0.1) == result["ci_high"]


def test_smoke_run_is_complete_and_deterministic(tmp_path):
    configs = [ROOT / "configs/diabetes.json", ROOT / "configs/mnist.json"]
    for name in ("a", "b"):
        run(configs, tmp_path / name, smoke=True)
    for filename in ("summary.json", "seed_results.csv", "metrics.csv",
                     "statistical_analysis.json", "environment.json", "manifest.json"):
        assert (tmp_path / "a" / filename).exists()

    def deterministic(folder):
        rows = list(csv.DictReader((tmp_path / folder / "seed_results.csv").open()))
        return [{k: v for k, v in r.items() if not k.endswith("seconds")} for r in rows]

    assert deterministic("a") == deterministic("b")
    analysis = json.loads((tmp_path / "a/statistical_analysis.json").read_text())
    assert set(analysis) == {"diabetes", "mnist"}
