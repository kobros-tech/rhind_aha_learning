"""Focused checks for the M3 review findings (synthetic data only)."""
import hashlib
import json

import numpy as np
import pytest

from rhind_aha import datasets as ds, experiments as ex
from test_protocol import ROOT, config

REAL_TRAIN = ex._train_nlms


def diabetes(cfg=None):
    return ex.run_diabetes(cfg or config("diabetes"), *ex._synthetic("diabetes"))


def status(rows, method):
    return {r["seed"]: r["status"] for r in rows if r["method"] == method}


def break_final_fit(monkeypatch, is_target, how="parameters"):
    """Make selected final fits (those with a curve callback) diverge."""
    def fake(Z, Y, mu, epochs, seed, on_epoch=None):
        theta, sec = REAL_TRAIN(Z, Y, mu, epochs, seed, on_epoch)
        if on_epoch and is_target(mu, seed):
            if how == "parameters":
                theta = np.full_like(theta, np.nan)
            else:  # finite at the end, non-finite on the way
                with np.errstate(invalid="ignore"):
                    on_epoch(epochs, np.full_like(theta, np.nan))
        return theta, sec

    monkeypatch.setattr(ex, "_train_nlms", fake)


# 1. B random streams
def test_b_uses_independent_generators_for_start_and_order(monkeypatch):
    starts, orders = [], []

    def spy(theta, Z, y, order):
        if len(orders) % 2 == 0:  # first of the two smoke epochs
            starts.append(theta.copy())
        orders.append(order.copy())

    monkeypatch.setattr(ex.lm, "proportional_epoch", spy)
    diabetes()
    for seed in (0, 1):
        expected = np.random.default_rng(seed)
        np.testing.assert_array_equal(
            starts[seed], np.random.default_rng(seed).standard_normal(11))
        for epoch in range(2):
            np.testing.assert_array_equal(orders[2 * seed + epoch],
                                          expected.permutation(80))


# 2. failed runs
def test_failed_c1_blocks_both_planned_tests(monkeypatch):
    break_final_fit(monkeypatch, lambda mu, seed: mu == 1.0 and seed == 1)
    rows, _, analysis, _ = diabetes(config("diabetes") | {"mu_grid": [0.1]})
    assert status(rows, "nlms_mu1")[1] == "failed: non-finite parameters"
    assert analysis["status"] == "incomplete"
    for result in analysis["planned_tests"].values():
        assert not result["performed"] and result["supported"] is None
        assert result["failed_seeds"] == {"nlms_mu1": [1]}
        assert "p_value" not in result


def test_failed_tuned_run_keeps_holm_family_of_two(monkeypatch):
    break_final_fit(monkeypatch, lambda mu, seed: mu == 0.1)
    analysis = diabetes(config("diabetes") | {"mu_grid": [0.1]})[2]
    h2, h3 = analysis["planned_tests"].values()
    assert h2["performed"] and h2["p_holm"] == min(1.0, 2 * h2["p_value"])
    assert not h3["performed"]
    assert not analysis["estimate_only"]["nlms_tuned_minus_ols"]["performed"]


def test_non_finite_training_curve_fails_the_run(monkeypatch):
    break_final_fit(monkeypatch, lambda mu, seed: mu == 1.0, how="curve")
    rows = diabetes()[0]
    assert set(status(rows, "nlms_mu1").values()) == {"failed: non-finite training loss"}


def test_no_finite_cv_score_is_explicit(monkeypatch):
    def fake(Z, Y, mu, epochs, seed, on_epoch=None):
        value = 0.0 if on_epoch else np.nan  # only CV fits diverge
        return np.full(Z.shape[1], value), 0.0

    monkeypatch.setattr(ex, "_train_nlms", fake)
    rows, _, analysis, _ = diabetes()
    assert set(status(rows, "nlms_tuned").values()) == {
        "failed: no finite cross-validation score"}
    assert not analysis["planned_tests"]["H3_nlms_mu1_minus_nlms_tuned"]["performed"]


def test_failed_mnist_run_has_no_accuracy_and_no_reduced_comparison(monkeypatch):
    break_final_fit(monkeypatch, lambda mu, seed: mu == 1.0 and seed == 1)
    cfg = config("mnist") | {"mu_grid": [0.1]}
    rows, _, analysis, predictions, _ = ex.run_mnist(cfg, *ex._synthetic("mnist"))
    bad = next(r for r in rows if r["method"] == "nlms_mu1" and r["seed"] == 1)
    assert bad["status"].startswith("failed") and "test_accuracy" not in bad
    assert list(predictions["nlms_mu1_seeds"]) == [0]
    assert analysis["status"] == "incomplete" and analysis["H4b_supported"] is None
    result = analysis["planned_comparisons"]["nlms_mu1_minus_logistic"]
    assert not result["performed"] and result["failed_seeds"] == {"nlms_mu1": [1]}


def test_artifacts_report_incomplete_analysis_as_strict_json(monkeypatch, tmp_path):
    break_final_fit(monkeypatch, lambda mu, seed: mu == 1.0 and seed == 1)
    assert ex.run([ROOT / "configs/diabetes.json"], tmp_path / "r", smoke=True) is False

    def strict(name):
        def reject(token):
            raise AssertionError(token)
        return json.loads((tmp_path / "r" / name).read_text(), parse_constant=reject)

    summary = strict("summary.json")
    assert summary["analysis_status"] == {"diabetes": "incomplete"}
    entry = summary["datasets"]["diabetes"]["nlms_mu1"]
    assert entry["failed_seeds"] == [1] and "test_mse" not in entry
    strict("statistical_analysis.json")
    for name, digest in strict("manifest.json").items():
        assert hashlib.sha256((tmp_path / "r" / name).read_bytes()).hexdigest() == digest


# 3. MNIST split artifact
def test_splits_file_holds_both_datasets(tmp_path):
    ex.run([ROOT / "configs/diabetes.json", ROOT / "configs/mnist.json"],
           tmp_path / "r", smoke=True)
    splits = json.loads((tmp_path / "r/splits.json").read_text())
    assert set(splits) == {"diabetes", "mnist"} and set(splits["diabetes"]) == {"0", "1"}
    cfg = config("mnist")
    fit, val = ds.split_indices(300, cfg["validation_fraction"], cfg["validation_seed"])
    assert splits["mnist"] == {"seed": 12345, "fit": fit.tolist(),
                               "validation": val.tolist()}


# 4. logistic convergence
def test_every_logistic_candidate_records_convergence():
    cfg = config("mnist") | {"C_grid": [0.01, 1.0], "logistic_max_iter": 1}
    rows, _, analysis, _, _ = ex.run_mnist(cfg, *ex._synthetic("mnist"))
    candidates = analysis["logistic_candidates"]
    assert set(candidates) == {"0.01", "1.0"}
    assert all(c["converged"] is False and c["status"] == "max_iter reached"
               for c in candidates.values())
    assert next(r for r in rows if r["method"] == "logistic")["status"] == "max_iter reached"


# 5. output directory
@pytest.mark.parametrize("kind", ["subdirectory", "hidden file", "plain file"])
def test_output_must_be_an_empty_directory(tmp_path, kind):
    out = tmp_path / "out"
    if kind == "plain file":
        out.write_text("x")
    else:
        out.mkdir()
        (out / "old").mkdir() if kind == "subdirectory" else (out / ".keep").touch()
    with pytest.raises(FileExistsError):
        ex.run([ROOT / "configs/diabetes.json"], out, smoke=True)
