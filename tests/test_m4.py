"""The figure and verification scripts, on a synthetic smoke run."""
import csv
import hashlib
import json
import shutil
import subprocess
import sys

import numpy as np
import pytest

from rhind_aha import experiments as ex
from test_protocol import ROOT


def script(name, *args):
    return subprocess.run([sys.executable, ROOT / "scripts" / name, *map(str, args)],
                          capture_output=True, text=True)


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    out = tmp_path_factory.mktemp("m4") / "r"
    ex.run([ROOT / "configs/diabetes.json", ROOT / "configs/mnist.json"], out, smoke=True)
    done = script("summarize_results.py", out)
    assert done.returncode == 0, done.stderr
    return out


def rehash(out, name):
    manifest = json.loads((out / "manifest.json").read_text())
    manifest[name] = hashlib.sha256((out / name).read_bytes()).hexdigest()
    (out / "manifest.json").write_text(json.dumps(manifest))


def test_complete_smoke_run_verifies_and_reproduces(results, tmp_path):
    copy = shutil.copytree(results, tmp_path / "copy")
    done = script("verify_results.py", results, "--compare", copy)
    assert done.returncode == 0, done.stdout + done.stderr


def test_b_training_loss_is_recorded_per_epoch(results):
    steps = [(c["seed"], c["step"]) for c in
             csv.DictReader((results / "metrics.csv").open())
             if c["method"] == "proportional"]
    assert steps == [("0", "1"), ("0", "2"), ("1", "1"), ("1", "2")]


@pytest.mark.parametrize("column", ["test_mse", "test_accuracy"])
def test_altered_result_is_detected_even_with_matching_checksum(results, tmp_path, column):
    out = shutil.copytree(results, tmp_path / "r")
    path = out / "seed_results.csv"
    rows = list(csv.DictReader(path.open()))
    target = next(r for r in rows if r[column] and r["method"] == "nlms_mu1")
    target[column] = str(float(target[column]) * 0.9)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    rehash(out, "seed_results.csv")
    done = script("verify_results.py", out)
    assert done.returncode == 1 and "do" in done.stdout and "FAIL" in done.stdout


def test_missing_figure_is_detected(results, tmp_path):
    out = shutil.copytree(results, tmp_path / "r")
    (out / "figures/convergence.png").unlink()
    assert script("verify_results.py", out).returncode == 1


CONFIGS = [ROOT / "configs/diabetes.json", ROOT / "configs/mnist.json"]


def package(out, smoke_flag=True):
    ex.run(CONFIGS, out, smoke=True)
    done = script("summarize_results.py", out)
    assert done.returncode == 0, done.stderr
    if not smoke_flag:  # present the package as a real experiment
        edit_json(out, "summary.json", lambda d: d.update(smoke=False))
    return out


def edit_json(out, name, change):
    data = json.loads((out / name).read_text())
    change(data)
    (out / name).write_text(json.dumps(data))
    rehash(out, name)


@pytest.mark.parametrize("smoke_flag", [True, False])
@pytest.mark.parametrize("dataset,columns", [("diabetes", 11), ("mnist", 21)])
def test_incomplete_package_is_rejected(monkeypatch, tmp_path, dataset, columns,
                                        smoke_flag):
    real = ex._train_nlms

    def diverge(Z, Y, mu, epochs, seed, on_epoch=None):
        theta, seconds = real(Z, Y, mu, epochs, seed, on_epoch)
        if on_epoch and Z.shape[1] == columns and seed == 1:
            theta = np.full_like(theta, np.nan)
        return theta, seconds

    monkeypatch.setattr(ex, "_train_nlms", diverge)
    done = script("verify_results.py", package(tmp_path / "r", smoke_flag))
    assert done.returncode == 1 and "verification FAILED" in done.stdout
    assert f"incomplete analysis: {dataset} analysis_status" in done.stdout
    other = "mnist" if dataset == "diabetes" else "diabetes"
    assert f"incomplete analysis: {other}" not in done.stdout


@pytest.mark.parametrize("name,change", [
    ("summary.json", lambda d: d["analysis_status"].update(mnist="incomplete")),
    ("summary.json", lambda d: d["analysis_status"].pop("diabetes")),
    ("summary.json", lambda d: d.pop("analysis_status")),
    ("statistical_analysis.json", lambda d: d["diabetes"]["planned_tests"]
     ["H2_nlms_mu1_minus_ols"].update(performed=False)),
])
def test_inconsistent_completeness_claims_are_rejected(results, tmp_path, name, change):
    out = shutil.copytree(results, tmp_path / "r")
    edit_json(out, name, change)
    done = script("verify_results.py", out)
    assert done.returncode == 1 and "incomplete analysis" in done.stdout, done.stderr


def test_negative_control_failures_are_counted_but_accepted(monkeypatch, tmp_path):
    def fail(*args):
        raise ex.lm.ProportionalFailure("forced")

    monkeypatch.setattr(ex.lm, "proportional_epoch", fail)
    out = package(tmp_path / "r")
    done = script("verify_results.py", out)
    assert done.returncode == 0, done.stdout + done.stderr
    edit_json(out, "summary.json", lambda d: d["datasets"]["diabetes"]
              ["proportional"].update(failures=0))
    done = script("verify_results.py", out)
    assert done.returncode == 1 and "failed runs" in done.stdout


def edit_csv(path, column, change):
    rows = list(csv.DictReader(path.open()))
    target = next(r for r in rows if r[column])
    target[column] = str(change(float(target[column])))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def edit_npz(path, change):
    with np.load(path) as stored:
        data = {key: stored[key].copy() for key in stored.files}
    change(data)
    np.savez_compressed(path, **data)


def another_wrong_class(data):
    """Change one wrong prediction to another wrong one: accuracy is unchanged."""
    predicted, labels = data["nlms_mu1"][0], data["labels"]
    before = np.mean(predicted == labels)
    i = np.flatnonzero(predicted != labels)[0]
    predicted[i] = next(c for c in range(10) if c not in (predicted[i], labels[i]))
    assert np.mean(predicted == labels) == before


def change_label(data):
    data["labels"][0] = (data["labels"][0] + 1) % 10


@pytest.mark.parametrize("filename,alter", [
    ("metrics.csv", lambda p: edit_csv(p, "train_mse", lambda v: v * 1.01)),
    ("mnist_predictions.npz", lambda p: edit_npz(p, another_wrong_class)),
    ("mnist_predictions.npz", lambda p: edit_npz(p, change_label)),
    ("summary.json", lambda p: p.write_text(p.read_text().replace(
        '"smoke": true', '"smoke": false'))),
    ("summary.json", lambda p: edit_json(
        p.parent, p.name,
        lambda d: d["datasets"]["diabetes"]["ols"]["test_mse"].update(mean=1.0))),
], ids=["metrics", "predictions", "labels", "summary-flag", "summary-value"])
def test_comparison_detects_a_difference(results, tmp_path, filename, alter):
    other = shutil.copytree(results, tmp_path / "other")
    alter(other / filename)
    done = script("verify_results.py", results, "--compare", other)
    assert done.returncode == 1, done.stdout + done.stderr
    assert f"FAIL: {filename}" in done.stdout


def test_comparison_ignores_only_timings(results, tmp_path):
    other = shutil.copytree(results, tmp_path / "other")
    edit_csv(other / "seed_results.csv", "fit_seconds", lambda v: v + 100)
    edit_csv(other / "seed_results.csv", "tune_seconds", lambda v: v + 100)
    rehash(other, "seed_results.csv")
    edit_json(other, "summary.json", lambda d: d["datasets"]["diabetes"]["ols"]
              ["fit_seconds"].update(mean=100.0))
    done = script("verify_results.py", results, "--compare", other)
    assert done.returncode == 0, done.stdout + done.stderr


@pytest.mark.parametrize("key,value", [("git_commit", "0" * 40), ("numpy", "0.0"),
                                       ("data_checksums", {})])
def test_comparison_requires_the_same_provenance(results, tmp_path, key, value):
    other = shutil.copytree(results, tmp_path / "other")
    edit_json(other, "environment.json", lambda d: d.update({key: value}))
    done = script("verify_results.py", results, "--compare", other)
    assert done.returncode == 1 and f"environment.json.{key}" in done.stdout


def test_comparison_accepts_different_hardware(results, tmp_path):
    other = shutil.copytree(results, tmp_path / "other")
    edit_json(other, "environment.json", lambda d: d.update(cpu="another CPU"))
    done = script("verify_results.py", results, "--compare", other)
    assert done.returncode == 0 and "another CPU" in done.stdout


def test_comparison_validates_the_second_manifest(results, tmp_path):
    other = shutil.copytree(results, tmp_path / "other")
    figure = other / "figures/convergence.png"
    figure.write_bytes(figure.read_bytes() + b"x")
    done = script("verify_results.py", results, "--compare", other)
    assert done.returncode == 1
    assert "second package: checksum mismatch: figures/convergence.png" in done.stdout
