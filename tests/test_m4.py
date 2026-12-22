"""The figure and verification scripts, on a synthetic smoke run."""
import csv
import hashlib
import json
import shutil
import subprocess
import sys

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
