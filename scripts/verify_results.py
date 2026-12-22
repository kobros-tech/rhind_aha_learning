"""Audit a result directory: completeness, integrity and recomputed statistics.

Usage: python scripts/verify_results.py RESULTS_DIR [--compare OTHER_DIR]
Exit status 0 means the checks passed. It does not mean a hypothesis was supported.
"""
import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rhind_aha import datasets as ds, evaluation as ev  # noqa: E402

problems = []


def check(condition, message):
    if not condition:
        problems.append(message)


def load(folder, name):
    def reject(token):
        raise ValueError(f"{name}: non-standard JSON value {token}")
    return json.loads((folder / name).read_text(), parse_constant=reject)


def read_rows(folder):
    return list(csv.DictReader((folder / "seed_results.csv").open()))


def close(a, b):
    return math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=1e-9)


def check_files(out):
    manifest = load(out, "manifest.json")
    present = {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()}
    check(present - {"manifest.json"} == set(manifest), "manifest does not list every file")
    for name, digest in manifest.items():
        path = out / name
        check(path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == digest,
              f"checksum mismatch: {name}")
    for figure in ("mnist_accuracy", "diabetes_regression", "convergence",
                   "runtime_comparison"):
        check(f"figures/{figure}.png" in present, f"missing figure {figure}")


def check_provenance(configs, environment):
    """Only for real runs: committed settings, a clean commit and locked versions."""
    check(set(configs) == {"diabetes", "mnist"}, "a dataset is missing")
    for name, cfg in configs.items():
        check(cfg == json.loads((ROOT / f"configs/{name}.json").read_text()),
              f"{name}: configuration differs from the committed file")
    check(bool(environment["git_commit"]), "no commit SHA recorded")
    check(environment["git_dirty"] is False, "run was made from a modified working tree")
    lock = dict(line.split("==") for line in
                (ROOT / "requirements-lock.txt").read_text().split() if "==" in line)
    for key, package in (("numpy", "numpy"), ("scipy", "scipy"),
                         ("scikit_learn", "scikit-learn")):
        check(environment[key] == lock[package], f"{package} differs from the lock file")


def check_rows(rows, configs):
    expected = set()
    for name, cfg in configs.items():
        once, seeded = ((["ols", "gd", "mean", "nlms_mu1", "nlms_tuned", "proportional"], [])
                        if name == "diabetes" else ([], ["nlms_mu1", "nlms_tuned"]))
        expected |= {(name, m, str(s)) for m in once + seeded for s in cfg["seeds"]}
        if name == "mnist":
            expected |= {(name, "ols", ""), (name, "logistic", "")}
    found = [(r["dataset"], r["method"], r["seed"]) for r in rows]
    check(len(found) == len(set(found)) and set(found) == expected,
          "seed_results.csv does not hold exactly the planned runs")


def check_splits(splits, configs):
    if "diabetes" in configs:
        cfg = configs["diabetes"]
        for seed in cfg["seeds"]:
            part = splits["diabetes"][str(seed)]
            n = len(part["train"]) + len(part["test"])
            train, test = ds.split_indices(n, cfg["test_fraction"], seed)
            check(part == {"train": train.tolist(), "test": test.tolist()},
                  f"diabetes split {seed} cannot be reproduced")
    if "mnist" in configs:
        cfg, part = configs["mnist"], splits["mnist"]
        n = len(part["fit"]) + len(part["validation"])
        fit, val = ds.split_indices(n, cfg["validation_fraction"], cfg["validation_seed"])
        check((part["fit"], part["validation"]) == (fit.tolist(), val.tolist()),
              "mnist split cannot be reproduced")


def check_diabetes(rows, analysis, splits):
    mine = [r for r in rows if r["dataset"] == "diabetes"]
    first = next(iter(splits.values()))
    n_train, n_test = len(first["train"]), len(first["test"])
    named = {**analysis["planned_tests"], **analysis["estimate_only"]}
    pairs = {"H2_nlms_mu1_minus_ols": ("nlms_mu1", "ols"),
             "H3_nlms_mu1_minus_nlms_tuned": ("nlms_mu1", "nlms_tuned"),
             "nlms_tuned_minus_ols": ("nlms_tuned", "ols")}
    p_values = {}
    for name, (a, b) in pairs.items():
        result = named[name]
        values = {m: [float(r["test_mse"]) for r in mine
                      if r["method"] == m and r["status"] == "ok"] for m in (a, b)}
        complete = all(len(v) == len(splits) for v in values.values())
        check(complete or not result["performed"], f"{name}: computed on missing seeds")
        if name.startswith("H"):
            p_values[name] = result.get("p_value", 1.0)
        if result["performed"] and complete:
            again = ev.corrected_resampled_t(np.subtract(values[a], values[b]),
                                             n_train, n_test)
            check(all(close(result[k], again[k]) for k in again),
                  f"{name}: statistics do not match seed_results.csv")
    for name, p in ev.holm(p_values).items():
        if analysis["planned_tests"][name]["performed"]:
            check(close(analysis["planned_tests"][name]["p_holm"], p), f"{name}: Holm")


def check_mnist(out, rows, analysis, cfg):
    with np.load(out / "mnist_predictions.npz") as stored:
        data = {k: stored[k] for k in stored.files}
    labels, correct = data["labels"], {}
    for r in (r for r in rows if r["dataset"] == "mnist" and r["test_accuracy"]):
        method = r["method"]
        index = (list(data[f"{method}_seeds"]).index(int(r["seed"]))
                 if r["seed"] else 0)
        hits = data[method][index] == labels
        check(close(r["test_accuracy"], hits.mean()),
              f"mnist {method} seed {r['seed']}: accuracy does not match predictions")
        correct.setdefault(method, []).append(hits)
    for name, result in {**analysis["planned_comparisons"],
                         **analysis["estimate_only"]}.items():
        if result["performed"]:
            a, b = name.split("_minus_")
            again = ev.paired_bootstrap(
                np.mean(correct[a], axis=0) - np.mean(correct[b], axis=0),
                result["level"], cfg["bootstrap_resamples"])
            check(all(close(result[k], again[k]) for k in again),
                  f"{name}: interval does not match predictions")


def same(a, b, where):
    """Recursive comparison of results, ignoring timings."""
    if isinstance(a, dict):
        check(isinstance(b, dict) and a.keys() == b.keys(), f"{where}: keys differ")
        for k in a.keys() & b.keys():
            if not k.endswith("seconds"):
                same(a[k], b[k], f"{where}.{k}")
    elif isinstance(a, list):
        check(len(a) == len(b), f"{where}: length differs")
        for i, (x, y) in enumerate(zip(a, b)):
            same(x, y, f"{where}[{i}]")
    else:
        try:
            check(a == b or close(a, b), f"{where}: {a!r} != {b!r}")
        except (TypeError, ValueError):
            problems.append(f"{where}: {a!r} != {b!r}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    out = args.results

    check_files(out)
    summary = load(out, "summary.json")
    configs = load(out, "experiment_config.json")
    analysis = load(out, "statistical_analysis.json")
    splits = load(out, "splits.json")
    environment = load(out, "environment.json")
    rows = read_rows(out)
    if not summary["smoke"]:
        check_provenance(configs, environment)
    check_rows(rows, configs)
    check_splits(splits, configs)
    if "diabetes" in configs:
        check_diabetes(rows, analysis["diabetes"], splits["diabetes"])
    if "mnist" in configs:
        check_mnist(out, rows, analysis["mnist"], configs["mnist"])
    if args.compare:
        same(rows, read_rows(args.compare), "seed_results")
        for name in ("statistical_analysis.json", "splits.json", "experiment_config.json"):
            same(load(out, name), load(args.compare, name), name)

    for problem in problems[:30]:
        print("FAIL:", problem)
    print("analysis status:", summary["analysis_status"])
    print("verification", "FAILED" if problems else "passed")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
