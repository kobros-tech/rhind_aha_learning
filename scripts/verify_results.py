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

TIMING = {"fit_seconds", "tune_seconds"}
# Must agree between two runs. CPU and platform may differ and are only printed.
PROVENANCE = ("git_commit", "git_dirty", "python", "numpy", "scipy", "scikit_learn",
              "blas_threads", "data_checksums")
problems = []


def check(condition, message):
    if not condition:
        problems.append(message)


def load(folder, name):
    def reject(token):
        raise ValueError(f"{name}: non-standard JSON value {token}")
    return json.loads((folder / name).read_text(), parse_constant=reject)


def read_csv(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def close(a, b):
    return math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=1e-9)


def check_files(out, label=""):
    manifest = load(out, "manifest.json")
    present = {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()}
    check(present - {"manifest.json"} == set(manifest),
          f"{label}manifest does not list every file")
    for name, digest in manifest.items():
        path = out / name
        check(path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == digest,
              f"{label}checksum mismatch: {name}")
    for figure in ("mnist_accuracy", "diabetes_regression", "convergence",
                   "runtime_comparison"):
        check(f"figures/{figure}.png" in present, f"{label}missing figure {figure}")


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


def check_complete(summary, configs, analysis, rows):
    """Reject a package whose planned analysis is missing or incomplete.

    Failures of the proportional negative control are counted, not rejected.
    """
    status = summary.get("analysis_status", {})
    check(set(status) == set(configs),
          "incomplete analysis: analysis_status does not cover the configured datasets")
    for name in configs:
        check(status.get(name) == "complete",
              f"incomplete analysis: {name} analysis_status is {status.get(name)!r}")
        result = analysis.get(name, {})
        planned = result.get("planned_tests", result.get("planned_comparisons", {}))
        comparisons = [*planned.values(), *result.get("estimate_only", {}).values()]
        check(result.get("status") == "complete" and len(comparisons) > 0
              and all(c.get("performed") is True for c in comparisons),
              f"incomplete analysis: {name} planned comparisons were not all performed")
        mine = [r for r in rows if r["dataset"] == name]
        for method in dict.fromkeys(r["method"] for r in mine):
            failed = sum(r["status"].startswith("failed")
                         for r in mine if r["method"] == method)
            reported = summary.get("datasets", {}).get(name, {}).get(method, {})
            check(reported.get("failures") == failed,
                  f"{name} {method}: summary does not report {failed} failed runs")
            if method != "proportional":
                check(failed == 0,
                      f"incomplete analysis: {name} {method} has {failed} failed runs")


def same(a, b, where):
    """Recursive comparison of results. Only the timing fields are ignored."""
    if isinstance(a, dict):
        check(isinstance(b, dict) and a.keys() == b.keys(), f"{where}: keys differ")
        for k in a.keys() & b.keys():
            if k not in TIMING:
                same(a[k], b[k], f"{where}.{k}")
    elif isinstance(a, list):
        check(len(a) == len(b), f"{where}: length differs")
        for i, (x, y) in enumerate(zip(a, b)):
            same(x, y, f"{where}[{i}]")
    elif type(a) is int and type(b) is int:
        check(a == b, f"{where}: {a!r} != {b!r}")
    else:
        try:
            check(a == b or close(a, b), f"{where}: {a!r} != {b!r}")
        except (TypeError, ValueError):
            problems.append(f"{where}: {a!r} != {b!r}")


def compare_runs(out, other, datasets):
    """Compare the scientific content and provenance of two packages.

    Both manifests are validated. Figures are not compared with each other,
    because they are drawn from the compared data.
    """
    check_files(other, "second package: ")
    first, second = load(out, "environment.json"), load(other, "environment.json")
    for key in PROVENANCE:
        same(first.get(key), second.get(key), f"environment.json.{key}")
    for label, env in (("first", first), ("second", second)):
        print(f"{label} run hardware:", env.get("cpu"), "|", env.get("platform"))
    for name in ("seed_results.csv", "metrics.csv"):
        same(read_csv(out / name), read_csv(other / name), name)
    for name in ("summary.json", "statistical_analysis.json", "splits.json",
                 "experiment_config.json"):
        same(load(out, name), load(other, name), name)
    if "mnist" in datasets:  # element by element, not only through accuracies
        name = "mnist_predictions.npz"
        with np.load(out / name) as a, np.load(other / name) as b:
            check(set(a.files) == set(b.files), f"{name}: arrays differ in name")
            for key in set(a.files) & set(b.files):
                x, y = a[key], b[key]
                check(x.dtype == y.dtype and np.array_equal(x, y),
                      f"{name}: array {key} differs")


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
    rows = read_csv(out / "seed_results.csv")
    if not summary["smoke"]:
        check_provenance(configs, environment)
    check_rows(rows, configs)
    check_complete(summary, configs, analysis, rows)
    check_splits(splits, configs)
    if "diabetes" in configs:
        check_diabetes(rows, analysis["diabetes"], splits["diabetes"])
    if "mnist" in configs:
        check_mnist(out, rows, analysis["mnist"], configs["mnist"])
    if args.compare:
        compare_runs(out, args.compare, configs)

    for problem in problems[:30]:
        print("FAIL:", problem)
    print("analysis status:", summary.get("analysis_status"))
    print("verification", "FAILED" if problems else "passed")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
