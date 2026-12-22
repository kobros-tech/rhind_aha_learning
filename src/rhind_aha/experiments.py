"""The two experiments of docs/experimental_protocol.md."""
import csv
import hashlib
import json
import os
import platform
import subprocess
import time
import warnings
from pathlib import Path

import numpy as np
import scipy
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from . import datasets as ds
from . import evaluation as ev
from . import linear_model as lm


def _timed(fn, *args, **kwargs):
    start = time.perf_counter()
    out = fn(*args, **kwargs)
    return out, time.perf_counter() - start


def _train_nlms(Z, Y, mu, epochs, seed, on_epoch=None):
    """NLMS from zero. Returns theta and training time without evaluation."""
    rng = np.random.default_rng(seed)
    theta = np.zeros(Y.shape[1:] + (Z.shape[1],))
    seconds = 0.0
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(Z))
        _, dt = _timed(lm.nlms_epoch, theta, Z, Y, order, mu)
        seconds += dt
        if on_epoch:
            on_epoch(epoch, theta)
    return theta, seconds


def _at_edge(value, grid) -> bool:
    """True when a selected hyperparameter is the smallest or largest tried."""
    return value in (min(grid), max(grid))


def _cv_mu(X, y, cfg, seed):
    """Choose mu by k-fold CV inside the training part; scaling refit per fold."""
    folds = np.array_split(np.random.default_rng(seed).permutation(len(y)), cfg["folds"])
    scores = {}
    for mu in cfg["mu_grid"]:
        errors = []
        for k, valid in enumerate(folds):
            train = np.concatenate([f for j, f in enumerate(folds) if j != k])
            Xt, Xv = ds.standardize(X[train], X[valid])
            theta, _ = _train_nlms(ds.add_bias(Xt), y[train], mu, cfg["epochs"], seed)
            errors.append(np.mean((ds.add_bias(Xv) @ theta - y[valid]) ** 2))
        scores[mu] = float(np.mean(errors))
    return min(scores, key=scores.get), scores


def run_diabetes(cfg: dict, X: np.ndarray, y: np.ndarray):
    """Return per-seed rows, convergence rows, statistics and split indices."""
    rows, curves, splits, tuning = [], [], {}, {}
    for seed in cfg["seeds"]:
        train, test = ds.split_indices(len(y), cfg["test_fraction"], seed)
        splits[seed] = {"train": train.tolist(), "test": test.tolist()}
        Xtr, Xte = ds.standardize(X[train], X[test])
        Ztr, Zte, ytr, yte = ds.add_bias(Xtr), ds.add_bias(Xte), y[train], y[test]

        def add(method, theta, seconds, mu=None, tune=0.0, status="ok"):
            row = {"dataset": "diabetes", "method": method, "seed": seed, "mu": mu,
                   "fit_seconds": seconds, "tune_seconds": tune, "status": status}
            if theta is not None:
                with np.errstate(over="ignore", invalid="ignore"):
                    metrics = ev.regression_metrics(yte, Zte @ theta)
                    train_mse = float(np.mean((Ztr @ theta - ytr) ** 2))
                if np.isfinite([metrics["mse"], train_mse]).all():
                    row.update({f"test_{k}": v for k, v in metrics.items()})
                    row["train_mse"] = train_mse
                else:
                    row["status"] = "failed: non-finite predictions"
            rows.append(row)

        def curve(method):
            return lambda epoch, theta: curves.append(
                {"dataset": "diabetes", "method": method, "seed": seed, "step": epoch,
                 "train_mse": float(np.mean((Ztr @ theta - ytr) ** 2))})

        theta, sec = _timed(lm.fit_ols, Ztr, ytr)
        add("ols", theta, sec)
        record = set(range(1, 51)) | set(range(500, cfg["gd_iterations"] + 1, 500))
        (theta, history), sec = _timed(lm.fit_gradient_descent, Ztr, ytr,
                                       cfg["gd_iterations"], record)
        add("gd", theta, sec)
        curves.extend({"dataset": "diabetes", "method": "gd", "seed": seed, "step": t,
                       "train_mse": m} for t, m in history)
        mean_only = np.zeros(Ztr.shape[1])
        mean_only[-1] = ytr.mean()
        add("mean", mean_only, 0.0)

        theta, sec = _train_nlms(Ztr, ytr, 1.0, cfg["epochs"], seed, curve("nlms_mu1"))
        add("nlms_mu1", theta, sec, mu=1.0)
        (mu, scores), tune = _timed(_cv_mu, X[train], ytr, cfg, seed)
        tuning[seed] = {str(k): v for k, v in scores.items()}
        theta, sec = _train_nlms(Ztr, ytr, mu, cfg["epochs"], seed, curve("nlms_tuned"))
        add("nlms_tuned", theta, sec, mu=mu, tune=tune)
        rows[-1]["mu_at_grid_edge"] = _at_edge(mu, cfg["mu_grid"])

        rng = np.random.default_rng(seed)
        theta = rng.standard_normal(Ztr.shape[1])
        status, seconds = "ok", 0.0
        try:
            for _ in range(cfg["epochs"]):
                _, dt = _timed(lm.proportional_epoch, theta, Ztr, ytr,
                               rng.permutation(len(ytr)))
                seconds += dt
        except lm.ProportionalFailure as error:
            status, theta = f"failed: {error}", None
        add("proportional", theta, seconds, status=status)

    by = {m: [r["test_mse"] for r in rows if r["method"] == m]
          for m in ("ols", "nlms_mu1", "nlms_tuned")}
    n_train, n_test = len(train), len(test)
    compare = lambda a, b: ev.corrected_resampled_t(
        np.subtract(by[a], by[b]), n_train, n_test)
    tests = {"H2_nlms_mu1_minus_ols": compare("nlms_mu1", "ols"),
             "H3_nlms_mu1_minus_nlms_tuned": compare("nlms_mu1", "nlms_tuned")}
    for name, p in ev.holm({k: v["p_value"] for k, v in tests.items()}).items():
        tests[name]["p_holm"] = p
    selected = [r["mu"] for r in rows if r["method"] == "nlms_tuned"]
    for name, result in tests.items():
        testable = name.startswith("H2") or any(mu != 1.0 for mu in selected)
        result["testable"] = testable
        result["supported"] = (bool(result["p_holm"] < 0.05
                                    and result["mean_difference"] > 0)
                               if testable else None)
    analysis = {"metric": "test_mse", "planned_tests": tests,
                "estimate_only": {"nlms_tuned_minus_ols": compare("nlms_tuned", "ols")},
                "cv_scores": tuning}
    return rows, curves, analysis, splits


def _accuracy_curve(curves, method, seed, Z, Y, labels):
    def record(epoch, theta):
        scores = Z @ theta.T
        curves.append({"dataset": "mnist", "method": method, "seed": seed,
                       "step": epoch, "train_mse": float(np.mean((scores - Y) ** 2)),
                       "train_accuracy": float(np.mean(scores.argmax(1) == labels))})
    return record


def run_mnist(cfg: dict, Xtr, ytr, Xte, yte):
    """Return per-seed rows, convergence rows, statistics and test predictions.

    Hyperparameters use only the training set. Test data are used once per
    fitted model, after all choices have been made.
    """
    Ztr, Zte, Ytr = ds.add_bias(Xtr), ds.add_bias(Xte), ds.one_hot(ytr)
    fit_idx, val_idx = ds.split_indices(len(ytr), cfg["validation_fraction"],
                                        cfg["validation_seed"])
    rows, curves, predictions = [], [], {}

    scores, tune_nlms = {}, 0.0
    for mu in cfg["mu_grid"]:
        theta, sec = _train_nlms(Ztr[fit_idx], Ytr[fit_idx], mu, cfg["epochs"],
                                 cfg["tuning_seed"])
        tune_nlms += sec
        scores[mu] = float(np.mean((Ztr[val_idx] @ theta.T).argmax(1) == ytr[val_idx]))
    mu_star = max(scores, key=scores.get)

    def logistic(C, X, y):
        model = LogisticRegression(C=C, max_iter=cfg["logistic_max_iter"])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(X, y)
        converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
        return model, "ok" if converged else "max_iter reached"

    c_scores, tune_logistic = {}, 0.0
    for C in cfg["C_grid"]:
        (model, _), sec = _timed(logistic, C, Xtr[fit_idx], ytr[fit_idx])
        tune_logistic += sec
        c_scores[C] = float(model.score(Xtr[val_idx], ytr[val_idx]))
    C_star = max(c_scores, key=c_scores.get)

    def add(method, seed, predicted, seconds, **extra):
        accuracy = float(np.mean(predicted == yte))
        rows.append({"dataset": "mnist", "method": method, "seed": seed,
                     "test_accuracy": accuracy, "test_error": 1.0 - accuracy,
                     "fit_seconds": seconds, **extra})
        predictions.setdefault(method, []).append(predicted.astype(np.uint8))

    theta, sec = _timed(lm.fit_ols, Ztr, Ytr)
    add("ols", None, (Zte @ theta.T).argmax(1), sec, status="ok",
        train_mse=float(np.mean((Ztr @ theta.T - Ytr) ** 2)))
    (model, status), sec = _timed(logistic, C_star, Xtr, ytr)
    add("logistic", None, model.predict(Xte), sec, status=status,
        C=C_star, tune_seconds=tune_logistic,
        C_at_grid_edge=_at_edge(C_star, cfg["C_grid"]))

    for method, mu, tune in (("nlms_mu1", 1.0, 0.0), ("nlms_tuned", mu_star, tune_nlms)):
        for seed in cfg["seeds"]:
            record = _accuracy_curve(curves, method, seed, Ztr, Ytr, ytr)
            theta, sec = _train_nlms(Ztr, Ytr, mu, cfg["epochs"], seed, record)
            add(method, seed, (Zte @ theta.T).argmax(1), sec, mu=mu,
                tune_seconds=tune, status="ok",
                mu_at_grid_edge=(_at_edge(mu, cfg["mu_grid"])
                                 if method == "nlms_tuned" else None),
                train_mse=float(np.mean((Ztr @ theta.T - Ytr) ** 2)))

    correct = {m: np.mean([p == yte for p in ps], axis=0) for m, ps in predictions.items()}

    def compare(a, b, level):
        return ev.paired_bootstrap(correct[a] - correct[b], level,
                                   cfg["bootstrap_resamples"])

    family = 1 - 0.05 / 3  # Bonferroni over the three H4 comparisons
    analysis = {
        "metric": "test_accuracy",
        "planned_comparisons": {
            f"{a}_minus_{b}": compare(a, b, family) for a, b in
            (("nlms_mu1", "nlms_tuned"), ("nlms_mu1", "logistic"),
             ("nlms_tuned", "logistic"))},
        "estimate_only": {f"{a}_minus_ols": compare(a, "ols", 0.95)
                          for a in ("nlms_mu1", "nlms_tuned")},
        "validation_accuracy": {str(k): v for k, v in scores.items()},
        "validation_accuracy_logistic": {str(k): v for k, v in c_scores.items()},
        "selected": {"mu": mu_star, "C": C_star}}
    for name, result in analysis["planned_comparisons"].items():
        testable = name != "nlms_mu1_minus_nlms_tuned" or mu_star < 1.0
        result["hypothesis"] = "H4a" if name.endswith("nlms_tuned") else "H4b"
        result["testable"] = testable
        result["supported"] = result["ci_high"] < 0 if testable else None
    analysis["H4b_supported"] = all(
        r["supported"] for r in analysis["planned_comparisons"].values()
        if r["hypothesis"] == "H4b")
    stacked = {m: np.stack(p) for m, p in predictions.items()}
    return rows, curves, analysis, stacked


def environment() -> dict:
    """Versions, CPU and commit, for the audit trail."""
    def git(*args):
        try:
            return subprocess.check_output(("git",) + args, text=True,
                                           cwd=Path(__file__).resolve().parent,
                                           stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    cpu = platform.processor()
    if Path("/proc/cpuinfo").exists():
        names = [l for l in Path("/proc/cpuinfo").read_text().splitlines()
                 if l.startswith("model name")]
        cpu = names[0].split(":", 1)[1].strip() if names else cpu
    status = git("status", "--porcelain")
    return {"python": platform.python_version(), "platform": platform.platform(),
            "numpy": np.__version__, "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__, "cpu": cpu,
            "cpu_count": os.cpu_count(), "blas_threads": 1,
            "git_commit": git("rev-parse", "HEAD"),
            "git_dirty": None if status is None else bool(status),
            "data_checksums": {"mnist": ds.MNIST_SHA256, "diabetes": ds.DIABETES_SHA256}}


def _write_csv(path: Path, rows: list):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        writer.writerows(rows)


def _synthetic(name: str):
    """Small random stand-ins so that smoke runs never touch real test data."""
    rng = np.random.default_rng(0)
    if name == "diabetes":
        X = rng.normal(size=(100, 10))
        return X, X @ rng.normal(size=10) + 150 + rng.normal(size=100)
    weights = rng.normal(size=(20, 10))
    Xtr, Xte = rng.random((300, 20)), rng.random((100, 20))
    return Xtr, (Xtr @ weights).argmax(1), Xte, (Xte @ weights).argmax(1)


SMOKE = {"seeds": [0, 1], "epochs": 2, "gd_iterations": 100, "mu_grid": [1.0, 0.1],
         "C_grid": [1.0], "bootstrap_resamples": 200}


def run(config_paths, out_dir, data_dir="data", smoke=False):
    """Run the configured experiments and write the result files."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if any(p.is_file() for p in out.iterdir()):
        raise FileExistsError(f"{out} already holds files; choose an empty directory")
    seeds, curves, analysis, configs, splits = [], [], {}, {}, {}
    with threadpool_limits(1):
        for path in config_paths:
            cfg = json.loads(Path(path).read_text())
            if smoke:
                cfg.update({k: v for k, v in SMOKE.items() if k in cfg})
            name = cfg["dataset"]
            configs[name] = cfg
            if name == "diabetes":
                data = _synthetic(name) if smoke else ds.load_diabetes_raw()
                r, c, analysis[name], splits = run_diabetes(cfg, *data)
            else:
                data = _synthetic(name) if smoke else ds.load_mnist(data_dir)
                r, c, analysis[name], predictions = run_mnist(cfg, *data)
                np.savez_compressed(out / "mnist_predictions.npz", labels=data[3],
                                    **predictions)
            seeds += r
            curves += c

    summary = {"smoke": smoke, "datasets": {}}
    for name in configs:
        mine = [r for r in seeds if r["dataset"] == name]
        summary["datasets"][name] = {}
        for method in dict.fromkeys(r["method"] for r in mine):
            runs = [r for r in mine if r["method"] == method]
            entry = {"failures": sum(r["status"].startswith("failed") for r in runs)}
            for key in ("test_mse", "test_rmse", "test_r2", "test_accuracy",
                        "test_error", "train_mse", "fit_seconds"):
                values = [r[key] for r in runs if r.get(key) is not None]
                if values:
                    entry[key] = ev.describe(values)
            summary["datasets"][name][method] = entry

    _write_csv(out / "seed_results.csv", seeds)
    _write_csv(out / "metrics.csv", curves)
    for filename, content in (("summary.json", summary),
                              ("statistical_analysis.json", analysis),
                              ("experiment_config.json", configs),
                              ("splits.json", splits),
                              ("environment.json", environment())):
        (out / filename).write_text(json.dumps(content, indent=2))
    digests = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
               for p in sorted(out.iterdir()) if p.is_file() and p.name != "manifest.json"}
    (out / "manifest.json").write_text(json.dumps(digests, indent=2))
