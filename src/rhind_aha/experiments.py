"""The two experiments of docs/experimental_protocol.md."""
import csv
import hashlib
import json
import math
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
        # Divergence is detected and recorded by the caller.
        with np.errstate(over="ignore", invalid="ignore"):
            _, dt = _timed(lm.nlms_epoch, theta, Z, Y, order, mu)
            seconds += dt
            if on_epoch:
                on_epoch(epoch, theta)
    return theta, seconds


def _at_edge(value, grid) -> bool:
    """True when a selected hyperparameter is the smallest or largest tried."""
    return value in (min(grid), max(grid))


def _losses(curves, method, seed):
    return [c["train_mse"] for c in curves
            if c["method"] == method and c["seed"] == seed]


def _failure(theta, losses):
    """Reason why a fitted linear model cannot be evaluated, or None."""
    if not np.isfinite(theta).all():
        return "failed: non-finite parameters"
    if not np.isfinite(losses).all():
        return "failed: non-finite training loss"
    return None


def _not_performed(failed_seeds):
    return {"performed": False, "failed_seeds": failed_seeds,
            "reason": "required runs failed; not computed on a reduced sample"}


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
            with np.errstate(over="ignore", invalid="ignore"):
                error = np.mean((ds.add_bias(Xv) @ theta - y[valid]) ** 2)
            errors.append(error if np.isfinite(theta).all() else np.inf)
        mean = float(np.mean(errors))
        scores[mu] = mean if np.isfinite(mean) else float("inf")
    finite = {mu: s for mu, s in scores.items() if np.isfinite(s)}
    return (min(finite, key=finite.get) if finite else None), scores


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
                reason = _failure(theta, _losses(curves, method, seed))
                if reason is None:
                    with np.errstate(over="ignore", invalid="ignore"):
                        metrics = ev.regression_metrics(yte, Zte @ theta)
                        train_mse = float(np.mean((Ztr @ theta - ytr) ** 2))
                    if np.isfinite([*metrics.values(), train_mse]).all():
                        row.update({f"test_{k}": v for k, v in metrics.items()})
                        row["train_mse"] = train_mse
                    else:
                        reason = "failed: non-finite predictions or metrics"
                if reason:
                    row["status"] = reason
            rows.append(row)

        def curve(method):
            return lambda epoch, theta: curves.append(
                {"dataset": "diabetes", "method": method, "seed": seed, "step": epoch,
                 "train_mse": float(np.mean((Ztr @ theta - ytr) ** 2))})

        theta, sec = _timed(lm.fit_ols, Ztr, ytr)
        add("ols", theta, sec)
        record = set(range(1, 51)) | set(range(500, cfg["gd_iterations"] + 1, 500))
        with np.errstate(over="ignore", invalid="ignore"):
            (theta, history), sec = _timed(lm.fit_gradient_descent, Ztr, ytr,
                                           cfg["gd_iterations"], record)
        curves.extend({"dataset": "diabetes", "method": "gd", "seed": seed, "step": t,
                       "train_mse": m} for t, m in history)
        add("gd", theta, sec)
        mean_only = np.zeros(Ztr.shape[1])
        mean_only[-1] = ytr.mean()
        add("mean", mean_only, 0.0)

        theta, sec = _train_nlms(Ztr, ytr, 1.0, cfg["epochs"], seed, curve("nlms_mu1"))
        add("nlms_mu1", theta, sec, mu=1.0)
        (mu, scores), tune = _timed(_cv_mu, X[train], ytr, cfg, seed)
        tuning[seed] = {str(k): v for k, v in scores.items()}
        if mu is None:
            add("nlms_tuned", None, 0.0, tune=tune,
                status="failed: no finite cross-validation score")
        else:
            theta, sec = _train_nlms(Ztr, ytr, mu, cfg["epochs"], seed,
                                     curve("nlms_tuned"))
            add("nlms_tuned", theta, sec, mu=mu, tune=tune)
            rows[-1]["mu_at_grid_edge"] = _at_edge(mu, cfg["mu_grid"])

        # M2: the initial vector and the permutations each build their own generator.
        theta = np.random.default_rng(seed).standard_normal(Ztr.shape[1])
        order_rng = np.random.default_rng(seed)
        status, seconds = "ok", 0.0
        try:
            for _ in range(cfg["epochs"]):
                _, dt = _timed(lm.proportional_epoch, theta, Ztr, ytr,
                               order_rng.permutation(len(ytr)))
                seconds += dt
                with np.errstate(over="ignore", invalid="ignore"):
                    curve("proportional")(len(_losses(curves, "proportional", seed)) + 1,
                                          theta)
        except lm.ProportionalFailure as error:
            status, theta = f"failed: {error}", None
        add("proportional", theta, seconds, status=status)

    n_train, n_test = len(train), len(test)

    def compare(a, b):
        failed = {m: [r["seed"] for r in rows
                      if r["method"] == m and r["status"] != "ok"] for m in (a, b)}
        failed = {m: s for m, s in failed.items() if s}
        if failed:
            return _not_performed(failed)
        values = {m: [r["test_mse"] for r in rows if r["method"] == m] for m in (a, b)}
        with np.errstate(over="ignore", invalid="ignore"):
            result = ev.corrected_resampled_t(
                np.subtract(values[a], values[b]), n_train, n_test)
        if not all(math.isfinite(v) for v in result.values()):
            return {"performed": False, "reason": "statistic overflowed"}
        return {"performed": True, **result}

    tests = {"H2_nlms_mu1_minus_ols": compare("nlms_mu1", "ols"),
             "H3_nlms_mu1_minus_nlms_tuned": compare("nlms_mu1", "nlms_tuned")}
    # The Holm family stays at two: a missing test counts as p = 1.
    adjusted = ev.holm({k: v.get("p_value", 1.0) for k, v in tests.items()})
    selected = [r["mu"] for r in rows if r["method"] == "nlms_tuned"]
    for name, result in tests.items():
        testable = name.startswith("H2") or any(mu != 1.0 for mu in selected)
        result["testable"] = testable
        result["supported"] = None
        if result["performed"]:
            result["p_holm"] = adjusted[name]
            if testable:
                result["supported"] = bool(adjusted[name] < 0.05
                                           and result["mean_difference"] > 0)
    estimates = {"nlms_tuned_minus_ols": compare("nlms_tuned", "ols")}
    complete = all(r["performed"] for r in (*tests.values(), *estimates.values()))
    analysis = {"status": "complete" if complete else "incomplete",
                "metric": "test_mse", "planned_tests": tests,
                "estimate_only": estimates, "cv_scores": tuning}
    return rows, curves, analysis, splits


def _classify(Z, theta):
    """Predicted classes, or None when a score is not finite."""
    with np.errstate(over="ignore", invalid="ignore"):
        scores = Z @ theta.T
    return scores.argmax(1) if np.isfinite(scores).all() else None


def _accuracy_curve(curves, method, seed, Z, Y, labels):
    def record(epoch, theta):
        scores = Z @ theta.T
        accuracy = (float(np.mean(scores.argmax(1) == labels))
                    if np.isfinite(scores).all() else float("nan"))
        curves.append({"dataset": "mnist", "method": method, "seed": seed,
                       "step": epoch, "train_mse": float(np.mean((scores - Y) ** 2)),
                       "train_accuracy": accuracy})
    return record


def run_mnist(cfg: dict, Xtr, ytr, Xte, yte):
    """Return rows, convergence rows, statistics, test predictions and split.

    Hyperparameters use only the training set. Test data are used once per
    fitted model, after all choices have been made.
    """
    Ztr, Zte, Ytr = ds.add_bias(Xtr), ds.add_bias(Xte), ds.one_hot(ytr)
    fit_idx, val_idx = ds.split_indices(len(ytr), cfg["validation_fraction"],
                                        cfg["validation_seed"])
    split = {"seed": cfg["validation_seed"], "fit": fit_idx.tolist(),
             "validation": val_idx.tolist()}
    rows, curves, predictions, prediction_seeds = [], [], {}, {}

    scores, tune_nlms = {}, 0.0
    for mu in cfg["mu_grid"]:
        theta, sec = _train_nlms(Ztr[fit_idx], Ytr[fit_idx], mu, cfg["epochs"],
                                 cfg["tuning_seed"])
        tune_nlms += sec
        predicted = _classify(Ztr[val_idx], theta) if np.isfinite(theta).all() else None
        scores[mu] = (None if predicted is None
                      else float(np.mean(predicted == ytr[val_idx])))
    finite = {mu: s for mu, s in scores.items() if s is not None}
    mu_star = max(finite, key=finite.get) if finite else None

    def logistic(C, X, y):
        model = LogisticRegression(C=C, max_iter=cfg["logistic_max_iter"])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(X, y)
        converged = True
        for w in caught:
            if issubclass(w.category, ConvergenceWarning):
                converged = False
            else:  # do not swallow unrelated warnings
                warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
        return model, {"converged": converged,
                       "status": "ok" if converged else "max_iter reached",
                       "n_iter": int(np.max(model.n_iter_))}

    candidates, tune_logistic = {}, 0.0
    for C in cfg["C_grid"]:
        (model, info), sec = _timed(logistic, C, Xtr[fit_idx], ytr[fit_idx])
        tune_logistic += sec
        candidates[C] = {"validation_accuracy": float(model.score(Xtr[val_idx],
                                                                  ytr[val_idx])), **info}
    C_star = max(candidates, key=lambda C: candidates[C]["validation_accuracy"])

    def add(method, seed, predicted, seconds, status="ok", **extra):
        row = {"dataset": "mnist", "method": method, "seed": seed,
               "fit_seconds": seconds, "status": status, **extra}
        if predicted is not None:
            accuracy = float(np.mean(predicted == yte))
            row.update(test_accuracy=accuracy, test_error=1.0 - accuracy)
            predictions.setdefault(method, []).append(predicted.astype(np.uint8))
            prediction_seeds.setdefault(method, []).append(seed)
        rows.append(row)

    def add_linear(method, seed, theta, seconds, losses=(), **extra):
        status = _failure(theta, losses)
        predicted = None if status else _classify(Zte, theta)
        train_mse = None
        if predicted is not None:
            with np.errstate(over="ignore", invalid="ignore"):
                train_mse = float(np.mean((Ztr @ theta.T - Ytr) ** 2))
            if not math.isfinite(train_mse):
                predicted, train_mse = None, None
        if predicted is None and status is None:
            status = "failed: non-finite predictions or metrics"
        add(method, seed, predicted, seconds, status or "ok",
            train_mse=train_mse, **extra)

    theta, sec = _timed(lm.fit_ols, Ztr, Ytr)
    add_linear("ols", None, theta, sec)
    (model, info), sec = _timed(logistic, C_star, Xtr, ytr)
    add("logistic", None, model.predict(Xte) if np.isfinite(model.coef_).all() else None,
        sec, info["status"] if np.isfinite(model.coef_).all()
        else "failed: non-finite parameters",
        C=C_star, n_iter=info["n_iter"], tune_seconds=tune_logistic,
        C_at_grid_edge=_at_edge(C_star, cfg["C_grid"]))

    for method, mu, tune in (("nlms_mu1", 1.0, 0.0), ("nlms_tuned", mu_star, tune_nlms)):
        for seed in cfg["seeds"]:
            if mu is None:
                add(method, seed, None, 0.0, "failed: no finite validation score",
                    mu=None, tune_seconds=tune)
                continue
            record = _accuracy_curve(curves, method, seed, Ztr, Ytr, ytr)
            theta, sec = _train_nlms(Ztr, Ytr, mu, cfg["epochs"], seed, record)
            add_linear(method, seed, theta, sec, _losses(curves, method, seed),
                       mu=mu, tune_seconds=tune,
                       mu_at_grid_edge=(_at_edge(mu, cfg["mu_grid"])
                                        if method == "nlms_tuned" else None))

    def compare(a, b, level):
        failed = {m: [r["seed"] for r in rows if r["method"] == m
                      and "test_accuracy" not in r] for m in (a, b)}
        failed = {m: s for m, s in failed.items() if s}
        if failed:
            return _not_performed(failed)
        correct = {m: np.mean([p == yte for p in predictions[m]], axis=0)
                   for m in (a, b)}
        return {"performed": True, **ev.paired_bootstrap(
            correct[a] - correct[b], level, cfg["bootstrap_resamples"])}

    family = 1 - 0.05 / 3  # Bonferroni over the three H4 comparisons
    planned = {f"{a}_minus_{b}": compare(a, b, family) for a, b in
               (("nlms_mu1", "nlms_tuned"), ("nlms_mu1", "logistic"),
                ("nlms_tuned", "logistic"))}
    for name, result in planned.items():
        first = name == "nlms_mu1_minus_nlms_tuned"
        testable = not first or mu_star != 1.0
        result["hypothesis"] = "H4a" if first else "H4b"
        result["testable"] = testable
        result["supported"] = (result["ci_high"] < 0
                               if testable and result["performed"] else None)
    h4b = [r["supported"] for r in planned.values() if r["hypothesis"] == "H4b"]
    estimates = {f"{a}_minus_ols": compare(a, "ols", 0.95)
                 for a in ("nlms_mu1", "nlms_tuned")}
    complete = all(r["performed"] for r in (*planned.values(), *estimates.values()))
    analysis = {
        "status": "complete" if complete else "incomplete",
        "metric": "test_accuracy", "planned_comparisons": planned,
        "estimate_only": estimates,
        "H4b_supported": None if None in h4b else all(h4b),
        "validation_accuracy": {str(k): v for k, v in scores.items()},
        "validation_accuracy_logistic":
            {str(k): v["validation_accuracy"] for k, v in candidates.items()},
        "logistic_candidates": {str(k): v for k, v in candidates.items()},
        "selected": {"mu": mu_star, "C": C_star}}
    stacked = {m: np.stack(p) for m, p in predictions.items()}
    stacked.update({f"{m}_seeds": np.array(s) for m, s in prediction_seeds.items()
                    if m.startswith("nlms")})
    return rows, curves, analysis, stacked, split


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


def _json_safe(value):
    """Write non-finite numbers as strings so that every file is strict JSON."""
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def _write_json(path: Path, content):
    path.write_text(json.dumps(_json_safe(content), indent=2, allow_nan=False))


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


def run(config_paths, out_dir, data_dir="data", smoke=False) -> bool:
    """Run the experiments and write the result files.

    Returns False when a planned analysis could not be performed.
    """
    out = Path(out_dir)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(f"{out} is not an empty directory")
    out.mkdir(parents=True, exist_ok=True)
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
                r, c, analysis[name], splits[name] = run_diabetes(cfg, *data)
            else:
                data = _synthetic(name) if smoke else ds.load_mnist(data_dir)
                r, c, analysis[name], predictions, splits[name] = run_mnist(cfg, *data)
                np.savez_compressed(out / "mnist_predictions.npz", labels=data[3],
                                    **predictions)
            seeds += r
            curves += c

    complete = all(a["status"] == "complete" for a in analysis.values())
    summary = {"smoke": smoke,
               "analysis_status": {n: a["status"] for n, a in analysis.items()},
               "datasets": {}}
    for name in configs:
        mine = [r for r in seeds if r["dataset"] == name]
        summary["datasets"][name] = {}
        for method in dict.fromkeys(r["method"] for r in mine):
            runs = [r for r in mine if r["method"] == method]
            failed = [r["seed"] for r in runs if r["status"].startswith("failed")]
            entry = {"runs": len(runs), "failures": len(failed), "failed_seeds": failed}
            if failed and method != "proportional":  # B alone is described as it is
                entry["status"] = "incomplete: no statistics on a reduced sample"
                summary["datasets"][name][method] = entry
                continue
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
        _write_json(out / filename, content)
    digests = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
               for p in sorted(out.iterdir()) if p.is_file() and p.name != "manifest.json"}
    _write_json(out / "manifest.json", digests)
    return complete
