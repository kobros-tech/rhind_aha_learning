"""Metrics and the pre-specified statistical procedures."""
import numpy as np
from scipy import stats


def regression_metrics(y: np.ndarray, prediction: np.ndarray) -> dict:
    """MSE, RMSE and R^2 (R^2 relative to the mean of the evaluated targets)."""
    mse = float(np.mean((y - prediction) ** 2))
    return {"mse": mse, "rmse": float(np.sqrt(mse)),
            "r2": float(1.0 - mse / np.var(y))}


def describe(values) -> dict:
    """Mean, sample SD, median, minimum, maximum and count."""
    v = np.asarray(values, float)
    return {"n": int(v.size), "mean": float(v.mean()),
            "sd": float(v.std(ddof=1)) if v.size > 1 else 0.0,
            "median": float(np.median(v)), "min": float(v.min()),
            "max": float(v.max())}


def corrected_resampled_t(differences, n_train: int, n_test: int,
                          level: float = 0.95) -> dict:
    """Nadeau-Bengio test for paired differences over repeated random splits.

    The variance factor is ``1/J + n_test/n_train``. It is a heuristic
    correction for overlapping training sets, so results are approximate.
    """
    d = np.asarray(differences, float)
    J = d.size
    mean = float(d.mean())
    se = float(np.sqrt((1.0 / J + n_test / n_train) * d.var(ddof=1)))
    half = float(stats.t.ppf(0.5 + level / 2, J - 1)) * se
    if se > 0:
        p = float(2 * stats.t.sf(abs(mean) / se, J - 1))
    else:
        p = 1.0 if mean == 0 else 0.0
    return {"mean_difference": mean, "ci_low": mean - half,
            "ci_high": mean + half, "level": level, "p_value": p}


def holm(p_values: dict) -> dict:
    """Holm step-down adjusted p-values."""
    adjusted, running = {}, 0.0
    m = len(p_values)
    for rank, (name, p) in enumerate(sorted(p_values.items(), key=lambda kv: kv[1])):
        running = max(running, min(1.0, (m - rank) * p))
        adjusted[name] = running
    return adjusted


def paired_bootstrap(differences, level: float, resamples: int = 10_000,
                     seed: int = 0) -> dict:
    """Percentile interval for the mean of per-test-item paired differences."""
    d = np.asarray(differences, float)
    rng = np.random.default_rng(seed)
    means = np.array([d[rng.integers(d.size, size=d.size)].mean()
                      for _ in range(resamples)])
    low, high = np.quantile(means, [0.5 - level / 2, 0.5 + level / 2])
    return {"mean_difference": float(d.mean()), "ci_low": float(low),
            "ci_high": float(high), "level": level}
