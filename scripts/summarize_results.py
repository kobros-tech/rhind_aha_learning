"""Draw the four figures for a result directory and add them to its manifest.

Usage: python scripts/summarize_results.py RESULTS_DIR
"""
import csv
import hashlib
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

out = Path(sys.argv[1])
rows = list(csv.DictReader((out / "seed_results.csv").open()))
curves = list(csv.DictReader((out / "metrics.csv").open()))
smoke = json.loads((out / "summary.json").read_text())["smoke"]
note = " (SMOKE RUN: synthetic data)" if smoke else ""
(out / "figures").mkdir(exist_ok=True)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(out / "figures" / name, dpi=200)
    plt.close(fig)


def per_seed(dataset, column, filename, ylabel, log=False):
    """One point per successful run, one column per method."""
    mine = [r for r in rows if r["dataset"] == dataset]
    methods = list(dict.fromkeys(r["method"] for r in mine))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    labels = []
    for i, method in enumerate(methods):
        runs = [r for r in mine if r["method"] == method]
        values = [float(r[column]) for r in runs if r.get(column)]
        ax.plot(np.full(len(values), i) + np.linspace(-0.15, 0.15, len(values)),
                values, "o", ms=4)
        failed = sum(r["status"].startswith("failed") for r in runs)
        labels.append(f"{method}\n{failed} failed" if failed else method)
    ax.set_xticks(range(len(methods)), labels, fontsize=8)
    ax.set_ylabel(ylabel)
    if log:
        ax.set_yscale("log")
    ax.set_title(f"{dataset}: one point per run{note}")
    save(fig, filename)


per_seed("mnist", "test_accuracy", "mnist_accuracy.png", "test accuracy")
per_seed("diabetes", "test_rmse", "diabetes_regression.png", "test RMSE (log scale)", True)

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
panels = (("diabetes", "train_mse", "training MSE (log scale)"),
          ("mnist", "train_accuracy", "training accuracy"))
for ax, (dataset, column, ylabel) in zip(axes, panels):
    mine = [c for c in curves if c["dataset"] == dataset and c["method"] != "gd"]
    for method in dict.fromkeys(c["method"] for c in mine):
        steps = sorted({int(c["step"]) for c in mine if c["method"] == method})
        values = [np.array([float(c[column]) for c in mine
                            if c["method"] == method and int(c["step"]) == s])
                  for s in steps]
        finite = [v[np.isfinite(v)] for v in values]
        steps = [s for s, v in zip(steps, finite) if v.size]
        finite = [v for v in finite if v.size]
        if not finite:
            continue
        line, = ax.plot(steps, [np.median(v) for v in finite], marker=".", label=method)
        ax.fill_between(steps, [v.min() for v in finite], [v.max() for v in finite],
                        alpha=0.2, color=line.get_color())
    ax.set(xlabel="epoch", ylabel=ylabel, title=f"{dataset}{note}")
    ax.legend(fontsize=8)
axes[0].set_yscale("log")
save(fig, "convergence.png")

fig, ax = plt.subplots(figsize=(8, 4.5))
keys = list(dict.fromkeys((r["dataset"], r["method"]) for r in rows
                         if r["method"] != "mean"))  # the mean is not fitted
times = [np.median([float(r["fit_seconds"]) for r in rows
                    if (r["dataset"], r["method"]) == k]) for k in keys]
ax.barh([f"{d}: {m}" for d, m in keys], times)
ax.set_xscale("log")
ax.set_xlabel("median fit time, seconds (compares implementations, not algorithms)")
ax.set_title(f"runtime{note}")
ax.invert_yaxis()
save(fig, "runtime_comparison.png")

manifest = {p.relative_to(out).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(out.rglob("*")) if p.is_file() and p.name != "manifest.json"}
(out / "manifest.json").write_text(json.dumps(manifest, indent=2))
