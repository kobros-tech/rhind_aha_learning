"""Generate every result number, table and figure of the manuscript from an artifact.

Usage: python paper/make_assets.py PATH_TO_UNZIPPED_results
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

here = Path(__file__).resolve().parent
res = Path(sys.argv[1])
S = json.loads((res / "summary.json").read_text())
A = json.loads((res / "statistical_analysis.json").read_text())
rows = list(csv.DictReader((res / "seed_results.csv").open()))
curves = list(csv.DictReader((res / "metrics.csv").open()))
assert not S["smoke"] and set(S["analysis_status"].values()) == {"complete"}
(here / "generated").mkdir(exist_ok=True)
(here / "figures").mkdir(exist_ok=True)

D, M = S["datasets"]["diabetes"], S["datasets"]["mnist"]
names = {"ols": "OLS", "gd": "Gradient descent", "mean": "Training mean",
         "nlms_mu1": "Full step ($\\mu=1$)", "nlms_tuned": "Tuned NLMS",
         "proportional": "Proportional control", "logistic": "Logistic regression"}


def table(file, spec, head, body):
    text = [f"\\begin{{tabular}}{{{spec}}}", "\\toprule", head + " \\\\", "\\midrule"]
    text += [" & ".join(r) + " \\\\" for r in body] + ["\\bottomrule", "\\end{tabular}"]
    (here / "generated" / file).write_text("\n".join(text) + "\n")


table("diabetes.tex", "lrrr", "Method & Test MSE (SD) & RMSE & $R^2$",
      [[names[m], f"{D[m]['test_mse']['mean']:.0f} ({D[m]['test_mse']['sd']:.0f})",
        f"{D[m]['test_rmse']['mean']:.2f}", f"${D[m]['test_r2']['mean']:.3f}$"]
       for m in ("ols", "gd", "nlms_tuned", "mean", "nlms_mu1")])
table("mnist.tex", "lrr", "Method & Runs & Test accuracy, \\% (SD)",
      [[names[m], str(M[m]["runs"]), f"{100 * M[m]['test_accuracy']['mean']:.2f}"
        + (f" ({100 * M[m]['test_accuracy']['sd']:.2f})" if M[m]["runs"] > 1 else "")]
       for m in ("logistic", "ols", "nlms_tuned", "nlms_mu1")])


def interval(r, scale=1.0, digits=0):
    return (f"${scale * r['mean_difference']:.{digits}f}$",
            f"$[{scale * r['ci_low']:.{digits}f},\\,{scale * r['ci_high']:.{digits}f}]$")


def verdict(r):
    return {True: "supported", False: "not supported"}[r["supported"]]


d, m = A["diabetes"], A["mnist"]
h2 = d["planned_tests"]["H2_nlms_mu1_minus_ols"]
h3 = d["planned_tests"]["H3_nlms_mu1_minus_nlms_tuned"]
est = d["estimate_only"]["nlms_tuned_minus_ols"]
table("tests_diabetes.tex", "lrrrl",
      "Difference in test MSE & Estimate & 95\\% CI & Holm $p$ & Outcome",
      [["H2: full step $-$ OLS", *interval(h2), f"{h2['p_holm']:.3f}", verdict(h2)],
       ["H3: full step $-$ tuned", *interval(h3), f"{h3['p_holm']:.3f}", verdict(h3)],
       ["Tuned $-$ OLS", *interval(est), "--", "estimate only"]])
pc, eo = m["planned_comparisons"], m["estimate_only"]
table("tests_mnist.tex", "lrrl",
      "Accuracy difference (points) & Estimate & Interval & Outcome",
      [[label, *interval(pc[k], 100, 2), verdict(pc[k])] for label, k in (
          ("H4a: full step $-$ tuned (98.33\\%)", "nlms_mu1_minus_nlms_tuned"),
          ("H4b: full step $-$ logistic (98.33\\%)", "nlms_mu1_minus_logistic"),
          ("H4b: tuned $-$ logistic (98.33\\%)", "nlms_tuned_minus_logistic"))]
      + [[label, *interval(eo[k], 100, 2), "estimate only"] for label, k in (
          ("Full step $-$ OLS (95\\%)", "nlms_mu1_minus_ols"),
          ("Tuned $-$ OLS (95\\%)", "nlms_tuned_minus_ols"))])

tuned_mu = [float(r["mu"]) for r in rows
            if r["dataset"] == "diabetes" and r["method"] == "nlms_tuned"]
val = m["validation_accuracy"]
P = D["proportional"]
macros = {
    "dOls": f"{D['ols']['test_mse']['mean']:.0f}",
    "dFull": f"{D['nlms_mu1']['test_mse']['mean']:.0f}",
    "dMean": f"{D['mean']['test_mse']['mean']:.0f}",
    "dTuned": f"{D['nlms_tuned']['test_mse']['mean']:.0f}",
    "dRatio": f"{D['nlms_mu1']['test_mse']['mean'] / D['ols']['test_mse']['mean']:.2f}",
    "dWorse": str(sum(
        float(a["test_mse"]) > float(b["test_mse"]) for a, b in zip(
            *[[r for r in rows if r["dataset"] == "diabetes" and r["method"] == n]
              for n in ("nlms_mu1", "mean")]))),
    "dCvGap": f"{100 * max(abs(v['0.005'] / v['0.01'] - 1) for v in d['cv_scores'].values()):.1f}",
    "dPropRmse": f"{P['test_rmse']['median']:.0f}",
    "dMeanRmse": f"{D['mean']['test_rmse']['median']:.0f}",
    "dEdge": str(sum(v == 0.005 for v in tuned_mu)),
    "mFull": f"{100 * M['nlms_mu1']['test_accuracy']['mean']:.1f}",
    "mTuned": f"{100 * M['nlms_tuned']['test_accuracy']['mean']:.1f}",
    "mOls": f"{100 * M['ols']['test_accuracy']['mean']:.1f}",
    "mLog": f"{100 * M['logistic']['test_accuracy']['mean']:.1f}",
    "mMu": f"{m['selected']['mu']:g}", "mC": f"{m['selected']['C']:g}",
    "mValTen": f"{100 * val['0.01']:.2f}", "mValFive": f"{100 * val['0.005']:.2f}",
}
(here / "generated/numbers.tex").write_text(
    "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items()))


def series(dataset, method, column):
    pts = [(int(c["step"]), float(c[column])) for c in curves
           if c["dataset"] == dataset and c["method"] == method]
    steps = sorted({s for s, _ in pts})
    v = np.array([[y for s, y in pts if s == t] for t in steps])
    return steps, np.median(v, 1), v.min(1), v.max(1)


fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
for ax, ds, col, ylab in ((axes[0], "diabetes", "train_mse", "training MSE"),
                          (axes[1], "mnist", "train_accuracy", "training accuracy")):
    for method, label, style in (("nlms_mu1", "full step", "-"),
                                 ("nlms_tuned", "tuned", "--")):
        x, mid, low, high = series(ds, method, col)
        line, = ax.plot(x, mid, style, label=label)
        ax.fill_between(x, low, high, alpha=0.2, color=line.get_color())
    ax.set(xlabel="epoch", ylabel=ylab, title={"diabetes": "Diabetes", "mnist": "MNIST"}[ds])
    ax.legend(fontsize=7)
axes[0].set_yscale("log")
fig.tight_layout()
fig.savefig(here / "figures/convergence.pdf", metadata={"CreationDate": None})
