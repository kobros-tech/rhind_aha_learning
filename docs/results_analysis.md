# Results analysis (M5)

## Source
GitHub Actions run of commit `3b6fd345e47f8af4b4710ca0c71042988727ef00`, clean tree, Python 3.12.16, NumPy 2.5.4, SciPy 1.18.1, scikit-learn 1.9.1, one BLAS thread. Artifact `rhind-experiment-results.zip`, SHA-256 `d0103ba1a64565eaf2378216127bccc717f2b6c719cf0411d788719919c9d7cf`. It passes `scripts/verify_results.py`; no run failed. A second run is compared below. The artifacts expire from GitHub after 90 days and should be archived.

## Reproducibility across two runs
| | Run 1 | Run 2 |
|---|---|---|
| Commit | `3b6fd34` | `d2be966` |
| CPU | AMD EPYC 9V74 | Intel Xeon 6975P-C |
| Artifact SHA-256 | `d0103ba1…19c9d7cf` | `c14c765a…606155a3b` |

The commits differ only in the README, one document, the verifier and its tests. Experiment code, configurations and the lock file are identical.

- **Agreed:** every Diabetes result; all OLS and NLMS test predictions on MNIST (MNIST NLMS training MSE differs by at most about 4×10⁻¹⁶, relative).
- **Differed:** logistic regression. 15 of 10,000 test predictions; same test accuracy (92.62%); 248 against 258 final iterations; validation accuracy at C=1 92.14% against 92.12%; interval bounds involving it moved in the fourth decimal of the accuracy fraction. No planned decision changed.
- `verify_results.py --compare` therefore reports **FAILED**, for these differences and for the commit ID. The tolerance was not loosened.
- **Not a strict reproduction.** The runs differ in commit as well as processor. A second run of `3b6fd34` is still needed.
- **Cause not investigated.** Floating-point differences between processor types affecting L-BFGS is a plausible hypothesis, not a finding.

## Diabetes (10 splits of 353/89)
| Method | Test MSE, mean (SD) | Test R², mean |
|---|---:|---:|
| OLS | 2992 (310) | 0.498 |
| Gradient descent | 2992 (310) | 0.498 |
| Tuned NLMS | 3074 (308) | 0.485 |
| Training mean | 6138 (698) | −0.016 |
| Full-step NLMS (μ=1) | 6164 (1630) | −0.038 |
| Proportional control | median 73,280 (mean 3.3×10⁷) | median −12.7 |

| Comparison (MSE difference) | Estimate | 95% interval | Holm p | Decision |
|---|---:|---:|---:|---|
| H2: full step − OLS | 3172 | [1101, 5242] | 0.014 | supported |
| H3: full step − tuned | 3090 | [1051, 5128] | 0.014 | supported |
| Tuned − OLS | 82 | [−44, 207] | — | estimate only; inconclusive |

## MNIST (fixed split)
| Method | Test accuracy |
|---|---:|
| Logistic regression (C=1) | 92.62% |
| OLS | 86.03% |
| Tuned NLMS (μ=0.005), 10 seeds | 85.85% (SD 0.15) |
| Full-step NLMS, 10 seeds | 67.83% (SD 3.64) |

| Comparison (percentage points) | Estimate | Interval | Decision |
|---|---:|---:|---|
| H4a: full step − tuned | −18.02 | 98.33%: [−18.64, −17.39] | supported |
| H4b: full step − logistic | −24.79 | 98.33%: [−25.50, −24.10] | supported |
| H4b: tuned − logistic | −6.77 | 98.33%: [−7.49, −6.08] | supported |
| Full step − OLS | −18.20 | 95%: [−18.72, −17.68] | estimate only |
| Tuned − OLS | −0.18 | 95%: [−0.55, 0.17] | estimate only; inconclusive |

## What worked and what failed
- **The full step performed poorly.** On Diabetes its mean error was about twice that of OLS and no better than predicting the training mean. On MNIST its training accuracy showed no clear improvement over 10 epochs and varied widely between sample orders (`convergence.png`).
- **Relaxation removed most of that gap.** Tuned NLMS came close to OLS on both datasets. This is not evidence of equivalence.
- **Proportional scaling failed, as the theory predicts.** Its median training MSE did not improve with more epochs (46,000 after 1, 75,000 after 50; a descriptive observation). This control illustrates the proven property; it is not a discovery.

## Runtime (median fit seconds; implementation timings only)
| | OLS | GD | Logistic | NLMS |
|---|---:|---:|---:|---:|
| Diabetes | 0.0001 | 0.049 | — | 0.055 |
| MNIST | 3.0 | — | 29.2 | 6.8 |

Tuning is extra: about 1.8 s per Diabetes split, and about 45 s (NLMS) and 43 s (logistic) on MNIST. No computational advantage for NLMS over OLS is shown here.

## Limitations
- **Grid boundaries.** μ=0.005, the smallest value, was chosen on MNIST and in 7 of 10 Diabetes splits; C=1, the largest, for logistic regression. Validation accuracy was nearly flat at the edge (μ: 85.42% at 0.01, 85.44% at 0.005; C: 92.10% at 0.1, 92.12% at 1), which does not show these values are optimal. Any wider grid is **exploratory** and must not replace these results.
- **Diabetes inference is approximate** (protocol §7): ten overlapping splits of 442 rows.
- **MNIST intervals** reflect which test images were drawn, for this training set only. Seed spread reflects sample order only.
- **Logistic regression's lead is unexplained.** Loss, optimizer, penalty and intercept treatment all differ. That OLS, with the same squared loss, scores close to NLMS is consistent with the loss mattering, but does not isolate it.
- **OLS and NLMS do not share a target** (protocol §3): the small-step limit is a norm-weighted least squares, under conditions these runs do not meet.
- Two datasets, linear models only.

## Contribution
These results support a limited statement: in a normalised linear update, false position can be read as setting the step length along a direction chosen on other grounds, and on these two datasets taking the full step was much worse than taking a relaxed one. The update is Kaczmarz / NLMS, which is long established. Nothing here shows a new algorithm, an advantage over established methods, or a historical link between the papyrus and those methods.

## Open before submission
1. Same-commit comparison: a second run of `3b6fd34`.
2. Archive both artifacts (for example, Zenodo).
3. Historical sources not read directly (Peet; Imhausen).
4. Venue choice and its author and AI-use rules (`venue_assessment.md`).
5. Author name in the manuscript, `LICENSE` and `CITATION.cff`.
