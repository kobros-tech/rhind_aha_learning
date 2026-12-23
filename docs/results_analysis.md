# Results analysis (M5)

## Source
The primary run is GitHub Actions `experiments` run 51323423847 of commit `6e7664449abf9c18f8c7a8240ceed9c98d4ef57f`: clean tree, Python 3.12.16, NumPy 2.5.4, SciPy 1.18.1, scikit-learn 1.9.1, AMD EPYC 9V74. Archive SHA-256 `82f966fe3b83ed73b70051f2df25dfde929c632bd8fee3c0d281be1d16d571bb`. The artifact expires after 90 days and should be archived.

One run is not independent evidence of reproducibility. Earlier runs on other hardware showed small differences in logistic-regression predictions.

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
- **The full step performed poorly.** On Diabetes its mean error was about twice that of OLS. Its mean was about that of predicting the training mean, though it was worse than that predictor in only 4 of 10 splits. On MNIST its training accuracy showed no clear improvement over 10 epochs and varied widely between sample orders (`convergence.png`).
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
1. Archive the primary run's artifact (for example, Zenodo).
2. Historical sources not read directly (Peet; Imhausen).
3. Venue choice and its author and AI-use rules (`venue_assessment.md`).
