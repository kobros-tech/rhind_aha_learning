# Experimental protocol (M2, final)

Fixed on 2026-12-22, before any test-set metric was computed. Later changes must be listed here with their reason.

## 1. Algorithms
z = [x, 1]; residual r = y − θᵀz.

| ID | Name in results | Rule | What it is |
|---|---|---|---|
| A | (tests only) | x ← x₀·y/f(x₀) | Original scalar procedure |
| B | `proportional` | θ ← θ·y/(θᵀz) | Negative control (Diabetes) |
| C1 | `nlms_mu1` | θ ← θ + r z/‖z‖² | Modern direction d=z, full step: Kaczmarz = NLMS(μ=1) |
| Cμ | `nlms_tuned` | θ ← θ + μ r z/‖z‖² | Relaxed NLMS |

False position sets the step length along a chosen direction; choosing d=z is a modern decision. Kaczmarz and NLMS did **not** historically derive from the Egyptian method.

C starts at θ=0. B starts at θ₀ ~ N(0, I) from the run's seed; a prediction below 1e-12 in size, or non-finite, records the run as failed. Each epoch uses a new seeded permutation. No early stopping.

## 2. Data
**Diabetes:** `load_diabetes(scaled=False)`, SHA-256 pinned. 442 rows, 80/20 split (353/89) per seed. Features standardised with training mean and SD; constant 1 appended; targets unscaled.

**MNIST:** standard 60,000/10,000 split; four IDX files with pinned SHA-256; pixels/255; constant 1 appended; one-hot targets; class = argmax of ten scores.

## 3. Baselines
| Dataset | Method | Details |
|---|---|---|
| Diabetes | OLS | minimum-norm `lstsq` |
| Diabetes | gradient descent | on MSE/2, step 1/λ_max, 20,000 iterations from zero |
| Diabetes | training mean | floor |
| MNIST | **OLS (primary squared-loss baseline)** | minimum-norm `lstsq` on one-hot targets, no regularisation |
| MNIST | logistic regression | scikit-learn L-BFGS, at most 1,000 iterations; C ∈ {0.01, 0.1, 1} |

**Caveat on OLS versus NLMS.** As μ→0, cyclic NLMS tends to least squares with each sample weighted by 1/‖z‖², not to OLS (see the test of that name). Removing ridge removes one confound, not this one.

## 4. Seeds, epochs, hyperparameters
Seeds 0–9. Epochs: Diabetes 50, MNIST 10. μ ∈ {1, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005}.
- Diabetes: 5-fold CV inside each training split, scaler refitted per fold, lowest mean MSE.
- MNIST: one 50,000/10,000 split of the training set (seed 12345), order seed 100, highest validation accuracy; refit on all 60,000.
- Ties go to the first value in the grid. A choice at the grid edge is reported as such. If μ=1 is chosen, C1 and Cμ coincide and this is reported.

## 5. Metrics
Primary: Diabetes test MSE; MNIST test accuracy. Secondary: RMSE, R², classification error, training loss per epoch, runtime. Gradient descent history is per iteration.

## 6. Hypotheses
- **H2** (Diabetes): C1 has higher test MSE than OLS.
- **H3** (Diabetes): Cμ has lower test MSE than C1.
- **H4** (MNIST): accuracy of C1 < Cμ, and both < logistic regression.

(The former H1 is a theorem and is now a unit test.) No direction is predicted for NLMS against OLS on MNIST. B is described only: median, range, failures.

## 7. Statistics
Every method reports n, mean, SD, median, minimum, maximum.

**Diabetes.** Paired per-split differences; Nadeau–Bengio corrected resampled t (variance factor 1/10 + 89/353), 95% intervals; Holm adjustment over H2 and H3. Cμ − OLS is an estimate with its interval only.

**No equivalence claim is made**, whatever the intervals look like. A non-significant difference is reported as inconclusive.

Ten splits set the precision: test sets overlap, so more splits help slowly. By the formula, 30 would make intervals about 19% narrower at equal observed variance. Seeds will not be added after results are seen.

**MNIST.** For each test image, correctness is averaged over seeds; paired differences are bootstrapped over images (10,000 resamples). The three H4 comparisons use 98.33% intervals (Bonferroni); comparisons with OLS use 95% and are descriptive. Seed SD reflects sample order only. The bootstrap reflects test-image sampling only, conditional on this training set.

## 8. Runtime
Wall-clock `perf_counter`, one BLAS thread. `fit_seconds` excludes loading, evaluation and tuning; `tune_seconds` is separate. Per-sample Python loops against compiled solvers compare implementations, not algorithms.

Benchmark (1 CPU, Intel Xeon, NumPy 2.5.4, scikit-learn 1.9.1): NLMS epoch on 60,000 images 0.77–0.79 s (three epochs); training-set scoring 0.09 s; OLS 3.3 s; logistic regression at C=1 41.7 s (248 iterations). **Estimate** for the whole experiment, both datasets: about 10 minutes on this machine.

## 9. Artifact
`results/`: `seed_results.csv`, `metrics.csv` (per epoch), `summary.json`, `statistical_analysis.json` (including tuning scores), `experiment_config.json`, `environment.json` (versions, CPU, commit, data checksums), `splits.json`, `mnist_predictions.npz`, `manifest.json` (file hashes), and `figures/` (added in M4).

## 10. Changes from the M1 draft
H1 moved to tests; ridge replaced by OLS; equivalence criterion removed; McNemar's test dropped in favour of one bootstrap over seed-averaged correctness; gradient descent fixed at 20,000 iterations (50 would have been an unfairly weak baseline); weighted-least-squares caveat added.
