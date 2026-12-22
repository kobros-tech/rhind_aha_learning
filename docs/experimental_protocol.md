# Experimental protocol (M2, frozen)

Drafted 2026-12-22, before any test-set metric was computed during drafting; revised in review (§11). The repository holds no results. It takes effect when M2 is frozen; later changes must be listed here with their reason.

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
| MNIST | logistic regression | multinomial, scikit-learn L-BFGS, at most 1,000 iterations; C ∈ {0.01, 0.1, 1}; 784 pixel features with built-in intercept (below) |

**Constant feature and intercept.** NLMS and OLS use the 785-column matrix with the constant 1 appended. Logistic regression receives the **784 pixel features only** (pixels/255) with `fit_intercept=True`, both during selection of C and in the final fit. The augmented matrix is never passed to it, so there is no duplicate intercept. With L-BFGS the built-in intercept is not penalised; the pixel weights are (L2, strength set by C).

**Caveat on OLS versus NLMS.** With a fixed cyclic order, run to convergence and then letting μ→0, NLMS approaches least squares with each sample weighted by 1/‖z‖², not OLS (foundations §5, with conditions). These experiments reshuffle every epoch, use μ≥0.005 and stop after a fixed number of epochs, so that result does not describe them. It is only a reason not to expect Cμ to reach OLS. Removing ridge removes one confound, not this one.

## 4. Seeds, epochs, hyperparameters
Seeds 0–9. Epochs: Diabetes 50, MNIST 10. μ ∈ {1, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005}.
**Diabetes selection (inner 5-fold CV, repeated for each outer seed s).**
- **Shuffle:** the 353 training positions are permuted once with `numpy.random.default_rng(s).permutation(353)` and cut with `numpy.array_split` into five folds (sizes 71, 71, 71, 70, 70). No stratification; scikit-learn's `KFold` and `random_state` are not used.
- **Same folds for every μ:** the folds are built before the loop over the grid and reused unchanged for all eight values.
- **Fitting:** for each fold, the other four are concatenated in fold order. Means and SDs come from those rows only, then the constant 1 is appended. θ starts at 0.
- **Sample order:** each fit creates a fresh `default_rng(s)` and draws one permutation per epoch from it, so for a given fold every μ sees the same sample order.
- **Score:** unweighted mean of the five validation MSEs; lowest wins; ties go to the earlier grid value.

The outer split, fold shuffle, sample order and B's initialisation each build their own generator from the same integer s. Random streams can differ between NumPy versions, so the version is recorded.

**MNIST selection.** The 60,000 training examples are split once into 50,000 for fitting and 10,000 for validation (seed 12345). Both methods use this same split. The 10,000 test images take no part.
- **NLMS μ:** for each μ in the grid, train one model from θ=0 on the 50,000 (10 epochs, order seed 100) and compute validation accuracy. Choose the highest; ties go to the earlier grid value. Call it μ*.
- **Logistic-regression C:** for each C in {0.01, 0.1, 1}, fit on the same 50,000 and compute validation accuracy. Choose the highest; ties go to the earlier value. Call it C*.
- **Retraining:** tuning models are discarded. Cμ (with μ*) and C1 are each trained from θ=0 on **all 60,000** for seeds 0–9. Logistic regression (with C*) is refitted once on **all 60,000**. OLS needs no selection and is fitted on all 60,000.

C is not rescaled after selection. scikit-learn's C multiplies the summed loss, so the same C penalises slightly less, relatively, on 60,000 examples than on 50,000.

A choice at the edge of a grid is reported as such. If μ=1 is chosen, C1 and Cμ coincide and this is reported.

## 5. Metrics
Primary: Diabetes test MSE; MNIST test accuracy. Secondary: RMSE, R², classification error, training loss per epoch, runtime. Gradient descent history is recorded at iterations 1–50 and then every 500th.

## 6. Hypotheses
- **H2** (Diabetes): C1 has higher test MSE than OLS.
- **H3** (Diabetes): choosing μ by inner CV, from a grid that includes 1, gives lower test MSE than fixing μ=1. Splits where CV chooses 1 contribute a zero difference and stay in the analysis. If every split chooses 1, H3 is not testable.
- **H4a** (MNIST): **if** μ*<1, C1 has lower test accuracy than Cμ. If μ*=1 the two are the same procedure and H4a is not tested.
- **H4b** (MNIST): C1 and Cμ each have lower test accuracy than logistic regression.

H2 and H3 use two-sided p-values and are supported only if the Holm-adjusted p<0.05 and the difference has the predicted sign. H4 comparisons are supported only if the interval lies wholly on the predicted side of zero. The former H1 is a mathematical property (foundations §2, B3); checking it in code belongs to M3. No direction is predicted for NLMS against OLS on MNIST. B is described only: median, range, failures.

## 7. Statistics
Every method reports n, mean, SD, median, minimum, maximum.

**Diabetes.** Paired per-split differences d_j, j=1…J, with J=10, n_train=353 and n_test=89. The Nadeau–Bengio corrected resampled t-test uses

  t = d̄ / √( (1/J + n_test/n_train) · s²_d ),  J−1 degrees of freedom,

where d̄ and s²_d are the mean and sample variance of the d_j. The factor is 1/10 + 89/353 ≈ 0.352. We report 95% intervals and apply Holm adjustment over H2 and H3. Cμ − OLS is an estimate with its interval only.

*Where the factor comes from (Nadeau & Bengio, 2003, pp. 248, 254).* If the correlation ρ between two split estimates were known, the factor 1/J + ρ/(1−ρ) applied to s²_d would give an unbiased variance estimate of d̄. Since ρ is unknown, the authors substitute the surrogate ρ₀ = n_test/(n_train+n_test). This makes ρ₀/(1−ρ₀) = n_test/n_train. Two different numbers are involved: ρ₀ = 89/442 ≈ 0.201 is the **assumed correlation**, and 89/353 ≈ 0.252 is the **term it contributes to the variance factor**. The test fraction is not itself added to 1/J.

*What it addresses.* The expected difference in test error between two **learning procedures** (including inner CV), averaged over training sets of this size drawn from the population the data represent (pp. 240–242). It is not a statement about any one fitted model.

*Limitations.*
- ρ₀ is derived as if the loss did not depend on which examples were used for training, only on how many. The authors call this surrogate very naive (pp. 248, 254).
- Inference is liberal if the true correlation exceeds ρ₀ and conservative if it is below (p. 254). There is no general unbiased estimator of this variance (pp. 246–247).
- Coverage and p-values are therefore approximate, not guaranteed; Holm adjustment inherits this. The t reference also relies on roughly normal split estimates.
- Their simulations did not study NLMS or these data.
- All splits reuse the same 442 rows, assumed independent draws; more splits add no new patients.
- The authors advise at least 10 splits and suggest about 15 (p. 270). This protocol keeps 10.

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

## 11. Changes in M2 review
Made before the repository held any results: the MNIST selection and retraining steps were spelled out (§4); H3 and H4 no longer require a strict improvement that the grid can rule out (§6); the meaning and limits of the corrected t-test were stated (§7); the gradient-descent recording schedule was corrected (§5); references to unit tests were removed. No algorithm, dataset, grid, seed, epoch count or baseline changed.

Final targeted corrections, also before any results: the variance factor of the corrected t-test was separated from its surrogate correlation (§7); the logistic-regression intercept (§3) and the Diabetes inner CV (§4) were specified; the small-μ caveat was qualified (§3). These describe the intended procedure more exactly and change no algorithm, dataset, grid or hypothesis.

**Addendum, 2026-12-22 (failure rules accepted with M3, before any full run).**
- Non-finite parameters, training loss, predictions or metrics record a run as failed.
- A CV or validation candidate that is not finite cannot be selected.
- A planned comparison needing a failed seed is not computed; the analysis is marked incomplete. The Holm family stays at two, a missing test counting as p=1.
- A method with a failed seed gets no summary statistics, except B, which is described over its successful runs with the failures counted.
- A logistic candidate that reaches the iteration limit remains eligible; its status is recorded.

B's training loss per epoch (§5) was added to the outputs in M4.
