# Mathematical foundations

*False Position Fixes the Step, Not the Direction: A Mathematical Connection Between the Rhind Papyrus, Kaczmarz, and NLMS.* The connection is mathematical; neither Kaczmarz nor NLMS historically derived from the Egyptian method.

Notation: z = [x, 1] ∈ ℝ^(d+1), θ = [w, b], ŷ = θᵀz, residual r = y − ŷ.

## 1. Scalar algorithm (Algorithm A)
```
input : f, target y, guess x0 ≠ 0
y0 ← f(x0)          (require y0 ≠ 0)
x1 ← x0 · (y / y0)
```
**Exactness.** If f(x)=ax with a≠0, then x₁ = x₀·y/(a x₀) = y/a.

**Worked example.** x₀=7, y₀=8, x₁=7·19/8=133/8=16.625. Check: 16.625 + 16.625/7 = 16.625 + 2.375 = 19.

**Affine case** f(x)=ax+c. Direct computation gives

  f(x₁) − y = c (y₀ − y) / y₀.

So the result is exact iff c=0 or the guess was already correct. Remedies: (i) subtract the known c and apply the rule to ax = y−c; (ii) double false position with guesses u, v and residuals r_u=f(u)−y, r_v: x = (u r_v − v r_u)/(r_v − r_u). Remedy (ii) is **not** an RMP method.

**Which functions work.** Exactness for every admissible guess and target requires f(kx)=k f(x), which in one variable means f(x)=ax. (If f(kx)=kᵖf(x), one needs the p-th root of the ratio.)

## 2. Proportional correction of a vector (Algorithm B)
  θ' = θ · (y / θᵀz),  requiring θᵀz ≠ 0.

**B1, one sample is fitted exactly.** θ'ᵀz = y. Augmentation makes the affine model homogeneous *in θ*, so the bias causes no difficulty here.

**B2, direction is frozen.** θ' is a scalar multiple of θ.

**B3, no memory.** Suppose all y_t ≠ 0 and θ₀ᵀz_t ≠ 0. After samples 1…T in order,

  θ_T = θ₀ · y_T / (θ₀ᵀz_T).

*Proof.* Assume θ_(t−1)=cθ₀ with c≠0. Then θ_t = cθ₀ · y_t/(c θ₀ᵀz_t), and c cancels. ∎

Every earlier sample is erased, and more epochs change nothing. A relaxed version θ'=θ(1+μr/ŷ) still moves only the scalar c, so the model class stays one-dimensional.

**Failure modes.** θ₀=0: undefined. ŷ≈0: unbounded step. ŷ of the wrong sign: all weights flip. y=0: θ becomes 0 and stays there (fatal for one-hot targets).

## 3. Why one observation is not enough
One sample constrains θ only to the hyperplane {θ : θᵀz=y}, of dimension d. B picks the point on the ray through θ₀. The nearest point to θ₀ is θ₀ + r z/‖z‖². For r≠0 the two coincide only if z is parallel to θ₀.

**Coordinate by coordinate.** Scaling only θ_j by y/ŷ leaves a new residual r(1 − θ_j z_j/ŷ): not exact, and it grows if θ_j z_j/ŷ < 0. The prediction is *affine* in θ_j. The exact one-coordinate solution is θ_j + r/z_j, obtained by rule (i) or (ii) of §1. Swept over a dataset in the least-squares sense this is coordinate descent.

## 4. Minimum extension: false position on the correction (Algorithm C)
Choose a direction d with dᵀz≠0 and treat the **amount of correction** α as the unknown:

  (θ+αd)ᵀz − ŷ = (dᵀz) α.

This is a direct proportion in α, so Algorithm A applies with no change. Guess α₀, observe the change Δ₀=α₀ dᵀz, and rescale: α = α₀ · r/Δ₀.

  θ' = θ + (r / dᵀz) d.

**False position determines the step length. It does not determine d.** Choosing d is the modern addition.

| Direction d | Resulting update | Known as |
|---|---|---|
| θ | θ·y/ŷ | Algorithm B |
| z | θ + r z/‖z‖² | Kaczmarz; NLMS with μ=1 |
| e_j | θ_j + r/z_j | single coordinate solve |
| Gz, G ≻ 0 diagonal | θ + r Gz/(zᵀGz) | projection in the G⁻¹ metric (cf. proportionate NLMS) |

We propose d=z. It gives the smallest Euclidean change that fits the sample. That criterion is Euclidean geometry and optimization, not Egyptian mathematics.

**Relaxation** (a second modern addition): θ' = θ + μ r z/‖z‖². The residual on the same sample becomes (1−μ)r.

## 5. Many observations
- **Consistent system.** Cyclic sweeps with μ=1 converge to the solution nearest θ₀ (Kaczmarz, 1937). If rows are drawn with probability proportional to ‖z_i‖², each step multiplies the expected squared error to that solution by at most 1 − σ²_min/‖Z‖²_F, where σ_min is the smallest nonzero singular value (Strohmer & Vershynin, 2009, for full column rank). Our experiments use random permutations, so this rate does not apply to them directly.
- **Small steps.** As μ→0, cyclic NLMS tends to the least-squares solution with samples weighted by 1/‖z‖², not to OLS.
- **Inconsistent (noisy) data.** No θ satisfies every update, so there is no common fixed point. After each step the latest sample is fitted exactly, noise included. The iterate keeps moving.
- **Noise level, idealised.** For isotropic standard Gaussian inputs, p=d+1 parameters and noise variance σ², the steady-state excess MSE is approximately σ² · μ/(2−μ) · p/(p−2). Simulation with p=11 gave 1.218σ², 0.407σ², 0.064σ² for μ=1, 0.5, 0.1 (approximation: 1.222, 0.407, 0.064). Real data violate these assumptions; use this only to form a hypothesis.
- **Correlated features.** For two equations whose normals meet at angle φ, the error shrinks by cos²φ per sweep: instant at 90°, 0.75 at 30°, 0.9975 at 0.05 rad. Uncentred features and a constant 1 make samples nearly parallel.
- **A batch cannot be solved by one ratio.** n equations in one α generally have no solution. A criterion such as least squares must be added. Exact line search along −∇L is double false position applied to the (affine) directional derivative: this is Cauchy's steepest descent.

## 6. Multiclass scores
Ten outputs ŷ=Θz with one-hot y. False position does not solve classification. It can only be applied to ten separate regressions: Θ' = Θ + μ (y−Θz) zᵀ/‖z‖², predicting argmax. The squared loss on one-hot targets, and the argmax, are further modern choices.

## 7. Verification
The derivations are checked in `tests/` (exact rationals for Problems 24–27 and the affine residual; memorylessness of B; C with d=z; the Kaczmarz limit; the cos²φ rate; the small-step limit). Tests support the proofs; they do not replace them. The noise-level simulation in §5 was a one-off synthetic check and is not part of the test suite.
