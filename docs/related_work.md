# Related work and novelty assessment

## Comparison
| Method | Relation to this project |
|---|---|
| Simple false position | Algorithm A itself. |
| Double false position, regula falsi | Two guesses; exact for affine functions; regula falsi iterates for nonlinear roots. Later methods. |
| OLS | Minimises squared error over all data at once. Baseline, not equivalent. |
| Gradient descent / SGD | Step length is a chosen rate times the gradient. For one sample and loss ½r², SGD with rate μ/‖z‖² is identical to NLMS. |
| μ-LMS (Widrow–Hoff LMS, **unnormalised**) | θ + 2μ_w r z: a constant coefficient, so the correction scales with ‖z‖² (Widrow & Lehr, 1990, p. 1429, eq. 33; μ_w is their μ, not ours). Not the same as C. |
| α-LMS (Widrow–Hoff delta rule, **normalised**) | θ + α r z/‖z‖² (same source, p. 1424, eq. 10). Same form as relaxed NLMS with α=μ; C is α=1. |
| NLMS (Nagumo & Noda, 1967) | With μ=1 and no regulariser ε, **identical** to C with d=z. |
| Kaczmarz (1937); ART (Gordon, Bender & Herman, 1970) | **Identical** to C with d=z. |
| Passive–Aggressive regression (Crammer et al., 2006) | With insensitivity ε=0 and no cap on the step: identical. |
| Perceptron | Mistake-driven, fixed step along ±z, on signs. A relative (relaxation methods for inequalities), not the same rule. |
| Coordinate descent | One-variable exact solves; see foundations §3. |
| Proportionate NLMS (Duttweiler, 2000) | Distributes corrections according to current weight sizes; same motivation as "proportional" updating, still additive. |

## Multiplicative relatives of Algorithm B
These are the established ways to make *ratio* corrections work in many dimensions:

- **Iterative proportional fitting** (Deming & Stephan, 1940): rescales table entries to match totals.
- **MART** (Gordon et al., 1970): θ_j ← θ_j (y/θᵀz)^(μ z_j), for θ>0, z_j∈[0,1], y>0. With μ=1, one unknown and z=1 it is exactly Algorithm A; with μ=1 and 0/1 features one step fits the sample exactly.
- **EM / Richardson–Lucy** and **Lee–Seung (2001)** non-negative updates: parameters multiplied by a ratio of target-based to prediction-based quantities.
- **Exponentiated gradient, EG±** (Kivinen & Warmuth, 1997): multiplicative online regression, including signed weights.

MART changes direction because each coordinate gets its own exponent. That exponent is a modern addition, and positivity restrictions come with it. Anyone claiming a "multidimensional Egyptian proportional rule" must deal with this literature.

## The four questions, per candidate
| Candidate | Already known? | Equivalent to | Useful alternative reading? | Measurable advantage plausible? |
|---|---|---|---|---|
| B, scale the whole vector | Elementary | One-parameter rescaling | As a counterexample | No |
| C, d=z, μ=1 | Yes | Kaczmarz, NLMS(1), PA(ε=0) | Yes, pedagogically | Only the usual Kaczmarz ones: O(d) memory and work per sample, no step size. No advantage *over those methods*, being them |
| C relaxed | Yes | NLMS / relaxed Kaczmarz | Weaker: μ<1 gives up exactness | Same |
| C, d=e_j | Yes | Coordinate solve | Minor | No |
| MART-type | Yes | MART | Closest in spirit to ratios | Only for non-negative problems |

## Novelty assessment
- **Algorithmic novelty: none.**
- **Theoretical novelty: none expected.** B3 is elementary; the convergence results are classical.
- **Possible contribution: expository.** "False position sets the step, geometry sets the direction" is a clear way to teach normalised updates, supported by a counterexample and a small replication.

My search was short and targeted, not systematic. It surfaced no prior paper linking the RMP to Kaczmarz/NLMS; that is weak evidence. Before M6, search zbMATH, MathSciNet, *Historia Mathematica* and the mathematics-education literature.

## Educational references
- MIT 6.036 (Spring 2017), lectures 2–5: perceptron; margin, loss and regularisation; SGD and generalisation; linear regression. Only the schedule (marked draft) was checked. https://courses.csail.mit.edu/6.036/spring_2017/lectures.html
- MIT 6.867 (Fall 2006, Jaakkola), lectures 1–2 (perceptron, convergence), 4 (regularisation, logistic regression), 5 (linear regression), 9 (model selection), 14 (margin, generalisation). Titles checked; read the notes before citing. https://ocw.mit.edu/courses/6-867-machine-learning-fall-2006/pages/lecture-notes

## Primary references
"Checked" means the bibliographic details were matched against an online record or a citing paper on 2026-12-22; it does not mean the work was read.

1. Kaczmarz, S. (1937). *Bull. Int. Acad. Polon. Sci. Lett.* A35, 355–357. Checked (some lists give 335–357; original not seen).
2. Widrow, B. & Hoff, M. (1960). *IRE WESCON Conv. Rec.*, 96–104. Checked.
3. Nagumo, J. & Noda, A. (1967). *IEEE Trans. Autom. Control* 12, 282–287. Checked.
4. Gordon, R., Bender, R. & Herman, G. (1970). *J. Theor. Biol.* 29, 471–481. Checked.
5. Crammer, K., Dekel, O., Keshet, J., Shalev-Shwartz, S. & Singer, Y. (2006). *JMLR* 7, 551–585. Checked.
6. Strohmer, T. & Vershynin, R. (2009). *J. Fourier Anal. Appl.* 15, 262–278. Checked.
7. Needell, D. (2010). *BIT Numer. Math.* 50, 395–403. Checked.
8. Deming, W. E. & Stephan, F. F. (1940). *Ann. Math. Stat.* 11, 427–444. Checked.
9. Lee, D. D. & Seung, H. S. (2001). *NIPS* 13, 556–562. Checked.
10. Kivinen, J. & Warmuth, M. K. (1997). *Inf. Comput.* 132, 1–63. Checked.
11. Duttweiler, D. L. (2000). *IEEE Trans. Speech Audio Process.* 8, 508–518. Checked.
12. Nadeau, C. & Bengio, Y. (2003). Inference for the generalization error. *Machine Learning* 52, 239–281. Checked against the article text; relevant sections read.
13. Efron, B., Hastie, T., Johnstone, I. & Tibshirani, R. (2004). *Ann. Stat.* 32, 407–499 (source of the Diabetes data). Checked.
14. Widrow, B. & Lehr, M. A. (1990). 30 years of adaptive neural networks: perceptron, Madaline, and backpropagation. *Proc. IEEE* 78(9), 1415–1442. Relevant pages read (1424, 1429–1430). https://isl.stanford.edu/~widrow/papers/j199030years.pdf
15. Censor, Y., Eggermont, P. P. B. & Gordon, D. (1983). Strong underrelaxation in Kaczmarz's method for inconsistent systems. *Numer. Math.* 41, 83–92. Checked; original not read.
16. Censor, Y. & Zaknoon, M. (2018). Algorithms and convergence results of projection methods for inconsistent feasibility problems: a review. Preprint; §2.3 read. https://optimization-online.org/wp-content/uploads/2018/02/6481.pdf
