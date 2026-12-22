# rhind-aha-learning

**False Position Fixes the Step, Not the Direction: A Mathematical Connection Between the Rhind Papyrus, Kaczmarz, and NLMS**

The Egyptian procedure rescales a guess to solve a direct proportion. Applied along a chosen correction direction, the same arithmetic gives the step length of Kaczmarz / normalised LMS. Choosing the direction is a modern addition. This project claims **no new algorithm**, and neither Kaczmarz nor NLMS historically derived from the Egyptian method.

## Status
**M2 (experimental specification) is under review and not yet frozen.**

The repository also contains preliminary code, tests and configurations for M3, committed before this review. They have **not been reviewed**, and M3 is not claimed complete. M4 (experiments, GitHub Actions, figures, output verification) has not started. **There are no results.**

## Use (preliminary M3 code)
Do not run the full experiment before M2 is frozen and M3 is reviewed.

```bash
pip install -e ".[dev]"
pytest                                                        # no MNIST download needed
python scripts/run_experiments.py --smoke --out results/smoke configs/*.json   # synthetic data
python scripts/benchmark_mnist.py data                        # timing only
python scripts/run_experiments.py --out results configs/*.json   # full experiment
```
MNIST is downloaded from the `fgnt/mnist` GitHub mirror on first use and checked against pinned SHA-256 values.

## Layout
`src/rhind_aha/` code · `tests/` · `configs/` · `scripts/` · `docs/` (history, mathematics, related work, protocol)

## Publication
First intended venue: *Mathematics of Data, Learning, and Intelligence* (https://mdlijournal.org/).
- **Author guidelines are not confirmed**: no template, length limit or AI-use policy was found. Check them before writing the paper.
- **Novelty risk:** the algorithms and their theory are established. The contribution is expository plus a small reproducible study, and rejection on that ground is a real possibility.

## Known limits
Historical sources are only partly verified (see `docs/historical_background.md`). Ten overlapping splits of 442 rows give limited precision. One MNIST training set; linear models only.
