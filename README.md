# rhind-aha-learning

**False Position Fixes the Step, Not the Direction: A Mathematical Connection Between the Rhind Papyrus, Kaczmarz, and NLMS**

The Egyptian procedure rescales a guess to solve a direct proportion. Applied along a chosen correction direction, the same arithmetic gives the step length of Kaczmarz / normalised LMS. Choosing the direction is a modern addition. This project claims **no new algorithm**, and neither Kaczmarz nor NLMS historically derived from the Egyptian method.

## Status
**M2 (experimental protocol) is frozen. M3 (implementation and tests) is submitted for review.**

M4 (full experiments, GitHub Actions, figures, output verification) has not started. **There are no results.**

## Use
Do not run the full experiment before M3 is accepted. Results go to an empty directory.

```bash
pip install -e ".[dev]"
pytest                                                        # no MNIST download needed
python scripts/run_experiments.py --smoke --out results/smoke configs/*.json   # synthetic data
python scripts/benchmark_mnist.py data                        # timing only
python scripts/run_experiments.py --out results/full configs/*.json   # full experiment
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
