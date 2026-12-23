# rhind-aha-learning

**False Position Fixes the Step, Not the Direction: A Mathematical Connection Between the Rhind Papyrus, Kaczmarz, and NLMS**

The Egyptian procedure rescales a guess to solve a direct proportion. Applied along a chosen correction direction, the same arithmetic gives the step length of Kaczmarz / normalised LMS. Choosing the direction is a modern addition. This project claims **no new algorithm**, and neither Kaczmarz nor NLMS historically derived from the Egyptian method.

## Status
**M2–M4 are complete. M5 (analysis and paper draft) is under review.**

Results and their limits are in `docs/results_analysis.md`. They come from one run (commit `6e76644`), which is not independent evidence of reproducibility.

## Use
Results go to an empty directory.

```bash
pip install -e ".[dev]"
pytest                                                        # no MNIST download needed
python scripts/run_experiments.py --smoke --out results/smoke configs/*.json   # synthetic data
python scripts/benchmark_mnist.py data                        # timing only
python scripts/run_experiments.py --out results/full configs/*.json   # full experiment
```
MNIST is downloaded from the `fgnt/mnist` GitHub mirror on first use and checked against pinned SHA-256 values.

## Reproducing the experiments
CI (`.github/workflows/tests.yml`) runs the tests and a synthetic smoke run on every push and pull request.

The full experiment (`.github/workflows/experiments.yml`) runs on every push and pull request, and by hand: **Actions → experiments → Run workflow**. Each run produces one artifact, `rhind-experiment-results`, kept for 90 days. To do the same locally with Python 3.12, from a clean commit:

```bash
pip install -r requirements-lock.txt && pip install --no-deps -e .
python scripts/run_experiments.py --out results/full configs/diabetes.json configs/mnist.json
python scripts/summarize_results.py results/full
python scripts/verify_results.py results/full
```

To check reproducibility, download the artifacts of two runs of the same commit and compare them:
`python scripts/verify_results.py first/results --compare second/results`

## Manuscript
`paper/manuscript.tex`. Its tables, figure and result numbers in the main text are generated from an unzipped artifact:

```bash
python paper/make_assets.py path/to/results
cd paper && latexmk -pdf manuscript.tex
```
The run identifiers are written by hand. `.github/workflows/paper.yml` compiles the committed manuscript; it does not regenerate the numbers, which needs an artifact.

## Layout
`src/rhind_aha/` code · `tests/` · `configs/` · `scripts/` · `docs/` (history, mathematics, related work, protocol, results, venues) · `paper/`

## Publication
First intended venue: *Mathematics of Data, Learning, and Intelligence* (https://mdlijournal.org/).
- **Formatting requirements are unconfirmed**: no template or length limit was found.
- **AI-related condition**: MDLI's submission agreement warns that repeated out-of-scope or substandard submissions may lead to restrictions, with largely AI-generated manuscripts as one example. Whether this manuscript is eligible needs clarification from the editors; see `docs/mdli_submission.md`.
- **Novelty risk:** the algorithms and their theory are established. The contribution is expository plus a small reproducible study, and rejection on that ground is a real possibility.

Submission notes for this branch: `docs/mdli_submission.md`.

## Known limits
Historical sources are only partly verified (see `docs/historical_background.md`). Ten overlapping splits of 442 rows give limited precision. One MNIST training set; linear models only.
