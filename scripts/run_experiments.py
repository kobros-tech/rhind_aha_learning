"""Usage: python scripts/run_experiments.py [--smoke] [--out results/full] configs/*.json"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rhind_aha.experiments import run  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("configs", nargs="+")
parser.add_argument("--out", default="results/full")
parser.add_argument("--data", default="data")
parser.add_argument("--smoke", action="store_true", help="synthetic data, tiny settings")
args = parser.parse_args()
if not run(args.configs, args.out, args.data, args.smoke):
    sys.exit("INCOMPLETE: a planned analysis could not be performed; "
             "see statistical_analysis.json")
