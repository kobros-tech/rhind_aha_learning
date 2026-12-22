"""Time training steps on the MNIST training set. Computes no accuracy."""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rhind_aha import datasets as ds, linear_model as lm  # noqa: E402


def timed(label, fn):
    start = time.perf_counter()
    out = fn()
    print(f"{label}: {time.perf_counter() - start:.2f} s", flush=True)
    return out


X, y, _, _ = ds.load_mnist(sys.argv[1] if len(sys.argv) > 1 else "data")
Z, Y = ds.add_bias(X), ds.one_hot(y)
theta = np.zeros((10, Z.shape[1]))
rng = np.random.default_rng(0)
with threadpool_limits(1), warnings.catch_warnings():
    warnings.simplefilter("ignore")
    for k in range(3):
        order = rng.permutation(len(y))
        timed(f"NLMS epoch {k + 1}", lambda: lm.nlms_epoch(theta, Z, Y, order, 1.0))
    timed("training-set scoring", lambda: (Z @ theta.T).argmax(1))
    timed("OLS fit", lambda: lm.fit_ols(Z, Y))
    model = timed("logistic fit, C=1",
                  lambda: LogisticRegression(C=1.0, max_iter=1000).fit(X, y))
    print("logistic iterations:", int(model.n_iter_[0]))
