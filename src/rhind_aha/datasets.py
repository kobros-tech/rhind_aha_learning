"""Loading, checksums and preprocessing for the two datasets."""
import gzip
import hashlib
import struct
import urllib.request
from pathlib import Path

import numpy as np

MNIST_URL = "https://raw.githubusercontent.com/fgnt/mnist/master/"
MNIST_SHA256 = {
    "train-images-idx3-ubyte.gz": "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
    "train-labels-idx1-ubyte.gz": "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
    "t10k-images-idx3-ubyte.gz": "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
    "t10k-labels-idx1-ubyte.gz": "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
}
DIABETES_SHA256 = "e9c1f7559552854a24dc45b41c446ce5f79f96e5da081bcce24b57492720b3f7"


def _read_idx(raw: bytes) -> np.ndarray:
    """Parse an unsigned-byte IDX file."""
    zero, dtype, ndim = struct.unpack(">HBB", raw[:4])
    if zero != 0 or dtype != 0x08:
        raise ValueError("not an unsigned-byte IDX file")
    shape = struct.unpack(f">{ndim}I", raw[4:4 + 4 * ndim])
    return np.frombuffer(raw, np.uint8, offset=4 + 4 * ndim).reshape(shape)


def load_mnist(data_dir: str | Path = "data"):
    """Return ``X_train, y_train, X_test, y_test`` with pixels in [0, 1].

    Missing files are downloaded. Every file must match its pinned SHA-256.
    """
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    arrays = []
    for name, digest in MNIST_SHA256.items():
        path = data_dir / name
        if not path.exists():
            urllib.request.urlretrieve(MNIST_URL + name, path)
        blob = path.read_bytes()
        if hashlib.sha256(blob).hexdigest() != digest:
            raise ValueError(f"checksum mismatch: {path}")
        arrays.append(_read_idx(gzip.decompress(blob)))
    Xtr, ytr, Xte, yte = arrays
    flat = lambda a: a.reshape(len(a), -1).astype(np.float64) / 255.0
    return flat(Xtr), ytr.astype(np.int64), flat(Xte), yte.astype(np.int64)


def load_diabetes_raw():
    """Return unscaled features and targets, verified against a pinned hash."""
    from sklearn.datasets import load_diabetes

    X, y = load_diabetes(return_X_y=True, scaled=False)
    blob = (np.ascontiguousarray(X, "<f8").tobytes()
            + np.ascontiguousarray(y, "<f8").tobytes())
    if hashlib.sha256(blob).hexdigest() != DIABETES_SHA256:
        raise ValueError("diabetes data differ from the pinned version")
    return X, y


def split_indices(n: int, test_fraction: float, seed: int):
    """Seeded random split; the test part has ``ceil(n * test_fraction)`` rows."""
    perm = np.random.default_rng(seed).permutation(n)
    n_test = int(np.ceil(n * test_fraction))
    return perm[n_test:], perm[:n_test]


def standardize(train: np.ndarray, *others: np.ndarray):
    """Scale all arrays with the mean and SD of ``train`` only."""
    mean, sd = train.mean(axis=0), train.std(axis=0)
    sd = np.where(sd == 0, 1.0, sd)
    return tuple((a - mean) / sd for a in (train, *others))


def add_bias(X: np.ndarray) -> np.ndarray:
    """Append the constant feature 1."""
    return np.hstack([X, np.ones((len(X), 1))])


def one_hot(y: np.ndarray, classes: int = 10) -> np.ndarray:
    """Integer labels to 0/1 rows."""
    return np.eye(classes)[y]
