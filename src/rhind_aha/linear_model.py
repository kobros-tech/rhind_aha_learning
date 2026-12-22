"""Linear models. Rows of ``Z`` already include the constant feature 1.

Parameters are ``theta`` of shape (p,) or ``Theta`` of shape (k, p); targets
have shape (n,) or (n, k). Every function is deterministic given ``order``.
"""
import numpy as np


class ProportionalFailure(RuntimeError):
    """Algorithm B met a zero or non-finite prediction or parameter."""


def nlms_epoch(theta: np.ndarray, Z: np.ndarray, Y: np.ndarray,
               order: np.ndarray, mu: float) -> None:
    """One in-place pass of ``theta += mu * (y - theta.z) z / |z|^2``.

    ``mu = 1`` is the full false-position step along ``z`` (Kaczmarz).
    Other values are relaxed NLMS.
    """
    if not 0.0 < mu < 2.0:
        raise ValueError("mu must lie in (0, 2)")
    sq_norms = np.einsum("ij,ij->i", Z, Z)
    if np.any(sq_norms <= 0):
        raise ValueError("zero input vector")
    gain = mu / sq_norms
    for i in order:
        z = Z[i]
        residual = Y[i] - theta @ z
        theta += np.multiply.outer(residual * gain[i], z)


def proportional_epoch(theta: np.ndarray, Z: np.ndarray, y: np.ndarray,
                       order: np.ndarray, tol: float = 1e-12) -> None:
    """Algorithm B (negative control): ``theta *= y / (theta.z)``, in place.

    No safeguard changes the rule; an undefined step raises.
    """
    for i in order:
        prediction = theta @ Z[i]
        if not np.isfinite(prediction) or abs(prediction) < tol:
            raise ProportionalFailure(f"prediction {prediction!r} at sample {i}")
        theta *= y[i] / prediction
    if not np.isfinite(theta).all():
        raise ProportionalFailure("non-finite parameters after the last update")


def fit_ols(Z: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Minimum-norm least squares. Returns (p,) or (k, p)."""
    return np.linalg.lstsq(Z, Y, rcond=None)[0].T


def fit_gradient_descent(Z: np.ndarray, y: np.ndarray, iterations: int,
                         record: set[int] | None = None):
    """Full-batch gradient descent on MSE/2 from zero with step 1/lambda_max.

    Returns ``(theta, history)``; history holds ``(iteration, training_mse)``.
    """
    n = len(y)
    H = Z.T @ Z / n
    b = Z.T @ y / n
    step = 1.0 / np.linalg.eigvalsh(H)[-1]
    theta = np.zeros(Z.shape[1])
    history = []
    for t in range(1, iterations + 1):
        theta -= step * (H @ theta - b)
        if record and t in record:
            history.append((t, float(np.mean((Z @ theta - y) ** 2))))
    return theta, history
