"""Mathematical correctness of the update rules (includes the former H1)."""
import numpy as np
import pytest

from rhind_aha import linear_model as lm


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def test_h1_proportional_rule_remembers_only_the_last_sample(rng):
    theta0, Z = rng.normal(size=6), rng.normal(size=(40, 6))
    y = rng.normal(size=40) + 3
    theta = theta0.copy()
    for _ in range(3):
        lm.proportional_epoch(theta, Z, y, np.arange(40))
    np.testing.assert_allclose(theta, theta0 * y[-1] / (theta0 @ Z[-1]), rtol=1e-9)


def test_full_step_is_false_position_on_the_correction(rng):
    theta, z, y = rng.normal(size=6), rng.normal(size=6), 2.0
    trial = 0.37
    produced = (trial * z) @ z
    expected = theta + (trial * (y - theta @ z) / produced) * z
    lm.nlms_epoch(theta, z[None], np.array([y]), np.array([0]), 1.0)
    np.testing.assert_allclose(theta, expected)
    assert theta @ z == pytest.approx(y)


@pytest.mark.parametrize("mu", [0.25, 1.0, 1.75])
def test_relaxed_step_leaves_residual_times_one_minus_mu(rng, mu):
    theta, z, y = rng.normal(size=5), rng.normal(size=5), 4.0
    before = y - theta @ z
    lm.nlms_epoch(theta, z[None], np.array([y]), np.array([0]), mu)
    assert y - theta @ z == pytest.approx((1 - mu) * before)


def test_multi_output_equals_independent_outputs(rng):
    Z, Y = rng.normal(size=(30, 4)), rng.normal(size=(30, 3))
    order = rng.permutation(30)
    joint = np.zeros((3, 4))
    lm.nlms_epoch(joint, Z, Y, order, 0.5)
    for k in range(3):
        single = np.zeros(4)
        lm.nlms_epoch(single, Z, Y[:, k], order, 0.5)
        np.testing.assert_allclose(joint[k], single)


def test_kaczmarz_reaches_solution_nearest_start(rng):
    A = rng.normal(size=(4, 7))
    b, start = A @ rng.normal(size=7), rng.normal(size=7)
    theta = start.copy()
    for _ in range(3000):
        lm.nlms_epoch(theta, A, b, np.arange(4), 1.0)
    np.testing.assert_allclose(
        theta, start + np.linalg.pinv(A) @ (b - A @ start), atol=1e-8)


def test_small_step_limit_is_norm_weighted_least_squares_not_ols(rng):
    """Relevant when comparing NLMS with OLS."""
    Z = rng.normal(size=(12, 2)) * rng.uniform(0.3, 3.0, size=(12, 1))
    y = Z @ np.array([1.0, -2.0]) + rng.normal(size=12)
    theta = np.zeros(2)
    for _ in range(20000):
        lm.nlms_epoch(theta, Z, y, np.arange(12), 0.002)
    norms = np.linalg.norm(Z, axis=1)
    weighted = lm.fit_ols(Z / norms[:, None], y / norms)
    assert np.linalg.norm(theta - weighted) < 0.02
    assert np.linalg.norm(theta - lm.fit_ols(Z, y)) > 0.05


def test_gradient_descent_converges_to_ols(rng):
    Z = np.hstack([rng.normal(size=(50, 3)), np.ones((50, 1))])
    y = rng.normal(size=50)
    theta, history = lm.fit_gradient_descent(Z, y, 2000, record={1, 2000})
    np.testing.assert_allclose(theta, lm.fit_ols(Z, y), atol=1e-8)
    assert history[-1][1] <= history[0][1]
