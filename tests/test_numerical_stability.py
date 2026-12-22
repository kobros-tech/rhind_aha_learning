"""Failure modes and conditioning."""
import numpy as np
import pytest

from rhind_aha import linear_model as lm


def run_b(theta, z, y):
    lm.proportional_epoch(theta, z[None], np.array([y]), np.array([0]))


def test_proportional_rule_rejects_zero_prediction():
    with pytest.raises(lm.ProportionalFailure):
        run_b(np.zeros(3), np.ones(3), 1.0)


def test_proportional_rule_collapses_on_zero_target():
    theta, z = np.ones(3), np.ones(3)
    run_b(theta, z, 0.0)
    assert not theta.any()
    with pytest.raises(lm.ProportionalFailure):
        run_b(theta, z, 1.0)


def test_proportional_rule_flips_all_signs():
    theta = np.array([1.0, 2.0])
    run_b(theta, np.ones(2), -3.0)
    assert (theta < 0).all()


@pytest.mark.parametrize("mu", [0.0, -0.5, 2.0])
def test_nlms_rejects_unstable_step(mu):
    with pytest.raises(ValueError):
        lm.nlms_epoch(np.zeros(2), np.ones((1, 2)), np.ones(1), np.array([0]), mu)


def test_nlms_rejects_zero_input():
    with pytest.raises(ValueError):
        lm.nlms_epoch(np.zeros(2), np.zeros((1, 2)), np.ones(1), np.array([0]), 1.0)


@pytest.mark.parametrize("scale", [1e-8, 1e8])
def test_nlms_is_equivariant_to_input_scale(scale):
    rng = np.random.default_rng(1)
    Z, y = rng.normal(size=(20, 3)), rng.normal(size=20)
    plain, scaled = np.zeros(3), np.zeros(3)
    lm.nlms_epoch(plain, Z, y, np.arange(20), 1.0)
    lm.nlms_epoch(scaled, Z * scale, y, np.arange(20), 1.0)
    np.testing.assert_allclose(scaled * scale, plain, rtol=1e-10)


@pytest.mark.parametrize("angle", [np.pi / 6, 0.05])
def test_correlated_equations_converge_at_cos_squared(angle):
    Z = np.array([[1.0, 0.0], [np.cos(angle), np.sin(angle)]])
    theta, errors = np.array([0.3, 1.0]), []
    for _ in range(3):
        lm.nlms_epoch(theta, Z, np.zeros(2), np.arange(2), 1.0)
        errors.append(np.linalg.norm(theta))
    assert errors[2] / errors[1] == pytest.approx(np.cos(angle) ** 2)


def test_ols_is_minimum_norm_when_rank_deficient():
    Z = np.array([[1.0, 1.0], [2.0, 2.0]])
    np.testing.assert_allclose(lm.fit_ols(Z, np.array([2.0, 4.0])), [1.0, 1.0])


def test_proportional_rule_reports_overflow_on_the_last_update():
    with np.errstate(over="ignore"), pytest.raises(lm.ProportionalFailure):
        run_b(np.array([1e300]), np.array([1e-300]), 1e10)
