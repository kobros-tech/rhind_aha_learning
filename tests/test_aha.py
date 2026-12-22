"""Algorithm A in exact rational arithmetic."""
from fractions import Fraction as F

import pytest

from rhind_aha.aha import false_position

# Problem number: (coefficient of x, target, answer), modern renderings.
FALSE_POSITION_PROBLEMS = {
    24: (1 + F(1, 7), 19, 16 + F(1, 2) + F(1, 8)),
    25: (1 + F(1, 2), 16, 10 + F(2, 3)),
    26: (1 + F(1, 4), 15, F(12)),
    27: (1 + F(1, 5), 21, 17 + F(1, 2)),
}


@pytest.mark.parametrize("problem", FALSE_POSITION_PROBLEMS)
@pytest.mark.parametrize("guess", [F(7), F(1), F(-3, 5)])
def test_direct_proportion_is_exact_for_any_nonzero_guess(problem, guess):
    a, y, answer = FALSE_POSITION_PROBLEMS[problem]
    assert false_position(lambda x: a * x, F(y), guess) == answer


def test_problem_24_intermediate_values():
    f = lambda x: x + x / 7
    assert f(F(7)) == 8
    assert false_position(f, F(19), F(7)) == F(133, 8)


@pytest.mark.parametrize("a,c,guess,y", [(3, 2, 5, 11), (-2, 7, 1, 4)])
def test_affine_residual_formula(a, c, guess, y):
    """f(x1) - y = c (y0 - y) / y0, so the rule fails when c != 0."""
    f = lambda x: F(a) * x + c
    y0 = f(F(guess))
    residual = f(false_position(f, F(y), F(guess))) - y
    assert residual == c * (y0 - y) / y0
    assert residual != 0


@pytest.mark.parametrize("f,guess", [(lambda x: x, 0), (lambda x: x - 1, 1)])
def test_undefined_cases_raise(f, guess):
    with pytest.raises(ValueError):
        false_position(f, F(3), F(guess))
