"""Algorithm A: simple false position, as a scalar procedure.

This module restates the arithmetic of the historical procedure in modern terms.
It does not reproduce Egyptian notation or unit-fraction calculation.
"""
from typing import Callable, TypeVar

Number = TypeVar("Number")  # float or fractions.Fraction


def false_position(f: Callable[[Number], Number], target: Number, guess: Number) -> Number:
    """Return ``guess * target / f(guess)``.

    The result solves ``f(x) = target`` when ``f(x) = a*x`` with ``a != 0``.
    For other functions it is in general *not* a solution.

    Raises:
        ValueError: if ``guess`` or ``f(guess)`` is zero.
    """
    if guess == 0:
        raise ValueError("guess must be nonzero")
    produced = f(guess)
    if produced == 0:
        raise ValueError("f(guess) must be nonzero")
    return guess * target / produced
