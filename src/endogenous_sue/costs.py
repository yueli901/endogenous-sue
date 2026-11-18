"""Separable BPR link cost and its derivative.

The cost of link ``e`` carrying flow ``x_e`` is

    t_e(x_e) = fft_e (1 + b_e (x_e / cap_e) ** power_e).

The load ratio is clamped before the exponentiation. Clamping after it does not help: the overflow has
already produced an infinity, and under automatic differentiation a value repaired afterwards still
carries a non-finite derivative. The clamp level is set from the float64 exponent range rather than
chosen, because above it the cost is constant in flow and the strict monotonicity the theory assumes
fails; the level is therefore the weakest guard the arithmetic admits, not a modelling choice.
"""
from __future__ import annotations

import numpy as np

from .config import FLOAT64_EXPONENT_HEADROOM, MIN_CAPACITY

__all__ = ["bpr_cost", "bpr_cost_prime", "bpr_integral", "bpr_inverse", "bpr_conjugate", "ratio_cap"]


def ratio_cap(power: np.ndarray) -> np.ndarray:
    """Largest load ratio admitted into ``ratio ** power`` while the result stays representable."""
    power = np.maximum(np.asarray(power, dtype=float), 1e-12)
    return 10.0 ** (FLOAT64_EXPONENT_HEADROOM / power)


def bpr_cost(x: np.ndarray, fft: np.ndarray, cap: np.ndarray,
             b: np.ndarray, power: np.ndarray) -> np.ndarray:
    """Link cost at flow ``x``."""
    ratio = np.clip(x / np.clip(cap, MIN_CAPACITY, None), 0.0, ratio_cap(power))
    return fft * (1.0 + b * ratio ** power)


def bpr_integral(x: np.ndarray, fft: np.ndarray, cap: np.ndarray,
                 b: np.ndarray, power: np.ndarray) -> np.ndarray:
    """Integral of :func:`bpr_cost` from zero flow to ``x``, the Beckmann term of one link.

    Closed form below the clamp. Above it the cost is constant, so the integral continues linearly,
    which keeps this the exact integral of the clamped cost rather than of the unclamped formula.
    """
    capped = np.clip(cap, MIN_CAPACITY, None)
    limit = ratio_cap(power)
    ratio = x / capped
    inside = np.minimum(ratio, limit)
    below = fft * capped * (inside + b * inside ** (power + 1.0) / (power + 1.0))
    excess = np.maximum(ratio - limit, 0.0) * capped
    return below + fft * (1.0 + b * limit ** power) * excess


def bpr_inverse(c: np.ndarray, fft: np.ndarray, cap: np.ndarray,
                b: np.ndarray, power: np.ndarray) -> np.ndarray:
    """The flow at which the cost is ``c``, on the unclamped branch, zero below free flow.

    The cost-space programs of the full-graph and path-based models (proof14, Lemmas 2 and 4b) use
    the inverse cost map as the gradient of the Beckmann conjugate. Links with ``b = 0`` have constant
    cost and no inverse; they return zero, and a caller working in variable coordinates must leave
    them out.
    """
    capped = np.clip(cap, MIN_CAPACITY, None)
    positive = fft > 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(positive, np.asarray(c, dtype=float) / np.where(positive, fft, 1.0) - 1.0, 0.0)
        ratio = np.maximum(ratio, 0.0)
        inside = np.where(b > 0.0, ratio / np.where(b > 0.0, b, 1.0), 0.0)
    return capped * inside ** (1.0 / power)


def bpr_conjugate(c: np.ndarray, fft: np.ndarray, cap: np.ndarray,
                  b: np.ndarray, power: np.ndarray) -> np.ndarray:
    """``integral from t_e(0) to c_e of t_e^{-1}(y) dy``, the Beckmann conjugate of one link.

    With ``u = (c / fft - 1) / b`` this is ``cap * fft * b * u^(1 + 1/p) / (1 + 1/p)``. Zero below free
    flow and on constant-cost links.
    """
    capped = np.clip(cap, MIN_CAPACITY, None)
    positive = fft > 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(positive, np.asarray(c, dtype=float) / np.where(positive, fft, 1.0) - 1.0, 0.0)
        ratio = np.maximum(ratio, 0.0)
        u = np.where(b > 0.0, ratio / np.where(b > 0.0, b, 1.0), 0.0)
    exponent = 1.0 + 1.0 / power
    return np.where((b > 0.0) & positive, capped * fft * b * u ** exponent / exponent, 0.0)


def bpr_cost_prime(x: np.ndarray, fft: np.ndarray, cap: np.ndarray,
                   b: np.ndarray, power: np.ndarray) -> np.ndarray:
    """Derivative of :func:`bpr_cost` with respect to flow.

    Zero on a clamped link, and zero at ``x = 0`` whenever ``power > 1``. Both are why no positive lower
    bound on the derivative is assumed anywhere in this package.
    """
    capped = np.clip(cap, MIN_CAPACITY, None)
    limit = ratio_cap(power)
    ratio = np.clip(x / capped, 0.0, limit)
    with np.errstate(invalid="ignore", divide="ignore"):
        derivative = fft * b * power * np.where(ratio > 0.0, ratio ** (power - 1.0), 0.0) / capped
    return np.where(ratio < limit, np.nan_to_num(derivative), 0.0)
