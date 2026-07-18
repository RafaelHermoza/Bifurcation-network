"""Shared polynomial helpers for the bifurcation project.

Everything else in this project (dataset generation, root-finding for the
GUI, classification heuristics) assumes one fixed convention:

    coeffs[i, j] is the coefficient of  x**i * mu**j
    i in 0..N   (degree in x)
    j in 0..M   (degree in mu)
    coeffs.shape == (N + 1, M + 1)

Centralizing evaluation here means every other module imports the same
function instead of re-deriving it -- which is how the previous version
of the dataset generator ended up silently evaluating mu**i * x**j
(axes swapped) while everything else used x**i * mu**j. That mismatch
meant the rendered images and the coefficient labels described two
different polynomials.
"""

from __future__ import annotations

from functools import reduce
from math import gcd

import numpy as np


def get_normalized_coeffs(
    N: int,
    M: int,
    coeff_bound: int = 4,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Sample a random integer coefficient matrix and remove scaling degeneracy.

    This function creates the polynomial coefficients that define a synthetic
    bifurcation example. The coefficients are stored as an integer matrix with
    shape (N + 1, M + 1), where each entry corresponds to x**i * mu**j.

    The normalization step is important because many different coefficient sets
    can describe the same polynomial up to overall scaling. Dividing by the
    greatest common divisor removes that redundancy so the dataset does not
    contain duplicate or nearly duplicate labels for the same underlying curve.
    """
    rng = rng if rng is not None else np.random.default_rng()
    coeffs = rng.integers(-coeff_bound, coeff_bound + 1, size=(N + 1, M + 1))

    flat = coeffs.flatten()
    non_zero = flat[flat != 0]
    if non_zero.size == 0:
        # Avoid the all-zero case, which would be degenerate and uninformative.
        coeffs[0, 0] = 1
        return coeffs

    # Remove common scaling so equivalent polynomials are not treated as
    # different training examples just because they are multiplied by a constant.
    c_gcd = reduce(gcd, (int(v) for v in np.abs(non_zero)))
    coeffs = coeffs // c_gcd
    if non_zero[0] < 0:
        coeffs = -coeffs
    return coeffs


def evaluate_field(coeffs: np.ndarray, x_vals: np.ndarray, mu_vals: np.ndarray) -> np.ndarray:
    """Vectorized P(x, mu) over a grid.

    This is the core evaluation function for the project. It computes the
    polynomial value over a 2D mesh of x and mu values, producing an image-like
    field that can be rendered as a heatmap.

    Returns shape (len(mu_vals), len(x_vals)) -- mu on the row axis, x on the
    column axis -- ready to hand to imshow(..., origin="lower").

    The vectorized implementation is much faster than a Python loop, which is
    important because generating many images for training would otherwise be too
    slow.
    """
    N = coeffs.shape[0] - 1
    M = coeffs.shape[1] - 1
    X, MU = np.meshgrid(x_vals, mu_vals)  # both (len(mu), len(x))
    field = np.zeros_like(X, dtype=np.float64)
    for i in range(N + 1):
        x_pow = X**i
        for j in range(M + 1):
            c = coeffs[i, j]
            if c == 0:
                continue
            field += c * x_pow * (MU**j)
    return field


def x_polynomial_at_mu(coeffs: np.ndarray, mu: float) -> np.ndarray:
    """Turn the 2D coefficient grid into a 1D polynomial in x at a fixed mu.

    This is useful when you want to inspect the polynomial behavior along the x
    axis while holding mu constant. The returned array contains the polynomial
    coefficients in ascending degree order, which is the format expected by
    standard polynomial routines.
    """
    N = coeffs.shape[0] - 1
    M = coeffs.shape[1] - 1
    p = np.zeros(N + 1)
    for i in range(N + 1):
        p[i] = sum(coeffs[i, j] * (mu**j) for j in range(M + 1))
    return p


def stability_at_root(coeffs: np.ndarray, x: float, mu: float) -> float:
    """Compute the derivative df/dx at a point and use its sign as a stability cue.

    In bifurcation problems, the sign of the derivative at a fixed point tells
    us whether the equilibrium is stable or unstable. A negative derivative
    indicates local stability, while a positive derivative means instability.
    """
    N = coeffs.shape[0] - 1
    M = coeffs.shape[1] - 1
    dfdx = 0.0
    for i in range(1, N + 1):
        term_mu = sum(coeffs[i, j] * (mu**j) for j in range(M + 1))
        dfdx += i * term_mu * (x ** (i - 1))
    return dfdx


def classify_bifurcation(coeffs: np.ndarray) -> str:
    """Assign a simple heuristic label to a coefficient matrix.

    This is not used as the training target. Instead, it is a lightweight
    reporting helper so the dataset and evaluation results can be grouped by
    broad bifurcation families such as saddle-node, transcritical, or pitchfork.
    """
    coeffs = np.asarray(coeffs, dtype=float)
    max_abs = float(np.max(np.abs(coeffs))) if coeffs.size else 0.0
    if max_abs == 0.0:
        return "other"
    N = coeffs.shape[0] - 1

    def big(i, j):
        return i <= N and abs(coeffs[i, j]) > 0.5 * max_abs

    if big(0, 1) and big(2, 0):
        return "saddle_node"
    if big(1, 1) and big(2, 0):
        return "transcritical"
    if big(1, 1) and big(3, 0):
        return "pitchfork"
    return "other"
