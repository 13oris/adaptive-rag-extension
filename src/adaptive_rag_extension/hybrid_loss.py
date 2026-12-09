"""Blend the standard 0–1 loss with Development-scaled empirical regret."""
from math import isfinite

from .cost_router import ZERO_ONE


def normalize_empirical(empirical, scale=None):
    matrix = tuple(tuple(row) for row in empirical)
    if (len(matrix) != 3 or any(len(row) != 3 for row in matrix)
            or any(not isfinite(v) or v < 0 for row in matrix for v in row)):
        raise ValueError("Expected a finite, nonnegative 3×3 empirical loss matrix.")
    scale = max(map(max, matrix)) if scale is None else scale
    if not isfinite(scale) or scale <= 0:
        raise ValueError("Empirical loss scale must be finite and positive.")
    return tuple(tuple(v / scale for v in row) for row in matrix), scale


def hybrid_loss(empirical, alpha, scale=None):
    if not isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("Alpha must be finite and within [0, 1].")
    normalized, _ = normalize_empirical(empirical, scale)
    if alpha == 0:
        return ZERO_ONE
    if alpha == 1:
        return normalized
    return tuple(tuple((1 - alpha) * zero + alpha * fitted for zero, fitted in zip(z, empirical_row))
                 for z, empirical_row in zip(ZERO_ONE, normalized))
