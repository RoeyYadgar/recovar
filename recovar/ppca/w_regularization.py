"""Shared PPCA loading-matrix regularization helpers."""

from __future__ import annotations

import jax.numpy as jnp

from recovar.core import linalg


def w_prior_precision(W_prior, *, reg_floor: float = 1e-16):
    """Return the PPCA precision implied by a variance-like ``W_prior``."""

    return 1.0 / (jnp.asarray(W_prior).real + reg_floor)


def w_prior_quadratic(W, W_prior, *, reg_floor: float = 1e-16, volume_shape=None):
    """Return ``sum |W|^2 / (W_prior + reg_floor)``.

    This is the exact loading-matrix L2 prior used by the PPCA M-step and
    negative-log-likelihood diagnostics. ``W_prior`` is variance-like: larger
    values weaken regularization.

    ``volume_shape`` (default ``None``: every row of ``W`` counts once) is the full shape of the
    real-FFT volume whose packed half volume the rows of ``W`` hold. When given, each row is weighted
    by its Hermitian multiplicity (:func:`recovar.core.linalg.half_spectrum_weights`): a packed voxel
    off the ``kz = 0`` and Nyquist planes stands for itself and its conjugate mate, so the weighted
    sum equals the sum over the full volume.
    """

    W = jnp.asarray(W)
    precision = w_prior_precision(W_prior, reg_floor=reg_floor)
    terms = precision * (jnp.abs(W) ** 2)
    if volume_shape is not None:
        weights = linalg.half_spectrum_weights(volume_shape, dtype=terms.dtype)
        if terms.shape[0] != weights.shape[0]:
            raise ValueError(
                f"W has {terms.shape[0]} rows but the packed half volume of {tuple(volume_shape)} has {weights.shape[0]}"
            )
        terms = terms * weights.reshape((-1,) + (1,) * (terms.ndim - 1))
    return jnp.sum(terms)
