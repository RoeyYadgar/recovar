import argparse
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from recovar.commands import pipeline
import recovar.core.fourier_transform_utils as ftu
from recovar.core import linalg
from recovar.ppca.w_regularization import w_prior_precision, w_prior_quadratic
from recovar.ppca import ppca
from recovar.reconstruction import relion_functions
from recovar.solvar.solvar import (
    WHalfParametrization,
    _real_space_loadings,
    loadings_for_slicing_from_states,
    _state_from_loadings,
    fit,
    loadings_from_state,
    make_loading_from_basis,
    make_random_loading,
    solvar_image_losses,
)


pytestmark = pytest.mark.unit


def _weights(image_shape):
    return np.asarray(
        jnp.tile(linalg.half_spectrum_last_axis_weights(image_shape[1], dtype=jnp.float32), image_shape[0])
    )


def test_solvar_ls_loss_matches_direct_low_rank_covariance_terms():
    image_shape = (4, 4)
    rng = np.random.default_rng(0)
    y = rng.normal(size=(3, image_shape[0] * (image_shape[1] // 2 + 1))).astype(np.float32)
    Z = rng.normal(size=(3, 2, y.shape[1])).astype(np.float32)

    got = np.asarray(solvar_image_losses(jnp.asarray(y), jnp.asarray(Z), image_shape, objective="ls", apply_mean_terms=True))
    w_sqrt = np.sqrt(_weights(image_shape)).astype(np.float32)
    expected = []
    for i in range(y.shape[0]):
        y_w = y[i] * w_sqrt
        Z_cols = (Z[i] * w_sqrt[None, :]).T
        cov = Z_cols @ Z_cols.T
        direct = np.linalg.norm(np.outer(y_w, y_w) - cov - np.eye(y.shape[1], dtype=np.float32), ord="fro") ** 2
        expected.append(direct - y.shape[1])
    np.testing.assert_allclose(got, np.asarray(expected), rtol=1e-5, atol=1e-5)


def test_solvar_mle_loss_matches_direct_woodbury_covariance():
    image_shape = (4, 4)
    rng = np.random.default_rng(1)
    y = rng.normal(size=(2, image_shape[0] * (image_shape[1] // 2 + 1))).astype(np.float32)
    Z = rng.normal(size=(2, 3, y.shape[1])).astype(np.float32)

    got = np.asarray(solvar_image_losses(jnp.asarray(y), jnp.asarray(Z), image_shape, objective="mle", apply_mean_terms=True))
    w_sqrt = np.sqrt(_weights(image_shape)).astype(np.float32)
    expected = []
    for i in range(y.shape[0]):
        y_w = y[i] * w_sqrt
        Z_cols = (Z[i] * w_sqrt[None, :]).T
        cov = Z_cols @ Z_cols.T + np.eye(y.shape[1], dtype=np.float32)
        expected.append(float(y_w @ np.linalg.solve(cov, y_w) + np.linalg.slogdet(cov)[1]))
    np.testing.assert_allclose(got, np.asarray(expected), rtol=1e-5, atol=1e-5)


def _packed_spectra(real_images, image_shape):
    """Centered Hermitian-packed spectra (rfft layout used by RECOVAR) of real images (..., H, W)."""
    full = ftu.get_dft2(jnp.asarray(real_images))
    packed = ftu.full_image_to_half_image(full, image_shape)
    return np.asarray(full), np.asarray(packed)


@pytest.mark.parametrize("objective", ["mle", "ls"])
def test_solvar_losses_on_hermitian_packed_spectra_match_full_spectrum(objective):
    """Half-spectrum sums must reproduce the full-spectrum inner products of real images."""
    image_shape = (8, 8)
    rng = np.random.default_rng(7)
    y_img = rng.normal(size=(3,) + image_shape).astype(np.float32)
    z_img = rng.normal(size=(3, 2) + image_shape).astype(np.float32)
    y_full, y_half = _packed_spectra(y_img, image_shape)
    z_full, z_half = _packed_spectra(z_img, image_shape)

    got = np.asarray(
        solvar_image_losses(
            jnp.asarray(y_half.reshape(3, -1)), jnp.asarray(z_half.reshape(3, 2, -1)), image_shape, objective=objective
        )
    )

    expected = []
    for i in range(3):
        Z = z_full[i].reshape(2, -1)
        y = y_full[i].reshape(-1)
        gram = (Z.conj() @ Z.T).real
        b = (Z.conj() @ y).real
        if objective == "mle":
            M = gram + np.eye(2)
            expected.append(-b @ np.linalg.solve(M, b) + np.linalg.slogdet(M)[1])
        else:
            expected.append(-2.0 * b @ b + np.sum(gram**2) + 2.0 * np.trace(gram))
    np.testing.assert_allclose(got, np.asarray(expected), rtol=1e-4)


def test_solvar_mle_loss_has_finite_gradient():
    image_shape = (4, 4)
    y = jnp.arange(24, dtype=jnp.float32).reshape(2, 12) / 20.0
    Z = jnp.arange(48, dtype=jnp.float32).reshape(2, 2, 12) / 30.0

    def loss_fn(projected_basis):
        return jnp.sum(solvar_image_losses(y, projected_basis, image_shape, objective="mle"))

    grad = jax.grad(loss_fn)(Z)
    assert jnp.all(jnp.isfinite(grad))


def test_complex_adam_step_descends_real_quadratic():
    W = jnp.array([1.0 + 2.0j], dtype=jnp.complex64)
    objective = lambda z: jnp.sum(jnp.real(jnp.conj(z) * z))
    grad = jax.grad(objective)(W)
    grad = jax.tree.map(jnp.conj, grad)

    optimizer = optax.adam(learning_rate=1e-4)
    opt_state = optimizer.init(W)
    updates, _ = optimizer.update(grad, opt_state, W)
    next_W = optax.apply_updates(W, updates)

    assert objective(next_W) < objective(W)


def test_make_loading_from_basis_packs_covariance_square_root():
    volume_shape = (4, 4, 4)
    real_basis = np.zeros((2, *volume_shape), dtype=np.float32)
    real_basis[0, 1, 1, 1] = 1.0
    real_basis[1, 2, 2, 2] = 1.0
    u_full_cols = np.asarray(ftu.get_dft3(real_basis).reshape(2, -1).T)
    s = np.array([4.0, 9.0], dtype=np.float32)

    W_half = make_loading_from_basis(u_full_cols, s, 2, volume_shape)
    W_full = np.asarray(ftu.half_volume_to_full_volume(W_half.T, volume_shape).T)
    np.testing.assert_allclose(W_full, u_full_cols * np.sqrt(s)[None, :], rtol=1e-6, atol=1e-6)

    W_half_rows = make_loading_from_basis(u_full_cols.T, s, 2, volume_shape)
    np.testing.assert_allclose(W_half_rows, W_half, rtol=1e-6, atol=1e-6)


def test_w_prior_regularization_helper_matches_ppca_convention():
    W = jnp.array([[1.0 + 2.0j, 3.0], [4.0, 5.0j]], dtype=jnp.complex64)
    W_prior = jnp.array([[2.0, 4.0], [8.0, 16.0]], dtype=jnp.float32)
    expected_precision = 1.0 / W_prior
    np.testing.assert_allclose(np.asarray(w_prior_precision(W_prior)), np.asarray(expected_precision))
    expected_quad = jnp.sum(expected_precision * (jnp.abs(W) ** 2))
    np.testing.assert_allclose(np.asarray(w_prior_quadratic(W, W_prior)), np.asarray(expected_quad))


def _half_vs_full_volume_prior_quadratic(dtype):
    """Half-volume prior quadratic with and without ``volume_shape`` and the sum over the expanded full volume."""
    box, rank = 8, 3
    volume_shape = (box,) * 3
    vols = jnp.asarray(np.random.default_rng(4).normal(size=(rank,) + volume_shape).astype(dtype))
    W_half = ftu.get_dft3_real(vols).reshape(rank, -1).T
    W_full = jnp.stack([ftu.get_dft3(v).reshape(-1) for v in vols], axis=1)
    radial = jnp.asarray(ftu.get_grid_of_radial_distances(volume_shape, scaled=False)).astype(dtype).reshape(-1)
    prior_full = 1.0 / (1.0 + radial)
    prior_half = ftu.full_volume_to_half_volume(prior_full, volume_shape)

    weighted = w_prior_quadratic(W_half, prior_half[:, None], volume_shape=volume_shape)
    unweighted = w_prior_quadratic(W_half, prior_half[:, None])
    full = w_prior_quadratic(W_full, prior_full[:, None])
    return float(weighted), float(unweighted), float(full)


def test_w_prior_quadratic_volume_shape_gives_the_full_volume_sum():
    """Without ``volume_shape`` the half volume counts each Hermitian pair once, about half the full-volume penalty the
    half-spectrum data term is balanced against. Float32 test: tolerance limited by single precision."""
    weighted, _, full = _half_vs_full_volume_prior_quadratic(np.float32)
    np.testing.assert_allclose(weighted, full, rtol=1e-5)


def test_w_prior_quadratic_volume_shape_gives_the_full_volume_sum_f64():
    """Float64 companion: proves the float32 gap above is rounding noise, and pins the size of the unweighted shortfall."""
    weighted, unweighted, full = _half_vs_full_volume_prior_quadratic(np.float64)
    np.testing.assert_allclose(weighted, full, rtol=1e-12)
    assert 0.4 < unweighted / full < 0.7


def test_w_prior_quadratic_volume_shape_rejects_a_mismatched_row_count():
    with pytest.raises(ValueError, match="rows"):
        w_prior_quadratic(jnp.ones((5, 2)), jnp.ones((5, 1)), volume_shape=(4, 4, 4))


def test_pipeline_solvar_cli_plumbing():
    parser = pipeline.add_args(argparse.ArgumentParser())
    args = parser.parse_args(
        [
            "particles.mrcs",
            "-o",
            "out",
            "--mask",
            "sphere",
            "--poses",
            "poses.pkl",
            "--ctf",
            "ctf.pkl",
            "--use-solvar",
            "--solvar-objective",
            "ls",
            "--solvar-zdim",
            "4",
            "--solvar-iters",
            "2",
            "--solvar-init",
            "covariance",
        ]
    )
    assert args.use_solvar is True
    assert args.solvar_objective == "ls"
    assert args.solvar_zdim == 4
    assert args.solvar_init == "covariance"
    assert args.solvar_warm_start_n_pcs == 0
    assert args.solvar_iters == 2

    assert pipeline._resolve_solvar_zdim(SimpleNamespace(solvar_zdim=None, zdim=[6, 10])) == 6
    assert pipeline._resolve_solvar_warm_start_n_pcs(SimpleNamespace(solvar_warm_start_n_pcs=0), 20) == 50
    assert pipeline._resolve_solvar_warm_start_n_pcs(SimpleNamespace(solvar_warm_start_n_pcs=64), 20) == 64
    with pytest.raises(ValueError):
        pipeline._resolve_solvar_warm_start_n_pcs(SimpleNamespace(solvar_warm_start_n_pcs=8), 20)


def test_state_from_loadings_reconstructs_same_covariance():
    volume_shape = (6, 6, 6)
    rank = 2
    W_half = jnp.asarray(make_random_loading(volume_shape, rank, seed=3, init_scale=1.0))

    state = _state_from_loadings(W_half, volume_shape)
    W_recon = loadings_from_state(state, volume_shape)

    cov_orig = np.asarray(W_half) @ np.asarray(W_half).conj().T
    cov_recon = np.asarray(W_recon) @ np.asarray(W_recon).conj().T
    np.testing.assert_allclose(cov_recon, cov_orig, rtol=1e-4, atol=1e-3)


def test_state_from_loadings_u_is_orthonormal_in_real_space():
    volume_shape = (6, 6, 6)
    rank = 3
    W_half = jnp.asarray(make_random_loading(volume_shape, rank, seed=4, init_scale=1.0))
    vol_size = int(np.prod(volume_shape))

    state = _state_from_loadings(W_half, volume_shape)
    # state.U is already real-space voxels, shape (vol_size, rank) -- no IDFT needed.
    U_real = np.asarray(state.U)
    gram = U_real.T @ U_real
    np.testing.assert_allclose(gram, np.eye(rank) / vol_size, rtol=1e-4, atol=1e-6)





def _upsampled_vs_gridding_corrected_slices(dtype):
    volume_shape = (8, 8, 8)
    rank = 2
    state = _state_from_loadings(jnp.asarray(make_random_loading(volume_shape, rank, seed=5, init_scale=1.0)), volume_shape)
    state = WHalfParametrization(U=state.U.astype(dtype), log_sqrt_eigenvalues=state.log_sqrt_eigenvalues.astype(dtype))
    rotation = jnp.eye(3, dtype=dtype)[None]

    upsampled = loadings_for_slicing_from_states(state, volume_shape, 2)
    assert upsampled.shape == (16 * 16 * 9, rank)
    got = ppca.batch_over_vol_slice_volume_half(upsampled, rotation, (8, 8), (16, 16, 16), "linear_interp")

    real = _real_space_loadings(state, volume_shape)
    corrected = jnp.stack([relion_functions.griddingCorrect_square(v, 8, 2, order=1)[0] for v in real]).astype(dtype)
    plain = ftu.get_dft3_real(corrected).reshape(rank, -1).T
    expected = ppca.batch_over_vol_slice_volume_half(plain, rotation, (8, 8), volume_shape, "linear_interp")
    return np.asarray(got), np.asarray(expected)


def test_loadings_for_slicing_sample_the_gridding_corrected_loadings_on_a_finer_lattice():
    """At identity rotation image frequencies are lattice points of both grids, so slices of the upsampled loadings
    must equal slices of the gridding-corrected loadings on the original grid. Float32 test."""
    got, expected = _upsampled_vs_gridding_corrected_slices(np.float32)
    np.testing.assert_allclose(got, expected, rtol=1e-3, atol=1e-5)


def test_loadings_for_slicing_sample_the_gridding_corrected_loadings_on_a_finer_lattice_f64():
    """Float64 companion: proves the float32 gap above is rounding noise."""
    got, expected = _upsampled_vs_gridding_corrected_slices(np.float64)
    np.testing.assert_allclose(got, expected, rtol=1e-8, atol=1e-10)


def test_loadings_for_slicing_with_unit_upsampling_are_the_loadings_as_they_are():
    volume_shape = (8, 8, 8)
    state = _state_from_loadings(jnp.asarray(make_random_loading(volume_shape, 2, seed=6, init_scale=1.0)), volume_shape)
    plain = np.asarray(loadings_from_state(state, volume_shape))
    np.testing.assert_array_equal(np.asarray(loadings_for_slicing_from_states(state, volume_shape)), plain)
    np.testing.assert_array_equal(np.asarray(loadings_for_slicing_from_states(state, volume_shape, 1)), plain)


def test_pipeline_solvar_slicing_upsampling_cli_defaults_to_one():
    required = ["particles.mrcs", "-o", "out", "--mask", "sphere", "--poses", "poses.pkl", "--ctf", "ctf.pkl", "--use-solvar"]
    parser = pipeline.add_args(argparse.ArgumentParser())
    assert parser.parse_args(required).solvar_slicing_upsampling == 1
    assert parser.parse_args(required + ["--solvar-slicing-upsampling", "2"]).solvar_slicing_upsampling == 2


def test_fit_rejects_a_nonpositive_slicing_upsampling():
    with pytest.raises(ValueError, match="slicing_upsampling"):
        fit(SimpleNamespace(), None, 2, None, slicing_upsampling=0)
