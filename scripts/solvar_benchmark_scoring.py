"""Scoring, halfset and plotting helpers for ``solvar_no_contrast_benchmark.py``.

Ported from ``recovar/ppca/compare_covariance_vs_ppca_pipeline.py``, which dev2 archived (ff39acb74; last
version 7f383c0fb). Function bodies are unchanged except that ``score_pipeline_output`` reports ``solvar_info``
where the original reported ``ppca_info``, and the method tables list the methods this benchmark runs.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

import recovar.core.fourier_transform_utils as fourier_transform_utils
from recovar import utils
from recovar.commands import compute_state
from recovar.commands import run_test_all_metrics as test_metrics
from recovar.output import metrics
from recovar.output import output as output_module
from recovar.output import plot_utils

logger = logging.getLogger(__name__)

METHOD_ORDER = ("covariance", "solvar-ls", "solvar-mle")
METHOD_LABELS = {
    "covariance": "Covariance",
    "solvar-ls": "SOLVAR LS",
    "solvar-mle": "SOLVAR MLE",
}
METHOD_COLORS = {
    "covariance": "#d55e00",
    "solvar-ls": "#9467bd",
    "solvar-mle": "#2ca02c",
}



def _halfsets_path(output_root: str) -> str:
    return os.path.join(output_root, "halfsets.pkl")


def ensure_halfsets(output_root: str, n_images: int, seed: int) -> str:
    """Create one deterministic halfset split shared by every method."""
    halfsets_path = _halfsets_path(output_root)
    if os.path.isfile(halfsets_path):
        return halfsets_path

    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_images)
    split = n_images // 2
    halfsets = [
        np.sort(perm[:split]).astype(np.int32),
        np.sort(perm[split:]).astype(np.int32),
    ]
    utils.pickle_dump(halfsets, halfsets_path)
    return halfsets_path


def read_runtime_seconds(result_dir: str) -> float | None:
    job_path = os.path.join(result_dir, "job.json")
    if not os.path.isfile(job_path):
        return None
    with open(job_path, "r", encoding="utf-8") as fh:
        job = json.load(fh)
    return job.get("timing", {}).get("duration_seconds")


def _maybe_float(value):
    if value is None:
        return None
    return float(value)


def _compute_pipeline_like_metrics(
    result_dir: str,
    method_root: str,
    gt_results,
    metric_context: dict,
    zdim: int,
) -> tuple[dict, dict]:
    po = output_module.PipelineOutput(result_dir)
    plots_dir = os.path.join(method_root, "pipeline_metric_plots")
    os.makedirs(plots_dir, exist_ok=True)
    ds = po.get("lazy_dataset")
    volume_shape = ds.volume_shape
    all_scores: dict[str, object] = {}
    plot_paths: dict[str, str] = {}

    gt_mean = metric_context["gt_mean"]
    gt_union_binary_mask = metric_context["gt_union_binary_mask"]
    gt_contrasts = metric_context["gt_contrasts"]
    particle_assignment = metric_context["particle_assignment"]
    preferred_labels = metric_context["preferred_labels"]
    sim_info = metric_context["sim_info"]

    mean = np.asarray(po.get("mean"))
    mean_fsc_path = os.path.join(plots_dir, "fsc_mean.png")
    _, mean_fsc = plot_utils.plot_fsc_new(
        gt_mean,
        mean,
        np.array(volume_shape),
        ds.voxel_size,
        threshold=0.5,
        filename=mean_fsc_path,
        name="Mean FSC",
        fmat="",
    )
    all_scores["mean_fsc"] = float(mean_fsc)
    plot_paths["mean_fsc_plot"] = mean_fsc_path

    gt_spatial_variance = gt_results.get_spatial_variances(contrasted=False)
    estimated_spatial_variance = np.asarray(po.get("variance"))
    gt_sp_dft = fourier_transform_utils.get_dft3(gt_spatial_variance.reshape(volume_shape)).reshape(-1)
    est_sp_dft = fourier_transform_utils.get_dft3(estimated_spatial_variance.reshape(volume_shape)).reshape(-1)
    var_spatial_path = os.path.join(plots_dir, "fsc_variance_spatial.png")
    _, score_spatial = plot_utils.plot_fsc_new(
        gt_sp_dft,
        est_sp_dft,
        np.array(volume_shape),
        ds.voxel_size,
        threshold=0.5,
        filename=var_spatial_path,
        name="Variance Spatial FSC",
        fmat="",
    )
    all_scores["variance_spatial_fsc"] = float(score_spatial)
    all_scores["variance_fsc"] = float(score_spatial)
    plot_paths["variance_spatial_fsc_plot"] = var_spatial_path

    if hasattr(gt_results, "get_covariance_square_root"):
        cov_sqrt_fourier = gt_results.get_covariance_square_root(contrasted=False)
        gt_fourier_variance = np.sum(np.abs(cov_sqrt_fourier) ** 2, axis=-1)
        u_fourier_all = np.asarray(po.get("u"))
        s_all_var = np.asarray(po.get("s"))
        n_pcs_var = min(20, u_fourier_all.shape[0])
        est_fourier_variance = utils.estimate_variance(u_fourier_all[:n_pcs_var, :], s_all_var[:n_pcs_var])
        var_fourier_path = os.path.join(plots_dir, "fsc_variance_fourier.png")
        _, score_fourier = plot_utils.plot_fsc_new(
            gt_fourier_variance,
            est_fourier_variance,
            np.array(volume_shape),
            ds.voxel_size,
            threshold=0.5,
            filename=var_fourier_path,
            name="Variance Fourier FSC",
            fmat="",
        )
        all_scores["variance_fourier_fsc"] = float(score_fourier)
        plot_paths["variance_fourier_fsc_plot"] = var_fourier_path

    take_n_pcs = max(20, zdim)
    u_real_subset = test_metrics.load_u_real_for_metrics(po, take_n_pcs)
    take_n_pcs_eff = int(u_real_subset.shape[0])
    vol_norm = np.sqrt(np.prod(po.get("volume_shape")))
    u_est_real = np.array(u_real_subset.reshape(take_n_pcs_eff, -1)).T * vol_norm
    s_all = np.asarray(po.get("s"))
    s_est = s_all[:take_n_pcs_eff] / (vol_norm**2)
    variance, rel_var, norm_var = metrics.get_all_variance_scores(
        u_est_real, metric_context["u_gt_real"], metric_context["s_gt_real"]
    )
    all_scores["svd_relative_variance_4"] = _maybe_float(rel_var[4]) if rel_var.size > 4 else None
    all_scores["svd_relative_variance_10"] = _maybe_float(rel_var[10]) if rel_var.size > 10 else None
    all_scores["svd_relative_variance_curve"] = np.asarray(rel_var, dtype=np.float32).tolist()
    all_scores["svd_normalized_variance_curve"] = np.asarray(norm_var, dtype=np.float32).tolist()
    all_scores["svd_variance_score_curve"] = np.asarray(variance, dtype=np.float32).tolist()
    all_scores["eigenvalues"] = np.asarray(s_est, dtype=np.float32).tolist()

    embedding_cache = {}
    if po.has_embedding_key("latent_coords", zdim):
        unsorted_zs = test_metrics.load_unsorted_embedding_component(po, "latent_coords", zdim, cache=embedding_cache)
        _, averaged_variance = metrics.variance_of_zs(unsorted_zs, particle_assignment)
        all_scores[f"embedding_squared_error_{zdim}"] = float(averaged_variance)

        zs_assignment, labels_to_plot = test_metrics.select_state_target_latent_points(
            unsorted_zs=unsorted_zs,
            particle_assignment=particle_assignment,
            preferred_labels=preferred_labels,
            max_points=2,
        )
        latent_points_path = os.path.join(method_root, f"latent_points_z{zdim}.txt")
        np.savetxt(latent_points_path, zs_assignment)
        state_dir = os.path.join(method_root, f"state_z{zdim}")
        cs_parser = compute_state.add_args(argparse.ArgumentParser())
        cs_args = cs_parser.parse_args(
            [
                result_dir,
                "-o",
                state_dir,
                "--latent-points",
                latent_points_path,
                "--save-all-estimates",
            ]
        )
        compute_state.compute_state(cs_args)
        all_scores["state_dir"] = state_dir
        for l_idx, label in enumerate(labels_to_plot):
            gt_map = fourier_transform_utils.get_idft3(gt_results.volumes[label].reshape(volume_shape)).real
            estimate_map = utils.load_mrc(Path(state_dir, f"state{l_idx:03d}.mrc"))
            errors_metrics = metrics.compute_volume_error_metrics_from_gt(
                gt_map,
                estimate_map,
                ds.voxel_size,
                gt_union_binary_mask,
                partial_mask=None,
                normalize_by_map1=True,
            )
            all_scores[f"state_{l_idx}_label"] = int(label)
            all_scores[f"state_{l_idx}_locres_90pct"] = _maybe_float(errors_metrics.get("ninety_pc_locres"))
            all_scores[f"state_{l_idx}_locres_median"] = _maybe_float(errors_metrics.get("median_locres"))

    for entry, suffix in (("contrasts", str(zdim)), ("contrasts_noreg", f"{zdim}_noreg")):
        if po.has_embedding_key(entry, zdim):
            unsorted_contrast = test_metrics.load_unsorted_embedding_component(po, entry, zdim, cache=embedding_cache)
            contrast_abs_error = np.mean(np.abs(gt_contrasts - unsorted_contrast))
            all_scores[f"contrast_abs_error_{suffix}"] = float(contrast_abs_error)

    all_scores.update(
        test_metrics.compute_noise_variance_metrics(
            sim_info.get("noise_variance"),
            po.get("noise_var_used"),
            plots_dir,
            logger,
            dose_indices=sim_info.get("dose_indices"),
            noise_increase_per_tilt=sim_info.get("noise_increase_per_tilt"),
        )
    )
    return test_metrics.normalize_scores_for_json(all_scores), plot_paths


def score_pipeline_output(result_dir: str, method_root: str, gt_results, metric_context: dict, zdim: int) -> dict:
    po = output_module.PipelineOutput(result_dir)
    gt_mean = metric_context["gt_mean"]
    u_gt, s_gt, _ = gt_results.get_vol_svd(contrasted=False)
    u_est = np.asarray(po.get_u(zdim)).T[:, :zdim]
    s_est = np.asarray(po.get("s"), dtype=np.float32)[:zdim]
    mean_est = np.asarray(po.get("mean"))
    variance, rel_var, norm_var = metrics.get_all_variance_scores(u_est, u_gt[:, :zdim], s_gt[:zdim] ** 2)
    mean_error = float(np.linalg.norm(mean_est - gt_mean) / np.linalg.norm(gt_mean))
    pipeline_metrics, pipeline_metric_plots = _compute_pipeline_like_metrics(
        result_dir=result_dir,
        method_root=method_root,
        gt_results=gt_results,
        metric_context=metric_context,
        zdim=zdim,
    )
    return {
        "heterogeneity_method": po.get("heterogeneity_method"),
        "solvar_info": po.get("solvar_info") if "solvar_info" in po.keys() else None,
        "rel_var_mean": float(np.mean(rel_var)),
        "rel_var_per_pc": np.asarray(rel_var, dtype=np.float32).tolist(),
        "variance_score_per_pc": np.asarray(variance, dtype=np.float32).tolist(),
        "norm_var_per_pc": np.asarray(norm_var, dtype=np.float32).tolist(),
        "s_est": s_est.tolist(),
        "s_gt": np.asarray(s_gt[:zdim] ** 2, dtype=np.float32).tolist(),
        "mean_error": mean_error,
        "pipeline_metrics": pipeline_metrics,
        "pipeline_metric_plots": pipeline_metric_plots,
        "result_dir": result_dir,
    }


def _merge_images_horizontally(image_paths: list[str], out_path: str) -> str | None:
    existing = [p for p in image_paths if os.path.isfile(p)]
    if not existing:
        return None
    images = [Image.open(p).convert("RGB") for p in existing]
    target_h = max(im.size[1] for im in images)
    resized = []
    for im in images:
        if im.size[1] == target_h:
            resized.append(im)
            continue
        new_w = int(round(im.size[0] * target_h / im.size[1]))
        resized.append(im.resize((new_w, target_h), Image.Resampling.LANCZOS))
    canvas = Image.new("RGB", (sum(im.size[0] for im in resized), target_h), color=(255, 255, 255))
    x = 0
    for im in resized:
        canvas.paste(im, (x, 0))
        x += im.size[0]
    canvas.save(out_path)
    return out_path


def _merge_images_vertically(image_paths: list[str], out_path: str) -> str | None:
    existing = [p for p in image_paths if p and os.path.isfile(p)]
    if not existing:
        return None
    images = [Image.open(p).convert("RGB") for p in existing]
    target_w = max(im.size[0] for im in images)
    resized = []
    for im in images:
        if im.size[0] == target_w:
            resized.append(im)
            continue
        new_h = int(round(im.size[1] * target_w / im.size[0]))
        resized.append(im.resize((target_w, new_h), Image.Resampling.LANCZOS))
    canvas = Image.new("RGB", (target_w, sum(im.size[1] for im in resized)), color=(255, 255, 255))
    y = 0
    for im in resized:
        canvas.paste(im, (0, y))
        y += im.size[1]
    canvas.save(out_path)
    return out_path


def write_comparison_plots(output_root: str, scores: dict, zdim: int) -> dict:
    plot_dir = os.path.join(output_root, "comparison_plots")
    os.makedirs(plot_dir, exist_ok=True)

    methods = [method for method in METHOD_ORDER if method in scores]
    labels = [METHOD_LABELS[method] for method in methods]
    colors = [METHOD_COLORS[method] for method in methods]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    width = 0.8 / max(len(methods), 1)
    center_offsets = (np.arange(len(methods)) - (len(methods) - 1) / 2.0) * width
    for offset, method, label, color in zip(center_offsets, methods, labels, colors):
        rel_var_per_pc = np.asarray(scores[method]["rel_var_per_pc"], dtype=np.float32)
        x = np.arange(1, rel_var_per_pc.size + 1)
        axes[0].bar(
            x + offset,
            rel_var_per_pc,
            width=width,
            label=label,
            color=color,
            alpha=0.85,
        )
    axes[0].set_xlabel("PC")
    axes[0].set_ylabel("RelVar")
    axes[0].set_ylim(0.0, 1.05)
    axes[0].set_title("Per-PC Relative Variance")
    axes[0].legend(loc="best")

    s_gt = np.asarray(scores[methods[0]]["s_gt"], dtype=np.float32)
    axes[1].plot(np.arange(1, s_gt.size + 1), s_gt, "k--", linewidth=2, label="GT")
    markers = ["o", "s", "^", "d", "v"]
    for marker, method, label, color in zip(markers, methods, labels, colors):
        s_est = np.asarray(scores[method]["s_est"], dtype=np.float32)
        axes[1].plot(np.arange(1, s_est.size + 1), s_est, marker=marker, color=color, label=label)
    axes[1].set_yscale("log")
    axes[1].set_xlabel("PC")
    axes[1].set_ylabel("Eigenvalue")
    axes[1].set_title("Eigenvalues")
    axes[1].legend(loc="best")

    relvar_vals = [scores[m]["rel_var_mean"] for m in methods]
    mean_err_vals = [scores[m]["mean_error"] for m in methods]
    axes[2].bar(np.arange(len(methods)), relvar_vals, color=colors, alpha=0.85)
    axes[2].set_xticks(np.arange(len(methods)), labels)
    axes[2].set_ylabel("Mean RelVar")
    axes[2].set_ylim(0.0, 1.05)
    axes[2].set_title("Overall RelVar")
    ax2 = axes[2].twinx()
    ax2.plot(np.arange(len(methods)), mean_err_vals, "ko--", linewidth=1.5)
    ax2.set_ylabel("Mean Relative Error")
    ax2.set_ylim(0.0, max(mean_err_vals + [1e-3]) * 1.3)

    plt.tight_layout()
    metrics_plot = os.path.join(plot_dir, "metrics_comparison.png")
    plt.savefig(metrics_plot, dpi=150, bbox_inches="tight")
    plt.close(fig)

    summary_images = [
        os.path.join(scores[method]["result_dir"], "output", "plots", "pipeline_summary.png") for method in methods
    ]
    summary_row = _merge_images_horizontally(summary_images, os.path.join(plot_dir, "pipeline_summaries.png"))

    pc_images = [
        os.path.join(scores[method]["result_dir"], "output", "plots", "principal_component_space_analysis.png")
        for method in methods
    ]
    pc_row = _merge_images_horizontally(pc_images, os.path.join(plot_dir, "pc_space_comparison.png"))

    combined = _merge_images_vertically(
        [summary_row, pc_row, metrics_plot],
        os.path.join(plot_dir, "comparison_combined.png"),
    )
    return {
        "metrics_plot": metrics_plot,
        "summary_row": summary_row,
        "pc_row": pc_row,
        "combined_plot": combined,
    }
