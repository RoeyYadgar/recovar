"""Simulate the CryoBench PDB multi-class datasets used by ``solvar_no_contrast_benchmark.py``.

Ported from ``scripts/prepare_cryobench_pdb_multiclass_relion_parity_benchmark.py``, which dev2 removed with the EM
code (162dc9477; last version 7f383c0fb). Function bodies are unchanged except that ``prepare_benchmark`` no longer
writes the RELION reference class maps (``reference_*``, ``reference_init_classes_relion.star``) or takes
``init_radius``, which only fed them.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from recovar import utils
from recovar.core import fourier_transform_utils as ftu
from recovar.output.output import mkdir_safe
from recovar.simulation import simulate_scattering_potential as ssp
from recovar.simulation import simulator
from recovar.simulation.trajectory_generation import compute_bfactor_scaling

logger = logging.getLogger(__name__)


def _pdb_files(pdb_dir: Path) -> list[Path]:
    files = sorted(path for path in pdb_dir.glob("*.pdb") if not path.name.startswith("."))
    if not files:
        raise ValueError(f"No .pdb files found in {pdb_dir}")
    return files


def _volume_prefix(output_dir: Path) -> Path:
    return output_dir / "pdb_volumes" / "vol"


def _generate_volumes_from_pdbs(
    pdb_dir: Path,
    output_dir: Path,
    *,
    grid_size: int,
    voxel_size: float,
    pdb_bfactor: float,
    force: bool,
) -> tuple[Path, list[dict]]:
    pdbs = _pdb_files(pdb_dir)
    prefix = _volume_prefix(output_dir)
    volume_dir = prefix.parent
    mkdir_safe(str(volume_dir))

    expected = [Path(f"{prefix}{idx:04d}.mrc") for idx in range(len(pdbs))]
    if not force and all(path.exists() for path in expected):
        logger.info("Reusing %d existing PDB volumes under %s", len(pdbs), volume_dir)
    else:
        scaling = compute_bfactor_scaling((grid_size, grid_size, grid_size), voxel_size, pdb_bfactor)
        for idx, pdb_path in enumerate(pdbs):
            out_path = Path(f"{prefix}{idx:04d}.mrc")
            logger.info("Generating volume %03d/%03d from %s", idx + 1, len(pdbs), pdb_path)
            ft_mol = ssp.generate_molecule_spectrum_from_pdb_id(
                str(pdb_path),
                voxel_size=voxel_size,
                grid_size=grid_size,
                force_symmetry=True,
            )
            ft_mol = ft_mol.reshape((grid_size, grid_size, grid_size)) * scaling
            vol = np.real(ftu.get_idft3(jnp.asarray(ft_mol))).astype(np.float32)
            utils.write_mrc(str(out_path), vol, voxel_size=voxel_size)

    manifest = [
        {
            "class_index": idx,
            "class_number": idx + 1,
            "pdb_path": str(pdb_path),
            "volume_path": str(expected[idx]),
        }
        for idx, pdb_path in enumerate(pdbs)
    ]
    with (output_dir / "class_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return prefix, manifest


def _required_dataset_files(output_dir: Path, grid_size: int) -> list[Path]:
    return [
        output_dir / "particles.star",
        output_dir / f"particles.{grid_size}.mrcs",
        output_dir / "poses.pkl",
        output_dir / "ctf.pkl",
        output_dir / "simulation_info.pkl",
    ]


def prepare_benchmark(
    output_dir: Path,
    *,
    pdb_dir: Path,
    n_images: int,
    grid_size: int,
    voxel_size: float | None,
    noise_level: float,
    pdb_bfactor: float,
    relion_normalize: bool,
    streaming_mmap: bool,
    streaming_chunk_size: int,
    disc_type: str,
    seed: int,
    force_volumes: bool,
) -> None:
    if n_images <= 0:
        raise ValueError(f"n_images must be positive, got {n_images}")
    if grid_size <= 0:
        raise ValueError(f"grid_size must be positive, got {grid_size}")
    if voxel_size is None:
        voxel_size = 4.25 * 128 / grid_size

    mkdir_safe(str(output_dir))
    np.random.seed(seed)
    volume_prefix, manifest = _generate_volumes_from_pdbs(
        pdb_dir,
        output_dir,
        grid_size=grid_size,
        voxel_size=voxel_size,
        pdb_bfactor=pdb_bfactor,
        force=force_volumes,
    )
    n_classes = len(manifest)

    required = _required_dataset_files(output_dir, grid_size)
    if not all(path.exists() for path in required):
        logger.info(
            "Generating particles: output=%s classes=%d n_images=%d grid=%d noise=%.4g relion_normalize=%s streaming=%s disc_type=%s",
            output_dir,
            n_classes,
            n_images,
            grid_size,
            noise_level,
            relion_normalize,
            streaming_mmap,
            disc_type,
        )
        simulator.generate_synthetic_dataset(
            str(output_dir),
            voxel_size,
            str(volume_prefix),
            n_images,
            grid_size=grid_size,
            volume_distribution=np.full(n_classes, 1.0 / float(n_classes), dtype=np.float64),
            dataset_params_option="uniform",
            noise_level=noise_level,
            noise_model="white",
            put_extra_particles=False,
            percent_outliers=0.0,
            volume_radius=0.7,
            trailing_zero_format_in_vol_name=True,
            noise_scale_std=0.0,
            contrast_std=0.0,
            disc_type=disc_type,
            n_tilts=-1,
            image_dtype=np.float32,
            outlier_file_input=None,
            relion_normalize=relion_normalize,
            streaming_mmap=streaming_mmap,
            streaming_chunk_size=streaming_chunk_size,
        )
    else:
        logger.info("Reusing existing dataset files in %s", output_dir)

    sim_info_path = output_dir / "simulation_info.pkl"
    sim_info = utils.pickle_load(sim_info_path)
    sim_info["cryobench_pdb_multiclass_generation"] = {
        "source": "recovar.simulation.simulate_scattering_potential.generate_molecule_spectrum_from_pdb_id",
        "pdb_dir": str(pdb_dir),
        "n_classes": n_classes,
        "grid_size": grid_size,
        "voxel_size": voxel_size,
        "noise_level": noise_level,
        "pdb_bfactor": pdb_bfactor,
        "seed": seed,
        "disc_type": disc_type,
        "class_manifest": manifest,
    }
    utils.pickle_dump(sim_info, sim_info_path)

    with (output_dir / "generation_config.json").open("w", encoding="utf-8") as f:
        json.dump(sim_info["cryobench_pdb_multiclass_generation"], f, indent=2)
    logger.info("Benchmark ready at %s", output_dir)
