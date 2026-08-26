"""Deterministic, leakage-safe dataset generation."""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .materials import MATERIAL_MODEL_VERSION
from .measurement import MeasurementParameters, apply_measurement_model, sample_measurement_parameters
from .perturbations import STATE_NAMES, create_state
from .tmm import reflectance_transmittance


GENERATOR_VERSION = "0.1.0"


@dataclass(frozen=True)
class DatasetConfig:
    output_dir: str
    layer_counts: tuple[int, ...] = (8, 10, 12, 14, 20)
    base_designs_per_layer_count: int = 2000
    thickness_min_nm: float = 40.0
    thickness_max_nm: float = 200.0
    wavelength_min_nm: float = 400.0
    wavelength_max_nm: float = 700.0
    wavelength_step_nm: float = 1.0
    material_model: str = "dispersive"
    seed: int = 20260825
    shard_size: int = 2500
    noise_mode: str = "sampled"

    @classmethod
    def from_json(cls, path: str | Path) -> "DatasetConfig":
        values = json.loads(Path(path).read_text(encoding="utf-8"))
        values["layer_counts"] = tuple(values["layer_counts"])
        return cls(**values)

    def validate(self) -> None:
        if not self.layer_counts or any(n <= 0 or n % 2 for n in self.layer_counts):
            raise ValueError("layer_counts must contain positive even integers")
        if self.base_designs_per_layer_count <= 0 or self.shard_size <= 0:
            raise ValueError("Dataset and shard sizes must be positive")
        if self.thickness_min_nm <= 0 or self.thickness_max_nm <= self.thickness_min_nm:
            raise ValueError("Invalid thickness bounds")
        if self.wavelength_step_nm <= 0 or self.wavelength_max_nm <= self.wavelength_min_nm:
            raise ValueError("Invalid wavelength grid")
        if self.noise_mode not in {"none", "sampled"}:
            raise ValueError("noise_mode must be 'none' or 'sampled'")


def _split_for_base(base_index: int, total: int, rng: np.random.Generator) -> list[str]:
    order = rng.permutation(total)
    n_train = int(round(0.70 * total))
    n_valid = int(round(0.15 * total))
    labels = np.empty(total, dtype=object)
    labels[order[:n_train]] = "train"
    labels[order[n_train : n_train + n_valid]] = "validation"
    labels[order[n_train + n_valid :]] = "test"
    return labels.tolist()


def _seed(master: int, *parts: int) -> int:
    payload = ":".join(map(str, (master, *parts))).encode()
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "little")


class _ShardWriter:
    def __init__(self, directory: Path, wavelength_nm: np.ndarray, shard_size: int):
        self.directory = directory
        self.wavelength_nm = wavelength_nm.astype(np.float64)
        self.shard_size = shard_size
        self.clean: list[np.ndarray] = []
        self.observed: list[np.ndarray] = []
        self.transmittance: list[np.ndarray] = []
        self.sample_ids: list[str] = []
        self.index = 0

    def add(self, sample_id: str, clean: np.ndarray, observed: np.ndarray, trans: np.ndarray) -> tuple[int, int]:
        shard_index, row_index = self.index, len(self.clean)
        self.sample_ids.append(sample_id)
        self.clean.append(clean.astype(np.float32))
        self.observed.append(observed.astype(np.float32))
        self.transmittance.append(trans.astype(np.float32))
        if len(self.clean) >= self.shard_size:
            self.flush()
        return shard_index, row_index

    def flush(self) -> None:
        if not self.clean:
            return
        path = self.directory / f"spectra_{self.index:05d}.npz"
        np.savez_compressed(
            path,
            wavelength_nm=self.wavelength_nm,
            sample_id=np.asarray(self.sample_ids),
            reflectance_clean=np.stack(self.clean),
            reflectance_observed=np.stack(self.observed),
            transmittance_clean=np.stack(self.transmittance),
        )
        self.clean.clear(); self.observed.clear(); self.transmittance.clear(); self.sample_ids.clear()
        self.index += 1


def generate_dataset(config: DatasetConfig) -> dict[str, object]:
    """Generate a dataset and return its manifest dictionary."""
    config.validate()
    output = Path(config.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    spectra_dir = output / "spectra"
    spectra_dir.mkdir(exist_ok=True)
    wavelength = np.arange(
        config.wavelength_min_nm,
        config.wavelength_max_nm + 0.5 * config.wavelength_step_nm,
        config.wavelength_step_nm,
    )
    writer = _ShardWriter(spectra_dir, wavelength, config.shard_size)
    metadata_path = output / "metadata.csv"
    fields = [
        "sample_id", "base_design_id", "split", "seed_geometry", "seed_state", "seed_noise",
        "n_layers", "nominal_thicknesses_nm", "perturbed_thicknesses_nm", "state_label",
        "state_name", "perturbation_signed", "perturbation_absolute", "high_index_scale",
        "environmental_index", "noise_sigma", "wavelength_shift_nm", "resolution_sigma_nm",
        "gain_error", "spectrum_shard", "spectrum_row", "material_model", "generator_version"
    ]
    class_counts = {name: 0 for name in STATE_NAMES}
    split_counts = {name: 0 for name in ("train", "validation", "test")}
    max_energy_error = 0.0
    sample_count = 0

    with metadata_path.open("w", newline="", encoding="utf-8") as handle:
        csv_writer = csv.DictWriter(handle, fieldnames=fields)
        csv_writer.writeheader()
        for n_layers in config.layer_counts:
            split_rng = np.random.default_rng(_seed(config.seed, n_layers, 999))
            splits = _split_for_base(0, config.base_designs_per_layer_count, split_rng)
            for base_index in range(config.base_designs_per_layer_count):
                seed_geometry = _seed(config.seed, n_layers, base_index, 0)
                geometry_rng = np.random.default_rng(seed_geometry)
                nominal = geometry_rng.uniform(
                    config.thickness_min_nm, config.thickness_max_nm, n_layers
                )
                base_id = f"N{n_layers:02d}_B{base_index:06d}"
                for state_label, state_name in enumerate(STATE_NAMES):
                    seed_state = _seed(config.seed, n_layers, base_index, state_label, 1)
                    state = create_state(state_label, nominal, np.random.default_rng(seed_state))
                    clean, trans = reflectance_transmittance(
                        state.thicknesses_nm,
                        wavelength,
                        material_model=config.material_model,
                        high_index_scale=state.high_index_scale,
                        incident_index=state.environmental_index,
                        substrate_index=state.environmental_index,
                    )
                    max_energy_error = max(max_energy_error, float(np.max(np.abs(clean + trans - 1.0))))
                    seed_noise = _seed(config.seed, n_layers, base_index, state_label, 2)
                    noise_rng = np.random.default_rng(seed_noise)
                    params = (
                        sample_measurement_parameters(noise_rng)
                        if config.noise_mode == "sampled"
                        else MeasurementParameters(0.0, 0.0, 0.0, 0.0)
                    )
                    observed = apply_measurement_model(clean, wavelength, params, noise_rng)
                    sample_id = f"{base_id}_S{state_label}"
                    shard, row = writer.add(sample_id, clean, observed, trans)
                    csv_writer.writerow({
                        "sample_id": sample_id,
                        "base_design_id": base_id,
                        "split": splits[base_index],
                        "seed_geometry": seed_geometry,
                        "seed_state": seed_state,
                        "seed_noise": seed_noise,
                        "n_layers": n_layers,
                        "nominal_thicknesses_nm": json.dumps(nominal.tolist(), separators=(",", ":")),
                        "perturbed_thicknesses_nm": json.dumps(state.thicknesses_nm.tolist(), separators=(",", ":")),
                        "state_label": state_label,
                        "state_name": state_name,
                        "perturbation_signed": state.perturbation_signed,
                        "perturbation_absolute": state.perturbation_absolute,
                        "high_index_scale": state.high_index_scale,
                        "environmental_index": state.environmental_index,
                        "noise_sigma": params.noise_sigma,
                        "wavelength_shift_nm": params.wavelength_shift_nm,
                        "resolution_sigma_nm": params.resolution_sigma_nm,
                        "gain_error": params.gain_error,
                        "spectrum_shard": f"spectra/spectra_{shard:05d}.npz",
                        "spectrum_row": row,
                        "material_model": config.material_model,
                        "generator_version": GENERATOR_VERSION,
                    })
                    class_counts[state_name] += 1
                    split_counts[splits[base_index]] += 1
                    sample_count += 1
    writer.flush()

    manifest = {
        "generator_version": GENERATOR_VERSION,
        "material_formula_version": MATERIAL_MODEL_VERSION,
        "configuration": asdict(config),
        "wavelength_points": int(len(wavelength)),
        "sample_count": sample_count,
        "class_counts": class_counts,
        "split_counts": split_counts,
        "maximum_energy_conservation_error": max_energy_error,
        "metadata_file": "metadata.csv",
        "spectra_directory": "spectra",
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest

