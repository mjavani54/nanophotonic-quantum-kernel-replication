"""Synthetic spectrometer degradation applied identically across state classes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MeasurementParameters:
    noise_sigma: float
    wavelength_shift_nm: float
    resolution_sigma_nm: float
    gain_error: float


def sample_measurement_parameters(rng: np.random.Generator) -> MeasurementParameters:
    return MeasurementParameters(
        noise_sigma=float(rng.choice([0.0, 0.0025, 0.005, 0.01, 0.02])),
        wavelength_shift_nm=float(rng.uniform(-1.5, 1.5)),
        resolution_sigma_nm=float(rng.choice([0.0, 0.5, 1.0, 2.0])),
        gain_error=float(rng.normal(0.0, rng.choice([0.0, 0.005, 0.01]))),
    )


def _gaussian_kernel(sigma_samples: float) -> np.ndarray:
    if sigma_samples <= 0:
        return np.array([1.0])
    radius = max(1, int(np.ceil(4.0 * sigma_samples)))
    x = np.arange(-radius, radius + 1, dtype=float)
    kernel = np.exp(-0.5 * (x / sigma_samples) ** 2)
    return kernel / kernel.sum()


def apply_measurement_model(
    reflectance: np.ndarray,
    wavelength_nm: np.ndarray,
    params: MeasurementParameters,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply resolution, wavelength, gain, and detector errors in that order."""
    r = np.asarray(reflectance, dtype=float)
    wl = np.asarray(wavelength_nm, dtype=float)
    step = float(np.median(np.diff(wl)))
    kernel = _gaussian_kernel(params.resolution_sigma_nm / step)
    degraded = np.convolve(r, kernel, mode="same") if len(kernel) > 1 else r.copy()
    degraded = np.interp(
        wl + params.wavelength_shift_nm, wl, degraded, left=degraded[0], right=degraded[-1]
    )
    degraded *= 1.0 + params.gain_error
    if params.noise_sigma > 0:
        degraded += rng.normal(0.0, params.noise_sigma, len(degraded))
    return np.clip(degraded, 0.0, 1.0)

