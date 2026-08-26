"""Refractive-index models used by the multilayer simulator.

The dispersive formulas are deterministic, lossless reference models for the
400--700 nm study window.  They model fused silica (Malitson form) and a
high-index TiO2 reference (DeVore-type form).  The exact formula identifiers
are persisted with every generated dataset.
"""

from __future__ import annotations

import numpy as np


MATERIAL_MODEL_VERSION = "sio2_malitson__tio2_devore_reference_v1"


def silica_n(wavelength_nm: np.ndarray) -> np.ndarray:
    """Fused-silica refractive index; wavelength is in nm."""
    lam_um = np.asarray(wavelength_nm, dtype=float) / 1000.0
    lam2 = lam_um**2
    n2 = (
        1.0
        + 0.6961663 * lam2 / (lam2 - 0.0684043**2)
        + 0.4079426 * lam2 / (lam2 - 0.1162414**2)
        + 0.8974794 * lam2 / (lam2 - 9.896161**2)
    )
    return np.sqrt(n2)


def tio2_n(wavelength_nm: np.ndarray) -> np.ndarray:
    """Lossless high-index TiO2 reference; wavelength is in nm."""
    lam_um = np.asarray(wavelength_nm, dtype=float) / 1000.0
    n2 = 5.913 + 0.2441 / (lam_um**2 - 0.0803)
    return np.sqrt(n2)


def layer_indices(
    wavelength_nm: np.ndarray,
    n_layers: int,
    model: str = "dispersive",
    high_index_scale: float = 1.0,
) -> np.ndarray:
    """Return an array shaped ``(n_layers, n_wavelengths)`` for an H/L stack."""
    wavelength_nm = np.asarray(wavelength_nm, dtype=float)
    if n_layers <= 0:
        raise ValueError("n_layers must be positive")
    if model == "constant_validation":
        high = np.full_like(wavelength_nm, 2.40) * high_index_scale
        low = np.full_like(wavelength_nm, 1.46)
    elif model == "dispersive":
        high = tio2_n(wavelength_nm) * high_index_scale
        low = silica_n(wavelength_nm)
    else:
        raise ValueError(f"Unknown material model: {model}")
    return np.stack([high if i % 2 == 0 else low for i in range(n_layers)])

