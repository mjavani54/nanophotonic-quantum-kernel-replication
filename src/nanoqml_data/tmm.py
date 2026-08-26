"""Vectorized normal-incidence characteristic-matrix solver."""

from __future__ import annotations

import numpy as np

from .materials import layer_indices


def reflectance_transmittance(
    thicknesses_nm: np.ndarray,
    wavelength_nm: np.ndarray,
    *,
    material_model: str = "dispersive",
    high_index_scale: float = 1.0,
    incident_index: float = 1.0,
    substrate_index: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Calculate reflectance and transmittance for an alternating H/L stack."""
    d = np.asarray(thicknesses_nm, dtype=float)
    wl = np.asarray(wavelength_nm, dtype=float)
    if d.ndim != 1 or len(d) == 0:
        raise ValueError("thicknesses_nm must be a nonempty 1-D array")
    if wl.ndim != 1 or len(wl) < 2 or np.any(wl <= 0):
        raise ValueError("wavelength_nm must be a positive 1-D grid")
    if np.any(d <= 0):
        raise ValueError("All thicknesses must be positive")
    if incident_index <= 0 or substrate_index <= 0:
        raise ValueError("Boundary refractive indices must be positive")

    eta = layer_indices(wl, len(d), material_model, high_index_scale)
    m11 = np.ones_like(wl, dtype=complex)
    m12 = np.zeros_like(wl, dtype=complex)
    m21 = np.zeros_like(wl, dtype=complex)
    m22 = np.ones_like(wl, dtype=complex)

    for thickness, n_i in zip(d, eta):
        delta = 2.0 * np.pi * n_i * thickness / wl
        c = np.cos(delta)
        s = np.sin(delta)
        a11, a12 = c, 1j * s / n_i
        a21, a22 = 1j * n_i * s, c
        m11, m12, m21, m22 = (
            m11 * a11 + m12 * a21,
            m11 * a12 + m12 * a22,
            m21 * a11 + m22 * a21,
            m21 * a12 + m22 * a22,
        )

    denominator = (
        incident_index * m11
        + incident_index * substrate_index * m12
        + m21
        + substrate_index * m22
    )
    numerator = (
        incident_index * m11
        + incident_index * substrate_index * m12
        - m21
        - substrate_index * m22
    )
    r = numerator / denominator
    t = 2.0 * incident_index / denominator
    reflectance = np.abs(r) ** 2
    transmittance = (substrate_index / incident_index) * np.abs(t) ** 2
    return np.real_if_close(reflectance).real, np.real_if_close(transmittance).real

