"""Controlled nanophotonic state perturbations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


STATE_NAMES = (
    "nominal",
    "systematic_thickness_bias",
    "random_fabrication_disorder",
    "material_index_drift",
    "environmental_index_change",
)


@dataclass(frozen=True)
class PerturbedState:
    state_label: int
    state_name: str
    thicknesses_nm: np.ndarray
    perturbation_signed: float
    perturbation_absolute: float
    high_index_scale: float = 1.0
    environmental_index: float = 1.0


def _signed_uniform(rng: np.random.Generator, lower: float, upper: float) -> float:
    value = float(rng.uniform(lower, upper))
    return value if rng.random() < 0.5 else -value


def create_state(
    state_label: int, nominal_thicknesses_nm: np.ndarray, rng: np.random.Generator
) -> PerturbedState:
    """Create one state using the frozen Version 1.1 in-distribution ranges."""
    d = np.asarray(nominal_thicknesses_nm, dtype=float)
    if state_label == 0:
        return PerturbedState(0, STATE_NAMES[0], d.copy(), 0.0, 0.0)
    if state_label == 1:
        epsilon = _signed_uniform(rng, 0.005, 0.05)
        return PerturbedState(1, STATE_NAMES[1], d * (1.0 + epsilon), epsilon, abs(epsilon))
    if state_label == 2:
        sigma = float(rng.uniform(0.005, 0.05))
        xi = np.clip(rng.normal(0.0, sigma, len(d)), -3.0 * sigma, 3.0 * sigma)
        xi -= xi.mean()
        return PerturbedState(2, STATE_NAMES[2], d * (1.0 + xi), sigma, sigma)
    if state_label == 3:
        epsilon = _signed_uniform(rng, 0.001, 0.02)
        return PerturbedState(
            3, STATE_NAMES[3], d.copy(), epsilon, abs(epsilon), high_index_scale=1.0 + epsilon
        )
    if state_label == 4:
        delta_n = float(rng.uniform(0.002, 0.10))
        return PerturbedState(
            4, STATE_NAMES[4], d.copy(), delta_n, delta_n, environmental_index=1.0 + delta_n
        )
    raise ValueError(f"state_label must be in [0, 4], got {state_label}")

