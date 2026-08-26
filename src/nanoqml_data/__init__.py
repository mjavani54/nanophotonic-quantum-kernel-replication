"""Nanophotonic quantum-kernel dataset generation package."""

from .dataset import DatasetConfig, generate_dataset
from .tmm import reflectance_transmittance

__all__ = ["DatasetConfig", "generate_dataset", "reflectance_transmittance"]
