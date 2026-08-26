"""Post-generation quality-control checks."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def validate_dataset(dataset_dir: str | Path, energy_tolerance: float = 1e-6) -> dict[str, object]:
    root = Path(dataset_dir)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    with (root / "metadata.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    errors: list[str] = []
    if len(rows) != manifest["sample_count"]:
        errors.append("Metadata row count differs from manifest sample count")
    ids = [row["sample_id"] for row in rows]
    if len(ids) != len(set(ids)):
        errors.append("Duplicate sample_id values detected")
    groups: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        groups[row["base_design_id"]].add(row["split"])
    leaked = [key for key, splits in groups.items() if len(splits) != 1]
    if leaked:
        errors.append(f"Base-design leakage detected in {len(leaked)} groups")
    class_counts = Counter(row["state_name"] for row in rows)
    if len(set(class_counts.values())) != 1:
        errors.append("State classes are not exactly balanced")
    max_energy_error = 0.0
    loaded_samples = 0
    for shard in sorted((root / "spectra").glob("spectra_*.npz")):
        with np.load(shard) as data:
            clean = data["reflectance_clean"]
            observed = data["reflectance_observed"]
            trans = data["transmittance_clean"]
            loaded_samples += len(clean)
            if not all(np.isfinite(x).all() for x in (clean, observed, trans)):
                errors.append(f"Nonfinite value in {shard.name}")
            if clean.min() < -energy_tolerance or clean.max() > 1.0 + energy_tolerance:
                errors.append(f"Reflectance outside physical bounds in {shard.name}")
            if observed.min() < 0.0 or observed.max() > 1.0:
                errors.append(f"Observed reflectance outside clipped bounds in {shard.name}")
            max_energy_error = max(max_energy_error, float(np.max(np.abs(clean + trans - 1.0))))
    if loaded_samples != len(rows):
        errors.append("Spectral sample count differs from metadata count")
    if max_energy_error > energy_tolerance:
        errors.append(f"Energy-conservation error {max_energy_error:.3e} exceeds tolerance")
    report = {
        "passed": not errors,
        "errors": errors,
        "sample_count": len(rows),
        "base_design_count": len(groups),
        "class_counts": dict(class_counts),
        "maximum_energy_conservation_error": max_energy_error,
    }
    (root / "qc_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
