"""Matched classical/quantum kernel screening on paired difference spectra."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .analysis import _balanced_indices, _imports, _metrics, load_dataset
from .paired_analysis import build_pairs, make_representation
from .quantum_kernel import (
    FEATURE_MAPS, feature_map_states, kernel_diagnostics, quantum_kernel, resource_estimate,
)


SCREENING_VERSION = "0.4.1"


@dataclass(frozen=True)
class QuantumScreeningConfig:
    dataset_dir: str
    output_dir: str
    seed: int = 20260825
    pca_fit_cap: int = 10000
    qubit_counts: tuple[int, ...] = (4, 6, 8, 10)
    depths: tuple[int, ...] = (1, 2)
    feature_maps: tuple[str, ...] = FEATURE_MAPS
    training_sizes: tuple[int, ...] = (40, 100, 250, 500)
    repeats: int = 5
    validation_cap: int = 400
    test_cap: int = 400
    svc_c: float = 10.0

    @classmethod
    def from_json(cls, path: str | Path) -> "QuantumScreeningConfig":
        values = json.loads(Path(path).read_text(encoding="utf-8"))
        for key in ("qubit_counts", "depths", "feature_maps", "training_sizes"):
            values[key] = tuple(values[key])
        return cls(**values)

    def validate(self) -> None:
        if not self.qubit_counts or min(self.qubit_counts) < 1 or max(self.qubit_counts) > 14:
            raise ValueError("qubit_counts must lie between 1 and 14")
        if not self.depths or min(self.depths) < 1:
            raise ValueError("depths must be positive")
        if set(self.feature_maps) - set(FEATURE_MAPS):
            raise ValueError(f"Unknown feature maps: {set(self.feature_maps) - set(FEATURE_MAPS)}")
        if any(size < 4 for size in self.training_sizes):
            raise ValueError("training_sizes must contain at least four samples")
        if min(self.repeats, self.validation_cap, self.test_cap, self.pca_fit_cap) <= 0:
            raise ValueError("caps and repeats must be positive")


def _preprocess(
    raw: np.ndarray, y: np.ndarray, train_idx: np.ndarray, fit_cap: int, seed: int,
    libs: dict[str, Any]
) -> tuple[np.ndarray, dict[str, Any]]:
    chosen = _balanced_indices(y, train_idx, min(fit_cap, len(train_idx)), seed)
    scaler = libs["StandardScaler"]().fit(raw[chosen])
    scaled_fit = scaler.transform(raw[chosen])
    full_pca = libs["PCA"](svd_solver="full").fit(scaled_fit)
    cumulative = np.cumsum(full_pca.explained_variance_ratio_)
    pca99 = int(np.searchsorted(cumulative, 0.99) + 1)
    pca = libs["PCA"](n_components=pca99, svd_solver="full").fit(scaled_fit)
    transformed = pca.transform(scaler.transform(raw)).astype(np.float64)
    return transformed, {
        "input_dimensions": int(raw.shape[1]), "pca99": pca99,
        "fit_samples": int(len(chosen)),
        "participation_ratio": float(
            full_pca.explained_variance_.sum() ** 2 /
            np.square(full_pca.explained_variance_).sum()
        ),
    }


def _svc_precomputed(c: float, libs: dict[str, Any]) -> Any:
    return libs["SVC"](C=c, kernel="precomputed", cache_size=2048)


def _rbf_svc(c: float, libs: dict[str, Any]) -> Any:
    return libs["SVC"](C=c, kernel="rbf", gamma="scale", cache_size=2048)


def _evaluate_quantum(
    train_states: np.ndarray, eval_states: np.ndarray, y_train: np.ndarray,
    y_eval: np.ndarray, c: float, libs: dict[str, Any]
) -> tuple[dict[str, float], np.ndarray, np.ndarray, np.ndarray]:
    k_train = quantum_kernel(train_states)
    k_eval = quantum_kernel(eval_states, train_states)
    estimator = _svc_precomputed(c, libs).fit(k_train, y_train)
    pred = estimator.predict(k_eval)
    return _metrics(y_eval, pred, libs), pred, k_train, k_eval


def run_quantum_screening(config: QuantumScreeningConfig) -> dict[str, Any]:
    config.validate()
    libs = _imports()
    plt, pd = libs["plt"], libs["pd"]
    output = Path(config.output_dir).resolve()
    tables, figures = output / "tables", output / "figures"
    tables.mkdir(parents=True, exist_ok=True); figures.mkdir(parents=True, exist_ok=True)

    spectra, _, metadata = load_dataset(config.dataset_dir)
    reference, observed, y, pairs = build_pairs(spectra, metadata)
    splits = pairs["split"].astype(str).to_numpy()
    layers = pairs["n_layers"].to_numpy(dtype=int)
    train_idx = np.flatnonzero(splits == "train")
    validation_idx = np.flatnonzero(splits == "validation")
    test_idx = np.flatnonzero(splits == "test")
    if min(len(train_idx), len(validation_idx), len(test_idx)) == 0:
        raise ValueError("Quantum screening requires train, validation, and test pairs")

    difference_raw = make_representation(reference, observed, "difference")
    phase_raw = make_representation(reference, observed, "phase_fourier")
    difference, difference_summary = _preprocess(
        difference_raw, y, train_idx, config.pca_fit_cap, config.seed + 1, libs
    )
    phase, phase_summary = _preprocess(
        phase_raw, y, train_idx, config.pca_fit_cap, config.seed + 2, libs
    )
    (tables / "quantum_preprocessing.json").write_text(json.dumps({
        "difference": difference_summary, "phase_fourier": phase_summary
    }, indent=2), encoding="utf-8")

    rows: list[dict[str, Any]] = []
    diagnostics_rows: list[dict[str, Any]] = []
    max_size = max(config.training_sizes)
    for repeat in range(config.repeats):
        train_pool = _balanced_indices(y, train_idx, min(max_size, len(train_idx)), config.seed + 1000 + repeat)
        validation_pool = _balanced_indices(
            y, validation_idx, min(config.validation_cap, len(validation_idx)), config.seed + 2000 + repeat
        )

        # Strong full-PCA RBF and dimension-matched RBF baselines use the exact same samples.
        for size in config.training_sizes:
            if size > len(train_pool):
                continue
            selected = _balanced_indices(y, train_pool, size, config.seed + 3000 + repeat * 100 + size)
            full = _rbf_svc(config.svc_c, libs).fit(difference[selected], y[selected])
            pred = full.predict(difference[validation_pool])
            rows.append({
                "method": "classical_full_rbf", "feature_map": "classical_full_rbf",
                "qubits": 0, "depth": 0, "encoded_dimensions": difference.shape[1],
                "repeat": repeat, "train_samples": size,
                **_metrics(y[validation_pool], pred, libs), "runtime_seconds": 0.0,
            })

        for feature_map in config.feature_maps:
            source = phase if feature_map == "phase_coupling" else difference
            for qubits in config.qubit_counts:
                for depth in config.depths:
                    encoded = min(source.shape[1], qubits * depth)
                    started = time.perf_counter()
                    train_states = feature_map_states(source[train_pool, :encoded], qubits, depth, feature_map)
                    validation_states = feature_map_states(
                        source[validation_pool, :encoded], qubits, depth, feature_map
                    )
                    state_runtime = time.perf_counter() - started
                    for size in config.training_sizes:
                        if size > len(train_pool):
                            continue
                        selected_positions = _balanced_indices(
                            y[train_pool], np.arange(len(train_pool)), size,
                            config.seed + 4000 + repeat * 100 + size
                        )
                        selected_global = train_pool[selected_positions]
                        metrics, _, k_train, _ = _evaluate_quantum(
                            train_states[selected_positions], validation_states,
                            y[selected_global], y[validation_pool], config.svc_c, libs
                        )
                        rows.append({
                            "method": "quantum", "feature_map": feature_map,
                            "qubits": qubits, "depth": depth, "encoded_dimensions": encoded,
                            "repeat": repeat, "train_samples": size, **metrics,
                            "runtime_seconds": state_runtime,
                        })
                        diagnostics_rows.append({
                            "feature_map": feature_map, "qubits": qubits, "depth": depth,
                            "repeat": repeat, "train_samples": size,
                            **kernel_diagnostics(k_train, y[selected_global]),
                            **resource_estimate(qubits, depth, feature_map),
                        })

                        matched = _rbf_svc(config.svc_c, libs).fit(
                            source[selected_global, :encoded], y[selected_global]
                        )
                        matched_pred = matched.predict(source[validation_pool, :encoded])
                        rows.append({
                            "method": "classical_matched_rbf", "feature_map": feature_map,
                            "qubits": qubits, "depth": depth, "encoded_dimensions": encoded,
                            "repeat": repeat, "train_samples": size,
                            **_metrics(y[validation_pool], matched_pred, libs),
                            "runtime_seconds": 0.0,
                        })

    results = pd.DataFrame(rows)
    diagnostics = pd.DataFrame(diagnostics_rows)
    results.to_csv(tables / "quantum_screening_raw.csv", index=False)
    diagnostics.to_csv(tables / "quantum_kernel_diagnostics.csv", index=False)
    summary = results.groupby(
        ["method", "feature_map", "qubits", "depth", "encoded_dimensions", "train_samples"]
    )[["balanced_accuracy", "macro_f1"]].agg(["mean", "std"]).reset_index()
    summary.columns = ["_".join(filter(None, map(str, col))).rstrip("_") for col in summary.columns]
    summary.to_csv(tables / "quantum_screening_summary.csv", index=False)

    # Select a quantum circuit by mean small-data validation performance only.
    quantum_rows = results[(results["method"] == "quantum") & (results["train_samples"] <= 250)]
    selection = quantum_rows.groupby(["feature_map", "qubits", "depth"])[
        ["balanced_accuracy", "macro_f1"]
    ].mean().reset_index().sort_values(["balanced_accuracy", "macro_f1"], ascending=False)
    selection.to_csv(tables / "quantum_configuration_selection.csv", index=False)
    best = selection.iloc[0]
    best_map, best_qubits, best_depth = str(best["feature_map"]), int(best["qubits"]), int(best["depth"])
    best_source = phase if best_map == "phase_coupling" else difference
    encoded = min(best_source.shape[1], best_qubits * best_depth)

    # One final held-out comparison on frozen balanced train/test subsets.
    final_train_size = min(max_size, len(train_idx))
    final_train = _balanced_indices(y, train_idx, final_train_size, config.seed + 9001)
    final_test = _balanced_indices(y, test_idx, min(config.test_cap, len(test_idx)), config.seed + 9002)
    train_states = feature_map_states(best_source[final_train, :encoded], best_qubits, best_depth, best_map)
    test_states = feature_map_states(best_source[final_test, :encoded], best_qubits, best_depth, best_map)
    quantum_metrics, quantum_pred, final_kernel, _ = _evaluate_quantum(
        train_states, test_states, y[final_train], y[final_test], config.svc_c, libs
    )
    matched = _rbf_svc(config.svc_c, libs).fit(best_source[final_train, :encoded], y[final_train])
    matched_pred = matched.predict(best_source[final_test, :encoded])
    matched_metrics = _metrics(y[final_test], matched_pred, libs)
    full = _rbf_svc(config.svc_c, libs).fit(difference[final_train], y[final_train])
    full_pred = full.predict(difference[final_test])
    full_metrics = _metrics(y[final_test], full_pred, libs)

    final_comparison = pd.DataFrame([
        {"method": "selected_quantum_kernel", **quantum_metrics},
        {"method": "dimension_matched_rbf", **matched_metrics},
        {"method": "full_pca99_rbf", **full_metrics},
    ])
    final_comparison.to_csv(tables / "quantum_final_test_comparison.csv", index=False)
    matrix = libs["confusion_matrix"](y[final_test], quantum_pred, labels=np.arange(4), normalize="true")
    pd.DataFrame(matrix).to_csv(tables / "quantum_final_confusion_matrix.csv", index=False)
    eigenvalues = np.linalg.eigvalsh((final_kernel + final_kernel.T) / 2.0)
    pd.DataFrame({"eigenvalue": np.sort(np.clip(eigenvalues, 0, None))[::-1]}).to_csv(
        tables / "selected_quantum_kernel_eigenvalues.csv", index=False
    )

    layer_rows: list[dict[str, Any]] = []
    for n_layers in sorted(np.unique(layers[final_test])):
        mask = layers[final_test] == n_layers
        layer_rows.append({"n_layers": int(n_layers), "count": int(mask.sum()),
                           **_metrics(y[final_test][mask], quantum_pred[mask], libs)})
    pd.DataFrame(layer_rows).to_csv(tables / "selected_quantum_test_by_layer.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    best_quantum_curve = summary[
        (summary["method"] == "quantum") & (summary["feature_map"] == best_map) &
        (summary["qubits"] == best_qubits) & (summary["depth"] == best_depth)
    ]
    ax.plot(best_quantum_curve["train_samples"], best_quantum_curve["balanced_accuracy_mean"],
            marker="o", label="selected quantum")
    full_curve = summary[summary["method"] == "classical_full_rbf"].groupby("train_samples")[
        "balanced_accuracy_mean"
    ].mean()
    ax.plot(full_curve.index, full_curve.values, marker="s", label="full PCA99 RBF")
    ax.axhline(0.25, color="black", linestyle="--", label="chance")
    ax.set(xlabel="Training pairs", ylabel="Validation balanced accuracy",
           title="Matched quantum-kernel screening")
    ax.set_xscale("log"); ax.set_ylim(0, 1.02); ax.legend(); fig.tight_layout()
    fig.savefig(figures / "quantum_vs_classical_learning_curve.png", dpi=180); plt.close(fig)

    selected_diagnostics = kernel_diagnostics(final_kernel, y[final_train])
    report = {
        "screening_version": SCREENING_VERSION, "configuration": asdict(config),
        "pair_count": int(len(y)), "chance_balanced_accuracy": 0.25,
        "selected_quantum_configuration": {
            "feature_map": best_map, "qubits": best_qubits, "depth": best_depth,
            "encoded_dimensions": encoded,
            **resource_estimate(best_qubits, best_depth, best_map),
        },
        "selection_small_data_validation_balanced_accuracy": float(best["balanced_accuracy"]),
        "final_test_samples": int(len(final_test)), "final_train_samples": int(len(final_train)),
        "final_test": {
            "selected_quantum_kernel": quantum_metrics,
            "dimension_matched_rbf": matched_metrics,
            "full_pca99_rbf": full_metrics,
        },
        "selected_kernel_diagnostics": selected_diagnostics,
        "interpretation_rule": (
            "A simulated quantum kernel is promising only if it reproducibly improves small-data "
            "performance or robustness over both the dimension-matched and full classical RBF baselines."
        ),
    }
    (output / "quantum_screening_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
