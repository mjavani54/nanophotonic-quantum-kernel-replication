"""Leakage-safe diagnosis of quantum-kernel failure on paired spectra."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .analysis import _balanced_indices, _imports, _metrics, load_dataset
from .paired_analysis import build_pairs, make_representation
from .quantum_kernel import feature_map_states, kernel_diagnostics, quantum_kernel, resource_estimate
from .quantum_screening import _preprocess


DIAGNOSTIC_VERSION = "0.5.0"


@dataclass(frozen=True)
class DiagnosticConfig:
    dataset_dir: str
    output_dir: str
    seed: int = 20260825
    pca_fit_cap: int = 10000
    dimensions: tuple[int, ...] = (2, 4, 6, 8, 10, 12)
    feature_maps: tuple[str, ...] = ("angle", "zz")
    depths: tuple[int, ...] = (1, 2)
    angle_scales: tuple[float, ...] = (0.5, 1.0, 2.0)
    c_values: tuple[float, ...] = (0.1, 1.0, 10.0)
    gamma_multipliers: tuple[float, ...] = (0.25, 1.0, 4.0)
    train_cap: int = 500
    validation_cap: int = 400
    test_cap: int = 400
    robustness_sigmas: tuple[float, ...] = (0.0, 0.05, 0.1, 0.2)

    @classmethod
    def from_json(cls, path: str | Path) -> "DiagnosticConfig":
        values = json.loads(Path(path).read_text(encoding="utf-8"))
        for key in ("dimensions", "feature_maps", "depths", "angle_scales", "c_values",
                    "gamma_multipliers", "robustness_sigmas"):
            values[key] = tuple(values[key])
        return cls(**values)

    def validate(self) -> None:
        if not self.dimensions or min(self.dimensions) < 1 or max(self.dimensions) > 12:
            raise ValueError("dimensions must lie between 1 and 12")
        if set(self.feature_maps) - {"angle", "reupload", "zz", "phase_coupling"}:
            raise ValueError("unknown feature map")
        if min((*self.depths, *self.angle_scales, *self.c_values, *self.gamma_multipliers,
                self.train_cap, self.validation_cap, self.test_cap, self.pca_fit_cap)) <= 0:
            raise ValueError("depths, scales, hyperparameters, and caps must be positive")
        if min(self.robustness_sigmas) < 0:
            raise ValueError("robustness sigmas cannot be negative")


def _task_indices(y: np.ndarray, pool: np.ndarray, task: str) -> tuple[np.ndarray, np.ndarray]:
    if task == "four_class":
        return pool, y[pool]
    classes = (0, 1) if task == "fabrication_binary" else (2, 3)
    selected = pool[np.isin(y[pool], classes)]
    return selected, (y[selected] == classes[1]).astype(int)


def _balanced_task(y: np.ndarray, pool: np.ndarray, cap: int, seed: int, task: str) -> tuple[np.ndarray, np.ndarray]:
    idx, labels = _task_indices(y, pool, task)
    positions = _balanced_indices(labels, np.arange(len(idx)), min(cap, len(idx)), seed)
    return idx[positions], labels[positions]


def _precomputed_score(k_train: np.ndarray, k_eval: np.ndarray, y_train: np.ndarray,
                       y_eval: np.ndarray, c: float, libs: dict[str, Any]) -> dict[str, float]:
    model = libs["SVC"](C=c, kernel="precomputed", cache_size=2048).fit(k_train, y_train)
    return _metrics(y_eval, model.predict(k_eval), libs)


def _rbf_gamma(x: np.ndarray, multiplier: float) -> float:
    variance = float(np.var(x))
    return multiplier / max(x.shape[1] * variance, 1e-15)


def run_diagnostics(config: DiagnosticConfig) -> dict[str, Any]:
    config.validate()
    libs = _imports(); pd, plt = libs["pd"], libs["plt"]
    output = Path(config.output_dir).resolve(); tables = output / "tables"; figures = output / "figures"
    tables.mkdir(parents=True, exist_ok=True); figures.mkdir(parents=True, exist_ok=True)

    spectra, _, metadata = load_dataset(config.dataset_dir)
    reference, observed, y, pairs = build_pairs(spectra, metadata)
    split = pairs["split"].astype(str).to_numpy()
    train_pool = np.flatnonzero(split == "train")
    validation_pool = np.flatnonzero(split == "validation")
    test_pool = np.flatnonzero(split == "test")
    if min(map(len, (train_pool, validation_pool, test_pool))) == 0:
        raise ValueError("train, validation, and test pairs are required")
    raw = make_representation(reference, observed, "difference")
    x, preprocessing = _preprocess(raw, y, train_pool, config.pca_fit_cap, config.seed, libs)
    max_dimension = min(max(config.dimensions), x.shape[1])
    dimensions = tuple(d for d in config.dimensions if d <= max_dimension)

    tasks = ("four_class", "fabrication_binary", "index_binary")
    task_data: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for number, task in enumerate(tasks):
        tr, ytr = _balanced_task(y, train_pool, config.train_cap, config.seed + 100 + number, task)
        va, yva = _balanced_task(y, validation_pool, config.validation_cap, config.seed + 200 + number, task)
        task_data[task] = tr, ytr, va, yva

    rows: list[dict[str, Any]] = []
    kernel_cache: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray]] = {}
    for task, (tr, ytr, va, yva) in task_data.items():
        for dimension in dimensions:
            xt, xv = x[tr, :dimension], x[va, :dimension]
            for gamma_multiplier in config.gamma_multipliers:
                gamma = _rbf_gamma(xt, gamma_multiplier)
                for c in config.c_values:
                    model = libs["SVC"](C=c, kernel="rbf", gamma=gamma, cache_size=2048).fit(xt, ytr)
                    rows.append({"task": task, "method": "matched_rbf", "feature_map": "rbf",
                                 "dimension": dimension, "depth": 0, "angle_scale": 0.0,
                                 "c": c, "gamma_multiplier": gamma_multiplier,
                                 **_metrics(yva, model.predict(xv), libs)})
            for feature_map in config.feature_maps:
                for depth in config.depths:
                    encoded = min(x.shape[1], dimension * depth)
                    for angle_scale in config.angle_scales:
                        key = (task, dimension, depth, feature_map, angle_scale)
                        train_states = feature_map_states(x[tr, :encoded], dimension, depth, feature_map, angle_scale)
                        validation_states = feature_map_states(x[va, :encoded], dimension, depth, feature_map, angle_scale)
                        ktr = quantum_kernel(train_states); kva = quantum_kernel(validation_states, train_states)
                        kernel_cache[key] = (ktr, kva)
                        diagnostics = kernel_diagnostics(ktr, ytr)
                        for c in config.c_values:
                            rows.append({"task": task, "method": "quantum", "feature_map": feature_map,
                                         "dimension": dimension, "depth": depth, "angle_scale": angle_scale,
                                         "c": c, "gamma_multiplier": 0.0,
                                         **_precomputed_score(ktr, kva, ytr, yva, c, libs), **diagnostics})

    validation = pd.DataFrame(rows)
    validation.to_csv(tables / "diagnostic_validation_grid.csv", index=False)
    winners = validation.sort_values(["balanced_accuracy", "macro_f1"], ascending=False).groupby(
        ["task", "method"], as_index=False).first()
    winners.to_csv(tables / "diagnostic_validation_winners.csv", index=False)

    # Demonstrate the exact depth-one fixed-unitary invariance on identical inputs.
    eq_idx, _ = _balanced_task(y, train_pool, min(80, config.train_cap), config.seed + 777, "four_class")
    eq_dim = min(4, max_dimension)
    angle_k = quantum_kernel(feature_map_states(x[eq_idx, :eq_dim], eq_dim, 1, "angle"))
    reupload_k = quantum_kernel(feature_map_states(x[eq_idx, :eq_dim], eq_dim, 1, "reupload"))
    equivalence_error = float(np.max(np.abs(angle_k - reupload_k)))

    # Freeze the four-class winners, then access the test split once.
    final_train, final_y = _balanced_task(y, train_pool, config.train_cap, config.seed + 9001, "four_class")
    final_test, test_y = _balanced_task(y, test_pool, config.test_cap, config.seed + 9002, "four_class")
    final_rows: list[dict[str, Any]] = []; robustness_rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(config.seed + 9003)
    for method in ("quantum", "matched_rbf"):
        best = winners[(winners.task == "four_class") & (winners.method == method)].iloc[0]
        d = int(best.dimension); xt = x[final_train, :d]; xe = x[final_test, :d]
        if method == "quantum":
            depth = int(best.depth); fmap = str(best.feature_map); scale = float(best.angle_scale)
            encoded = min(x.shape[1], d * depth)
            train_states = feature_map_states(x[final_train, :encoded], d, depth, fmap, scale)
            ktr = quantum_kernel(train_states)
            estimator = libs["SVC"](C=float(best.c), kernel="precomputed", cache_size=2048).fit(ktr, final_y)
            for sigma in config.robustness_sigmas:
                noisy = x[final_test, :encoded] + rng.normal(0, sigma, (len(final_test), encoded))
                states = feature_map_states(noisy, d, depth, fmap, scale)
                pred = estimator.predict(quantum_kernel(states, train_states))
                robustness_rows.append({"method": method, "sigma": sigma, **_metrics(test_y, pred, libs)})
            clean_metrics = next(r for r in robustness_rows if r["method"] == method and r["sigma"] == 0.0)
            final_rows.append({"method": method, **{k: clean_metrics[k] for k in ("balanced_accuracy", "macro_f1")},
                               **resource_estimate(d, depth, fmap), **kernel_diagnostics(ktr, final_y)})
        else:
            gamma = _rbf_gamma(xt, float(best.gamma_multiplier))
            estimator = libs["SVC"](C=float(best.c), kernel="rbf", gamma=gamma, cache_size=2048).fit(xt, final_y)
            for sigma in config.robustness_sigmas:
                noisy = xe + rng.normal(0, sigma, xe.shape)
                pred = estimator.predict(noisy)
                robustness_rows.append({"method": method, "sigma": sigma, **_metrics(test_y, pred, libs)})
            clean_metrics = next(r for r in robustness_rows if r["method"] == method and r["sigma"] == 0.0)
            final_rows.append({"method": method, **{k: clean_metrics[k] for k in ("balanced_accuracy", "macro_f1")}})

    final = pd.DataFrame(final_rows); robustness = pd.DataFrame(robustness_rows)
    final.to_csv(tables / "diagnostic_final_test.csv", index=False)
    robustness.to_csv(tables / "diagnostic_robustness_test.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for method, group in robustness.groupby("method"):
        ax.plot(group.sigma, group.balanced_accuracy, marker="o", label=method)
    ax.axhline(.25, color="black", linestyle="--", linewidth=1)
    ax.set(xlabel="Added PCA-space Gaussian noise (sigma)", ylabel="Balanced accuracy",
           title="Frozen-model robustness diagnosis")
    ax.legend(); fig.tight_layout(); fig.savefig(figures / "robustness_curve.png", dpi=180); plt.close(fig)

    qtest = float(final.loc[final.method == "quantum", "balanced_accuracy"].iloc[0])
    ctest = float(final.loc[final.method == "matched_rbf", "balanced_accuracy"].iloc[0])
    decision = "QUANTUM_DEFICIT_CONFIRMED" if qtest <= ctest else "QUANTUM_SIGNAL_REQUIRES_REPLICATION"
    report = {"diagnostic_version": DIAGNOSTIC_VERSION, "configuration": asdict(config),
              "pair_count": int(len(y)), "preprocessing": preprocessing,
              "depth_one_angle_reupload_max_kernel_error": equivalence_error,
              "validation_winners": winners.to_dict(orient="records"),
              "final_test": final.to_dict(orient="records"), "decision": decision,
              "interpretation": "The test split is accessed only after all hyperparameters are frozen on validation."}
    (output / "diagnostic_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
