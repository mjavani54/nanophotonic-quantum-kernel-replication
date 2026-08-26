"""Independent, prediction-level replication of the Version 0.5 signal."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .analysis import _balanced_indices, _imports, _metrics, load_dataset
from .paired_analysis import build_pairs, make_representation
from .quantum_kernel import feature_map_states, quantum_kernel, scale_angles


REPLICATION_VERSION = "0.6.0"
TASKS = {
    "four_class": None,
    "fabrication_binary": (0, 1),
    "index_binary": (2, 3),
}


@dataclass(frozen=True)
class ReplicationConfig:
    dataset_dir: str
    output_dir: str
    seed: int = 20260826
    pca_fit_cap: int = 10000
    train_cap: int = 500
    validation_cap: int = 400
    test_cap: int = 2000
    stability_repeats: int = 20
    bootstrap_repeats: int = 2000
    physical_noise_sigmas: tuple[float, ...] = (0.0, 0.001, 0.003, 0.005)

    @classmethod
    def from_json(cls, path: str | Path) -> "ReplicationConfig":
        values = json.loads(Path(path).read_text(encoding="utf-8"))
        values["physical_noise_sigmas"] = tuple(values["physical_noise_sigmas"])
        return cls(**values)

    def validate(self) -> None:
        if min(self.pca_fit_cap, self.train_cap, self.validation_cap, self.test_cap,
               self.stability_repeats, self.bootstrap_repeats) <= 0:
            raise ValueError("caps and repeat counts must be positive")
        if min(self.physical_noise_sigmas) < 0 or 0.0 not in self.physical_noise_sigmas:
            raise ValueError("noise sigmas must be nonnegative and include zero")


def analytic_angle_kernel(left: np.ndarray, right: np.ndarray | None = None,
                          angle_scale: float = 0.5) -> np.ndarray:
    """Exact classical form of the product-RY fidelity kernel."""
    if right is None:
        right = left
    a, b = scale_angles(left, angle_scale), scale_angles(right, angle_scale)
    result = np.ones((len(a), len(b)), dtype=np.float64)
    for column in range(a.shape[1]):
        result *= np.cos((a[:, None, column] - b[None, :, column]) / 2.0) ** 2
    return result


def _fit_preprocessor(raw: np.ndarray, y: np.ndarray, train: np.ndarray, cap: int,
                      seed: int, libs: dict[str, Any]) -> tuple[np.ndarray, Any, Any, dict[str, Any]]:
    chosen = _balanced_indices(y, train, min(cap, len(train)), seed)
    scaler = libs["StandardScaler"]().fit(raw[chosen])
    scaled = scaler.transform(raw[chosen])
    full = libs["PCA"](svd_solver="full").fit(scaled)
    pca99 = int(np.searchsorted(np.cumsum(full.explained_variance_ratio_), .99) + 1)
    pca = libs["PCA"](n_components=pca99, svd_solver="full").fit(scaled)
    transformed = pca.transform(scaler.transform(raw))
    summary = {"input_dimensions": int(raw.shape[1]), "pca99": pca99,
               "fit_samples": int(len(chosen)), "participation_ratio": float(
                   full.explained_variance_.sum() ** 2 / np.square(full.explained_variance_).sum())}
    return transformed, scaler, pca, summary


def _task_sample(y: np.ndarray, pool: np.ndarray, task: str, cap: int,
                 seed: int) -> tuple[np.ndarray, np.ndarray]:
    classes = TASKS[task]
    eligible = pool if classes is None else pool[np.isin(y[pool], classes)]
    labels = y[eligible] if classes is None else (y[eligible] == classes[1]).astype(int)
    positions = _balanced_indices(labels, np.arange(len(eligible)), min(cap, len(eligible)), seed)
    return eligible[positions], labels[positions]


def _gamma(x: np.ndarray, multiplier: float) -> float:
    return multiplier / max(x.shape[1] * float(np.var(x)), 1e-15)


def _fixed_specs(task: str) -> dict[str, dict[str, Any]]:
    # Frozen from Version 0.5 validation winners; controls are prespecified.
    if task == "four_class":
        qdim, qscale, qc = 12, .5, 1.0; rdim, rc, rg = 8, 10.0, 4.0
    elif task == "fabrication_binary":
        qdim, qscale, qc = 10, 1.0, 1.0; rdim, rc, rg = 12, .1, 1.0
    else:
        qdim, qscale, qc = 10, .5, 1.0; rdim, rc, rg = 12, 1.0, 1.0
    return {
        "quantum_angle": {"dimension": qdim, "scale": qscale, "c": qc},
        "analytic_product": {"dimension": qdim, "scale": qscale, "c": qc},
        "rbf": {"dimension": rdim, "c": rc, "gamma_multiplier": rg},
        "linear": {"dimension": 12, "c": 1.0},
        "polynomial2": {"dimension": 12, "c": 1.0},
        "laplacian": {"dimension": 12, "c": 1.0},
    }


def _fit_predict(method: str, spec: dict[str, Any], x: np.ndarray, train: np.ndarray,
                 evaluation: np.ndarray, y_train: np.ndarray, libs: dict[str, Any]) -> tuple[np.ndarray, Any]:
    d = min(int(spec["dimension"]), x.shape[1]); xt, xe = x[train, :d], x[evaluation, :d]
    if method in {"quantum_angle", "analytic_product"}:
        if method == "quantum_angle":
            st = feature_map_states(xt, d, 1, "angle", float(spec["scale"]))
            se = feature_map_states(xe, d, 1, "angle", float(spec["scale"]))
            kt, ke = quantum_kernel(st), quantum_kernel(se, st)
        else:
            kt = analytic_angle_kernel(xt, angle_scale=float(spec["scale"]))
            ke = analytic_angle_kernel(xe, xt, float(spec["scale"]))
        model = libs["SVC"](C=float(spec["c"]), kernel="precomputed", cache_size=2048).fit(kt, y_train)
        return model.predict(ke), (model, xt)
    if method == "rbf":
        model = libs["SVC"](C=float(spec["c"]), kernel="rbf",
                            gamma=_gamma(xt, float(spec["gamma_multiplier"])), cache_size=2048)
    elif method == "linear":
        model = libs["SVC"](C=float(spec["c"]), kernel="linear", cache_size=2048)
    elif method == "polynomial2":
        model = libs["SVC"](C=float(spec["c"]), kernel="poly", degree=2, gamma="scale", cache_size=2048)
    else:
        gamma = 1.0 / max(d * float(np.std(xt)), 1e-15)
        laplace = lambda a, b: np.exp(-gamma * np.abs(a[:, None, :] - b[None, :, :]).sum(axis=2))
        kt, ke = laplace(xt, xt), laplace(xe, xt)
        model = libs["SVC"](C=float(spec["c"]), kernel="precomputed", cache_size=2048).fit(kt, y_train)
        return model.predict(ke), (model, xt, laplace)
    model.fit(xt, y_train)
    return model.predict(xe), model


def _balanced_accuracy(y: np.ndarray, pred: np.ndarray) -> float:
    return float(np.mean([np.mean(pred[y == c] == c) for c in np.unique(y)]))


def _paired_bootstrap(y: np.ndarray, a: np.ndarray, b: np.ndarray, repeats: int,
                      seed: int) -> dict[str, float]:
    rng = np.random.default_rng(seed); classes = np.unique(y); deltas = np.empty(repeats)
    groups = [np.flatnonzero(y == c) for c in classes]
    for repeat in range(repeats):
        chosen = np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
        deltas[repeat] = _balanced_accuracy(y[chosen], a[chosen]) - _balanced_accuracy(y[chosen], b[chosen])
    return {"delta": _balanced_accuracy(y, a) - _balanced_accuracy(y, b),
            "ci95_low": float(np.quantile(deltas, .025)), "ci95_high": float(np.quantile(deltas, .975)),
            "bootstrap_probability_delta_gt_zero": float(np.mean(deltas > 0))}


def _mcnemar(y: np.ndarray, a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    ac, bc = a == y, b == y
    n10, n01 = int(np.sum(ac & ~bc)), int(np.sum(~ac & bc)); n = n10 + n01
    if n == 0: p = 1.0
    else:
        k = min(n10, n01)
        p = min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2.0 ** n))
    return {"quantum_only_correct": n10, "baseline_only_correct": n01, "exact_p_value": p}


def run_replication(config: ReplicationConfig) -> dict[str, Any]:
    config.validate(); libs = _imports(); pd, plt = libs["pd"], libs["plt"]
    output = Path(config.output_dir).resolve(); tables = output / "tables"; figures = output / "figures"
    tables.mkdir(parents=True, exist_ok=True); figures.mkdir(parents=True, exist_ok=True)
    manifest_path = Path(config.dataset_dir).resolve() / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    actual_seed = int(manifest["configuration"]["seed"])
    if actual_seed != config.seed:
        raise ValueError(f"replication dataset seed {actual_seed} does not match frozen seed {config.seed}")
    spectra, wavelength, metadata = load_dataset(config.dataset_dir)
    reference, observed, y, pairs = build_pairs(spectra, metadata)
    split = pairs["split"].astype(str).to_numpy(); ids = pairs["sample_id"].astype(str).to_numpy()
    pools = {name: np.flatnonzero(split == name) for name in ("train", "validation", "test")}
    raw = make_representation(reference, observed, "difference")
    x, scaler, pca, preprocessing = _fit_preprocessor(raw, y, pools["train"], config.pca_fit_cap, config.seed, libs)

    stability_rows: list[dict[str, Any]] = []
    for task_number, task in enumerate(TASKS):
        specs = _fixed_specs(task)
        for repeat in range(config.stability_repeats):
            tr, ytr = _task_sample(y, pools["train"], task, config.train_cap, config.seed + 10000*task_number + repeat)
            va, yva = _task_sample(y, pools["validation"], task, config.validation_cap, config.seed + 20000*task_number + repeat)
            for method, spec in specs.items():
                pred, _ = _fit_predict(method, spec, x, tr, va, ytr, libs)
                stability_rows.append({"task": task, "repeat": repeat, "method": method,
                                       **_metrics(yva, pred, libs)})
    stability = pd.DataFrame(stability_rows); stability.to_csv(tables / "replication_validation_stability.csv", index=False)

    result_rows: list[dict[str, Any]] = []; prediction_rows: list[dict[str, Any]] = []
    statistical: dict[str, Any] = {}; clean_predictions: dict[str, dict[str, np.ndarray]] = {}
    selected_indices: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for task_number, task in enumerate(TASKS):
        tr, ytr = _task_sample(y, pools["train"], task, config.train_cap, config.seed + 30000 + task_number)
        te, yte = _task_sample(y, pools["test"], task, config.test_cap, config.seed + 40000 + task_number)
        selected_indices[task] = tr, ytr, te, yte; clean_predictions[task] = {}
        for method, spec in _fixed_specs(task).items():
            pred, _ = _fit_predict(method, spec, x, tr, te, ytr, libs); clean_predictions[task][method] = pred
            result_rows.append({"task": task, "method": method, "test_samples": len(te), **_metrics(yte, pred, libs)})
            prediction_rows.extend({"task": task, "sample_id": ids[idx], "true_label": int(label),
                                    "method": method, "prediction": int(value)}
                                   for idx, label, value in zip(te, yte, pred))
        q, product = clean_predictions[task]["quantum_angle"], clean_predictions[task]["analytic_product"]
        if not np.array_equal(q, product):
            raise RuntimeError("analytic product kernel and angle statevector predictions differ")
        statistical[task] = {}
        for baseline in ("rbf", "linear", "polynomial2", "laplacian"):
            b = clean_predictions[task][baseline]
            statistical[task][baseline] = {**_paired_bootstrap(yte, q, b, config.bootstrap_repeats,
                                                               config.seed + 50000 + task_number),
                                           **_mcnemar(yte, q, b)}
    pd.DataFrame(result_rows).to_csv(tables / "replication_test_metrics.csv", index=False)
    pd.DataFrame(prediction_rows).to_csv(tables / "replication_test_predictions.csv", index=False)

    # Shared physical noise: identical reflectance perturbations feed every model.
    noise_rows: list[dict[str, Any]] = []; rng = np.random.default_rng(config.seed + 60000)
    task = "four_class"; tr, ytr, te, yte = selected_indices[task]
    max_sigma = max(config.physical_noise_sigmas)
    base_ref_noise = rng.normal(size=reference[te].shape); base_obs_noise = rng.normal(size=observed[te].shape)
    for sigma in config.physical_noise_sigmas:
        if sigma == 0: noisy_x = x[te]
        else:
            nr = np.clip(reference[te] + sigma * base_ref_noise, 0, 1)
            no = np.clip(observed[te] + sigma * base_obs_noise, 0, 1)
            noisy_x = pca.transform(scaler.transform(no - nr))
        combined = np.vstack([x, noisy_x]); eval_idx = np.arange(len(x), len(x) + len(te))
        for method, spec in _fixed_specs(task).items():
            pred, _ = _fit_predict(method, spec, combined, tr, eval_idx, ytr, libs)
            noise_rows.append({"sigma_reflectance": sigma, "method": method, **_metrics(yte, pred, libs)})
    noise = pd.DataFrame(noise_rows); noise.to_csv(tables / "replication_physical_noise.csv", index=False)

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for method, group in noise.groupby("method"):
        ax.plot(group.sigma_reflectance, group.balanced_accuracy, marker="o", label=method)
    ax.set(xlabel="Additional reflectance noise sigma", ylabel="Balanced accuracy",
           title="Independent replication: shared physical-noise perturbations")
    ax.legend(fontsize=7, ncol=2); fig.tight_layout(); fig.savefig(figures / "physical_noise_robustness.png", dpi=180); plt.close(fig)

    test = pd.DataFrame(result_rows); q = float(test[(test.task=="four_class") & (test.method=="quantum_angle")].balanced_accuracy.iloc[0])
    r = float(test[(test.task=="four_class") & (test.method=="rbf")].balanced_accuracy.iloc[0])
    stats = statistical["four_class"]["rbf"]
    replicated = q > r and stats["ci95_low"] > 0 and stats["exact_p_value"] < .05
    decision = "REPLICATED_PRODUCT_KERNEL_IMPROVEMENT" if replicated else "NO_REPLICATED_PRODUCT_KERNEL_IMPROVEMENT"
    report = {"replication_version": REPLICATION_VERSION, "configuration": asdict(config),
              "dataset_seed_expected": config.seed, "pair_count": int(len(y)), "preprocessing": preprocessing,
              "frozen_model_specs": {task: _fixed_specs(task) for task in TASKS},
              "test_metrics": result_rows, "paired_statistics": statistical,
              "angle_statevector_equals_analytic_product_predictions": True,
              "decision": decision,
              "claim_boundary": "Any improvement is a classically computable product-kernel result, not computational quantum advantage."}
    (output / "replication_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
