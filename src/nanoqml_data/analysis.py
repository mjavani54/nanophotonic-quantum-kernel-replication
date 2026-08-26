"""Classical characterization and go/no-go analysis for generated datasets."""

from __future__ import annotations

import json
import os
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np


ANALYSIS_VERSION = "0.2.0"


@dataclass(frozen=True)
class AnalysisConfig:
    dataset_dir: str
    output_dir: str
    seed: int = 20260825
    pca_fit_cap: int = 10000
    baseline_train_cap: int = 10000
    models: tuple[str, ...] = (
        "dummy", "logistic", "linear_svm", "rbf_svm", "random_forest", "mlp"
    )
    learning_curve_models: tuple[str, ...] = ("logistic", "rbf_svm")
    learning_curve_sizes: tuple[int, ...] = (50, 100, 250, 500, 1000, 2000)
    learning_curve_repeats: int = 5
    representative_per_class: int = 5

    @classmethod
    def from_json(cls, path: str | Path) -> "AnalysisConfig":
        values = json.loads(Path(path).read_text(encoding="utf-8"))
        for key in ("models", "learning_curve_models", "learning_curve_sizes"):
            values[key] = tuple(values[key])
        return cls(**values)

    def validate(self) -> None:
        valid = {"dummy", "logistic", "linear_svm", "rbf_svm", "random_forest", "mlp"}
        unknown = (set(self.models) | set(self.learning_curve_models)) - valid
        if unknown:
            raise ValueError(f"Unknown model names: {sorted(unknown)}")
        if min(self.pca_fit_cap, self.baseline_train_cap, self.learning_curve_repeats) <= 0:
            raise ValueError("Analysis caps and repeats must be positive")
        if not self.learning_curve_sizes or min(self.learning_curve_sizes) <= 0:
            raise ValueError("Learning-curve sizes must be positive")


def _imports() -> dict[str, Any]:
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "nanoqml_matplotlib"))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import pandas as pd
        from sklearn.decomposition import PCA
        from sklearn.dummy import DummyClassifier
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
        from sklearn.neural_network import MLPClassifier
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import LinearSVC, SVC
    except ImportError as exc:
        raise RuntimeError(
            "Analysis dependencies are missing. Run: python -m pip install -e '.[analysis]'"
        ) from exc
    return locals()


def load_dataset(dataset_dir: str | Path) -> tuple[np.ndarray, np.ndarray, Any]:
    """Load observed spectra and verify their identifiers against metadata."""
    libs = _imports()
    pd = libs["pd"]
    root = Path(dataset_dir).resolve()
    metadata = pd.read_csv(root / "metadata.csv")
    spectra: list[np.ndarray] = []
    wavelengths: np.ndarray | None = None
    sample_ids: list[str] = []
    for path in sorted((root / "spectra").glob("spectra_*.npz")):
        with np.load(path) as shard:
            if wavelengths is None:
                wavelengths = shard["wavelength_nm"].astype(float)
            elif not np.array_equal(wavelengths, shard["wavelength_nm"]):
                raise ValueError(f"Wavelength mismatch in {path.name}")
            spectra.append(shard["reflectance_observed"].astype(np.float32))
            sample_ids.extend(shard["sample_id"].astype(str).tolist())
    if not spectra or wavelengths is None:
        raise FileNotFoundError(f"No spectrum shards found beneath {root / 'spectra'}")
    x = np.concatenate(spectra, axis=0)
    metadata_ids = metadata["sample_id"].astype(str).tolist()
    if sample_ids != metadata_ids:
        raise ValueError("Spectrum sample order does not match metadata.csv")
    if len(x) != len(metadata):
        raise ValueError("Spectrum and metadata sample counts differ")
    return x, wavelengths, metadata


def _balanced_indices(y: np.ndarray, available: np.ndarray, size: int, seed: int) -> np.ndarray:
    """Draw a reproducible near-equal sample from each class."""
    rng = np.random.default_rng(seed)
    classes = np.unique(y[available])
    if size < len(classes):
        raise ValueError(f"Sample size {size} is smaller than the {len(classes)} classes")
    per_class, remainder = divmod(min(size, len(available)), len(classes))
    chosen: list[np.ndarray] = []
    for position, label in enumerate(classes):
        candidates = available[y[available] == label]
        count = min(len(candidates), per_class + (position < remainder))
        chosen.append(rng.choice(candidates, size=count, replace=False))
    result = np.concatenate(chosen)
    rng.shuffle(result)
    return result


def _model(name: str, seed: int, n_train: int, libs: dict[str, Any]) -> Any:
    if name == "dummy":
        return libs["DummyClassifier"](strategy="most_frequent")
    if name == "logistic":
        return libs["LogisticRegression"](max_iter=1500, C=1.0, random_state=seed)
    if name == "linear_svm":
        return libs["LinearSVC"](C=1.0, dual="auto", random_state=seed, max_iter=10000)
    if name == "rbf_svm":
        return libs["SVC"](C=10.0, gamma="scale", cache_size=2048)
    if name == "random_forest":
        return libs["RandomForestClassifier"](
            n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=seed
        )
    if name == "mlp":
        return libs["MLPClassifier"](
            hidden_layer_sizes=(128, 64), early_stopping=True, validation_fraction=0.15,
            max_iter=250, random_state=seed, batch_size=min(256, max(16, n_train // 5))
        )
    raise ValueError(name)


def _metrics(y_true: np.ndarray, y_pred: np.ndarray, libs: dict[str, Any]) -> dict[str, float]:
    return {
        "balanced_accuracy": float(libs["balanced_accuracy_score"](y_true, y_pred)),
        "macro_f1": float(libs["f1_score"](y_true, y_pred, average="macro", zero_division=0)),
    }


def _participation_ratio(explained_variance: np.ndarray) -> float:
    values = np.asarray(explained_variance, dtype=float)
    return float(values.sum() ** 2 / np.square(values).sum())


def _pca_summary(x_scaled: np.ndarray, pca: Any) -> dict[str, float | int]:
    cumulative = np.cumsum(pca.explained_variance_ratio_)
    def threshold(value: float) -> int:
        return int(np.searchsorted(cumulative, value) + 1)
    return {
        "participation_ratio": _participation_ratio(pca.explained_variance_),
        "pca95": threshold(0.95), "pca99": threshold(0.99),
        "pca995": threshold(0.995), "pca999": threshold(0.999),
        "pc1_fraction": float(pca.explained_variance_ratio_[0]),
        "fit_samples": int(len(x_scaled)),
    }


def run_analysis(config: AnalysisConfig) -> dict[str, Any]:
    config.validate()
    libs = _imports()
    plt, pd = libs["plt"], libs["pd"]
    output = Path(config.output_dir).resolve()
    figures = output / "figures"
    tables = output / "tables"
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    x, wavelength, metadata = load_dataset(config.dataset_dir)
    y = metadata["state_label"].to_numpy(dtype=int)
    splits = metadata["split"].astype(str).to_numpy()
    layers = metadata["n_layers"].to_numpy(dtype=int)
    noise = metadata["noise_sigma"].to_numpy(dtype=float)
    train_all = np.flatnonzero(splits == "train")
    test_idx = np.flatnonzero(splits == "test")
    if not len(train_all) or not len(test_idx):
        raise ValueError("Dataset requires nonempty train and test splits")

    state_names = (
        metadata[["state_label", "state_name"]].drop_duplicates()
        .sort_values("state_label")["state_name"].astype(str).tolist()
    )
    rng = np.random.default_rng(config.seed)

    # Representative and class-mean spectra.
    fig, axes = plt.subplots(len(state_names), 1, figsize=(9, 2.0 * len(state_names)), sharex=True)
    for label, ax in enumerate(np.atleast_1d(axes)):
        candidates = train_all[y[train_all] == label]
        chosen = rng.choice(candidates, min(config.representative_per_class, len(candidates)), replace=False)
        for idx in chosen:
            ax.plot(wavelength, x[idx], alpha=0.55, linewidth=0.8)
        ax.set_ylabel(f"Class {label}")
        ax.set_ylim(-0.03, 1.03)
    axes[-1].set_xlabel("Wavelength (nm)")
    fig.suptitle("Representative observed reflectance spectra")
    fig.tight_layout()
    fig.savefig(figures / "representative_spectra.png", dpi=180)
    plt.close(fig)

    stats_rows: list[dict[str, Any]] = []
    fig, ax = plt.subplots(figsize=(9, 5))
    for label, name in enumerate(state_names):
        values = x[train_all[y[train_all] == label]]
        mean, std = values.mean(axis=0), values.std(axis=0)
        ax.plot(wavelength, mean, label=name)
        stats_rows.append({
            "state_label": label, "state_name": name,
            "mean_reflectance": float(values.mean()), "mean_spectral_std": float(std.mean())
        })
    ax.set(xlabel="Wavelength (nm)", ylabel="Mean reflectance", title="Class-mean spectra")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(figures / "class_mean_spectra.png", dpi=180); plt.close(fig)
    pd.DataFrame(stats_rows).to_csv(tables / "spectral_summary.csv", index=False)
    centroid_rows: list[dict[str, Any]] = []
    centroids = {label: x[train_all[y[train_all] == label]].mean(axis=0) for label in range(len(state_names))}
    for left in range(len(state_names)):
        for right in range(left + 1, len(state_names)):
            centroid_rows.append({
                "class_a": state_names[left], "class_b": state_names[right],
                "centroid_l2_distance": float(np.linalg.norm(centroids[left] - centroids[right])),
                "centroid_mean_absolute_distance": float(np.mean(np.abs(centroids[left] - centroids[right]))),
            })
    pd.DataFrame(centroid_rows).to_csv(tables / "class_centroid_distances.csv", index=False)

    # Fit one transparent preprocessing transform on training data only.
    pca_fit_idx = _balanced_indices(y, train_all, min(config.pca_fit_cap, len(train_all)), config.seed + 11)
    scaler = libs["StandardScaler"]().fit(x[pca_fit_idx])
    x_pca_fit = scaler.transform(x[pca_fit_idx])
    pca = libs["PCA"](svd_solver="full").fit(x_pca_fit)
    global_pca = _pca_summary(x_pca_fit, pca)
    n_components = max(1, global_pca["pca99"])
    pca_components = libs["PCA"](n_components=n_components, svd_solver="full").fit(x_pca_fit)
    train_features_all = pca_components.transform(scaler.transform(x[train_all]))
    test_features = pca_components.transform(scaler.transform(x[test_idx]))

    # Layer-resolved intrinsic dimension uses independent training-only fits.
    pca_rows: list[dict[str, Any]] = []
    for n_layers in sorted(np.unique(layers)):
        candidates = train_all[layers[train_all] == n_layers]
        chosen = _balanced_indices(y, candidates, min(config.pca_fit_cap, len(candidates)), config.seed + n_layers)
        layer_scaler = libs["StandardScaler"]().fit(x[chosen])
        transformed = layer_scaler.transform(x[chosen])
        layer_pca = libs["PCA"](svd_solver="full").fit(transformed)
        pca_rows.append({"n_layers": int(n_layers), **_pca_summary(transformed, layer_pca)})
    pd.DataFrame(pca_rows).to_csv(tables / "intrinsic_dimension_by_layer.csv", index=False)
    (tables / "pca_global.json").write_text(json.dumps(global_pca, indent=2), encoding="utf-8")

    # Baselines.
    baseline_relative = _balanced_indices(
        y[train_all], np.arange(len(train_all)), min(config.baseline_train_cap, len(train_all)), config.seed + 21
    )
    baseline_idx = train_all[baseline_relative]
    position = {original: pos for pos, original in enumerate(train_all.tolist())}
    baseline_feature_rows = np.array([position[i] for i in baseline_idx])
    x_train = train_features_all[baseline_feature_rows]
    y_train = y[baseline_idx]
    baseline_rows: list[dict[str, Any]] = []
    predictions: dict[str, np.ndarray] = {}
    for model_position, name in enumerate(config.models):
        started = time.perf_counter()
        estimator = _model(name, config.seed + model_position, len(x_train), libs)
        estimator.fit(x_train, y_train)
        pred = estimator.predict(test_features)
        predictions[name] = pred
        baseline_rows.append({
            "model": name, "train_samples": len(x_train),
            **_metrics(y[test_idx], pred, libs), "runtime_seconds": time.perf_counter() - started
        })
        matrix = libs["confusion_matrix"](y[test_idx], pred, labels=np.arange(len(state_names)))
        pd.DataFrame(matrix, index=state_names, columns=state_names).to_csv(
            tables / f"confusion_{name}.csv"
        )
    baseline_df = pd.DataFrame(baseline_rows).sort_values("balanced_accuracy", ascending=False)
    baseline_df.to_csv(tables / "baseline_metrics.csv", index=False)

    best_name = str(baseline_df.iloc[0]["model"])
    best_pred = predictions[best_name]
    best_matrix = libs["confusion_matrix"](
        y[test_idx], best_pred, labels=np.arange(len(state_names)), normalize="true"
    )
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(best_matrix, vmin=0, vmax=1, cmap="Blues")
    ax.set_xticks(range(len(state_names)), labels=state_names, rotation=45, ha="right")
    ax.set_yticks(range(len(state_names)), labels=state_names)
    ax.set(xlabel="Predicted", ylabel="True", title=f"Normalized confusion matrix: {best_name}")
    for row in range(len(state_names)):
        for col in range(len(state_names)):
            ax.text(col, row, f"{best_matrix[row, col]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(image, ax=ax); fig.tight_layout()
    fig.savefig(figures / "best_model_confusion_matrix.png", dpi=180); plt.close(fig)

    # Learning curves with balanced subsets and repeated seeds.
    learning_rows: list[dict[str, Any]] = []
    for size in config.learning_curve_sizes:
        if size > len(train_all) or size < len(state_names):
            continue
        for repeat in range(config.learning_curve_repeats):
            chosen_relative = _balanced_indices(
                y[train_all], np.arange(len(train_all)), size,
                config.seed + size * 100 + repeat
            )
            for model_position, name in enumerate(config.learning_curve_models):
                estimator = _model(name, config.seed + repeat + model_position, size, libs)
                estimator.fit(train_features_all[chosen_relative], y[train_all[chosen_relative]])
                pred = estimator.predict(test_features)
                learning_rows.append({
                    "model": name, "train_samples": size, "repeat": repeat,
                    **_metrics(y[test_idx], pred, libs)
                })
    learning_df = pd.DataFrame(learning_rows)
    learning_df.to_csv(tables / "learning_curves_raw.csv", index=False)
    learning_summary = (
        learning_df.groupby(["model", "train_samples"])[["balanced_accuracy", "macro_f1"]]
        .agg(["mean", "std"]).reset_index()
    )
    learning_summary.columns = ["_".join(filter(None, map(str, col))).rstrip("_") for col in learning_summary.columns]
    learning_summary.to_csv(tables / "learning_curves_summary.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 5))
    for name in config.learning_curve_models:
        subset = learning_df[learning_df["model"] == name]
        grouped = subset.groupby("train_samples")["balanced_accuracy"]
        means, stds = grouped.mean(), grouped.std().fillna(0)
        ax.errorbar(means.index, means.values, yerr=stds.values, marker="o", capsize=3, label=name)
    ax.axhline(1.0 / len(state_names), color="black", linestyle="--", linewidth=1, label="chance")
    ax.set(xlabel="Training samples", ylabel="Balanced accuracy", title="Classical learning curves")
    ax.set_xscale("log"); ax.set_ylim(0, 1.03); ax.legend(); fig.tight_layout()
    fig.savefig(figures / "learning_curves.png", dpi=180); plt.close(fig)

    # Best-model performance sliced by layer count and measurement noise.
    slice_rows: list[dict[str, Any]] = []
    for dimension, values in (("n_layers", layers[test_idx]), ("noise_sigma", noise[test_idx])):
        for value in sorted(np.unique(values)):
            mask = values == value
            slice_rows.append({
                "dimension": dimension, "value": float(value), "count": int(mask.sum()),
                **_metrics(y[test_idx][mask], best_pred[mask], libs)
            })
    pd.DataFrame(slice_rows).to_csv(tables / "best_model_slices.csv", index=False)

    # Explicit go/no-go rule fixed before inspecting results.
    small = learning_df[learning_df["train_samples"] <= 250]
    small_best = float(small["balanced_accuracy"].max()) if len(small) else float("nan")
    full_best = float(baseline_df.iloc[0]["balanced_accuracy"])
    if np.isfinite(small_best) and small_best >= 0.98:
        decision = "REDESIGN_TOO_EASY"
        reason = "A classical model reached at least 0.98 balanced accuracy with no more than 250 samples."
    elif full_best <= 0.30:
        decision = "REDESIGN_TOO_HARD"
        reason = "No classical baseline substantially exceeded the 0.20 chance level."
    else:
        decision = "PROCEED_TO_QUANTUM_KERNELS"
        reason = "The task is learnable but did not trigger the prespecified triviality threshold."
    report = {
        "analysis_version": ANALYSIS_VERSION,
        "configuration": asdict(config),
        "dataset_samples": int(len(x)), "train_samples": int(len(train_all)),
        "test_samples": int(len(test_idx)), "classes": state_names,
        "global_pca": global_pca, "encoded_pca99_dimensions": int(n_components),
        "best_baseline": baseline_df.iloc[0].to_dict(),
        "best_small_data_balanced_accuracy": small_best,
        "go_no_go_decision": decision, "decision_reason": reason,
    }
    (output / "analysis_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
