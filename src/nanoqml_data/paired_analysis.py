"""Paired reference/observed spectral decoding and magnitude regression."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .analysis import _balanced_indices, _imports, _metrics, _model, load_dataset


PAIRED_ANALYSIS_VERSION = "0.3.0"
PERTURBATION_NAMES = (
    "systematic_thickness_bias", "random_fabrication_disorder",
    "material_index_drift", "environmental_index_change",
)


@dataclass(frozen=True)
class PairedAnalysisConfig:
    dataset_dir: str
    output_dir: str
    seed: int = 20260825
    fit_cap: int = 10000
    representations: tuple[str, ...] = (
        "difference", "normalized_difference", "two_channel", "phase_fourier"
    )
    classification_models: tuple[str, ...] = (
        "dummy", "logistic", "linear_svm", "rbf_svm", "random_forest", "mlp"
    )
    learning_curve_models: tuple[str, ...] = ("logistic", "rbf_svm")
    learning_curve_sizes: tuple[int, ...] = (40, 100, 250, 500, 1000, 2000)
    learning_curve_repeats: int = 5
    regression_models: tuple[str, ...] = ("ridge", "rbf_svr", "random_forest")

    @classmethod
    def from_json(cls, path: str | Path) -> "PairedAnalysisConfig":
        values = json.loads(Path(path).read_text(encoding="utf-8"))
        for key in (
            "representations", "classification_models", "learning_curve_models",
            "learning_curve_sizes", "regression_models"
        ):
            values[key] = tuple(values[key])
        return cls(**values)

    def validate(self) -> None:
        valid_rep = {"difference", "normalized_difference", "two_channel", "phase_fourier"}
        valid_reg = {"ridge", "rbf_svr", "random_forest"}
        if set(self.representations) - valid_rep:
            raise ValueError(f"Unknown representations: {set(self.representations) - valid_rep}")
        if set(self.regression_models) - valid_reg:
            raise ValueError(f"Unknown regression models: {set(self.regression_models) - valid_reg}")
        if self.fit_cap <= 0 or self.learning_curve_repeats <= 0:
            raise ValueError("fit_cap and learning_curve_repeats must be positive")


def build_pairs(
    spectra: np.ndarray, metadata: Any
) -> tuple[np.ndarray, np.ndarray, np.ndarray, Any]:
    """Return reference spectra, observed spectra, remapped labels, and pair metadata."""
    nominal_rows = metadata[metadata["state_label"] == 0]
    reference_index = dict(zip(nominal_rows["base_design_id"].astype(str), nominal_rows.index))
    changed = metadata[metadata["state_label"] > 0].copy()
    references: list[int] = []
    for base_id in changed["base_design_id"].astype(str):
        if base_id not in reference_index:
            raise ValueError(f"Missing nominal reference for {base_id}")
        references.append(int(reference_index[base_id]))
    reference_splits = metadata.loc[references, "split"].astype(str).to_numpy()
    changed_splits = changed["split"].astype(str).to_numpy()
    if not np.array_equal(reference_splits, changed_splits):
        raise ValueError("A paired nominal reference crosses a dataset split")
    observed_indices = changed.index.to_numpy(dtype=int)
    labels = changed["state_label"].to_numpy(dtype=int) - 1
    changed = changed.reset_index(drop=True)
    changed["reference_row"] = references
    changed["observed_row"] = observed_indices
    return spectra[np.asarray(references)], spectra[observed_indices], labels, changed


def make_representation(reference: np.ndarray, observed: np.ndarray, name: str) -> np.ndarray:
    delta = observed - reference
    if name == "difference":
        return delta.astype(np.float32)
    if name == "normalized_difference":
        return (delta / (np.abs(reference) + 0.02)).astype(np.float32)
    if name == "two_channel":
        return np.concatenate([reference, observed], axis=1).astype(np.float32)
    if name == "phase_fourier":
        spectrum = np.fft.rfft(delta, axis=1)[:, 1:]
        return np.concatenate([spectrum.real, spectrum.imag], axis=1).astype(np.float32)
    raise ValueError(name)


def _fit_transform(
    features: np.ndarray, y: np.ndarray, train_idx: np.ndarray,
    validation_idx: np.ndarray, test_idx: np.ndarray, cap: int, seed: int, libs: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    chosen = _balanced_indices(y, train_idx, min(cap, len(train_idx)), seed)
    scaler = libs["StandardScaler"]().fit(features[chosen])
    fit_scaled = scaler.transform(features[chosen])
    full_pca = libs["PCA"](svd_solver="full").fit(fit_scaled)
    cumulative = np.cumsum(full_pca.explained_variance_ratio_)
    pca99 = int(np.searchsorted(cumulative, 0.99) + 1)
    pca = libs["PCA"](n_components=pca99, svd_solver="full").fit(fit_scaled)
    summary = {
        "fit_samples": int(len(chosen)), "input_dimensions": int(features.shape[1]),
        "pca99": pca99,
        "participation_ratio": float(
            full_pca.explained_variance_.sum() ** 2 /
            np.square(full_pca.explained_variance_).sum()
        ),
        "pc1_fraction": float(full_pca.explained_variance_ratio_[0]),
    }
    transform = lambda idx: pca.transform(scaler.transform(features[idx]))
    return transform(train_idx), transform(validation_idx), transform(test_idx), summary


def _regressor(name: str, seed: int, libs: dict[str, Any]) -> Any:
    if name == "ridge":
        return libs["Ridge"](alpha=1.0)
    if name == "rbf_svr":
        return libs["SVR"](C=10.0, epsilon=0.05, gamma="scale", cache_size=2048)
    if name == "random_forest":
        return libs["RandomForestRegressor"](
            n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=seed
        )
    raise ValueError(name)


def _regression_metrics(y_true: np.ndarray, pred: np.ndarray, target_range: float, libs: dict[str, Any]) -> dict[str, float]:
    return {
        "mae": float(libs["mean_absolute_error"](y_true, pred)),
        "rmse": float(np.sqrt(libs["mean_squared_error"](y_true, pred))),
        "r2": float(libs["r2_score"](y_true, pred)),
        "normalized_mae": float(libs["mean_absolute_error"](y_true, pred) / max(target_range, 1e-12)),
    }


def run_paired_analysis(config: PairedAnalysisConfig) -> dict[str, Any]:
    config.validate()
    libs = _imports()
    # Regression imports are kept here so generator-only installations remain lightweight.
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import Ridge
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from sklearn.svm import SVR
    libs.update(locals())
    plt, pd = libs["plt"], libs["pd"]
    output = Path(config.output_dir).resolve()
    tables, figures = output / "tables", output / "figures"
    tables.mkdir(parents=True, exist_ok=True); figures.mkdir(parents=True, exist_ok=True)

    spectra, wavelength, metadata = load_dataset(config.dataset_dir)
    reference, observed, y, pairs = build_pairs(spectra, metadata)
    splits = pairs["split"].astype(str).to_numpy()
    layers = pairs["n_layers"].to_numpy(dtype=int)
    target = pairs["perturbation_signed"].to_numpy(dtype=float)
    train_idx = np.flatnonzero(splits == "train")
    validation_idx = np.flatnonzero(splits == "validation")
    test_idx = np.flatnonzero(splits == "test")
    if min(len(train_idx), len(validation_idx), len(test_idx)) == 0:
        raise ValueError("Paired analysis requires nonempty train, validation, and test splits")

    # Visualize paired physical signatures.
    delta = observed - reference
    fig, ax = plt.subplots(figsize=(9, 5))
    for label, name in enumerate(PERTURBATION_NAMES):
        values = delta[train_idx[y[train_idx] == label]]
        ax.plot(wavelength, values.mean(axis=0), label=name)
    ax.set(xlabel="Wavelength (nm)", ylabel="Mean delta reflectance",
           title="Paired perturbation signatures")
    ax.axhline(0, color="black", linewidth=0.7); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(figures / "paired_mean_signatures.png", dpi=180); plt.close(fig)

    validation_rows: list[dict[str, Any]] = []
    pca_rows: list[dict[str, Any]] = []
    transformed: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for rep_position, representation in enumerate(config.representations):
        features = make_representation(reference, observed, representation)
        x_train, x_validation, x_test, pca_summary = _fit_transform(
            features, y, train_idx, validation_idx, test_idx, config.fit_cap,
            config.seed + 100 * rep_position, libs
        )
        transformed[representation] = (x_train, x_validation, x_test)
        pca_rows.append({"representation": representation, **pca_summary})
        train_relative = _balanced_indices(
            y[train_idx], np.arange(len(train_idx)), min(config.fit_cap, len(train_idx)),
            config.seed + 1000 + rep_position
        )
        for model_position, model_name in enumerate(config.classification_models):
            started = time.perf_counter()
            estimator = _model(model_name, config.seed + model_position, len(train_relative), libs)
            estimator.fit(x_train[train_relative], y[train_idx[train_relative]])
            pred = estimator.predict(x_validation)
            validation_rows.append({
                "representation": representation, "model": model_name,
                "train_samples": int(len(train_relative)),
                **_metrics(y[validation_idx], pred, libs),
                "runtime_seconds": time.perf_counter() - started,
            })
    validation_df = pd.DataFrame(validation_rows).sort_values(
        ["balanced_accuracy", "macro_f1"], ascending=False
    )
    validation_df.to_csv(tables / "paired_validation_model_selection.csv", index=False)
    pd.DataFrame(pca_rows).to_csv(tables / "paired_representation_dimensions.csv", index=False)

    selected = validation_df.iloc[0]
    best_rep, best_model = str(selected["representation"]), str(selected["model"])
    x_train, x_validation, x_test = transformed[best_rep]
    train_relative = _balanced_indices(
        y[train_idx], np.arange(len(train_idx)), min(config.fit_cap, len(train_idx)), config.seed + 5000
    )
    final_classifier = _model(best_model, config.seed + 5001, len(train_relative), libs)
    final_classifier.fit(x_train[train_relative], y[train_idx[train_relative]])
    test_pred = final_classifier.predict(x_test)
    test_metrics = _metrics(y[test_idx], test_pred, libs)
    matrix = libs["confusion_matrix"](
        y[test_idx], test_pred, labels=np.arange(4), normalize="true"
    )
    pd.DataFrame(matrix, index=PERTURBATION_NAMES, columns=PERTURBATION_NAMES).to_csv(
        tables / "paired_final_confusion_matrix.csv"
    )
    fig, ax = plt.subplots(figsize=(7, 6)); image = ax.imshow(matrix, vmin=0, vmax=1, cmap="Blues")
    ax.set_xticks(range(4), labels=PERTURBATION_NAMES, rotation=45, ha="right")
    ax.set_yticks(range(4), labels=PERTURBATION_NAMES)
    ax.set(xlabel="Predicted", ylabel="True", title=f"Paired final test: {best_rep} + {best_model}")
    for row in range(4):
        for col in range(4):
            ax.text(col, row, f"{matrix[row, col]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(image, ax=ax); fig.tight_layout()
    fig.savefig(figures / "paired_final_confusion_matrix.png", dpi=180); plt.close(fig)

    # Validation learning curves use the selected representation, preserving the test set.
    curve_rows: list[dict[str, Any]] = []
    for size in config.learning_curve_sizes:
        if size > len(train_idx) or size < 4:
            continue
        for repeat in range(config.learning_curve_repeats):
            chosen = _balanced_indices(
                y[train_idx], np.arange(len(train_idx)), size,
                config.seed + size * 100 + repeat
            )
            for position, name in enumerate(config.learning_curve_models):
                estimator = _model(name, config.seed + repeat + position, size, libs)
                estimator.fit(x_train[chosen], y[train_idx[chosen]])
                pred = estimator.predict(x_validation)
                curve_rows.append({
                    "representation": best_rep, "model": name, "train_samples": size,
                    "repeat": repeat, **_metrics(y[validation_idx], pred, libs)
                })
    curve_df = pd.DataFrame(curve_rows)
    curve_df.to_csv(tables / "paired_learning_curves_raw.csv", index=False)
    curve_summary = curve_df.groupby(["model", "train_samples"])[
        ["balanced_accuracy", "macro_f1"]
    ].agg(["mean", "std"]).reset_index()
    curve_summary.columns = ["_".join(filter(None, map(str, col))).rstrip("_") for col in curve_summary.columns]
    curve_summary.to_csv(tables / "paired_learning_curves_summary.csv", index=False)

    # Conditional perturbation-magnitude regression; select on validation, report test once.
    regression_selection: list[dict[str, Any]] = []
    regression_test: list[dict[str, Any]] = []
    for label, state_name in enumerate(PERTURBATION_NAMES):
        tr = np.flatnonzero(y[train_idx] == label)
        va = np.flatnonzero(y[validation_idx] == label)
        te = np.flatnonzero(y[test_idx] == label)
        if len(tr) > config.fit_cap // 4:
            rng = np.random.default_rng(config.seed + label)
            tr = rng.choice(tr, config.fit_cap // 4, replace=False)
        mean, std = float(target[train_idx[tr]].mean()), float(target[train_idx[tr]].std())
        std = max(std, 1e-12)
        target_range = float(np.ptp(target[train_idx[tr]]))
        candidates: list[tuple[float, str, Any]] = []
        for position, name in enumerate(config.regression_models):
            estimator = _regressor(name, config.seed + label * 10 + position, libs)
            estimator.fit(x_train[tr], (target[train_idx[tr]] - mean) / std)
            val_pred = estimator.predict(x_validation[va]) * std + mean
            metrics = _regression_metrics(target[validation_idx[va]], val_pred, target_range, libs)
            regression_selection.append({"state": state_name, "model": name, **metrics})
            candidates.append((metrics["normalized_mae"], name, estimator))
        _, selected_name, selected_estimator = min(candidates, key=lambda item: item[0])
        pred = selected_estimator.predict(x_test[te]) * std + mean
        regression_test.append({
            "state": state_name, "selected_model": selected_name,
            "test_samples": int(len(te)),
            **_regression_metrics(target[test_idx[te]], pred, target_range, libs)
        })
    pd.DataFrame(regression_selection).to_csv(tables / "magnitude_regression_validation.csv", index=False)
    pd.DataFrame(regression_test).to_csv(tables / "magnitude_regression_test.csv", index=False)

    # Layer-resolved final classifier behavior.
    layer_rows: list[dict[str, Any]] = []
    for n_layers in sorted(np.unique(layers[test_idx])):
        mask = layers[test_idx] == n_layers
        layer_rows.append({"n_layers": int(n_layers), "count": int(mask.sum()),
                           **_metrics(y[test_idx][mask], test_pred[mask], libs)})
    pd.DataFrame(layer_rows).to_csv(tables / "paired_test_by_layer.csv", index=False)

    small = curve_df[curve_df["train_samples"] <= 250]
    small_best = float(small["balanced_accuracy"].max()) if len(small) else float("nan")
    if np.isfinite(small_best) and small_best >= 0.98:
        decision, reason = "REDESIGN_TOO_EASY", (
            "A paired classical model reached at least 0.98 validation balanced accuracy with at most 250 samples."
        )
    elif test_metrics["balanced_accuracy"] < 0.35:
        decision, reason = "REDESIGN_TOO_HARD", (
            "The validation-selected paired model remained below 0.35 balanced accuracy on the untouched test set."
        )
    else:
        decision, reason = "PROCEED_TO_QUANTUM_KERNELS", (
            "The paired task is learnable and does not cross the prespecified small-data triviality threshold."
        )
    report = {
        "paired_analysis_version": PAIRED_ANALYSIS_VERSION,
        "configuration": asdict(config),
        "pair_count": int(len(y)), "train_pairs": int(len(train_idx)),
        "validation_pairs": int(len(validation_idx)), "test_pairs": int(len(test_idx)),
        "classes": list(PERTURBATION_NAMES), "chance_balanced_accuracy": 0.25,
        "selected_representation": best_rep, "selected_classifier": best_model,
        "selection_validation_metrics": {
            "balanced_accuracy": float(selected["balanced_accuracy"]),
            "macro_f1": float(selected["macro_f1"]),
        },
        "final_test_metrics": test_metrics,
        "best_small_data_validation_balanced_accuracy": small_best,
        "go_no_go_decision": decision, "decision_reason": reason,
    }
    (output / "paired_analysis_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report

