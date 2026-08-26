import tempfile
import unittest
from pathlib import Path

import numpy as np

from nanoqml_data.dataset import DatasetConfig, generate_dataset
from nanoqml_data.measurement import MeasurementParameters, apply_measurement_model
from nanoqml_data.perturbations import create_state
from nanoqml_data.qc import validate_dataset
from nanoqml_data.tmm import reflectance_transmittance


class TMMTests(unittest.TestCase):
    def setUp(self):
        self.wavelength = np.arange(400.0, 701.0)

    def test_energy_conservation(self):
        r, t = reflectance_transmittance(
            np.array([70.0, 100.0] * 4), self.wavelength, material_model="constant_validation"
        )
        self.assertLess(np.max(np.abs(r + t - 1.0)), 1e-12)
        self.assertTrue(np.all((r >= 0.0) & (r <= 1.0)))

    def test_zero_contrast_is_transparent(self):
        # A stack whose layers and boundaries all have n=1 is represented by
        # scaling neither built-in material, so test the zero-thickness limit
        # numerically instead.
        r, _ = reflectance_transmittance(
            np.array([1e-9, 1e-9]), self.wavelength, material_model="constant_validation"
        )
        self.assertLess(float(np.max(r)), 1e-18)


class PerturbationTests(unittest.TestCase):
    def test_random_disorder_has_zero_mean_fractional_shift(self):
        d = np.full(20, 100.0)
        state = create_state(2, d, np.random.default_rng(7))
        self.assertAlmostEqual(float(np.mean(state.thicknesses_nm / d - 1.0)), 0.0, places=14)

    def test_nominal_is_unchanged(self):
        d = np.arange(8.0) + 50.0
        state = create_state(0, d, np.random.default_rng(1))
        np.testing.assert_array_equal(state.thicknesses_nm, d)


class MeasurementTests(unittest.TestCase):
    def test_identity_measurement(self):
        wl = np.arange(400.0, 701.0)
        r = np.linspace(0.0, 1.0, len(wl))
        out = apply_measurement_model(
            r, wl, MeasurementParameters(0.0, 0.0, 0.0, 0.0), np.random.default_rng(1)
        )
        np.testing.assert_array_equal(out, r)


class DatasetTests(unittest.TestCase):
    def test_tiny_generation_and_qc(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = DatasetConfig(
                output_dir=str(Path(tmp) / "dataset"),
                layer_counts=(8,),
                base_designs_per_layer_count=10,
                material_model="constant_validation",
                shard_size=17,
                noise_mode="none",
            )
            manifest = generate_dataset(config)
            self.assertEqual(manifest["sample_count"], 50)
            report = validate_dataset(config.output_dir)
            self.assertTrue(report["passed"], report["errors"])


class AnalysisTests(unittest.TestCase):
    def test_tiny_classical_analysis(self):
        from nanoqml_data.analysis import AnalysisConfig, run_analysis
        with tempfile.TemporaryDirectory() as tmp:
            dataset_dir = Path(tmp) / "dataset"
            output_dir = Path(tmp) / "analysis"
            generate_dataset(DatasetConfig(
                output_dir=str(dataset_dir), layer_counts=(8,),
                base_designs_per_layer_count=20, material_model="constant_validation",
                shard_size=50, noise_mode="sampled",
            ))
            report = run_analysis(AnalysisConfig(
                dataset_dir=str(dataset_dir), output_dir=str(output_dir),
                pca_fit_cap=70, baseline_train_cap=70,
                models=("dummy", "logistic"), learning_curve_models=("logistic",),
                learning_curve_sizes=(25, 50), learning_curve_repeats=1,
                representative_per_class=1,
            ))
            self.assertIn(report["go_no_go_decision"], {
                "PROCEED_TO_QUANTUM_KERNELS", "REDESIGN_TOO_EASY", "REDESIGN_TOO_HARD"
            })
            self.assertTrue((output_dir / "analysis_report.json").exists())

    def test_tiny_paired_analysis(self):
        from nanoqml_data.paired_analysis import PairedAnalysisConfig, run_paired_analysis
        with tempfile.TemporaryDirectory() as tmp:
            dataset_dir = Path(tmp) / "dataset"
            output_dir = Path(tmp) / "paired"
            generate_dataset(DatasetConfig(
                output_dir=str(dataset_dir), layer_counts=(8,),
                base_designs_per_layer_count=20, material_model="constant_validation",
                shard_size=50, noise_mode="sampled",
            ))
            report = run_paired_analysis(PairedAnalysisConfig(
                dataset_dir=str(dataset_dir), output_dir=str(output_dir), fit_cap=60,
                representations=("difference",), classification_models=("dummy", "logistic"),
                learning_curve_models=("logistic",), learning_curve_sizes=(20, 40),
                learning_curve_repeats=1, regression_models=("ridge",),
            ))
            self.assertEqual(report["pair_count"], 80)
            self.assertTrue((output_dir / "paired_analysis_report.json").exists())


class QuantumKernelTests(unittest.TestCase):
    def test_screening_config_accepts_near_balanced_size(self):
        from nanoqml_data.quantum_screening import QuantumScreeningConfig
        QuantumScreeningConfig(
            dataset_dir="unused", output_dir="unused", training_sizes=(40, 100, 250, 500)
        ).validate()

    def test_state_normalization_and_kernel_psd(self):
        from nanoqml_data.quantum_kernel import feature_map_states, quantum_kernel
        features = np.random.default_rng(3).normal(size=(12, 6))
        for name in ("angle", "reupload", "zz", "phase_coupling"):
            states = feature_map_states(features, qubits=3, depth=2, feature_map=name)
            np.testing.assert_allclose(np.linalg.norm(states, axis=1), 1.0, atol=1e-10)
            kernel = quantum_kernel(states)
            np.testing.assert_allclose(kernel, kernel.T, atol=1e-12)
            np.testing.assert_allclose(np.diag(kernel), 1.0, atol=1e-12)
            self.assertGreaterEqual(float(np.linalg.eigvalsh(kernel).min()), -1e-10)

    def test_depth_one_reupload_has_same_fidelity_kernel_as_angle_map(self):
        from nanoqml_data.quantum_kernel import feature_map_states, quantum_kernel
        features = np.random.default_rng(4).normal(size=(16, 4))
        angle = quantum_kernel(feature_map_states(features, 4, 1, "angle"))
        reupload = quantum_kernel(feature_map_states(features, 4, 1, "reupload"))
        np.testing.assert_allclose(angle, reupload, atol=1e-12)

    def test_tiny_quantum_screening(self):
        from nanoqml_data.quantum_screening import QuantumScreeningConfig, run_quantum_screening
        with tempfile.TemporaryDirectory() as tmp:
            dataset_dir = Path(tmp) / "dataset"
            output_dir = Path(tmp) / "quantum"
            generate_dataset(DatasetConfig(
                output_dir=str(dataset_dir), layer_counts=(8,),
                base_designs_per_layer_count=24, material_model="constant_validation",
                shard_size=60, noise_mode="sampled",
            ))
            report = run_quantum_screening(QuantumScreeningConfig(
                dataset_dir=str(dataset_dir), output_dir=str(output_dir), pca_fit_cap=64,
                qubit_counts=(2,), depths=(1,), feature_maps=("angle", "reupload"),
                training_sizes=(20, 40), repeats=1, validation_cap=20, test_cap=20,
            ))
            self.assertIn("selected_quantum_configuration", report)
            self.assertTrue((output_dir / "quantum_screening_report.json").exists())

    def test_tiny_failure_diagnosis(self):
        from nanoqml_data.diagnostics import DiagnosticConfig, run_diagnostics
        with tempfile.TemporaryDirectory() as tmp:
            dataset_dir = Path(tmp) / "dataset"
            output_dir = Path(tmp) / "diagnostics"
            generate_dataset(DatasetConfig(
                output_dir=str(dataset_dir), layer_counts=(8,),
                base_designs_per_layer_count=24, material_model="constant_validation",
                shard_size=60, noise_mode="sampled",
            ))
            report = run_diagnostics(DiagnosticConfig(
                dataset_dir=str(dataset_dir), output_dir=str(output_dir), pca_fit_cap=64,
                dimensions=(2,), feature_maps=("angle",), depths=(1,),
                angle_scales=(1.0,), c_values=(1.0,), gamma_multipliers=(1.0,),
                train_cap=40, validation_cap=20, test_cap=20,
                robustness_sigmas=(0.0, 0.1),
            ))
            self.assertIn(report["decision"], {
                "QUANTUM_DEFICIT_CONFIRMED", "QUANTUM_SIGNAL_REQUIRES_REPLICATION"
            })
            self.assertLess(report["depth_one_angle_reupload_max_kernel_error"], 1e-12)
            self.assertTrue((output_dir / "diagnostic_report.json").exists())

    def test_analytic_product_kernel_matches_statevector_kernel(self):
        from nanoqml_data.quantum_kernel import feature_map_states, quantum_kernel
        from nanoqml_data.replication import analytic_angle_kernel
        x = np.random.default_rng(17).normal(size=(15, 5))
        statevector = quantum_kernel(feature_map_states(x, 5, 1, "angle", 0.5))
        analytic = analytic_angle_kernel(x, angle_scale=0.5)
        np.testing.assert_allclose(statevector, analytic, atol=1e-12)

    def test_tiny_independent_replication(self):
        from nanoqml_data.replication import ReplicationConfig, run_replication
        with tempfile.TemporaryDirectory() as tmp:
            dataset_dir = Path(tmp) / "replication"
            output_dir = Path(tmp) / "results"
            generate_dataset(DatasetConfig(
                output_dir=str(dataset_dir), layer_counts=(8,),
                base_designs_per_layer_count=40, material_model="constant_validation",
                shard_size=80, noise_mode="sampled", seed=20260826,
            ))
            report = run_replication(ReplicationConfig(
                dataset_dir=str(dataset_dir), output_dir=str(output_dir), pca_fit_cap=100,
                train_cap=40, validation_cap=20, test_cap=20, stability_repeats=1,
                bootstrap_repeats=25, physical_noise_sigmas=(0.0, 0.001),
            ))
            self.assertTrue(report["angle_statevector_equals_analytic_product_predictions"])
            self.assertTrue((output_dir / "tables" / "replication_test_predictions.csv").exists())


if __name__ == "__main__":
    unittest.main()
