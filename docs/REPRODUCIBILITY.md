# Reproducibility protocol

## Environment

- Python 3.10 or newer
- NumPy 1.24 or newer
- pandas 2.0 or newer
- scikit-learn 1.3 or newer
- Matplotlib 3.7 or newer

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[analysis]'
PYTHONPATH=src python -m unittest discover -s tests -v
```

## Development dataset

```bash
PYTHONPATH=src python -m nanoqml_data.cli generate --config configs/pilot.json
PYTHONPATH=src python -m nanoqml_data.cli qc --dataset outputs/pilot_50k
```

Expected scale: 50,000 spectra, 10,000 nominal geometries, and 40,000 paired
perturbation examples.

## Paired classical analysis

```bash
PYTHONPATH=src python -m nanoqml_data.cli paired-analyze \
  --config configs/paired_analysis_pilot.json
```

Expected final development-test checkpoint:

- selected representation: difference spectrum
- selected classifier: RBF SVM
- balanced accuracy: approximately 0.6238
- macro-F1: approximately 0.6102

## Quantum screening

```bash
PYTHONPATH=src python -m nanoqml_data.cli quantum-screen \
  --config configs/quantum_screening_pilot.json
```

Expected held-out screening checkpoint:

- selected quantum balanced accuracy: 0.4500
- dimension-matched RBF: 0.5325
- full PCA99 RBF: 0.5025

## Failure diagnosis

```bash
PYTHONPATH=src python -m nanoqml_data.cli diagnose \
  --config configs/diagnostic_pilot.json
```

The diagnostic test produced an unplanned product-kernel lead, 0.5250 versus
0.5025. This result is exploratory because it followed extensive tuning and did
not agree with the validation ranking.

## Independent replication

```bash
PYTHONPATH=src python -m nanoqml_data.cli generate \
  --config configs/replication_dataset_50k.json
PYTHONPATH=src python -m nanoqml_data.cli qc \
  --dataset outputs/replication_50k
PYTHONPATH=src python -m nanoqml_data.cli replicate \
  --config configs/replication_analysis.json
```

The replication dataset seed must be `20260826`. The program checks the dataset
manifest and stops if the seed differs.

Primary four-class endpoint:

- product/angle kernel: 0.5445 balanced accuracy
- matched RBF: 0.5580
- difference: -0.0135
- paired-bootstrap 95% CI: [-0.0305, 0.0035]
- exact McNemar p: 0.1403
- decision: `NO_REPLICATED_PRODUCT_KERNEL_IMPROVEMENT`

## Output comparison

Small floating-point differences may occur across BLAS and operating-system
implementations. Scientific decisions should agree exactly. Prediction-level
files allow direct comparison when summary metrics differ.

## Computational expectations

The full screening and replication are CPU- and memory-intensive. Exact 12-qubit
statevectors, repeated kernel construction, and 2,000-test-sample evaluation may
run quietly for long periods. Run the smoke workflow before committing resources
to the full protocol.
