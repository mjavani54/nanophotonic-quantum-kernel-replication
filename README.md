# When Quantum Kernels Do Not Help

## Independent replication and classical equivalence in nanophotonic spectral-state decoding

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![Tests](https://github.com/OWNER/REPOSITORY/actions/workflows/tests.yml/badge.svg)](https://github.com/OWNER/REPOSITORY/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/code%20license-MIT-green.svg)](LICENSE)

This repository contains the complete code, frozen configurations, processed
results, figures, and manuscript for a leakage-safe study of quantum fidelity
kernels on physics-generated nanophotonic spectra.

The initial hypothesis was that a quantum feature map might improve small-sample
classification of multilayer-device perturbations. It did not survive the full
protocol. An apparent tuned improvement disappeared on an independently generated
50,000-spectrum dataset, and the selected angle-statevector kernel was shown to be
exactly equivalent to a classically computable product kernel.

The final conclusion is therefore deliberately limited:

> No replicated product-kernel improvement was observed. The study does not
> demonstrate computational or predictive quantum advantage.

## Principal replication result

| Task | Product kernel | RBF | Laplacian | Product - RBF (95% CI) | McNemar p |
|---|---:|---:|---:|---:|---:|
| Four class | 0.5445 | **0.5580** | 0.5425 | -0.0135 [-0.0305, 0.0035] | 0.140 |
| Fabrication binary | 0.7435 | 0.7895 | **0.7920** | -0.0460 [-0.0620, -0.0290] | 7.94e-8 |
| Index binary | 0.7660 | **0.7705** | 0.7680 | -0.0045 [-0.0135, 0.0055] | 0.426 |

The exact statevector angle kernel and its analytic product-kernel implementation
returned identical predictions for all 6,000 task-specific replication test cases.

![Replication test results](paper/figures/replication_tasks.png)

## Repository contents

```text
.
├── configs/                 Frozen JSON configurations for every study stage
├── docs/                    Reproducibility, data, and result documentation
├── paper/                   QMI-formatted manuscript and publication figures
├── results/                 Auditable processed outputs from Versions 0.3-0.6
├── scripts/                 Smoke-test and full-reproduction entry points
├── src/nanoqml_data/        Dataset, TMM, analysis, kernel, and replication code
├── tests/                   Automated physical and computational tests
├── .github/workflows/       Continuous-integration test workflow
├── CITATION.cff             Machine-readable citation metadata
├── LICENSE                  MIT license for source code
├── LICENSE-DATA             CC BY 4.0 notice for results and figures
└── pyproject.toml           Python package and dependencies
```

Raw spectrum shards are not committed because they are large and deterministically
regenerable from the frozen configuration files. The processed tables, predictions,
reports, and figures used in the manuscript are included.

## Installation

Python 3.10 or newer is required.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[analysis]'
```

On Windows PowerShell, activate with:

```powershell
.venv\Scripts\Activate.ps1
```

## Verify the repository

Run all automated tests before generating a large dataset:

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

The release contains 15 tests covering transfer-matrix physics, perturbations,
measurement behavior, dataset integrity, classical analysis, paired decoding,
state normalization, kernel positive semidefiniteness, angle/reupload invariance,
analytic/statevector equivalence, and miniature end-to-end replication.

For a short dataset and quality-control check:

```bash
bash scripts/run_smoke.sh
```

## Reproduce the independent result

The primary replication uses a new master seed, `20260826`. The replication code
rejects a dataset whose manifest records a different seed.

```bash
PYTHONPATH=src python -m nanoqml_data.cli generate \
  --config configs/replication_dataset_50k.json

PYTHONPATH=src python -m nanoqml_data.cli qc \
  --dataset outputs/replication_50k

PYTHONPATH=src python -m nanoqml_data.cli replicate \
  --config configs/replication_analysis.json
```

Or run the same sequence with:

```bash
bash scripts/run_replication.sh
```

The replication evaluates frozen models on 2,000 balanced test samples per task,
runs 20 validation-stability repetitions, saves every prediction, computes 2,000
stratified paired-bootstrap replicates, applies exact McNemar tests, and evaluates
shared reflectance-space noise.

The primary report is:

```text
replication_outputs/replication_50k/replication_report.json
```

## Complete staged workflow

The research proceeded through a sequence of increasingly demanding controls:

1. Generate and validate the development dataset (`configs/pilot.json`).
2. Run paired spectral decoding (`configs/paired_analysis_pilot.json`).
3. Screen exact simulated quantum kernels (`configs/quantum_screening_pilot.json`).
4. Diagnose dimension, scale, task, and robustness effects (`configs/diagnostic_pilot.json`).
5. Generate a new dataset and run the frozen replication
   (`configs/replication_dataset_50k.json`, `configs/replication_analysis.json`).

See [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) for exact commands and
expected checkpoints.

## Scientific boundaries

- The quantum calculations use exact NumPy statevectors, not quantum hardware.
- The selected depth-one angle map contains no entangling gates.
- Its fidelity kernel has the analytic classical form
  `prod_j cos^2((theta_j(x)-theta_j(x'))/2)`.
- A data-independent unitary applied after encoding cannot change a fidelity kernel.
- The TiO2 dispersion is a lossless reference model, not a universal deposited-film model.
- Results apply to the specified paired multilayer benchmark and tested feature maps.

## Manuscript

The submission-formatted Word manuscript is available at:

[paper/Quantum_Machine_Intelligence_Submission_Manuscript.docx](paper/Quantum_Machine_Intelligence_Submission_Manuscript.docx)

Before public release or journal submission, replace the marked placeholders for
email, funding, acknowledgments, and repository/archival identifiers.

## Citation

Citation metadata are provided in [CITATION.cff](CITATION.cff). After a DOI is
assigned, update both `CITATION.cff` and the manuscript data/code availability
statements.

## Licenses

- Source code is released under the [MIT License](LICENSE).
- Included result tables and figures are released under
  [Creative Commons Attribution 4.0](LICENSE-DATA).
- The manuscript remains an author work submitted for publication; journal terms
  may supersede repository distribution terms for the accepted version.

## Contact

Mohammad H. Javani  
Department of Cyber-Physical Systems  
Clark Atlanta University  
Email: **[add corresponding-author email before publication]**
