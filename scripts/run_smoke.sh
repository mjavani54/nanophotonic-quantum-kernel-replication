#!/usr/bin/env bash
set -euo pipefail

PYTHONPATH=src python -m unittest discover -s tests -v
PYTHONPATH=src python -m nanoqml_data.cli generate --config configs/smoke_test.json
PYTHONPATH=src python -m nanoqml_data.cli qc --dataset outputs/smoke_test
PYTHONPATH=src python -m nanoqml_data.cli paired-analyze --config configs/paired_analysis_smoke.json
PYTHONPATH=src python -m nanoqml_data.cli quantum-screen --config configs/quantum_screening_smoke.json
PYTHONPATH=src python -m nanoqml_data.cli diagnose --config configs/diagnostic_smoke.json
