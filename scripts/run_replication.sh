#!/usr/bin/env bash
set -euo pipefail

PYTHONPATH=src python -m nanoqml_data.cli generate --config configs/replication_dataset_50k.json
PYTHONPATH=src python -m nanoqml_data.cli qc --dataset outputs/replication_50k
PYTHONPATH=src python -m nanoqml_data.cli replicate --config configs/replication_analysis.json
