"""Command-line interface."""

from __future__ import annotations

import argparse
import json

from .dataset import DatasetConfig, generate_dataset
from .qc import validate_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Nanophotonic dataset generator")
    sub = parser.add_subparsers(dest="command", required=True)
    generate = sub.add_parser("generate", help="Generate from a JSON configuration")
    generate.add_argument("--config", required=True)
    check = sub.add_parser("qc", help="Validate a generated dataset")
    check.add_argument("--dataset", required=True)
    analyze = sub.add_parser("analyze", help="Run classical characterization and baselines")
    analyze.add_argument("--config", required=True)
    paired = sub.add_parser("paired-analyze", help="Run paired spectral decoding and regression")
    paired.add_argument("--config", required=True)
    quantum = sub.add_parser("quantum-screen", help="Run exact simulated quantum-kernel screening")
    quantum.add_argument("--config", required=True)
    diagnose = sub.add_parser("diagnose", help="Run Version 0.5 quantum-kernel failure diagnosis")
    diagnose.add_argument("--config", required=True)
    replicate = sub.add_parser("replicate", help="Run frozen Version 0.6 independent replication")
    replicate.add_argument("--config", required=True)
    args = parser.parse_args()
    if args.command == "generate":
        result = generate_dataset(DatasetConfig.from_json(args.config))
    elif args.command == "qc":
        result = validate_dataset(args.dataset)
    elif args.command == "analyze":
        from .analysis import AnalysisConfig, run_analysis
        result = run_analysis(AnalysisConfig.from_json(args.config))
    elif args.command == "paired-analyze":
        from .paired_analysis import PairedAnalysisConfig, run_paired_analysis
        result = run_paired_analysis(PairedAnalysisConfig.from_json(args.config))
    elif args.command == "quantum-screen":
        from .quantum_screening import QuantumScreeningConfig, run_quantum_screening
        result = run_quantum_screening(QuantumScreeningConfig.from_json(args.config))
    elif args.command == "diagnose":
        from .diagnostics import DiagnosticConfig, run_diagnostics
        result = run_diagnostics(DiagnosticConfig.from_json(args.config))
    else:
        from .replication import ReplicationConfig, run_replication
        result = run_replication(ReplicationConfig.from_json(args.config))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
