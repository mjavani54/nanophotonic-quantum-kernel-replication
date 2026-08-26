# Result provenance

The committed `results/` directory contains processed outputs received from the
frozen development and replication runs.

| Directory | Protocol version | Role |
|---|---:|---|
| `paired_analysis_outputs` | 0.3 | Paired representation and classical baselines |
| `quantum_screening_outputs` | 0.4.1 | Broad exact-statevector screening |
| `diagnostic_outputs` | 0.5.0 | Dimension, scale, task, and robustness diagnosis |
| `replication_outputs` | 0.6.0 | Independent confirmatory endpoint |

The Version 0.5 gain is retained because excluding it would conceal the model
development path. It is not presented as confirmation. Version 0.6 is the primary
evidentiary endpoint.

Key machine-readable files:

- `results/paired_analysis_outputs/pilot_50k/paired_analysis_report.json`
- `results/quantum_screening_outputs/pilot_50k/quantum_screening_report.json`
- `results/diagnostic_outputs/pilot_50k/diagnostic_report.json`
- `results/replication_outputs/replication_50k/replication_report.json`
- `results/replication_outputs/replication_50k/tables/replication_test_predictions.csv`

The statevector and analytic product methods must have identical replication
predictions. The replication report records this invariant explicitly.
