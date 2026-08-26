# Contributing

Contributions that improve correctness, reproducibility, documentation, or test
coverage are welcome.

## Before opening a pull request

1. Create a branch from the current default branch.
2. Install the package with `python -m pip install -e '.[analysis]'`.
3. Run `PYTHONPATH=src python -m unittest discover -s tests -v`.
4. Add or update tests for behavioral changes.
5. Do not modify frozen replication configurations without explaining why a new
   protocol version is scientifically necessary.
6. Do not overwrite included result tables with outputs from a changed protocol.

## Scientific integrity

Changes that access a test set during model selection, discard unfavorable seeds,
or weaken a classical control must be identified explicitly. New exploratory
analyses should write to a new output directory and should not be described as
confirmatory replication.

## Reporting problems

Open a GitHub issue with the operating system, Python version, command, configuration
file, and full traceback. Do not include credentials or private filesystem details.
