# Dataset documentation

## Physical system

The generator models alternating TiO2/SiO2 multilayers at normal incidence using
a transfer-matrix solver. Layer counts are 8, 10, 12, 14, and 20. Thicknesses are
sampled uniformly from 40 to 200 nm. Reflectance is evaluated from 400 to 700 nm
in 1-nm increments.

## State labels

| Original label | State | Paired label |
|---:|---|---:|
| 0 | Nominal reference | Not classified |
| 1 | Systematic thickness bias | 0 |
| 2 | Random fabrication disorder | 1 |
| 3 | High-index material drift | 2 |
| 4 | Environmental-index change | 3 |

## Pair construction

Every perturbed spectrum is paired with the nominal spectrum having the same
`base_design_id`. The primary representation is
`reflectance_observed - reflectance_reference`.

## Leakage prevention

All five states derived from a nominal geometry receive the same split. Quality
control rejects any dataset in which a `base_design_id` occurs in more than one
of train, validation, or test.

## Generated layout

```text
outputs/<dataset>/
├── manifest.json
├── metadata.csv
├── qc_report.json
└── spectra/
    ├── spectra_00000.npz
    └── ...
```

Each spectrum shard stores wavelength, identifiers, clean reflectance, observed
reflectance, and clean transmittance. Metadata record geometry, perturbation,
measurement, class, split, seed, shard, and row information.

## Why raw data are not committed

The raw arrays are large and are generated deterministically. Git is not an
appropriate distribution mechanism for those shards. A future archival data DOI
should contain the generated datasets if exact byte-level preservation is required.

## Physical limitations

- The TiO2 relation is a lossless reference dispersion.
- The environmental change is symmetric on both sides of the stack.
- The solver uses normal incidence.
- The benchmark is synthetic and does not substitute for experimental validation.
