# Processed study data

This directory contains the locked, de-identified inputs used for the saved
experiments. The files are transformed study extracts, not the original
PhysioNet source tables.

## Upstream datasets

| Repository directory | Upstream dataset | Access and licence |
|---|---|---|
| `eICU/` | [eICU Collaborative Research Database Demo v2.0.1](https://physionet.org/content/eicu-crd-demo/2.0.1/) | PhysioNet Open Access; Open Data Commons Open Database License v1.0 |
| `ICU-2012/` | [PhysioNet/Computing in Cardiology Challenge 2012 v1.0.0](https://physionet.org/content/challenge-2012/1.0.0/) | PhysioNet Open Access; Open Data Commons Attribution License v1.0 |

Users remain responsible for following the upstream licences and citation
requirements.

## Directory contents

```text
data/
├── eICU/processed/
│   ├── ehr_records_compact.jsonl      1,607 model-input records
│   ├── ehr_records_audit.jsonl        1,607 preparation audit records
│   ├── mortality_labels.csv           Outcomes held separate from inference
│   └── preparation_metadata.json      Cohort and transformation checks
└── ICU-2012/processed/
    ├── ehr_records_compact.jsonl      Locked 1,607-record paper sample
    ├── mortality_labels.csv           Locked sample outcomes
    └── full/
        ├── ehr_records_compact.jsonl  12,000 eligible source records
        └── mortality_labels.csv       Eligible-population outcomes
```

Each compact JSONL row represents one ICU encounter and contains the structured
first-24-hour evidence supplied to the model. Outcomes are stored separately
and were not included in the model inputs. The `full/` ICU-2012 files document
the population from which the proportional mortality-stratified paper sample
was selected.

The processed files retain de-identified encounter identifiers and clinical
values from the public datasets. Do not attempt re-identification. These data
and all generated outputs are for methodological research only and must not be
used for clinical care.
