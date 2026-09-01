# Evaluation workflow

This directory contains the scripts used to transform saved model executions
into the tables, confidence intervals, figures, and audit artifacts reported in
the manuscript.

The canonical narrative is [`analysis.md`](analysis.md). The result directory
index is [`outputs/README.md`](outputs/README.md).

## Comparison contract

- **ASI vs ASF:** within-run adaptive initial versus adaptive final. This is the
  revision comparison.
- **ASF vs FV:** final adaptive output versus a separately generated
  fixed-voting execution. This is an independent architecture benchmark and
  does not isolate revision.

All explanation and auditability measures are automated properties of saved
artifacts. They are not human-validated measures of explanation quality.

## 1. Normalize raw architecture outputs

The following commands regenerate the `adaptive_swarm/` and `fixed_voting/`
exports without modifying the raw JSONL executions.

### eICU

```bash
python evaluation/evaluate_results.py \
  --results evaluation/outputs/eICU/raw_result/adaptive_swarm_results.jsonl \
  --labels data/eICU/processed/mortality_labels.csv \
  --output-dir evaluation/outputs/eICU/adaptive_swarm

python evaluation/evaluate_results.py \
  --results evaluation/outputs/eICU/raw_result/fixed_voting_results.jsonl \
  --labels data/eICU/processed/mortality_labels.csv \
  --output-dir evaluation/outputs/eICU/fixed_voting
```

### ICU-2012

```bash
python evaluation/evaluate_results.py \
  --results evaluation/outputs/ICU-2012/raw_result/adaptive_swarm_results.jsonl \
  --labels data/ICU-2012/processed/mortality_labels.csv \
  --output-dir evaluation/outputs/ICU-2012/adaptive_swarm

python evaluation/evaluate_results.py \
  --results evaluation/outputs/ICU-2012/raw_result/fixed_voting_results.jsonl \
  --labels data/ICU-2012/processed/mortality_labels.csv \
  --output-dir evaluation/outputs/ICU-2012/fixed_voting
```

Main normalized qualitative outputs:

- `specialist_outputs_long.csv`: one row per specialist state, including
  rationale, evidence identifiers, abstention fields, and revision fields.
- `explanations_long.csv`: one final explanation per encounter, including
  supporting evidence, counterevidence, uncertainties, and disagreement.
- `case_audit.jsonl`: one reconstructable process record per encounter.
- `summary.json`: architecture-level descriptive summary.

These files contain visible model rationales and explanations, not hidden
chain-of-thought.

## 2. Reproduce ASI-to-ASF revision analyses

```bash
python evaluation/adaptive_ablation.py \
  --results evaluation/outputs/eICU/adaptive_swarm/case_audit.jsonl \
  --labels data/eICU/processed/mortality_labels.csv \
  --output-dir evaluation/outputs/eICU/adaptive_ablation

python evaluation/adaptive_ablation.py \
  --results evaluation/outputs/ICU-2012/adaptive_swarm/case_audit.jsonl \
  --labels data/ICU-2012/processed/mortality_labels.csv \
  --output-dir evaluation/outputs/ICU-2012/adaptive_ablation
```

This analysis reconstructs the initial adaptive aggregate from
`initial_specialist_outputs` and compares it with the saved final adaptive
aggregate.

## 3. Clustered explainability and auditability analyses

`clustered_bootstrap_analysis.py` contains the paired hospital-stay-clustered
analysis used for automated explanation and auditability indicators. Completed
dataset-specific outputs are retained under each dataset's
`clustered_bootstrap/` directory.

The paired bootstrap uses 10,000 replicates with seed `20260801`. The cluster
unit is `patienthealthsystemstayid`; every sampled hospital stay contributes all
of its ICU encounters, and the same sampled clusters are applied to both sides
of each paired comparison.

## 4. Predictive analyses and figures

`predictive_evaluation.py` and `predictive_metrics.py` contain the contextual
risk-score evaluation. Completed dataset-specific outputs are retained under
each dataset's `predictive_evaluation/` directory.

The output includes risk-score metrics, clustered intervals, paired
differences, confusion matrices, curve points, calibration bins, ASI-to-ASF
risk drift, exploratory threshold optimization, and SVG figures. The primary
analytic threshold is 0.50. Threshold-optimized findings are exploratory.

## 5. Validate implementation contracts

From the repository root:

```bash
python -m unittest discover -s tests -v
python scripts/run_icu2012_experiments.py --dry-run
```

The dry run does not create files or call the model. It validates the locked
cohort, label join, saved output schemas, shared model tag, and resume contract.
