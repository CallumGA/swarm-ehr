# Saved result artifacts

Results are organized first by dataset and then by provenance. Both dataset
directories use the same layout.

```text
evaluation/outputs/<dataset>/
├── raw_result/             Immutable completed LLM execution records
├── adaptive_swarm/         Normalized final adaptive artifacts (ASF)
├── fixed_voting/           Normalized independent FV artifacts
├── adaptive_ablation/      Within-run ASI-to-ASF revision analysis
├── clustered_bootstrap/    ASF-vs-FV explanation/auditability intervals
└── predictive_evaluation/  Risk-score metrics, drift tables, and figures
```

`<dataset>` is either `eICU` or `ICU-2012`.

## Provenance by directory

### `raw_result/`

Completed model executions written by the architecture runners. These are the
source artifacts for all downstream analysis and should be treated as fixed.

- `adaptive_swarm_results.jsonl`
- `fixed_voting_results.jsonl`

### `adaptive_swarm/` and `fixed_voting/`

Normalized descriptive and qualitative exports produced by
`evaluation/evaluate_results.py`.

Key files:

- `case_audit.jsonl`: encounter-level reconstructable process record
- `explanations_long.csv`: final explanation fields
- `specialist_outputs_long.csv`: specialist outputs and revisions
- `summary.json`: descriptive architecture summary
- `warning_categories.csv`: audit-warning counts
- `model_calls.csv`: model-call counts

### `adaptive_ablation/`

Within-run **ASI-to-ASF** analysis. These files evaluate revision-associated
change and do not involve FV.

Key files:

- `adaptive_ablation_summary.json`
- `case_level_initial_vs_final.csv`
- `revision_step_changes.csv`
- `prediction_transitions.csv`
- `risk_change_by_specialist.csv`

### `clustered_bootstrap/`

Matched-encounter **ASF-minus-FV** architecture comparisons for automated
explanation and auditability indicators. ASF and FV were independently
executed; these differences do not isolate revision.

Key files:

- `clustered_explainability_metrics.csv`
- `clustered_explainability_differences.csv`
- `clustered_auditability_metrics.csv`
- `clustered_auditability_differences.csv`
- `clustered_bootstrap_summary.json`

### `predictive_evaluation/`

Contextual risk-score evaluation for ASI, ASF, and FV.

Key files:

- `predictive_metrics.csv`
- `predictive_metric_differences.csv`
- `predictive_summary.json`
- `adaptive_risk_drift.csv`
- `prediction_transitions.csv`
- `confusion_matrices.csv`
- `threshold_optimization_exploratory.csv`
- `figures/`: reproducible SVG diagnostic figures

## Interpretation cautions

- Scores are uncalibrated risk scores, not calibrated mortality probabilities.
- A positive paired difference is not always favourable.
- The 0.50 threshold was fixed for primary operating-point analyses.
- Bootstrap intervals capture cohort-sampling uncertainty conditional on the
  saved executions, not between-run LLM variability.
- Explanations and audit records were not clinically adjudicated.

For the consolidated interpretation and exact manuscript-facing estimates, see
[`../analysis.md`](../analysis.md).
