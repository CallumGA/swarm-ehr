# Experiment Analysis

This is the canonical report for the adaptive-swarm, adaptive-initial, and fixed-voting experiments on the eICU and ICU-2012 datasets. Supporting CSV, JSON, and figure files are written under `evaluation/outputs/<dataset>/`; this file indexes the active outputs and compares the current results without modifying saved experiment data.

Raw LLM outputs are treated as mortality risk scores, not calibrated mortality probabilities. The primary operating point uses a risk-score threshold of 0.5. Threshold-optimized findings are exploratory and are not used as the primary analysis.

## Technical Summary

Across both datasets, adaptive-final did not produce a statistically clear improvement in threshold-independent discrimination over fixed voting. Adaptive-final minus fixed-voting AUROC was -0.011 (95% clustered CI -0.041 to +0.019) on eICU and -0.015 (-0.049 to +0.018) on ICU-2012; the corresponding AUPRC differences were -0.013 (-0.058 to +0.031) and +0.006 (-0.034 to +0.046).

Revision primarily shifted the adaptive system toward more mortality predictions. Relative to adaptive-initial, adaptive-final increased prediction prevalence by 26.9 percentage points on eICU and 20.0 percentage points on ICU-2012. This increased sensitivity and NPV but reduced specificity and worsened Brier score on both datasets. On ICU-2012, revision also improved balanced accuracy by 0.034 (95% CI +0.003 to +0.064) and F1 by 0.042 (+0.002 to +0.082) relative to adaptive-initial, although AUROC and AUPRC changes remained uncertain and Brier score worsened by 0.042 (+0.035 to +0.049).

Both architectures remained fully reconstructable from saved artifacts on both datasets. Adaptive-final recorded richer process traces, while fixed voting produced fewer audit warnings and unsupported-claim flags. ICU-2012 systematically lacked usable history/diagnoses and medications/treatments evidence for the specialist agents, so every ICU-2012 encounter included specialist abstention; this reduced the effective agent set and must be considered when comparing process behavior and computational cost with eICU.

## Cohorts

Both labelled cohorts contain 1,607 ICU encounters. The eICU cohort maps those encounters to 1,500 unique hospital stays and includes repeated ICU encounters; each ICU-2012 encounter maps to a unique hospital-stay identifier in the processed labels. Mortality prevalence also differs materially between the cohorts.

| Measure | eICU | ICU-2012 |
|---|---:|---:|
| ICU encounters | 1607 | 1607 |
| Unique hospital stays | 1500 | 1607 |
| Hospital stays with repeated ICU encounters | 94 | 0 |
| Extra ICU encounters in repeated stays | 107 | 0 |
| Maximum ICU encounters per hospital stay | 3 | 1 |
| Encounter-level survival outcomes | 1466 | 1378 |
| Encounter-level mortality outcomes | 141 | 229 |
| Hospital-stay survival outcomes | 1374 | 1378 |
| Hospital-stay mortality outcomes | 126 | 229 |

Encounter-level mortality prevalence was 8.77% for eICU and 14.25% for ICU-2012. The corresponding all-survival accuracy baselines were 91.23% and 85.75%. At the hospital-stay level, the eICU all-survival baseline was 91.60%; the ICU-2012 hospital-stay baseline was also 85.75% because each processed encounter has a unique hospital-stay identifier. Accuracy is therefore reported only as a secondary context metric.

## Statistical Methods

Confidence intervals for encounter-based predictive, explainability, and auditability metrics use paired `patienthealthsystemstayid`-clustered bootstrap resampling. For each replicate, the dataset's hospital-stay clusters are sampled with replacement. Each sampled cluster contributes all of its ICU encounters, and the same sampled clusters are applied across adaptive-initial, adaptive-final, and fixed-voting results. Intervals use 10,000 replicates with seed `20260801`.

For eICU, each replicate samples 1,500 hospital-stay clusters. For ICU-2012, each replicate samples 1,607 clusters; because every processed ICU-2012 cluster contains one encounter, this is equivalent to paired encounter-level resampling while retaining the same cluster-based implementation.

For each clustered bootstrap replicate, the paired architecture difference is:

$$
\Delta_D^{(b)} = T\!\left(A_{D,C_D^{(b)}}\right) - T\!\left(F_{D,C_D^{(b)}}\right), \qquad b = 1,\ldots,B
$$

where $D$ identifies the dataset, $T$ is the metric being evaluated, $A$ and $F$ are paired architecture results, $C_D^{(b)}$ contains $N_D$ sampled hospital-stay cluster IDs, $N_{\mathrm{eICU}}=1{,}500$, $N_{\mathrm{ICU\text{-}2012}}=1{,}607$, and $B=10{,}000$.

The percentile confidence interval is:

$$
\mathrm{CI}_{95\%} = \left[Q_{0.025}\!\left(\Delta_D^{(1:B)}\right), Q_{0.975}\!\left(\Delta_D^{(1:B)}\right)\right]
$$

where $Q_p$ is the $p$-th quantile of the 10,000 bootstrap differences.

## Predictive Performance

Primary predictive outputs are saved in `evaluation/outputs/<dataset>/predictive_evaluation/`:

- `predictive_metrics.csv`
- `predictive_metric_differences.csv`
- `confusion_matrices.csv`
- `curve_points.csv`
- `calibration_bins.csv`
- `predictive_summary.json`

Metric definitions:

- AUROC: threshold-independent discrimination over survival versus mortality encounters.
- AUPRC: threshold-independent precision-recall discrimination, using threshold blocks for tied risk scores.
- Brier score: mean squared difference between the binary mortality outcome and risk score; lower is better.
- Sensitivity: `TP / (TP + FN)`.
- Specificity: `TN / (TN + FP)`.
- PPV: `TP / (TP + FP)`.
- NPV: `TN / (TN + FN)`.
- Balanced accuracy: `(sensitivity + specificity) / 2`.
- MCC: Matthews correlation coefficient.
- F1: `2TP / (2TP + FP + FN)`.
- Prediction prevalence: `(TP + FP) / N`.
- Accuracy: `(TP + TN) / N`, retained only as secondary context because the all-survival baselines are high.

Primary threshold 0.5 results with dataset-specific hospital-stay-clustered 95% confidence intervals:

| Dataset | Metric | Adaptive initial | Adaptive final | Fixed voting |
|---|---|---:|---:|---:|
| eICU | AUROC | 0.730 (0.685-0.774) | 0.711 (0.665-0.755) | 0.722 (0.676-0.768) |
| ICU-2012 | AUROC | 0.617 (0.577-0.656) | 0.629 (0.590-0.667) | 0.643 (0.607-0.681) |
| eICU | AUPRC | 0.202 (0.158-0.264) | 0.178 (0.138-0.237) | 0.191 (0.150-0.251) |
| ICU-2012 | AUPRC | 0.210 (0.176-0.252) | 0.219 (0.182-0.264) | 0.213 (0.179-0.256) |
| eICU | Brier score | 0.183 (0.178-0.189) | 0.256 (0.247-0.265) | 0.189 (0.183-0.195) |
| ICU-2012 | Brier score | 0.170 (0.162-0.178) | 0.212 (0.202-0.222) | 0.166 (0.159-0.174) |
| eICU | Sensitivity | 0.553 (0.468-0.639) | 0.823 (0.756-0.886) | 0.574 (0.489-0.662) |
| ICU-2012 | Sensitivity | 0.293 (0.235-0.352) | 0.550 (0.487-0.615) | 0.288 (0.233-0.349) |
| eICU | Specificity | 0.773 (0.750-0.794) | 0.504 (0.477-0.530) | 0.754 (0.731-0.777) |
| ICU-2012 | Specificity | 0.838 (0.818-0.857) | 0.648 (0.622-0.673) | 0.848 (0.829-0.867) |
| eICU | PPV | 0.190 (0.151-0.230) | 0.138 (0.113-0.163) | 0.184 (0.147-0.222) |
| ICU-2012 | PPV | 0.231 (0.184-0.280) | 0.206 (0.175-0.240) | 0.240 (0.191-0.291) |
| eICU | NPV | 0.947 (0.933-0.961) | 0.967 (0.953-0.980) | 0.949 (0.934-0.962) |
| ICU-2012 | NPV | 0.877 (0.859-0.895) | 0.897 (0.877-0.915) | 0.878 (0.860-0.895) |
| eICU | Balanced accuracy | 0.663 (0.620-0.708) | 0.663 (0.627-0.698) | 0.664 (0.621-0.709) |
| ICU-2012 | Balanced accuracy | 0.565 (0.535-0.597) | 0.599 (0.564-0.634) | 0.568 (0.539-0.600) |
| eICU | MCC | 0.211 (0.154-0.269) | 0.185 (0.143-0.225) | 0.209 (0.152-0.265) |
| ICU-2012 | MCC | 0.119 (0.064-0.176) | 0.143 (0.092-0.194) | 0.127 (0.072-0.183) |
| eICU | F1 | 0.283 (0.231-0.333) | 0.236 (0.198-0.274) | 0.278 (0.228-0.328) |
| ICU-2012 | F1 | 0.258 (0.209-0.308) | 0.300 (0.259-0.341) | 0.262 (0.212-0.312) |
| eICU | Prediction prevalence | 0.256 (0.234-0.278) | 0.525 (0.500-0.550) | 0.274 (0.252-0.297) |
| ICU-2012 | Prediction prevalence | 0.180 (0.162-0.199) | 0.380 (0.356-0.404) | 0.171 (0.153-0.189) |
| eICU | Accuracy, secondary | 0.754 (0.731-0.775) | 0.532 (0.507-0.557) | 0.739 (0.716-0.760) |
| ICU-2012 | Accuracy, secondary | 0.760 (0.739-0.781) | 0.634 (0.610-0.658) | 0.769 (0.748-0.789) |

Adaptive-final minus fixed-voting paired differences:

| Metric | eICU difference | eICU 95% CI | ICU-2012 difference | ICU-2012 95% CI |
|---|---:|---:|---:|---:|
| AUROC | -0.011 | -0.041 to +0.019 | -0.015 | -0.049 to +0.018 |
| AUPRC | -0.013 | -0.058 to +0.031 | +0.006 | -0.034 to +0.046 |
| Brier score | +0.066 | +0.060 to +0.072 | +0.046 | +0.037 to +0.054 |
| Sensitivity | +0.248 | +0.175 to +0.323 | +0.262 | +0.195 to +0.329 |
| Specificity | -0.250 | -0.273 to -0.228 | -0.200 | -0.225 to -0.176 |
| PPV | -0.046 | -0.069 to -0.024 | -0.034 | -0.074 to +0.005 |
| NPV | +0.019 | +0.008 to +0.030 | +0.019 | +0.006 to +0.032 |
| Balanced accuracy | -0.001 | -0.039 to +0.037 | +0.031 | -0.005 to +0.066 |
| MCC | -0.023 | -0.071 to +0.024 | +0.016 | -0.042 to +0.073 |
| F1 | -0.043 | -0.075 to -0.010 | +0.038 | -0.008 to +0.085 |
| Prediction prevalence | +0.250 | +0.229 to +0.273 | +0.209 | +0.186 to +0.233 |
| Accuracy, secondary | -0.207 | -0.230 to -0.184 | -0.134 | -0.159 to -0.110 |

Confusion matrices at threshold 0.5:

| Dataset | Architecture | TN | FP | FN | TP |
|---|---|---:|---:|---:|---:|
| eICU | Adaptive initial | 1133 | 333 | 63 | 78 |
| eICU | Adaptive final | 739 | 727 | 25 | 116 |
| eICU | Fixed voting | 1106 | 360 | 60 | 81 |
| ICU-2012 | Adaptive initial | 1155 | 223 | 162 | 67 |
| ICU-2012 | Adaptive final | 893 | 485 | 103 | 126 |
| ICU-2012 | Fixed voting | 1169 | 209 | 163 | 66 |

### eICU predictive curves

The eICU curves show that adaptive-final does not improve ranking discrimination and that its increased sensitivity at threshold 0.5 is an operating-point shift rather than a better ROC or precision-recall envelope.

![eICU ROC curves](outputs/eICU/predictive_evaluation/figures/roc_curves.svg)

![eICU precision-recall curves](outputs/eICU/predictive_evaluation/figures/precision_recall_curves.svg)

![eICU calibration-style comparison](outputs/eICU/predictive_evaluation/figures/calibration_curves.svg)

### ICU-2012 predictive curves

The ICU-2012 curves similarly show overlapping discrimination across architectures. Adaptive-final has higher sensitivity at threshold 0.5, but fixed voting has the highest point-estimate AUROC and the lowest Brier score. Sparse high-score calibration bins can be visually unstable; the plotted scores remain diagnostic risk scores rather than calibrated probabilities.

![ICU-2012 ROC curves](outputs/ICU-2012/predictive_evaluation/figures/roc_curves.svg)

![ICU-2012 precision-recall curves](outputs/ICU-2012/predictive_evaluation/figures/precision_recall_curves.svg)

![ICU-2012 calibration-style comparison](outputs/ICU-2012/predictive_evaluation/figures/calibration_curves.svg)

Across both datasets, adaptive-final increased sensitivity and NPV at threshold 0.5, but this came from a much higher mortality prediction prevalence, lower specificity, lower accuracy, and worse Brier score. The calibration-style plots show that the raw risk-score scale should not be interpreted as calibrated mortality probability.

## Revision Risk Drift

The within-adaptive analysis compares deterministic thresholding of each encounter's aggregated `initial_specialist_outputs` risk score against the final post-revision adaptive risk score. Supporting files are saved in `evaluation/outputs/<dataset>/adaptive_ablation/`, and the centralized risk-drift files are saved as `evaluation/outputs/<dataset>/predictive_evaluation/adaptive_risk_drift.csv`.

Adaptive-final minus adaptive-initial paired differences:

| Metric | eICU difference | eICU 95% CI | ICU-2012 difference | ICU-2012 95% CI |
|---|---:|---:|---:|---:|
| AUROC | -0.018 | -0.045 to +0.009 | +0.012 | -0.012 to +0.035 |
| AUPRC | -0.024 | -0.069 to +0.020 | +0.009 | -0.029 to +0.048 |
| Brier score | +0.072 | +0.066 to +0.078 | +0.042 | +0.035 to +0.049 |
| Sensitivity | +0.270 | +0.200 to +0.343 | +0.258 | +0.202 to +0.315 |
| Specificity | -0.269 | -0.292 to -0.246 | -0.190 | -0.211 to -0.169 |
| PPV | -0.052 | -0.077 to -0.028 | -0.025 | -0.059 to +0.009 |
| NPV | +0.020 | +0.010 to +0.031 | +0.020 | +0.008 to +0.031 |
| Balanced accuracy | +0.000 | -0.036 to +0.039 | +0.034 | +0.003 to +0.064 |
| MCC | -0.026 | -0.072 to +0.021 | +0.024 | -0.025 to +0.072 |
| F1 | -0.047 | -0.080 to -0.013 | +0.042 | +0.002 to +0.082 |
| Prediction prevalence | +0.269 | +0.247 to +0.291 | +0.200 | +0.180 to +0.220 |
| Accuracy, secondary | -0.222 | -0.245 to -0.199 | -0.126 | -0.147 to -0.105 |

Risk-score change:

| Measure | eICU | ICU-2012 |
|---|---:|---:|
| Mean final-minus-initial risk score | +0.0810 | +0.0539 |
| Median final-minus-initial risk score | +0.0325 | +0.0000 |
| Encounters with increased risk score | 910 | 486 |
| Encounters with decreased risk score | 99 | 242 |
| Encounters unchanged | 598 | 879 |

Prediction transitions at threshold 0.5:

| Transition | eICU count | eICU rate | ICU-2012 count | ICU-2012 rate |
|---|---:|---:|---:|---:|
| `0->0` | 762 | 47.42% | 994 | 61.85% |
| `0->1` | 434 | 27.01% | 323 | 20.10% |
| `1->0` | 2 | 0.12% | 2 | 0.12% |
| `1->1` | 409 | 25.45% | 288 | 17.92% |

The eICU drift plot shows a stronger upward revision shift: 56.63% of encounters increased in risk score and 27.01% crossed from a survival to a mortality prediction.

![eICU adaptive risk drift](outputs/eICU/predictive_evaluation/figures/adaptive_risk_drift.svg)

The ICU-2012 shift is smaller but directionally similar: 30.24% of encounters increased in risk score and 20.10% crossed from survival to mortality. The median change was zero because 879 encounters were unchanged.

![ICU-2012 adaptive risk drift](outputs/ICU-2012/predictive_evaluation/figures/adaptive_risk_drift.svg)

Revision therefore made both swarms more cautious about mortality. On eICU this did not improve operating-point balance and reduced F1. On ICU-2012 it improved balanced accuracy and F1 relative to adaptive-initial, but the increase came with substantially lower specificity and worse Brier score, while AUROC and AUPRC differences remained compatible with no change.

## Exploratory Threshold Optimization

Threshold optimization is exploratory because thresholds were selected post hoc on each evaluation cohort. These values are saved in `evaluation/outputs/<dataset>/predictive_evaluation/threshold_optimization_exploratory.csv`.

| Dataset | Architecture | Optimized target | Threshold | Target value |
|---|---|---|---:|---:|
| eICU | Adaptive initial | Balanced accuracy | 0.4500 | 0.696 |
| eICU | Adaptive initial | F1 | 0.5500 | 0.293 |
| eICU | Adaptive initial | MCC | 0.4500 | 0.227 |
| eICU | Adaptive final | Balanced accuracy | 0.5167 | 0.671 |
| eICU | Adaptive final | F1 | 0.6675 | 0.276 |
| eICU | Adaptive final | MCC | 0.6675 | 0.198 |
| eICU | Fixed voting | Balanced accuracy | 0.4250 | 0.674 |
| eICU | Fixed voting | F1 | 0.5675 | 0.295 |
| eICU | Fixed voting | MCC | 0.5675 | 0.217 |
| ICU-2012 | Adaptive initial | Balanced accuracy | 0.3350 | 0.604 |
| ICU-2012 | Adaptive initial | F1 | 0.3350 | 0.301 |
| ICU-2012 | Adaptive initial | MCC | 0.5150 | 0.163 |
| ICU-2012 | Adaptive final | Balanced accuracy | 0.5750 | 0.617 |
| ICU-2012 | Adaptive final | F1 | 0.5750 | 0.320 |
| ICU-2012 | Adaptive final | MCC | 0.5750 | 0.175 |
| ICU-2012 | Fixed voting | Balanced accuracy | 0.3350 | 0.636 |
| ICU-2012 | Fixed voting | F1 | 0.3350 | 0.326 |
| ICU-2012 | Fixed voting | MCC | 0.3350 | 0.190 |

These exploratory thresholds do not change the primary cross-dataset conclusion: adaptive-final does not show a clear discrimination advantage, and its most consistent effect is a shift toward more mortality predictions.

## Explainability

These are automated, artifact-level indicators computed from saved explanation objects, evidence IDs, and validation flags. They are not human-validated measures of explanation correctness, clinical usefulness, or reader understanding.

For binary explanation indicators, rates are calculated as the percentage of explanations meeting the condition. Evidence-citation validity is calculated as:

$$
\mathrm{Citation\ validity}
=
\frac{\mathrm{valid\ cited\ evidence\ IDs}}{\mathrm{all\ cited\ evidence\ IDs}}
\times 100
$$

Supporting files:

- `evaluation/outputs/<dataset>/clustered_bootstrap/clustered_explainability_metrics.csv`
- `evaluation/outputs/<dataset>/clustered_bootstrap/clustered_explainability_differences.csv`

| Dataset | Metric | Adaptive final | Fixed voting |
|---|---|---:|---:|
| eICU | Valid evidence-citation rate | 15484 / 15486 (99.99%) | 14808 / 14809 (99.99%) |
| ICU-2012 | Valid evidence-citation rate | 12695 / 12695 (100.00%) | 11910 / 11912 (99.98%) |
| eICU | Specialist-evidence coverage | 35.82% | 34.03% |
| ICU-2012 | Specialist-evidence coverage | 37.96% | 34.98% |
| eICU | Supporting evidence per explanation | 7.82 | 6.56 |
| ICU-2012 | Supporting evidence per explanation | 5.88 | 5.33 |
| eICU | Counterevidence per explanation | 1.82 | 2.66 |
| ICU-2012 | Counterevidence per explanation | 2.02 | 2.08 |
| eICU | Counterevidence acknowledgement | 897 / 1607 (55.82%) | 1244 / 1607 (77.41%) |
| ICU-2012 | Counterevidence acknowledgement | 1081 / 1607 (67.27%) | 1201 / 1607 (74.74%) |
| eICU | Uncertainty disclosure | 1597 / 1607 (99.38%) | 1607 / 1607 (100.00%) |
| ICU-2012 | Uncertainty disclosure | 1607 / 1607 (100.00%) | 1607 / 1607 (100.00%) |
| eICU | Unsupported-claim flags | 42 / 1607 (2.61%) | 19 / 1607 (1.18%) |
| ICU-2012 | Unsupported-claim flags | 17 / 1607 (1.06%) | 6 / 1607 (0.37%) |
| eICU | Prediction-explanation contradictions | 2 / 1607 (0.12%) | 1 / 1607 (0.06%) |
| ICU-2012 | Prediction-explanation contradictions | 0 / 1607 (0.00%) | 1 / 1607 (0.06%) |
| eICU | Explanation-validation failures | 0 / 1607 (0.00%) | 0 / 1607 (0.00%) |
| ICU-2012 | Explanation-validation failures | 0 / 1607 (0.00%) | 0 / 1607 (0.00%) |

Paired hospital-stay-clustered adaptive-minus-fixed differences:

| Metric | eICU difference | eICU 95% CI | ICU-2012 difference | ICU-2012 95% CI |
|---|---:|---:|---:|---:|
| Valid evidence-citation rate | -0.01 pp | -0.04 to +0.02 | +0.02 pp | +0.00 to +0.05 |
| Specialist-evidence coverage | +1.79 pp | +0.94 to +2.64 | +2.98 pp | +2.08 to +3.87 |
| Supporting evidence per explanation | +1.26 | +1.09 to +1.43 | +0.55 | +0.42 to +0.69 |
| Counterevidence per explanation | -0.84 | -0.97 to -0.71 | -0.06 | -0.16 to +0.03 |
| Counterevidence acknowledgement | -21.59 pp | -24.13 to -19.01 | -7.47 pp | -10.02 to -4.85 |
| Uncertainty disclosure | -0.62 pp | -1.05 to -0.25 | +0.00 pp | +0.00 to +0.00 |
| Unsupported-claim flags | +1.43 pp | +0.50 to +2.32 | +0.68 pp | +0.12 to +1.31 |
| Prediction-explanation contradictions | +0.06 pp | -0.13 to +0.31 | -0.06 pp | -0.19 to +0.00 |
| Explanation-validation failures | +0.00 pp | +0.00 to +0.00 | +0.00 pp | +0.00 to +0.00 |

Both architectures had nearly perfect evidence-ID validity on both datasets. Adaptive-final used more supporting evidence and covered more specialist-cited evidence. Fixed voting acknowledged counterevidence more often and produced fewer unsupported-claim flags. The adaptive-minus-fixed gaps were generally smaller on ICU-2012 than on eICU, except for specialist-evidence coverage. These automated artifact-level findings do not establish uniformly better final explanations.

## Auditability

Auditability is evaluated separately from explanation quality. Here, auditability means whether the final decision pathway can be reconstructed and inspected from saved artifacts: specialist outputs, evidence IDs, disagreement records, revision traces, abstentions, aggregation rules, warnings, and validation flags.

No composite auditability score is reported. A single score would unfairly reward adaptive swarm for revision traces even though fixed voting has no revision mechanism by design. Revision history is therefore treated as process observability or process-trace richness.

Supporting files:

- `evaluation/outputs/<dataset>/clustered_bootstrap/clustered_auditability_metrics.csv`
- `evaluation/outputs/<dataset>/clustered_bootstrap/clustered_auditability_differences.csv`

| Dataset | Metric | Adaptive final | Fixed voting |
|---|---|---:|---:|
| eICU | Fully reconstructable final decisions | 1607 / 1607 (100.00%) | 1607 / 1607 (100.00%) |
| ICU-2012 | Fully reconstructable final decisions | 1607 / 1607 (100.00%) | 1607 / 1607 (100.00%) |
| eICU | Patients with revision traces | 1355 / 1607 (84.32%) | 0 / 1607 (0.00%) |
| ICU-2012 | Patients with revision traces | 907 / 1607 (56.44%) | 0 / 1607 (0.00%) |
| eICU | Mean revision traces per patient | 2.75 | 0.00 |
| ICU-2012 | Mean revision traces per patient | 1.29 | 0.00 |
| eICU | Mean disagreement records per patient | 2.08 | 1.00 |
| ICU-2012 | Mean disagreement records per patient | 1.70 | 1.00 |
| eICU | Patients with audit warnings | 1008 / 1607 (62.73%) | 834 / 1607 (51.90%) |
| ICU-2012 | Patients with audit warnings | 897 / 1607 (55.82%) | 826 / 1607 (51.40%) |
| eICU | Patients with invalid-output fallbacks | 134 / 1607 (8.34%) | 81 / 1607 (5.04%) |
| ICU-2012 | Patients with invalid-output fallbacks | 268 / 1607 (16.68%) | 190 / 1607 (11.82%) |
| eICU | Invalid-output fallback warning events | 135 | 81 |
| ICU-2012 | Invalid-output fallback warning events | 269 | 190 |
| eICU | Patients with unsupported-claim warnings | 306 / 1607 (19.04%) | 58 / 1607 (3.61%) |
| ICU-2012 | Patients with unsupported-claim warnings | 46 / 1607 (2.86%) | 14 / 1607 (0.87%) |
| eICU | Unsupported-claim warning events | 387 | 58 |
| ICU-2012 | Unsupported-claim warning events | 49 | 14 |
| eICU | Evidence-validation failures | 0 / 1607 (0.00%) | 0 / 1607 (0.00%) |
| ICU-2012 | Evidence-validation failures | 0 / 1607 (0.00%) | 0 / 1607 (0.00%) |
| eICU | Patients with abstentions | 677 / 1607 (42.13%) | 619 / 1607 (38.52%) |
| ICU-2012 | Patients with abstentions | 1607 / 1607 (100.00%) | 1607 / 1607 (100.00%) |

Paired hospital-stay-clustered adaptive-minus-fixed auditability differences:

| Metric | eICU difference | eICU 95% CI | ICU-2012 difference | ICU-2012 95% CI |
|---|---:|---:|---:|---:|
| Fully reconstructable final decisions | +0.00 pp | +0.00 to +0.00 | +0.00 pp | +0.00 to +0.00 |
| Patients with revision traces | +84.32 pp | +82.54 to +86.09 | +56.44 pp | +54.01 to +58.87 |
| Patients with audit warnings | +10.83 pp | +8.46 to +13.21 | +4.42 pp | +2.18 to +6.78 |
| Patients with invalid-output fallbacks | +3.30 pp | +1.78 to +4.87 | +4.85 pp | +2.68 to +7.03 |
| Patients with unsupported-claim warnings | +15.43 pp | +13.43 to +17.41 | +1.99 pp | +1.06 to +2.92 |
| Evidence-validation failures | +0.00 pp | +0.00 to +0.00 | +0.00 pp | +0.00 to +0.00 |
| Patients with abstentions | +3.61 pp | +1.99 to +5.25 | +0.00 pp | +0.00 to +0.00 |

Both architectures permitted complete reconstruction of their final predictions on both datasets. Adaptive-final provided richer disagreement and revision histories, whereas fixed voting produced fewer audit warnings, invalid-output fallbacks, and unsupported-claim warnings. ICU-2012 generated fewer adaptive revision traces than eICU and had systematic specialist abstention in both architectures, so the results support greater process observability for adaptive-final but not uniformly greater auditability.

## Computational Cost

| Dataset | Measure | Adaptive final | Fixed voting |
|---|---|---:|---:|
| eICU | Total model calls | 14397 | 8628 |
| eICU | Mean model calls per encounter | 8.96 | 5.37 |
| eICU | Mean runtime per encounter | 101.43 s | 51.50 s |
| eICU | Median runtime per encounter | 102.16 s | 50.48 s |
| eICU | Total runtime | 45.28 h | 22.99 h |
| ICU-2012 | Total model calls | 10571 | 8132 |
| ICU-2012 | Mean model calls per encounter | 6.58 | 5.06 |
| ICU-2012 | Mean runtime per encounter | 43.04 s | 28.35 s |
| ICU-2012 | Median runtime per encounter | 43.98 s | 28.27 s |
| ICU-2012 | Total runtime | 19.21 h | 12.66 h |

Adaptive swarm required 1.67 times as many model calls and 1.97 times the runtime of fixed voting on eICU. On ICU-2012, the corresponding ratios were 1.30 and 1.52. Absolute runtime and model-call totals are not directly comparable as measures of dataset difficulty because ICU-2012 systematically caused at least two specialist abstentions per encounter.

## Limitations

- The analysis is retrospective and uses post hoc evaluation of saved experiment outputs.
- Confidence intervals account for repeated ICU encounters within eICU hospital stays but do not establish external generalization. ICU-2012 has one processed encounter per hospital-stay identifier, so its cluster bootstrap is equivalent to encounter resampling.
- The cohorts differ in mortality prevalence, cluster structure, available clinical domains, specialist participation, and model-call volume; cross-dataset comparisons are descriptive and not causal.
- History/diagnoses and medications/treatments specialists abstained on every ICU-2012 encounter, and additional specialist abstentions occurred in some cases. ICU-2012 architecture results therefore reflect a reduced active-agent set.
- Raw LLM risk scores are not calibrated mortality probabilities; calibration-style plots are diagnostic only, and sparse bins can be unstable.
- Threshold-optimized operating points are exploratory because thresholds were selected on the evaluation cohorts.
- Automated explainability indicators measure artifact properties, not human understanding or clinical usefulness.
- Adaptive revisions shifted risk scores upward on both datasets, increasing false positives at the 0.5 threshold; the shift was stronger on eICU.

## Reproduction

The cohort-specific derived outputs are located in:

- `evaluation/outputs/eICU/predictive_evaluation/`
- `evaluation/outputs/eICU/clustered_bootstrap/`
- `evaluation/outputs/eICU/adaptive_ablation/`
- `evaluation/outputs/ICU-2012/predictive_evaluation/`
- `evaluation/outputs/ICU-2012/clustered_bootstrap/`
- `evaluation/outputs/ICU-2012/adaptive_ablation/`

The active analysis entry points are:

- `evaluation/predictive_evaluation.py`
- `evaluation/clustered_bootstrap_analysis.py`
- `evaluation/adaptive_ablation.py`
- `evaluation/evaluate_results.py`

The ICU-2012 first-stage result summaries and audit records can be reproduced with:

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

Run tests with:

```bash
python -m unittest discover -s tests
```

Raw JSONL results, prompts, labels, and completed model outputs should not be modified.
