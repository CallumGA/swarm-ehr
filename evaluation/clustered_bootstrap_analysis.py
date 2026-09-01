"""Hospital-stay clustered bootstrap analyses for model comparisons.

Reads completed evaluation artifacts and labels, then writes derived clustered
confidence intervals. Raw experiment outputs are not modified.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.aggregation import aggregate_specialist_predictions
from evaluation.predictive_metrics import (
    PREDICTIVE_METRIC_NAMES,
    cluster_map,
    clustered_paired_differences,
    performance_metrics,
)


BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_SEED = 20260801
OUTPUT_DIR = ROOT / "evaluation" / "outputs" / "clustered_bootstrap"
LABELS_PATH = ROOT / "data" / "processed" / "mortality_labels.csv"
ADAPTIVE_PATH = ROOT / "evaluation" / "outputs" / "adaptive_swarm" / "case_audit.jsonl"
FIXED_PATH = ROOT / "evaluation" / "outputs" / "fixed_voting" / "case_audit.jsonl"

def read_jsonl_by_patient(path: Path) -> dict[int, dict[str, Any]]:
    rows = {}
    with path.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            rows[int(row["patientunitstayid"])] = row
    return rows


def read_label_rows(path: Path) -> dict[int, dict[str, Any]]:
    rows = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            patient_id = int(row["patientunitstayid"])
            rows[patient_id] = {
                "patientunitstayid": patient_id,
                "patienthealthsystemstayid": int(row["patienthealthsystemstayid"]),
                "hospital_mortality": int(row["hospital_mortality"]),
            }
    return rows


def cited_specialist_evidence(row: dict[str, Any]) -> set[str]:
    return {
        evidence_id
        for output in row.get("latest_specialist_outputs", [])
        for evidence_id in output.get("evidence_ids", [])
    }


def contradiction_flag(row: dict[str, Any]) -> bool:
    explanation = row.get("explanation_output", {}).get("explanation", "").lower()
    prediction = row.get("aggregation_result", {}).get("binary_prediction")
    mortality_phrases = (
        "prediction is mortality",
        "predicts mortality",
        "outcome is mortality",
        "determined outcome is mortality",
        "prediction: mortality",
        "binary: 1",
        "binary prediction: 1",
    )
    survival_phrases = (
        "prediction is survival",
        "predicts survival",
        "outcome is survival",
        "determined prediction is survival",
        "determined outcome is survival",
        "prediction: survival",
        "binary: 0",
        "binary prediction: 0",
    )
    says_mortality = any(phrase in explanation for phrase in mortality_phrases)
    says_survival = any(phrase in explanation for phrase in survival_phrases)
    return bool(
        (prediction == 1 and says_survival and not says_mortality)
        or (prediction == 0 and says_mortality and not says_survival)
    )


def explanation_row_metrics(row: dict[str, Any]) -> dict[str, float]:
    explanation = row.get("explanation_output", {})
    supporting = explanation.get("supporting_evidence_ids", []) or []
    counter = explanation.get("counterevidence_ids", []) or []
    cited = supporting + counter
    specialist_ids = cited_specialist_evidence(row)
    valid_cited = sum(1 for evidence_id in cited if evidence_id in specialist_ids)
    return {
        "valid_cited": float(valid_cited),
        "all_cited": float(len(cited)),
        "specialist_evidence_coverage": (
            len(set(cited) & specialist_ids) / len(specialist_ids) if specialist_ids else 0.0
        ),
        "supporting_evidence_per_explanation": float(len(supporting)),
        "counterevidence_per_explanation": float(len(counter)),
        "counterevidence_acknowledgement_rate": float(bool(counter)),
        "uncertainty_disclosure_rate": float(bool(explanation.get("uncertainties", []))),
        "unsupported_claim_flag_rate": float(bool(explanation.get("unsupported_claims_detected"))),
        "prediction_explanation_contradiction_rate": float(contradiction_flag(row)),
        "explanation_validation_failure_rate": float(
            explanation.get("evidence_validation_passed") is False
        ),
    }


def audit_row_metrics(row: dict[str, Any]) -> dict[str, float]:
    warnings = row.get("audit_warnings", [])
    return {
        "fully_reconstructable_final_decision_rate": float(
            bool(row.get("latest_specialist_outputs"))
            and bool(row.get("aggregation_result", {}).get("decision_rule"))
            and "explanation_output" in row
            and "audit_warnings" in row
        ),
        "revision_trace_rate": float(bool(row.get("revision_outputs", []))),
        "audit_warning_rate": float(bool(warnings)),
        "invalid_output_fallback_rate": float(
            any("invalid_model_output fallback used" in warning for warning in warnings)
        ),
        "unsupported_claim_warning_rate": float(
            any("unsupported claims detected" in warning for warning in warnings)
        ),
        "evidence_validation_failure_rate": float(
            row.get("explanation_output", {}).get("evidence_validation_passed") is False
        ),
        "abstention_rate": float(
            int(row.get("aggregation_result", {}).get("abstaining_agent_count") or 0) > 0
        ),
    }


def build_encounter_rows() -> list[dict[str, Any]]:
    labels = read_label_rows(LABELS_PATH)
    adaptive = read_jsonl_by_patient(ADAPTIVE_PATH)
    fixed = read_jsonl_by_patient(FIXED_PATH)
    patient_ids = sorted(set(labels) & set(adaptive) & set(fixed))
    rows = []
    for patient_id in patient_ids:
        label_row = labels[patient_id]
        adaptive_row = adaptive[patient_id]
        fixed_row = fixed[patient_id]
        initial_aggregation = aggregate_specialist_predictions(
            adaptive_row.get("initial_specialist_outputs", [])
        )
        rows.append(
            {
                "patientunitstayid": patient_id,
                "patienthealthsystemstayid": label_row["patienthealthsystemstayid"],
                "label": label_row["hospital_mortality"],
                "adaptive_initial_score": float(initial_aggregation.get("mortality_probability", 0.5)),
                "adaptive_final_score": float(
                    adaptive_row.get("aggregation_result", {}).get("mortality_probability", 0.5)
                ),
                "fixed_voting_score": float(
                    fixed_row.get("aggregation_result", {}).get("mortality_probability", 0.5)
                ),
                "adaptive_final_explanation": explanation_row_metrics(adaptive_row),
                "fixed_voting_explanation": explanation_row_metrics(fixed_row),
                "adaptive_final_audit": audit_row_metrics(adaptive_row),
                "fixed_voting_audit": audit_row_metrics(fixed_row),
            }
        )
    return rows


def cohort_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    clusters = cluster_map(rows)
    cluster_sizes = Counter(len(items) for items in clusters.values())
    stay_outcomes = {}
    for stay_id, items in clusters.items():
        labels = {int(item["label"]) for item in items}
        stay_outcomes[stay_id] = 1 if 1 in labels else 0
    return {
        "icu_encounters": len(rows),
        "unique_hospital_stays": len(clusters),
        "repeated_hospital_stays": sum(len(items) > 1 for items in clusters.values()),
        "extra_icu_encounters_in_repeated_stays": sum(
            len(items) - 1 for items in clusters.values() if len(items) > 1
        ),
        "max_icu_encounters_per_hospital_stay": max(cluster_sizes),
        "encounter_mortality_outcomes": dict(Counter(int(row["label"]) for row in rows)),
        "hospital_stay_mortality_outcomes": dict(Counter(stay_outcomes.values())),
        "discordant_outcomes_within_hospital_stay": sum(
            len({int(item["label"]) for item in items}) > 1 for items in clusters.values()
        ),
        "cluster_size_distribution": dict(sorted(cluster_sizes.items())),
    }


def aggregate_prediction(rows: list[dict[str, Any]], score_field: str) -> dict[str, float]:
    labels = [int(row["label"]) for row in rows]
    scores = [float(row[score_field]) for row in rows]
    metrics = performance_metrics(labels, scores)
    return {key: float(metrics[key]) for key in PREDICTIVE_METRIC_NAMES}


def aggregate_explanation(rows: list[dict[str, Any]], field: str) -> dict[str, float]:
    metrics = [row[field] for row in rows]
    valid = sum(metric["valid_cited"] for metric in metrics)
    cited = sum(metric["all_cited"] for metric in metrics)
    total = len(metrics)
    result = {
        "valid_evidence_citation_rate": 100 * valid / cited if cited else 0.0,
    }
    for key in (
        "specialist_evidence_coverage",
        "supporting_evidence_per_explanation",
        "counterevidence_per_explanation",
        "counterevidence_acknowledgement_rate",
        "uncertainty_disclosure_rate",
        "unsupported_claim_flag_rate",
        "prediction_explanation_contradiction_rate",
        "explanation_validation_failure_rate",
    ):
        value = statistics.fmean(metric[key] for metric in metrics)
        if key.endswith("_rate") or key == "specialist_evidence_coverage":
            value *= 100
        result[key] = value
    return result


def aggregate_audit(rows: list[dict[str, Any]], field: str) -> dict[str, float]:
    metrics = [row[field] for row in rows]
    result = {}
    for key in metrics[0]:
        result[key] = 100 * statistics.fmean(metric[key] for metric in metrics)
    return result


def bootstrap_differences(
    rows: list[dict[str, Any]],
    metric_fn: Callable[[list[dict[str, Any]], str], dict[str, float]],
    left_field: str,
    right_field: str,
    *,
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, tuple[float, float, float]]:
    return clustered_paired_differences(
        rows,
        metric_fn,
        left_field,
        right_field,
        replicates=replicates,
        seed=seed,
    )


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_difference_csv(path: Path, comparison: str, diffs: dict[str, tuple[float, float, float]]) -> None:
    write_csv(
        path,
        [
            {
                "comparison": comparison,
                "metric": metric,
                "difference": difference,
                "ci_95_lower": lower,
                "ci_95_upper": upper,
                "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                "bootstrap_seed": BOOTSTRAP_SEED,
                "cluster_unit": "patienthealthsystemstayid",
            }
            for metric, (difference, lower, upper) in diffs.items()
        ],
    )


def append_difference_rows(
    comparison: str,
    diffs: dict[str, tuple[float, float, float]],
) -> list[dict[str, Any]]:
    return [
        {
            "comparison": comparison,
            "metric": metric,
            "difference": difference,
            "ci_95_lower": lower,
            "ci_95_upper": upper,
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "cluster_unit": "patienthealthsystemstayid",
        }
        for metric, (difference, lower, upper) in diffs.items()
    ]


def run(output_dir: Path = OUTPUT_DIR) -> dict[str, Any]:
    rows = build_encounter_rows()
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = cohort_summary(rows)
    explanation_metrics = [
        {"architecture": "adaptive_final", **aggregate_explanation(rows, "adaptive_final_explanation")},
        {"architecture": "fixed_voting", **aggregate_explanation(rows, "fixed_voting_explanation")},
    ]
    audit_metrics = [
        {"architecture": "adaptive_final", **aggregate_audit(rows, "adaptive_final_audit")},
        {"architecture": "fixed_voting", **aggregate_audit(rows, "fixed_voting_audit")},
    ]

    explanation_differences = append_difference_rows(
        "adaptive_final_minus_fixed_voting",
        bootstrap_differences(
            rows,
            aggregate_explanation,
            "adaptive_final_explanation",
            "fixed_voting_explanation",
        ),
    )
    audit_differences = append_difference_rows(
        "adaptive_final_minus_fixed_voting",
        bootstrap_differences(rows, aggregate_audit, "adaptive_final_audit", "fixed_voting_audit"),
    )

    write_csv(output_dir / "clustered_explainability_metrics.csv", explanation_metrics)
    write_csv(output_dir / "clustered_explainability_differences.csv", explanation_differences)
    write_csv(output_dir / "clustered_auditability_metrics.csv", audit_metrics)
    write_csv(output_dir / "clustered_auditability_differences.csv", audit_differences)
    (output_dir / "clustered_bootstrap_summary.json").write_text(
        json.dumps(
            {
                "cohort": summary,
                "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                "bootstrap_seed": BOOTSTRAP_SEED,
                "cluster_unit": "patienthealthsystemstayid",
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run hospital-stay clustered bootstrap analyses.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run(args.output_dir)
    print(f"icu_encounters={summary['icu_encounters']}")
    print(f"unique_hospital_stays={summary['unique_hospital_stays']}")
    print(f"repeated_hospital_stays={summary['repeated_hospital_stays']}")
    print(f"wrote={args.output_dir}")


if __name__ == "__main__":
    main()
