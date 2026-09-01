"""Evaluate explainability and auditability fields from experiment results.

This is intentionally lightweight and dependency-free. It accepts one or more
result JSONL files from adaptive_swarm, fixed_voting, or future baselines.
Mortality labels are optional and used only for post-hoc prediction summaries.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


WARNING_PATTERNS = {
    "binary_prediction_corrected": "binary_prediction corrected",
    "validation_failed": "validation failed",
    "invalid_model_output_fallback": "invalid_model_output fallback used",
    "unsupported_claim": "unsupported claims detected",
    "out_of_domain_evidence": "out-of-domain",
    "all_abstained": "All specialists abstained",
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open() as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
    return rows


def read_labels(path: Path | None) -> dict[int, int]:
    if path is None:
        return {}
    labels: dict[int, int] = {}
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if "patientunitstayid" not in (reader.fieldnames or []):
            raise ValueError("labels CSV must contain patientunitstayid")
        label_column = "hospital_mortality"
        if label_column not in (reader.fieldnames or []):
            candidates = [name for name in reader.fieldnames or [] if name != "patientunitstayid"]
            if len(candidates) != 1:
                raise ValueError("labels CSV must contain hospital_mortality or one non-ID label column")
            label_column = candidates[0]
        for row in reader:
            labels[int(row["patientunitstayid"])] = int(row[label_column])
    return labels


def mean(values: list[float]) -> float | None:
    return round(statistics.fmean(values), 4) if values else None


def median(values: list[float]) -> float | None:
    return round(float(statistics.median(values)), 4) if values else None


def pct(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 4) if denominator else None


def safe_float(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if math.isfinite(float(value)):
            return float(value)
    return None


def latest_outputs(row: dict[str, Any]) -> list[dict[str, Any]]:
    if "latest_specialist_outputs" in row:
        return row.get("latest_specialist_outputs", [])
    return row.get("specialist_outputs", [])


def disagreement_history(row: dict[str, Any]) -> list[dict[str, Any]]:
    """Return native adaptive disagreement history or synthesize fixed-vote audit data."""
    if "disagreement_history" in row:
        return row.get("disagreement_history", [])

    outputs = [output for output in latest_outputs(row) if not output.get("abstained", False)]
    if not outputs:
        return []

    votes = {output.get("agent"): int(output.get("binary_prediction", 0)) for output in outputs}
    probabilities = [
        float(output["mortality_probability"])
        for output in outputs
        if safe_float(output.get("mortality_probability")) is not None
    ]
    confidences = [
        float(output["confidence"])
        for output in outputs
        if safe_float(output.get("confidence")) is not None
    ]
    mortality_votes = sum(votes.values())
    survival_votes = len(votes) - mortality_votes
    mean_probability = sum(probabilities) / len(probabilities) if probabilities else 0.0
    probability_std = math.sqrt(
        sum((probability - mean_probability) ** 2 for probability in probabilities) / len(probabilities)
    ) if probabilities else 0.0

    return [
        {
            "round": 0,
            "votes": votes,
            "probability_range": round(max(probabilities) - min(probabilities), 4) if probabilities else 0.0,
            "probability_std": round(probability_std, 4),
            "confidence_range": round(max(confidences) - min(confidences), 4) if confidences else 0.0,
            "tied_vote": mortality_votes == survival_votes,
            "consensus_sufficient": not row.get("aggregation_result", {}).get("tie", False),
            "selected_agents": [],
            "fixed_voting_no_revision": True,
        }
    ]


def write_counter(path: Path, counter: Counter) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["value", "count"])
        for value, count in counter.most_common():
            writer.writerow([value, count])


def write_specialist_outputs(rows: list[dict[str, Any]], output_dir: Path) -> None:
    """Write specialist rationales, revisions, and cited evidence in long format."""
    fields = [
        "patientunitstayid",
        "architecture",
        "stage",
        "agent",
        "mortality_probability",
        "binary_prediction",
        "confidence",
        "abstained",
        "abstention_reason",
        "evidence_domain",
        "evidence_count",
        "evidence_ids",
        "missing_data_caution",
        "revision_round",
        "revision_made",
        "revision_basis",
        "revision_exhausted",
        "rationale",
        "revision_summary",
    ]
    with (output_dir / "specialist_outputs_long.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            base = {
                "patientunitstayid": row.get("patientunitstayid"),
                "architecture": row.get("architecture"),
            }
            sections = [
                ("initial", row.get("initial_specialist_outputs", row.get("specialist_outputs", []))),
                ("latest", latest_outputs(row)),
                ("revision", row.get("revision_outputs", [])),
            ]
            for stage, outputs in sections:
                for output in outputs:
                    writer.writerow(
                        {
                            **base,
                            "stage": stage,
                            "agent": output.get("agent"),
                            "mortality_probability": output.get("mortality_probability"),
                            "binary_prediction": output.get("binary_prediction"),
                            "confidence": output.get("confidence"),
                            "abstained": output.get("abstained"),
                            "abstention_reason": output.get("abstention_reason"),
                            "evidence_domain": output.get("evidence_domain"),
                            "evidence_count": output.get("evidence_count"),
                            "evidence_ids": json.dumps(output.get("evidence_ids", [])),
                            "missing_data_caution": output.get("missing_data_caution"),
                            "revision_round": output.get("revision_round"),
                            "revision_made": output.get("revision_made"),
                            "revision_basis": output.get("revision_basis"),
                            "revision_exhausted": output.get("revision_exhausted"),
                            "rationale": output.get("rationale", ""),
                            "revision_summary": output.get("revision_summary", ""),
                        }
                    )


def write_explanations(rows: list[dict[str, Any]], output_dir: Path) -> None:
    """Write final explanation text and evidence links in one row per patient."""
    fields = [
        "patientunitstayid",
        "architecture",
        "termination_reason",
        "consensus_reached",
        "mortality_probability",
        "binary_prediction",
        "supporting_evidence_ids",
        "counterevidence_ids",
        "uncertainties",
        "unsupported_claims_detected",
        "evidence_validation_passed",
        "disagreement_summary",
        "explanation",
    ]
    with (output_dir / "explanations_long.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            aggregation = row.get("aggregation_result", {})
            explanation = row.get("explanation_output", {})
            writer.writerow(
                {
                    "patientunitstayid": row.get("patientunitstayid"),
                    "architecture": row.get("architecture"),
                    "termination_reason": row.get("termination_reason"),
                    "consensus_reached": row.get("consensus_reached"),
                    "mortality_probability": aggregation.get("mortality_probability"),
                    "binary_prediction": aggregation.get("binary_prediction"),
                    "supporting_evidence_ids": json.dumps(explanation.get("supporting_evidence_ids", [])),
                    "counterevidence_ids": json.dumps(explanation.get("counterevidence_ids", [])),
                    "uncertainties": json.dumps(explanation.get("uncertainties", [])),
                    "unsupported_claims_detected": explanation.get("unsupported_claims_detected"),
                    "evidence_validation_passed": explanation.get("evidence_validation_passed"),
                    "disagreement_summary": explanation.get("disagreement_summary", ""),
                    "explanation": explanation.get("explanation", ""),
                }
            )


def write_case_audit_jsonl(rows: list[dict[str, Any]], output_dir: Path) -> None:
    """Write compact per-case audit records preserving explanation-relevant outputs."""
    with (output_dir / "case_audit.jsonl").open("w") as handle:
        for row in rows:
            audit_record = {
                "patientunitstayid": row.get("patientunitstayid"),
                "architecture": row.get("architecture"),
                "model": row.get("model"),
                "termination_reason": row.get("termination_reason"),
                "consensus_reached": row.get("consensus_reached"),
                "aggregation_result": row.get("aggregation_result", {}),
                "disagreement_history": disagreement_history(row),
                "initial_specialist_outputs": row.get("initial_specialist_outputs", row.get("specialist_outputs", [])),
                "revision_outputs": row.get("revision_outputs", []),
                "latest_specialist_outputs": latest_outputs(row),
                "explanation_output": row.get("explanation_output", {}),
                "audit_warnings": row.get("audit_warnings", []),
                "errors": row.get("errors", []),
            }
            handle.write(json.dumps(audit_record) + "\n")


def summarize_predictions(rows: list[dict[str, Any]], labels: dict[int, int]) -> dict[str, Any]:
    matched = []
    for row in rows:
        patient_id = int(row["patientunitstayid"])
        if patient_id in labels:
            aggregation = row.get("aggregation_result", {})
            matched.append(
                {
                    "label": labels[patient_id],
                    "prediction": int(aggregation.get("binary_prediction", 0)),
                    "probability": float(aggregation.get("mortality_probability", 0.5)),
                }
            )
    if not matched:
        return {"labelled_rows": 0}

    y = [item["label"] for item in matched]
    pred = [item["prediction"] for item in matched]
    prob = [item["probability"] for item in matched]
    tp = sum(1 for actual, predicted in zip(y, pred) if actual == 1 and predicted == 1)
    tn = sum(1 for actual, predicted in zip(y, pred) if actual == 0 and predicted == 0)
    fp = sum(1 for actual, predicted in zip(y, pred) if actual == 0 and predicted == 1)
    fn = sum(1 for actual, predicted in zip(y, pred) if actual == 1 and predicted == 0)

    return {
        "labelled_rows": len(matched),
        "mortality_prevalence": pct(sum(y), len(y)),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accuracy": pct(tp + tn, len(y)),
        "sensitivity": pct(tp, tp + fn),
        "specificity": pct(tn, tn + fp),
        "ppv": pct(tp, tp + fp),
        "npv": pct(tn, tn + fn),
        "mean_predicted_probability": mean(prob),
        "median_predicted_probability": median(prob),
    }


def summarize_rows(rows: list[dict[str, Any]], labels: dict[int, int]) -> tuple[dict[str, Any], dict[str, Counter]]:
    patient_ids = [row.get("patientunitstayid") for row in rows]
    probabilities = [
        value
        for row in rows
        if (value := safe_float(row.get("aggregation_result", {}).get("mortality_probability"))) is not None
    ]
    runtimes = [
        value for row in rows if (value := safe_float(row.get("runtime_seconds"))) is not None
    ]

    counters = {
        "architecture": Counter(row.get("architecture") for row in rows),
        "model": Counter(row.get("model") for row in rows),
        "termination_reason": Counter(row.get("termination_reason") for row in rows),
        "consensus_reached": Counter(row.get("consensus_reached") for row in rows),
        "max_revision_rounds_reached": Counter(row.get("max_revision_rounds_reached") for row in rows),
        "binary_prediction": Counter(row.get("aggregation_result", {}).get("binary_prediction") for row in rows),
        "decision_rule": Counter(row.get("aggregation_result", {}).get("decision_rule") for row in rows),
        "active_agent_count": Counter(row.get("aggregation_result", {}).get("active_agent_count") for row in rows),
        "abstaining_agent_count": Counter(row.get("aggregation_result", {}).get("abstaining_agent_count") for row in rows),
        "invalid_output_agent_count": Counter(row.get("aggregation_result", {}).get("invalid_output_agent_count") for row in rows),
        "model_calls": Counter(row.get("model_calls") for row in rows),
    }

    abstaining_agents = Counter()
    invalid_output_agents = Counter()
    specialist_abstentions = Counter()
    specialist_evidence_counts: dict[str, list[int]] = defaultdict(list)
    warning_categories = Counter()

    for row in rows:
        aggregation = row.get("aggregation_result", {})
        abstaining_agents.update(aggregation.get("abstaining_agents", []))
        invalid_output_agents.update(aggregation.get("invalid_output_agents", []))

        for warning in row.get("audit_warnings", []):
            for category, pattern in WARNING_PATTERNS.items():
                if pattern in warning:
                    warning_categories[category] += 1

        for output in latest_outputs(row):
            agent = output.get("agent", "")
            if output.get("abstained"):
                specialist_abstentions[agent] += 1
            evidence_count = output.get("evidence_count")
            if isinstance(evidence_count, int):
                specialist_evidence_counts[agent].append(evidence_count)

    counters["abstaining_agents"] = abstaining_agents
    counters["invalid_output_agents"] = invalid_output_agents
    counters["specialist_abstentions"] = specialist_abstentions
    counters["warning_categories"] = warning_categories

    explanation_outputs = [row.get("explanation_output", {}) for row in rows]
    summary = {
        "row_count": len(rows),
        "unique_patientunitstayid_count": len(set(patient_ids)),
        "duplicate_patientunitstayid_count": len(patient_ids) - len(set(patient_ids)),
        "mean_mortality_probability": mean(probabilities),
        "median_mortality_probability": median(probabilities),
        "min_mortality_probability": round(min(probabilities), 4) if probabilities else None,
        "max_mortality_probability": round(max(probabilities), 4) if probabilities else None,
        "mean_runtime_seconds": mean(runtimes),
        "median_runtime_seconds": median(runtimes),
        "total_runtime_hours": round(sum(runtimes) / 3600, 4) if runtimes else None,
        "rows_with_errors": sum(bool(row.get("errors")) for row in rows),
        "rows_with_audit_warnings": sum(bool(row.get("audit_warnings")) for row in rows),
        "rows_with_unsupported_explanation_claims": sum(
            bool(output.get("unsupported_claims_detected")) for output in explanation_outputs
        ),
        "rows_with_explanation_evidence_validation_failed": sum(
            output.get("evidence_validation_passed") is False for output in explanation_outputs
        ),
        "mean_supporting_evidence_ids": mean(
            [len(output.get("supporting_evidence_ids", [])) for output in explanation_outputs]
        ),
        "mean_counterevidence_ids": mean(
            [len(output.get("counterevidence_ids", [])) for output in explanation_outputs]
        ),
        "mean_uncertainties": mean(
            [len(output.get("uncertainties", [])) for output in explanation_outputs]
        ),
        "specialist_mean_evidence_counts": {
            agent: mean(values) for agent, values in sorted(specialist_evidence_counts.items())
        },
        "prediction_metrics": summarize_predictions(rows, labels),
    }
    return summary, counters


def write_summary_outputs(summary: dict[str, Any], counters: dict[str, Counter], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    for name, counter in counters.items():
        write_counter(output_dir / f"{name}.csv", counter)


def write_qualitative_outputs(rows: list[dict[str, Any]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    write_specialist_outputs(rows, output_dir)
    write_explanations(rows, output_dir)
    write_case_audit_jsonl(rows, output_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate experiment result JSONL files.")
    parser.add_argument(
        "--results",
        "--input",
        nargs="+",
        required=True,
        help="One or more result JSONL files.",
    )
    parser.add_argument("--labels", help="Optional mortality labels CSV for post-hoc prediction summaries.")
    parser.add_argument("--output-dir", default="evaluation/outputs", help="Directory for CSV/JSON summaries.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows: list[dict[str, Any]] = []
    for result_path in args.results:
        rows.extend(read_jsonl(Path(result_path)))
    labels = read_labels(Path(args.labels)) if args.labels else {}
    summary, counters = summarize_rows(rows, labels)
    output_dir = Path(args.output_dir)
    write_summary_outputs(summary, counters, output_dir)
    write_qualitative_outputs(rows, output_dir)

    print(f"rows={summary['row_count']}")
    print(f"unique_patientunitstayid={summary['unique_patientunitstayid_count']}")
    print(f"rows_with_audit_warnings={summary['rows_with_audit_warnings']}")
    print(f"rows_with_errors={summary['rows_with_errors']}")
    print("wrote_specialist_outputs=specialist_outputs_long.csv")
    print("wrote_explanations=explanations_long.csv")
    print("wrote_case_audit=case_audit.jsonl")
    print(f"wrote={output_dir}")


if __name__ == "__main__":
    main()
