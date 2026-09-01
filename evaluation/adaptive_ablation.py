"""Within-adaptive ablation: initial specialist vote versus final revised result.

This script reads saved adaptive-swarm evaluation artifacts and labels, derives
initial deterministic aggregation from initial_specialist_outputs, and writes
CSV/JSON summaries. It does not modify raw experiment outputs.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adaptive_swarm.config import PROBABILITY_RANGE_THRESHOLD, PROBABILITY_STD_THRESHOLD
from common.aggregation import aggregate_specialist_predictions
from evaluation.predictive_metrics import performance_metrics, safe_float


DEFAULT_RESULTS = ROOT / "evaluation" / "outputs" / "adaptive_swarm" / "case_audit.jsonl"
DEFAULT_LABELS = ROOT / "data" / "processed" / "mortality_labels.csv"
DEFAULT_OUTPUT_DIR = ROOT / "evaluation" / "outputs" / "adaptive_ablation"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open() as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def read_labels(path: Path) -> dict[int, int]:
    labels = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            labels[int(row["patientunitstayid"])] = int(row["hospital_mortality"])
    return labels


def mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def median(values: list[float]) -> float | None:
    return float(statistics.median(values)) if values else None


def disagreement_triggers(disagreement: dict[str, Any]) -> list[str]:
    triggers = []
    if disagreement.get("tied_vote"):
        triggers.append("tied_vote")
    if disagreement.get("high_confidence_conflict"):
        triggers.append("high_confidence_conflict")
    if safe_float(disagreement.get("probability_range")) > PROBABILITY_RANGE_THRESHOLD:
        triggers.append("probability_range")
    if safe_float(disagreement.get("probability_std")) > PROBABILITY_STD_THRESHOLD:
        triggers.append("probability_std")
    if disagreement.get("selection_exhausted"):
        triggers.append("selection_exhausted")
    return triggers or ["no_revision_trigger"]


def output_by_agent(outputs: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(output.get("agent")): output for output in outputs}


def transition(initial_prediction: int, final_prediction: int) -> str:
    return f"{initial_prediction}->{final_prediction}"


def case_rows(rows: list[dict[str, Any]], labels: dict[int, int]) -> list[dict[str, Any]]:
    cases = []
    for row in rows:
        patient_id = int(row["patientunitstayid"])
        if patient_id not in labels:
            continue
        initial_outputs = row.get("initial_specialist_outputs", [])
        initial_aggregation = aggregate_specialist_predictions(initial_outputs)
        final_aggregation = row.get("aggregation_result", {})
        initial_probability = safe_float(initial_aggregation.get("mortality_probability"), 0.5)
        final_probability = safe_float(final_aggregation.get("mortality_probability"), 0.5)
        initial_prediction = int(initial_aggregation.get("binary_prediction", 0))
        final_prediction = int(final_aggregation.get("binary_prediction", 0))
        disagreement_history = row.get("disagreement_history", [])
        cases.append(
            {
                "patientunitstayid": patient_id,
                "label": labels[patient_id],
                "initial_mortality_probability": initial_probability,
                "final_mortality_probability": final_probability,
                "probability_delta": final_probability - initial_probability,
                "initial_binary_prediction": initial_prediction,
                "final_binary_prediction": final_prediction,
                "prediction_transition": transition(initial_prediction, final_prediction),
                "revision_output_count": len(row.get("revision_outputs", [])),
                "revision_round_count": max(
                    [int(revision.get("revision_round", 0)) for revision in row.get("revision_outputs", [])],
                    default=0,
                ),
                "disagreement_record_count": len(disagreement_history),
                "termination_reason": row.get("termination_reason"),
                "initial_decision_rule": initial_aggregation.get("decision_rule"),
                "final_decision_rule": final_aggregation.get("decision_rule"),
            }
        )
    return cases


def specialist_delta_rows(rows: list[dict[str, Any]], labels: dict[int, int]) -> list[dict[str, Any]]:
    records = []
    for row in rows:
        patient_id = int(row["patientunitstayid"])
        if patient_id not in labels:
            continue
        initial = output_by_agent(row.get("initial_specialist_outputs", []))
        latest = output_by_agent(row.get("latest_specialist_outputs", []))
        for agent in sorted(set(initial) | set(latest)):
            if agent not in initial or agent not in latest:
                continue
            initial_probability = safe_float(initial[agent].get("mortality_probability"), 0.5)
            final_probability = safe_float(latest[agent].get("mortality_probability"), 0.5)
            initial_prediction = int(initial[agent].get("binary_prediction", 0))
            final_prediction = int(latest[agent].get("binary_prediction", 0))
            records.append(
                {
                    "patientunitstayid": patient_id,
                    "label": labels[patient_id],
                    "agent": agent,
                    "initial_mortality_probability": initial_probability,
                    "final_mortality_probability": final_probability,
                    "probability_delta": final_probability - initial_probability,
                    "initial_binary_prediction": initial_prediction,
                    "final_binary_prediction": final_prediction,
                    "prediction_transition": transition(initial_prediction, final_prediction),
                    "initial_abstained": bool(initial[agent].get("abstained", False)),
                    "final_abstained": bool(latest[agent].get("abstained", False)),
                }
            )
    return records


def revision_delta_rows(rows: list[dict[str, Any]], labels: dict[int, int]) -> list[dict[str, Any]]:
    records = []
    for row in rows:
        patient_id = int(row["patientunitstayid"])
        if patient_id not in labels:
            continue
        latest_by_agent = output_by_agent(row.get("initial_specialist_outputs", []))
        for revision in sorted(
            row.get("revision_outputs", []),
            key=lambda item: (int(item.get("revision_round", 0)), str(item.get("agent", ""))),
        ):
            agent = str(revision.get("agent"))
            previous = latest_by_agent.get(agent)
            if previous is None:
                latest_by_agent[agent] = revision
                continue
            previous_probability = safe_float(previous.get("mortality_probability"), 0.5)
            revised_probability = safe_float(revision.get("mortality_probability"), 0.5)
            previous_prediction = int(previous.get("binary_prediction", 0))
            revised_prediction = int(revision.get("binary_prediction", 0))
            records.append(
                {
                    "patientunitstayid": patient_id,
                    "label": labels[patient_id],
                    "agent": agent,
                    "revision_round": int(revision.get("revision_round", 0)),
                    "previous_mortality_probability": previous_probability,
                    "revised_mortality_probability": revised_probability,
                    "probability_delta": revised_probability - previous_probability,
                    "previous_binary_prediction": previous_prediction,
                    "revised_binary_prediction": revised_prediction,
                    "prediction_transition": transition(previous_prediction, revised_prediction),
                    "revision_made": bool(revision.get("revision_made", False)),
                    "revision_exhausted": bool(revision.get("revision_exhausted", False)),
                    "revision_basis": revision.get("revision_basis"),
                }
            )
            latest_by_agent[agent] = revision
    return records


def trigger_rows(rows: list[dict[str, Any]], labels: dict[int, int]) -> list[dict[str, Any]]:
    records = []
    for row in rows:
        patient_id = int(row["patientunitstayid"])
        if patient_id not in labels:
            continue
        case_initial = aggregate_specialist_predictions(row.get("initial_specialist_outputs", []))
        final_aggregation = row.get("aggregation_result", {})
        case_delta = safe_float(final_aggregation.get("mortality_probability"), 0.5) - safe_float(
            case_initial.get("mortality_probability"), 0.5
        )
        for disagreement in row.get("disagreement_history", []):
            round_number = int(disagreement.get("round", 0))
            for trigger in disagreement_triggers(disagreement):
                records.append(
                    {
                        "patientunitstayid": patient_id,
                        "label": labels[patient_id],
                        "round": round_number,
                        "trigger": trigger,
                        "selected_agent_count": len(disagreement.get("selected_agents", [])),
                        "case_probability_delta": case_delta,
                        "probability_range": disagreement.get("probability_range"),
                        "probability_std": disagreement.get("probability_std"),
                    }
                )
    return records


def summarize_numeric(records: list[dict[str, Any]], group_fields: list[str], value_field: str) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[float]] = defaultdict(list)
    for record in records:
        groups[tuple(record.get(field) for field in group_fields)].append(safe_float(record.get(value_field)))

    rows = []
    for key, values in sorted(groups.items(), key=lambda item: tuple(str(part) for part in item[0])):
        output = {field: value for field, value in zip(group_fields, key)}
        output.update(
            {
                "n": len(values),
                "mean_delta": mean(values),
                "median_delta": median(values),
                "increased_count": sum(value > 0 for value in values),
                "decreased_count": sum(value < 0 for value in values),
                "unchanged_count": sum(value == 0 for value in values),
                "increased_rate": sum(value > 0 for value in values) / len(values) if values else 0.0,
            }
        )
        rows.append(output)
    return rows


def transition_summary(records: list[dict[str, Any]], group_fields: list[str]) -> list[dict[str, Any]]:
    counts: Counter[tuple[Any, ...]] = Counter()
    totals: Counter[tuple[Any, ...]] = Counter()
    for record in records:
        group_key = tuple(record.get(field) for field in group_fields)
        transition_key = (*group_key, record.get("prediction_transition"))
        counts[transition_key] += 1
        totals[group_key] += 1

    rows = []
    for transition_key, count in sorted(counts.items(), key=lambda item: tuple(str(part) for part in item[0])):
        group_key = transition_key[:-1]
        output = {field: value for field, value in zip(group_fields, group_key)}
        output.update(
            {
                "prediction_transition": transition_key[-1],
                "count": count,
                "rate": count / totals[group_key] if totals[group_key] else 0.0,
            }
        )
        rows.append(output)
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def run(results_path: Path, labels_path: Path, output_dir: Path) -> dict[str, Any]:
    labels_by_patient = read_labels(labels_path)
    rows = read_jsonl(results_path)
    cases = case_rows(rows, labels_by_patient)
    specialist_records = specialist_delta_rows(rows, labels_by_patient)
    revision_records = revision_delta_rows(rows, labels_by_patient)
    trigger_records = trigger_rows(rows, labels_by_patient)

    labels = [int(case["label"]) for case in cases]
    initial_scores = [float(case["initial_mortality_probability"]) for case in cases]
    final_scores = [float(case["final_mortality_probability"]) for case in cases]
    initial_metrics = performance_metrics(labels, initial_scores)
    final_metrics = performance_metrics(labels, final_scores)

    summary = {
        "row_count": len(cases),
        "initial": initial_metrics,
        "final": final_metrics,
        "final_minus_initial": {
            key: final_metrics[key] - initial_metrics[key]
            for key in (
                "auroc",
                "auprc",
                "brier_score",
                "sensitivity",
                "specificity",
                "ppv",
                "npv",
                "balanced_accuracy",
                "accuracy",
            )
        },
        "risk_score_change": {
            "mean_delta": mean([float(case["probability_delta"]) for case in cases]),
            "median_delta": median([float(case["probability_delta"]) for case in cases]),
            "increased_count": sum(float(case["probability_delta"]) > 0 for case in cases),
            "decreased_count": sum(float(case["probability_delta"]) < 0 for case in cases),
            "unchanged_count": sum(float(case["probability_delta"]) == 0 for case in cases),
        },
        "prediction_transitions": Counter(case["prediction_transition"] for case in cases),
    }
    summary["prediction_transitions"] = dict(sorted(summary["prediction_transitions"].items()))

    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "case_level_initial_vs_final.csv", cases)
    write_csv(output_dir / "performance_comparison.csv", [
        {"stage": "initial", **initial_metrics},
        {"stage": "final", **final_metrics},
    ])
    write_csv(output_dir / "risk_change_by_outcome.csv", summarize_numeric(cases, ["label"], "probability_delta"))
    write_csv(output_dir / "prediction_transitions.csv", transition_summary(cases, []))
    write_csv(output_dir / "prediction_transitions_by_outcome.csv", transition_summary(cases, ["label"]))
    write_csv(output_dir / "specialist_probability_changes.csv", specialist_records)
    write_csv(output_dir / "risk_change_by_specialist.csv", summarize_numeric(specialist_records, ["agent"], "probability_delta"))
    write_csv(output_dir / "revision_step_changes.csv", revision_records)
    write_csv(output_dir / "risk_change_by_revision_round.csv", summarize_numeric(revision_records, ["revision_round"], "probability_delta"))
    write_csv(output_dir / "risk_change_by_revision_round_and_outcome.csv", summarize_numeric(revision_records, ["revision_round", "label"], "probability_delta"))
    write_csv(output_dir / "disagreement_trigger_records.csv", trigger_records)
    write_csv(output_dir / "risk_change_by_disagreement_trigger.csv", summarize_numeric(trigger_records, ["trigger"], "case_probability_delta"))
    write_json(output_dir / "adaptive_ablation_summary.json", summary)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare adaptive initial outputs with final revised outputs.")
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run(args.results, args.labels, args.output_dir)
    print(f"rows={summary['row_count']}")
    print(f"initial_auroc={summary['initial']['auroc']:.4f}")
    print(f"final_auroc={summary['final']['auroc']:.4f}")
    print(f"wrote={args.output_dir}")


if __name__ == "__main__":
    main()
