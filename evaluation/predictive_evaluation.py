"""Centralized predictive evaluation for adaptive and fixed-voting outputs."""

from __future__ import annotations

import argparse
import csv
import html
import json
import statistics
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.clustered_bootstrap_analysis import build_encounter_rows, cohort_summary
from evaluation.predictive_metrics import (
    BOOTSTRAP_REPLICATES,
    BOOTSTRAP_SEED,
    DEFAULT_THRESHOLD,
    PREDICTIVE_METRIC_NAMES,
    calibration_bins,
    cluster_map,
    clustered_metric_intervals,
    clustered_paired_differences,
    confusion,
    performance_metrics,
    precision_recall_curve_points,
    roc_curve_points,
)


OUTPUT_DIR = ROOT / "evaluation" / "outputs" / "predictive_evaluation"

ARCHITECTURES = (
    ("adaptive_initial", "Adaptive initial", "adaptive_initial_score", "#266dd3"),
    ("adaptive_final", "Adaptive final", "adaptive_final_score", "#c2410c"),
    ("fixed_voting", "Fixed voting", "fixed_voting_score", "#15803d"),
)

METRIC_LABELS = {
    "auroc": "AUROC",
    "auprc": "AUPRC",
    "brier_score": "Brier score",
    "sensitivity": "Sensitivity",
    "specificity": "Specificity",
    "ppv": "PPV",
    "npv": "NPV",
    "balanced_accuracy": "Balanced accuracy",
    "mcc": "MCC",
    "f1": "F1",
    "accuracy": "Accuracy",
    "prediction_prevalence": "Prediction prevalence",
}


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def aggregate_prediction(rows: list[dict[str, Any]], score_field: str) -> dict[str, float]:
    labels = [int(row["label"]) for row in rows]
    scores = [float(row[score_field]) for row in rows]
    metrics = performance_metrics(labels, scores, DEFAULT_THRESHOLD)
    return {metric: float(metrics[metric]) for metric in PREDICTIVE_METRIC_NAMES}


def prediction_metric_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for architecture, label, field, _ in ARCHITECTURES:
        intervals = clustered_metric_intervals(rows, aggregate_prediction, field)
        for metric in PREDICTIVE_METRIC_NAMES:
            estimate, lower, upper = intervals[metric]
            output.append(
                {
                    "architecture": architecture,
                    "architecture_label": label,
                    "metric": metric,
                    "metric_label": METRIC_LABELS[metric],
                    "estimate": estimate,
                    "ci_95_lower": lower,
                    "ci_95_upper": upper,
                    "threshold": DEFAULT_THRESHOLD,
                    "threshold_role": "primary",
                    "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                    "bootstrap_seed": BOOTSTRAP_SEED,
                    "cluster_unit": "patienthealthsystemstayid",
                }
            )
    return output


def prediction_difference_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    comparisons = (
        ("adaptive_final_minus_fixed_voting", "Adaptive final - fixed voting", "adaptive_final_score", "fixed_voting_score"),
        (
            "adaptive_final_minus_adaptive_initial",
            "Adaptive final - adaptive initial",
            "adaptive_final_score",
            "adaptive_initial_score",
        ),
        (
            "adaptive_initial_minus_fixed_voting",
            "Adaptive initial - fixed voting",
            "adaptive_initial_score",
            "fixed_voting_score",
        ),
    )
    output = []
    for comparison, label, left_field, right_field in comparisons:
        diffs = clustered_paired_differences(rows, aggregate_prediction, left_field, right_field)
        for metric in PREDICTIVE_METRIC_NAMES:
            difference, lower, upper = diffs[metric]
            output.append(
                {
                    "comparison": comparison,
                    "comparison_label": label,
                    "metric": metric,
                    "metric_label": METRIC_LABELS[metric],
                    "difference": difference,
                    "ci_95_lower": lower,
                    "ci_95_upper": upper,
                    "threshold": DEFAULT_THRESHOLD,
                    "threshold_role": "primary",
                    "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                    "bootstrap_seed": BOOTSTRAP_SEED,
                    "cluster_unit": "patienthealthsystemstayid",
                }
            )
    return output


def confusion_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    labels = [int(row["label"]) for row in rows]
    output = []
    for architecture, label, field, _ in ARCHITECTURES:
        scores = [float(row[field]) for row in rows]
        cm = confusion(labels, scores, DEFAULT_THRESHOLD)
        for key in ("tn", "fp", "fn", "tp"):
            output.append(
                {
                    "architecture": architecture,
                    "architecture_label": label,
                    "cell": key,
                    "count": cm[key],
                    "threshold": DEFAULT_THRESHOLD,
                }
            )
    return output


def curve_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    labels = [int(row["label"]) for row in rows]
    output = []
    for architecture, label, field, _ in ARCHITECTURES:
        scores = [float(row[field]) for row in rows]
        for point in roc_curve_points(labels, scores):
            output.append({"architecture": architecture, "architecture_label": label, "curve": "roc", **point})
        for point in precision_recall_curve_points(labels, scores):
            output.append({"architecture": architecture, "architecture_label": label, "curve": "precision_recall", **point})
    return output


def calibration_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    labels = [int(row["label"]) for row in rows]
    output = []
    for architecture, label, field, _ in ARCHITECTURES:
        scores = [float(row[field]) for row in rows]
        for row in calibration_bins(labels, scores, bins=10):
            output.append({"architecture": architecture, "architecture_label": label, **row})
    return output


def risk_drift_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for row in rows:
        initial = float(row["adaptive_initial_score"])
        final = float(row["adaptive_final_score"])
        output.append(
            {
                "patientunitstayid": int(row["patientunitstayid"]),
                "patienthealthsystemstayid": int(row["patienthealthsystemstayid"]),
                "label": int(row["label"]),
                "adaptive_initial_risk_score": initial,
                "adaptive_final_risk_score": final,
                "risk_score_delta": final - initial,
                "initial_binary_prediction": int(initial >= DEFAULT_THRESHOLD),
                "final_binary_prediction": int(final >= DEFAULT_THRESHOLD),
                "prediction_transition": f"{int(initial >= DEFAULT_THRESHOLD)}->{int(final >= DEFAULT_THRESHOLD)}",
            }
        )
    return output


def threshold_optimization_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    labels = [int(row["label"]) for row in rows]
    output = []
    for architecture, label, field, _ in ARCHITECTURES:
        scores = [float(row[field]) for row in rows]
        candidates = sorted({0.0, 0.5, 1.0, *scores})
        best = {}
        for threshold in candidates:
            metrics = performance_metrics(labels, scores, threshold)
            for metric in ("balanced_accuracy", "f1", "mcc"):
                current = best.get(metric)
                if current is None or metrics[metric] > current["optimized_metric_value"]:
                    best[metric] = {
                        "architecture": architecture,
                        "architecture_label": label,
                        "optimized_metric": metric,
                        "optimized_metric_label": METRIC_LABELS[metric],
                        "optimized_metric_value": metrics[metric],
                        "threshold": threshold,
                        "threshold_role": "exploratory_optimized",
                        "sensitivity": metrics["sensitivity"],
                        "specificity": metrics["specificity"],
                        "ppv": metrics["ppv"],
                        "npv": metrics["npv"],
                        "accuracy": metrics["accuracy"],
                        "prediction_prevalence": metrics["prediction_prevalence"],
                    }
        output.extend(best.values())
    return output


def transition_summary(drift_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    total = len(drift_rows)
    counts: dict[str, int] = {}
    for row in drift_rows:
        counts[row["prediction_transition"]] = counts.get(row["prediction_transition"], 0) + 1
    return [
        {"prediction_transition": transition, "count": counts.get(transition, 0), "rate": counts.get(transition, 0) / total}
        for transition in ("0->0", "0->1", "1->0", "1->1")
    ]


def risk_drift_summary(drift_rows: list[dict[str, Any]]) -> dict[str, Any]:
    deltas = [float(row["risk_score_delta"]) for row in drift_rows]
    return {
        "mean_delta": statistics.fmean(deltas),
        "median_delta": float(statistics.median(deltas)),
        "increased_count": sum(delta > 0 for delta in deltas),
        "decreased_count": sum(delta < 0 for delta in deltas),
        "unchanged_count": sum(delta == 0 for delta in deltas),
    }


def cohort_context(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary = cohort_summary(rows)
    labels = [int(row["label"]) for row in rows]
    mortality = sum(labels)
    total = len(labels)
    stays = cluster_map(rows)
    stay_labels = [1 if any(int(row["label"]) == 1 for row in stay_rows) else 0 for stay_rows in stays.values()]
    return {
        **summary,
        "encounter_mortality_prevalence": mortality / total,
        "encounter_all_survival_accuracy_baseline": (total - mortality) / total,
        "hospital_stay_mortality_prevalence": sum(stay_labels) / len(stay_labels),
        "hospital_stay_all_survival_accuracy_baseline": (len(stay_labels) - sum(stay_labels)) / len(stay_labels),
    }


def scale(value: float, minimum: float, maximum: float, size: float) -> float:
    if maximum == minimum:
        return size / 2
    return (value - minimum) / (maximum - minimum) * size


def polyline(points: list[tuple[float, float]], color: str, width: float = 2.4) -> str:
    data = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
    return f'<polyline points="{data}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round" />'


def svg_axes(width: int, height: int, title: str, xlabel: str, ylabel: str) -> tuple[list[str], dict[str, int]]:
    margin = {"left": 78, "right": 188, "top": 54, "bottom": 72}
    plot_width = width - margin["left"] - margin["right"]
    plot_height = height - margin["top"] - margin["bottom"]
    elements = [
        f'<rect width="{width}" height="{height}" fill="white" />',
        f'<text x="{width / 2:.1f}" y="28" text-anchor="middle" font-size="20" font-weight="700">{html.escape(title)}</text>',
        f'<line x1="{margin["left"]}" y1="{margin["top"] + plot_height}" x2="{margin["left"] + plot_width}" y2="{margin["top"] + plot_height}" stroke="#111827" />',
        f'<line x1="{margin["left"]}" y1="{margin["top"]}" x2="{margin["left"]}" y2="{margin["top"] + plot_height}" stroke="#111827" />',
        f'<text x="{margin["left"] + plot_width / 2:.1f}" y="{height - 18}" text-anchor="middle" font-size="15">{html.escape(xlabel)}</text>',
        f'<text transform="translate(22,{margin["top"] + plot_height / 2:.1f}) rotate(-90)" text-anchor="middle" font-size="15">{html.escape(ylabel)}</text>',
    ]
    for tick in range(6):
        value = tick / 5
        x = margin["left"] + value * plot_width
        y = margin["top"] + plot_height - value * plot_height
        elements.extend(
            [
                f'<line x1="{x:.1f}" y1="{margin["top"] + plot_height:.1f}" x2="{x:.1f}" y2="{margin["top"] + plot_height + 5:.1f}" stroke="#111827" />',
                f'<text x="{x:.1f}" y="{margin["top"] + plot_height + 23:.1f}" text-anchor="middle" font-size="12">{value:.1f}</text>',
                f'<line x1="{margin["left"] - 5:.1f}" y1="{y:.1f}" x2="{margin["left"]:.1f}" y2="{y:.1f}" stroke="#111827" />',
                f'<text x="{margin["left"] - 10:.1f}" y="{y + 4:.1f}" text-anchor="end" font-size="12">{value:.1f}</text>',
                f'<line x1="{margin["left"]}" y1="{y:.1f}" x2="{margin["left"] + plot_width}" y2="{y:.1f}" stroke="#e5e7eb" />',
            ]
        )
    return elements, {**margin, "plot_width": plot_width, "plot_height": plot_height}


def write_curve_svg(path: Path, rows: list[dict[str, Any]], curve: str, title: str, xlabel: str, ylabel: str) -> None:
    width, height = 920, 640
    elements, box = svg_axes(width, height, title, xlabel, ylabel)
    if curve == "roc":
        elements.append(
            f'<line x1="{box["left"]}" y1="{box["top"] + box["plot_height"]}" x2="{box["left"] + box["plot_width"]}" y2="{box["top"]}" stroke="#9ca3af" stroke-dasharray="6 6" />'
        )
    for architecture, label, _, color in ARCHITECTURES:
        points = [
            row
            for row in rows
            if row["architecture"] == architecture and row["curve"] == curve
        ]
        if curve == "roc":
            xy = [(float(row["fpr"]), float(row["tpr"])) for row in points]
        else:
            xy = [(float(row["recall"]), float(row["precision"])) for row in points]
        plot_points = [
            (
                box["left"] + scale(x, 0, 1, box["plot_width"]),
                box["top"] + box["plot_height"] - scale(y, 0, 1, box["plot_height"]),
            )
            for x, y in xy
        ]
        elements.append(polyline(plot_points, color))
        legend_y = 92 + 28 * [item[0] for item in ARCHITECTURES].index(architecture)
        elements.append(f'<line x1="{width - 165}" y1="{legend_y}" x2="{width - 130}" y2="{legend_y}" stroke="{color}" stroke-width="3" />')
        elements.append(f'<text x="{width - 120}" y="{legend_y + 5}" font-size="14">{html.escape(label)}</text>')
    write_svg(path, width, height, elements)


def write_calibration_svg(path: Path, rows: list[dict[str, Any]]) -> None:
    width, height = 920, 640
    elements, box = svg_axes(width, height, "Calibration-style comparison of risk scores", "Mean LLM risk score", "Observed mortality")
    elements.append(
        f'<line x1="{box["left"]}" y1="{box["top"] + box["plot_height"]}" x2="{box["left"] + box["plot_width"]}" y2="{box["top"]}" stroke="#9ca3af" stroke-dasharray="6 6" />'
    )
    for architecture, label, _, color in ARCHITECTURES:
        points = [
            row
            for row in rows
            if row["architecture"] == architecture and int(row["n"]) > 0
        ]
        plot_points = [
            (
                box["left"] + scale(float(row["mean_risk_score"]), 0, 1, box["plot_width"]),
                box["top"] + box["plot_height"] - scale(float(row["observed_mortality"]), 0, 1, box["plot_height"]),
            )
            for row in points
        ]
        elements.append(polyline(plot_points, color))
        for x, y in plot_points:
            elements.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4.3" fill="{color}" />')
        legend_y = 92 + 28 * [item[0] for item in ARCHITECTURES].index(architecture)
        elements.append(f'<line x1="{width - 165}" y1="{legend_y}" x2="{width - 130}" y2="{legend_y}" stroke="{color}" stroke-width="3" />')
        elements.append(f'<text x="{width - 120}" y="{legend_y + 5}" font-size="14">{html.escape(label)}</text>')
    elements.append('<text x="78" y="48" font-size="12" fill="#4b5563">Note: LLM outputs are treated as risk scores, not calibrated mortality probabilities.</text>')
    write_svg(path, width, height, elements)


def write_risk_drift_svg(path: Path, drift_rows: list[dict[str, Any]]) -> None:
    width, height = 920, 640
    elements, box = svg_axes(width, height, "Adaptive initial-to-final risk-score drift", "Initial adaptive risk score", "Final adaptive risk score")
    elements.append(
        f'<line x1="{box["left"]}" y1="{box["top"] + box["plot_height"]}" x2="{box["left"] + box["plot_width"]}" y2="{box["top"]}" stroke="#9ca3af" stroke-dasharray="6 6" />'
    )
    for row in drift_rows:
        x = box["left"] + scale(float(row["adaptive_initial_risk_score"]), 0, 1, box["plot_width"])
        y = box["top"] + box["plot_height"] - scale(float(row["adaptive_final_risk_score"]), 0, 1, box["plot_height"])
        color = "#c2410c" if int(row["label"]) == 1 else "#2563eb"
        elements.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="2.2" fill="{color}" fill-opacity="0.38" />')
    elements.append(f'<circle cx="{width - 150}" cy="92" r="5" fill="#2563eb" fill-opacity="0.55" />')
    elements.append(f'<text x="{width - 137}" y="97" font-size="14">Survival encounter</text>')
    elements.append(f'<circle cx="{width - 150}" cy="120" r="5" fill="#c2410c" fill-opacity="0.55" />')
    elements.append(f'<text x="{width - 137}" y="125" font-size="14">Mortality encounter</text>')
    write_svg(path, width, height, elements)


def write_svg(path: Path, width: int, height: int, elements: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(
            [
                f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img">',
                *elements,
                "</svg>",
            ]
        )
        + "\n"
    )


def write_figures(output_dir: Path, curve_data: list[dict[str, Any]], calibration_data: list[dict[str, Any]], drift_data: list[dict[str, Any]]) -> dict[str, str]:
    figure_dir = output_dir / "figures"
    figures = {
        "roc": figure_dir / "roc_curves.svg",
        "precision_recall": figure_dir / "precision_recall_curves.svg",
        "calibration": figure_dir / "calibration_curves.svg",
        "risk_drift": figure_dir / "adaptive_risk_drift.svg",
    }
    write_curve_svg(figures["roc"], curve_data, "roc", "ROC curves", "False positive rate", "True positive rate")
    write_curve_svg(figures["precision_recall"], curve_data, "precision_recall", "Precision-recall curves", "Recall", "Precision")
    write_calibration_svg(figures["calibration"], calibration_data)
    write_risk_drift_svg(figures["risk_drift"], drift_data)
    return {key: str(path.relative_to(ROOT / "evaluation")) for key, path in figures.items()}


def run(output_dir: Path = OUTPUT_DIR) -> dict[str, Any]:
    rows = build_encounter_rows()
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics = prediction_metric_rows(rows)
    differences = prediction_difference_rows(rows)
    cms = confusion_rows(rows)
    curves = curve_rows(rows)
    calibration = calibration_rows(rows)
    drift = risk_drift_rows(rows)
    transitions = transition_summary(drift)
    threshold_rows = threshold_optimization_rows(rows)
    figures = write_figures(output_dir, curves, calibration, drift)
    cohort = cohort_context(rows)
    drift_summary = risk_drift_summary(drift)

    write_csv(output_dir / "predictive_metrics.csv", metrics)
    write_csv(output_dir / "predictive_metric_differences.csv", differences)
    write_csv(output_dir / "confusion_matrices.csv", cms)
    write_csv(output_dir / "curve_points.csv", curves)
    write_csv(output_dir / "calibration_bins.csv", calibration)
    write_csv(output_dir / "adaptive_risk_drift.csv", drift)
    write_csv(output_dir / "prediction_transitions.csv", transitions)
    write_csv(output_dir / "threshold_optimization_exploratory.csv", threshold_rows)
    write_json(
        output_dir / "predictive_summary.json",
        {
            "cohort": cohort,
            "risk_drift": drift_summary,
            "figures": figures,
            "primary_threshold": DEFAULT_THRESHOLD,
            "threshold_optimized_findings_role": "exploratory",
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "cluster_unit": "patienthealthsystemstayid",
            "score_language": "LLM outputs are treated as risk scores, not calibrated mortality probabilities.",
        },
    )
    write_json(output_dir / "figure_manifest.json", figures)
    return {"cohort": cohort, "risk_drift": drift_summary, "figures": figures}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run centralized predictive evaluation.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run(args.output_dir)
    print(f"icu_encounters={summary['cohort']['icu_encounters']}")
    print(f"unique_hospital_stays={summary['cohort']['unique_hospital_stays']}")
    print(f"encounter_mortality_prevalence={summary['cohort']['encounter_mortality_prevalence']:.4f}")
    print(f"wrote={args.output_dir}")


if __name__ == "__main__":
    main()
