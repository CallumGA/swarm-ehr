"""Reusable predictive metrics and hospital-stay clustered intervals."""

from __future__ import annotations

import math
import random
import statistics
from collections import defaultdict
from typing import Any, Callable, Iterable


DEFAULT_THRESHOLD = 0.5
BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_SEED = 20260801


PREDICTIVE_METRIC_NAMES = (
    "auroc",
    "auprc",
    "brier_score",
    "sensitivity",
    "specificity",
    "ppv",
    "npv",
    "balanced_accuracy",
    "mcc",
    "f1",
    "accuracy",
    "prediction_prevalence",
)


def safe_divide(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def confusion(labels: Iterable[int], scores: Iterable[float], threshold: float = DEFAULT_THRESHOLD) -> dict[str, int]:
    tp = fp = tn = fn = 0
    for label, score in zip(labels, scores):
        prediction = int(float(score) >= threshold)
        if int(label) == 1 and prediction == 1:
            tp += 1
        elif int(label) == 1 and prediction == 0:
            fn += 1
        elif int(label) == 0 and prediction == 1:
            fp += 1
        else:
            tn += 1
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn}


def rates_from_confusion(cm: dict[str, int]) -> dict[str, float]:
    tp, fp, tn, fn = cm["tp"], cm["fp"], cm["tn"], cm["fn"]
    total = tp + fp + tn + fn
    sensitivity = safe_divide(tp, tp + fn)
    specificity = safe_divide(tn, tn + fp)
    ppv = safe_divide(tp, tp + fp)
    npv = safe_divide(tn, tn + fn)
    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {
        "accuracy": safe_divide(tp + tn, total),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "ppv": ppv,
        "npv": npv,
        "balanced_accuracy": (sensitivity + specificity) / 2,
        "mcc": safe_divide(tp * tn - fp * fn, denominator),
        "f1": safe_divide(2 * tp, 2 * tp + fp + fn),
        "prediction_prevalence": safe_divide(tp + fp, total),
    }


def auroc(labels: list[int], scores: list[float]) -> float:
    positives = sum(labels)
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        return 0.0

    indexed = sorted(enumerate(scores), key=lambda item: item[1])
    ranks = [0.0] * len(scores)
    index = 0
    while index < len(indexed):
        end = index + 1
        while end < len(indexed) and indexed[end][1] == indexed[index][1]:
            end += 1
        average_rank = (index + 1 + end) / 2
        for position in range(index, end):
            ranks[indexed[position][0]] = average_rank
        index = end

    positive_rank_sum = sum(rank for rank, label in zip(ranks, labels) if label == 1)
    return (positive_rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def auprc(labels: list[int], scores: list[float]) -> float:
    positives = sum(labels)
    if positives == 0:
        return 0.0
    ordered = sorted(zip(scores, labels), key=lambda item: item[0], reverse=True)
    tp = fp = 0
    previous_recall = 0.0
    area = 0.0
    index = 0
    while index < len(ordered):
        score = ordered[index][0]
        block_positive = block_negative = 0
        while index < len(ordered) and ordered[index][0] == score:
            if ordered[index][1] == 1:
                block_positive += 1
            else:
                block_negative += 1
            index += 1
        tp += block_positive
        fp += block_negative
        recall = tp / positives
        precision = tp / (tp + fp) if tp + fp else 1.0
        area += (recall - previous_recall) * precision
        previous_recall = recall
    return area


def brier_score(labels: list[int], scores: list[float]) -> float:
    return statistics.fmean((score - label) ** 2 for label, score in zip(labels, scores))


def performance_metrics(
    labels: list[int],
    scores: list[float],
    threshold: float = DEFAULT_THRESHOLD,
) -> dict[str, Any]:
    cm = confusion(labels, scores, threshold)
    return {
        "auroc": auroc(labels, scores),
        "auprc": auprc(labels, scores),
        "brier_score": brier_score(labels, scores),
        **rates_from_confusion(cm),
        **cm,
    }


def percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    index = (len(ordered) - 1) * probability
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = index - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def cluster_map(rows: list[dict[str, Any]]) -> dict[int, list[dict[str, Any]]]:
    clusters: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        clusters[int(row["patienthealthsystemstayid"])].append(row)
    return dict(clusters)


def clustered_metric_intervals(
    rows: list[dict[str, Any]],
    metric_fn: Callable[[list[dict[str, Any]], str], dict[str, float]],
    field: str,
    *,
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, tuple[float, float, float]]:
    clusters = cluster_map(rows)
    stay_ids = sorted(clusters)
    rng = random.Random(seed)
    observed = metric_fn(rows, field)
    samples = {metric: [] for metric in observed}

    for _ in range(replicates):
        sampled_rows = [
            row
            for stay_id in (rng.choice(stay_ids) for _ in stay_ids)
            for row in clusters[stay_id]
        ]
        metrics = metric_fn(sampled_rows, field)
        for metric, value in metrics.items():
            samples[metric].append(value)

    return {
        metric: (
            value,
            percentile(samples[metric], 0.025),
            percentile(samples[metric], 0.975),
        )
        for metric, value in observed.items()
    }


def clustered_paired_differences(
    rows: list[dict[str, Any]],
    metric_fn: Callable[[list[dict[str, Any]], str], dict[str, float]],
    left_field: str,
    right_field: str,
    *,
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, tuple[float, float, float]]:
    clusters = cluster_map(rows)
    stay_ids = sorted(clusters)
    rng = random.Random(seed)
    observed_left = metric_fn(rows, left_field)
    observed_right = metric_fn(rows, right_field)
    samples = {metric: [] for metric in observed_left}

    for _ in range(replicates):
        sampled_rows = [
            row
            for stay_id in (rng.choice(stay_ids) for _ in stay_ids)
            for row in clusters[stay_id]
        ]
        left = metric_fn(sampled_rows, left_field)
        right = metric_fn(sampled_rows, right_field)
        for metric in observed_left:
            samples[metric].append(left[metric] - right[metric])

    return {
        metric: (
            observed_left[metric] - observed_right[metric],
            percentile(samples[metric], 0.025),
            percentile(samples[metric], 0.975),
        )
        for metric in observed_left
    }


def roc_curve_points(labels: list[int], scores: list[float]) -> list[dict[str, float]]:
    thresholds = [math.inf, *sorted(set(scores), reverse=True), -math.inf]
    points = []
    for threshold in thresholds:
        cm = confusion(labels, scores, threshold)
        points.append(
            {
                "threshold": threshold,
                "fpr": safe_divide(cm["fp"], cm["fp"] + cm["tn"]),
                "tpr": safe_divide(cm["tp"], cm["tp"] + cm["fn"]),
            }
        )
    return points


def precision_recall_curve_points(labels: list[int], scores: list[float]) -> list[dict[str, float]]:
    thresholds = [math.inf, *sorted(set(scores), reverse=True), -math.inf]
    points = []
    for threshold in thresholds:
        cm = confusion(labels, scores, threshold)
        points.append(
            {
                "threshold": threshold,
                "recall": safe_divide(cm["tp"], cm["tp"] + cm["fn"]),
                "precision": safe_divide(cm["tp"], cm["tp"] + cm["fp"]) if cm["tp"] + cm["fp"] else 1.0,
            }
        )
    return points


def calibration_bins(
    labels: list[int],
    scores: list[float],
    *,
    bins: int = 10,
) -> list[dict[str, float]]:
    rows = []
    for index in range(bins):
        lower = index / bins
        upper = (index + 1) / bins
        if index == bins - 1:
            in_bin = lambda score: lower <= score <= upper
        else:
            in_bin = lambda score: lower <= score < upper
        selected = [
            (label, score)
            for label, score in zip(labels, scores)
            if in_bin(score)
        ]
        if not selected:
            rows.append(
                {
                    "bin": index + 1,
                    "lower": lower,
                    "upper": upper,
                    "n": 0,
                    "mean_risk_score": 0.0,
                    "observed_mortality": 0.0,
                }
            )
            continue
        selected_labels = [label for label, _ in selected]
        selected_scores = [score for _, score in selected]
        rows.append(
            {
                "bin": index + 1,
                "lower": lower,
                "upper": upper,
                "n": len(selected),
                "mean_risk_score": statistics.fmean(selected_scores),
                "observed_mortality": statistics.fmean(selected_labels),
            }
        )
    return rows
