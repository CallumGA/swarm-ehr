"""Shared deterministic aggregation for all multi-agent architectures."""

from __future__ import annotations

import statistics
from typing import Any


def aggregate_specialist_predictions(
    specialist_outputs: list[dict[str, Any]],
    *,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Aggregate non-abstaining specialist predictions without confidence weighting."""
    valid = [
        output
        for output in specialist_outputs
        if "mortality_probability" in output and "binary_prediction" in output
    ]
    active = [output for output in valid if not output.get("abstained", False)]
    abstaining = [output for output in valid if output.get("abstained", False)]
    active_agents = [output.get("agent", "") for output in active]
    abstaining_agents = [output.get("agent", "") for output in abstaining]
    invalid_output_agents = [
        output.get("agent", "")
        for output in abstaining
        if output.get("abstention_reason") == "invalid_model_output"
    ]
    shared_counts = {
        "configured_agent_count": len(specialist_outputs),
        "invalid_output_agent_count": len(invalid_output_agents),
        "invalid_output_agents": invalid_output_agents,
    }

    if not active:
        return {
            "mortality_probability": 0.5,
            "binary_prediction": 0,
            "mortality_votes": 0,
            "survival_votes": 0,
            "tie": True,
            "mean_probability": 0.5,
            "median_probability": 0.5,
            "probability_range": 0.0,
            "probability_std": 0.0,
            "active_agent_count": 0,
            "abstaining_agent_count": len(abstaining),
            "active_agents": active_agents,
            "abstaining_agents": abstaining_agents,
            "decision_rule": "all_agents_abstained_neutral_fallback",
            "vote_tie_broken_by_probability": False,
            **shared_counts,
        }

    probabilities = [float(output["mortality_probability"]) for output in active]
    votes = [int(output["binary_prediction"]) for output in active]
    mortality_votes = sum(votes)
    survival_votes = len(votes) - mortality_votes
    mean_probability = statistics.fmean(probabilities)
    median_probability = statistics.median(probabilities)
    probability_range = max(probabilities) - min(probabilities)
    probability_std = statistics.pstdev(probabilities) if len(probabilities) > 1 else 0.0
    tie = mortality_votes == survival_votes

    if mortality_votes > survival_votes:
        binary_prediction = 1
        decision_rule = "active_agent_majority_vote"
        tie_broken = False
    elif survival_votes > mortality_votes:
        binary_prediction = 0
        decision_rule = "active_agent_majority_vote"
        tie_broken = False
    else:
        binary_prediction = int(mean_probability >= threshold)
        decision_rule = "active_agent_probability_tiebreak"
        tie_broken = True

    return {
        "mortality_probability": round(mean_probability, 4),
        "binary_prediction": binary_prediction,
        "mortality_votes": mortality_votes,
        "survival_votes": survival_votes,
        "tie": tie,
        "mean_probability": round(mean_probability, 4),
        "median_probability": round(float(median_probability), 4),
        "probability_range": round(probability_range, 4),
        "probability_std": round(probability_std, 4),
        "active_agent_count": len(active),
        "abstaining_agent_count": len(abstaining),
        "active_agents": active_agents,
        "abstaining_agents": abstaining_agents,
        "decision_rule": decision_rule,
        "vote_tie_broken_by_probability": tie_broken,
        **shared_counts,
    }
