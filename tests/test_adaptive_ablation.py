from __future__ import annotations

import unittest

from evaluation import adaptive_ablation as ablation


def output(agent: str, probability: float, prediction: int, abstained: bool = False):
    return {
        "agent": agent,
        "mortality_probability": probability,
        "binary_prediction": prediction,
        "confidence": 0.5,
        "abstained": abstained,
        "evidence_ids": [],
        "rationale": "",
    }


class AdaptiveAblationTests(unittest.TestCase):
    def test_performance_metrics_include_auc_pr_brier_and_confusion(self):
        labels = [0, 0, 1, 1]
        scores = [0.1, 0.4, 0.35, 0.9]

        metrics = ablation.performance_metrics(labels, scores, threshold=0.5)

        self.assertEqual(round(metrics["auroc"], 4), 0.75)
        self.assertEqual(round(metrics["auprc"], 4), 0.8333)
        self.assertEqual(round(metrics["brier_score"], 4), 0.1506)
        self.assertEqual(metrics["tp"], 1)
        self.assertEqual(metrics["fp"], 0)
        self.assertEqual(metrics["tn"], 2)
        self.assertEqual(metrics["fn"], 1)
        self.assertEqual(metrics["sensitivity"], 0.5)
        self.assertEqual(metrics["specificity"], 1.0)

    def test_case_rows_aggregate_initial_outputs_with_shared_aggregator(self):
        rows = [
            {
                "patientunitstayid": 1,
                "initial_specialist_outputs": [
                    output("a", 0.2, 0),
                    output("b", 0.7, 1),
                    output("c", 0.8, 1),
                ],
                "aggregation_result": {
                    "mortality_probability": 0.4,
                    "binary_prediction": 0,
                    "decision_rule": "active_agent_majority_vote",
                },
                "revision_outputs": [{}],
                "disagreement_history": [{}, {}],
                "termination_reason": "consensus_after_revision",
            }
        ]

        cases = ablation.case_rows(rows, {1: 1})

        self.assertEqual(len(cases), 1)
        self.assertEqual(cases[0]["initial_binary_prediction"], 1)
        self.assertEqual(cases[0]["initial_mortality_probability"], 0.5667)
        self.assertEqual(cases[0]["final_binary_prediction"], 0)
        self.assertEqual(cases[0]["prediction_transition"], "1->0")
        self.assertEqual(round(cases[0]["probability_delta"], 4), -0.1667)

    def test_revision_delta_rows_compare_revision_to_previous_agent_state(self):
        rows = [
            {
                "patientunitstayid": 1,
                "initial_specialist_outputs": [
                    output("a", 0.2, 0),
                    output("b", 0.7, 1),
                ],
                "revision_outputs": [
                    {
                        **output("a", 0.6, 1),
                        "revision_round": 1,
                        "revision_made": True,
                        "revision_exhausted": False,
                        "revision_basis": "cross_agent_report_relevant_to_domain",
                    },
                    {
                        **output("a", 0.4, 0),
                        "revision_round": 2,
                        "revision_made": True,
                        "revision_exhausted": False,
                        "revision_basis": "cross_agent_report_relevant_to_domain",
                    },
                ],
            }
        ]

        deltas = ablation.revision_delta_rows(rows, {1: 0})

        self.assertEqual([row["revision_round"] for row in deltas], [1, 2])
        self.assertEqual([round(row["probability_delta"], 4) for row in deltas], [0.4, -0.2])
        self.assertEqual([row["prediction_transition"] for row in deltas], ["0->1", "1->0"])

    def test_disagreement_triggers_use_adaptive_thresholds(self):
        triggers = ablation.disagreement_triggers(
            {
                "tied_vote": True,
                "high_confidence_conflict": False,
                "probability_range": 0.3,
                "probability_std": 0.13,
            }
        )

        self.assertEqual(triggers, ["tied_vote", "probability_range", "probability_std"])


if __name__ == "__main__":
    unittest.main()
