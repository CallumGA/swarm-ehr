from __future__ import annotations

import unittest

from evaluation import predictive_metrics as metrics


class PredictiveMetricsTests(unittest.TestCase):
    def test_performance_metrics_include_primary_operating_point_values(self):
        labels = [0, 0, 1, 1]
        scores = [0.1, 0.4, 0.35, 0.9]

        result = metrics.performance_metrics(labels, scores, threshold=0.5)

        self.assertEqual(round(result["auroc"], 4), 0.75)
        self.assertEqual(round(result["auprc"], 4), 0.8333)
        self.assertEqual(round(result["brier_score"], 4), 0.1506)
        self.assertEqual(result["tp"], 1)
        self.assertEqual(result["fp"], 0)
        self.assertEqual(result["tn"], 2)
        self.assertEqual(result["fn"], 1)
        self.assertEqual(result["sensitivity"], 0.5)
        self.assertEqual(result["specificity"], 1.0)
        self.assertEqual(round(result["ppv"], 4), 1.0)
        self.assertEqual(round(result["npv"], 4), 0.6667)
        self.assertEqual(round(result["balanced_accuracy"], 4), 0.75)
        self.assertEqual(round(result["mcc"], 4), 0.5774)
        self.assertEqual(round(result["f1"], 4), 0.6667)
        self.assertEqual(round(result["prediction_prevalence"], 4), 0.25)

    def test_clustered_metric_intervals_resample_whole_hospital_stays(self):
        rows = [
            {"patienthealthsystemstayid": 1, "score": 1.0},
            {"patienthealthsystemstayid": 1, "score": 1.0},
            {"patienthealthsystemstayid": 2, "score": 1.0},
        ]

        def metric(sampled_rows, field):
            return {"mean": sum(row[field] for row in sampled_rows) / len(sampled_rows)}

        intervals = metrics.clustered_metric_intervals(rows, metric, "score", replicates=50, seed=7)

        self.assertEqual(intervals["mean"], (1.0, 1.0, 1.0))

    def test_clustered_paired_differences_preserve_pairing(self):
        rows = [
            {"patienthealthsystemstayid": 1, "left": 0.8, "right": 0.4},
            {"patienthealthsystemstayid": 1, "left": 0.6, "right": 0.2},
            {"patienthealthsystemstayid": 2, "left": 0.9, "right": 0.5},
        ]

        def metric(sampled_rows, field):
            return {"mean": sum(row[field] for row in sampled_rows) / len(sampled_rows)}

        diffs = metrics.clustered_paired_differences(rows, metric, "left", "right", replicates=50, seed=7)

        self.assertEqual(round(diffs["mean"][0], 4), 0.4)
        self.assertEqual(round(diffs["mean"][1], 4), 0.4)
        self.assertEqual(round(diffs["mean"][2], 4), 0.4)


if __name__ == "__main__":
    unittest.main()
