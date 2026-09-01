from __future__ import annotations

import unittest

from evaluation import clustered_bootstrap_analysis as cba


class ClusteredBootstrapAnalysisTests(unittest.TestCase):
    def test_cluster_map_groups_repeated_encounters_by_hospital_stay(self):
        rows = [
            {"patientunitstayid": 1, "patienthealthsystemstayid": 10},
            {"patientunitstayid": 2, "patienthealthsystemstayid": 10},
            {"patientunitstayid": 3, "patienthealthsystemstayid": 20},
        ]

        clusters = cba.cluster_map(rows)

        self.assertEqual(sorted(clusters), [10, 20])
        self.assertEqual([row["patientunitstayid"] for row in clusters[10]], [1, 2])
        self.assertEqual([row["patientunitstayid"] for row in clusters[20]], [3])

    def test_clustered_bootstrap_applies_same_sampled_clusters_to_both_fields(self):
        rows = [
            {"patienthealthsystemstayid": 1, "left": 1.0, "right": 0.0},
            {"patienthealthsystemstayid": 1, "left": 1.0, "right": 0.0},
            {"patienthealthsystemstayid": 2, "left": 1.0, "right": 0.0},
        ]

        def metric(sampled_rows, field):
            return {"mean": sum(row[field] for row in sampled_rows) / len(sampled_rows)}

        diffs = cba.bootstrap_differences(rows, metric, "left", "right", replicates=50, seed=1)

        self.assertEqual(diffs["mean"], (1.0, 1.0, 1.0))

    def test_cohort_summary_counts_repeated_stays_and_discordance(self):
        rows = [
            {"patientunitstayid": 1, "patienthealthsystemstayid": 10, "label": 0},
            {"patientunitstayid": 2, "patienthealthsystemstayid": 10, "label": 0},
            {"patientunitstayid": 3, "patienthealthsystemstayid": 20, "label": 1},
        ]

        summary = cba.cohort_summary(rows)

        self.assertEqual(summary["icu_encounters"], 3)
        self.assertEqual(summary["unique_hospital_stays"], 2)
        self.assertEqual(summary["repeated_hospital_stays"], 1)
        self.assertEqual(summary["extra_icu_encounters_in_repeated_stays"], 1)
        self.assertEqual(summary["discordant_outcomes_within_hospital_stay"], 0)


if __name__ == "__main__":
    unittest.main()
