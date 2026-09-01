import json
import tempfile
import unittest
from pathlib import Path

from scripts import run_icu2012_experiments as runner


class ICU2012ExperimentLauncherTests(unittest.TestCase):
    def test_reference_contract_matches_completed_eicu_outputs(self):
        model, schemas = runner.load_reference_contract()

        self.assertEqual("qwen3.5:27b-q4_K_M", model)
        self.assertEqual(
            {
                "aggregation_result",
                "architecture",
                "audit_warnings",
                "consensus_reached",
                "disagreement_history",
                "errors",
                "explanation_output",
                "initial_specialist_outputs",
                "latest_specialist_outputs",
                "max_revision_rounds_reached",
                "model",
                "model_calls",
                "patientunitstayid",
                "revision_outputs",
                "runtime_seconds",
                "termination_reason",
            },
            schemas["adaptive_swarm"],
        )
        self.assertEqual(
            {
                "aggregation_result",
                "architecture",
                "audit_warnings",
                "consensus_reached",
                "errors",
                "explanation_output",
                "max_revision_rounds_reached",
                "model",
                "model_calls",
                "patientunitstayid",
                "runtime_seconds",
                "specialist_outputs",
                "termination_reason",
            },
            schemas["fixed_voting"],
        )

    def test_locked_sample_and_labels_validate(self):
        patient_ids = runner.validate_cohort(runner.DEFAULT_INPUT, runner.DEFAULT_LABELS)

        self.assertEqual(1607, len(patient_ids))
        self.assertEqual(1607, len(set(patient_ids)))

    def test_command_pins_model_and_resume(self):
        architecture = runner.ARCHITECTURES["adaptive_swarm"]
        command = runner.build_command(
            architecture,
            input_path=runner.DEFAULT_INPUT,
            output_path=Path("/tmp/adaptive.jsonl"),
            model="qwen3.5:27b-q4_K_M",
            limit=2,
            ollama_host="http://ollama:11434",
        )

        self.assertIn("--resume", command)
        self.assertEqual("qwen3.5:27b-q4_K_M", command[command.index("--model") + 1])
        self.assertEqual("2", command[command.index("--limit") + 1])
        self.assertEqual("http://ollama:11434", command[command.index("--ollama-host") + 1])

    def test_resume_validation_rejects_wrong_model(self):
        architecture = runner.ARCHITECTURES["fixed_voting"]
        _, schemas = runner.load_reference_contract()
        with architecture.reference_output.open() as handle:
            reference = json.loads(handle.readline())
        patient_id = int(reference["patientunitstayid"])
        reference["model"] = "wrong-model"

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / architecture.output_filename
            output.write_text(json.dumps(reference) + "\n")
            with self.assertRaisesRegex(ValueError, "Model mismatch"):
                runner.validate_resume_output(
                    output,
                    architecture=architecture,
                    model="qwen3.5:27b-q4_K_M",
                    input_ids={patient_id},
                    expected_keys=schemas[architecture.name],
                )


if __name__ == "__main__":
    unittest.main()
