"""Run the adaptive swarm experiment over compact patient JSONL records."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from config import SwarmConfig
from schemas import PatientResult


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run adaptive swarm mortality prediction.")
    parser.add_argument("--input", required=True, type=Path, help="Input compact patient JSONL.")
    parser.add_argument("--output", required=True, type=Path, help="Output result JSONL.")
    parser.add_argument("--resume", action="store_true", help="Skip patient IDs already in output.")
    parser.add_argument("--limit", type=int, default=None, help="Optional maximum patients to process.")
    parser.add_argument("--ollama-host", default=None, help="Override Ollama host.")
    parser.add_argument("--model", default=None, help="Override Ollama model.")
    return parser.parse_args()


def completed_patient_ids(output_path: Path) -> set[int]:
    if not output_path.exists():
        return set()
    completed = set()
    with output_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                completed.add(int(json.loads(line)["patientunitstayid"]))
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                continue
    return completed


def iter_patients(input_path: Path):
    with input_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            patient = json.loads(line)
            if "patientunitstayid" not in patient:
                raise ValueError(f"Missing patientunitstayid on input line {line_number}")
            yield patient


def error_result(patient: dict[str, Any], config: SwarmConfig, error: Exception) -> dict[str, Any]:
    return {
        "patientunitstayid": int(patient.get("patientunitstayid", -1)),
        "architecture": "adaptive_swarm",
        "model": config.model,
        "initial_specialist_outputs": [],
        "revision_outputs": [],
        "latest_specialist_outputs": [],
        "disagreement_history": [],
        "aggregation_result": {},
        "explanation_output": {},
        "termination_reason": "inference_error",
        "max_revision_rounds_reached": False,
        "consensus_reached": False,
        "audit_warnings": [],
        "model_calls": 0,
        "runtime_seconds": 0.0,
        "errors": [str(error)],
    }


def main() -> None:
    args = parse_args()
    output_path: Path = args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)

    config = SwarmConfig(
        model=args.model or SwarmConfig.model,
        ollama_host=args.ollama_host or SwarmConfig.ollama_host,
    )
    completed = completed_patient_ids(output_path) if args.resume else set()
    processed = 0

    with output_path.open("a", encoding="utf-8") as output_handle:
        for patient in iter_patients(args.input):
            from graph import run_patient

            patient_id = int(patient["patientunitstayid"])
            if patient_id in completed:
                continue
            if args.limit is not None and processed >= args.limit:
                break
            try:
                result = run_patient(patient, config)
                PatientResult.model_validate(result)
            except Exception as exc:  # Keep long RunPod jobs moving.
                result = error_result(patient, config, exc)
            output_handle.write(json.dumps(result, ensure_ascii=False, sort_keys=True) + "\n")
            output_handle.flush()
            processed += 1
            print(f"processed patientunitstayid={patient_id}")


if __name__ == "__main__":
    main()
