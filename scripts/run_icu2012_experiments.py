#!/usr/bin/env python3
"""Run the ICU-2012 cohort through the completed eICU experiment setup.

This launcher deliberately reuses the existing adaptive_swarm and fixed_voting
entry points. It pins the model to the tag recorded in both completed eICU raw
result files, validates the input/label join, and writes the equivalent pair of
raw JSONL outputs under evaluation/outputs/ICU-2012/raw_result.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shlex
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "data" / "ICU-2012" / "processed" / "ehr_records_compact.jsonl"
DEFAULT_LABELS = ROOT / "data" / "ICU-2012" / "processed" / "mortality_labels.csv"
DEFAULT_OUTPUT_DIR = ROOT / "evaluation" / "outputs" / "ICU-2012" / "raw_result"
REFERENCE_OUTPUT_DIR = ROOT / "evaluation" / "outputs" / "eICU" / "raw_result"
EXPECTED_SAMPLE_SIZE = 1607


@dataclass(frozen=True)
class Architecture:
    name: str
    directory: Path
    output_filename: str

    @property
    def runner(self) -> Path:
        return self.directory / "run_experiment.py"

    @property
    def reference_output(self) -> Path:
        return REFERENCE_OUTPUT_DIR / self.output_filename


ARCHITECTURES = {
    "adaptive_swarm": Architecture(
        name="adaptive_swarm",
        directory=ROOT / "adaptive_swarm",
        output_filename="adaptive_swarm_results.jsonl",
    ),
    "fixed_voting": Architecture(
        name="fixed_voting",
        directory=ROOT / "fixed_voting",
        output_filename="fixed_voting_results.jsonl",
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--architecture",
        choices=["both", *ARCHITECTURES],
        default="both",
        help="Run one architecture or both sequentially (default: both).",
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional patient limit per selected architecture for a smoke test.",
    )
    parser.add_argument(
        "--ollama-host",
        default=None,
        help="Override OLLAMA_HOST without changing any other eICU setting.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and print commands without creating outputs or calling the model.",
    )
    return parser.parse_args()


def load_reference_contract() -> tuple[str, dict[str, set[str]]]:
    """Return the shared eICU model tag and per-architecture output keys."""
    models: set[str] = set()
    schemas: dict[str, set[str]] = {}
    for architecture in ARCHITECTURES.values():
        if not architecture.reference_output.exists():
            raise FileNotFoundError(
                f"Missing eICU reference output: {architecture.reference_output}"
            )
        first_record: dict[str, Any] | None = None
        with architecture.reference_output.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                record = json.loads(line)
                if first_record is None:
                    first_record = record
                elif set(record) != set(first_record):
                    raise ValueError(
                        f"Inconsistent raw output schema in "
                        f"{architecture.reference_output}:{line_number}"
                    )
                if record.get("architecture") != architecture.name:
                    raise ValueError(
                        f"Unexpected architecture in {architecture.reference_output}:{line_number}"
                    )
                models.add(str(record["model"]))
        if first_record is None:
            raise ValueError(f"Empty eICU reference output: {architecture.reference_output}")
        schemas[architecture.name] = set(first_record)
    if len(models) != 1:
        raise ValueError(f"eICU architectures did not use one shared model tag: {sorted(models)}")
    return models.pop(), schemas


def validate_cohort(input_path: Path, labels_path: Path) -> list[int]:
    """Validate the model input and return IDs in JSONL order."""
    patient_ids: list[int] = []
    seen: set[int] = set()
    with input_path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            patient_id = int(record["patientunitstayid"])
            if patient_id in seen:
                raise ValueError(f"Duplicate patientunitstayid in input: {patient_id}")
            if "hospital_mortality" in record:
                raise ValueError(f"Outcome leakage in input record {patient_id}")
            if record.get("record_metadata", {}).get("contains_outcome") is not False:
                raise ValueError(f"contains_outcome must be false for input record {patient_id}")
            patient_ids.append(patient_id)
            seen.add(patient_id)

    label_ids: list[int] = []
    label_seen: set[int] = set()
    with labels_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        expected_fields = [
            "patientunitstayid",
            "patienthealthsystemstayid",
            "hospital_mortality",
        ]
        if reader.fieldnames != expected_fields:
            raise ValueError(f"Unexpected labels schema: {reader.fieldnames}")
        for row in reader:
            patient_id = int(row["patientunitstayid"])
            label = int(row["hospital_mortality"])
            if patient_id in label_seen:
                raise ValueError(f"Duplicate patientunitstayid in labels: {patient_id}")
            if label not in {0, 1}:
                raise ValueError(f"Invalid hospital_mortality for {patient_id}: {label}")
            label_ids.append(patient_id)
            label_seen.add(patient_id)

    if patient_ids != label_ids:
        raise ValueError("Input JSONL and labels CSV do not have the same ordered patient IDs")
    if len(patient_ids) != EXPECTED_SAMPLE_SIZE:
        raise ValueError(
            f"Expected the locked {EXPECTED_SAMPLE_SIZE}-record ICU-2012 sample, "
            f"found {len(patient_ids)} records"
        )
    return patient_ids


def validate_resume_output(
    output_path: Path,
    *,
    architecture: Architecture,
    model: str,
    input_ids: set[int],
    expected_keys: set[str],
) -> int:
    """Prevent resuming into a file from another cohort, model, or schema."""
    if not output_path.exists():
        return 0
    completed: set[int] = set()
    with output_path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            patient_id = int(record["patientunitstayid"])
            if patient_id in completed:
                raise ValueError(f"Duplicate result patientunitstayid in {output_path}: {patient_id}")
            if patient_id not in input_ids:
                raise ValueError(f"Result ID {patient_id} is not in the ICU-2012 sample")
            if record.get("architecture") != architecture.name:
                raise ValueError(f"Architecture mismatch in {output_path}:{line_number}")
            if record.get("model") != model:
                raise ValueError(
                    f"Model mismatch in {output_path}:{line_number}: "
                    f"{record.get('model')!r} != {model!r}"
                )
            if set(record) != expected_keys:
                raise ValueError(f"Raw output schema mismatch in {output_path}:{line_number}")
            completed.add(patient_id)
    return len(completed)


def selected_architectures(choice: str) -> list[Architecture]:
    if choice == "both":
        return [ARCHITECTURES["adaptive_swarm"], ARCHITECTURES["fixed_voting"]]
    return [ARCHITECTURES[choice]]


def build_command(
    architecture: Architecture,
    *,
    input_path: Path,
    output_path: Path,
    model: str,
    limit: int | None,
    ollama_host: str | None,
) -> list[str]:
    command = [
        sys.executable,
        str(architecture.runner),
        "--input",
        str(input_path),
        "--output",
        str(output_path),
        "--model",
        model,
        "--resume",
    ]
    if limit is not None:
        command.extend(["--limit", str(limit)])
    if ollama_host is not None:
        command.extend(["--ollama-host", ollama_host])
    return command


def main() -> None:
    args = parse_args()
    input_path = args.input.resolve()
    labels_path = args.labels.resolve()
    output_dir = args.output_dir.resolve()
    model, reference_schemas = load_reference_contract()
    ordered_ids = validate_cohort(input_path, labels_path)
    input_ids = set(ordered_ids)

    print(f"input={input_path}")
    print(f"labels={labels_path}")
    print(f"records={len(ordered_ids)}")
    print(f"model={model}")
    print("resume=true")

    commands: list[tuple[Architecture, Path, list[str]]] = []
    for architecture in selected_architectures(args.architecture):
        output_path = output_dir / architecture.output_filename
        completed = validate_resume_output(
            output_path,
            architecture=architecture,
            model=model,
            input_ids=input_ids,
            expected_keys=reference_schemas[architecture.name],
        )
        command = build_command(
            architecture,
            input_path=input_path,
            output_path=output_path,
            model=model,
            limit=args.limit,
            ollama_host=args.ollama_host,
        )
        print(f"{architecture.name}_completed={completed}")
        print(f"{architecture.name}_output={output_path}")
        print(f"{architecture.name}_command={shlex.join(command)}")
        commands.append((architecture, output_path, command))

    if args.dry_run:
        print("dry_run=true; no output files created and no model calls made")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    for architecture, _, command in commands:
        print(f"starting={architecture.name}", flush=True)
        subprocess.run(
            command,
            cwd=architecture.directory,
            env=environment,
            check=True,
        )
        print(f"finished={architecture.name}", flush=True)


if __name__ == "__main__":
    main()
