"""Prompts for fixed-voting specialists and explanation generation."""

from __future__ import annotations

import json
from typing import Any

from common.validation import missing_data_prompt_rules


SPECIALISTS = {
    "admission_demographics": {
        "name": "Admission and Demographics",
        "sections": ["demographics", "admission"],
    },
    "history_diagnoses": {
        "name": "Medical History and Diagnoses",
        "sections": ["history", "diagnoses"],
    },
    "laboratory": {
        "name": "Laboratory Results",
        "sections": ["laboratory"],
    },
    "medications_treatments": {
        "name": "Medications, Infusions, and Treatments",
        "sections": ["medications", "infusions", "treatments"],
    },
}


SPECIALIST_SCHEMA_HINT = {
    "agent": "",
    "mortality_probability": 0.0,
    "binary_prediction": 0,
    "confidence": 0.0,
    "evidence_ids": [],
    "rationale": "",
    "evidence_domain": "",
    "evidence_count": 0,
    "missing_data_caution": False,
    "abstained": False,
    "abstention_reason": None,
}


EXPLANATION_SCHEMA_HINT = {
    "supporting_evidence_ids": [],
    "counterevidence_ids": [],
    "uncertainties": [],
    "explanation": "",
    "disagreement_summary": "",
    "unsupported_claims_detected": False,
    "evidence_validation_passed": False,
}


def _json(data: Any) -> str:
    return json.dumps(data, indent=2, sort_keys=True)


def specialist_prompt(agent_key: str, patient_section: dict[str, Any]) -> str:
    specialist = SPECIALISTS[agent_key]
    return f"""
You are the {specialist["name"]} specialist for an ICU mortality prediction study.

Task:
Assess first-24-hour in-hospital mortality risk using ONLY the evidence supplied below.

Rules:
- Return JSON only. No markdown.
- Do not include chain-of-thought.
- Do not assume missing information is normal.
- Cite only evidence_ids present in the supplied patient section.
- PRN medication orders are not proof of administration.
- Keep rationale concise and auditable.
- You will not see other specialists' outputs.
{missing_data_prompt_rules()}

Required JSON shape:
{_json(SPECIALIST_SCHEMA_HINT)}

Patient section:
{_json(patient_section)}
""".strip()


def explanation_prompt(
    patientunitstayid: int,
    specialist_outputs: list[dict[str, Any]],
    aggregation_result: dict[str, Any],
    cited_evidence: dict[str, Any],
    disagreement: dict[str, Any],
) -> str:
    return f"""
You are the explanation node for a fixed-voting ICU mortality prediction study.

The mortality probability and binary prediction have already been determined by the
multi-agent architecture. Do not recalculate, revise, override, or contradict them.
Your task is only to generate a concise evidence-linked explanation of the supplied result.

Rules:
- Return JSON only. No markdown.
- Do not include chain-of-thought.
- Use only evidence present in cited_evidence.
- State the already-determined predicted outcome.
- Identify strongest supporting evidence.
- Mention important counterevidence.
- Disclose disagreement or uncertainty.
- Remain concise and auditable.
- Avoid unsupported diagnoses or causal claims.
{missing_data_prompt_rules()}

Required JSON shape:
{_json(EXPLANATION_SCHEMA_HINT)}

patientunitstayid:
{patientunitstayid}

Specialist assessments used in deterministic aggregation:
{_json(specialist_outputs)}

Deterministic final prediction and aggregation result:
{_json(aggregation_result)}

Cited evidence:
{_json(cited_evidence)}

Disagreement statistics:
{_json(disagreement)}
""".strip()
