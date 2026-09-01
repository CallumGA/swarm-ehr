"""Prompts for specialist, revision, and explanation calls."""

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


REVISION_SCHEMA_HINT = {
    **SPECIALIST_SCHEMA_HINT,
    "revision_made": True,
    "revision_summary": "",
    "revision_basis": "domain_evidence_reassessment",
    "revision_exhausted": False,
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
{missing_data_prompt_rules()}

Required JSON shape:
{_json(SPECIALIST_SCHEMA_HINT)}

Patient section:
{_json(patient_section)}
""".strip()


def revision_prompt(
    agent_key: str,
    patient_section: dict[str, Any],
    previous_output: dict[str, Any],
    other_predictions: list[dict[str, Any]],
    conflicting_evidence: dict[str, Any],
) -> str:
    specialist = SPECIALISTS[agent_key]
    return f"""
You are the {specialist["name"]} specialist in an adaptive swarm revision round.

Task:
Reconsider your prior assessment while remaining independent. You may keep or revise your
prediction. Do not follow the majority unless the evidence supports it.

Rules:
- Return JSON only. No markdown.
- Do not include chain-of-thought.
- Cite only evidence_ids from your own assigned domain and supplied patient section.
- You may read other agents' conclusions, but do not directly reinterpret raw evidence from another domain.
- Cross-domain information may only be described as another agent's reported conclusion, not as independently verified evidence.
- Cross-agent reports may affect your assessment only when they change the interpretation of evidence already present in your own domain.
- Do not change prediction solely because another domain has severe findings when your own domain has no usable evidence.
- Do not predict survival because an absent treatment is not listed.
- Restate your own domain-specific evidence.
- Identify which reported disagreement is relevant to your domain.
- Decide independently whether your prediction should change.
- Preserve your original prediction when cross-agent discussion does not provide domain-relevant grounds for revision.
- Avoid matching another agent's confidence without justification.
- Do not change solely because a majority disagrees.
- Do not assume missing information is normal.
- PRN medication orders are not proof of administration.
- Keep rationale and revision_summary concise.
- revision_basis must be one of: domain_evidence_reassessment, clarified_missingness, cross_agent_report_relevant_to_domain, no_domain_basis_to_change, other.
{missing_data_prompt_rules()}

Required JSON shape:
{_json(REVISION_SCHEMA_HINT)}

Your original patient section:
{_json(patient_section)}

Your previous assessment:
{_json(previous_output)}

Other specialist predictions:
{_json(other_predictions)}

Relevant conflicting evidence:
{_json(conflicting_evidence)}
""".strip()


def explanation_prompt(
    patientunitstayid: int,
    latest_outputs: list[dict[str, Any]],
    aggregation_result: dict[str, Any],
    cited_evidence: dict[str, Any],
    disagreement: dict[str, Any],
    revision_history: list[dict[str, Any]],
    rounds_completed: int,
) -> str:
    return f"""
You are the explanation node for an adaptive-swarm ICU mortality prediction study.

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
- Disclose unresolved disagreement or uncertainty.
- Remain concise and auditable.
- Avoid unsupported diagnoses or causal claims.
{missing_data_prompt_rules()}

Required JSON shape:
{_json(EXPLANATION_SCHEMA_HINT)}

patientunitstayid:
{patientunitstayid}

Latest specialist assessments used in deterministic aggregation:
{_json(latest_outputs)}

Deterministic final prediction and aggregation result:
{_json(aggregation_result)}

Cited evidence:
{_json(cited_evidence)}

Disagreement measurements:
{_json(disagreement)}

Revision history:
{_json(revision_history)}

rounds_completed:
{rounds_completed}
""".strip()
