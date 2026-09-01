"""Shared validation and audit helpers for agent outputs."""

from __future__ import annotations

import re
from typing import Any


AGENT_DOMAINS = {
    "admission_demographics": {
        "domain": "admission_demographics",
        "prefixes": ("DEM-", "ADM-"),
    },
    "history_diagnoses": {
        "domain": "history_diagnoses",
        "prefixes": ("HIS-", "DX-"),
    },
    "laboratory": {
        "domain": "laboratory",
        "prefixes": ("LAB-",),
    },
    "medications_treatments": {
        "domain": "medications_treatments",
        "prefixes": ("MED-", "INF-", "TRT-"),
    },
}

MISSINGNESS_CAUTION_PATTERN = re.compile(
    r"sparse|limited|missing|incomplete|not available|unavailable|unknown|not supplied|"
    r"insufficient|absence|no evidence",
    re.IGNORECASE,
)

UNSUPPORTED_CLAIM_PATTERN = re.compile(
    r"rules out|ruled out|proves|confirms|definitely|withheld|unnecessary|"
    r"inadequate care|treatment delay|poor care|because no|therefore no|"
    r"absence of vasopressors suggests stability|oral medications suggest stability|"
    r"able to tolerate po|lack of intervention indicates|no treatment was required|"
    r"icu admission confirms mortality risk|negative offset indicates severity|"
    r"absence of infusions indicates no shock|missing diagnoses imply no severe disease|"
    r"oral route implies|could not be critically ill",
    re.IGNORECASE,
)


def allowed_prefixes_for_agent(agent_key: str) -> tuple[str, ...]:
    """Return evidence ID prefixes allowed for one specialist."""
    return AGENT_DOMAINS[agent_key]["prefixes"]


def evidence_domain_for_agent(agent_key: str) -> str:
    """Return the evidence domain label for one specialist."""
    return AGENT_DOMAINS[agent_key]["domain"]


def invalid_evidence_ids(agent_key: str, evidence_ids: list[str], evidence_lookup: dict[str, Any]) -> list[str]:
    """Return cited evidence IDs that are missing or outside the agent domain."""
    prefixes = allowed_prefixes_for_agent(agent_key)
    invalid = []
    for evidence_id in evidence_ids:
        if evidence_id not in evidence_lookup or not evidence_id.startswith(prefixes):
            invalid.append(evidence_id)
    return invalid


def has_domain_evidence(agent_key: str, evidence_lookup: dict[str, Any]) -> bool:
    """Return whether the patient record contains usable evidence for an agent domain."""
    prefixes = allowed_prefixes_for_agent(agent_key)
    return any(evidence_id.startswith(prefixes) for evidence_id in evidence_lookup)


def _valid_domain_evidence_ids(
    raw_output: dict[str, Any] | None,
    *,
    agent_key: str,
    evidence_lookup: dict[str, Any],
) -> list[str]:
    """Extract valid in-domain evidence IDs from partially malformed model JSON."""
    if not isinstance(raw_output, dict):
        return []
    evidence_ids = raw_output.get("evidence_ids", [])
    if not isinstance(evidence_ids, list):
        return []
    prefixes = allowed_prefixes_for_agent(agent_key)
    valid = []
    for evidence_id in evidence_ids:
        if isinstance(evidence_id, str) and evidence_id in evidence_lookup and evidence_id.startswith(prefixes):
            valid.append(evidence_id)
    return valid


def normalize_raw_specialist_output(
    raw_output: dict[str, Any] | None,
    *,
    agent_key: str,
    evidence_lookup: dict[str, Any],
) -> tuple[dict[str, Any] | None, list[str]]:
    """Normalize no-evidence null directional fields before strict schema validation."""
    if not isinstance(raw_output, dict):
        return raw_output, []

    warnings: list[str] = []
    domain_has_evidence = has_domain_evidence(agent_key, evidence_lookup)
    has_null_direction = (
        raw_output.get("mortality_probability") is None
        or raw_output.get("binary_prediction") is None
    )
    model_abstained = raw_output.get("abstained") is True

    if (model_abstained or has_null_direction) and not domain_has_evidence:
        normalized = dict(raw_output)
        normalized["agent"] = agent_key
        normalized["abstained"] = True
        normalized["abstention_reason"] = "no_domain_evidence"
        normalized["mortality_probability"] = 0.5
        normalized["binary_prediction"] = 0
        normalized["confidence"] = 0.0
        normalized["missing_data_caution"] = True
        normalized.setdefault("evidence_ids", [])
        normalized.setdefault("rationale", "No usable evidence was supplied for this specialist domain.")
        return normalized, warnings

    return raw_output, warnings


def needs_directional_retry(raw_output: dict[str, Any] | None, *, agent_key: str, evidence_lookup: dict[str, Any]) -> bool:
    """Return whether usable domain evidence exists but directional fields are null."""
    if not isinstance(raw_output, dict):
        return has_domain_evidence(agent_key, evidence_lookup)
    has_null_direction = (
        raw_output.get("mortality_probability") is None
        or raw_output.get("binary_prediction") is None
    )
    return has_null_direction and has_domain_evidence(agent_key, evidence_lookup)


def sanitize_agent_output(
    output: dict[str, Any],
    *,
    agent_key: str,
    evidence_lookup: dict[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    """Add audit fields and remove out-of-domain evidence IDs."""
    invalid = invalid_evidence_ids(agent_key, output.get("evidence_ids", []), evidence_lookup)
    invalid_set = set(invalid)
    output["evidence_ids"] = [
        evidence_id for evidence_id in output.get("evidence_ids", []) if evidence_id not in invalid_set
    ]
    output["evidence_domain"] = evidence_domain_for_agent(agent_key)
    output["evidence_count"] = len(output["evidence_ids"])
    if "missing_data_caution" not in output:
        text = f"{output.get('rationale', '')} {output.get('revision_summary', '')}"
        output["missing_data_caution"] = bool(MISSINGNESS_CAUTION_PATTERN.search(text))
    if output["evidence_count"] == 0:
        output["abstained"] = True
        output["abstention_reason"] = "no_domain_evidence"
        output["confidence"] = 0.0
        output["mortality_probability"] = 0.5
        output["binary_prediction"] = 0
        output["missing_data_caution"] = True
    else:
        output["abstained"] = bool(output.get("abstained", False))
        output["abstention_reason"] = (
            output.get("abstention_reason") if output["abstained"] else None
        )
    return output, invalid


def enforce_binary_prediction_consistency(
    output: dict[str, Any],
    *,
    agent_key: str,
    threshold: float,
) -> tuple[dict[str, Any], list[str]]:
    """Derive binary predictions from probabilities after validation."""
    warnings: list[str] = []
    if output.get("abstained", False):
        if output.get("binary_prediction") != 0:
            warnings.append(
                f"{agent_key}: binary_prediction corrected from {output.get('binary_prediction')} "
                "to 0 because the specialist abstained"
            )
        output["binary_prediction"] = 0
        return output, warnings

    probability = float(output["mortality_probability"])
    expected = 1 if probability >= threshold else 0
    observed = int(output.get("binary_prediction", expected))
    if observed != expected:
        warnings.append(
            f"{agent_key}: binary_prediction corrected from {observed} to {expected} "
            f"based on mortality_probability {probability:g}"
        )
        output["binary_prediction"] = expected
    return output, warnings


def invalid_specialist_fallback(
    *,
    agent_key: str,
    raw_output: dict[str, Any] | None,
    evidence_lookup: dict[str, Any],
    revision: bool = False,
) -> dict[str, Any]:
    """Create an auditable abstention when a model output remains invalid."""
    fallback = {
        "agent": agent_key,
        "mortality_probability": 0.5,
        "binary_prediction": 0,
        "confidence": 0.0,
        "evidence_ids": _valid_domain_evidence_ids(
            raw_output, agent_key=agent_key, evidence_lookup=evidence_lookup
        ),
        "rationale": "Invalid model output; deterministic abstention fallback used.",
        "evidence_domain": evidence_domain_for_agent(agent_key),
        "evidence_count": 0,
        "missing_data_caution": True,
        "abstained": True,
        "abstention_reason": "invalid_model_output",
    }
    fallback["evidence_count"] = len(fallback["evidence_ids"])
    if revision:
        fallback.update(
            {
                "revision_made": False,
                "revision_summary": "Invalid revision output; deterministic abstention fallback used.",
                "revision_basis": "other",
                "revision_exhausted": True,
            }
        )
    return fallback


def unsupported_claims_detected_in_output(output: dict[str, Any]) -> bool:
    """Detect common unsupported clinical claims in agent or explanation text."""
    text = " ".join(
        [
            str(output.get("rationale", "")),
            str(output.get("revision_summary", "")),
            str(output.get("explanation", "")),
            str(output.get("disagreement_summary", "")),
            " ".join(output.get("uncertainties", [])),
        ]
    )
    return bool(UNSUPPORTED_CLAIM_PATTERN.search(text))


def sanitize_explanation_output(
    output: dict[str, Any],
    *,
    evidence_lookup: dict[str, Any],
) -> dict[str, Any]:
    """Remove invalid explanation evidence IDs and add deterministic audit flags."""
    valid_ids = set(evidence_lookup)
    output["supporting_evidence_ids"] = [
        evidence_id for evidence_id in output.get("supporting_evidence_ids", []) if evidence_id in valid_ids
    ]
    output["counterevidence_ids"] = [
        evidence_id for evidence_id in output.get("counterevidence_ids", []) if evidence_id in valid_ids
    ]
    text = " ".join(
        [
            output.get("explanation", ""),
            output.get("disagreement_summary", ""),
            " ".join(output.get("uncertainties", [])),
        ]
    )
    output["unsupported_claims_detected"] = bool(UNSUPPORTED_CLAIM_PATTERN.search(text))
    output["evidence_validation_passed"] = True
    return output


def specialist_corrective_prompt(agent_key: str, invalid_ids: list[str]) -> str:
    """Create a concise retry instruction for out-of-domain evidence citations."""
    prefixes = ", ".join(allowed_prefixes_for_agent(agent_key))
    invalid = ", ".join(invalid_ids)
    return (
        "\n\nCorrection required: your previous JSON cited evidence IDs outside your assigned "
        f"domain or not present in the supplied record: {invalid}. Return the same JSON schema, "
        f"but cite only evidence IDs starting with: {prefixes}. Do not add unsupported claims."
    )


def unsupported_claim_corrective_prompt() -> str:
    """Prompt appended for one corrective retry after unsupported claims are detected."""
    return (
        "\n\nCorrection required: your previous JSON contained unsupported absence-based or "
        "overconfident clinical claims. Return the same JSON schema. Do not claim that absent "
        "treatments, oral route, missing diagnoses, negative offsets, or isolated tests prove "
        "stability, severity, prognosis, treatment quality, or that a diagnosis is ruled out. "
        "Use cautious evidence-linked language only."
    )


def directional_fields_corrective_prompt() -> str:
    """Prompt appended for one retry when directional fields are null or invalid."""
    return (
        "\n\nCorrection required: your previous JSON had missing or null directional fields. "
        "Return the same JSON schema with numeric mortality_probability between 0 and 1, "
        "binary_prediction as 0 or 1, and confidence between 0 and 1. If the supplied domain "
        "evidence is insufficient for a directional prediction, return mortality_probability "
        "0.5, binary_prediction 0, confidence 0.0, abstained true, and a valid abstention_reason."
    )


def missing_data_prompt_rules() -> str:
    """Shared missing-data and unsupported-claim rules."""
    return """
- Absence from the supplied record is unknown unless the record explicitly represents a confirmed negative observation. Do not infer clinical stability, absence of treatment, absence of disease, or absence of organ failure merely because a field, section, medication, infusion, procedure, diagnosis, or measurement is missing.
- Do not reason that no vasopressor listed means the patient was stable.
- Do not reason that no medication listed means no treatment was required.
- Do not reason that empty history means no comorbidities.
- Do not reason that no critical intervention listed means no critical intervention occurred.
- Do not claim oral medications imply global hemodynamic stability.
- Do not claim oral route means the patient could not be critically ill.
- Do not claim absence of vasopressors supports survival.
- Do not claim absence of infusions indicates no shock.
- Do not claim absence of documented treatment indicates treatment was unnecessary.
- Do not claim missing diagnoses imply no severe disease.
- Do not claim ICU admission alone proves elevated mortality.
- Do not claim negative hospital-to-ICU offset proves greater severity.
- Permitted: "No vasoactive treatment is documented in the supplied medication domain; this is treated as unknown."
- Permitted: "The medication record does not provide direct evidence of vasoactive support."
- Permitted: "The available domain evidence is insufficient to infer global stability."
- Do not use undocumented treatment absence as directional evidence.
- Lower confidence when evidence is sparse instead of treating missingness as reassuring evidence.
- Do not state that a single test rules out a diagnosis unless the supplied evidence explicitly supports that conclusion.
- Do not infer treatment delay, inadequate care, poor prognosis, or treatment quality from medication timing alone.
- Do not infer that absence of a treatment means it was withheld, unnecessary, or evidence of stability.
- Do not infer causal mechanisms not directly supported by the supplied record.
- Distinguish observed fact, reasonable inference, and uncertainty.
- Use cautious language such as "is consistent with", "may indicate", or "does not provide evidence of" where appropriate.
- Do not invent clinical facts, guidelines, diagnoses, or treatment implications.
""".strip()
