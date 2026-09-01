"""LangGraph fixed-voting multi-agent workflow."""

from __future__ import annotations

import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, TypedDict

import requests
from langgraph.graph import END, StateGraph
from pydantic import BaseModel, ValidationError

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.aggregation import aggregate_specialist_predictions
from common.validation import (
    directional_fields_corrective_prompt,
    enforce_binary_prediction_consistency,
    invalid_specialist_fallback,
    needs_directional_retry,
    normalize_raw_specialist_output,
    sanitize_agent_output,
    sanitize_explanation_output,
    specialist_corrective_prompt,
    unsupported_claim_corrective_prompt,
    unsupported_claims_detected_in_output,
)
from config import VotingConfig
from prompts import SPECIALISTS, explanation_prompt, specialist_prompt
from schemas import ExplanationOutput, SpecialistOutput


class VotingState(TypedDict, total=False):
    patient: dict[str, Any]
    evidence_patient: dict[str, Any]
    evidence_lookup: dict[str, Any]
    specialist_outputs: list[dict[str, Any]]
    aggregation_result: dict[str, Any]
    disagreement: dict[str, Any]
    explanation_output: dict[str, Any]
    model_calls: int
    errors: list[str]
    audit_warnings: list[str]
    config: VotingConfig


def _ollama_json(
    prompt: str,
    schema: type[BaseModel],
    config: VotingConfig,
) -> tuple[dict[str, Any] | None, int, str | None]:
    """Call Ollama and validate structured JSON."""
    url = f"{config.ollama_host.rstrip('/')}/api/generate"
    schema_json = schema.model_json_schema()
    calls = 0

    for attempt in range(config.max_json_retries + 1):
        calls += 1
        payload = {
            "model": config.model,
            "prompt": prompt,
            "stream": False,
            "think": False,
            "format": "json",
            "options": {"temperature": config.temperature},
        }
        try:
            response = requests.post(url, json=payload, timeout=300)
            response.raise_for_status()
            text = response.json().get("response", "")
            data = json.loads(text)
            parsed = schema.model_validate(data)
            return parsed.model_dump(), calls, None
        except (requests.RequestException, json.JSONDecodeError, ValidationError, KeyError) as exc:
            if attempt >= config.max_json_retries:
                return None, calls, f"{schema.__name__} invalid after retries: {exc}"

    return None, calls, "unreachable Ollama validation failure"


def _ollama_raw_json(prompt: str, config: VotingConfig) -> tuple[dict[str, Any] | None, int, str | None]:
    """Call Ollama and parse raw JSON without strict schema validation."""
    url = f"{config.ollama_host.rstrip('/')}/api/generate"
    calls = 0

    for attempt in range(config.max_json_retries + 1):
        calls += 1
        payload = {
            "model": config.model,
            "prompt": prompt,
            "stream": False,
            "think": False,
            "format": "json",
            "options": {"temperature": config.temperature},
        }
        try:
            response = requests.post(url, json=payload, timeout=300)
            response.raise_for_status()
            text = response.json().get("response", "")
            return json.loads(text), calls, None
        except (requests.RequestException, json.JSONDecodeError, KeyError) as exc:
            if attempt >= config.max_json_retries:
                return None, calls, f"raw JSON invalid after retries: {exc}"

    return None, calls, "unreachable Ollama raw JSON failure"


def _with_evidence(section_name: str, value: Any, prefix: str) -> tuple[Any, dict[str, Any]]:
    """Attach deterministic evidence IDs identical to adaptive_swarm."""
    lookup: dict[str, Any] = {}

    if isinstance(value, list):
        enriched = []
        for index, item in enumerate(value, start=1):
            evidence_id = f"{prefix}-{index:02d}"
            enriched_item = {"evidence_id": evidence_id, **item} if isinstance(item, dict) else {
                "evidence_id": evidence_id,
                "value": item,
            }
            enriched.append(enriched_item)
            lookup[evidence_id] = {"section": section_name, "value": item}
        return enriched, lookup

    if isinstance(value, dict):
        enriched = {}
        for index, (key, item) in enumerate(value.items(), start=1):
            if section_name == "laboratory":
                safe_key = str(key).upper().replace(" ", "_").replace("-", "_")
                evidence_id = f"LAB-{safe_key}"
            else:
                evidence_id = f"{prefix}-{index:02d}"
            enriched[key] = {"evidence_id": evidence_id, "value": item}
            lookup[evidence_id] = {"section": section_name, "name": key, "value": item}
        return enriched, lookup

    evidence_id = f"{prefix}-01"
    return {"evidence_id": evidence_id, "value": value}, {
        evidence_id: {"section": section_name, "value": value}
    }


def prepare_evidence(patient: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Assign deterministic evidence IDs to model-visible clinical items."""
    prefixes = {
        "demographics": "DEM",
        "admission": "ADM",
        "history": "HIS",
        "diagnoses": "DX",
        "laboratory": "LAB",
        "medications": "MED",
        "infusions": "INF",
        "treatments": "TRT",
    }
    evidence_patient = {
        "patientunitstayid": patient.get("patientunitstayid"),
        "patienthealthsystemstayid": patient.get("patienthealthsystemstayid"),
    }
    evidence_lookup: dict[str, Any] = {}
    for section, prefix in prefixes.items():
        default = {} if section in {"demographics", "admission", "laboratory"} else []
        enriched, lookup = _with_evidence(section, patient.get(section, default), prefix)
        evidence_patient[section] = enriched
        evidence_lookup.update(lookup)
    return evidence_patient, evidence_lookup


def _specialist_section(evidence_patient: dict[str, Any], agent_key: str) -> dict[str, Any]:
    sections = SPECIALISTS[agent_key]["sections"]
    return {
        section: evidence_patient.get(
            section,
            {} if section in {"demographics", "admission", "laboratory"} else [],
        )
        for section in sections
    }


def _calculate_disagreement(outputs: list[dict[str, Any]]) -> dict[str, Any]:
    active = [output for output in outputs if not output.get("abstained", False)]
    votes = {output["agent"]: int(output["binary_prediction"]) for output in active}
    probabilities = [float(output["mortality_probability"]) for output in active]
    confidences = [float(output["confidence"]) for output in active]
    mean_probability = sum(probabilities) / len(probabilities) if probabilities else 0.0
    probability_std = math.sqrt(
        sum((prob - mean_probability) ** 2 for prob in probabilities) / len(probabilities)
    ) if probabilities else 0.0
    mortality_votes = sum(votes.values())
    survival_votes = len(votes) - mortality_votes
    return {
        "votes": votes,
        "probability_range": round(max(probabilities) - min(probabilities), 4) if probabilities else 0.0,
        "probability_std": round(probability_std, 4),
        "confidence_range": round(max(confidences) - min(confidences), 4) if confidences else 0.0,
        "tied_vote": mortality_votes == survival_votes,
    }


def _cited_evidence(outputs: list[dict[str, Any]], evidence_lookup: dict[str, Any]) -> dict[str, Any]:
    ids = sorted({eid for output in outputs for eid in output.get("evidence_ids", [])})
    return {eid: evidence_lookup[eid] for eid in ids if eid in evidence_lookup}


def _fallback_explanation(error: str) -> dict[str, Any]:
    return {
        "supporting_evidence_ids": [],
        "counterevidence_ids": [],
        "uncertainties": ["Explanation generation failed after retries."],
        "explanation": "Deterministic prediction preserved; explanation unavailable.",
        "disagreement_summary": error,
        "unsupported_claims_detected": False,
        "evidence_validation_passed": True,
    }


def _validate_specialist_raw(
    raw_output: dict[str, Any] | None,
    *,
    agent_key: str,
    evidence_lookup: dict[str, Any],
) -> tuple[dict[str, Any] | None, list[str]]:
    normalized, warnings = normalize_raw_specialist_output(
        raw_output, agent_key=agent_key, evidence_lookup=evidence_lookup
    )
    if normalized is None:
        return None, warnings
    try:
        parsed = SpecialistOutput.model_validate(normalized).model_dump()
        parsed["agent"] = agent_key
        return parsed, warnings
    except ValidationError as exc:
        return None, [*warnings, f"{agent_key}: SpecialistOutput validation failed: {exc}"]


def _parse_specialist_output(
    *,
    agent_key: str,
    prompt: str,
    config: VotingConfig,
    evidence_lookup: dict[str, Any],
) -> tuple[dict[str, Any], int, list[str]]:
    raw_output, calls, raw_error = _ollama_raw_json(prompt, config)
    output, validation_errors = _validate_specialist_raw(
        raw_output, agent_key=agent_key, evidence_lookup=evidence_lookup
    )
    if output is not None and not validation_errors:
        return output, calls, []

    if raw_error:
        validation_errors.append(f"{agent_key}: {raw_error}")

    if needs_directional_retry(raw_output, agent_key=agent_key, evidence_lookup=evidence_lookup):
        retry_raw, retry_calls, retry_error = _ollama_raw_json(
            prompt + directional_fields_corrective_prompt(), config
        )
        calls += retry_calls
        retry_output, retry_validation_errors = _validate_specialist_raw(
            retry_raw, agent_key=agent_key, evidence_lookup=evidence_lookup
        )
        if retry_output is not None and not retry_validation_errors:
            return retry_output, calls, validation_errors
        validation_errors.extend(retry_validation_errors)
        if retry_error:
            validation_errors.append(f"{agent_key}: corrective retry failed: {retry_error}")

    fallback = invalid_specialist_fallback(
        agent_key=agent_key,
        raw_output=raw_output,
        evidence_lookup=evidence_lookup,
    )
    validation_errors.append(f"{agent_key}: invalid_model_output fallback used")
    return fallback, calls, validation_errors


def _call_specialist_with_validation(
    *,
    agent_key: str,
    prompt: str,
    config: VotingConfig,
    evidence_lookup: dict[str, Any],
) -> tuple[dict[str, Any] | None, int, list[str]]:
    """Call one specialist and enforce evidence-domain boundaries."""
    errors: list[str] = []
    output, calls, errors = _parse_specialist_output(
        agent_key=agent_key,
        prompt=prompt,
        config=config,
        evidence_lookup=evidence_lookup,
    )

    output["agent"] = agent_key
    if unsupported_claims_detected_in_output(output):
        retry_output, retry_calls, retry_errors = _parse_specialist_output(
            agent_key=agent_key,
            prompt=prompt + unsupported_claim_corrective_prompt(),
            config=config,
            evidence_lookup=evidence_lookup,
        )
        calls += retry_calls
        if retry_output is not None:
            output = retry_output
            output["agent"] = agent_key
            errors.extend(retry_errors)
        else:
            errors.append(f"{agent_key}: unsupported claims detected; corrective retry failed")

    sanitized, invalid = sanitize_agent_output(output, agent_key=agent_key, evidence_lookup=evidence_lookup)
    if unsupported_claims_detected_in_output(sanitized):
        errors.append(f"{agent_key}: unsupported claims detected in specialist output")
    if not invalid:
        sanitized, consistency_warnings = enforce_binary_prediction_consistency(
            sanitized, agent_key=agent_key, threshold=config.prediction_threshold
        )
        return sanitized, calls, errors + consistency_warnings

    retry_prompt = prompt + specialist_corrective_prompt(agent_key, invalid)
    retry_output, retry_calls, retry_errors = _parse_specialist_output(
        agent_key=agent_key,
        prompt=retry_prompt,
        config=config,
        evidence_lookup=evidence_lookup,
    )
    calls += retry_calls
    if retry_output is None:
        errors.append(
            f"{agent_key}: out-of-domain evidence IDs removed after failed corrective retry: {invalid}"
        )
        sanitized, consistency_warnings = enforce_binary_prediction_consistency(
            sanitized, agent_key=agent_key, threshold=config.prediction_threshold
        )
        errors.extend(consistency_warnings)
        return sanitized, calls, errors

    errors.extend(retry_errors)
    retry_output["agent"] = agent_key
    retry_sanitized, retry_invalid = sanitize_agent_output(
        retry_output, agent_key=agent_key, evidence_lookup=evidence_lookup
    )
    if retry_invalid:
        errors.append(f"{agent_key}: out-of-domain evidence IDs removed: {retry_invalid}")
    retry_sanitized, consistency_warnings = enforce_binary_prediction_consistency(
        retry_sanitized, agent_key=agent_key, threshold=config.prediction_threshold
    )
    return retry_sanitized, calls, errors + consistency_warnings


def prepare_node(state: VotingState) -> VotingState:
    evidence_patient, evidence_lookup = prepare_evidence(state["patient"])
    return {
        **state,
        "evidence_patient": evidence_patient,
        "evidence_lookup": evidence_lookup,
        "specialist_outputs": [],
        "model_calls": 0,
        "errors": [],
        "audit_warnings": [],
    }


def specialists_node(state: VotingState) -> VotingState:
    config = state["config"]
    outputs: list[dict[str, Any]] = []
    errors = list(state.get("errors", []))
    audit_warnings = list(state.get("audit_warnings", []))
    model_calls = state.get("model_calls", 0)

    def run_one(agent_key: str) -> tuple[str, dict[str, Any] | None, int, str | None]:
        section = _specialist_section(state["evidence_patient"], agent_key)
        prompt = specialist_prompt(agent_key, section)
        output, calls, validation_errors = _call_specialist_with_validation(
            agent_key=agent_key,
            prompt=prompt,
            config=config,
            evidence_lookup=state["evidence_lookup"],
        )
        return agent_key, output, calls, "; ".join(validation_errors) if validation_errors else None

    with ThreadPoolExecutor(max_workers=len(SPECIALISTS)) as pool:
        futures = [pool.submit(run_one, agent_key) for agent_key in SPECIALISTS]
        for future in as_completed(futures):
            agent_key, output, calls, error = future.result()
            model_calls += calls
            if error:
                audit_warnings.append(f"{agent_key}: {error}")
            if output:
                outputs.append(output)

    return {
        **state,
        "specialist_outputs": sorted(outputs, key=lambda item: item["agent"]),
        "model_calls": model_calls,
        "errors": errors,
        "audit_warnings": audit_warnings,
    }


def aggregation_node(state: VotingState) -> VotingState:
    outputs = state["specialist_outputs"]
    aggregation_result = aggregate_specialist_predictions(
        outputs,
        threshold=state["config"].prediction_threshold,
    )
    return {
        **state,
        "aggregation_result": aggregation_result,
        "disagreement": _calculate_disagreement(outputs),
    }


def explanation_node(state: VotingState) -> VotingState:
    config = state["config"]
    cited = _cited_evidence(state["specialist_outputs"], state["evidence_lookup"])
    prompt = explanation_prompt(
        int(state["patient"]["patientunitstayid"]),
        state["specialist_outputs"],
        state["aggregation_result"],
        cited,
        state["disagreement"],
    )
    output, calls, error = _ollama_json(prompt, ExplanationOutput, config)
    errors = list(state.get("errors", []))
    audit_warnings = list(state.get("audit_warnings", []))
    if error:
        errors.append(f"generate_explanation: {error}")
        output = _fallback_explanation(error)
    else:
        output = sanitize_explanation_output(output, evidence_lookup=state["evidence_lookup"])
        if output.get("unsupported_claims_detected"):
            retry_output, retry_calls, retry_error = _ollama_json(
                prompt + unsupported_claim_corrective_prompt(), ExplanationOutput, config
            )
            calls += retry_calls
            if retry_error is None and retry_output is not None:
                output = sanitize_explanation_output(
                    retry_output, evidence_lookup=state["evidence_lookup"]
                )
            if output.get("unsupported_claims_detected"):
                audit_warnings.append("generate_explanation: unsupported claims detected")
    return {
        **state,
        "explanation_output": output,
        "model_calls": state.get("model_calls", 0) + calls,
        "errors": errors,
        "audit_warnings": audit_warnings,
    }


def build_graph():
    graph = StateGraph(VotingState)
    graph.add_node("prepare_evidence", prepare_node)
    graph.add_node("run_specialists", specialists_node)
    graph.add_node("calculate_fixed_vote", aggregation_node)
    graph.add_node("generate_explanation", explanation_node)

    graph.set_entry_point("prepare_evidence")
    graph.add_edge("prepare_evidence", "run_specialists")
    graph.add_edge("run_specialists", "calculate_fixed_vote")
    graph.add_edge("calculate_fixed_vote", "generate_explanation")
    graph.add_edge("generate_explanation", END)
    return graph.compile()


def run_patient(patient: dict[str, Any], config: VotingConfig) -> dict[str, Any]:
    start = time.time()
    graph = build_graph()
    state = graph.invoke({"patient": patient, "config": config})
    aggregation_result = state.get("aggregation_result", {})
    inference_error = not state.get("specialist_outputs")
    consensus_reached = bool(aggregation_result) and not aggregation_result.get("tie", False)
    audit_warnings = list(state.get("audit_warnings", []))
    if aggregation_result.get("decision_rule") == "all_agents_abstained_neutral_fallback":
        audit_warnings.append("All specialists abstained; neutral fallback used.")
    return {
        "patientunitstayid": int(patient["patientunitstayid"]),
        "architecture": "fixed_voting",
        "model": config.model,
        "specialist_outputs": state.get("specialist_outputs", []),
        "aggregation_result": state.get("aggregation_result", {}),
        "explanation_output": state.get("explanation_output", {}),
        "termination_reason": "inference_error" if inference_error else "fixed_voting_complete",
        "max_revision_rounds_reached": False,
        "consensus_reached": False if inference_error else consensus_reached,
        "audit_warnings": audit_warnings,
        "model_calls": state.get("model_calls", 0),
        "runtime_seconds": round(time.time() - start, 3),
        "errors": state.get("errors", []),
    }
