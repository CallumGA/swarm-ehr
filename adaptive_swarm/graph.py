"""LangGraph adaptive swarm workflow."""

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
    allowed_prefixes_for_agent,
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
from config import SwarmConfig
from prompts import SPECIALISTS, explanation_prompt, revision_prompt, specialist_prompt
from schemas import Disagreement, ExplanationOutput, RevisionOutput, SpecialistOutput


class SwarmState(TypedDict, total=False):
    patient: dict[str, Any]
    evidence_patient: dict[str, Any]
    evidence_lookup: dict[str, Any]
    initial_outputs: list[dict[str, Any]]
    revision_outputs: list[dict[str, Any]]
    latest_outputs: dict[str, dict[str, Any]]
    latest_specialist_outputs: list[dict[str, Any]]
    disagreement_history: list[dict[str, Any]]
    selected_agents: list[str]
    revision_exhausted_agents: list[str]
    revision_round: int
    aggregation_result: dict[str, Any]
    explanation_output: dict[str, Any]
    model_calls: int
    errors: list[str]
    audit_warnings: list[str]
    config: SwarmConfig


def _ollama_json(
    prompt: str,
    schema: type[BaseModel],
    config: SwarmConfig,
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


def _ollama_raw_json(prompt: str, config: SwarmConfig) -> tuple[dict[str, Any] | None, int, str | None]:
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
    """Attach deterministic evidence IDs to a compact patient section."""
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


def _latest_outputs(outputs: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    for output in outputs:
        latest[output["agent"]] = output
    return latest


def _calculate_disagreement(
    latest_outputs: dict[str, dict[str, Any]],
    round_number: int,
    config: SwarmConfig,
) -> Disagreement:
    active_outputs = {
        agent: output
        for agent, output in latest_outputs.items()
        if not output.get("abstained", False)
    }
    votes = {agent: int(output["binary_prediction"]) for agent, output in active_outputs.items()}
    probabilities = [float(output["mortality_probability"]) for output in active_outputs.values()]
    confidences = [float(output["confidence"]) for output in active_outputs.values()]
    positive = sum(votes.values())
    negative = len(votes) - positive
    probability_range = max(probabilities) - min(probabilities) if probabilities else 0.0
    mean_probability = sum(probabilities) / len(probabilities) if probabilities else 0.0
    probability_std = math.sqrt(
        sum((prob - mean_probability) ** 2 for prob in probabilities) / len(probabilities)
    ) if probabilities else 0.0
    confidence_range = max(confidences) - min(confidences) if confidences else 0.0
    tied_vote = positive == negative

    high_confidence = [
        output for output in active_outputs.values()
        if float(output["confidence"]) >= config.high_confidence_threshold
    ]
    high_confidence_labels = {int(output["binary_prediction"]) for output in high_confidence}
    high_confidence_conflict = len(high_confidence_labels) > 1

    selected = []
    if (
        tied_vote
        or probability_range > config.probability_range_threshold
        or probability_std > config.probability_std_threshold
        or high_confidence_conflict
    ):
        mean_vote = 1 if positive >= negative else 0
        for agent, output in active_outputs.items():
            probability = float(output["mortality_probability"])
            label = int(output["binary_prediction"])
            confidence = float(output["confidence"])
            far_from_mean = abs(probability - mean_probability) > config.probability_std_threshold
            high_conflicting = confidence >= config.high_confidence_threshold and label != mean_vote
            if tied_vote or far_from_mean or high_conflicting:
                selected.append(agent)

    return Disagreement(
        round=round_number,
        votes=votes,
        probability_range=round(probability_range, 4),
        probability_std=round(probability_std, 4),
        confidence_range=round(confidence_range, 4),
        tied_vote=tied_vote,
        high_confidence_conflict=high_confidence_conflict,
        consensus_sufficient=not selected,
        selected_agents=sorted(selected),
    )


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


def _domain_evidence(agent_key: str, evidence_lookup: dict[str, Any]) -> dict[str, Any]:
    prefixes = allowed_prefixes_for_agent(agent_key)
    return {
        evidence_id: value
        for evidence_id, value in evidence_lookup.items()
        if evidence_id.startswith(prefixes)
    }


def _revision_materially_changed(
    revised: dict[str, Any],
    previous: dict[str, Any],
    *,
    tolerance: float = 0.001,
) -> bool:
    """Return whether a revision changed prediction-relevant structured fields."""
    if revised.get("binary_prediction") != previous.get("binary_prediction"):
        return True
    if bool(revised.get("abstained", False)) != bool(previous.get("abstained", False)):
        return True
    if set(revised.get("evidence_ids", [])) != set(previous.get("evidence_ids", [])):
        return True
    if abs(float(revised.get("mortality_probability", 0.5)) - float(previous.get("mortality_probability", 0.5))) > tolerance:
        return True
    if abs(float(revised.get("confidence", 0.0)) - float(previous.get("confidence", 0.0))) > tolerance:
        return True
    return False


def _apply_revision_no_change_policy(revised: dict[str, Any], previous: dict[str, Any]) -> dict[str, Any]:
    """Set revision_made and revision_exhausted deterministically after revision validation."""
    material_change = _revision_materially_changed(revised, previous)
    basis = revised.get("revision_basis")

    if not material_change:
        revised["revision_made"] = False
        if basis in {None, "", "other"}:
            revised["revision_basis"] = "no_domain_basis_to_change"
        revised["revision_exhausted"] = True
        return revised

    revised["revision_made"] = True
    revised["revision_exhausted"] = False
    return revised


def _validate_agent_raw(
    raw_output: dict[str, Any] | None,
    *,
    agent_key: str,
    schema: type[BaseModel],
    evidence_lookup: dict[str, Any],
) -> tuple[dict[str, Any] | None, list[str]]:
    normalized, warnings = normalize_raw_specialist_output(
        raw_output, agent_key=agent_key, evidence_lookup=evidence_lookup
    )
    if normalized is None:
        return None, warnings
    if schema.__name__ == "RevisionOutput":
        normalized.setdefault("revision_made", False)
        normalized.setdefault("revision_summary", "No valid revision was supplied.")
        normalized.setdefault("revision_basis", "other")
        normalized.setdefault("revision_exhausted", bool(normalized.get("abstained", False)))
    try:
        parsed = schema.model_validate(normalized).model_dump()
        parsed["agent"] = agent_key
        return parsed, warnings
    except ValidationError as exc:
        return None, [*warnings, f"{agent_key}: {schema.__name__} validation failed: {exc}"]


def _parse_agent_output(
    *,
    agent_key: str,
    prompt: str,
    schema: type[BaseModel],
    config: SwarmConfig,
    evidence_lookup: dict[str, Any],
) -> tuple[dict[str, Any], int, list[str]]:
    raw_output, calls, raw_error = _ollama_raw_json(prompt, config)
    output, validation_errors = _validate_agent_raw(
        raw_output, agent_key=agent_key, schema=schema, evidence_lookup=evidence_lookup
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
        retry_output, retry_validation_errors = _validate_agent_raw(
            retry_raw, agent_key=agent_key, schema=schema, evidence_lookup=evidence_lookup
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
        revision=schema.__name__ == "RevisionOutput",
    )
    validation_errors.append(f"{agent_key}: invalid_model_output fallback used")
    return fallback, calls, validation_errors


def _call_agent_with_validation(
    *,
    agent_key: str,
    prompt: str,
    schema: type[BaseModel],
    config: SwarmConfig,
    evidence_lookup: dict[str, Any],
) -> tuple[dict[str, Any] | None, int, list[str]]:
    """Call a specialist or revision agent and enforce evidence-domain boundaries."""
    output, calls, errors = _parse_agent_output(
        agent_key=agent_key,
        prompt=prompt,
        schema=schema,
        config=config,
        evidence_lookup=evidence_lookup,
    )

    output["agent"] = agent_key
    if unsupported_claims_detected_in_output(output):
        retry_output, retry_calls, retry_errors = _parse_agent_output(
            agent_key=agent_key,
            prompt=prompt + unsupported_claim_corrective_prompt(),
            schema=schema,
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
        errors.append(f"{agent_key}: unsupported claims detected in agent output")
    if not invalid:
        sanitized, consistency_warnings = enforce_binary_prediction_consistency(
            sanitized, agent_key=agent_key, threshold=config.prediction_threshold
        )
        return sanitized, calls, errors + consistency_warnings

    retry_prompt = prompt + specialist_corrective_prompt(agent_key, invalid)
    retry_output, retry_calls, retry_errors = _parse_agent_output(
        agent_key=agent_key,
        prompt=retry_prompt,
        schema=schema,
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


def prepare_node(state: SwarmState) -> SwarmState:
    evidence_patient, evidence_lookup = prepare_evidence(state["patient"])
    return {
        **state,
        "evidence_patient": evidence_patient,
        "evidence_lookup": evidence_lookup,
        "initial_outputs": [],
        "revision_outputs": [],
        "latest_outputs": {},
        "latest_specialist_outputs": [],
        "disagreement_history": [],
        "selected_agents": [],
        "revision_exhausted_agents": [],
        "revision_round": 0,
        "model_calls": 0,
        "errors": [],
        "audit_warnings": [],
    }


def specialists_node(state: SwarmState) -> SwarmState:
    config = state["config"]
    outputs: list[dict[str, Any]] = []
    errors = list(state.get("errors", []))
    audit_warnings = list(state.get("audit_warnings", []))
    model_calls = state.get("model_calls", 0)

    def run_one(agent_key: str) -> tuple[str, dict[str, Any] | None, int, str | None]:
        section = _specialist_section(state["evidence_patient"], agent_key)
        prompt = specialist_prompt(agent_key, section)
        output, calls, validation_errors = _call_agent_with_validation(
            agent_key=agent_key,
            prompt=prompt,
            schema=SpecialistOutput,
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

    latest = _latest_outputs(outputs)
    return {
        **state,
        "initial_outputs": sorted(outputs, key=lambda item: item["agent"]),
        "latest_outputs": latest,
        "model_calls": model_calls,
        "errors": errors,
        "audit_warnings": audit_warnings,
    }


def disagreement_node(state: SwarmState) -> SwarmState:
    disagreement = _calculate_disagreement(
        state["latest_outputs"],
        state["revision_round"],
        state["config"],
    )
    exhausted = set(state.get("revision_exhausted_agents", []))
    selected_agents = [
        agent for agent in disagreement.selected_agents
        if agent not in exhausted and not state["latest_outputs"].get(agent, {}).get("abstained", False)
    ]
    disagreement_dict = disagreement.model_dump()
    disagreement_dict["selected_agents"] = selected_agents
    if not selected_agents and disagreement.selected_agents:
        disagreement_dict["consensus_sufficient"] = False
        disagreement_dict["selection_exhausted"] = True
    return {
        **state,
        "disagreement_history": [*state.get("disagreement_history", []), disagreement_dict],
        "selected_agents": selected_agents,
    }


def route_after_disagreement(state: SwarmState) -> str:
    latest = state["disagreement_history"][-1]
    if latest["consensus_sufficient"]:
        return "aggregate"
    if state["revision_round"] >= state["config"].max_revision_rounds:
        return "aggregate"
    if not state.get("selected_agents"):
        return "aggregate"
    return "revise"


def revision_node(state: SwarmState) -> SwarmState:
    config = state["config"]
    revision_round = state["revision_round"] + 1
    revision_outputs = list(state.get("revision_outputs", []))
    latest_outputs = dict(state["latest_outputs"])
    errors = list(state.get("errors", []))
    audit_warnings = list(state.get("audit_warnings", []))
    model_calls = state.get("model_calls", 0)
    selected_agents = state.get("selected_agents", [])
    revision_exhausted_agents = set(state.get("revision_exhausted_agents", []))

    def run_one(agent_key: str) -> tuple[str, dict[str, Any] | None, int, str | None]:
        section = _specialist_section(state["evidence_patient"], agent_key)
        previous = latest_outputs[agent_key]
        others = [output for agent, output in latest_outputs.items() if agent != agent_key]
        conflicting = {
            "own_domain_evidence": _domain_evidence(agent_key, state["evidence_lookup"]),
            "other_agent_reports": [
                {
                    "agent": output.get("agent"),
                    "mortality_probability": output.get("mortality_probability"),
                    "binary_prediction": output.get("binary_prediction"),
                    "confidence": output.get("confidence"),
                    "rationale": output.get("rationale"),
                    "evidence_count": output.get("evidence_count", len(output.get("evidence_ids", []))),
                }
                for output in others
            ],
        }
        prompt = revision_prompt(agent_key, section, previous, others, conflicting)
        output, calls, validation_errors = _call_agent_with_validation(
            agent_key=agent_key,
            prompt=prompt,
            schema=RevisionOutput,
            config=config,
            evidence_lookup=state["evidence_lookup"],
        )
        if output:
            output["revision_round"] = revision_round
        return agent_key, output, calls, "; ".join(validation_errors) if validation_errors else None

    with ThreadPoolExecutor(max_workers=max(1, len(selected_agents))) as pool:
        futures = [pool.submit(run_one, agent_key) for agent_key in selected_agents]
        for future in as_completed(futures):
            agent_key, output, calls, error = future.result()
            model_calls += calls
            if error:
                audit_warnings.append(f"{agent_key} revision: {error}")
            if output:
                previous = latest_outputs[agent_key]
                output = _apply_revision_no_change_policy(output, previous)
                if output.get("revision_exhausted"):
                    revision_exhausted_agents.add(agent_key)
                latest_outputs[agent_key] = output
                revision_outputs.append(output)

    return {
        **state,
        "revision_round": revision_round,
        "revision_outputs": sorted(
            revision_outputs,
            key=lambda item: (item.get("revision_round", 0), item["agent"]),
        ),
        "latest_outputs": latest_outputs,
        "revision_exhausted_agents": sorted(revision_exhausted_agents),
        "model_calls": model_calls,
        "errors": errors,
        "audit_warnings": audit_warnings,
    }


def aggregation_node(state: SwarmState) -> SwarmState:
    latest = sorted(state["latest_outputs"].values(), key=lambda item: item["agent"])
    aggregation_result = aggregate_specialist_predictions(
        latest,
        threshold=state["config"].prediction_threshold,
    )
    return {
        **state,
        "latest_specialist_outputs": latest,
        "aggregation_result": aggregation_result,
    }


def explanation_node(state: SwarmState) -> SwarmState:
    config = state["config"]
    latest_outputs = state["latest_specialist_outputs"]
    cited = _cited_evidence(latest_outputs, state["evidence_lookup"])
    latest_disagreement = state["disagreement_history"][-1] if state.get("disagreement_history") else {}
    prompt = explanation_prompt(
        int(state["patient"]["patientunitstayid"]),
        latest_outputs,
        state["aggregation_result"],
        cited,
        latest_disagreement,
        state.get("revision_outputs", []),
        state["revision_round"],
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
    graph = StateGraph(SwarmState)
    graph.add_node("prepare_evidence", prepare_node)
    graph.add_node("run_specialists", specialists_node)
    graph.add_node("measure_disagreement", disagreement_node)
    graph.add_node("revision_round", revision_node)
    graph.add_node("aggregate_latest_assessments", aggregation_node)
    graph.add_node("generate_explanation", explanation_node)

    graph.set_entry_point("prepare_evidence")
    graph.add_edge("prepare_evidence", "run_specialists")
    graph.add_edge("run_specialists", "measure_disagreement")
    graph.add_conditional_edges(
        "measure_disagreement",
        route_after_disagreement,
        {"revise": "revision_round", "aggregate": "aggregate_latest_assessments"},
    )
    graph.add_edge("revision_round", "measure_disagreement")
    graph.add_edge("aggregate_latest_assessments", "generate_explanation")
    graph.add_edge("generate_explanation", END)
    return graph.compile()


def run_patient(patient: dict[str, Any], config: SwarmConfig) -> dict[str, Any]:
    start = time.time()
    graph = build_graph()
    state = graph.invoke({"patient": patient, "config": config})
    final_disagreement = state.get("disagreement_history", [{}])[-1]
    inference_error = not state.get("initial_outputs")
    aggregation_result = state.get("aggregation_result", {})
    active_agent_count = int(aggregation_result.get("active_agent_count", 0) or 0)
    insufficient_active_agents = not inference_error and active_agent_count < 2
    consensus_reached = (
        bool(final_disagreement.get("consensus_sufficient"))
        and not inference_error
        and not insufficient_active_agents
    )
    revision_exhausted = (
        bool(final_disagreement.get("selection_exhausted"))
        and not consensus_reached
        and not inference_error
        and not insufficient_active_agents
    )
    max_revision_rounds_reached = (
        not consensus_reached
        and not revision_exhausted
        and state.get("revision_round", 0) >= config.max_revision_rounds
        and not inference_error
    )
    if inference_error:
        termination_reason = "inference_error"
    elif insufficient_active_agents:
        termination_reason = "insufficient_active_agents"
    elif revision_exhausted:
        termination_reason = "revision_exhausted"
    elif max_revision_rounds_reached:
        termination_reason = "max_revision_rounds_reached"
    elif consensus_reached and state.get("revision_round", 0) == 0:
        termination_reason = "initial_consensus"
    elif consensus_reached:
        termination_reason = "consensus_after_revision"
    else:
        termination_reason = "inference_error"
    audit_warnings = list(state.get("audit_warnings", []))
    if aggregation_result.get("decision_rule") == "all_agents_abstained_neutral_fallback":
        audit_warnings.append("All specialists abstained; neutral fallback used.")
    return {
        "patientunitstayid": int(patient["patientunitstayid"]),
        "architecture": "adaptive_swarm",
        "model": config.model,
        "initial_specialist_outputs": state.get("initial_outputs", []),
        "revision_outputs": state.get("revision_outputs", []),
        "latest_specialist_outputs": state.get("latest_specialist_outputs", []),
        "disagreement_history": state.get("disagreement_history", []),
        "aggregation_result": state.get("aggregation_result", {}),
        "explanation_output": state.get("explanation_output", {}),
        "termination_reason": termination_reason,
        "max_revision_rounds_reached": max_revision_rounds_reached,
        "consensus_reached": consensus_reached,
        "audit_warnings": audit_warnings,
        "model_calls": state.get("model_calls", 0),
        "runtime_seconds": round(time.time() - start, 3),
        "errors": state.get("errors", []),
    }
