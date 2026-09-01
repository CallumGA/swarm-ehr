"""Pydantic schemas used to validate model outputs."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class SpecialistOutput(BaseModel):
    agent: str
    mortality_probability: float = Field(ge=0.0, le=1.0)
    binary_prediction: Literal[0, 1]
    confidence: float = Field(ge=0.0, le=1.0)
    evidence_ids: list[str] = Field(default_factory=list)
    rationale: str
    evidence_domain: str = ""
    evidence_count: int = Field(default=0, ge=0)
    missing_data_caution: bool = False
    abstained: bool = False
    abstention_reason: str | None = None

    @field_validator("rationale")
    @classmethod
    def rationale_is_concise(cls, value: str) -> str:
        value = value.strip()
        if len(value) > 1200:
            raise ValueError("rationale is too long")
        return value


class RevisionOutput(SpecialistOutput):
    revision_made: bool
    revision_summary: str = ""
    revision_basis: Literal[
        "domain_evidence_reassessment",
        "clarified_missingness",
        "cross_agent_report_relevant_to_domain",
        "no_domain_basis_to_change",
        "other",
    ] = "other"
    revision_exhausted: bool = False


class ExplanationOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    supporting_evidence_ids: list[str] = Field(default_factory=list)
    counterevidence_ids: list[str] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)
    explanation: str = ""
    disagreement_summary: str = ""
    unsupported_claims_detected: bool = False
    evidence_validation_passed: bool = False


class Disagreement(BaseModel):
    round: int
    votes: dict[str, int]
    probability_range: float
    probability_std: float
    confidence_range: float
    tied_vote: bool
    high_confidence_conflict: bool
    consensus_sufficient: bool
    selected_agents: list[str] = Field(default_factory=list)


class PatientResult(BaseModel):
    patientunitstayid: int
    architecture: str = "adaptive_swarm"
    model: str
    initial_specialist_outputs: list[dict[str, Any]]
    revision_outputs: list[dict[str, Any]]
    latest_specialist_outputs: list[dict[str, Any]]
    disagreement_history: list[dict[str, Any]]
    aggregation_result: dict[str, Any]
    explanation_output: dict[str, Any]
    termination_reason: str
    max_revision_rounds_reached: bool
    consensus_reached: bool
    audit_warnings: list[str] = Field(default_factory=list)
    model_calls: int
    runtime_seconds: float
    errors: list[str] = Field(default_factory=list)
