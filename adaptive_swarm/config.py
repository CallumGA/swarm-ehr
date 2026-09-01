"""Configuration for the adaptive swarm prototype."""

from __future__ import annotations

import os
from dataclasses import dataclass


MODEL_NAME = "qwen3.5:27b-q4_K_M"
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
TEMPERATURE = 0
PREDICTION_THRESHOLD = 0.5

PROBABILITY_RANGE_THRESHOLD = 0.25
PROBABILITY_STD_THRESHOLD = 0.12
HIGH_CONFIDENCE_THRESHOLD = 0.75
MAX_REVISION_ROUNDS = 2
MAX_JSON_RETRIES = 2


@dataclass(frozen=True)
class SwarmConfig:
    """Runtime thresholds for adaptive revision."""

    model: str = MODEL_NAME
    ollama_host: str = OLLAMA_HOST
    temperature: float = TEMPERATURE
    prediction_threshold: float = PREDICTION_THRESHOLD
    probability_range_threshold: float = PROBABILITY_RANGE_THRESHOLD
    probability_std_threshold: float = PROBABILITY_STD_THRESHOLD
    high_confidence_threshold: float = HIGH_CONFIDENCE_THRESHOLD
    max_revision_rounds: int = MAX_REVISION_ROUNDS
    max_json_retries: int = MAX_JSON_RETRIES
