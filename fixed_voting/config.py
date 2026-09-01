"""Configuration for the fixed-voting prototype."""

from __future__ import annotations

import os
from dataclasses import dataclass


MODEL_NAME = "qwen3.5:27b-q4_K_M"
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
TEMPERATURE = 0
PREDICTION_THRESHOLD = 0.5
MAX_JSON_RETRIES = 2


@dataclass(frozen=True)
class VotingConfig:
    """Runtime settings for fixed voting."""

    model: str = MODEL_NAME
    ollama_host: str = OLLAMA_HOST
    temperature: float = TEMPERATURE
    prediction_threshold: float = PREDICTION_THRESHOLD
    max_json_retries: int = MAX_JSON_RETRIES
