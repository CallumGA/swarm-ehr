# Adaptive Swarm ICU Mortality Prototype

Simple research prototype for first-24-hour ICU mortality prediction using:

- Python
- LangGraph
- Ollama
- Pydantic
- `qwen3.5:27b-q4_K_M`

The input is a compact patient-level JSONL file. The true mortality label must not be present in the model input.

## Files

```text
adaptive_swarm/
├── requirements.txt
├── config.py
├── schemas.py
├── prompts.py
├── graph.py
├── run_experiment.py
└── README.md
```

## Workflow

```text
Patient JSON
  -> prepare evidence identifiers
  -> run four specialist agents in parallel
  -> measure disagreement in Python
  -> if needed, rerun selected conflicting specialists
  -> repeat for at most two revision rounds
  -> aggregate latest specialist assessments
  -> generate explanation
```

The deterministic aggregation step makes the prediction. The explanation call does not make
or modify the prediction.

For current consolidated experimental results and interpretation, see
[`../evaluation/analysis.md`](../evaluation/analysis.md).

## RunPod Setup

```bash
cd /workspace/swarm-ehr/adaptive_swarm
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
ollama pull qwen3.5:27b-q4_K_M
```

If Ollama is running somewhere other than `http://127.0.0.1:11434`, set:

```bash
export OLLAMA_HOST=http://127.0.0.1:11434
```

## Two-Patient Test

```bash
python run_experiment.py \
  --input /workspace/data/patients_compact.jsonl \
  --output /workspace/results/test_results.jsonl \
  --limit 2
```

## Full Experiment

```bash
python run_experiment.py \
  --input /workspace/data/patients_compact.jsonl \
  --output /workspace/results/adaptive_swarm_results.jsonl \
  --resume
```

The output file is flushed after every patient, so interrupted jobs can resume.
