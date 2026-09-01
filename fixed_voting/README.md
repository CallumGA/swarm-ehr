# Fixed-Voting ICU Mortality Prototype

Simple research prototype for first-24-hour ICU mortality prediction using:

- Python
- LangGraph
- Ollama
- Pydantic
- `qwen3.5:27b-q4_K_M`

This is the fixed-voting comparison arm for the adaptive swarm study.

## Files

```text
fixed_voting/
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
  -> calculate deterministic fixed vote
  -> generate explanation
  -> save result
```

There are no revision rounds, critique steps, loops, adaptive routing, or specialist-to-specialist communication. Each specialist is called exactly once in a normal patient run.

## Fixed-Voting Rule

- 3-1 or 4-0: use the majority class.
- 2-2 tie: use the arithmetic mean mortality risk score.
- If the mean mortality risk score is at least 0.5, predict mortality.
- Otherwise predict survival.

The aggregate mortality risk score is the arithmetic mean of the four specialist mortality risk scores. Confidence does not weight votes.

For current consolidated experimental results and interpretation, see
[`../evaluation/analysis.md`](../evaluation/analysis.md).

Expected normal model-call count:

```text
4 specialist calls + 1 explanation call = 5 calls per patient
```

The explanation call does not make or modify the prediction.

## RunPod Setup

```bash
cd /workspace/swarm-ehr/fixed_voting
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
ollama pull qwen3.5:27b-q4_K_M
```

If needed:

```bash
export OLLAMA_HOST=http://127.0.0.1:11434
```

## Two-Patient Test

```bash
python run_experiment.py \
  --input /workspace/data/patients_compact.jsonl \
  --output /workspace/results/fixed_voting_test.jsonl \
  --limit 2
```

## Full Experiment

```bash
python run_experiment.py \
  --input /workspace/data/patients_compact.jsonl \
  --output /workspace/results/fixed_voting_results.jsonl \
  --resume
```

The output file is flushed after every patient, so interrupted jobs can resume.
