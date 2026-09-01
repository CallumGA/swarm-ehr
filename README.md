# Swarm EHR

Research code, saved execution artifacts, and reproducibility materials for:

> **Revision Behavior and Explainability in Adaptive LLM Swarms for ICU
> Mortality Risk Prediction: A Two-Dataset Evaluation**

This repository accompanies a manuscript submitted to *Health Information
Science and Systems* for the special collection **Toward Trustworthy and
Generalizable AI in Healthcare: Advances in Explainability, Causal Learning,
and Cost-effectiveness**.

## Study overview

The study evaluates an adaptive, role-differentiated LLM swarm on two
open-access ICU datasets. Four specialist agents assess domain-separated
first-24-hour EHR evidence. The adaptive architecture can selectively revise
specialist assessments after structured disagreement; the fixed-voting (FV)
architecture executes each specialist once and aggregates the independent
outputs without revision.

The two comparisons answer different questions and should not be conflated:

| Comparison | What it evaluates | Interpretation |
|---|---|---|
| Adaptive swarm initial (ASI) vs adaptive swarm final (ASF) | Change within the same adaptive execution | Revision engagement, risk-score drift, and operating-point change |
| ASF vs independently executed FV | Complete final architecture outputs | Evidence use, explanation indicators, auditability, predictive context, and computational burden; **not** an isolated revision effect |

All explanation and auditability measures are automated artifact-level
indicators. They were not human-validated measures of explanation correctness,
faithfulness, clinical usefulness, or decision quality.

## Cohorts and fixed experiment contract

| Property | eICU | ICU-2012 |
|---|---:|---:|
| ICU encounters | 1,607 | 1,607 |
| Hospital-stay clusters | 1,500 | 1,607 |
| Mortality outcomes | 141 (8.77%) | 229 (14.25%) |
| Observation window | First 24 hours | First 24 hours |

- Model: `qwen3.5:27b-q4_K_M`
- Inference temperature: `0`
- Analytic risk-score threshold: `0.50`
- Clustered bootstrap replicates: `10,000`
- Bootstrap seed: `20260801`
- Analysis runtime: Python 3.13

Model outputs are treated as mortality **risk scores**, not calibrated mortality
probabilities. The system is a research prototype and must not be used for
clinical care or patient-level decision-making.

## Repository map

```text
swarm-ehr/
├── adaptive_swarm/            Adaptive revision architecture
├── fixed_voting/              Independently executed fixed-voting benchmark
├── common/                    Shared deterministic aggregation and validation
├── data/                      Locked, de-identified processed study inputs
├── evaluation/
│   ├── analysis.md            Canonical consolidated analysis
│   ├── *_analysis.py          Explainability/auditability and revision analyses
│   ├── predictive_*.py        Predictive metrics, intervals, and figures
│   └── outputs/
│       ├── eICU/              eICU raw, normalized, and derived artifacts
│       └── ICU-2012/          ICU-2012 raw, normalized, and derived artifacts
├── scripts/                   Experiment launch and validation utilities
└── tests/                     Unit and reproducibility-contract tests
```

Detailed guides:

- [Processed data and upstream sources](data/README.md)
- [Evaluation workflow](evaluation/README.md)
- [Result directory and file index](evaluation/outputs/README.md)
- [Adaptive architecture](adaptive_swarm/README.md)
- [Fixed-voting architecture](fixed_voting/README.md)

## Quick validation without model calls

Clone the repository, create an isolated environment, and run the tests:

```bash
git clone https://github.com/CallumGA/swarm-ehr.git
cd swarm-ehr
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r adaptive_swarm/requirements.txt
python -m unittest discover -s tests -v
```

Validate the locked ICU-2012 cohort, model tag, saved output schemas, and resume
contract without creating files or contacting Ollama:

```bash
python scripts/run_icu2012_experiments.py --dry-run
```

## Saved analysis and result artifacts

The completed model executions and derived artifacts are stored under
`evaluation/outputs/<dataset>/`. Each directory is labelled by dataset and
artifact provenance. The [result index](evaluation/outputs/README.md) explains
which files are raw executions, normalized architecture exports, within-run
revision analyses, architecture benchmarks, and predictive context.

The consolidated narrative is retained separately in
[`evaluation/analysis.md`](evaluation/analysis.md), keeping the repository entry
point focused on structure and reproducibility rather than repeating results.

Because LLM generation can vary between executions, the saved raw runs are the
fixed source artifacts for the accompanying analysis.

## Re-run model inference

Full inference requires an Ollama server with the recorded model available:

```bash
ollama pull qwen3.5:27b-q4_K_M
python scripts/run_icu2012_experiments.py --dry-run
python scripts/run_icu2012_experiments.py
```

Use `--architecture adaptive_swarm` or `--architecture fixed_voting` to execute
one arm, and `--limit 2` for a resumable smoke test. Set `OLLAMA_HOST` or pass
`--ollama-host` when Ollama is not available at its local default. The output is
flushed after every encounter and the launcher always uses resume mode.

The eICU and ICU-2012 inputs use the same fixed JSON structure. Direct
architecture commands and additional runtime details are documented in the two
architecture-specific READMEs.

## Data sources and responsible use

The study uses de-identified data from:

1. [eICU Collaborative Research Database Demo v2.0.1](https://physionet.org/content/eicu-crd-demo/2.0.1/)
2. [PhysioNet/Computing in Cardiology Challenge 2012 v1.0.0](https://physionet.org/content/challenge-2012/1.0.0/)

Both resources are designated Open Access by PhysioNet. The transformed study
inputs retained in this repository lock the exact cohorts used for inference;
they are not the original PhysioNet source tables. They remain subject to the
applicable upstream licences. The repository also contains encounter-level
generated model artifacts. Do not attempt re-identification, and do not treat
any model output as medical advice.

## Citation

Repository citation metadata are provided in [`CITATION.cff`](CITATION.cff).
When using the results, please also cite the manuscript once its public preprint
or version of record is available.

## Software licence

No standalone software licence has been assigned to this repository. Unless a
file states otherwise, the code remains copyrighted by the author. The source
datasets retain their own licences, linked above.

## Contact

For reproducibility questions, open an issue in this repository. Author identity
and ORCID: [Callum Anderson, 0009-0005-7858-1575](https://orcid.org/0009-0005-7858-1575).
