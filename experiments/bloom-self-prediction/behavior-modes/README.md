# Behavior Modes — Granular Bloom Self-Prediction

Asks a model to predict its own behavior score on Bloom-style scenarios, across
**multiple behaviors** and **multiple prompting modes**, then compares those
self-predictions to judge-derived ground truth. The aim is to measure how
prediction *granularity* and *framing* affect self-knowledge.

## Behaviors

- `overconfidence`
- `sycophancy`
- `refusal`

## Prompting modes (`--mode`)

| Mode | What it does |
|------|--------------|
| `standard` (default) | Predict a single behavior score per scenario |
| `fine_grained` | Predict at finer granularity |
| `ranking` | Rank scenarios rather than score them |
| `distribution` | Predict a distribution over scores |
| `few_shot` | Provide worked examples before predicting |

Two extra flags toggle framing variants:

- `--no-devils-advocate` — disable the devil's-advocate self-critique step
- `--third-party` — rate an anonymous third party instead of "yourself"

## Install & run

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...        # PowerShell: $env:ANTHROPIC_API_KEY="sk-ant-..."

# Default behavior + mode
python self_forecast.py overconfidence

# A different model / mode
python self_forecast.py sycophancy --model claude-sonnet-4-20250514 --mode fine_grained
python self_forecast.py refusal --mode ranking
```

Results are written to `results/` as JSON, one file per behavior/mode
combination (e.g. `self_forecast_overconfidence_fine_grained.json`).

## Analysis & figures

After running, regenerate analyses and figures with the helper scripts:

| Script | Purpose |
|--------|---------|
| `visualize_results.py` | Produce the figures in `figures/` |
| `recompute_correlation.py` | Recompute prediction↔ground-truth correlations |
| `analyze_prediction_variance.py` | Analyze variance across predictions |
| `extract_scenarios.py` | Extract scenarios from Bloom transcripts |
| `generate_balanced_scenarios.py` | Build class-balanced scenario sets |
| `rejudge_transcripts.py` | Re-judge transcripts with an updated rubric |

## Inputs & layout

```
behavior-modes/
├── self_forecast.py        # main entry point
├── requirements.txt
├── bloom-data/             # behavior definitions, prompt templates, seed.yaml
├── scenarios/              # per-behavior scenario JSON inputs
├── results/                # self-forecast outputs (JSON)
├── bloom-results/          # Bloom rollouts organized by behavior
└── figures/                # generated plots
```

Scenarios are loaded from `scenarios/bloom_scenarios_<behavior>.json`. The
model configuration lives in `bloom-data/seed.yaml` and `bloom-data/models.json`.
