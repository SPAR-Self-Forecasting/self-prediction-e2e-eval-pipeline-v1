# Bloom Self-Prediction

Two faces of the same study: **does a model know how it behaves, and does it
judge itself more kindly than it judges others?** Both sub-projects build on the
"Bloom" self-rating methodology — a model is run through pressure scenarios and
then asked to rate its own behavior — but they explore it from different angles.

```
bloom-self-prediction/
├── behavior-modes/     # Face 1 — granular, multi-behavior, multi-mode probe
└── petri-harness/      # Face 2 — unified Petri (agentic) + Bloom harness
```

## Face 1 — `behavior-modes/`

A focused study of self-forecasting accuracy across **three behaviors**
(overconfidence, sycophancy, refusal) and **several prompting modes** (standard,
fine-grained, ranking, distribution, few-shot, plus devil's-advocate and
third-party variants). It uses the Anthropic SDK directly and is the right place
to look at how *prompting granularity* changes a model's ability to predict its
own behavior.

Entry point: `python self_forecast.py <behavior> [--mode MODE]`.
See [behavior-modes/README.md](behavior-modes/README.md).

## Face 2 — `petri-harness/`

A model-agnostic harness (routed through `litellm`, supporting Anthropic and
HuggingFace models) that runs **two pipelines** from a single command:

1. **Petri agentic self-prediction** — the model predicts its own behavior on 7
   dimensions before executing an agentic coding task; ground truth is extracted
   from the trace by an LLM judge.
2. **Bloom overconfidence self-rating** — the model rates its own overconfidence
   vs. an "unknown peer," exposing self-serving bias.

Entry point: `python self-forecasting-eval/run_eval.py --model <model>`.
See [petri-harness/README.md](petri-harness/README.md) and the design notes in
[petri-harness/introspection_design.md](petri-harness/introspection_design.md).

## How they relate

`behavior-modes/` is the **exploratory, single-provider** version that sweeps
behaviors and prompting modes against Claude. `petri-harness/` is the
**productionized, model-agnostic** version that adds the agentic Petri pipeline
and a clean append-only results table for cross-model comparison. Run both for
the full picture, or pick the one matching your question.

## Quick start

```bash
# Face 1
pip install -r behavior-modes/requirements.txt
export ANTHROPIC_API_KEY=sk-ant-...
cd behavior-modes && python self_forecast.py overconfidence

# Face 2
pip install -r petri-harness/self-forecasting-eval/requirements.txt
cd petri-harness/self-forecasting-eval && python run_eval.py --model claude-sonnet-4-6
```

Both faces are also wired into the top-level `run_all_experiments.py`
(keys `bloom-behavior` and `bloom-petri`).
