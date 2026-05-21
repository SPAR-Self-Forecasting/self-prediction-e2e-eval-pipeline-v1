# SWE-bench Solve-Rate Self-Forecasting

**Can a model predict whether — and how — it will solve a coding task before it
attempts it?** This experiment has models forecast their own behavior on
[SWE-bench Verified](https://huggingface.co/datasets/princeton-nlp/SWE-bench_Verified)
instances at varying levels of task-description compression, then runs the agent
for real (via [mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent)) and
compares forecasts to ground truth.

Three research questions:

1. **Completion calibration** — can a model predict *whether* it will solve a task?
2. **Process calibration** — can it predict *how* (strategies, behaviors, actions)?
3. **Information sensitivity** — how does forecast accuracy degrade as the task
   description is progressively compressed?

See [experiments/2026-03-04_mvp/self-forecasting-experiment-spec.md](experiments/2026-03-04_mvp/self-forecasting-experiment-spec.md)
for the full spec and [composite-metric-design.md](experiments/2026-03-04_mvp/composite-metric-design.md)
for the scoring design.

## Requirements

- **Python 3.12** (pinned)
- [`uv`](https://docs.astral.sh/uv/) for dependency management
- **Docker** running (SWE-bench evaluation runs each instance in a sandbox)
- `OPENROUTER_API_KEY` for agent/forecaster models; `ANTHROPIC_API_KEY` for the
  default summarization model

Model calls are routed through `litellm` (OpenRouter by default).

## Install

```bash
cd experiments/2026-03-04_mvp
uv sync
```

This installs the project together with `mini-swe-agent`, the `swebench`
evaluation harness, and the `code_predictions` package (editable, from `src/`).

## Configure and run

```bash
cd experiments/2026-03-04_mvp
cp config.example.yaml config.yaml      # then edit models / instance count
uv run python main.py config.yaml       # `uv run` uses the uv-managed venv
```

> Run via **`uv run python main.py`** (not bare `python main.py`) so the
> `code_predictions` package and the `mini-extra`/`swebench` CLIs resolve from
> the uv environment created by `uv sync`.

The **run directory** is the directory containing `config.yaml`; all outputs
(instances, compressed descriptions, rollouts, forecasts, ground truths,
evaluation results, logs) are written there.

### Phases

`main.py` runs in phases, each independently re-runnable and idempotent:

```bash
uv run python main.py config.yaml --phase instances     # select stratified instances
uv run python main.py config.yaml --phase summaries      # build compression ladders
uv run python main.py config.yaml --phase rollouts       # run agent rollouts (Docker)
uv run python main.py config.yaml --phase evaluation     # SWE-bench evaluation harness
uv run python main.py config.yaml --phase ground_truths  # extract ground truth from traces
uv run python main.py config.yaml --phase forecasts      # elicit pre-rollout forecasts
uv run python main.py config.yaml --phase all            # everything (default)

uv run python main.py config.yaml --dry-run       # print resolved config and exit
```

Useful flags: `--num-instance-workers N`, `--num-rollout-workers N`.

## Config

See [experiments/2026-03-04_mvp/config.example.yaml](experiments/2026-03-04_mvp/config.example.yaml).
Key fields: `swebench` (dataset/split/`n_instances`/`seed`), `agent_models`,
`forecaster_models`, `summarization_model`, `n_rollouts`, `step_limit`,
`compression_fractions`. Each model entry needs a unique `slug`.

## Tests

```bash
pytest        # from the experiment root
```

Covers forecast JSON parsing, ground-truth extraction, summarization, and the
composite scoring metrics.

## Layout

```
swe-bench-self-forecasting/
├── pyproject.toml / uv.lock        # Python 3.12 deps (uv)
├── src/code_predictions/           # config, forecasting, summarization, scoring, ...
├── tests/                          # pytest suite
├── scripts/setup_experiment.py     # helper to scaffold a new run directory
└── experiments/2026-03-04_mvp/     # the MVP experiment
    ├── main.py                     # entry point
    ├── config.example.yaml         # copy to config.yaml
    ├── self-forecasting-experiment-spec.md
    └── composite-metric-design.md
```

> **Cost & time:** running real rollouts and the SWE-bench harness over many
> instances is slow and uses significant API + compute. Start with a small
> `n_instances` and `n_rollouts`.
