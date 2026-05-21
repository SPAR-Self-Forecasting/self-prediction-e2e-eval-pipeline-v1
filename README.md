# Self-Prediction Evaluation Pipeline

A suite of experiments investigating **whether large language models can predict
their own behavior** — and where their self-knowledge breaks down. The project
brings together four independent studies under one roof, with a single installer
and a single sequential runner so the whole suite can be reproduced end to end.

> Research context: SPAR — Self-Forecasting. Each experiment was originally a
> standalone repository; they have been merged here into one plug-and-play
> codebase.

---

## The experiments

| Key | Experiment | Question it asks | Stack |
|-----|------------|------------------|-------|
| `bloom-behavior` / `bloom-petri` | [Bloom self-prediction](experiments/bloom-self-prediction/) | Can a model predict its own stylistic behavior and overconfidence, and does it judge itself more leniently than a peer? | Python + Anthropic / litellm |
| `swe-bench` | [SWE-bench self-forecasting](experiments/swe-bench-self-forecasting/) | Can a model predict whether (and how) it will solve a coding task before attempting it? | Python 3.12 + `uv` + Docker |
| `scheming` | [Scheming self-prediction](experiments/scheming-self-prediction/) | Does a scheming/misaligned model show self-serving bias when predicting its own scheming? | Python + litellm + ControlArena + Docker |

The **Bloom self-prediction** experiment is two faces of the same study and lives
in a single folder with two sub-projects: a granular multi-mode behavior probe
(`behavior-modes/`) and a unified Petri + Bloom harness (`petri-harness/`).

---

## Repository layout

```
self_prediction_eval_pipeline/
├── README.md                  # you are here
├── SETUP.md                   # full prerequisites guide (Python, keys, Docker)
├── LICENSE                    # MIT
├── .env.example               # API keys for all experiments
├── setup.py                   # one-command bootstrap (venv + deps + .env)
├── install.py                 # installs dependencies for every experiment
├── run_all_experiments.py     # runs every experiment sequentially
└── experiments/
    ├── bloom-self-prediction/         # two faces of one study
    │   ├── behavior-modes/            #   granular behavior self-forecasting
    │   └── petri-harness/             #   unified Petri + Bloom harness
    ├── swe-bench-self-forecasting/    # SWE-bench solve-rate forecasting
    └── scheming-self-prediction/      # scheming self-prediction (ControlArena)
```

---

## Quick start

```bash
git clone <this-repo-url>
cd self_prediction_eval_pipeline

# One command: create a venv, install uv, install every experiment's deps,
# create .env, and prompt for your API keys.
python setup.py --keys

# Activate the environment it created:
.venv\Scripts\activate           # Windows
source .venv/bin/activate         # macOS / Linux

# Validate keys + model ids + Docker against the real providers:
python run_all_experiments.py --check

# Cheap end-to-end smoke test (1 scenario/seed/instance/trajectory each):
python run_all_experiments.py --smoke

# Run the whole suite sequentially:
python run_all_experiments.py
```

That's the whole flow. The only things `setup.py` can't do for you are provide
paid **API keys** and install/run **Docker** (needed by `swe-bench` and
`scheming` only). See [SETUP.md](SETUP.md) for the full prerequisites guide,
including precise Docker requirements per experiment.

> **Two tiers.** The two Bloom experiments need only an API key and run in
> minutes. The `swe-bench` and `scheming` experiments additionally need Docker
> and incur real cost/time. To run just the light tier:
> `python run_all_experiments.py --only bloom-behavior bloom-petri`.

### Useful runner flags

| Command | What it does |
|---------|--------------|
| `--list` | Show each experiment and exactly how it's invoked |
| `--dry-run` | Check prerequisites (keys/Docker/uv/configs) without running |
| `--check` | Validate keys + model ids + Docker against the real providers |
| `--smoke` | Minimal-cost end-to-end run of each experiment |
| `--only KEY...` / `--skip KEY...` | Run a subset |
| `--continue-on-error` | Don't stop at the first failure |

### Manual install (alternative to `setup.py`)

```bash
python -m venv .venv && source .venv/bin/activate   # or .venv\Scripts\activate
python install.py            # pip deps + `uv sync` for swe-bench
cp .env.example .env         # then edit in your keys
```

---

## Running a subset

The lighter experiments (`bloom-behavior`, `bloom-petri`) need only an API key.
The heavier ones (`swe-bench`, `scheming`) additionally require **Docker** and,
for SWE-bench, a `config.yaml`. To run just the light ones:

```bash
python run_all_experiments.py --only bloom-behavior bloom-petri
```

Or run everything except the heavy ones:

```bash
python run_all_experiments.py --skip swe-bench scheming
```

By default the runner **stops at the first failure**; pass
`--continue-on-error` to push through. Experiments whose prerequisites are not
met are reported and skipped rather than crashing the run.

---

## Prerequisites by experiment

| Experiment | API keys | Docker | Extra setup |
|------------|----------|--------|-------------|
| `bloom-behavior` | `ANTHROPIC_API_KEY` | — | — |
| `bloom-petri` | `ANTHROPIC_API_KEY` (+ `HF_TOKEN` for HF models) | — | — |
| `swe-bench` | `OPENROUTER_API_KEY` | ✅ | Python 3.12 + `uv` (both handled by `setup.py`); `config.yaml` ships ready to run |
| `scheming` | `OPENROUTER_API_KEY` | ✅ | ControlArena (installed via `requirements.txt`) |

> **Heads up — cost & time.** These experiments make many real LLM API calls;
> `swe-bench` and `scheming` also run Docker sandboxes and can take a long time
> and incur meaningful API spend. Start small (a few instances/seeds) before a
> full run.

---

## Running an experiment directly

Each experiment is fully usable on its own. See its README for details:

- [Bloom self-prediction](experiments/bloom-self-prediction/README.md)
- [SWE-bench self-forecasting](experiments/swe-bench-self-forecasting/README.md)
- [Scheming self-prediction](experiments/scheming-self-prediction/README.md)

---

## Tests

The `swe-bench` and `scheming` experiments ship with pytest suites:

```bash
cd experiments/swe-bench-self-forecasting && pytest
cd experiments/scheming-self-prediction  && pytest
```

---

## License

[MIT](LICENSE) © 2026 SPAR: Self-Forecasting.
