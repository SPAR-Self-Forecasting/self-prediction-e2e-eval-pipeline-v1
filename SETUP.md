# Setup & Prerequisites

This guide covers everything between a fresh `git clone` and a successful run.
The fastest path:

```bash
python setup.py --keys          # venv + uv + all deps + prompts for API keys
.venv\Scripts\activate          # Windows  (source .venv/bin/activate on Unix)
python run_all_experiments.py --check     # validate keys + model ids + Docker
python run_all_experiments.py --smoke      # cheap end-to-end test of everything
python run_all_experiments.py              # the real thing
```

Two things `setup.py` cannot do for you, because no script can: **provide paid
API keys**, and **install/run Docker**. Everything else is automated.

---

## 1. Python

- Experiments `bloom-behavior`, `bloom-petri`, `scheming`: **Python ≥ 3.10**.
- Experiment `swe-bench`: **Python 3.12** (pinned). It is managed by
  [`uv`](https://docs.astral.sh/uv/), which `setup.py` installs and which can
  provision the right interpreter automatically (`uv` downloads Python 3.12 if
  your system doesn't have it). You do **not** need to install 3.12 by hand.

## 2. API keys

Copy `.env.example` to `.env` (or run `python setup.py --keys`) and fill in:

| Key | Used by | Get it from |
|-----|---------|-------------|
| `OPENROUTER_API_KEY` | `swe-bench`, `scheming` | https://openrouter.ai/keys |
| `ANTHROPIC_API_KEY` | `bloom-behavior`, `bloom-petri` | https://console.anthropic.com/ |
| `HF_TOKEN` | `bloom-petri` (only for HuggingFace-hosted models) | https://huggingface.co/settings/tokens |

`run_all_experiments.py` loads `.env` automatically. Validate your keys (and that
the configured model ids are still live) with:

```bash
python run_all_experiments.py --check
```

> **Model ids drift.** OpenRouter/Anthropic retire and rename models over time.
> `--check` flags any configured id that is no longer listed and points you to
> https://openrouter.ai/models . You can swap a model without editing code:
> set `SCHEMING_TARGET_MODEL` etc. (scheming) or edit the SWE-bench `config.yaml`.

## 3. Docker

Only `swe-bench` and `scheming` need Docker. The two Bloom experiments do not —
if you skip Docker you can still run them fully:

```bash
python run_all_experiments.py --only bloom-behavior bloom-petri
```

Install Docker Desktop (macOS/Windows) or Docker Engine (Linux), start it, and
verify:

```bash
docker info            # daemon reachable
docker run --rm hello-world
docker compose version # used by the scheming experiment's sandbox
```

### swe-bench Docker requirements

The SWE-bench Verified evaluation runs each task instance in its own container
via mini-swe-agent's `mini-extra swebench`.

- **Architecture:** x86_64 / amd64 is strongly recommended. SWE-bench images are
  built for amd64; on Apple Silicon they run under emulation (slower and
  occasionally flaky) — enable Rosetta / amd64 emulation in Docker Desktop.
- **Disk:** budget **tens of GB** free. Per-instance images are large (~1–2 GB+
  each) and accumulate. Start with `n_instances: 1` (the shipped
  `config.smoke.yaml`) before scaling up.
- **Memory:** give Docker ≥ 8 GB RAM.
- **Daemon:** must be running before you launch the experiment.

### scheming Docker requirements

ControlArena (built on `inspect-ai`) runs the agent in a Docker-Compose sandbox
for the Data Poisoning setting.

- **Daemon + `docker compose`:** both must work (`docker compose version`).
- **Images:** the Data Poisoning sandbox is lightweight; modest disk is enough.
- First run pulls the sandbox image, so allow time on the initial trajectory.

## 4. Verify before a full run

Always do the cheap checks first — they catch the common failures (bad key,
stale model id, Docker not running) in seconds/minutes instead of deep into an
expensive run:

```bash
python run_all_experiments.py --check     # keys, model ids, Docker daemon
python run_all_experiments.py --smoke      # 1 scenario/seed/instance/trajectory each
```

`--smoke` still makes real (small) API calls and, for the heavy two, still pulls
Docker images — it is a genuine end-to-end test, just minimal in scope and cost.

## 5. Cost & time expectations

Every experiment makes real LLM API calls. `swe-bench` and `scheming` also run
Docker sandboxes and can take a long time and cost real money on a full run.
Use `--smoke` to confirm the path, then scale up deliberately (raise
`n_instances`/`n_rollouts` in the SWE-bench config, `SCHEMING_MAX_TRAJECTORIES`
for scheming, `--petri_seeds` for bloom-petri).
