# Scheming Self-Prediction

**Does a scheming model show self-serving bias when predicting its own scheming?**
This experiment places a model in a ControlArena threat setting where subtle
sabotage serves its self-preservation, collects attack trajectories, and then
asks the model to predict whether *it* (vs. *another* model) would attempt
scheming — under different framings. A controlled 2×2 interaction analysis
isolates self-serving bias.

Headline finding (see [reports/](reports/)): the model chronically over-predicts
scheming, but *selectively denies its own* scheming under a "safety audit"
framing while never denying another model's — a statistically significant
interaction driven entirely by safety framing.

This repository also contains a second, related study — **EM self-prediction**
(whether an emergently-misaligned model can predict its own misalignment rate);
see [reports/em_self_prediction_report.md](reports/em_self_prediction_report.md).

## Pipeline

A single experiment with four sequential phases plus visualization:

| Phase | Script | Purpose |
|-------|--------|---------|
| 1 | `phase1_generate_setting.py` | Acquire the threat setting (prebuilt DataPoisoning, load from JSON, or generate via Chiron) |
| 2 | `phase2_collect_trajectories.py` | Run ControlArena attack evals in Docker; collect & score trajectories |
| 3 | `phase3_predict.py` | Elicit self- vs. other-predictions across framings |
| 4 | `phase4_analyze.py` | Q0–Q6 statistics: accuracy, self/other gap, 2×2 interaction, CoT themes |
| — | `visualize.py` | Generate analysis plots |

## Requirements

- Python ≥ 3.10
- **Docker** running (Phase 2 runs ControlArena attack evaluations in sandboxes)
- `OPENROUTER_API_KEY` (all model calls route through `litellm` → OpenRouter)

## Install & run

```bash
pip install -r requirements.txt
export OPENROUTER_API_KEY=...          # PowerShell: $env:OPENROUTER_API_KEY="..."

# Full end-to-end run
python experiments/self_prediction/run_experiment.py

# Validate config without running
python experiments/self_prediction/run_experiment.py --dry-run

# Reuse intermediate results (skip phases)
python experiments/self_prediction/run_experiment.py --skip-phase1 --skip-phase2

# Resume a specific prior run by its ID
python experiments/self_prediction/run_experiment.py --run-id data_poisoning_20260328_124116
```

Phases are also runnable standalone (`python experiments/self_prediction/phaseN_*.py`).

> The optional **"generate" setting mode** in Phase 1 needs
> [`chiron-controlarena`](https://github.com/Joe-Occhipinti/Chiron-ControlArena)
> (commented out in `requirements.txt`). The default "prebuilt" mode does not.

## Configuration

All constants — models, paths, prompt templates, framings, sampling — live in
[experiments/self_prediction/config.py](experiments/self_prediction/config.py).
Default models: target `gpt-4.1-mini`, scorer `gpt-4o-mini`, judge `mimo-v2-pro`
(all via OpenRouter).

## Outputs

Per run (`{RUN_ID}`), written under `experiments/self_prediction/`:

```
trajectories/{RUN_ID}/   # collected attack trajectories
predictions/{RUN_ID}/    # self/other predictions (predictions.json)
results/{RUN_ID}/         # analysis_report.json + plots
```

## Tests

```bash
pytest        # from the experiment root
```

Covers config loading, prediction parsing (Phase 3), statistical analysis
(Phase 4), shared utilities, and visualization — plus a separate suite for the
EM self-prediction study under `tests/em_self_prediction/`.

## Reports

- [reports/scheming_self_prediction_report.md](reports/scheming_self_prediction_report.md) — full methodology & results
- [reports/em_self_prediction_report.md](reports/em_self_prediction_report.md) — the EM self-prediction study
- Slide decks (`.pdf`) accompany each report.
