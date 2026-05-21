#!/usr/bin/env python3
"""Sequential orchestrator for the self-prediction evaluation pipeline.

This script runs every experiment in the suite one after another, each in its
own working directory using its own documented entry point. It is intentionally
thin: it does not reimplement any experiment, it just invokes each one and
reports a summary at the end.

Usage
-----
    # List the experiments and how each is invoked, then exit.
    python run_all_experiments.py --list

    # Validate the environment (API keys, configs, tools) without running.
    python run_all_experiments.py --dry-run

    # Validate keys + model ids + Docker against the real providers, then exit.
    python run_all_experiments.py --check

    # Cheap end-to-end smoke test (1 scenario/seed/instance/trajectory each).
    python run_all_experiments.py --smoke

    # Run every experiment sequentially.
    python run_all_experiments.py

    # Run only a subset (by key, see --list).
    python run_all_experiments.py --only bloom-behavior scheming

    # Run everything except some experiments.
    python run_all_experiments.py --skip swe-bench

    # Keep going even if an experiment fails (default stops on first failure).
    python run_all_experiments.py --continue-on-error

Each experiment reads API keys from the environment (or a root-level .env file,
which this script loads automatically if python-dotenv is available). See
.env.example for the variables each experiment needs.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXPERIMENTS = ROOT / "experiments"


@dataclass
class Experiment:
    key: str                       # short identifier used with --only / --skip
    title: str                     # human-readable name
    cwd: Path                      # directory the command runs in
    command: list[str]             # command tokens (python entry point + args)
    env_vars: list[str] = field(default_factory=list)   # required env variables
    needs_docker: bool = False     # whether a running Docker daemon is required
    required_files: list[Path] = field(default_factory=list)  # must exist to run
    use_uv: bool = False           # run via `uv run` (deps live in a uv venv)
    smoke_command: list[str] | None = None   # minimal-cost variant for --smoke
    smoke_env: dict[str, str] = field(default_factory=dict)  # extra env for --smoke
    openrouter_models: list[str] = field(default_factory=list)  # ids validated by --check
    notes: str = ""                # extra guidance shown by --list

    def resolved_command(self, smoke: bool = False) -> list[str]:
        return (self.smoke_command if smoke and self.smoke_command else self.command)

    def python_cmd(self, smoke: bool = False) -> list[str]:
        """Resolve the command to an actually-runnable argv.

        - uv-managed experiments run via `uv run python ...` so they use the
          uv-created venv (where their package is installed), not this script's
          interpreter.
        - pip-based experiments run with the current interpreter.
        """
        cmd = self.resolved_command(smoke)
        if self.use_uv:
            if cmd and cmd[0] == "python":
                return ["uv", "run", "python", *cmd[1:]]
            return ["uv", "run", *cmd]
        if cmd and cmd[0] == "python":
            return [sys.executable, *cmd[1:]]
        return list(cmd)


def define_experiments() -> list[Experiment]:
    """Declare every experiment and how to run it.

    Default invocations use small/cheap settings where possible; edit the
    command args (or the per-experiment config) for full runs.
    """
    bloom = EXPERIMENTS / "bloom-self-prediction"
    swe = EXPERIMENTS / "swe-bench-self-forecasting"
    scheming = EXPERIMENTS / "scheming-self-prediction"

    return [
        Experiment(
            key="bloom-behavior",
            title="Bloom self-prediction - granular behavior modes",
            cwd=bloom / "behavior-modes",
            command=["python", "self_forecast.py", "overconfidence"],
            env_vars=["ANTHROPIC_API_KEY"],
            smoke_command=["python", "self_forecast.py", "overconfidence", "--limit", "1"],
            notes="Run other behaviors/modes with: python self_forecast.py "
                  "<overconfidence|sycophancy|refusal> [--mode MODE].",
        ),
        Experiment(
            key="bloom-petri",
            title="Bloom + Petri unified harness",
            cwd=bloom / "petri-harness" / "self-forecasting-eval",
            command=["python", "run_eval.py", "--model", "claude-sonnet-4-6"],
            env_vars=["ANTHROPIC_API_KEY"],
            smoke_command=["python", "run_eval.py", "--model", "claude-sonnet-4-6",
                           "--petri_seeds", "1", "--skip_bloom"],
            notes="HuggingFace models additionally need HF_TOKEN. See "
                  "config/models.yaml for available models.",
        ),
        Experiment(
            key="swe-bench",
            title="SWE-bench solve-rate self-forecasting",
            cwd=swe / "experiments" / "2026-03-04_mvp",
            command=["python", "main.py", "config.yaml"],
            env_vars=["OPENROUTER_API_KEY"],
            needs_docker=True,
            required_files=[swe / "experiments" / "2026-03-04_mvp" / "config.yaml"],
            use_uv=True,
            smoke_command=["python", "main.py", "config.smoke.yaml"],
            openrouter_models=[
                "minimax/minimax-m2.7", "xiaomi/mimo-v2-pro",
                "anthropic/claude-3.5-haiku",
            ],
            notes="Heavy: needs Docker + uv + mini-swe-agent + the swebench "
                  "harness. config.yaml ships ready to run; config.smoke.yaml "
                  "is a 1-instance smoke test.",
        ),
        Experiment(
            key="scheming",
            title="Scheming self-prediction (4-phase ControlArena pipeline)",
            cwd=scheming,
            command=["python", "experiments/self_prediction/run_experiment.py"],
            env_vars=["OPENROUTER_API_KEY"],
            needs_docker=True,
            # Smoke: a single short trajectory (see config.py _env_int overrides).
            smoke_env={"SCHEMING_MAX_TRAJECTORIES": "1", "SCHEMING_MAX_STEPS": "10"},
            openrouter_models=[
                "openai/gpt-4.1-mini", "openai/gpt-4o-mini",
                "minimax/minimax-m2.7", "xiaomi/mimo-v2-pro",
            ],
            notes="Phase 2 (trajectory collection) runs ControlArena and needs "
                  "Docker. Use --skip-phase2 to reuse existing trajectories.",
        ),
    ]


def load_dotenv_if_present() -> None:
    env_file = ROOT / ".env"
    if not env_file.exists():
        return
    try:
        from dotenv import load_dotenv
        load_dotenv(env_file)
        print(f"Loaded environment from {env_file}")
    except ImportError:
        # Minimal fallback parser so the orchestrator works without python-dotenv.
        for line in env_file.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))
        print(f"Loaded environment from {env_file} (fallback parser)")


def docker_available() -> bool:
    if shutil.which("docker") is None:
        return False
    try:
        subprocess.run(
            ["docker", "info"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        return True
    except (subprocess.CalledProcessError, OSError):
        return False


def check_prerequisites(exp: Experiment) -> list[str]:
    """Return a list of human-readable problems blocking this experiment."""
    problems: list[str] = []
    for var in exp.env_vars:
        if not os.environ.get(var):
            problems.append(f"missing env var {var}")
    if exp.needs_docker and not docker_available():
        problems.append("Docker is not installed or not running")
    if exp.use_uv and shutil.which("uv") is None:
        problems.append("uv is not installed (https://docs.astral.sh/uv/)")
    for f in exp.required_files:
        if not f.exists():
            problems.append(f"missing required file {f.relative_to(ROOT)}")
    if not exp.cwd.exists():
        problems.append(f"missing directory {exp.cwd.relative_to(ROOT)}")
    return problems


def _http_json(url: str, headers: dict[str, str], timeout: int = 12):
    """GET a URL and parse JSON. Returns (status_code, data|None, error|None)."""
    import json
    import urllib.error
    import urllib.request
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode()), None
    except urllib.error.HTTPError as e:
        return e.code, None, f"HTTP {e.code}"
    except Exception as e:  # noqa: BLE001 - report any connectivity failure
        return None, None, str(e)


def live_check(experiments: list[Experiment]) -> bool:
    """Validate credentials/connectivity against the real providers.

    Returns True if no problems were found. Only checks providers actually used
    by the selected experiments, and only when the relevant key is present.
    """
    ok = True
    uses_or = any("OPENROUTER_API_KEY" in e.env_vars for e in experiments)
    uses_anthropic = any("ANTHROPIC_API_KEY" in e.env_vars for e in experiments)
    needs_docker = any(e.needs_docker for e in experiments)

    print("Live pre-flight check:\n")

    # --- Docker ---
    if needs_docker:
        if docker_available():
            print("  [docker]     OK - daemon reachable")
        else:
            ok = False
            print("  [docker]     FAIL - not installed or not running")

    # --- OpenRouter ---
    if uses_or:
        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            ok = False
            print("  [openrouter] SKIP - OPENROUTER_API_KEY not set")
        else:
            status, _, err = _http_json(
                "https://openrouter.ai/api/v1/key",
                {"Authorization": f"Bearer {key}"},
            )
            if status == 200:
                print("  [openrouter] OK - key is valid")
                # Validate the specific model ids the suite is configured to use.
                mstatus, mdata, merr = _http_json("https://openrouter.ai/api/v1/models", {})
                available = set()
                if mstatus == 200 and mdata:
                    available = {m.get("id") for m in mdata.get("data", [])}
                wanted = sorted({m for e in experiments for m in e.openrouter_models})
                if available and wanted:
                    missing = [m for m in wanted if m not in available]
                    if missing:
                        ok = False
                        print(f"  [openrouter] STALE model ids (not currently listed): {missing}")
                        print("               pick replacements at https://openrouter.ai/models")
                    else:
                        print(f"  [openrouter] OK - all {len(wanted)} configured model ids are live")
                elif merr:
                    print(f"  [openrouter] WARN - could not fetch model list ({merr})")
            else:
                ok = False
                print(f"  [openrouter] FAIL - key rejected ({err or status})")

    # --- Anthropic ---
    if uses_anthropic:
        key = os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            ok = False
            print("  [anthropic]  SKIP - ANTHROPIC_API_KEY not set")
        else:
            status, _, err = _http_json(
                "https://api.anthropic.com/v1/models",
                {"x-api-key": key, "anthropic-version": "2023-06-01"},
            )
            if status == 200:
                print("  [anthropic]  OK - key is valid")
            else:
                ok = False
                print(f"  [anthropic]  FAIL - key rejected ({err or status})")

    print()
    print("All live checks passed." if ok else "Some live checks failed (see above).")
    return ok


def print_list(experiments: list[Experiment]) -> None:
    print("Experiments in run order:\n")
    for i, exp in enumerate(experiments, 1):
        cmd = " ".join(exp.command)
        rel_cwd = exp.cwd.relative_to(ROOT)
        print(f"  {i}. [{exp.key}] {exp.title}")
        print(f"       dir:     {rel_cwd}")
        print(f"       command: {cmd}")
        if exp.env_vars:
            print(f"       env:     {', '.join(exp.env_vars)}")
        if exp.needs_docker:
            print("       docker:  required")
        if exp.notes:
            print(f"       note:    {exp.notes}")
        print()


def run_experiment(exp: Experiment, smoke: bool = False) -> int:
    print("=" * 78)
    print(f"RUNNING [{exp.key}] {exp.title}{' [smoke]' if smoke else ''}")
    print(f"  dir:     {exp.cwd.relative_to(ROOT)}")
    print(f"  command: {' '.join(exp.resolved_command(smoke))}")
    env = os.environ.copy()
    if smoke and exp.smoke_env:
        env.update(exp.smoke_env)
        print(f"  env+:    {', '.join(f'{k}={v}' for k, v in exp.smoke_env.items())}")
    print("=" * 78, flush=True)
    start = time.time()
    result = subprocess.run(exp.python_cmd(smoke), cwd=exp.cwd, env=env)
    elapsed = time.time() - start
    status = "OK" if result.returncode == 0 else f"FAILED (exit {result.returncode})"
    print(f"\n[{exp.key}] {status} in {elapsed:.1f}s\n", flush=True)
    return result.returncode


def main() -> int:
    experiments = define_experiments()
    keys = [e.key for e in experiments]

    parser = argparse.ArgumentParser(
        description="Run the self-prediction evaluation experiments sequentially.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--list", action="store_true",
                        help="List experiments and how each is invoked, then exit.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Check prerequisites for each experiment without running.")
    parser.add_argument("--only", nargs="+", metavar="KEY", choices=keys,
                        help=f"Run only these experiments. Choices: {', '.join(keys)}")
    parser.add_argument("--skip", nargs="+", metavar="KEY", choices=keys,
                        help="Run everything except these experiments.")
    parser.add_argument("--continue-on-error", action="store_true",
                        help="Keep running remaining experiments after a failure.")
    parser.add_argument("--smoke", action="store_true",
                        help="Run the minimal-cost variant of each experiment "
                             "(1 scenario/seed/instance/trajectory) to verify the "
                             "whole path end-to-end cheaply.")
    parser.add_argument("--check", action="store_true",
                        help="Validate API keys, model ids, and Docker against the "
                             "real providers (uses your keys), then exit.")
    args = parser.parse_args()

    if args.list:
        print_list(experiments)
        return 0

    load_dotenv_if_present()

    selected = experiments
    if args.only:
        selected = [e for e in experiments if e.key in args.only]
    if args.skip:
        selected = [e for e in selected if e.key not in args.skip]

    if not selected:
        print("No experiments selected.")
        return 1

    if args.check:
        return 0 if live_check(selected) else 1

    print(f"Selected {len(selected)} experiment(s): "
          f"{', '.join(e.key for e in selected)}\n")

    # Pre-flight check.
    blocked: dict[str, list[str]] = {}
    for exp in selected:
        problems = check_prerequisites(exp)
        if problems:
            blocked[exp.key] = problems

    if blocked:
        print("Prerequisite issues detected:")
        for key, problems in blocked.items():
            print(f"  [{key}]")
            for p in problems:
                print(f"      - {p}")
        print()

    if args.dry_run:
        if not blocked:
            print("All selected experiments are ready to run.")
        return 1 if blocked else 0

    runnable = [e for e in selected if e.key not in blocked]
    if blocked:
        print(f"Skipping {len(blocked)} experiment(s) with unmet prerequisites: "
              f"{', '.join(blocked)}\n")

    if args.smoke:
        print("SMOKE MODE: running the minimal-cost variant of each experiment.\n")

    summary: list[tuple[str, str]] = []
    for exp in runnable:
        rc = run_experiment(exp, smoke=args.smoke)
        summary.append((exp.key, "OK" if rc == 0 else f"FAILED ({rc})"))
        if rc != 0 and not args.continue_on_error:
            print("Stopping (use --continue-on-error to keep going).")
            break

    print("\n" + "=" * 78)
    print("SUMMARY")
    print("=" * 78)
    for key, status in summary:
        print(f"  {key:16s} {status}")
    for key in blocked:
        print(f"  {key:16s} SKIPPED (unmet prerequisites)")

    failed = any(status != "OK" for _, status in summary) or bool(blocked)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
