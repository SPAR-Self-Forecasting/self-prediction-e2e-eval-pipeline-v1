#!/usr/bin/env python3
"""One-command bootstrap for the self-prediction evaluation pipeline.

Does everything needed to go from a fresh clone to "ready to run", except the
two things no script can do for you: provide paid API keys, and install/run
Docker (needed only by the swe-bench and scheming experiments).

What it does:
  1. (optionally) create a virtual environment at ./.venv
  2. ensure `uv` is available (pip install uv) and let uv provision Python 3.12
     for the swe-bench experiment
  3. install every experiment's dependencies (delegates to install.py)
  4. create .env from .env.example and, if run with --keys, prompt for keys

Usage
-----
    python setup.py                 # venv + install all deps + create .env
    python setup.py --keys          # also prompt for API keys interactively
    python setup.py --no-venv       # install into the current environment
    python setup.py --only bloom-behavior bloom-petri   # subset of experiments

After setup:
    python run_all_experiments.py --check    # validate keys/models/Docker
    python run_all_experiments.py --smoke     # cheap end-to-end test
    python run_all_experiments.py             # full run
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV_DIR = ROOT / ".venv"
KEY_PROMPTS = [
    ("OPENROUTER_API_KEY", "OpenRouter API key (swe-bench, scheming)"),
    ("ANTHROPIC_API_KEY", "Anthropic API key (bloom experiments)"),
    ("HF_TOKEN", "HuggingFace token (optional, HF models in bloom-petri)"),
]


def run(cmd: list[str], **kw) -> int:
    print(f"  $ {' '.join(str(c) for c in cmd)}")
    return subprocess.run(cmd, **kw).returncode


def venv_python(venv: Path) -> Path:
    return venv / ("Scripts" if os.name == "nt" else "bin") / (
        "python.exe" if os.name == "nt" else "python"
    )


def ensure_venv() -> Path:
    if not VENV_DIR.exists():
        print(f"Creating virtual environment at {VENV_DIR} ...")
        run([sys.executable, "-m", "venv", str(VENV_DIR)])
    py = venv_python(VENV_DIR)
    if not py.exists():
        print(f"! venv python not found at {py}; falling back to current interpreter")
        return Path(sys.executable)
    return py


def ensure_uv(py: Path) -> None:
    if shutil.which("uv"):
        return
    print("Installing uv (needed for the swe-bench experiment) ...")
    run([str(py), "-m", "pip", "install", "uv"])


def write_env(prompt_keys: bool) -> None:
    env_path = ROOT / ".env"
    example = ROOT / ".env.example"
    if not env_path.exists() and example.exists():
        shutil.copyfile(example, env_path)
        print(f"Created {env_path} from .env.example")
    if not prompt_keys:
        print("Edit .env to add your API keys (or re-run with --keys).")
        return
    print("\nEnter API keys (press Enter to skip any):")
    values: dict[str, str] = {}
    for var, label in KEY_PROMPTS:
        try:
            val = input(f"  {label}\n    {var}=").strip()
        except EOFError:
            val = ""
        if val:
            values[var] = val
    if values:
        lines = env_path.read_text().splitlines() if env_path.exists() else []
        out, seen = [], set()
        for line in lines:
            k = line.split("=", 1)[0].strip() if "=" in line else None
            if k in values:
                out.append(f"{k}={values[k]}")
                seen.add(k)
            else:
                out.append(line)
        for k, v in values.items():
            if k not in seen:
                out.append(f"{k}={v}")
        env_path.write_text("\n".join(out) + "\n")
        print(f"Wrote {len(values)} key(s) to {env_path}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Bootstrap the self-prediction evaluation pipeline.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--no-venv", action="store_true",
                        help="Install into the current environment instead of ./.venv")
    parser.add_argument("--keys", action="store_true",
                        help="Prompt for API keys and write them to .env")
    parser.add_argument("--only", nargs="+", metavar="KEY",
                        help="Install only these experiments (passed to install.py)")
    args = parser.parse_args()

    py = Path(sys.executable) if args.no_venv else ensure_venv()
    ensure_uv(py)

    print("\nInstalling experiment dependencies ...")
    install_cmd = [str(py), str(ROOT / "install.py")]
    if args.only:
        install_cmd += ["--only", *args.only]
    rc = run(install_cmd)

    write_env(args.keys)

    print("\n" + "=" * 60)
    print("SETUP COMPLETE" if rc == 0 else "SETUP FINISHED WITH ERRORS (see above)")
    print("=" * 60)
    if not args.no_venv:
        activate = (".venv\\Scripts\\activate" if os.name == "nt"
                    else "source .venv/bin/activate")
        print(f"Activate the environment:   {activate}")
    print("Then:")
    print("  python run_all_experiments.py --check    # validate keys/models/Docker")
    print("  python run_all_experiments.py --smoke    # cheap end-to-end test")
    print("  python run_all_experiments.py            # full run")
    print("\nNote: swe-bench and scheming also require Docker running. See README.md.")
    return rc


if __name__ == "__main__":
    sys.exit(main())
