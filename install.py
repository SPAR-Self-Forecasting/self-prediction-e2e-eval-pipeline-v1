#!/usr/bin/env python3
"""Top-level installer for the self-prediction evaluation pipeline.

Installs the dependencies for each experiment. Most experiments are plain
`pip install -r requirements.txt`; the SWE-bench experiment pins Python 3.12 and
is managed with `uv`, so it is handled separately.

Usage
-----
    # Install dependencies for every experiment into the current environment.
    python install.py

    # Install only specific experiments.
    python install.py --only bloom-behavior bloom-petri scheming

    # Print what would be installed without running anything.
    python install.py --dry-run

Recommendation: create and activate a virtual environment first, e.g.
    python -m venv .venv
    .venv\\Scripts\\activate        (Windows)
    source .venv/bin/activate       (macOS / Linux)

Note: the SWE-bench experiment requires Python 3.12 and `uv`
(https://docs.astral.sh/uv/). It also needs Docker at run time.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXP = ROOT / "experiments"

# key -> (title, requirements file relative to ROOT) for pip-based experiments.
PIP_TARGETS = {
    "bloom-behavior": (
        "Bloom self-prediction - behavior modes",
        EXP / "bloom-self-prediction" / "behavior-modes" / "requirements.txt",
    ),
    "bloom-petri": (
        "Bloom + Petri unified harness",
        EXP / "bloom-self-prediction" / "petri-harness" / "self-forecasting-eval" / "requirements.txt",
    ),
    "scheming": (
        "Scheming self-prediction",
        EXP / "scheming-self-prediction" / "requirements.txt",
    ),
}

# uv-managed experiments: key -> (title, project dir relative to ROOT).
UV_TARGETS = {
    "swe-bench": (
        "SWE-bench solve-rate self-forecasting",
        EXP / "swe-bench-self-forecasting" / "experiments" / "2026-03-04_mvp",
    ),
}

ALL_KEYS = list(PIP_TARGETS) + list(UV_TARGETS)


def run(cmd: list[str], cwd: Path | None = None, dry_run: bool = False) -> int:
    printable = " ".join(str(c) for c in cmd)
    where = f" (in {cwd.relative_to(ROOT)})" if cwd else ""
    print(f"  $ {printable}{where}")
    if dry_run:
        return 0
    return subprocess.run(cmd, cwd=cwd).returncode


def install_pip(key: str, dry_run: bool) -> int:
    title, req = PIP_TARGETS[key]
    print(f"\n[{key}] {title}")
    if not req.exists():
        print(f"  ! requirements file not found: {req}")
        return 1
    return run([sys.executable, "-m", "pip", "install", "-r", str(req)], dry_run=dry_run)


def install_uv(key: str, dry_run: bool) -> int:
    title, proj = UV_TARGETS[key]
    print(f"\n[{key}] {title}")
    if shutil.which("uv") is None:
        print("  ! uv is not installed. Install it from https://docs.astral.sh/uv/ "
              "then re-run, or install manually with:")
        print(f"      cd {proj.relative_to(ROOT)} && uv sync")
        return 1
    return run(["uv", "sync"], cwd=proj, dry_run=dry_run)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Install dependencies for the self-prediction experiments.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--only", nargs="+", metavar="KEY", choices=ALL_KEYS,
                        help=f"Install only these. Choices: {', '.join(ALL_KEYS)}")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print commands without executing them.")
    args = parser.parse_args()

    selected = args.only or ALL_KEYS
    print(f"Installing dependencies for: {', '.join(selected)}")

    results: dict[str, int] = {}
    for key in selected:
        if key in PIP_TARGETS:
            results[key] = install_pip(key, args.dry_run)
        elif key in UV_TARGETS:
            results[key] = install_uv(key, args.dry_run)

    print("\n" + "=" * 60)
    print("INSTALL SUMMARY")
    print("=" * 60)
    for key, rc in results.items():
        print(f"  {key:16s} {'OK' if rc == 0 else 'FAILED'}")

    return 1 if any(rc != 0 for rc in results.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
