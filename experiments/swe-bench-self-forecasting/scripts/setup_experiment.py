"""
Script to set up a new experiment directory with proper Python environment and VS Code integration.
"""

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

# Resolve the experiment package root (the swe-bench-self-forecasting/ directory)
# relative to this script so the helper works on any machine.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

LAUNCH_JSON = {
    "version": "0.2.0",
    "configurations": [
        {
            "name": "test",
            "python": "${workspaceFolder}/.venv/bin/python",
            "type": "debugpy",
            "request": "launch",
            "program": "${workspaceFolder}/main.py",
            "args": [],
            "console": "integratedTerminal",
            "justMyCode": False,
        },
    ],
}

PYPROJECT_CONTENT = """[tool.uv.sources]
code_predictions = {{ path = "../..", editable = true }}

[project]
name = "{experiment_name}"
version = "0.1.0"
authors = [
    {{ name="SPAR Self-Forecasting" }}
]
requires-python = ">=3.12,<3.14"

dependencies = [
    "code_predictions",
]

[tool.ruff]
line-length = 120
"""


def run_command(cmd, cwd=None, check=True):
    """Execute a shell command and return the result."""
    result = subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, text=True, check=check)
    return result


def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="Set up a new experiment directory")
    parser.add_argument("experiment_name", help="Name of the experiment")
    args = parser.parse_args()

    experiment_name = args.experiment_name
    if not experiment_name or not experiment_name.strip():
        parser.error("experiment_name is required")
    experiment_name = experiment_name.strip()
    current_date = datetime.now().strftime("%Y-%m-%d")

    # Change to base directory
    if not PROJECT_ROOT.exists():
        print(f"Error: Directory {PROJECT_ROOT} does not exist")
        sys.exit(1)

    os.chdir(PROJECT_ROOT)

    # Try to deactivate any active virtual environment (okay if it fails)
    run_command("deactivate", check=False)

    # Create experiment directory
    exp_dir_name = f"{current_date}_{experiment_name}"
    exp_dir = PROJECT_ROOT / "experiments" / exp_dir_name
    exp_dir.mkdir(parents=True, exist_ok=False)
    print(f"Created directory: {exp_dir}")

    # Change to the new directory
    os.chdir(exp_dir)

    # Create pyproject.toml
    (exp_dir / "pyproject.toml").write_text(PYPROJECT_CONTENT.format(experiment_name=experiment_name))
    print("Created pyproject.toml")

    # Create .vscode directory, settings.json, and launch.json
    vscode_dir = exp_dir / ".vscode"
    vscode_dir.mkdir(exist_ok=True)
    vscode_settings = {"python.defaultInterpreterPath": "${workspaceFolder}/.venv/bin/python"}
    (vscode_dir / "settings.json").write_text(json.dumps(vscode_settings, indent=4))
    (vscode_dir / "launch.json").write_text(json.dumps(LAUNCH_JSON, indent=4))
    print("Created .vscode/settings.json and .vscode/launch.json")

    # Create virtual environment
    print(f"Creating virtual environment with prompt '{experiment_name}'...")
    run_command(f"uv venv .venv --prompt {experiment_name}", cwd=exp_dir)

    # Sync dependencies
    print("Syncing dependencies...")
    run_command("uv sync", cwd=exp_dir)

    # Create empty files
    (exp_dir / "scratch.ipynb").touch()
    (exp_dir / "main.py").touch()
    print("Created scratch.ipynb and main.py")

    # Create data directory
    data_dir = exp_dir / "data"
    data_dir.mkdir(exist_ok=True)
    print("Created data/")

    # Update VS Code workspace file
    workspace_file = PROJECT_ROOT / "code-predictions.code-workspace"

    if workspace_file.exists():
        # Read existing workspace
        workspace_data = json.loads(workspace_file.read_text())

        # Add new folder entry
        new_folder = {"path": f"experiments/{exp_dir_name}"}

        # Initialize folders list if it doesn't exist
        if "folders" not in workspace_data:
            workspace_data["folders"] = []

        # Add the new folder if it's not already there
        if new_folder not in workspace_data["folders"]:
            workspace_data["folders"].append(new_folder)

            # Write back the updated workspace
            workspace_file.write_text(json.dumps(workspace_data, indent=4))
            print(f"Added project to workspace: {workspace_file}")
        else:
            print(f"Project already in workspace: {workspace_file}")
    else:
        print(f"Warning: Workspace file not found: {workspace_file}")

    # Write the experiment path to a temporary file for the shell wrapper
    # This allows the shell function to cd to the correct directory
    Path("/tmp/experiment_path.txt").write_text(str(exp_dir))

    print(f"\n✅ Successfully created experiment '{experiment_name}' at {exp_dir}")


if __name__ == "__main__":
    main()
