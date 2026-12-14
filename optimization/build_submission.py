"""Build a self-contained Kaggle submission notebook from checked-out policy modules."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


BASELINES = Path(__file__).resolve().parents[1] / "smart_buildings" / "baselines"
MODULES = (
    "g36_components",
    "online_sysid",
    "economic_mpc",
    "adaptive_mpc_v4",
    "transfer_policy",
)


def code_cell(name: str, source: str) -> dict[str, Any]:
    """Create a Jupyter nbformat v4 code cell dictionary."""
    return {
        "id": name,
        "cell_type": "code",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


def build_notebook() -> dict[str, Any]:
    """Assemble the standalone Kaggle notebook dictionary from baseline sources."""
    cells = [
        code_cell(
            "setup",
            """from pathlib import Path
import sys

competition = Path("/kaggle/input/competitions/neurips-2026-smart-buildings")
sys.path.insert(0, str(competition))
sys.path.insert(0, str(competition / "kaggle_evaluation"))
from kaggle_evaluation import smart_buildings_inference_server
import smart_buildings.baselines

policy_dir = Path.cwd() / "adaptive_mpc_v4_policy"
policy_dir.mkdir(exist_ok=True)
""",
        )
    ]
    for name in MODULES:
        source = (BASELINES / f"{name}.py").read_text(encoding="utf-8")
        cells.append(code_cell(name, f"%%writefile adaptive_mpc_v4_policy/{name}.py\n" + source))

    cells.append(
        code_cell(
            "serve",
            """import importlib.util


def load_policy_module(name):
    qualified = f"smart_buildings.baselines.{name}"
    file_path = policy_dir / f"{name}.py"
    spec = importlib.util.spec_from_file_location(qualified, file_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load module spec for {qualified} from {file_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[qualified] = module
    spec.loader.exec_module(module)
    setattr(smart_buildings.baselines, name, module)
    return module


"""
            + f"for name in {MODULES!r}:\n    load_policy_module(name)\n"
            + """
from smart_buildings.baselines.transfer_policy import TransferPolicy


class CompetitionPolicy(smart_buildings_inference_server.Policy):
    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec)
        self.controller = TransferPolicy(building_meta_data, action_spec)

    def get_action(self, obs):
        return self.controller.get_action(obs)


smart_buildings_inference_server.SmartBuildingsInferenceServer(CompetitionPolicy).run(
    competition_data_folder=str(competition) + "/"
)
""",
        )
    )
    return {
        "cells": cells,
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
    }


def main() -> None:
    """Parse CLI arguments and write the packaged submission notebook to disk."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Destination .ipynb notebook path.")
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(build_notebook(), indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()

