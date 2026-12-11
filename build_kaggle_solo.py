"""Package unchanged candidate A using the group notebook's official server API."""
from pathlib import Path
import base64
import hashlib
import io
import json
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parent

SETUP = '''import os
import sys
from pathlib import Path
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[name] = "1"
os.environ.setdefault("MPLBACKEND", "Agg")
WORKING = Path("/kaggle/working")
WORKING.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(WORKING / ".matplotlib"))
os.chdir(WORKING)
COMPETITION_DATA_FOLDER = "/kaggle/input/competitions/neurips-2026-smart-buildings/"
if not (Path(COMPETITION_DATA_FOLDER) / "kaggle_evaluation/smart_buildings_inference_server.py").is_file():
    matches = sorted(Path("/kaggle/input").rglob("kaggle_evaluation/smart_buildings_inference_server.py"))
    if len(matches) != 1:
        raise RuntimeError("Add the neurips-2026-smart-buildings competition input; expected one official inference server: " + str(matches))
    COMPETITION_DATA_FOLDER = str(matches[0].parent.parent) + "/"
for folder in (COMPETITION_DATA_FOLDER, COMPETITION_DATA_FOLDER + "kaggle_evaluation"):
    if folder not in sys.path:
        sys.path.insert(0, folder)
# Same import as the supplied group Version 380937315.
from kaggle_evaluation import smart_buildings_inference_server
import importlib.metadata
for distribution in ("numpy", "scipy", "pandas", "numba", "gin-config", "opencv-python", "matplotlib"):
    try:
        print(distribution, importlib.metadata.version(distribution))
    except importlib.metadata.PackageNotFoundError:
        print(distribution, "distribution metadata unavailable; import checks below are authoritative")
import numpy as np
import scipy, pandas, numba, gin, cv2, matplotlib
from smart_buildings.smart_control.simulator import building_utils
assert callable(building_utils.construct_building_data_types)
print("Official runtime:", smart_buildings_inference_server.__file__)
'''

LOADER = '''import base64
import hashlib
import importlib.util
import io
import json
import zipfile

payload = base64.b64decode(PAYLOAD)
assert hashlib.sha256(payload).hexdigest() == PAYLOAD_SHA256, "Corrupt embedded bundle"
bundle = WORKING / "solo_candidate_a"
bundle.mkdir(exist_ok=True)
with zipfile.ZipFile(io.BytesIO(payload)) as archive:
    for name in archive.namelist():
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise RuntimeError("Unsafe bundle path")
    archive.extractall(bundle)
manifest = json.loads((bundle / "manifest.json").read_text())
assert manifest["candidate"] == "a" and manifest["enabled"] is True
for name, digest in manifest["files"].items():
    assert hashlib.sha256((bundle / name).read_bytes()).hexdigest() == digest, name

def load_frozen(name, file):
    spec = importlib.util.spec_from_file_location(name, file)
    if spec is None or spec.loader is None:
        raise ImportError(str(file))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module

# Replace only participant policy modules; retain the competition's simulator,
# reward and gateway. Do not search for arbitrary v3.2 datasets in /kaggle/input.
import smart_buildings.baselines
for module_name in ("g36_components", "online_sysid", "economic_mpc", "transfer_policy", "solo_policy"):
    loaded = load_frozen("smart_buildings.baselines." + module_name, bundle / (module_name + ".py"))
    print("[FROZEN]", module_name, hashlib.sha256((bundle / (module_name + ".py")).read_bytes()).hexdigest()[:16])
from smart_buildings.baselines.solo_policy import SoloPolicy
assert SoloPolicy.__module__ == "smart_buildings.baselines.solo_policy"
assert sys.modules[SoloPolicy.__module__].__file__ == str(bundle / "solo_policy.py")
print("SELECTED CANDIDATE: A, economic coasting enabled; NO S0 fallback selection")
'''

ADAPTER = '''class TransferPolicy(smart_buildings_inference_server.Policy):
    """Official adapter: forward unchanged candidate A actions, check the contract."""
    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec)
        self._impl = SoloPolicy(building_meta_data, action_spec, candidate="a", enabled=True)
        assert type(self._impl) is SoloPolicy
        assert self._impl.candidate == "a" and self._impl.solo_coast_enabled
        if not (self._impl.use_per_ahu_rls and self._impl._thermal_bank is not None
                and self._impl.use_economic_mpc and self._impl._economic_planner is not None):
            raise RuntimeError("Candidate A requires active per-AHU RLS and economic planner")
        self._spec = action_spec
        (WORKING / "solo_submission_audit.json").write_text(json.dumps({
            "candidate": self._impl.candidate, "enabled": self._impl.solo_coast_enabled,
            "source_commit": manifest["source_commit"], "files": manifest["files"],
            "policy_config": self._impl.cfg.to_dict(),
            "economic_config": self._impl._economic_planner.cfg.to_dict(),
            "continuous_shape": list(action_spec["continuous_action"].shape),
            "discrete_shape": list(action_spec["discrete_action"].shape),
        }, indent=2))

    def reset(self):
        self._impl.reset()

    def get_action(self, obs):
        action = self._impl.get_action(obs)
        for name in ("continuous_action", "discrete_action"):
            value = action[name]
            spec = self._spec[name]
            if (value.shape != spec.shape or value.dtype != spec.dtype
                    or not np.isfinite(value).all()
                    or np.any(value < spec.low) or np.any(value > spec.high)):
                raise RuntimeError("Candidate A returned invalid " + name)
        # No clipping, sanitizing or action mixing after the estimator update.
        return action
'''

RUN = '''# Exact API supplied from group notebook Version 380937315.
# The official gateway runs the simulator and writes the real submission.
smart_buildings_inference_server.SmartBuildingsInferenceServer(TransferPolicy).run(
    competition_data_folder=COMPETITION_DATA_FOLDER,
)
if not os.environ.get("KAGGLE_IS_COMPETITION_RERUN"):
    output = WORKING / "submission.parquet"
    if not output.is_file():
        raise RuntimeError("Official gateway did not produce /kaggle/working/submission.parquet; inspect gateway logs before submitting")
    import pyarrow.parquet as pq
    parquet = pq.ParquetFile(output)
    assert parquet.metadata.num_rows > 0, "Empty official submission"
    print("Official submission:", output, "rows:", parquet.metadata.num_rows)
    print(parquet.schema)
'''


def build(out=ROOT / "submission"):
    out.mkdir(exist_ok=True)
    files = {name + ".py": (ROOT / "smart_buildings/baselines" / (name + ".py")).read_bytes()
             for name in ("g36_components", "online_sysid", "economic_mpc", "transfer_policy", "solo_policy")}
    files.update({name: (ROOT / name).read_bytes() for name in ("LICENSE", "NOTICE")})
    manifest = {"candidate": "a", "enabled": True,
                "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                "group_reference": "duongtung1812/transferpolicy-notebook?scriptVersionId=380937315",
                "api_verified_from": "Group import/wrapper/server cells pasted by user in this conversation",
                "files": {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}}
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in files.items():
            archive.writestr(name, data)
        archive.writestr("manifest.json", json.dumps(manifest, indent=2))
    payload = buffer.getvalue()
    loader = "PAYLOAD = " + repr(base64.b64encode(payload).decode()) + "\nPAYLOAD_SHA256 = " + repr(hashlib.sha256(payload).hexdigest()) + "\n" + LOADER
    def cell(kind, source, ident):
        return {"cell_type": kind, "id": ident, "metadata": {}, "source": source.splitlines(keepends=True),
                **({"outputs": [], "execution_count": None} if kind == "code" else {})}
    notebook = {"nbformat": 4, "nbformat_minor": 5,
                "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
                "cells": [cell("markdown", "# Solo candidate A — frozen economic coasting\nCPU; Internet OFF. Add only competition data. All participant policy code is embedded.\nCandidate A is experimental: small training improvement, worse 7-day holdout; no Kaggle improvement is established.\nThe official gateway generates submission.parquet; this notebook never fabricates rewards or submission rows.\n", "intro"),
                          cell("code", SETUP, "official-runtime"), cell("code", loader, "frozen-code"),
                          cell("code", ADAPTER, "official-policy"), cell("code", RUN, "gateway") ]}
    target = out / "kaggle_solo_submission.ipynb"
    target.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
    (out / "solo_candidate_a.zip").write_bytes(payload)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(target)
    return target


if __name__ == "__main__":
    build()
