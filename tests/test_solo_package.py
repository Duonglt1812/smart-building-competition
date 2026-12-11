"""Offline package integrity and exact local/packaged policy agreement."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

from solo_package import build_bundle


def test_offline_notebook_loads_exact_candidate(tmp_path):
    out = tmp_path / "bundle"
    manifest = build_bundle(out, "b")
    with zipfile.ZipFile(out / "solo_policy.zip") as archive:
        for name, digest in manifest["files"].items():
            assert hashlib.sha256(archive.read(name)).hexdigest() == digest
    notebook = json.loads((out / "solo_policy.ipynb").read_text(encoding="utf-8"))
    bootstrap = "".join(notebook["cells"][1]["source"])
    root = Path(__file__).resolve().parents[1]
    # A fresh process proves bootstrap works without already imported local modules.
    check = '''
from smart_buildings.baselines.solo_policy import make_policy
from smart_buildings.evaluate import load_hybrid_environment, create_building_meta_data
import numpy as np
cfg = pathlib.Path(ROOT) / 'smart_buildings/training_scenarios/building_train_1/fairbanks_1'
os.chdir(ROOT)
env = load_hybrid_environment(cfg / 'config.gin')
meta = create_building_meta_data(env, cfg)
obs, _ = env.reset()
local = make_policy(meta, env.action_spec(), 'b')
packed = TransferPolicy(meta, env.action_spec())
assert pathlib.Path(sys.modules['smart_buildings.baselines.solo_policy'].__file__).is_relative_to(target)
for step in range(32):
    a, b = local.get_action(obs), packed.get_action(obs)
    for key in a:
        np.testing.assert_array_equal(a[key], b[key])
    obs, _, _, _, _ = env.step(a)
print('packaged/local actions identical')
'''
    script = f"import os\nROOT = {str(root)!r}\n" + bootstrap + check
    script_path = tmp_path / "check_notebook.py"
    script_path.write_text(script, encoding="utf-8")
    env = {**os.environ, "MPLCONFIGDIR": str(tmp_path / "mpl")}
    result = subprocess.run([sys.executable, str(script_path)], cwd=tmp_path,
                            text=True, capture_output=True, env=env)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "packaged/local actions identical" in result.stdout
    # Refuse cached competition modules: sys.path alone cannot replace them.
    stale = "import types\nsys.modules['smart_buildings'] = types.ModuleType('smart_buildings')\n"
    script_path.write_text("import sys\n" + stale + bootstrap, encoding="utf-8")
    stale_result = subprocess.run([sys.executable, str(script_path)], cwd=tmp_path,
                                  text=True, capture_output=True, env=env)
    assert stale_result.returncode != 0
    assert "Restart the kernel" in stale_result.stderr
