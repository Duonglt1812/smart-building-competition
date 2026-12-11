"""Offline notebook tests. The Policy/server stand-in tests API wiring only.

The real hosted gateway and its parquet schema require the Kaggle runtime.
Actions below use the actual simulator, actual metadata, and unchanged policy.
"""
import json
from pathlib import Path
import subprocess
import sys

from build_kaggle_solo import ADAPTER, RUN, build

ROOT = Path(__file__).resolve().parents[1]


def test_embedded_notebook_offline_actions_and_api(tmp_path):
    notebook = json.loads(build(tmp_path).read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), cell["id"], "exec")
    loader = "".join(notebook["cells"][2]["source"])
    script = '''import socket, sys, json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from smart_buildings.baselines.solo_policy import SoloPolicy as LocalSolo
from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment
def no_network(*args, **kwargs):
    raise AssertionError("Network is disabled during notebook loading and inference")
socket.socket = no_network
socket.create_connection = no_network
class ContractPolicy:
    def __init__(self, building_meta_data, action_spec):
        pass
class ServerInvoked(Exception): pass
class ContractServer:
    def __init__(self, policy_class):
        assert issubclass(policy_class, ContractPolicy)
    def run(self, *, competition_data_folder):
        assert competition_data_folder == '/official/competition/'
        raise ServerInvoked()
smart_buildings_inference_server = SimpleNamespace(Policy=ContractPolicy, SmartBuildingsInferenceServer=ContractServer)
WORKING = Path(WORK_DIR)
'''
    tail = '''
import hashlib
for name, digest in manifest['files'].items():
    if name.endswith('.py'):
        original = Path(ROOT_DIR) / 'smart_buildings/baselines' / name
        assert hashlib.sha256(original.read_bytes()).hexdigest() == digest
for weather in ('fairbanks_1', 'phoenix_5'):
    cfg = Path(ROOT_DIR) / 'smart_buildings/training_scenarios/building_train_1' / weather
    env = load_hybrid_environment(cfg / 'config.gin')
    env.metrics_path = None
    meta = create_building_meta_data(env, cfg)
    spec = env.action_spec()
    obs, _ = env.reset()
    local, packaged = LocalSolo(meta, spec, candidate='a'), TransferPolicy(meta, spec)
    assert packaged._impl.candidate == 'a' and packaged._impl.solo_coast_enabled
    for step in range(288):
        expected, actual = local.get_action(obs), packaged.get_action(obs)
        for key in expected:
            np.testing.assert_array_equal(expected[key], actual[key])
        obs, _, _, _, _ = env.step(actual)
    packaged.reset()
    fresh = LocalSolo(meta, spec, candidate='a')
    expected, actual = fresh.get_action(obs), packaged.get_action(obs)
    for key in expected:
        np.testing.assert_array_equal(expected[key], actual[key])
    env.close()
COMPETITION_DATA_FOLDER = '/official/competition/'
try:
    exec(RUN_CODE)
except ServerInvoked:
    print('API contract invoked; actual hosted server/parquet NOT tested locally')
else:
    raise AssertionError('server not called')
audit = json.loads((WORKING / 'solo_submission_audit.json').read_text())
assert audit['candidate'] == 'a' and audit['enabled']
print('576 real simulator actions identical; reset, imports, source hashes and candidate A verified offline')
'''
    driver = tmp_path / "verify.py"
    driver.write_text(f"WORK_DIR={str(tmp_path)!r}\nROOT_DIR={str(ROOT)!r}\nRUN_CODE={RUN!r}\n" + script + loader + ADAPTER + tail, encoding="utf-8")
    result = subprocess.run([sys.executable, str(driver)], cwd=ROOT, text=True, capture_output=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "576 real simulator actions identical" in result.stdout
    assert "actual hosted server/parquet NOT tested locally" in result.stdout
