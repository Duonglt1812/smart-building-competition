"""Do not promote a lower mean at the expense of the requested tail objective."""
import json

import pytest

from solo_report import compare


def test_lower_mean_with_worse_tail_is_rejected(tmp_path):
    for candidate, losses in (("s0", [1., 1., 1., 10.]), ("a", [0., 0., 0., 12.])):
        for index, loss in enumerate(losses):
            row = {"candidate": candidate, "scenario": f"building_train_1/scenario_{index}",
                   "loss": loss, "steps": 2016, "seed": 17321,
                   "initial_observation_sha256": "same", "scenario_config_sha256": "same",
                   "flags": {}, "comfort": 0., "energy": loss, "carbon": 0.,
                   "action_mean_ms": .5, "max_zone_deviation_k": 0.,
                   "max_occupied_zone_deviation_k": 0., "severe_zone_steps": 0,
                   "severe_occupied_zone_steps": 0}
            path = tmp_path / candidate / "building_train_1" / f"scenario_{index}" / "summary.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(row), encoding="utf-8")
    _, report = compare([tmp_path])
    assert report["a"]["mean_loss"] < report["s0"]["mean_loss"]
    assert report["a"]["J"] > report["s0"]["J"]
    assert not report["a"]["passes_screen"]
    altered = tmp_path / "a/building_train_1/scenario_0/summary.json"
    row = json.loads(altered.read_text())
    row["steps"] = 288
    altered.write_text(json.dumps(row), encoding="utf-8")
    with pytest.raises(ValueError, match="Unmatched steps"):
        compare([tmp_path])
