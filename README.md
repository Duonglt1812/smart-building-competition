# Adaptive MPC v4 for NeurIPS 2026 Smart Buildings

This repository contains the building-agnostic HVAC control implementation developed for the [NeurIPS 2026 Smart Buildings Competition](https://www.kaggle.com/competitions/neurips-2026-smart-buildings/). One controller generalizes across arbitrary commercial building floor plans, air handler counts, zone assignments, and 30-day weather regimes while minimizing occupant comfort regret, energy cost, and carbon emissions with weights `0.6`, `0.2`, and `0.2`.

By default, `TransferPolicy` delegates control to `AdaptiveMPCV4Policy` in `smart_buildings/baselines/adaptive_mpc_v4.py`. Passing any parameter from the prior ASHRAE Guideline 36 supervisory stack automatically selects the backward-compatible Guideline 36 controller with online recursive least squares identification and analytical economic planning.

## Repository layout

| Path | Role |
|---|---|
| `smart_buildings/baselines/adaptive_mpc_v4.py` | Per-zone 6-parameter RLS estimator, 4-parameter departure observer, Numba sequence optimization kernels, `Settings`, `VARIANTS`, and `ZonePolicy` |
| `smart_buildings/baselines/transfer_policy.py` | Entry point `TransferPolicy` routing to `AdaptiveMPCV4Policy` by default with automatic fallback to the Guideline 36 controller |
| `smart_buildings/baselines/g36_components.py` | `PolicyConfig`, ASHRAE Guideline 36 `SupervisoryStateMachine`, and `LocalScheduleClock` |
| `smart_buildings/baselines/online_sysid.py` | Episode-level `OnlineThermalRLS` and vectorized `PerAHUThermalBank` |
| `smart_buildings/baselines/economic_mpc.py` | Analytical TOU tariff and carbon planner `GreyBoxEconomicPlanner` |
| `smart_buildings/smart_control/` | Competition simulator, reward functions, protobuf parsers, and environment utilities |
| `smart_buildings/training_scenarios/` | Thirty training scenarios spanning 6 buildings across 5 weather stations at 5-minute steps |
| `optimization/` | Offline Optuna TPE and CMA-ES parameter tuning pipeline plus `build_submission.py` Kaggle notebook bundler |
| `eval_parallel.py` | Parallel scenario rollout runner compatible with `score_leaderboard.py` |
| `score_leaderboard.py` | Computes leaderboard MAE against shipped reference returns in `baseline_returns.json` |
| `benchmarks/benchmark_per_ahu_rls.py` | Latency and isolation benchmark for `PerAHUThermalBank` |
| `docs/` | Technical specification `ADAPTIVE_MPC_V4.md` and `TV2_V31_HANDOFF.md` |
| `tests/` | Unit and simulator integration test suites across five test modules |
| `.github/workflows/ci.yml` | GitHub Actions CI verifying compilation, notebook bundling, and `pytest tests/ -q` |

## Controller versions on main

| Version | Merge reference | Modules | Implemented mechanisms |
|---|---|---|---|
| `v2.0` | Merge `faae39a` | `g36_components.py`, `transfer_policy.py` | ASHRAE Guideline 36 supervisory state machine, PI anti-windup, and 200 Pa trim and respond |
| `v2.1` | PR `#1` | `g36_components.py`, `transfer_policy.py` | Economizer cooling, TOU pre-cool, rate-safe HWS reset, and `reduceat` NumPy vectorization |
| `v2.2` | PR `#2` | `online_sysid.py`, `transfer_policy.py` | Global `OnlineThermalRLS` preconditioning and `LocalScheduleClock` timezone alignment |
| `v2.3` | PR `#3` | `g36_components.py`, `transfer_policy.py` | Cooling coast fix, end-of-day tank thermal bleed, and weekend deep setback |
| `v3.0` | PR `#4` | `optimization/`, `transfer_policy.py` | Offline Optuna TPE and CMA-ES CVaR tuning pipeline and tuned `PolicyConfig` defaults |
| `v3.1` | PR `#5` | `online_sysid.py`, `transfer_policy.py` | Vectorized `PerAHUThermalBank` with independent per-AHU wake-up and prior sharing |
| `v3.2` | PR `#6` | `economic_mpc.py`, `transfer_policy.py` | Analytical `GreyBoxEconomicPlanner` balancing comfort bounds against TOU electricity and carbon |
| `v4` | PR `#7` | `adaptive_mpc_v4.py`, `transfer_policy.py`, `build_submission.py` | Dual-model zone identification, arrival and departure vacancy observer, and 3-stage branch-and-bound MPC |

## Reference baselines and evaluation metric

Every simulation step produces a non-positive reward summing comfort regret, energy cost, and carbon emissions with weights `0.6`, `0.2`, and `0.2`. The competition metric averages the absolute per-step mean reward across scenarios against an ideal target of zero, so lower values are better. Every shipped episode runs for 8,640 five-minute steps covering 30 days with no warm-up window, and returns taken at shorter step counts are not comparable.

The shipped `baseline_returns.json` records four reference baselines evaluated over all 30 training scenarios at 8,640 steps.

| Baseline key | 30-scenario MAE | Description |
|---|---|---|
| `bang_bang` | `0.22520` | Per-AHU on/off switching around the comfort band |
| `pid` | `0.06736` | Proportional air control with effort-scaled fan static pressure |
| `fixed_setpoint` | `0.06592` | Constant 24-hour comfort band without unoccupied setback |
| `pid_water` | `0.05414` | Proportional air control with modulating reheat and demand-driven HWS reset |

A fifth key `all_off` runs no HVAC equipment for unconditioned reference diagnostics. Full 30-scenario evaluation of `transfer` is not committed as static numbers in this repository and is reproduced locally with `eval_parallel.py` and `score_leaderboard.py`.

## Quickstart

Install dependencies with `uv` or `pip`.

```bash
uv sync --frozen --python 3.12 --extra dev
uv pip install -r optimization/requirements.txt
```

Compile-check the modified modules and run the unit and simulator integration suite with single-threaded BLAS.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pytest tests/ -q
```

Evaluate a policy on one scenario or run all 30 training scenarios in parallel and score against `baseline_returns.json`.

```bash
python -m smart_buildings.evaluate --policies transfer --buildings building_train_1 --weathers fairbanks_1 --steps 288
python eval_parallel.py --policy transfer --results-dir results/eval_8640 --steps 8640 --workers 6
python score_leaderboard.py results/eval_8640 --policy transfer --expect 30
```

Build a self-contained nbformat 4 Kaggle submission notebook bundling all five baseline controller modules.

```bash
python optimization/build_submission.py submission_v4.ipynb
```

## Technical documentation

- [docs/ADAPTIVE_MPC_V4.md](docs/ADAPTIVE_MPC_V4.md) documents the 6-parameter per-zone RLS model, physical constants, `Settings` dependency invariants, `VARIANTS` flags, `TransferPolicy` routing rules, operational limits, and verified branch test outputs.
- [docs/TV2_V31_HANDOFF.md](docs/TV2_V31_HANDOFF.md) specifies the API contract, physical units, and normalization bounds of `PerAHUThermalBank`.
- [optimization/README.md](optimization/README.md) describes the offline Optuna and CMA-ES hyperparameter optimization workflow.

## Competition task contract and scenario generation

For a building with `K` air handling units and `V` zones, each control policy implements `Policy(building_meta_data, action_spec)` and `get_action(obs)` returning two arrays.

- `discrete_action` with shape `K + 1` and values in `{0, 1}` switches the `K` AHUs and the central hot-water pump.
- `continuous_action` with shape `3K + 2 + 2V` normalized to `[-1, 1]` sets interleaved per-AHU supply air temperature, static pressure, and recirculation fraction, followed by HWS supply water temperature, differential pressure head, and per-zone VAV damper and reheat valve positions.
- Policies must read indices from `building_meta_data["temp_indices"]`, `["pressure_indices"]`, `["recirculation_indices"]`, `["water_indices"]`, and `["zone_action_indices"]` because `0.0` maps to mid-range actuation rather than equipment off.
- Simulator constraints enforce a minimum 200 Pa static pressure on running AHUs, a maximum 70% recirculation fraction, and a minimum 10% zone damper opening.

Additional procedural buildings and scenarios can be generated and checked locally.

```bash
python -m smart_buildings.run_floor_generator --start-seed 500 --count 10
python -m smart_buildings.run_scenario_generator --buildings building_0500 building_0501 --weathers fairbanks_1 phoenix_6
python -m smart_buildings.run_environment --building building_0500 --weather fairbanks_1
python check_scales.py
```

## License and attribution

Licensed under the Apache License 2.0 in `LICENSE`. Built on Google's open-source Smart Buildings Simulator described in `NOTICE`.
