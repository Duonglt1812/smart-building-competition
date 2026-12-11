# Personal economic action control

Current requirements: `../context.md` in the enclosing workspace. This file is
an implementation/experiment note, not the team's roadmap.

Frozen base: `main` at `c3aaa291888149f71a4e0523c34acbdba6e46b01` (merge v3.2).
Development branch: `solo/top150-v32`. The checkout was clean at the start.
No remote push or Kaggle submission has been performed.

Inherited: TransferPolicy, G36/FSM, per-AHU online RLS, GreyBoxEconomicPlanner,
HWS reset/bleed, simulator, metadata and official reward. Apache-2.0 LICENSE and
NOTICE remain in the offline bundle.

Personal contribution: `SoloPolicy` and a 21-line controller extension before
coasting/action emission, with unchanged default behavior. A projects each
zone's passive RLS dynamics for two steps and uses the worst adverse drift to
reserve headroom. It requires locally ready, valid coefficients and falls back
to v3.2 when unavailable. All existing on/off, occupancy, preconditioning,
frost, low-flow and emergency gates remain in the inherited controller. B only
changes the three EconomicPlannerConfig fields specified in context. H/W test
`PolicyConfig.hws_min_frac=0.55/0.95` against the actual base 0.75, reusing water
pressure matching and the unchanged >1.5 K emergency 350 K target. Four main
candidates were measured; no A+B combination was run because B lost.

Rollback: instantiate `TransferPolicy` directly, `make_policy(..., 's0')`, or
`SoloPolicy(..., candidate='a', enabled=False)`. The default SoloPolicy candidate
is s0 until a version qualifies. No action is rewritten after RLS recording.

Environment: original `.venv` was Python 3.14 with missing simulator packages.
A separate `.venv-solo` uses Python 3.12.13 and dependencies pinned by the
unchanged `pyproject.toml`. It does not replace the original environment.

Run from this repository directory in PowerShell:

```powershell
.\.venv-solo\Scripts\python.exe -m pytest tests/test_solo_policy.py tests/test_solo_package.py tests/test_solo_report.py tests/test_economic_mpc.py tests/test_online_rls.py -q -p no:cacheprovider --disable-warnings
.\.venv-solo\Scripts\python.exe solo_eval.py --phase smoke --candidates s0 a b --steps 288 --workers 4
.\.venv-solo\Scripts\python.exe solo_eval.py --phase screening --candidates s0 a b --steps 2016 --workers 4
.\.venv-solo\Scripts\python.exe solo_eval.py --phase screening --candidates h w --steps 2016 --workers 4
.\.venv-solo\Scripts\python.exe solo_eval.py --phase holdout --candidates s0 a --steps 2016 --workers 3
.\.venv-solo\Scripts\python.exe solo_eval.py --phase holdout --scenarios building_train_8/fairbanks_8 building_train_8/phoenix_4 building_train_7/singapore_6 --candidates s0 w --steps 8640 --workers 4
```

`solo_eval.py` uses the unchanged official environment and reward, validates raw
actions, reads occupied-zone deviation from RewardInfo without querying the
occupancy RNG, and measures policy and simulator time separately. Each output
directory must be fresh. Scenario seeds from gin are unchanged, the Python/NumPy
seed is 17321, and paired initial observation hashes must match. Manifests include
the source hash, baseline SHA, flags, exact configs, scenario and horizon. Mean
loss is negative mean official reward. `comfort` currently records the raw
normalized productivity regret (nonpositive), so its loss contribution is
`-0.6 * comfort`; energy/carbon contributions are positive `0.2 * component`.
CVaR20 is the mean of ceil(0.2*n) worst scenarios; J = mean + 0.25*CVaR20.
Guard checks include all-zone and occupied-zone severe counts and maxima. Newer
runs additionally preserve severe-zone identities. This is a conservative
screen; the early 7-day runs do not identify the exact timestamps/zones of every
severe event. Raw summaries and source snapshots stay under `results/solo/`.

The first day in the cold/hot smoke has no occupied zone-steps. Equality in that
smoke verifies execution/shape/finiteness, not occupied control performance.
The 7-day screen includes occupied days. Holdout uses scenarios in a building
excluded from screening; no tuning should follow examination of holdout data.

No original Kaggle notebook is present in this checkout. `solo_package.py`
builds an offline notebook and zip with a SHA-256 manifest of every bundled
source and a `solo_submission.TransferPolicy(metadata, action_spec)` entrypoint
using the same factory as local evaluation. Tests execute its bootstrap in a
fresh process and compare action outputs. Connection to the competition's
scoring notebook, current quota/runtime limits and public score/rank still
require the supplied Kaggle workflow. A policy bundle alone is not a scored
Kaggle submission. The public baseline 0.01137 is user-provided; local loss
must not be converted into a claimed Kaggle score.

## Measured evidence, 11 December 2026 (Vietnam time)

121 tests passed in the final personal/planner/RLS test command. Six focused
existing controller guards also passed (v3.2 integration, on/off and frost).
The frozen SHA's TransferPolicy and current s0 produced exactly equal actions
on occupied replay. The disabled A flag also matched s0, and reset matched a
fresh instance. Raw action validation rejects wrong shape/dtype, NaN/Inf and
out-of-spec continuous/discrete values. RLS final-effort alignment is tested.

Official evaluator cross-check: building_train_2/singapore_1, 2016 steps, s0
loss **0.004586284641326139**, exactly equal in both `eval_parallel.py` and
`solo_eval.py` (difference 0.0). No official evaluator/reward changes were made.

All four candidates passed 288-step cold/hot smoke. The smoke loss mean was
0.0012041518995020953 for every variant and s0, with no invalid actions.

Matched screening: building_train_1/fairbanks_1, building_train_1/phoenix_5,
building_train_2/denver_8, building_train_2/singapore_1; 2016 steps each:

- S0 mean 0.01657930577, CVaR20 0.04268888176, J 0.02725152621.
- A mean 0.01653669047, improvement 0.2570%, J 0.02720891091; comfort guard passed.
- B mean 0.01667573273, deterioration 0.5816%; rejected.
- H mean 0.01694537527, deterioration 2.2080%; rejected.
- W mean 0.01651000479, improvement 0.4180%, J 0.02712873947. One additional
  unoccupied zone-step above 5 K in Denver (2541 versus 2540) fails the strict
  severe-count guard even though its maximum deviation was slightly lower.

No candidate passed the 1% screening floor. S0/A/W average get_action time in
the screen was 0.677/0.762/0.691 ms, respectively, on this machine under parallel
simulation. These timings do not establish Kaggle's notebook runtime.

A's untouched 7-day holdout (building_train_4: fairbanks_4, phoenix_8,
singapore_3) was worse: S0 0.003506736292 versus A 0.003522137258 (+0.4392%).
Both had zero occupied zone-steps above 5 K, maximum occupied deviation 1.8633 K.
A is retained as experimental code, not promoted. It was not tuned on holdout.

W's final 30-day holdout uses buildings 7/8, not previously used for candidate
selection. No parameter changes will follow examination of that holdout.
The final outcome is recorded after completion below.
