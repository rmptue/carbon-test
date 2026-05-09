# Dashboard Operation README

## 1. Purpose
This guide explains how to run and use the live dashboard for:
- single scenario simulation,
- tipping-study batch runs,
- right-panel thesis indicators and exported outputs.

## 2. Prerequisites
- Python virtual environment with project dependencies installed.
- Working directory set to the repository root.

## 3. Launch Dashboard (Terminal)
Use this command from repository root:

```bash
python -m carbontipping_abm.run --live-dashboard
```

If you use PowerShell and a local venv:

```powershell
.\.venv\Scripts\Activate.ps1
python -m carbontipping_abm.run --live-dashboard
```

## 4. Core Workflow
1. Set policy/design sliders and uncertainty multipliers in the left panel.
2. Click `Run Scenario` for a single full-horizon simulation.
3. Review:
   - transition charts,
   - carbon market charts,
   - system indicators,
   - right-panel research question answers.
4. For batch evidence, configure tipping-study controls and click `Run Tipping Study`.

## 5. Tipping Study in Dashboard
- Progress is parsed from subprocess log markers:
  - `[RUNNING]` for startup/task launch
  - `[PROGRESS]` for completed tasks
- The dashboard writes a live log file inside the selected tipping output folder.
- Right-panel export files are produced automatically at completion.
- ETS mode is controlled by checkbox:
  - `Disable carbon pricing entirely (ETS OFF)` checked => run with `--no-enable-carbon-market`
  - unchecked => run with `--enable-carbon-market`
- Series folder names encode ETS mode:
  - `ets0` means ETS OFF
  - `ets1` means ETS ON

## 6. Main Output Locations
- Scenario outputs:
  - `output/cek-NationalResults.csv`
  - `output/cek-RegionalResults.csv`
  - `output/cek-CompactSummary.csv`
  - `output/run-config.json`
- Tipping-study outputs:
  - `output/tipping-study/<series_folder>/tipping_run_summary.csv`
  - `output/tipping-study/<series_folder>/right_panel_rq_eoi_by_run.csv`
  - `output/tipping-study/<series_folder>/right_panel_rq_eoi_by_policy.csv`
  - `output/tipping-study/<series_folder>/right_panel_answers_summary.md`

## 6.1 ETS ON/OFF run matrix (tipping study)
| Mode | Checkbox | Carbon market price/compliance channels | Dispatch/expansion/reliability | Typical folder token |
|---|---|---|---|---|
| ETS ON | unchecked | Active | Active | `ets1` |
| ETS OFF | checked | Inactive (expected near-zero carbon-price/compliance feedback) | Active | `ets0` |

Thesis control convention:
- Use policy case `no_psam_weak_benchmark` with `ETS OFF` (`ets0`) as the ETS-off null baseline.
- The same policy case with `ETS ON` is a weak-policy package, not an ETS-off null.

## 7. Worker and stability behavior
- On Windows tipping-study runs, requested `parallel_workers` are capped to `4` for stability.
- Dashboard tipping subprocess also uses:
  - `--max-queued-futures-per-worker 1`
  - Thread caps in environment: `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`
- Dashboard default tipping overrides for memory stability:
  - `--no-use-prebuilt-availability-schedule`
  - `--no-enable-stochastic-outage-overlay`
  - `--enable-annual-availability-variance`

## 8. Useful CLI Variants (Without Dashboard)
Run tipping study directly from CLI:

```bash
python -m carbontipping_abm.run --run-tipping-study
```

Run right-panel-only tipping outputs (faster exports):

```bash
python -m carbontipping_abm.run --run-tipping-study --tipping-right-panel-only
```

## 9. Troubleshooting
- Dashboard does not start:
  - confirm you are at repository root,
  - confirm venv is activated,
  - run `python -m py_compile carbontipping_abm/dashboard_live.py`.
- Tipping progress appears stuck at 0-1%:
  - first worker bootstrap can take several minutes on large settings,
  - check the tipping log in output folder for `[RUNNING]`/`[PROGRESS]` lines.
- Memory pressure during tipping study:
  - reduce `lhs_samples` or `seeds_per_sample`,
  - keep `parallel_workers` low,
  - keep fast-mode toggles enabled where appropriate.
