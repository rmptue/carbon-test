# Debug Checklist (CarbonTippingABM)

Use this when a scenario fails, outputs look wrong, or the dashboard freezes.

## A) Environment Sanity
- [ ] Activate virtual env.
- [ ] Confirm key packages are installed:
  - [ ] `numpy`, `pandas`, `scipy`, `mesa`, `matplotlib`, `openpyxl`
- [ ] Run:
  - [ ] `python -m carbontipping_abm.run --help`

## B) Data Sanity
- [ ] Verify required files exist in `data/`.
- [ ] Check CSV schema changes after renaming technologies (e.g., `PLTGU`, `PLTG`).
- [ ] Confirm year columns are numeric and consistent.
- [ ] Verify cap-intensity and MAC tables have valid non-empty values.

## C) Quick Model Smoke Tests
- [ ] Run single-year:
  - [ ] `python -m carbontipping_abm.run --start-year 2023 --final-year 2023 --run-full-horizon`
- [ ] Run near horizon edge:
  - [ ] `python -m carbontipping_abm.run --start-year 2049 --final-year 2050 --run-full-horizon`
- [ ] Confirm output files are generated in chosen output directory.

## D) Carbon Market Accounting Invariants
- [ ] Plant-level reconciliation holds:
  - [ ] `opening + free + bought - sold - surrendered = closing`
- [ ] Traded volume consistency:
  - [ ] sum(bought) ~= sum(sold) for plant-to-plant trades
- [ ] Check annual summary has:
  - [ ] `government_auction_volume_tco2`
  - [ ] `government_auction_revenue_usd`

## E) Dispatch + Feasibility
- [ ] Inspect:
  - [ ] `cek-InfeasibilitySummary.csv`
  - [ ] `cek-InfeasibilityDebug.csv`
- [ ] Confirm unmet demand is exported and non-negative.
- [ ] Confirm carbon adder appears in dispatch audit outputs.

## F) Dashboard Issues
- [ ] Launch:
  - [ ] `python -m carbontipping_abm.run --live-dashboard`
- [ ] If UI freezes:
  - [ ] verify heavy tasks run via background thread/subprocess
  - [ ] check tipping-study log file in `output/tipping-study/dashboard_tipping_study.log`
- [ ] If map looks empty:
  - [ ] confirm `cek-CarbonMarketLedger.csv` has trade rows for selected year
  - [ ] confirm region map cache exists in `data/geo/`

## G) Tipping Study Diagnostics
- [ ] Confirm run settings:
  - [ ] LHS samples
  - [ ] seeds per sample
  - [ ] active uncertainties
- [ ] Confirm generated outputs:
  - [ ] `tipping_run_summary.csv`
  - [ ] `tipping_yearly_series.csv`
  - [ ] `fig_robust_region_map.png`
  - [ ] `fig_renewable_share_band.png`
  - [ ] `fig_tornado_uncertainty.png`

## H) Pylance/Typing
- [ ] Run syntax check:
  - [ ] `python -m py_compile carbontipping_abm/model.py carbontipping_abm/dashboard_live.py carbontipping_abm/carbon_market.py carbontipping_abm/run.py`
- [ ] Resolve unused variables, callback signatures, and unknown-member warnings in changed sections.

## I) Root Cause Notes (for each bug)
- [ ] Symptom:
- [ ] First failing command/UI action:
- [ ] Data condition:
- [ ] Code location:
- [ ] Fix applied:
- [ ] Regression test added:
