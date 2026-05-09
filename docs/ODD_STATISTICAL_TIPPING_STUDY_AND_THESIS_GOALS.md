# ODD: Statistical Design, Tipping Study Process, and Thesis Goals

## Terminology Lock (Shared Across ODDs)
- `ETS ON`: carbon-market/compliance feedback active.
- `ETS OFF`: no carbon-market/compliance feedback; dispatch/expansion/reliability still active.
- Outcome fields: `success_raw_tipping`, `reliability_pass`, `success` (same definitions as the integrated ODD handbook).
- EOI basis fields: `calibration_basis=pre_max_ets_off_null_q95`, `level_gate_basis=pre_max_scenario`.

## 1. Thesis goals mapped to measurable model outputs

### Goal G1: Detect early transition opportunities
Operational indicators:
- EOI trend metrics (`tau_ac_re_share`, `tau_var_re_share`)
- Carbon pressure and burden (`carbon_pressure_proxy_usd_tco2`, `effective_compliance_burden_usd_mwh`)
- Instability/stress signals (`stress_*` columns)

### Goal G2: Identify whether and when tipping occurs
Primary outputs:
- `success_raw_tipping`
- `tipping_year`
- `success` (reliability-gated)

### Goal G3: Compare policy leverage and robustness
Primary outputs:
- `tipping_policy_summary.csv` aggregate probabilities and timing
- `graph_values_robust_region_map.csv` and `fig_robust_region_map.png`
- cumulative package outputs when multiple series are combined

## 2. Statistical experiment design

### 2.1 Policy-case IDs and 2x2 structure
The implementation still uses a 2x2 package structure (benchmark stringency x PSAM on/off), but interpretation depends on ETS mode.

Structural package cases:
- weak benchmark + PSAM off
- weak benchmark + PSAM on (`psam_only` under weak benchmark switch)
- strong benchmark + PSAM off
- strong benchmark + PSAM on

Implemented case names:
- `no_psam_weak_benchmark`
- `strong_benchmark_only`
- `psam_only`
- `strong_benchmark_psam`

### 2.1b ETS mode as an orthogonal design switch
The tipping-study launcher supports two ETS modes with the same policy-case labels:
- `ETS ON` (`enable_carbon_market=True`)
- `ETS OFF` (`enable_carbon_market=False`)

In dashboard runs, series-folder names encode this explicitly:
- `ets1` => ETS ON
- `ets0` => ETS OFF

When ETS is OFF, policy labels still structure benchmark/PSAM settings, but carbon-price/compliance feedback channels are inactive.

Thesis control convention:
- The thesis “ETS-off null control” is `no_psam_weak_benchmark` under `ETS OFF` (`ets0`).
- Keep this control definition fixed when calibrating EOI thresholds for thesis claims.
- The same case ID under `ETS ON` is a weak-policy package, not an ETS-off null.

### 2.2 Uncertainty design (LHS)
A Latin Hypercube matrix `U in [0,1]^{N x 4}` is generated.
For each dimension `d`, level index is:

$$
\ell_d = \min(\lfloor 3U_d \rfloor, 2)
$$

Mapped levels:
- Demand multiplier: `{0.75, 1.00, 1.25}`
- Fuel multiplier: `{0.75, 1.00, 1.25}`
- Renewable-return multiplier: `{0.75, 1.00, 1.25}`
- Learning multiplier: `{1.25, 1.00, 0.75}` with labels `{slow, central, fast}`

### 2.3 Seed and replicate structure
Run seed formula:

$$
seed_{run}=rng\_seed + 100\cdot sample\_idx + seed\_idx
$$

Total runs:

$$
N_{runs} = N_{LHS}\cdot N_{seeds}\cdot N_{policy\_cases}
$$

## 3. Tipping endpoint and gate logic

### 3.1 Sustained tipping endpoint
Tipping year is first year of a 3-year run where renewable share >= 0.5:

$$
T = \min\{y : RE\_share_y\ge0.5 \land RE\_share_{y+1}\ge0.5 \land RE\_share_{y+2}\ge0.5\}
$$

If no such run, tipping is not detected.

### 3.2 Reliability-gated success

$$
success\_raw\_tipping = \mathbb{1}[T\ \text{exists}]
$$

$$
reliability\_pass = \mathbb{1}[\text{no RM fail rows}]
$$

$$
success = success\_raw\_tipping\cdot reliability\_pass
$$

Strict fail definition uses reliability matrix rows where `reserve_margin_post_status` starts with `below`.

### 3.3 Fast-mode semantics
When reliability recording is skipped:
- `reliability_skipped = 1`
- `reliability_pass = NaN`
- `success = NaN`
- `success_raw_tipping` still computed

### 3.4 EOI trend definitions for `tau_ac_re_share` and `tau_var_re_share`
Let `m = eoi_window` and `N` be yearly series length.

Detrended residual for renewable share:

$$
r_y^{RE}=RE\_share_y-\widehat{RE\_share}^{trend}_y
$$

Rolling AC(1) and variance for each window end `w = m, ..., N`:

$$
AC_w^{RE}=
\begin{cases}
\mathrm{Corr}\!\left(r_{w-m+1:w-1}^{RE},\ r_{w-m+2:w}^{RE}\right), & \sigma(r_{w-m+1:w-1}^{RE})>0\ \land\ \sigma(r_{w-m+2:w}^{RE})>0\\
0, & \text{otherwise}
\end{cases}
$$

$$
VAR_w^{RE}=\mathrm{Var}\!\left(r_{w-m+1:w}^{RE}\right)\ \text{with }ddof=1
$$

Trend scores exported to `tipping_run_summary.csv`:

$$
\tau_{ac\_re\_share}=KendallTau\!\left(\{(t_w,AC_w^{RE})\}_{w=m}^{N}\right),\quad
\tau_{var\_re\_share}=KendallTau\!\left(\{(t_w,VAR_w^{RE})\}_{w=m}^{N}\right)
$$

Implementation defaults/guards:
- default `m = 5` unless overridden by CLI/dashboard.
- If `len(values) < max(m, 4)` or there are fewer than 3 rolling points, both tau metrics are `0.0`.

### 3.5 Calibrated gate semantics (thesis-release implementation)
Control calibration uses pre-transition maxima at quantile `q=0.95`:

$$
AC^* = Q_{0.95}(eoi\_ac\_max\_pre\_transition^{control}),
\quad
VAR^* = Q_{0.95}(eoi\_var\_max\_pre\_transition^{control})
$$

Scenario level gate uses symmetric pre-max inputs:

$$
eoi\_level\_gate\_calibrated=
\mathbb{1}[eoi\_ac\_max\_pre\_transition\ge AC^*\land eoi\_var\_max\_pre\_transition\ge VAR^*]
$$

Final renewable calibrated alert:

$$
eoi\_calibrated\_alert=
eoi\_trend\_gate \cdot eoi\_level\_gate\_calibrated
$$

Metadata fields in right-panel outputs:
- `calibration_basis = pre_max_ets_off_null_q95`
- `level_gate_basis = pre_max_scenario`

## 4. Robustness probabilities and aggregation modes

### 4.1 Single-series robustness map
Within one `tipping_run_summary.csv`:

$$
P_{b,p}=\mathbb{E}[success\mid benchmark=b,\ psam=p]
$$

### 4.2 Cumulative robustness map
Across selected series folders, summaries are concatenated first, then same bucket mean is computed.

This is why a single-series 100% can coexist with a cumulative ~60% value.

## 5. Reliability diagnostics used in tipping outputs
Run-level columns include:
- `reliability_checks_total`
- `reliability_fail_rows`
- `reliability_fail_region_count`
- `reliability_fail_year_count`
- `reliability_worst_rm_post_percent`
- `reliability_fail_regions`
- `reliability_fail_years`

Dedicated trace file:
- `tipping_rm_fail_region_year.csv`

Contains one row per RM fail event with fields such as:
- `sample_id`, `seed`, `policy_case`, `year`, `region_code`, `region_name`
- `reserve_margin_post_expansion_percent`, `rm_target_rule`, `system_group`
- `peak_demand_mw`, `firm_capacity_post_expansion_mw`
- `lolp_proxy_post_percent`, `n_minus_1_proxy_margin_mw`, `rm_gate_fail`

## 6. Practical reading guide for thesis figures/tables
1. Start from `tipping_policy_summary.csv` for policy-level comparisons.
2. Use `tipping_run_summary.csv` for distributional/uncertainty narratives.
3. Use `tipping_rm_fail_region_year.csv` to explain why reliability-gated success changes.
4. Use cumulative map only when intentionally combining multiple compatible series.
5. For strict 2x2 inference, keep one design key constant and avoid mixing old/new series.

## 7. Common misinterpretations to avoid
- Confusing `success_raw_tipping` with `success` (reliability-gated).
- Reading cumulative map as if it were single-series output.
- Comparing cases across different design keys (`bench/auc/phi/rho/mmin/cap/...`) without noting the mismatch.

## 8. Calibration and validation workflow for tipping studies

### 8.1 Step-by-step method used
1. Build one fixed design key (same `bench`, `auc`, `phi`, `rho`, `mmin`, `cap`, credit/hysteresis toggles, and uncertainty dimensions).
2. Generate one LHS matrix and apply it across all 2x2 policy cases.
3. Expand each LHS sample over replicate seeds:

$$
seed_{run}=rng\_seed + 100\cdot sample\_idx + seed\_idx
$$

4. Execute each run and write `tipping_run_summary.csv` with:
   - `success_raw_tipping`
   - `reliability_pass`
   - `success` (gated)
   - EOI and stress metrics.
5. Run-level reliability diagnosis is exported and reconciled with `tipping_rm_fail_region_year.csv`.
6. Calibrate EOI level thresholds from control-case null distributions (`no_psam_weak_benchmark`), quantile `q=0.95` on pre-transition maxima.
   - Recommended ETS-off null control in this project: no-ETS control runs (`ETS OFF`).
   - If current control rows are unavailable, snapshot fallback can be used (`right_panel_eoi_ets_off_null_thresholds.csv`) and status is recorded in `calibration_status`.
7. Recompute right-panel warning flags using calibrated thresholds.
8. Aggregate to `tipping_policy_summary.csv` and robustness maps.

### 8.2 Validation checks used for interpretability
- **Design parity check**: every policy case must contain identical `sample_id` set and uncertainty mapping.
- **Schema check**: required columns exist in run summary and policy summary outputs.
- **Reliability reconciliation**: grouped fail counts from `tipping_rm_fail_region_year.csv` must match run-level fail diagnostics.
- **Control-source traceability**: threshold file records control source and number of control runs used.
- **Aggregation-scope check**: label and report whether results are single-series or cumulative-across-series.

### 8.3 Recommended acceptance rule before thesis interpretation
Use policy-level claims only if all are true:
1. same design key across compared cases,
2. same LHS sample matrix and seed schedule,
3. reliability diagnostics reconciled,
4. EOI calibration metadata present and traceable.

## 9. Symbol table
| Symbol | Definition | Unit | Source variable |
|---|---|---|---|
| $N_{LHS}$ | Number of LHS samples | count | `lhs_samples` |
| $N_{seeds}$ | Seeds per sample | count | `seeds_per_sample` |
| $T$ | Tipping year (first sustained run start year) | year | `tipping_year` |
| $P_{b,p}$ | Success probability in benchmark-PSAM cell | probability | map from `success` |
| RM fail row | Reliability screen fail event | binary row event | `reserve_margin_post_status` |
