# ODD Full Model: CarbonTippingABM

## Terminology Lock (Shared Across ODDs)
- `ETS ON`: `enable_carbon_market = True`; carbon-price/compliance feedback is active.
- `ETS OFF`: `enable_carbon_market = False`; dispatch, expansion, and reliability still run, but carbon-market feedback channels are inactive.
- `success_raw_tipping`: sustained RE-threshold tipping event (no reliability gate).
- `reliability_pass`: no region-year RM fail row (`reserve_margin_post_status` starts with `below` => fail).
- `success`: `success_raw_tipping × reliability_pass`.
- EOI calibration basis: `calibration_basis = pre_max_ets_off_null_q95`.
- EOI level-gate basis: `level_gate_basis = pre_max_scenario`.

## 1. Purpose
CarbonTippingABM tests whether Indonesian power-sector decarbonization can cross a sustained transition tipping point under carbon policy and uncertainty while preserving reliability.

Canonical tipping-study outcome definitions used across this codebase:
- `success_raw_tipping`: tipping detected by renewable-share sustained threshold only.
- `reliability_pass`: strict gate where no region-year row has `reserve_margin_post_status` beginning with `below`.
- `success`: reliability-gated tipping success.

Formal definitions:

$$
\text{success\_raw\_tipping}_r = \mathbb{1}[\exists\ y\ :\ RE\_share_{y:y+2} \ge 0.5]
$$

$$
\text{reliability\_pass}_r = \mathbb{1}[\text{fail\_rows}_r = 0]
$$

$$
\text{success}_r = \text{success\_raw\_tipping}_r \cdot \text{reliability\_pass}_r
$$

Fast-mode note: if reliability recording is skipped, `success` and `reliability_pass` are `NaN` by design.

## 2. Entities, state variables, and scales

### 2.1 Entities
- `TechnologyAgent`
- `PowerPlantAgent`
- `RegionAgent`
- `CarbonMarketEngine`
- Government transition-fund state and carbon-credit inventory (model-level state)

### 2.2 Scales
- Time: annual scheduler (`step()` -> `run_year()`) with intra-year `base/cycle/peak` sessions.
- Space: regional system with national aggregation.

### 2.3 Key runtime controls
- Carbon policy levers: `benchmark_tightening_rate`, `auction_share`, PSAM corridor parameters, cap share, floor/ceiling.
- Dispatch realism levers: `enable_machine_eaf_derating`, `top_mode="soft"`, `top_shortfall_penalty_usd_per_mwh`.
- ETS-mode levers: `enable_carbon_market`, plus ToP floor split `ipp_production_percent_cf_ets_on=30` and `ipp_production_percent_cf_ets_off=80`.
- Fossil-prolong levers: `retirement_negative_margin_years=5`, `retirement_min_age_mode="lifetime"` with fixed-age fallback when lifetime is missing.
- Expansion realism lever: `enforce_endogenous_build_construction_delay=True`.
- Stochastic controls: `rng_seed`, `market_rng_seed`, outage/variance toggles.

## 3. Process overview and scheduling
Current annual execution order in `run_year()`:
1. `_sync_region_years()`
2. `_sync_policy_switches()`
3. `_sync_power_plants()`
4. `_compute_demand()`
5. `_optimize_dispatch()`
6. `_compute_emissions()`
7. `_run_carbon_market()`
8. `_compute_economic_impact()`
9. `_record_outputs()`
10. `datacollector.collect(self)`

## 4. Submodels and equations

### 4.1 Demand and load decomposition
Adjusted sector demand per region-year:

$$
D^{com}_{r,y}=\left(1+\frac{Ee\_Cust\_C\cdot Cust\_C + Ee\_Urban\_C\cdot Urban + Ee\_PE\_C\cdot PE\_C}{100}\right)\cdot Commercial_{r,y}\cdot m_D
$$

Equivalent forms are used for residential and industrial; public applies `EnergySavingTarget_P`.

Total annual demand:

$$
D^{tot}_{r,y}=D^{com}_{r,y}+D^{res}_{r,y}+D^{ind}_{r,y}+D^{pub}_{r,y}
$$

Daily conversion:

$$
D^{day}_{r,y}=\frac{1000\cdot D^{tot}_{r,y}}{365}
$$

Load-shape decomposition:

$$
H^{peak}=\frac{Peak\_Def}{100}\cdot Peak\_final,
\quad
H^{base}=\frac{D^{day}-t_{peak}H^{peak}-t_{cycle}Peak\_final+t_{cycle}H^{peak}}{Base\_Period-t_{cycle}},
\quad
H^{cycle}=Peak\_final-H^{peak}-H^{base}
$$

Unserved block demands (MWh/day):

$$
Q^{peak}=H^{peak}t_{peak},\quad Q^{cycle}=H^{cycle}t_{cycle},\quad Q^{base}=H^{base}Base\_Period
$$

For years > 2016, these are multiplied by `_production_reserve_factor(region)`.

### 4.2 Dispatch optimization (LP)
Decision variables per plant `i`: `x_i^peak`, `x_i^cycle`, `x_i^base`, and IPP shortfall slack `s_i` (soft ToP).

Objective:

$$
\min \sum_i\left(c_i^{peak}x_i^{peak}+c_i^{cycle}x_i^{cycle}+c_i^{base}x_i^{base}\right)
+\sum_{i\in IPP}\pi_{ToP}s_i
$$

Subject to:

Demand adequacy:

$$
\sum_i x_i^{peak}\ge D^{peak},\quad
\sum_i x_i^{cycle}\ge D^{cycle},\quad
\sum_i x_i^{base}\ge D^{base}
$$

Plant production constraints (mode-dependent `eq`, `ge_available`, `ub`, `mixed_2017`).

Soft ToP floor for IPP:

$$
x_i^{peak}+x_i^{cycle}+x_i^{base}+s_i\ge MinProd_i,\quad s_i\ge 0
$$

Capacity constraint:

$$
\frac{x_i^{base}}{h_{base}}+\frac{x_i^{cycle}}{h_{cycle}}+\frac{x_i^{peak}}{h_{peak}}\le Capacity_i
$$

Emission cap (when active):

$$
\sum_i EF_i\left(x_i^{peak}+x_i^{cycle}+x_i^{base}\right)\le E^{limit}_{r,y}
$$

### 4.3 Emissions accounting
Operational emissions by region-year:

$$
Ops_{r,y}^{kg}=365\cdot\sum_{i\in r} \left(x_i^{peak}+x_i^{cycle}+x_i^{base}\right)\cdot EF_i^{kg/MWh}
$$

Operational intensity (national):

$$
I^{ops}_{y}=\frac{Ops_y^{kg}}{\sum_r Generation_{r,y}^{GWh}\cdot 10^6}\quad [tCO2/MWh]
$$

### 4.4 Machine-level availability and outage variance
Base EAF from 2026 net production anchor:

$$
CF^{net}_{i,2026}=\frac{NettoMWh_{i,2026}}{Capacity_i\cdot 8760},
\quad
EAF^{raw}_i=\frac{CF^{net}_{i,2026}}{CF_i}
$$

$$
EAF^{base}_i=\text{clamp}(EAF^{raw}_i, eaf_{min}, eaf_{max})
$$

Annual variance factor (if enabled):

$$
v_{i,y}=\text{clamp}\left(1+\sigma_i\cdot(2u_{i,y}-1),\ 0.5,\ 1.5\right)
$$

Effective availability:

$$
EAF^{eff}_{i,y}=\text{clamp}(EAF^{base}_i\cdot v_{i,y}, 0, 1)
$$

With outage overlay enabled, planned and forced outage adjustments are applied.

Available production:

$$
AvailableProd_{i,y}=MaxProd_{i,y}\cdot EAF^{eff}_{i,y}
$$

### 4.5 Carbon market and compliance
Verified emissions by machine/session:

$$
Verified_{i}=Generation_{i}\cdot EF_i^{kg/MWh}/1000
$$

Benchmark intensity path:

$$
B_{i,y}=CapIntensity_{i}\cdot Stringency(y)\cdot(1-tightening)^{(y-policy\_start)}
$$

Formula allowance (PTBAE-PU style in engine):

$$
A^{formula}_{i} = \left(\frac{B_{i,y}}{\max(\overline{I}^{prev3y}_i,\epsilon)}\right)\cdot \overline{E}^{prev3y}_i\cdot allocation\_fraction
$$

Issuance scaling:

$$
scale = \min\left(1,\frac{IssuanceCeiling}{\sum_i A^{formula}_i}\right),
\quad A^{issued}_i=A^{formula}_i\cdot scale
$$

Auction split (trade-activity-adjusted):

$$
auction\_share^{eff}=auction\_share\cdot trade\_activity,
\quad
A^{free}_i=A^{issued}_i\cdot(1-auction\_share^{eff})
$$

Sell-vs-store for surplus:

$$
price\_signal=\text{clamp}\left(\frac{E[p]-floor}{ceiling-floor},0,1\right)
$$

$$
reserve\_share=\text{clamp}(w_t\cdot shrink\_signal + w_p\cdot price\_signal, 0, r_{max})
$$

$$
Storage_i = Surplus_i\cdot reserve\_share,
\quad Offered_i = Surplus_i-Storage_i
$$

PSAM corridor equations (session scale):

$$
m_s=\max(m_{min}\cdot\omega_s,\rho\cdot AllowanceRef_s),
\quad
U_s=\frac{m_s}{\phi},
\quad
L_s=\kappa U_s,
\quad
C_s=\frac{U_s}{1-\phi}
$$

Compliance account closure (engine-level):

$$
closing_i = carry_i + free_i + bought_i - sold_i - surrendered_i
$$

Model-level cost diagnostics include no-trade counterfactual:

$$
gap^{no\_trade}_i=\max(Verified^{pre\_abatement}_i-(carry_i+free_i),0)
$$

$$
C_i^{no\_trade}=gap^{no\_trade}_i\cdot penalty\_rate,
\quad
Saving_i=C_i^{no\_trade}-C_i^{actual}
$$

### 4.6 Reliability screening and tipping gate
Reserve margin screening in reliability matrix:

$$
RM_{r,y}=\frac{FirmCapacity_{r,y}-PeakDemand_{r,y}}{PeakDemand_{r,y}}\cdot 100
$$

LOLP proxy (screening):

$$
LOLP^{proxy}_{r,y}=\text{clip}\left(0.274\cdot e^{(RM^{floor}-RM^{eff})/10},\ 0.01,\ 10\right)
$$

N-1 proxy:

$$
Nminus1Margin_{r,y}=FirmCapacity_{r,y}^{post}-LargestFirmUnit_{r,y}^{post}-PeakDemand_{r,y}
$$

Tipping-study reliability gate uses `reserve_margin_post_status` rows; any `below*` status causes run failure in strict mode.

### 4.7 Generation expansion and retirement coupling
The model couples retirement pressure and expansion feasibility in one yearly loop, so transition can only proceed if reliability remains operable.

#### 4.7.1 Operational margin stress and retirement eligibility
Per-plant annual generation:

$$
Gen_{i,y}^{MWh} = 365\cdot \left(x^{peak}_{i,y}+x^{cycle}_{i,y}+x^{base}_{i,y}\right)
$$

Implied annual non-carbon operating cost:

$$
Cost^{nonC}_{i,y}=Gen_{i,y}\cdot (Fuel_i+VarOM_i+Rent_i)+\mathbb{1}[owner_i=PLN]\cdot Capacity_i\cdot FixOM_i
$$

Implied annual revenue proxy (using region average supply-cost signal):

$$
Rev^{proxy}_{i,y}=Gen_{i,y}\cdot SupplyCost_{r(i),y}
$$

Plant-specific net carbon burden used in profitability (after regional passthrough allocation):

$$
Burden^{C}_{i,y}=
\begin{cases}
\text{positive net carbon cost allocation}, & \text{if net buyer}\\
\text{negative/zero net position}, & \text{if net seller}
\end{cases}
$$

Operating margin:

$$
Margin_{i,y}=Rev^{proxy}_{i,y}-Cost^{nonC}_{i,y}-Burden^{C}_{i,y}
$$

Consecutive negative-margin counter (fossil only):

$$
NegYears_{i,y}=
\begin{cases}
NegYears_{i,y-1}+1, & fuel_i\in\{coal,gas,oil\}\land Gen_{i,y}>0\land Margin_{i,y}<0\\
0, & fuel_i\in\{coal,gas,oil\}\land \text{otherwise}\\
NegYears_{i,y-1}, & \text{non-fossil}
\end{cases}
$$

Retirement eligibility condition:

$$
EligibleRetire_{i,y}=
\mathbb{1}\left[
\begin{array}{l}
enable\_profitability\_retirement=1 \\
\land\ fuel_i\in\{coal,gas,oil\} \\
\land\ Gen_{i,y}>0 \\
\land\ Age_{i,y}\ge A^{retire}_{i} \\
\land\ NegYears_{i,y}\ge retirement\_negative\_margin\_years \\
\land\ i\notin ForcedRetireSet
\end{array}
\right]
$$

with retirement age gate:

$$
A^{retire}_{i}=
\begin{cases}
PPLifetime_i, & retirement\_min\_age\_mode=lifetime\ \land\ PPLifetime_i>0\\
retirement\_min\_age\_years, & \text{fallback}
\end{cases}
$$

#### 4.7.2 Reliability-gated retirement decision
Eligible units are sorted from worst margin to best (most negative first). For each candidate, retirement proceeds only if all checks pass:
1. **Pre-check region reliability must already pass**.
2. **Post-removal reliability must still pass**.
3. **Replacement plan must be feasible under construction-delay rules** (projects are queued and commission later; no emergency same-year instant commissioning).

Firm capacity credit used in screening:

$$
FirmCap_{i}=
\begin{cases}
0.10\cdot Capacity_i, & code_i=\text{PLTB (wind)}\\
0.00\cdot Capacity_i, & code_i=\text{PLTS (solar)}\\
1.00\cdot Capacity_i, & \text{otherwise}
\end{cases}
$$

After-candidate reliability screen:

$$
RM^{after}_{r,y}=\frac{FirmTotal^{after}_{r,y}-Peak_{r,y}}{Peak_{r,y}}\cdot 100,\quad
N{-}1^{after}_{r,y}=FirmTotal^{after}_{r,y}-LargestFirm^{after}_{r,y}-Peak_{r,y}
$$

$$
RetireDecision_{i,y}=1 \iff
\left(ReliabilityPrePass_{r,y}=1\right)\land
\left(ReliabilityAfterPass_{r,y}=1\right)\land
\left(ReplacementPlanFeasible_{r,y,i}=1\right)
$$

Accepted retirements are enforced from next year:

$$
ForcedRetireYear_i = y+1
$$

#### 4.7.3 Candidate expansion logic (transition challenge mode)
Expansion is resolved by LP with candidate technology variables when existing dispatch alone is infeasible (re-optimization) or when validating retirement replacement.

Candidate selection:
- one candidate bundle per technology code (`1..11`), preferring `TOwner=3` then fallback.
- minimum CF screen: `TCF \ge rr_candidate_min_cf_percent`.
- renewable candidate costs are discounted by policy signals.

Renewable discount stack:

$$
d^{RE}_{r,y}=\text{clamp}\left(
\frac{E[p^{C}_{r,y}]}{400}
+ transition\_support\_rate_y\cdot transition\_fund\_discount\_elasticity
+ 0.20\cdot backlog\_push_{r,y},
0,\ 0.45\right)
$$

where

$$
backlog\_push_{r,y}=\text{clamp}\left(\frac{ReplacementBacklog_{r,y}}{Demand_{r,y}^{MWh}},0,0.30\right)
$$

Discounted candidate block costs:

$$
c^{block,RE}_{r,y}=c^{block,raw}_{r,y}\cdot (1-d^{RE}_{r,y})
$$

New builds are materialized only for candidate variables with positive solved dispatch:

$$
x^{cand,peak}_{k}+x^{cand,cycle}_{k}+x^{cand,base}_{k}>0
$$

With construction-delay enforcement enabled, these builds are queued and become active only at commissioning year:

$$
CommissionYear_k = QueueYear_k + ConstructionPeriod_k
$$

$$
ActiveBuild_{k,y}=\mathbb{1}[y\ge CommissionYear_k]
$$

If this delay leaves current-year adequacy unmet, shortage/reliability failure is recorded rather than bypassing the delay.

#### 4.7.4 Transition-fund feedback into next-year expansion
Annual renewable investment need (USD) is derived from renewable investment rows and FX conversion:

$$
Need^{RE}_{y}=\sum_{r}\sum_{tech\in RE}InvestmentValue_{r,tech,y}
$$

Fund spend and balance update:

$$
Spend_y=\min(Balance^{fund}_{y},Need^{RE}_{y}),\quad
Balance^{fund}_{y+1}=Balance^{fund}_{y}+Inflow_y-Spend_y
$$

Support rate transferred to next year:

$$
SupportRate_{y+1}=
\text{clamp}\left(\frac{Spend_y}{Need^{RE}_{y}},0,1\right)\cdot transition\_fund\_capex\_support\_max\_share
$$

Replacement energy backlog state:

$$
Backlog_{r,y+1}=\max\left(0,\ Backlog_{r,y}+RetiredGen_{r,y}-NewREGen_{r,y}\right)
$$

#### 4.7.5 Operating lifetime retirement gate
Independently of profitability retirement, units can be excluded when lifetime enforcement is on:

$$
ActiveByLifetime_{i,y}=
\mathbb{1}\left[y < (PPYear_i + PPLifetime_i)\right]
$$

Policy-retired units are always inactive:

$$
Active_{i,y}=ActiveByLifetime_{i,y}\cdot \mathbb{1}[y < ForcedRetireYear_i]
$$

### 4.8 EOI rolling metrics (exact implementation)
For a yearly renewable-share series `RE_share_y` and rolling window length `m = eoi_window`, the code computes:

Detrended residual (OLS linear trend removed over the full series):

$$
r_y^{RE}=RE\_share_y-\widehat{RE\_share}^{trend}_y
$$

For each rolling window ending at index `w` (`w = m, ..., N`):

$$
AC_w^{RE}=
\begin{cases}
\mathrm{Corr}\!\left(r_{w-m+1:w-1}^{RE},\ r_{w-m+2:w}^{RE}\right), & \sigma(r_{w-m+1:w-1}^{RE})>0\ \land\ \sigma(r_{w-m+2:w}^{RE})>0\\
0, & \text{otherwise}
\end{cases}
$$

$$
VAR_w^{RE}=\mathrm{Var}\!\left(r_{w-m+1:w}^{RE}\right)\ \text{with sample variance }(ddof=1)
$$

Let `t_w` be the calendar year at rolling-window end `w`. Exported tipping-study EOI trend metrics are:

$$
\tau_{ac\_re\_share}=KendallTau\!\left(\{(t_w,AC_w^{RE})\}_{w=m}^{N}\right)
$$

$$
\tau_{var\_re\_share}=KendallTau\!\left(\{(t_w,VAR_w^{RE})\}_{w=m}^{N}\right)
$$

Implementation guardrails:
- If `len(values) < max(m, 4)`, rolling series are empty and both tau metrics evaluate to `0.0`.
- If fewer than 3 rolling points exist, tau metrics evaluate to `0.0`.

## 5. Symbol table (core)
| Symbol | Definition | Unit | Source variable(s) |
|---|---|---|---|
| $m_D$ | Demand multiplier | ratio | `demand_growth_multiplier` |
| $x_i^{peak},x_i^{cycle},x_i^{base}$ | Dispatch by block | MWh/day | LP decision vars in `_dispatch_lp` |
| $s_i$ | Soft ToP shortfall slack (IPP only) | MWh/day | `_dispatch_lp` shortfall columns |
| $\pi_{ToP}$ | ToP shortfall penalty | IDR/MWh | `top_shortfall_penalty_cost` |
| $EF_i$ | Emission factor | kg/MWh | `PPGHGOps` |
| $A^{free}_i$ | Free allocation | tCO2 | `allocated_free_tco2` |
| $Storage_i$ | Strategic storage of surplus | tCO2 | `strategic_storage_tco2` |
| $BSR$ | Demand-to-supply pressure | ratio | `bsr_demand_to_supply` |
| $RM$ | Reserve margin | % | `reserve_margin_post_expansion_percent` |

## 6. Current defaults and runtime overrides

### 6.1 Model/CLI defaults (selected)
- `top_mode="soft"`
- `enable_machine_eaf_derating=True`
- `use_prebuilt_availability_schedule=True`
- `enable_annual_availability_variance=True`
- `enable_stochastic_outage_overlay=False`
- `retirement_negative_margin_years=5`
- `retirement_min_age_mode="lifetime"` (`retirement_min_age_years` used only as fallback)
- `ipp_production_percent_cf_ets_on=30`
- `ipp_production_percent_cf_ets_off=80`
- `enforce_endogenous_build_construction_delay=True`
- `parallel_workers` requested at CLI but worker count is capped to 4 in tipping-study runner.

### 6.2 Dashboard tipping-study overrides (thesis-release implementation)
Dashboard subprocess explicitly passes:
- `--no-use-prebuilt-availability-schedule`
- `--no-enable-stochastic-outage-overlay`
- `--enable-annual-availability-variance`
- `--max-queued-futures-per-worker 1`
- Thread caps in env: `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`

So dashboard sweeps are tuned for stability on RAM-limited systems.

### 6.3 Dashboard ETS toggle pathway (tipping study)
- Dashboard checkbox `Disable carbon pricing entirely (ETS OFF)` flips tipping subprocess flag:
  - ON => `--no-enable-carbon-market`
  - OFF => `--enable-carbon-market`
- Series-folder token includes ETS state for cumulative hygiene:
  - `ets0` = ETS OFF
  - `ets1` = ETS ON

## 7. Outputs and traceability
Primary outputs:
- Scenario outputs: `cek-NationalResults.csv`, `cek-RegionalResults.csv`, `cek-AllPowerPlant.csv`, `cek-CarbonMarketLedger.csv`, `cek-ComplianceStatus.csv`, `cek-ReliabilityMatrix.csv`, `cek-FreeAllocationAudit.csv`, `cek-AvailabilityCalibrationMachine.csv`, `cek-DispatchContractShortfall.csv`, `run-config.json`.
- Transition/retirement diagnostics: `cek-PlantProfitability.csv`, `cek-RetirementCases.csv`, `cek-TransitionSignalChain.csv`, `cek-TransitionSignalChain.png`.
- Tipping outputs: `tipping_run_summary.csv`, `tipping_policy_summary.csv`, `tipping_yearly_series.csv`, `tipping_rm_fail_region_year.csv`, `graph_values_robust_region_map.csv`, `fig_robust_region_map.png`, right-panel exports.

## 8. Reproducibility notes
- LHS and run-seed construction are deterministic from `rng_seed`.
- Worker queue depth and thread caps materially affect stability/performance but not intended model logic.
- Cumulative robustness (`fig_robust_region_map_cumulative.png`) intentionally aggregates across selected series folders and can differ from a single-series summary.

## 9. Calibration and validation method-step (current model)

### 9.1 Runtime phase structure used for calibration and validation
The model uses three consecutive yearly windows:

$$
Y_{cal}=[calibration\_start\_year,\ validation\_start\_year-1]
$$

$$
Y_{val}=[validation\_start\_year,\ policy\_reform\_start\_year-1]
$$

$$
Y_{pol}=[policy\_reform\_start\_year,\ final\_year]
$$

Code guard (hard check at startup):

$$
calibration\_start\_year \le validation\_start\_year \le policy\_start\_year
$$

### 9.2 Step-by-step protocol used in this codebase
1. **Input/schema gate**
   `data_loader.py` validates required technology columns and row presence (`strict_tech_validation` can fail-fast).
2. **Configuration gate**
   Model initialization validates phase ordering and key toggles.
3. **Calibration run window (`Y_cal`)**
   Run with baseline assumptions to establish pre-policy dynamics and accounting baselines.
4. **Validation run window (`Y_val`)**
   Run the pre-reform market period with policy-ready structure but before reform-year interventions.
5. **Policy run window (`Y_pol`)**
   Apply reform levers and evaluate behavior under scenario/policy settings.
6. **Structural sanity checks (every run)**
   `validate_regions()` and `validate_power_plants()` verify region-code coverage and agent expansion sanity.
7. **Accounting parity checks (every export)**
   `_build_parity_validation_rows()` writes `cek-ParityValidation.csv`.
8. **Carbon-consistency checks (when ETS enabled)**
   Trade-balance and non-negative compliance-gap checks are included in parity output.
9. **Availability calibration diagnostics**
   Machine EAF and owner-share diagnostics are exported in `cek-AvailabilityCalibrationMachine.csv`.
10. **Tipping-study statistical calibration (if tipping harness is used)**
    EOI thresholds are calibrated from control-case null distributions and then applied to run-level flags.

### 9.3 Explicit parity checks and pass rule
For each parity check row:

$$
\Delta_i = |actual_i-expected_i|
$$

$$
pass_i=\mathbb{1}[\Delta_i \le 10^{-6}]
$$

Implemented checks include:
- `region_count_target`
- `regional_rows_per_year`
- `national_vs_regional_ops_emission`
- `national_vs_regional_construction_emission`
- `economic_output_alignment`
- `emission_parity_row_count`
- `carbon_trade_balance` (or explicit skip note in fast mode)
- `carbon_compliance_gap_non_negative`

### 9.4 Tipping-study EOI calibration step
1. Select control runs from `no_psam_weak_benchmark` (prefer non-tipping controls when available).
   - Thesis baseline convention: use `no_psam_weak_benchmark` with `ETS OFF` (`ets0`) as ETS-off null control.
2. Estimate calibrated thresholds at quantile `q = 0.95` for control maxima:
   - `ac_threshold_calibrated`
   - `var_threshold_calibrated`
   - coal analog thresholds (`coal_ac`, `coal_var`, `coal_ac2`).
3. Export threshold metadata and diagnostics:
   - `right_panel_eoi_thresholds.csv`
   - `right_panel_eoi_ets_off_null_distribution.csv`
   - calibration figures (`fig_eoi_calibration_*`).
4. Apply two-stage gate (trend + level) to produce run flags.

### 9.5 Practical acceptance checklist used in runs
- Input/schema validation passes.
- Structural sanity checks return expected coverage.
- `cek-ParityValidation.csv` has no unexpected failed core checks.
- Carbon checks are balanced (or explicitly marked skipped by fast mode settings).
- For tipping studies, control-sample size and threshold source are logged and auditable.
