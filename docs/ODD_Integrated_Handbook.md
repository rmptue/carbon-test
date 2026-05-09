# Integrated ODD Handbook - CarbonTippingABM

- **Author:** Anjar Adhiyoso
- **Version:** 1.0
- **Date:** 7 May 2026

## Thesis Linkage

This document is the separate technical ODD appendix referenced by Appendix C of the thesis dissertation by Anjar Adhiyoso. It documents the CarbonTippingABM model specification that supports the thesis methods and results chapters. The thesis presents the research questions, policy experiment design, interpretation, and dissertation argument; this ODD document provides the technical model description, assumptions, input and output traceability, validation artifacts, and reproducibility information.

The public thesis-release repository is `https://github.com/anjarANU/CarbonTippingABM`, where this ODD, the reproducibility guide, and the model code are maintained together as the examination and publication record.

CarbonTippingABM is documented using the ODD protocol tradition for agent-based and individual-based models. The document follows the core sequence of Overview, Design concepts, and Details, with additional thesis-specific material on validation, experiment interpretation, and software credits.

## Version Statement

This is the thesis-release Version 1.0 ODD documentation for CarbonTippingABM. The document is written as a first released model description rather than as a revision log. It is intended to be read as the technical model appendix accompanying the dissertation.

## Baseline Lineage Credit

This ODD documentation is the canonical location for inherited model and data-lineage credit. CarbonTippingABM is a Python thesis model that retains selected baseline data-architecture and historical-planning concepts from the PowerGen-ABM / Al Irsyad et al. model lineage, including Al Irsyad et al. (2020), Journal of Environmental Management, https://doi.org/10.1016/j.jenvman.2019.109669.

## Shared Terminology

- `ETS ON`: carbon feedback channels active (`enable_carbon_market=True`).
- `ETS OFF`: carbon feedback channels inactive (`enable_carbon_market=False`), while dispatch, expansion, and reliability still run.
- Thesis ETS-off null convention: `no_psam_weak_benchmark` in `ETS OFF` (`ets0`) is the no-policy baseline.
- `success_raw_tipping`: sustained renewable-threshold event before reliability screening.
- `reliability_pass`: no reliability-matrix failure row after reserve-margin screening.
- `success`: sustained tipping that also passes the reliability gate.
- `calibration_basis = pre_max_ets_off_null_q95`: calibrated EOI threshold basis from the ETS-off null pre-transition maximum distribution.
- `level_gate_basis = pre_max_scenario`: scenario-level gate evaluated on the same pre-transition maximum basis.

\newpage

# Part I - Integrated Executive ODD

- **Author:** Anjar Adhiyoso
- **Version:** 1.0
- **Date:** 7 May 2026

This executive ODD summary documents the CarbonTippingABM model used in the thesis dissertation by Anjar Adhiyoso. It is written as a thesis-release Version 1.0 model description and is linked to the dissertation through Appendix C, where the separate technical ODD document is identified as part of the thesis evidence package. The public thesis-release repository is `https://github.com/anjarANU/CarbonTippingABM`.

The model description follows the ODD tradition for agent-based and individual-based simulation models: it states the purpose of the model, identifies represented entities and state variables, describes the process schedule, explains design concepts, and records the key submodels, inputs, outputs, and validation traces needed for interpretation and replication.

### Model Purpose

CarbonTippingABM is a yearly agent-based model with linear-programming dispatch and carbon-market feedback. It evaluates whether carbon-pricing policy packages can accelerate a sustained renewable-energy transition in the Indonesian power-sector case while maintaining reliability screening.

The model is designed for policy experimentation rather than point forecasting. Its main analytical purpose is to compare transition timing, early-opportunity indicators, robustness under uncertainty, and mechanism pathways across a no-policy ETS-off null and three ETS-on policy packages.

### Model Scope

The model represents annual electricity demand, dispatch, generation investment, retirement pressure, carbon-market settlement, and selected behavioural responses. The core computational boundary is the power-sector transition problem, not a full macroeconomic equilibrium. Regional demand and power-plant technology data are represented at the level needed to test policy-tipping mechanisms.

Two ETS modes are used:

- `ETS ON`: carbon-market price, compliance, allowance, and policy-feedback channels are active.
- `ETS OFF`: carbon-market feedback channels are disabled, while demand, dispatch, expansion, retirement, and reliability screening continue to run.

The thesis ETS-off null is the `no_psam_weak_benchmark` case in `ETS OFF` mode. The same policy label in `ETS ON` is not treated as the no-policy null.

### Core Causal Chain

Each annual step follows a coupled power-market and carbon-policy sequence:

1. Demand is calculated and split into peak, cycle, and base load blocks.
2. Available generation is adjusted for machine-level availability and annual variance.
3. Dispatch is solved through a cost-minimising linear programme with soft take-or-pay constraints.
4. Emissions are calculated from dispatched generation and emission factors.
5. When ETS is active, carbon-market sessions clear allowance supply and demand.
6. Compliance costs, trading positions, banking, and strategic storage are updated.
7. Profitability stress, retirement eligibility, replacement needs, and transition-fund support are updated.
8. Reliability and tipping indicators are recorded for interpretation.

### Key Equations Used For Interpretation

Dispatch objective:

$$
\min \sum_i c_i x_i + \sum_{i\in IPP}\pi_{ToP}s_i
$$

Soft take-or-pay constraint:

$$
x_i^{peak}+x_i^{cycle}+x_i^{base}+s_i\ge contract\_min_i
$$

Verified emissions:

$$
Verified_i=Generation_i\cdot EF_i/1000
$$

Free-allocation baseline:

$$
A^{formula}_i=\left(\frac{B_{i,y}}{\overline{I}^{prev3y}_i}\right)\cdot\overline{E}^{prev3y}_i\cdot allocation\_fraction
$$

Reliability-gated tipping success:

$$
success = success\_raw\_tipping \cdot reliability\_pass
$$

### Locked Thesis Terminology

- `success_raw_tipping`: sustained renewable-threshold event before reliability screening.
- `reliability_pass`: no reliability-matrix failure row after reserve-margin screening.
- `success`: sustained tipping that also passes the reliability gate.
- `calibration_basis = pre_max_ets_off_null_q95`: calibrated EOI threshold basis from the ETS-off null pre-transition maximum distribution.
- `level_gate_basis = pre_max_scenario`: scenario-level gate evaluated on the same pre-transition maximum basis.
- `robustness probability`: mean `success` within a policy bucket or cumulative policy set.

### Experiment Design

The thesis tipping study uses a matched policy-comparison design. Four policy cases are evaluated across the same uncertainty and seed structure:

- ETS-off null: no PSAM and weak benchmark under ETS OFF.
- Strong benchmark only.
- PSAM only.
- Strong benchmark plus PSAM.

Uncertainty is represented through Latin Hypercube Sampling over demand growth, fuel price, renewable return, and technology learning. Stochastic seeds are repeated within each LHS sample to separate structural policy effects from sampled uncertainty and run-level stochasticity.

### Validation And Traceability

Model interpretation relies on exported audit files rather than narrative claims alone. The key validation traces include parity checks, availability calibration, free-allocation audit rows, carbon-market ledgers, compliance status, reliability-matrix outputs, tipping run summaries, and EOI threshold files.

The practical interpretation rule is that policy comparisons should be made only where compared cases share the same design key, LHS sample schedule, seed structure, ETS-mode interpretation, reliability checks, and EOI calibration metadata.

### Boundary Conditions

The model should be interpreted as a policy-transition ABM with dispatch, carbon-market, and behavioural feedback modules. It is not a full macroeconomic model, a unit-commitment model, or a predictive forecast of individual plant decisions. Reliability screening is intentionally conservative in tipping studies, and generated outputs are designed for comparative inference across policy cases.

\newpage

# Part II - Full Model ODD

### 1. Purpose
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

### 2. Entities, state variables, and scales

#### 2.1 Entities
- `TechnologyAgent`
- `PowerPlantAgent`
- `RegionAgent`
- `CarbonMarketEngine`
- Government transition-fund state and carbon-credit inventory (model-level state)

#### 2.2 Scales
- Time: annual scheduler (`step()` -> `run_year()`) with intra-year `base/cycle/peak` sessions.
- Space: regional system with national aggregation.

#### 2.3 Key runtime controls
- Carbon policy levers: `benchmark_tightening_rate`, `auction_share`, PSAM corridor parameters, cap share, floor/ceiling.
- Dispatch realism levers: `enable_machine_eaf_derating`, `top_mode="soft"`, `top_shortfall_penalty_usd_per_mwh`.
- ETS-mode levers: `enable_carbon_market`, plus ToP floor split `ipp_production_percent_cf_ets_on=30` and `ipp_production_percent_cf_ets_off=80`.
- Fossil-prolong levers: `retirement_negative_margin_years=5`, `retirement_min_age_mode="lifetime"` with fixed-age fallback when lifetime is missing.
- Expansion realism lever: `enforce_endogenous_build_construction_delay=True`.
- Stochastic controls: `rng_seed`, `market_rng_seed`, outage/variance toggles.

### 3. Process overview and scheduling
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

### 4. Submodels and equations

#### 4.1 Demand and load decomposition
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

#### 4.2 Dispatch optimization (LP)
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

#### 4.3 Emissions accounting
Operational emissions by region-year:

$$
Ops_{r,y}^{kg}=365\cdot\sum_{i\in r} \left(x_i^{peak}+x_i^{cycle}+x_i^{base}\right)\cdot EF_i^{kg/MWh}
$$

Operational intensity (national):

$$
I^{ops}_{y}=\frac{Ops_y^{kg}}{\sum_r Generation_{r,y}^{GWh}\cdot 10^6}\quad [tCO2/MWh]
$$

#### 4.4 Machine-level availability and outage variance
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

#### 4.5 Carbon market and compliance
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

#### 4.6 Reliability screening and tipping gate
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

#### 4.7 Generation expansion and retirement coupling
The model couples retirement pressure and expansion feasibility in one yearly loop, so transition can only proceed if reliability remains operable.

##### 4.7.1 Operational margin stress and retirement eligibility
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

##### 4.7.2 Reliability-gated retirement decision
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

##### 4.7.3 Candidate expansion logic (transition challenge mode)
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

##### 4.7.4 Transition-fund feedback into next-year expansion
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

##### 4.7.5 Operating lifetime retirement gate
Independently of profitability retirement, units can be excluded when lifetime enforcement is on:

$$
ActiveByLifetime_{i,y}=
\mathbb{1}\left[y < (PPYear_i + PPLifetime_i)\right]
$$

Policy-retired units are always inactive:

$$
Active_{i,y}=ActiveByLifetime_{i,y}\cdot \mathbb{1}[y < ForcedRetireYear_i]
$$

#### 4.8 EOI rolling metrics (exact implementation)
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

### 5. Symbol table (core)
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

### 6. Current defaults and runtime overrides

#### 6.1 Model/CLI defaults (selected)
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

#### 6.2 Dashboard tipping-study overrides (thesis-release implementation)
Dashboard subprocess explicitly passes:
- `--no-use-prebuilt-availability-schedule`
- `--no-enable-stochastic-outage-overlay`
- `--enable-annual-availability-variance`
- `--max-queued-futures-per-worker 1`
- Thread caps in env: `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`

So dashboard sweeps are tuned for stability on RAM-limited systems.

#### 6.3 Dashboard ETS toggle pathway (tipping study)
- Dashboard checkbox `Disable carbon pricing entirely (ETS OFF)` flips tipping subprocess flag:
  - ON => `--no-enable-carbon-market`
  - OFF => `--enable-carbon-market`
- Series-folder token includes ETS state for cumulative hygiene:
  - `ets0` = ETS OFF
  - `ets1` = ETS ON

### 7. Outputs and traceability
Primary outputs:
- Scenario outputs: `cek-NationalResults.csv`, `cek-RegionalResults.csv`, `cek-AllPowerPlant.csv`, `cek-CarbonMarketLedger.csv`, `cek-ComplianceStatus.csv`, `cek-ReliabilityMatrix.csv`, `cek-FreeAllocationAudit.csv`, `cek-AvailabilityCalibrationMachine.csv`, `cek-DispatchContractShortfall.csv`, `run-config.json`.
- Transition/retirement diagnostics: `cek-PlantProfitability.csv`, `cek-RetirementCases.csv`, `cek-TransitionSignalChain.csv`, `cek-TransitionSignalChain.png`.
- Tipping outputs: `tipping_run_summary.csv`, `tipping_policy_summary.csv`, `tipping_yearly_series.csv`, `tipping_rm_fail_region_year.csv`, `graph_values_robust_region_map.csv`, `fig_robust_region_map.png`, right-panel exports.

### 8. Reproducibility notes
- LHS and run-seed construction are deterministic from `rng_seed`.
- Worker queue depth and thread caps materially affect stability/performance but not intended model logic.
- Cumulative robustness (`fig_robust_region_map_cumulative.png`) intentionally aggregates across selected series folders and can differ from a single-series summary.

### 9. Calibration and validation method-step (current model)

#### 9.1 Runtime phase structure used for calibration and validation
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

#### 9.2 Step-by-step protocol used in this codebase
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

#### 9.3 Explicit parity checks and pass rule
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

#### 9.4 Tipping-study EOI calibration step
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

#### 9.5 Practical acceptance checklist used in runs
- Input/schema validation passes.
- Structural sanity checks return expected coverage.
- `cek-ParityValidation.csv` has no unexpected failed core checks.
- Carbon checks are balanced (or explicitly marked skipped by fast mode settings).
- For tipping studies, control-sample size and threshold source are logged and auditable.

\newpage

# Part III - Carbon Policy, Power Market, and Flow Logic

### 1. Coupling architecture
Annual sequence links physical dispatch and carbon compliance in one loop:
1. Demand and LP dispatch
2. Emissions from dispatch volume
3. Carbon sessions (`base`, `cycle`, `peak`) and annual closure
4. Profitability/loss channels and transition-fund feedback

This means carbon is endogenous to operations, not just post-processing.

### 2. Carbon equations and settlement logic

#### 2.1 Verified emissions and benchmark path

$$
Verified_i = Generation_i\cdot EF_i^{kg/MWh}/1000
$$

$$
B_{i,y}=CapIntensity_i\cdot Stringency(y)\cdot(1-tightening)^{(y-policy\_start)}
$$

#### 2.2 Free-allocation formula (machine level)

$$
A^{formula}_i=\left(\frac{B_{i,y}}{\max(\overline{I}^{prev3y}_i,\epsilon)}\right)\cdot \overline{E}^{prev3y}_i\cdot allocation\_fraction
$$

Where the 3-year terms are machine-level weighted history (`avg_emission_intensity_prev3y_tco2_mwh`, `avg_total_emissions_prev3y_tco2`).

#### 2.3 Issuance ceiling and auction split

$$
scale=\min\left(1,\frac{ceiling}{\sum_i A^{formula}_i}\right),\quad A^{issued}_i=A^{formula}_i\cdot scale
$$

$$
auction\_share^{eff}=auction\_share\cdot trade\_activity,
\quad
A^{free}_i=A^{issued}_i\cdot (1-auction\_share^{eff})
$$

#### 2.4 Abatement and compliance need
Endogenous (unless planned abatement is injected):

$$
if\ MAC_i\le E[p]_i:\quad abate_i = deficit_i\cdot \text{clamp}\left(\frac{E[p]_i-MAC_i}{\max(E[p]_i,\epsilon)},0,0.6\right)
$$

$$
surrender_i = Verified_i - abate_i
$$

$$
net\_need_i = surrender_i - (carry_i + free_i)
$$

#### 2.5 Sell-store action for surplus

$$
price\_signal_i = \text{clamp}\left(\frac{E[p]_i-floor}{ceiling-floor},0,1\right)
$$

$$
reserve\_share_i = \text{clamp}(w_t\cdot shrink\_signal + w_p\cdot price\_signal_i,0,r_{max})
$$

$$
Storage_i = Surplus_i\cdot reserve\_share_i,
\quad Offered_i = Surplus_i-Storage_i
$$

Only `Offered_i` enters asks.

#### 2.6 Session-weighted PSAM corridor
Session share `omega_s` is derived from dispatch MWh shares (fallback equal-share if zero dispatch).

$$
AllowanceRef_s = AllowanceRef_{annual}\cdot \omega_s
$$

$$
m_s=\max(m_{min}\cdot\omega_s,\rho\cdot AllowanceRef_s),
\quad
U_s=\frac{m_s}{\phi},
\quad
L_s=\kappa U_s,
\quad
C_s=\frac{U_s}{1-\phi}
$$

Flow rule:
- If bank > `C_s`: absorb
- If `U_s` < bank <= `C_s`: absorb down to `U_s`
- If bank < `L_s`: release up to `m_s` (bounded by reserve)

### 3. Dispatch realism additions that affect carbon flow

#### 3.1 Machine-level EAF calibration

$$
CF^{net}_{2026}=\frac{NettoMWh_{2026}}{Capacity\cdot8760},
\quad
EAF^{base}=\text{clamp}\left(\frac{CF^{net}_{2026}}{CF},eaf_{min},eaf_{max}\right)
$$

#### 3.2 Annual variance and optional outage overlay

$$
v_{y}=\text{clamp}(1+\sigma(2u-1),0.5,1.5),
\quad EAF^{eff}=EAF^{base}\cdot v_y
$$

Optional overlay applies planned and forced outage adjustments when enabled.

#### 3.3 Soft ToP floor (solver-safe)

$$
x^{peak}+x^{cycle}+x^{base}+s\ge contract\_min,
\quad s\ge0
$$

with penalty term in objective:

$$
\pi_{ToP}\cdot s
$$

This preserves contractual pressure without making LP infeasible.

ETS-conditioned contract floor intensity:

$$
IPP\_Production\_PercentCF=
\begin{cases}
30, & ETS\ ON\\
80, & ETS\ OFF
\end{cases}
$$

### 4. 2x2 policy design for tipping studies
Cases:
- weak benchmark + PSAM off
- weak benchmark + PSAM on (`psam_only` under weak benchmark switch)
- strong benchmark + PSAM off
- strong benchmark + PSAM on

Implemented case names:
- `no_psam_weak_benchmark`
- `strong_benchmark_only`
- `psam_only`
- `strong_benchmark_psam`

Thesis baseline labeling rule:
- `no_psam_weak_benchmark` is labeled as **ETS-off null** when run in `ETS OFF` mode (`ets0`).
- The same case name under `ETS ON` is a weak-policy control, not an ETS-off null.

Switchboard behavior (`_policy_case_config`):
- ETS follows base config (`enable_carbon_market` is not forcibly turned on by case switchboard).
- Weak benchmark uses reduced tightening from strong baseline.
- PSAM-off cases force `auction_share=0` and reserve-related intensities to off-state values.

ETS OFF interpretation in this 2x2 context:
- benchmark/PSAM case labels still define package structure,
- but carbon channels are inactive (`mean carbon price ~= 0`, no compliance-feedback loop),
- so observed transitions are driven by non-ETS structural channels (dispatch, expansion, retirement, demand, reliability).

Comparability rule:
- Keep all non-switchboard settings constant inside one series (same `bench`, `auc`, `phi`, `rho`, `mmin`, `cap`, credit/hysteresis toggles, uncertainty design, seeds).

### 5. Carbon-flow I/O pipeline

#### 5.1 Inputs
- Policy config and uncertainty multipliers from CLI/dashboard.
- Technology/plant mappings including machine identifiers and `Netto Production (MWh) 2026`.
- Cap-intensity/category schedules and optional credit/MAC datasets.

#### 5.2 Internal transformation chain
- Dispatch MWh -> machine verified emissions
- Verified + carry + free -> order book and settlement
- Settlement -> compliance costs/revenues -> profitability stress and fund dynamics
- End-year outputs update next-year expectations/support rates

#### 5.3 Outputs
Core files for carbon tracing:
- `cek-CarbonMarketLedger.csv`
- `cek-ComplianceStatus.csv`
- `cek-FreeAllocationAudit.csv`
- `cek-DispatchWithCarbon.csv`
- `cek-PlantProfitability.csv`
- `cek-TransitionSignalChain.csv`
- `cek-AvailabilityCalibrationMachine.csv`
- `cek-DispatchContractShortfall.csv`
- `tipping_run_summary.csv`
- `tipping_policy_summary.csv`

### 6. Robustness-map interpretation rule (important)
Single-series map uses only one series folder. Cumulative map aggregates multiple `tipping_run_summary.csv` files.

So this can happen without contradiction:
- Single series: `success` near 100%
- Cumulative map cell: around 60%

because cumulative includes older or different series folders unless you restrict selected folders.

#### 6.1 EOI renewable-share trend block (used by tipping summaries)
Although computed in tipping analysis (not carbon clearing), these fields are often interpreted together with carbon-policy outcomes:

$$
r_y^{RE}=RE\_share_y-\widehat{RE\_share}^{trend}_y
$$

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

$$
\tau_{ac\_re\_share}=KendallTau\!\left(\{(t_w,AC_w^{RE})\}_{w=m}^{N}\right),\quad
\tau_{var\_re\_share}=KendallTau\!\left(\{(t_w,VAR_w^{RE})\}_{w=m}^{N}\right)
$$

with `m = eoi_window` (default 5).

### 7. Calibration and validation method-step for carbon-power flow

#### 7.1 Calibration steps used in the thesis-release implementation
1. **Technology and mapping integrity**
   - Validate technology table schema before model start.
   - Ensure machine-level identity (`PPPowerPlantName`, `PPL3Machine`) is preserved for carbon accounting.
2. **Machine availability calibration**
   - Calibrate `EAF_base` from `Netto Production (MWh) 2026`.
   - Apply bounds `[machine_eaf_min, machine_eaf_max]`.
   - Export calibration rows to `cek-AvailabilityCalibrationMachine.csv`.
3. **Policy calibration structure**
   - Use roadmap-driven benchmark/stringency schedule.
   - Use phased ETS scope (`coal -> gas -> diesel`) from configured scope years.
4. **Session corridor calibration**
   - Scale PSAM corridor by session allowance share (`omega_s`) derived from dispatch.

#### 7.2 Validation steps used after each run
1. **Dispatch-emissions consistency**
   - Verify emissions are computed from dispatched MWh and machine factors.
2. **Allowance-flow consistency**
   - Check issuance scaling and free-allocation records in `cek-FreeAllocationAudit.csv`.
3. **Trade/compliance consistency**
   - Validate buy/sell balance and non-negative compliance gap in `cek-ParityValidation.csv`.
4. **Shortfall realism check**
   - Inspect soft-ToP slack outcomes in `cek-DispatchContractShortfall.csv`.
5. **End-to-end ledger traceability**
   - Reconcile `cek-CarbonMarketLedger.csv` with `cek-ComplianceStatus.csv` and dispatch rows.

#### 7.3 Practical pass criteria used in this project
- No schema failures in input loaders.
- Parity checks pass or provide explicit fast-mode skip notes.
- Carbon ledgers and compliance rows are present and internally reconcilable.
- Calibration artifacts are exported with run config for reproducibility (`run-config.json`).

\newpage

# Part IV - Generation Expansion and Retirement Logic

### 1. Coupled objective
This module enforces a reliability-first transition rule:
1. Identify fossil units under persistent profitability stress.
2. Test whether retirement is reliability-safe.
3. Require feasible replacement planning under construction-delay realism before retirement is accepted.
4. Feed transition-fund support and replacement backlog into next-year renewable expansion economics.

### 2. Retirement trigger (plant-level)

Annual generation:

$$
Gen_{i,y}^{MWh}=365\cdot(x^{peak}_{i,y}+x^{cycle}_{i,y}+x^{base}_{i,y})
$$

Implied operating margin proxy:

$$
Margin_{i,y}=Rev^{proxy}_{i,y}-Cost^{nonC}_{i,y}-Burden^{C}_{i,y}
$$

Fossil negative-margin persistence counter:

$$
NegYears_{i,y}=
\begin{cases}
NegYears_{i,y-1}+1, & fossil_i\land Gen_{i,y}>0\land Margin_{i,y}<0\\
0, & fossil_i\land \text{otherwise}\\
NegYears_{i,y-1}, & \text{non-fossil}
\end{cases}
$$

Eligibility condition:

$$
EligibleRetire_{i,y}=
\mathbb{1}[fossil_i\land Gen_{i,y}>0\land Age_{i,y}\ge A_{min,i}\land NegYears_{i,y}\ge N_{neg}\land not\_retired_i]
$$

Where:
- $A_{min,i}$ =

$$
\begin{cases}
PPLifetime_i, & retirement\_min\_age\_mode=lifetime\ \land\ PPLifetime_i>0\\
retirement\_min\_age\_years, & \text{fallback}
\end{cases}
$$

- $N_{neg}$ = `retirement_negative_margin_years`

### 3. Reliability-first acceptance gate
A candidate retirement is accepted only if all three checks pass:
1. Region pre-check reliability passes.
2. Reliability still passes after removing candidate unit.
3. Replacement plan is feasible under construction-delay rules.

Firm capacity credit used in reliability screens:

$$
FirmCap_i=
\begin{cases}
0.10\cdot Capacity_i, & wind\\
0.00\cdot Capacity_i, & solar\\
1.00\cdot Capacity_i, & \text{otherwise}
\end{cases}
$$

Reserve margin and N-1:

$$
RM_{r,y}=\frac{FirmTotal_{r,y}-Peak_{r,y}}{Peak_{r,y}}\cdot 100,
\quad
N{-}1_{r,y}=FirmTotal_{r,y}-LargestFirm_{r,y}-Peak_{r,y}
$$

Decision rule:

$$
RetireDecision_{i,y}=1 \iff PrePass_{r,y}\land AfterPass_{r,y}\land ReplacementPlanFeasible_{r,y,i}
$$

Accepted retirements are applied from next year:

$$
ForcedRetireYear_i=y+1
$$

### 4. Endogenous replacement expansion
When replacement is required, the model solves LP dispatch with candidate technology variables.
New units are materialized only if candidate dispatch is positive:

$$
x^{cand,peak}_k+x^{cand,cycle}_k+x^{cand,base}_k>0
$$

Candidate selection rules:
- Prefer `TOwner=3` technology rows, then fallback to any owner.
- Enforce `TCF >= rr_candidate_min_cf_percent`.
- Build one candidate bundle per technology code.

Renewable candidate-cost discount:

$$
d^{RE}_{r,y}=\text{clamp}\left(
\frac{E[p^C_{r,y}]}{400}
+SupportRate_y\cdot\epsilon_{fund}
+0.20\cdot BacklogPush_{r,y},
0,0.45\right)
$$

$$
BacklogPush_{r,y}=\text{clamp}\left(\frac{Backlog_{r,y}}{Demand^{MWh}_{r,y}},0,0.30\right)
$$

$$
c^{RE,adj}_{k,r,y}=c^{RE,raw}_{k,r,y}\cdot(1-d^{RE}_{r,y})
$$

With construction-delay enforcement, endogenous projects are queued and become eligible only at commissioning year:

$$
CommissionYear_k = QueueYear_k + ConstructionPeriod_k
$$

$$
ActiveBuild_{k,y}=\mathbb{1}[y\ge CommissionYear_k]
$$

If delay prevents adequacy in the current year, shortage/reliability failure is recorded; no emergency same-year commissioning bridge is used.

### 5. Transition-fund feedback loop
Annual renewable investment need and spending:

$$
Need^{RE}_y=\sum_r\sum_{tech\in RE}InvestmentValue_{r,tech,y}
$$

$$
Spend_y=\min(Balance^{fund}_y, Need^{RE}_y),
\quad
Balance^{fund}_{y+1}=Balance^{fund}_y+Inflow_y-Spend_y
$$

Next-year support-rate signal:

$$
SupportRate_{y+1}=\text{clamp}\left(\frac{Spend_y}{Need^{RE}_y},0,1\right)\cdot support^{max}
$$

Replacement backlog state update:

$$
Backlog_{r,y+1}=\max(0, Backlog_{r,y}+RetiredGen_{r,y}-NewREGen_{r,y})
$$

### 6. Lifetime retirement coupling
If lifetime enforcement is enabled, units are filtered by operating age:

$$
ActiveByLifetime_{i,y}=\mathbb{1}[y < PPYear_i+PPLifetime_i]
$$

Combined with policy retirement:

$$
Active_{i,y}=ActiveByLifetime_{i,y}\cdot\mathbb{1}[y < ForcedRetireYear_i]
$$

### 7. Diagnostic outputs to audit the transition path
Use these files to trace cause-effect:
- `cek-PlantProfitability.csv`: plant-level margins and retirement eligibility flags.
- `cek-RetirementCases.csv`: per-candidate retirement decision and gate reason.
- `cek-TransitionSignalChain.csv`: yearly causal chain (`carbon_price`, `retired_capacity`, `backlog`, `support_rate_next`, `fossil_generation_share`).
- `cek-TransitionSignalChain.png`: compact visual summary of the same chain.

### 8. Thesis-release implementation notes
- Retirement-cap share guard is currently disabled in transition-challenge mode (`capacity_cap_mw` not active).
- Reliability gate remains strict before and after retirement candidate screening.
- Expansion and retirement are solved in the same annual loop; they are not separate post-processing modules.
- Endogenous build delay is strict by default (`enforce_endogenous_build_construction_delay=True`).

\newpage

# Part V - Behavioral Learning and Metrics

### 1. Behavioral module purpose
The module adds bounded-rational adaptation for expected carbon price at region level while keeping dispatch/compliance structure unchanged.

### 2. Behavioral expectation equations
Let rules be: `adaptive`, `anchor`, `trend`, `mean_revert`.

Observed annual price is clamped:

$$
p^{obs}_{r,y}=\text{clamp}(VWAP_{r,y}, floor, ceiling)
$$

Weight update (if prior forecast for year exists):

$$
error_{k,r,y}=\frac{|\hat p^{prior}_{k,r,y}-p^{obs}_{r,y}|}{\max(p^{obs}_{r,y}, floor, 1)}
$$

$$
w'_{k,r,y}=\max(10^{-12},\ w_{k,r,y-1}\cdot e^{-\eta\cdot error_{k,r,y}})
$$

$$
w_{k,r,y}=\frac{w'_{k,r,y}}{\sum_j w'_{j,r,y}}
$$

with `eta = behavioral_learning_rate`.

Rule forecasts (year `y+1`):

$$
scarcity\_component=\rho\cdot scarcity_{r,y}
$$

$$
\hat p^{adaptive}_{r,y+1}=\text{clamp}(\lambda p^{obs}_{r,y} + (1-\lambda)E[p]_{r,y} + scarcity\_component, floor, ceiling)
$$

$$
\hat p^{anchor}_{r,y+1}=\text{clamp}(E[p]_{r,y}, floor, ceiling)
$$

$$
\hat p^{trend}_{r,y+1}=\text{clamp}(p^{obs}_{r,y}+0.5(p^{obs}_{r,y}-p^{obs}_{r,y-1})+scarcity\_component, floor, ceiling)
$$

$$
\hat p^{mean\_revert}_{r,y+1}=\text{clamp}(p^{obs}_{r,y}+0.5(\bar p^{tail}_{r,y}-p^{obs}_{r,y})+scarcity\_component, floor, ceiling)
$$

Expected next price:

$$
E[p]_{r,y+1}=\text{clamp}\left(\sum_k w_{k,r,y}\hat p^k_{r,y+1}, floor, ceiling\right)
$$

### 3. Metrics definitions

#### 3.0 EOI trend metrics used in tipping outputs (explicit)
For `m = eoi_window` and renewable-share series `RE_share_y`, the tipping pipeline computes:

$$
r_y^{RE}=RE\_share_y-\widehat{RE\_share}^{trend}_y
$$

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

$$
\tau_{ac\_re\_share}=KendallTau\!\left(\{(t_w,AC_w^{RE})\}_{w=m}^{N}\right),\quad
\tau_{var\_re\_share}=KendallTau\!\left(\{(t_w,VAR_w^{RE})\}_{w=m}^{N}\right)
$$

Guardrails in code:
- If `len(values) < max(m, 4)` or rolling points < 3, tau metrics return `0.0`.
- AC(1) falls back to `0.0` when one side of the lag-pair has zero standard deviation.

#### 3.1 BSR (buy-side pressure)

$$
BSR = \frac{Demand_{tCO2}}{\max(Supply_{tCO2},\epsilon)}
$$

Interpretation:
- `BSR > 1`: tighter market
- `BSR ~= 1`: balanced
- `BSR < 1`: surplus

#### 3.2 Compliance cost metrics
Plant-year actual cost:

$$
C^{actual}=carbon\_payment + credit\_cost + penalty + abatement\_cost - carbon\_revenue
$$

No-trade counterfactual:

$$
gap^{no\_trade}=\max(verified^{pre\_abatement}-(A^{carry}+A^{free}),0)
$$

$$
C^{no\_trade}=gap^{no\_trade}\cdot penalty\_rate
$$

Savings:

$$
Saving=C^{no\_trade}-C^{actual}
$$

$$
Saving\_share=\begin{cases}
\frac{Saving}{C^{no\_trade}}, & C^{no\_trade}>0\\
0, & C^{no\_trade}=0
\end{cases}
$$

Region/year and national/year values are sums (costs) and means/ratios where defined in code.

### 4. Exported columns (aligned names)
Primary column names used in scenario and tipping outputs:
- `bsr_demand_to_supply`
- `compliance_cost_actual_usd`
- `compliance_cost_no_trade_usd`
- `compliance_cost_saving_usd`
- `compliance_cost_saving_share`
- `mean_bsr_demand_to_supply` (run-level tipping summary)
- `mean_compliance_cost_saving_share` (run-level tipping summary)

### 5. Assumptions and limits
- Behavioral heterogeneity is regional (not firm-agent cognitive heterogeneity).
- Counterfactual is intentionally no-trade penalty baseline for speed and transparency.
- In fast tipping mode, fine-grained market rows may be skipped, but annual summary metrics remain available.

### 6. Calibration and validation method-step for behavioral/EOI metrics

#### 6.1 EOI threshold calibration sequence
1. Build control set from `policy_case == no_psam_weak_benchmark` under ETS OFF (`ets0`) for thesis ETS-off null calibration.
2. Prefer non-tipping control runs when sufficient sample is available.
3. If current-series control sample is small, optionally extend from cumulative control file.
4. Compute calibrated thresholds at quantile `q = 0.95` from control maxima:
   - `ac_threshold_calibrated`
   - `var_threshold_calibrated`
   - `coal_ac_threshold_calibrated`
   - `coal_var_threshold_calibrated`
   - `coal_ac2_threshold_calibrated`
5. Save calibration metadata and null distributions:
   - `right_panel_eoi_thresholds.csv`
   - `right_panel_eoi_ets_off_null_distribution.csv`
   - `fig_eoi_calibration_null_distributions.png`
   - `fig_eoi_calibration_scatter.png`

#### 6.2 EOI validation gates applied to each run
Trend gate:

$$
eoi\_trend\_gate=\mathbb{1}[\tau_{ac\_re\_share}>0\ \land\ \tau_{var\_re\_share}>0]
$$

Level gate:

$$
eoi\_level\_gate\_calibrated=
\mathbb{1}[eoi\_ac\_max\_pre\_transition\ge AC^*\ \land\ eoi\_var\_max\_pre\_transition\ge VAR^*]
$$

Final early-warning flag:

$$
early\_warning\_flag=eoi\_trend\_gate \cdot eoi\_level\_gate\_calibrated
$$

Coal resilience-loss gate is the analogous 3-signal gate (`AC`, `VAR`, `AC2`) with calibrated thresholds.

Coal level gate (symmetric pre-max basis):

$$
coal\_eoi\_level\_gate\_calibrated=
\mathbb{1}[
coal\_eoi\_ac\_max\_pre\_transition\ge AC^*_{coal}
\land
coal\_eoi\_var\_max\_pre\_transition\ge VAR^*_{coal}
\land
coal\_eoi\_ac2\_max\_pre\_transition\ge AC2^*_{coal}
]
$$

#### 6.3 Behavioral metric validation checks used in reporting
- Column-level type coercion to numeric before aggregation.
- Guardrail defaults (`0.0`) for short or degenerate rolling windows.
- Explicit threshold-source logging (`ets_off_null_source`, `ets_off_null_runs_used`) in threshold output.

#### 6.4 ETS-off null fallback status fields
When calibrating level thresholds, status is exported as:
- `calibrated`: thresholds computed from current ETS-off null rows.
- `fallback_ets_off_null_snapshot`: thresholds loaded from `right_panel_eoi_ets_off_null_thresholds.csv`.
- `unavailable_no_ets_off_null`: no control calibration rows and no snapshot available.

Interpretation hierarchy used in thesis outputs:
1. Trend gate (Kendall-based) is primary evidence of approach dynamics.
2. Level gate (calibrated threshold exceedance) is conservative confirmation.
3. Binary calibrated alert requires both trend and level conditions.

\newpage

# Part VI - Statistical Tipping Study and Thesis Goals

### 1. Thesis goals mapped to measurable model outputs

#### Goal G1: Detect early transition opportunities
Operational indicators:
- EOI trend metrics (`tau_ac_re_share`, `tau_var_re_share`)
- Carbon pressure and burden (`carbon_pressure_proxy_usd_tco2`, `effective_compliance_burden_usd_mwh`)
- Instability/stress signals (`stress_*` columns)

#### Goal G2: Identify whether and when tipping occurs
Primary outputs:
- `success_raw_tipping`
- `tipping_year`
- `success` (reliability-gated)

#### Goal G3: Compare policy leverage and robustness
Primary outputs:
- `tipping_policy_summary.csv` aggregate probabilities and timing
- `graph_values_robust_region_map.csv` and `fig_robust_region_map.png`
- cumulative package outputs when multiple series are combined

### 2. Statistical experiment design

#### 2.1 Policy-case IDs and 2x2 structure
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

#### 2.1b ETS mode as an orthogonal design switch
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

#### 2.2 Uncertainty design (LHS)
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

#### 2.3 Seed and replicate structure
Run seed formula:

$$
seed_{run}=rng\_seed + 100\cdot sample\_idx + seed\_idx
$$

Total runs:

$$
N_{runs} = N_{LHS}\cdot N_{seeds}\cdot N_{policy\_cases}
$$

### 3. Tipping endpoint and gate logic

#### 3.1 Sustained tipping endpoint
Tipping year is first year of a 3-year run where renewable share >= 0.5:

$$
T = \min\{y : RE\_share_y\ge0.5 \land RE\_share_{y+1}\ge0.5 \land RE\_share_{y+2}\ge0.5\}
$$

If no such run, tipping is not detected.

#### 3.2 Reliability-gated success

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

#### 3.3 Fast-mode semantics
When reliability recording is skipped:
- `reliability_skipped = 1`
- `reliability_pass = NaN`
- `success = NaN`
- `success_raw_tipping` still computed

#### 3.4 EOI trend definitions for `tau_ac_re_share` and `tau_var_re_share`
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

#### 3.5 Calibrated gate semantics (thesis-release implementation)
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

### 4. Robustness probabilities and aggregation modes

#### 4.1 Single-series robustness map
Within one `tipping_run_summary.csv`:

$$
P_{b,p}=\mathbb{E}[success\mid benchmark=b,\ psam=p]
$$

#### 4.2 Cumulative robustness map
Across selected series folders, summaries are concatenated first, then same bucket mean is computed.

This is why a single-series 100% can coexist with a cumulative ~60% value.

### 5. Reliability diagnostics used in tipping outputs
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

### 6. Practical reading guide for thesis figures/tables
1. Start from `tipping_policy_summary.csv` for policy-level comparisons.
2. Use `tipping_run_summary.csv` for distributional/uncertainty narratives.
3. Use `tipping_rm_fail_region_year.csv` to explain why reliability-gated success changes.
4. Use cumulative map only when intentionally combining multiple compatible series.
5. For strict 2x2 inference, keep one design key constant and avoid mixing old/new series.

### 7. Common misinterpretations to avoid
- Confusing `success_raw_tipping` with `success` (reliability-gated).
- Reading cumulative map as if it were single-series output.
- Comparing cases across different design keys (`bench/auc/phi/rho/mmin/cap/...`) without noting the mismatch.

### 8. Calibration and validation workflow for tipping studies

#### 8.1 Step-by-step method used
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

#### 8.2 Validation checks used for interpretability
- **Design parity check**: every policy case must contain identical `sample_id` set and uncertainty mapping.
- **Schema check**: required columns exist in run summary and policy summary outputs.
- **Reliability reconciliation**: grouped fail counts from `tipping_rm_fail_region_year.csv` must match run-level fail diagnostics.
- **Control-source traceability**: threshold file records control source and number of control runs used.
- **Aggregation-scope check**: label and report whether results are single-series or cumulative-across-series.

#### 8.3 Recommended acceptance rule before thesis interpretation
Use policy-level claims only if all are true:
1. same design key across compared cases,
2. same LHS sample matrix and seed schedule,
3. reliability diagnostics reconciled,
4. EOI calibration metadata present and traceable.

### 9. Symbol table
| Symbol | Definition | Unit | Source variable |
|---|---|---|---|
| $N_{LHS}$ | Number of LHS samples | count | `lhs_samples` |
| $N_{seeds}$ | Seeds per sample | count | `seeds_per_sample` |
| $T$ | Tipping year (first sustained run start year) | year | `tipping_year` |
| $P_{b,p}$ | Success probability in benchmark-PSAM cell | probability | map from `success` |
| RM fail row | Reliability screen fail event | binary row event | `reserve_margin_post_status` |

\newpage

# Part VII - Dashboard Operations Guide

### 1. Purpose
This guide explains how to run and use the live dashboard for:
- single scenario simulation,
- tipping-study batch runs,
- right-panel thesis indicators and exported outputs.

### 2. Prerequisites
- Python virtual environment with project dependencies installed.
- Working directory set to the repository root.

### 3. Launch Dashboard (Terminal)
Use this command from repository root:

```bash
python -m carbontipping_abm.run --live-dashboard
```

If you use PowerShell and a local venv:

```powershell
.\.venv\Scripts\Activate.ps1
python -m carbontipping_abm.run --live-dashboard
```

### 4. Core Workflow
1. Set policy/design sliders and uncertainty multipliers in the left panel.
2. Click `Run Scenario` for a single full-horizon simulation.
3. Review:
   - transition charts,
   - carbon market charts,
   - system indicators,
   - right-panel research question answers.
4. For batch evidence, configure tipping-study controls and click `Run Tipping Study`.

### 5. Tipping Study in Dashboard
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

### 6. Main Output Locations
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

### 6.1 ETS ON/OFF run matrix (tipping study)
| Mode | Checkbox | Carbon market price/compliance channels | Dispatch/expansion/reliability | Typical folder token |
|---|---|---|---|---|
| ETS ON | unchecked | Active | Active | `ets1` |
| ETS OFF | checked | Inactive (expected near-zero carbon-price/compliance feedback) | Active | `ets0` |

Thesis control convention:
- Use policy case `no_psam_weak_benchmark` with `ETS OFF` (`ets0`) as the ETS-off null baseline.
- The same policy case with `ETS ON` is a weak-policy package, not an ETS-off null.

### 7. Worker and stability behavior
- On Windows tipping-study runs, requested `parallel_workers` are capped to `4` for stability.
- Dashboard tipping subprocess also uses:
  - `--max-queued-futures-per-worker 1`
  - Thread caps in environment: `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`
- Dashboard default tipping overrides for memory stability:
  - `--no-use-prebuilt-availability-schedule`
  - `--no-enable-stochastic-outage-overlay`
  - `--enable-annual-availability-variance`

### 8. Useful CLI Variants (Without Dashboard)
Run tipping study directly from CLI:

```bash
python -m carbontipping_abm.run --run-tipping-study
```

Run right-panel-only tipping outputs (faster exports):

```bash
python -m carbontipping_abm.run --run-tipping-study --tipping-right-panel-only
```

### 9. Troubleshooting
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

\newpage

# Part VIII - Library Usage and Credits

### Scope
This document inventories external libraries imported by the current `carbontipping_abm` package, explains where they are used in the latest model build, and records attribution/credit metadata for thesis and software appendix use.

Inventory basis:
- Static import scan of `carbontipping_abm/**/*.py`
- Local runtime metadata check (`importlib.metadata`) in the active environment
- Cross-check against current model behaviors in:
  - `carbontipping_abm/model.py`
  - `carbontipping_abm/carbon_market.py`
  - `carbontipping_abm/tipping_analysis.py`
  - `carbontipping_abm/dashboard_live.py`

### Third-Party Libraries
| Library | Current status (local env) | How it is used in current model files | Main files | Source / project page | License / credit note |
|---|---|---|---|---|---|
| `mesa` | Installed (`3.5.1`) | Core ABM scaffold (`Model`, `Agent`, `DataCollector`), run-loop ownership, agent data collection | `carbontipping_abm/model.py`, `carbontipping_abm/agents.py` | https://mesa.readthedocs.io/ ; https://github.com/projectmesa/mesa | Apache-2.0 (credit: Project Mesa contributors) |
| `numpy` | Installed (`2.4.2`) | RNG streams, numeric transforms, availability/outage variance schedules, vectorized helper calculations, plotting support arrays | `carbontipping_abm/model.py`, `carbontipping_abm/carbon_market.py`, `carbontipping_abm/tipping_analysis.py`, `carbontipping_abm/dashboard_live.py` | https://numpy.org ; https://github.com/numpy/numpy | BSD-style (credit: NumPy developers) |
| `pandas` | Installed (`2.3.3`) | CSV/Excel ingestion, run-summary tables, right-panel outputs, cumulative/statistical reporting tables | `carbontipping_abm/data_loader.py`, `carbontipping_abm/model.py`, `carbontipping_abm/tipping_analysis.py` | https://pandas.pydata.org ; https://github.com/pandas-dev/pandas | BSD 3-Clause (credit: pandas contributors) |
| `scipy` | Installed (`1.16.2`) | Dispatch LP solve (`scipy.optimize.linprog`) and sparse matrix build for LP constraints (`scipy.sparse`) | `carbontipping_abm/model.py` | https://scipy.org ; https://github.com/scipy/scipy | BSD 3-Clause (credit: SciPy contributors) |
| `matplotlib` | Installed (`3.10.7`) | Embedded dashboard charts (including PSAM explorer), tipping-study figures, right-panel and chapter figure generation | `carbontipping_abm/dashboard_live.py`, `carbontipping_abm/model.py`, `carbontipping_abm/tipping_analysis.py` | https://matplotlib.org ; https://github.com/matplotlib/matplotlib | Matplotlib license (BSD-compatible; credit: Matplotlib Development Team) |
| `geopandas` | Optional import (not installed in current env) | Optional GIS shapefile loading pathway in data loader (`load_map`) | `carbontipping_abm/data_loader.py` | https://geopandas.org ; https://github.com/geopandas/geopandas | BSD 3-Clause (credit: GeoPandas contributors) |

### Python Standard Library Modules In Use
These modules are part of Python (PSF License) and generally do not need standalone third-party citation in thesis software credits.

Observed imports in current `carbontipping_abm` package:
- `argparse`
- `ast`
- `concurrent.futures`
- `csv`
- `dataclasses`
- `datetime`
- `gc`
- `hashlib`
- `json`
- `math`
- `os`
- `pathlib`
- `queue`
- `re`
- `subprocess`
- `sys`
- `threading`
- `time`
- `tkinter`
- `typing`
- `urllib.request`

Python standard library references:
- https://docs.python.org/3/library/
- https://www.python.org/

### Usage Notes By Subsystem (Model Release)
#### Core ABM, dispatch, and carbon coupling
- Mesa manages model/agent structure and data collection.
- SciPy powers constrained LP dispatch solves (including soft-ToP slack handling).
- NumPy supports annual stochastic draws, machine-availability variance, and numeric transforms.
- pandas structures model outputs and audit tables for parity/carbon-flow diagnostics.

#### Tipping-study orchestration and analytics
- `concurrent.futures.ProcessPoolExecutor` manages parallel tipping runs with queue controls.
- pandas and NumPy build run-level and policy-level summaries.
- Matplotlib renders EOI/right-panel and cumulative analysis figures.

#### Dashboard and communication layer
- Tkinter/ttk provides desktop interface and controls.
- Matplotlib embeds interactive visual components (including PSAM logic explorer).
- Standard-library subprocess/thread/queue modules support long-run task orchestration and status updates.

### Attribution Guidance For Thesis / Reports
Recommended citation/credit practice:
1. In Methods, name core stack explicitly: Mesa, NumPy, pandas, SciPy, Matplotlib.
2. In software appendix, include project links from the table above.
3. If GIS map loading path is used, include GeoPandas attribution.
4. Keep repository `LICENSE` and any citation metadata (`CITATION.cff`) with archival package.

### Reproducibility Note
To refresh this document after code/env changes:
1. Re-run import inventory over `carbontipping_abm/**/*.py`.
2. Re-check installed versions in the active environment.
3. Update `Last updated`, version fields, and subsystem usage notes.
