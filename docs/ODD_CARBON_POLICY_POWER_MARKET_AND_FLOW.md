# ODD Addendum: Carbon Policy, Power-Market Coupling, and Carbon Flow I/O

## Terminology Lock (Shared Across ODDs)
- `ETS ON`: `enable_carbon_market=True`; carbon channels affect expectations/compliance/economics.
- `ETS OFF`: `enable_carbon_market=False`; dispatch/expansion/reliability still run, carbon channels are inactive.
- `success_raw_tipping`, `reliability_pass`, `success` keep the same definitions as in the integrated ODD handbook.
- EOI basis in right-panel outputs: `calibration_basis=pre_max_ets_off_null_q95`, `level_gate_basis=pre_max_scenario`.

## 1. Coupling architecture
Annual sequence links physical dispatch and carbon compliance in one loop:
1. Demand and LP dispatch
2. Emissions from dispatch volume
3. Carbon sessions (`base`, `cycle`, `peak`) and annual closure
4. Profitability/loss channels and transition-fund feedback

This means carbon is endogenous to operations, not just post-processing.

## 2. Carbon equations and settlement logic

### 2.1 Verified emissions and benchmark path

$$
Verified_i = Generation_i\cdot EF_i^{kg/MWh}/1000
$$

$$
B_{i,y}=CapIntensity_i\cdot Stringency(y)\cdot(1-tightening)^{(y-policy\_start)}
$$

### 2.2 Free-allocation formula (machine level)

$$
A^{formula}_i=\left(\frac{B_{i,y}}{\max(\overline{I}^{prev3y}_i,\epsilon)}\right)\cdot \overline{E}^{prev3y}_i\cdot allocation\_fraction
$$

Where the 3-year terms are machine-level weighted history (`avg_emission_intensity_prev3y_tco2_mwh`, `avg_total_emissions_prev3y_tco2`).

### 2.3 Issuance ceiling and auction split

$$
scale=\min\left(1,\frac{ceiling}{\sum_i A^{formula}_i}\right),\quad A^{issued}_i=A^{formula}_i\cdot scale
$$

$$
auction\_share^{eff}=auction\_share\cdot trade\_activity,
\quad
A^{free}_i=A^{issued}_i\cdot (1-auction\_share^{eff})
$$

### 2.4 Abatement and compliance need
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

### 2.5 Sell-store action for surplus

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

### 2.6 Session-weighted PSAM corridor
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

## 3. Dispatch realism additions that affect carbon flow

### 3.1 Machine-level EAF calibration

$$
CF^{net}_{2026}=\frac{NettoMWh_{2026}}{Capacity\cdot8760},
\quad
EAF^{base}=\text{clamp}\left(\frac{CF^{net}_{2026}}{CF},eaf_{min},eaf_{max}\right)
$$

### 3.2 Annual variance and optional outage overlay

$$
v_{y}=\text{clamp}(1+\sigma(2u-1),0.5,1.5),
\quad EAF^{eff}=EAF^{base}\cdot v_y
$$

Optional overlay applies planned and forced outage adjustments when enabled.

### 3.3 Soft ToP floor (solver-safe)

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

## 4. 2x2 policy design for tipping studies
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

## 5. Carbon-flow I/O pipeline

### 5.1 Inputs
- Policy config and uncertainty multipliers from CLI/dashboard.
- Technology/plant mappings including machine identifiers and `Netto Production (MWh) 2026`.
- Cap-intensity/category schedules and optional credit/MAC datasets.

### 5.2 Internal transformation chain
- Dispatch MWh -> machine verified emissions
- Verified + carry + free -> order book and settlement
- Settlement -> compliance costs/revenues -> profitability stress and fund dynamics
- End-year outputs update next-year expectations/support rates

### 5.3 Outputs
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

## 6. Robustness-map interpretation rule (important)
Single-series map uses only one series folder. Cumulative map aggregates multiple `tipping_run_summary.csv` files.

So this can happen without contradiction:
- Single series: `success` near 100%
- Cumulative map cell: around 60%

because cumulative includes older or different series folders unless you restrict selected folders.

### 6.1 EOI renewable-share trend block (used by tipping summaries)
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

## 7. Calibration and validation method-step for carbon-power flow

### 7.1 Calibration steps used in the thesis-release implementation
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

### 7.2 Validation steps used after each run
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

### 7.3 Practical pass criteria used in this project
- No schema failures in input loaders.
- Parity checks pass or provide explicit fast-mode skip notes.
- Carbon ledgers and compliance rows are present and internally reconcilable.
- Calibration artifacts are exported with run config for reproducibility (`run-config.json`).
