# ODD Addendum: Behavioral Learning and Carbon-Market Metrics

## Terminology Lock (Shared Across ODDs)
- `ETS ON` vs `ETS OFF` follows `enable_carbon_market` from run/tipping config.
- `success_raw_tipping`, `reliability_pass`, `success` definitions are unchanged (see the integrated ODD handbook).
- EOI metadata exported with right-panel outputs:
  - `calibration_basis = pre_max_ets_off_null_q95`
  - `level_gate_basis = pre_max_scenario`

## 1. Behavioral module purpose
The module adds bounded-rational adaptation for expected carbon price at region level while keeping dispatch/compliance structure unchanged.

## 2. Behavioral expectation equations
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

## 3. Metrics definitions

### 3.0 EOI trend metrics used in tipping outputs (explicit)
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

### 3.1 BSR (buy-side pressure)

$$
BSR = \frac{Demand_{tCO2}}{\max(Supply_{tCO2},\epsilon)}
$$

Interpretation:
- `BSR > 1`: tighter market
- `BSR ~= 1`: balanced
- `BSR < 1`: surplus

### 3.2 Compliance cost metrics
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

## 4. Exported columns (aligned names)
Primary column names used in scenario and tipping outputs:
- `bsr_demand_to_supply`
- `compliance_cost_actual_usd`
- `compliance_cost_no_trade_usd`
- `compliance_cost_saving_usd`
- `compliance_cost_saving_share`
- `mean_bsr_demand_to_supply` (run-level tipping summary)
- `mean_compliance_cost_saving_share` (run-level tipping summary)

## 5. Assumptions and limits
- Behavioral heterogeneity is regional (not firm-agent cognitive heterogeneity).
- Counterfactual is intentionally no-trade penalty baseline for speed and transparency.
- In fast tipping mode, fine-grained market rows may be skipped, but annual summary metrics remain available.

## 6. Calibration and validation method-step for behavioral/EOI metrics

### 6.1 EOI threshold calibration sequence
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

### 6.2 EOI validation gates applied to each run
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

### 6.3 Behavioral metric validation checks used in reporting
- Column-level type coercion to numeric before aggregation.
- Guardrail defaults (`0.0`) for short or degenerate rolling windows.
- Explicit threshold-source logging (`ets_off_null_source`, `ets_off_null_runs_used`) in threshold output.

### 6.4 ETS-off null fallback status fields
When calibrating level thresholds, status is exported as:
- `calibrated`: thresholds computed from current ETS-off null rows.
- `fallback_ets_off_null_snapshot`: thresholds loaded from `right_panel_eoi_ets_off_null_thresholds.csv`.
- `unavailable_no_ets_off_null`: no control calibration rows and no snapshot available.

Interpretation hierarchy used in thesis outputs:
1. Trend gate (Kendall-based) is primary evidence of approach dynamics.
2. Level gate (calibrated threshold exceedance) is conservative confirmation.
3. Binary calibrated alert requires both trend and level conditions.
