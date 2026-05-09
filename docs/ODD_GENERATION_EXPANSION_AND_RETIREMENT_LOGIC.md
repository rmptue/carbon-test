# ODD Addendum: Generation Expansion and Retirement Coupling

## Terminology Lock (Shared Across ODDs)
- `ETS ON` vs `ETS OFF` follows `enable_carbon_market`.
- `success_raw_tipping`, `reliability_pass`, `success` are unchanged and defined in the integrated ODD handbook.
- EOI metadata used in tipping summaries remains `calibration_basis=pre_max_ets_off_null_q95`, `level_gate_basis=pre_max_scenario`.

## 1. Coupled objective
This module enforces a reliability-first transition rule:
1. Identify fossil units under persistent profitability stress.
2. Test whether retirement is reliability-safe.
3. Require feasible replacement planning under construction-delay realism before retirement is accepted.
4. Feed transition-fund support and replacement backlog into next-year renewable expansion economics.

## 2. Retirement trigger (plant-level)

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

## 3. Reliability-first acceptance gate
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

## 4. Endogenous replacement expansion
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

## 5. Transition-fund feedback loop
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

## 6. Lifetime retirement coupling
If lifetime enforcement is enabled, units are filtered by operating age:

$$
ActiveByLifetime_{i,y}=\mathbb{1}[y < PPYear_i+PPLifetime_i]
$$

Combined with policy retirement:

$$
Active_{i,y}=ActiveByLifetime_{i,y}\cdot\mathbb{1}[y < ForcedRetireYear_i]
$$

## 7. Diagnostic outputs to audit the transition path
Use these files to trace cause-effect:
- `cek-PlantProfitability.csv`: plant-level margins and retirement eligibility flags.
- `cek-RetirementCases.csv`: per-candidate retirement decision and gate reason.
- `cek-TransitionSignalChain.csv`: yearly causal chain (`carbon_price`, `retired_capacity`, `backlog`, `support_rate_next`, `fossil_generation_share`).
- `cek-TransitionSignalChain.png`: compact visual summary of the same chain.

## 8. Thesis-release implementation notes
- Retirement-cap share guard is currently disabled in transition-challenge mode (`capacity_cap_mw` not active).
- Reliability gate remains strict before and after retirement candidate screening.
- Expansion and retirement are solved in the same annual loop; they are not separate post-processing modules.
- Endogenous build delay is strict by default (`enforce_endogenous_build_construction_delay=True`).
