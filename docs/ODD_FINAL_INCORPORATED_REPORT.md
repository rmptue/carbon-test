# Executive ODD Summary - CarbonTippingABM

- **Author:** Anjar Adhiyoso
- **Version:** 1.0
- **Date:** 7 May 2026

This executive ODD summary documents the CarbonTippingABM model used in the thesis dissertation by Anjar Adhiyoso. It is written as a thesis-release Version 1.0 model description and is linked to the dissertation through Appendix C, where the separate technical ODD document is identified as part of the thesis evidence package. The public thesis-release repository is `https://github.com/anjarANU/CarbonTippingABM`.

The model description follows the ODD tradition for agent-based and individual-based simulation models: it states the purpose of the model, identifies represented entities and state variables, describes the process schedule, explains design concepts, and records the key submodels, inputs, outputs, and validation traces needed for interpretation and replication.

## Model Purpose

CarbonTippingABM is a yearly agent-based model with linear-programming dispatch and carbon-market feedback. It evaluates whether carbon-pricing policy packages can accelerate a sustained renewable-energy transition in the Indonesian power-sector case while maintaining reliability screening.

The model is designed for policy experimentation rather than point forecasting. Its main analytical purpose is to compare transition timing, early-opportunity indicators, robustness under uncertainty, and mechanism pathways across a no-policy ETS-off null and three ETS-on policy packages.

## Model Scope

The model represents annual electricity demand, dispatch, generation investment, retirement pressure, carbon-market settlement, and selected behavioural responses. The core computational boundary is the power-sector transition problem, not a full macroeconomic equilibrium. Regional demand and power-plant technology data are represented at the level needed to test policy-tipping mechanisms.

Two ETS modes are used:

- `ETS ON`: carbon-market price, compliance, allowance, and policy-feedback channels are active.
- `ETS OFF`: carbon-market feedback channels are disabled, while demand, dispatch, expansion, retirement, and reliability screening continue to run.

The thesis ETS-off null is the `no_psam_weak_benchmark` case in `ETS OFF` mode. The same policy label in `ETS ON` is not treated as the no-policy null.

## Core Causal Chain

Each annual step follows a coupled power-market and carbon-policy sequence:

1. Demand is calculated and split into peak, cycle, and base load blocks.
2. Available generation is adjusted for machine-level availability and annual variance.
3. Dispatch is solved through a cost-minimising linear programme with soft take-or-pay constraints.
4. Emissions are calculated from dispatched generation and emission factors.
5. When ETS is active, carbon-market sessions clear allowance supply and demand.
6. Compliance costs, trading positions, banking, and strategic storage are updated.
7. Profitability stress, retirement eligibility, replacement needs, and transition-fund support are updated.
8. Reliability and tipping indicators are recorded for interpretation.

## Key Equations Used For Interpretation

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

## Locked Thesis Terminology

- `success_raw_tipping`: sustained renewable-threshold event before reliability screening.
- `reliability_pass`: no reliability-matrix failure row after reserve-margin screening.
- `success`: sustained tipping that also passes the reliability gate.
- `calibration_basis = pre_max_ets_off_null_q95`: calibrated EOI threshold basis from the ETS-off null pre-transition maximum distribution.
- `level_gate_basis = pre_max_scenario`: scenario-level gate evaluated on the same pre-transition maximum basis.
- `robustness probability`: mean `success` within a policy bucket or cumulative policy set.

## Experiment Design

The thesis tipping study uses a matched policy-comparison design. Four policy cases are evaluated across the same uncertainty and seed structure:

- ETS-off null: no PSAM and weak benchmark under ETS OFF.
- Strong benchmark only.
- PSAM only.
- Strong benchmark plus PSAM.

Uncertainty is represented through Latin Hypercube Sampling over demand growth, fuel price, renewable return, and technology learning. Stochastic seeds are repeated within each LHS sample to separate structural policy effects from sampled uncertainty and run-level stochasticity.

## Validation And Traceability

Model interpretation relies on exported audit files rather than narrative claims alone. The key validation traces include parity checks, availability calibration, free-allocation audit rows, carbon-market ledgers, compliance status, reliability-matrix outputs, tipping run summaries, and EOI threshold files.

The practical interpretation rule is that policy comparisons should be made only where compared cases share the same design key, LHS sample schedule, seed structure, ETS-mode interpretation, reliability checks, and EOI calibration metadata.

## Boundary Conditions

The model should be interpreted as a policy-transition ABM with dispatch, carbon-market, and behavioural feedback modules. It is not a full macroeconomic model, a unit-commitment model, or a predictive forecast of individual plant decisions. Reliability screening is intentionally conservative in tipping studies, and generated outputs are designed for comparative inference across policy cases.

## Baseline Lineage Credit

This ODD documentation is the canonical location for inherited model and data-lineage credit. CarbonTippingABM is a Python thesis model that retains selected baseline data-architecture and historical-planning concepts from the PowerGen-ABM / Al Irsyad et al. model lineage, including Al Irsyad et al. (2020), Journal of Environmental Management, https://doi.org/10.1016/j.jenvman.2019.109669.
