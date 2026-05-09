"""Runner for CarbonTippingABM."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Literal, cast

from carbontipping_abm.model import ModelConfig, CarbonTippingABMModel


def _parse_year_value_map(raw: str, *, value_type: type[float] | type[int]) -> dict[int, float] | dict[int, int]:
    """Parse mapping strings like '2023=1.0,2025=0.95'."""
    text = str(raw).strip()
    if not text:
        return {}
    out: dict[int, float] | dict[int, int] = {}
    for part in text.split(","):
        token = part.strip()
        if not token:
            continue
        if "=" not in token:
            raise ValueError(f"Invalid mapping token '{token}'. Expected 'year=value'.")
        y_raw, v_raw = token.split("=", 1)
        year = int(y_raw.strip())
        if value_type is int:
            out[year] = int(float(v_raw.strip()))
        else:
            out[year] = float(v_raw.strip())
    return out


def _build_scope_schedule(policy_start_year: int, gas_year: int, diesel_year: int) -> dict[int, list[str]]:
    """Build ETS scope expansion schedule (coal -> gas -> diesel)."""
    schedule: dict[int, list[str]] = {
        int(policy_start_year): ["coal"],
    }
    schedule[int(gas_year)] = ["coal", "gas"]
    schedule[int(diesel_year)] = ["coal", "gas", "diesel"]
    return dict(sorted(schedule.items(), key=lambda kv: kv[0]))


def _build_phase_schedule(policy_start_year: int, gas_year: int, diesel_year: int) -> dict[int, int]:
    """Build policy phase index schedule aligned with scope expansion years."""
    schedule: dict[int, int] = {
        int(policy_start_year): 1,
        int(gas_year): 2,
        int(diesel_year): 3,
    }
    return dict(sorted(schedule.items(), key=lambda kv: kv[0]))


def _resolve_tipping_campaign_dirs(
    args: argparse.Namespace,
) -> tuple[Path | None, Path | None, Path | None, str | None]:
    """Resolve optional campaign root + canonical subfolders."""
    raw_campaign_id = str(getattr(args, "tipping_campaign_id", "")).strip()
    raw_campaign_root = getattr(args, "tipping_campaign_root", None)
    if not raw_campaign_id and raw_campaign_root is None:
        return None, None, None, None

    campaign_id = raw_campaign_id or datetime.now().strftime("campaign_%Y%m%d_%H%M%S")
    campaign_base = Path(raw_campaign_root) if raw_campaign_root is not None else (args.output_dir / "tipping-study" / "campaigns")
    campaign_root = campaign_base / campaign_id
    series_root = campaign_root / "series"
    cumulative_root = campaign_root / "cumulative"
    manifest_root = campaign_root / "manifest"
    return series_root, cumulative_root, manifest_root, campaign_id


def parse_args() -> argparse.Namespace:
    """Define and parse CLI arguments for scenario runs, dashboard, and tipping study."""
    parser = argparse.ArgumentParser(description="Run CarbonTippingABM model")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("output"))
    parser.add_argument("--start-year", type=int, default=2010)
    parser.add_argument("--final-year", type=int, default=2040)
    parser.add_argument("--calibration-start-year", type=int, default=2010)
    parser.add_argument("--validation-start-year", type=int, default=2017)
    parser.add_argument("--policy-start-year", type=int, default=2023)
    parser.add_argument("--print-from-year", type=int, default=2010)
    parser.add_argument("--print-to-year", type=int, default=2040)
    parser.add_argument("--scenario", type=str, default="RUPTL (existing plan)")
    parser.add_argument(
        "--output-currency",
        type=str,
        default="USD",
        choices=["USD", "IDR"],
        help="Display currency for reported economic outputs.",
    )
    parser.add_argument("--target-region-count", type=int, default=26)
    parser.add_argument("--code-number", type=int, default=1)
    parser.add_argument("--energy-price-probability", type=float, default=1.0)
    parser.add_argument("--technology-price-probability", type=float, default=1.0)
    parser.add_argument("--var-cost-probability", type=float, default=1.0)
    parser.add_argument("--cf-probability", type=float, default=0.0)
    parser.add_argument("--sensitivity-step-percent", type=float, default=5.0)
    parser.add_argument("--stochastic-enabled", action="store_true")
    parser.add_argument("--stochastic-scale-percent", type=float, default=0.0)
    parser.add_argument(
        "--freeze-tech-to-base-year",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--tech-base-year", type=int, default=2016)
    parser.add_argument(
        "--tech-dataset",
        type=str,
        default="2016",
        choices=["2016", "2020", "auto"],
        help="Select technology CSV set. Use --technology-csv-name for an explicit file.",
    )
    parser.add_argument(
        "--technology-csv-name",
        type=str,
        default=None,
        help="Explicit technology CSV filename under data-dir (for example: data technology 2020.csv).",
    )
    parser.add_argument(
        "--strict-tech-validation",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fail fast if technology CSV schema validation fails.",
    )
    parser.add_argument(
        "--rng-seed",
        type=int,
        default=42,
        help="Base stochastic seed for model-side draws (including availability variance).",
    )
    parser.add_argument(
        "--run-full-horizon",
        action="store_true",
        help="Run from start year to final year instead of one-step sanity run",
    )
    parser.add_argument(
        "--run-batches",
        action="store_true",
        help="Run calibration, validation, and policy phases to separate output folders.",
    )
    parser.add_argument(
        "--enable-carbon-market",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable hybrid carbon market module (dispatch + compliance accounting).",
    )
    parser.add_argument("--benchmark-tightening-rate", type=float, default=0.02)
    parser.add_argument(
        "--stringency-roadmap",
        type=str,
        default="2023=1.0,2025=0.95,2028=0.90",
        help="Roadmap multiplier by year, e.g. '2023=1.0,2025=0.95,2028=0.90'",
    )
    parser.add_argument(
        "--category-phase-start-year",
        type=str,
        default="1=2024,2=2023,3=2023,4=2023,5=2025,6=2025,7=2025,8=2028,9=2028",
        help="Category phase schedule, e.g. '1=2024,2=2023,...'.",
    )
    parser.add_argument("--policy-reform-start-year", type=int, default=2025)
    parser.add_argument("--pre-reform-trade-activity-factor", type=float, default=0.15)
    parser.add_argument("--auction-share", type=float, default=0.30)
    parser.add_argument("--reserve-absorb-share", type=float, default=0.20)
    parser.add_argument("--scarcity-trigger", type=float, default=1.05)
    parser.add_argument(
        "--enable-machine-eaf-derating",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply machine-level availability derating calibrated from Netto Production (MWh) 2026.",
    )
    parser.add_argument(
        "--machine-eaf-min",
        type=float,
        default=0.05,
        help="Lower clamp for machine-level equivalent availability factor (EAF).",
    )
    parser.add_argument(
        "--machine-eaf-max",
        type=float,
        default=1.0,
        help="Upper clamp for machine-level equivalent availability factor (EAF).",
    )
    parser.add_argument(
        "--top-mode",
        type=str,
        default="soft",
        choices=["soft"],
        help="Take-or-Pay enforcement mode. Current release supports only soft contract-floor mode.",
    )
    parser.add_argument(
        "--top-shortfall-penalty-usd-per-mwh",
        type=float,
        default=80.0,
        help="Penalty proxy (USD/MWh) for unmet ToP contracted minimum dispatch.",
    )
    parser.add_argument(
        "--ipp-production-percent-cf-ets-on",
        type=float,
        default=30.0,
        help="IPP contract floor as percent of CF when ETS is enabled.",
    )
    parser.add_argument(
        "--ipp-production-percent-cf-ets-off",
        type=float,
        default=80.0,
        help="IPP contract floor as percent of CF when ETS is disabled.",
    )
    parser.add_argument(
        "--enable-stochastic-outage-overlay",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable optional stochastic outage overlay on top of deterministic machine EAF derating.",
    )
    parser.add_argument(
        "--planned-outage-share-default",
        type=float,
        default=0.03,
        help="Default planned outage share applied when stochastic outage overlay is enabled.",
    )
    parser.add_argument(
        "--forced-outage-rate-default",
        type=float,
        default=0.02,
        help="Default forced outage probability applied when stochastic outage overlay is enabled.",
    )
    parser.add_argument(
        "--machine-outage-seed-override-csv",
        type=str,
        default="machine_outage_seed_base.csv",
        help=(
            "Optional CSV under data-dir used to override per-machine outage seed and EAF base. "
            "Set empty string to disable."
        ),
    )
    parser.add_argument(
        "--availability-schedule-csv",
        type=str,
        default="availability_variance_schedule.csv",
        help=(
            "Optional prebuilt schedule CSV (seed,year,machine,variance/outage) under data-dir. "
            "Set empty string to disable."
        ),
    )
    parser.add_argument(
        "--use-prebuilt-availability-schedule",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use prebuilt availability schedule lookup for current rng seed when available.",
    )
    parser.add_argument(
        "--enable-annual-availability-variance",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply annual machine-level availability variance (seeded) so dispatch differs across run seeds.",
    )
    parser.add_argument(
        "--availability-variance-ipp-share",
        type=float,
        default=0.10,
        help="Max +/- annual availability variance share for IPP units.",
    )
    parser.add_argument(
        "--availability-variance-non-ipp-share",
        type=float,
        default=0.05,
        help="Max +/- annual availability variance share for PLN-owned and non-IPP units.",
    )
    parser.add_argument(
        "--priority-trade-overrules",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Keep market-price clearing first, then prefer PLN / PLN IP / PLN NP counterparties "
            "only when multiple sellers share the same best ask."
        ),
    )
    parser.add_argument("--psam-intake-rate-phi", type=float, default=0.24)
    parser.add_argument("--psam-min-adjustment-share-rho", type=float, default=0.05)
    parser.add_argument("--psam-bank-corridor-kappa", type=float, default=0.50)
    parser.add_argument("--psam-min-adjustment-mtco2", type=float, default=10.0)
    parser.add_argument("--psam-bau-margin-share", type=float, default=0.01)
    parser.add_argument("--bau-issuance-ceiling-share", type=float, default=1.0)
    parser.add_argument(
        "--steady-rise-package-enabled",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable bundled steady-rise interventions used by dashboard checklist.",
    )
    parser.add_argument(
        "--enable-allowance-vintage-expiry",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Expire carry allowances by vintage age.",
    )
    parser.add_argument(
        "--allowance-vintage-expiry-years",
        type=int,
        default=2,
        help="Allowances older than this age (years) are cancelled when expiry is enabled.",
    )
    parser.add_argument(
        "--enable-intra-year-expected-price-update",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Update expected carbon price between base/cycle/peak sessions.",
    )
    parser.add_argument(
        "--enforce-renewable-merit-priority",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Force renewable units to be dispatch-priority in merit objective.",
    )
    parser.add_argument(
        "--enforce-operating-lifetime-retirement",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Retire plants from dispatch pool after PPYear + PPLifetime.",
    )
    parser.add_argument(
        "--enable-profitability-retirement",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable carbon/profitability retirement pressure after repeated negative margins.",
    )
    parser.add_argument(
        "--retirement-negative-margin-years",
        type=int,
        default=5,
        help="Consecutive negative-margin years required before profitability retirement becomes eligible.",
    )
    parser.add_argument(
        "--retirement-min-age-mode",
        type=str,
        default="lifetime",
        choices=["fixed", "lifetime"],
        help="Retirement age gate mode: fixed global minimum age or lifetime-based per plant.",
    )
    parser.add_argument(
        "--retirement-min-age-years",
        type=int,
        default=15,
        help="Fallback fixed minimum age for profitability retirement when lifetime is missing.",
    )
    parser.add_argument(
        "--enforce-endogenous-build-construction-delay",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Queue endogenous builds and commission only after construction period.",
    )
    parser.add_argument(
        "--enable-explicit-sell-store-rule",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply explicit strategic split between immediate selling and storage of surplus allowances.",
    )
    parser.add_argument("--sell-store-tightening-weight", type=float, default=0.60)
    parser.add_argument("--sell-store-price-weight", type=float, default=0.20)
    parser.add_argument("--sell-store-max-reserve-share", type=float, default=0.70)
    parser.add_argument("--price-floor", type=float, default=5.0)
    parser.add_argument("--price-ceiling", type=float, default=80.0)
    parser.add_argument("--expected-price-lambda", type=float, default=0.70)
    parser.add_argument("--expected-price-rho", type=float, default=0.20)
    parser.add_argument(
        "--enable-behavioral-learning",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable minimal bounded-rational expectation learning for regional carbon-price forecasts.",
    )
    parser.add_argument(
        "--behavioral-learning-rate",
        type=float,
        default=0.30,
        help="Update speed for behavioral strategy weights (higher = faster adaptation).",
    )
    parser.add_argument(
        "--enable-carbon-credit-compliance",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Allow eligible carbon credits to be used for ETS compliance.",
    )
    parser.add_argument(
        "--carbon-credit-max-phase",
        type=int,
        default=2,
        help="Highest policy phase where carbon credits remain eligible for compliance (<=0 means no phase cap).",
    )
    parser.add_argument(
        "--enable-hysteresis-ets-pause",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Pause ETS activity after sustained renewable tipping threshold is reached.",
    )
    parser.add_argument("--hysteresis-re-share-threshold", type=float, default=0.50)
    parser.add_argument("--hysteresis-consecutive-years", type=int, default=3)
    parser.add_argument("--market-rng-seed", type=int, default=None)
    parser.add_argument("--scope-gas-year", type=int, default=2025)
    parser.add_argument("--scope-diesel-year", type=int, default=2028)
    parser.add_argument("--demand-growth-multiplier", type=float, default=1.0)
    parser.add_argument("--fuel-price-multiplier", type=float, default=1.0)
    parser.add_argument("--renewable-return-multiplier", type=float, default=1.0)
    parser.add_argument("--technology-learning-multiplier", type=float, default=1.0)
    parser.add_argument(
        "--skip-reliability-recording",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Skip reliability matrix recording (faster; mainly for tipping-study sweeps).",
    )
    parser.add_argument(
        "--skip-detailed-market-records",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Skip detailed carbon market rows (orders/trades/compliance/free-allocation) "
            "to reduce runtime and memory."
        ),
    )
    parser.add_argument(
        "--run-tipping-study",
        action="store_true",
        help="Run factorial-policy + uncertainty-seed tipping experiment harness.",
    )
    parser.add_argument("--lhs-samples", type=int, default=60)
    parser.add_argument("--seeds-per-sample", type=int, default=10)
    parser.add_argument(
        "--parallel-workers",
        type=int,
        default=1,
        help="Requested tipping-study workers (auto-capped to 4 for stability).",
    )
    parser.add_argument(
        "--worker-max-tasks-per-child",
        type=int,
        default=6,
        help="Recycle process-pool workers after N tipping tasks to limit long-run memory growth.",
    )
    parser.add_argument(
        "--max-queued-futures-per-worker",
        type=int,
        default=2,
        help="Bound in-flight tipping futures as (workers * this value) to cap memory pressure.",
    )
    parser.add_argument(
        "--tipping-right-panel-only",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Tipping-study reporting shortcut: skip heavy figures/bands/frontier outputs and "
            "write compact right-panel RQ/EOI CSV outputs only."
        ),
    )
    parser.add_argument(
        "--tipping-right-panel-policy-scope",
        type=str,
        default="current",
        choices=["current", "cumulative"],
        help=(
            "Policy-comparison scope for tipping right-panel outputs: "
            "'current' uses only current run; 'cumulative' uses aggregate cumulative summary."
        ),
    )
    parser.add_argument(
        "--run-tipping-cumulative-report",
        action="store_true",
        help=(
            "Build cumulative tipping-study report package from selected series folders."
        ),
    )
    parser.add_argument(
        "--tipping-cumulative-output-dir",
        type=Path,
        default=None,
        help=(
            "Output folder for cumulative tipping package (defaults to "
            "--tipping-aggregate-root or output/tipping-study)."
        ),
    )
    parser.add_argument(
        "--tipping-cumulative-series-dirs",
        type=str,
        default="",
        help=(
            "Comma-separated series folder paths to include in cumulative package. "
            "If empty, all immediate subfolders under cumulative output dir are used."
        ),
    )
    parser.add_argument("--eoi-window", type=int, default=5)
    parser.add_argument(
        "--policy-cases",
        type=str,
        default="",
        help="Comma-separated policy cases for tipping study. Empty means all default cases.",
    )
    parser.add_argument(
        "--active-uncertainties",
        type=str,
        default="demand_growth,fuel_price,renewable_return,learning",
        help="Comma-separated uncertainty keys for tipping study.",
    )
    parser.add_argument(
        "--tipping-output-dir",
        type=Path,
        default=None,
        help="Optional explicit output folder for tipping-study artifacts.",
    )
    parser.add_argument(
        "--tipping-aggregate-root",
        type=Path,
        default=None,
        help="Optional root folder where cumulative robust-map outputs are refreshed.",
    )
    parser.add_argument(
        "--tipping-campaign-id",
        type=str,
        default="",
        help="Optional campaign ID to group tipping outputs under output/tipping-study/campaigns/<id>/.",
    )
    parser.add_argument(
        "--tipping-campaign-root",
        type=Path,
        default=None,
        help="Optional root for campaign folders (defaults to output/tipping-study/campaigns).",
    )
    parser.add_argument(
        "--run-tipping-slider-sensitivity",
        action="store_true",
        help="Run one-factor slider sensitivity campaign (compact5 levels, selected case only).",
    )
    parser.add_argument(
        "--run-tipping-targeted-interaction",
        action="store_true",
        help="Run a targeted 2x2+center interaction campaign for thesis sensitivity.",
    )
    parser.add_argument(
        "--interaction-design",
        type=str,
        default="benchmark_phi",
        choices=["benchmark_phi", "phi_rho"],
        help="Targeted interaction design: benchmark_phi or phi_rho.",
    )
    parser.add_argument(
        "--sensitivity-case",
        type=str,
        default="strong_benchmark_psam",
        help="Policy case for slider sensitivity campaign.",
    )
    parser.add_argument(
        "--sensitivity-factors",
        type=str,
        default="benchmark_tightening_rate,psam_intake_rate_phi,psam_min_adjustment_share_rho,psam_min_adjustment_mtco2,bau_issuance_ceiling_share",
        help="Comma-separated slider factors for sensitivity campaign.",
    )
    parser.add_argument(
        "--sensitivity-level-set",
        type=str,
        default="compact5",
        choices=["compact5"],
        help="Sensitivity level-set preset.",
    )
    parser.add_argument(
        "--live-dashboard",
        action="store_true",
        help="Launch local live dashboard UI.",
    )
    parser.add_argument(
        "--export-results",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Write CSV/figure outputs to disk.",
    )
    return parser.parse_args()


def _build_config(
    args: argparse.Namespace,
    *,
    start_year: int | None = None,
    final_year: int | None = None,
    enable_carbon_market: bool | None = None,
) -> ModelConfig:
    stringency_roadmap_raw = _parse_year_value_map(
        args.stringency_roadmap,
        value_type=float,
    )
    stringency_roadmap: dict[int, float] = {
        int(year): float(value) for year, value in stringency_roadmap_raw.items()
    }

    category_phase_start_year_raw = _parse_year_value_map(
        args.category_phase_start_year,
        value_type=int,
    )
    category_phase_start_year: dict[int, int] = {
        int(category): int(year) for category, year in category_phase_start_year_raw.items()
    }
    return ModelConfig(
        data_dir=args.data_dir,
        start_year=args.start_year if start_year is None else start_year,
        final_year=args.final_year if final_year is None else final_year,
        calibration_start_year=args.calibration_start_year,
        validation_start_year=args.validation_start_year,
        policy_start_year=args.policy_start_year,
        scenario=args.scenario,
        output_currency=args.output_currency,
        target_region_count=args.target_region_count,
        code_number=args.code_number,
        energy_price_probability=args.energy_price_probability,
        technology_price_probability=args.technology_price_probability,
        var_cost_probability=args.var_cost_probability,
        cf_probability=args.cf_probability,
        sensitivity_step_percent=args.sensitivity_step_percent,
        stochastic_enabled=args.stochastic_enabled,
        stochastic_scale_percent=args.stochastic_scale_percent,
        freeze_tech_to_base_year=args.freeze_tech_to_base_year,
        tech_base_year=args.tech_base_year,
        tech_dataset=args.tech_dataset,
        technology_csv_name=args.technology_csv_name,
        strict_tech_validation=args.strict_tech_validation,
        rng_seed=int(args.rng_seed),
        enable_carbon_market=args.enable_carbon_market if enable_carbon_market is None else enable_carbon_market,
        carbon_scope_schedule=_build_scope_schedule(
            args.policy_start_year,
            args.scope_gas_year,
            args.scope_diesel_year,
        ),
        benchmark_tightening_rate=args.benchmark_tightening_rate,
        stringency_roadmap=stringency_roadmap,
        category_phase_start_year=category_phase_start_year,
        carbon_phase_schedule=_build_phase_schedule(
            args.policy_start_year,
            args.scope_gas_year,
            args.scope_diesel_year,
        ),
        policy_reform_start_year=args.policy_reform_start_year,
        pre_reform_trade_activity_factor=args.pre_reform_trade_activity_factor,
        auction_share=args.auction_share,
        reserve_absorb_share=args.reserve_absorb_share,
        scarcity_trigger=args.scarcity_trigger,
        enable_machine_eaf_derating=bool(args.enable_machine_eaf_derating),
        machine_eaf_min=float(args.machine_eaf_min),
        machine_eaf_max=float(args.machine_eaf_max),
        top_mode=cast(Literal["soft"], str(args.top_mode).strip().lower() or "soft"),
        top_shortfall_penalty_usd_per_mwh=float(args.top_shortfall_penalty_usd_per_mwh),
        ipp_production_percent_cf_ets_on=float(args.ipp_production_percent_cf_ets_on),
        ipp_production_percent_cf_ets_off=float(args.ipp_production_percent_cf_ets_off),
        enable_stochastic_outage_overlay=bool(args.enable_stochastic_outage_overlay),
        planned_outage_share_default=float(args.planned_outage_share_default),
        forced_outage_rate_default=float(args.forced_outage_rate_default),
        machine_outage_seed_override_csv=(
            str(args.machine_outage_seed_override_csv).strip() or None
        ),
        availability_schedule_csv=(str(args.availability_schedule_csv).strip() or None),
        use_prebuilt_availability_schedule=bool(args.use_prebuilt_availability_schedule),
        enable_annual_availability_variance=bool(args.enable_annual_availability_variance),
        availability_variance_ipp_share=float(args.availability_variance_ipp_share),
        availability_variance_non_ipp_share=float(args.availability_variance_non_ipp_share),
        priority_trade_overrules=args.priority_trade_overrules,
        psam_intake_rate_phi=args.psam_intake_rate_phi,
        psam_min_adjustment_share_rho=args.psam_min_adjustment_share_rho,
        psam_bank_corridor_kappa=args.psam_bank_corridor_kappa,
        psam_min_adjustment_mtco2=args.psam_min_adjustment_mtco2,
        psam_bau_margin_share=args.psam_bau_margin_share,
        bau_issuance_ceiling_share=args.bau_issuance_ceiling_share,
        steady_rise_package_enabled=bool(args.steady_rise_package_enabled),
        enable_allowance_vintage_expiry=bool(args.enable_allowance_vintage_expiry),
        allowance_vintage_expiry_years=int(args.allowance_vintage_expiry_years),
        enable_intra_year_expected_price_update=bool(args.enable_intra_year_expected_price_update),
        enforce_renewable_merit_priority=bool(args.enforce_renewable_merit_priority),
        enforce_operating_lifetime_retirement=bool(args.enforce_operating_lifetime_retirement),
        enable_profitability_retirement=bool(args.enable_profitability_retirement),
        retirement_negative_margin_years=int(args.retirement_negative_margin_years),
        retirement_min_age_mode=cast(
            Literal["fixed", "lifetime"],
            str(args.retirement_min_age_mode).strip().lower() or "lifetime",
        ),
        retirement_min_age_years=int(args.retirement_min_age_years),
        enforce_endogenous_build_construction_delay=bool(args.enforce_endogenous_build_construction_delay),
        enable_explicit_sell_store_rule=bool(args.enable_explicit_sell_store_rule),
        sell_store_tightening_weight=float(args.sell_store_tightening_weight),
        sell_store_price_weight=float(args.sell_store_price_weight),
        sell_store_max_reserve_share=float(args.sell_store_max_reserve_share),
        price_floor=args.price_floor,
        price_ceiling=args.price_ceiling,
        expected_price_lambda=args.expected_price_lambda,
        expected_price_rho=args.expected_price_rho,
        enable_behavioral_learning=bool(args.enable_behavioral_learning),
        behavioral_learning_rate=float(args.behavioral_learning_rate),
        enable_carbon_credit_compliance=bool(args.enable_carbon_credit_compliance),
        carbon_credit_max_phase=int(args.carbon_credit_max_phase),
        enable_hysteresis_ets_pause=bool(args.enable_hysteresis_ets_pause),
        hysteresis_re_share_threshold=float(args.hysteresis_re_share_threshold),
        hysteresis_consecutive_years=int(args.hysteresis_consecutive_years),
        market_rng_seed=args.market_rng_seed,
        demand_growth_multiplier=args.demand_growth_multiplier,
        fuel_price_multiplier=args.fuel_price_multiplier,
        renewable_return_multiplier=args.renewable_return_multiplier,
        technology_learning_multiplier=args.technology_learning_multiplier,
        skip_reliability_recording=bool(args.skip_reliability_recording),
        skip_detailed_market_records=bool(args.skip_detailed_market_records),
        enable_legacy_emission_constraint=False,
    )


def _run_single(
    config: ModelConfig,
    *,
    output_dir: Path,
    print_from_year: int,
    print_to_year: int,
    run_full_horizon: bool,
    label: str,
    export_results: bool,
) -> None:
    model = CarbonTippingABMModel(config)

    if run_full_horizon:
        while model.year <= model.final_year:
            model.step()
    else:
        model.step()

    print(f"[{label}] Ran up to year {model.year - 1} (scenario: {model.scenario_name})")
    print(f"[{label}] Region validation:", model.validate_regions())
    print(f"[{label}] PP validation:", model.validate_power_plants())
    if export_results:
        model.export_csv(output_dir)
    df = model.datacollector.get_model_vars_dataframe()
    print(f"[{label}] Model outputs (selected years):")
    print_df = df.reset_index(drop=True)
    if "year" in print_df.columns:
        mask = (
            (print_df["year"] >= print_from_year)
            & (print_df["year"] <= print_to_year)
        )
        print_df = print_df.loc[mask]
    print(print_df.to_string(index=False))


def _run_batches(args: argparse.Namespace) -> None:
    if not (
        args.calibration_start_year <= args.validation_start_year <= args.policy_reform_start_year
    ):
        raise ValueError(
            "Invalid phase boundaries: expected "
            "--calibration-start-year <= --validation-start-year <= --policy-reform-start-year."
        )

    phases = [
        (
            "calibration",
            args.calibration_start_year,
            args.validation_start_year - 1,
            False,
        ),
        (
            "validation",
            args.validation_start_year,
            args.policy_reform_start_year - 1,
            args.enable_carbon_market,
        ),
        (
            "policy",
            args.policy_reform_start_year,
            args.final_year,
            args.enable_carbon_market,
        ),
    ]

    for label, start_year, final_year, carbon_on in phases:
        if start_year > final_year:
            continue
        config = _build_config(
            args,
            start_year=start_year,
            final_year=final_year,
            enable_carbon_market=carbon_on,
        )
        _run_single(
            config,
            output_dir=args.output_dir / label,
            print_from_year=max(args.print_from_year, start_year),
            print_to_year=min(args.print_to_year, final_year),
            run_full_horizon=True,
            label=label,
            export_results=bool(args.export_results),
        )


def main() -> None:
    args = parse_args()
    if args.live_dashboard:
        try:
            from carbontipping_abm.dashboard_live import main as dashboard_live_main
        except ModuleNotFoundError as exc:
            missing = getattr(exc, "name", "unknown dependency")
            raise SystemExit(
                "Live dashboard dependency missing: "
                f"'{missing}'. Install dashboard dependencies in your active environment, "
                "e.g. `python -m pip install matplotlib`."
            ) from exc
        dashboard_live_main()
        return
    if args.run_tipping_cumulative_report:
        try:
            from carbontipping_abm.tipping_analysis import build_tipping_cumulative_report
        except ModuleNotFoundError as exc:
            missing = getattr(exc, "name", "unknown dependency")
            raise SystemExit(
                "Cumulative tipping-report dependency missing: "
                f"'{missing}'. Install required dependencies in your active environment."
            ) from exc
        cumulative_output_dir = (
            args.tipping_cumulative_output_dir
            or args.tipping_aggregate_root
            or (args.output_dir / "tipping-study")
        )
        series_dirs = [
            Path(token.strip())
            for token in str(args.tipping_cumulative_series_dirs).split(",")
            if token.strip()
        ]
        build_tipping_cumulative_report(
            aggregate_root=cumulative_output_dir,
            series_dirs=series_dirs or None,
            include_right_panel=True,
        )
        print(f"[tipping-cumulative] Outputs: {cumulative_output_dir}")
        return
    if args.run_tipping_targeted_interaction:
        print("[RUNNING] 0/1 bootstrapping targeted-interaction module import", flush=True)
        try:
            from carbontipping_abm.tipping_analysis import run_tipping_targeted_interaction
        except ModuleNotFoundError as exc:
            missing = getattr(exc, "name", "unknown dependency")
            raise SystemExit(
                "Tipping-interaction dependency missing: "
                f"'{missing}'. Install required dependencies in your active environment."
            ) from exc
        print("[RUNNING] 1/1 targeted-interaction module ready", flush=True)
        config = _build_config(args)
        series_root, cumulative_root, manifest_root, campaign_id = _resolve_tipping_campaign_dirs(args)
        campaign_series_root = series_root or (args.output_dir / "tipping-study")
        campaign_cumulative_root = cumulative_root or (campaign_series_root / "cumulative")
        campaign_manifest_root = manifest_root or (campaign_series_root / "manifest")
        requested_parallel_workers = max(1, int(args.parallel_workers))
        effective_parallel_workers = min(4, requested_parallel_workers)
        if effective_parallel_workers != requested_parallel_workers:
            print(
                f"[INFO] parallel-workers capped from {requested_parallel_workers} to "
                f"{effective_parallel_workers} for stability.",
                flush=True,
            )
        run_tipping_targeted_interaction(
            base_config=config,
            campaign_series_root=campaign_series_root,
            campaign_cumulative_root=campaign_cumulative_root,
            campaign_manifest_root=campaign_manifest_root,
            campaign_id=campaign_id or campaign_series_root.name,
            interaction_design=str(args.interaction_design).strip().lower() or "benchmark_phi",
            seeds_per_sample=max(1, int(args.seeds_per_sample)),
            eoi_window=max(3, int(args.eoi_window)),
            parallel_workers=effective_parallel_workers,
            fast_mode_skip_reliability=bool(args.skip_reliability_recording),
            fast_mode_skip_detailed_market_records=bool(args.skip_detailed_market_records),
            worker_max_tasks_per_child=max(0, int(args.worker_max_tasks_per_child)),
            max_queued_futures_per_worker=max(1, int(args.max_queued_futures_per_worker)),
            export_outputs=bool(args.export_results),
        )
        print(f"[tipping-interaction] Campaign outputs: {campaign_series_root.parent}")
        return

    if args.run_tipping_slider_sensitivity:
        print("[RUNNING] 0/1 bootstrapping sensitivity module import", flush=True)
        try:
            from carbontipping_abm.tipping_analysis import run_tipping_slider_sensitivity
        except ModuleNotFoundError as exc:
            missing = getattr(exc, "name", "unknown dependency")
            raise SystemExit(
                "Tipping-sensitivity dependency missing: "
                f"'{missing}'. Install required dependencies in your active environment."
            ) from exc
        print("[RUNNING] 1/1 sensitivity module ready", flush=True)
        config = _build_config(args)
        series_root, cumulative_root, manifest_root, campaign_id = _resolve_tipping_campaign_dirs(args)
        campaign_series_root = series_root or (args.output_dir / "tipping-study")
        campaign_cumulative_root = cumulative_root or (campaign_series_root / "cumulative")
        campaign_manifest_root = manifest_root or (campaign_series_root / "manifest")
        sensitivity_factors = [
            token.strip()
            for token in str(args.sensitivity_factors).split(",")
            if token.strip()
        ]
        requested_parallel_workers = max(1, int(args.parallel_workers))
        effective_parallel_workers = min(4, requested_parallel_workers)
        if effective_parallel_workers != requested_parallel_workers:
            print(
                f"[INFO] parallel-workers capped from {requested_parallel_workers} to "
                f"{effective_parallel_workers} for stability.",
                flush=True,
            )
        run_tipping_slider_sensitivity(
            base_config=config,
            campaign_series_root=campaign_series_root,
            campaign_cumulative_root=campaign_cumulative_root,
            campaign_manifest_root=campaign_manifest_root,
            campaign_id=campaign_id or campaign_series_root.name,
            selected_case=str(args.sensitivity_case).strip() or "strong_benchmark_psam",
            factors=sensitivity_factors or None,
            level_set=str(args.sensitivity_level_set).strip().lower() or "compact5",
            seeds_per_sample=max(1, int(args.seeds_per_sample)),
            eoi_window=max(3, int(args.eoi_window)),
            parallel_workers=effective_parallel_workers,
            fast_mode_skip_reliability=bool(args.skip_reliability_recording),
            fast_mode_skip_detailed_market_records=bool(args.skip_detailed_market_records),
            worker_max_tasks_per_child=max(0, int(args.worker_max_tasks_per_child)),
            max_queued_futures_per_worker=max(1, int(args.max_queued_futures_per_worker)),
            export_outputs=bool(args.export_results),
        )
        print(f"[tipping-sensitivity] Campaign outputs: {campaign_series_root.parent}")
        return
    if args.run_tipping_study:
        print("[RUNNING] 0/1 bootstrapping tipping-study module import", flush=True)
        try:
            from carbontipping_abm.tipping_analysis import run_tipping_study
        except ModuleNotFoundError as exc:
            missing = getattr(exc, "name", "unknown dependency")
            raise SystemExit(
                "Tipping-study dependency missing: "
                f"'{missing}'. Install tipping-study dependencies in your active environment, "
                "e.g. `python -m pip install matplotlib`."
            ) from exc
        print("[RUNNING] 1/1 tipping-study module ready", flush=True)
        config = _build_config(args)
        active_uncertainties = [
            token.strip()
            for token in str(args.active_uncertainties).split(",")
            if token.strip()
        ]
        policy_cases = [
            token.strip()
            for token in str(args.policy_cases).split(",")
            if token.strip()
        ]
        raw_scope = str(args.tipping_right_panel_policy_scope).strip().lower()
        if raw_scope not in {"current", "cumulative"}:
            raw_scope = "current"
        right_panel_policy_scope = cast(Literal["current", "cumulative"], raw_scope)
        series_root, cumulative_root, manifest_root, campaign_id = _resolve_tipping_campaign_dirs(args)
        if series_root is not None:
            series_root.mkdir(parents=True, exist_ok=True)
        if cumulative_root is not None:
            cumulative_root.mkdir(parents=True, exist_ok=True)
        if manifest_root is not None:
            manifest_root.mkdir(parents=True, exist_ok=True)
        if manifest_root is not None and campaign_id is not None:
            (manifest_root / "campaign_run_context.json").write_text(
                json.dumps(
                    {
                        "campaign_id": campaign_id,
                        "series_root": str(series_root),
                        "cumulative_root": str(cumulative_root),
                        "generated_at": datetime.now().isoformat(),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        tipping_output_dir = args.tipping_output_dir or series_root or (args.output_dir / "tipping-study")
        aggregate_root = args.tipping_aggregate_root or cumulative_root
        requested_parallel_workers = max(1, int(args.parallel_workers))
        effective_parallel_workers = min(4, requested_parallel_workers)
        if effective_parallel_workers != requested_parallel_workers:
            print(
                f"[INFO] parallel-workers capped from {requested_parallel_workers} to "
                f"{effective_parallel_workers} for stability.",
                flush=True,
            )
        run_tipping_study(
            base_config=config,
            output_dir=tipping_output_dir,
            lhs_samples=max(1, int(args.lhs_samples)),
            seeds_per_sample=max(1, int(args.seeds_per_sample)),
            eoi_window=max(3, int(args.eoi_window)),
            active_uncertainties=active_uncertainties,
            policy_cases=policy_cases or None,
            export_outputs=bool(args.export_results),
            parallel_workers=effective_parallel_workers,
            fast_mode_skip_reliability=bool(args.skip_reliability_recording),
            fast_mode_skip_detailed_market_records=bool(args.skip_detailed_market_records),
            aggregate_root=aggregate_root,
            worker_max_tasks_per_child=max(0, int(args.worker_max_tasks_per_child)),
            max_queued_futures_per_worker=max(1, int(args.max_queued_futures_per_worker)),
            right_panel_only=bool(args.tipping_right_panel_only),
            right_panel_policy_scope=right_panel_policy_scope,
        )
        print(f"[tipping-study] Outputs: {tipping_output_dir}")
        return
    if args.run_batches:
        _run_batches(args)
        return

    config = _build_config(args)
    _run_single(
        config,
        output_dir=args.output_dir,
        print_from_year=args.print_from_year,
        print_to_year=args.print_to_year,
        run_full_horizon=args.run_full_horizon,
        label="single-run",
        export_results=bool(args.export_results),
    )


if __name__ == "__main__":
    main()
