"""Mesa model scaffold for CarbonTippingABM.

Notes:
- This file owns simulation flow, dispatch logic, and the linear-programming dispatch layer.
- All per-year state updates happen inside run_year().
"""

from __future__ import annotations

import math
import json
import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Literal, Sequence, TYPE_CHECKING, TypedDict, cast

import numpy as np

if TYPE_CHECKING:
    import pandas as pd

from mesa.model import Model
from mesa.datacollection import DataCollector

from scipy.optimize import linprog  # type: ignore[import]
from scipy import sparse  # type: ignore[import]

from .agents import PowerPlantAgent, RegionAgent, TechnologyAgent
from .carbon_market import (
    CarbonMarketEngine,
    CarbonPolicyConfig,
    AllowanceAccount,
    PlantCarbonState,
)
from .data_loader import DataPaths, load_all
from .powerplant_mapping import PP_RECORD_MAP
from .tech_mapping import TECH_COLUMN_MAP

TechKey = tuple[int | None, int | str | None]
TechIndex = dict[TechKey, list[TechnologyAgent]]
_BEHAVIORAL_RULES: tuple[str, ...] = (
    "adaptive", "anchor", "trend", "mean_revert")
# National annual cap trajectory proxy (MtCO2), anchored to ARED path in PLN RUPTL slide.
_NATIONAL_ARED_CAP_EMISSION_MTCO2: dict[int, float] = {
    2025: 299.0,
    2026: 308.0,
    2027: 321.0,
    2028: 329.0,
    2029: 335.0,
    2030: 348.0,
    2031: 346.0,
    2032: 360.0,
    2033: 363.0,
    2034: 362.0,
}


@dataclass(frozen=True)
class MacOption:
    option_name: str
    direct_applicability: str
    max_share_of_baseline: float
    national_cap_tco2_per_year: float
    cost_usd_per_tco2: float


@dataclass
class ModelConfig:
    data_dir: Path
    start_year: int = 2010
    final_year: int = 2040
    calibration_start_year: int = 2010
    validation_start_year: int = 2017
    policy_start_year: int = 2023
    scenario: str = "RUPTL (existing plan)"
    target_region_count: int = 26
    code_number: int = 1
    energy_price_probability: float = 1.0
    technology_price_probability: float = 1.0
    var_cost_probability: float = 1.0
    cf_probability: float = 0.0
    sensitivity_step_percent: float = 5.0
    stochastic_enabled: bool = False
    stochastic_scale_percent: float = 0.0
    freeze_tech_to_base_year: bool = True
    tech_base_year: int = 2016
    tech_dataset: str = "2016"
    technology_csv_name: str | None = None
    strict_tech_validation: bool = True
    rng_seed: int = 42
    # Easy-to-find toggle: keep construction cost/schedule logic, disable material+construction emission outputs by default.
    enable_construction_environmental_outputs: bool = False
    # Easy-to-find toggle: IO macroeconomic impact is optional and disabled by default.
    enable_io_economic_impact: bool = False
    # Display currency for output tables and dashboard previews.
    output_currency: str = "USD"
    # Carbon market policy module (disabled by default for parity safety).
    enable_carbon_market: bool = False
    carbon_scope_schedule: dict[int, list[str]] = field(
        default_factory=lambda: {
            2023: ["coal"],
            2025: ["coal", "gas"],
            2028: ["coal", "gas", "diesel"],
        }
    )
    benchmark_tightening_rate: float = 0.02
    stringency_roadmap: dict[int, float] = field(
        default_factory=lambda: {
            2023: 1.0,
        }
    )
    carbon_phase_schedule: dict[int, int] = field(
        default_factory=lambda: {
            2023: 1,
            2025: 2,
            2028: 3,
        }
    )
    category_phase_start_year: dict[int, int] = field(
        default_factory=lambda: {
            1: 2024,
            2: 2023,
            3: 2023,
            4: 2023,
            5: 2025,
            6: 2025,
            7: 2025,
            8: 2028,
            9: 2028,
        }
    )
    policy_reform_start_year: int = 2025
    pre_reform_trade_activity_factor: float = 0.15
    auction_share: float = 0.30
    reserve_absorb_share: float = 0.20
    scarcity_trigger: float = 1.05
    priority_trade_overrules: bool = True
    psam_intake_rate_phi: float = 0.24
    psam_min_adjustment_share_rho: float = 0.05
    psam_bank_corridor_kappa: float = 0.50
    psam_min_adjustment_mtco2: float = 10.0
    psam_bau_margin_share: float = 0.01
    bau_issuance_ceiling_share: float = 1.0
    steady_rise_package_enabled: bool = False
    enable_allowance_vintage_expiry: bool = True
    allowance_vintage_expiry_years: int = 2
    enable_intra_year_expected_price_update: bool = True
    enforce_renewable_merit_priority: bool = False
    enforce_operating_lifetime_retirement: bool = False
    enable_explicit_sell_store_rule: bool = True
    sell_store_tightening_weight: float = 0.60
    sell_store_price_weight: float = 0.20
    sell_store_max_reserve_share: float = 0.70
    price_floor: float = 5.0
    price_ceiling: float = 80.0
    expected_price_lambda: float = 0.70
    expected_price_rho: float = 0.20
    enable_behavioral_learning: bool = True
    behavioral_learning_rate: float = 0.30
    enable_carbon_credit_compliance: bool = False
    carbon_credit_max_phase: int = 2
    carbon_credit_fixed_cost_idr: float = 700_000_000.0
    carbon_credit_variable_cost_idr_tco2: float = 3_000.0
    enable_hysteresis_ets_pause: bool = False
    hysteresis_re_share_threshold: float = 0.50
    hysteresis_consecutive_years: int = 3
    market_rng_seed: int | None = None
    demand_growth_multiplier: float = 1.0
    fuel_price_multiplier: float = 1.0
    renewable_return_multiplier: float = 1.0
    technology_learning_multiplier: float = 1.0
    skip_reliability_recording: bool = False
    skip_detailed_market_records: bool = False
    # Regulated single-offtaker friction: only part of carbon-cost shock is recoverable in tariffs.
    enable_regulated_passthrough_friction: bool = True
    passthrough_inflation_link: float = 1.0
    passthrough_max_adjustment_share: float = 0.12
    passthrough_generator_loss_share: float = 0.70
    # Profitability stress / policy retirement channel for fossil units.
    enable_profitability_retirement: bool = True
    retirement_negative_margin_years: int = 5
    retirement_min_age_mode: Literal["fixed", "lifetime"] = "lifetime"
    retirement_min_age_years: int = 15
    retirement_max_capacity_share_per_year: float = 0.08
    retirement_security_unserved_share_guard: float = 0.02
    # Transition-fund causality into renewable expansion.
    transition_fund_capex_support_max_share: float = 0.25
    transition_fund_discount_elasticity: float = 0.60
    # Pilot coal-retirement replacement-credit pathway.
    enable_coal_replacement_credits: bool = True
    replacement_credit_price_capture: float = 0.85
    replacement_credit_buffer_share: float = 0.15
    # Revenue requirement (RR) guardrails.
    rr_apply_start_year: int = 2025
    rr_candidate_min_cf_percent: float = 2.0
    # Machine-level availability calibration and outage controls.
    enable_machine_eaf_derating: bool = True
    machine_eaf_min: float = 0.05
    machine_eaf_max: float = 1.0
    top_mode: Literal["soft"] = "soft"
    top_shortfall_penalty_usd_per_mwh: float = 80.0
    ipp_production_percent_cf_ets_on: float = 30.0
    ipp_production_percent_cf_ets_off: float = 80.0
    enable_stochastic_outage_overlay: bool = False
    planned_outage_share_default: float = 0.03
    forced_outage_rate_default: float = 0.02
    machine_outage_seed_override_csv: str | None = "machine_outage_seed_base.csv"
    availability_schedule_csv: str | None = "availability_variance_schedule.csv"
    use_prebuilt_availability_schedule: bool = True
    enable_annual_availability_variance: bool = True
    availability_variance_ipp_share: float = 0.10
    availability_variance_non_ipp_share: float = 0.05
    enforce_endogenous_build_construction_delay: bool = True
    # Legacy NetLogo 11%/14% emission constraint is disabled by default.
    enable_legacy_emission_constraint: bool = False


class MacroImpactRow(TypedDict):
    year: int
    macro_impact: float


class CarbonTippingABMModel(Model):
    """CarbonTippingABM translation scaffold.

    This model is intended to reach functional parity with the NetLogo version.
    Sub-models (demand, dispatch, emissions, IO/LCA, reporting) are added incrementally.
    """
    technologies: list[TechnologyAgent]
    power_plants: list[PowerPlantAgent]
    regions: list[RegionAgent]
    data: dict[str, Any]
    data_paths: DataPaths
    datacollector: DataCollector
    _tech_index: TechIndex
    leconomic_impact: list["MacroImpactRow"]
    _free_allocation_rows: list[dict[str, Any]]
    _pp_machine_mapping_debug_rows: list[dict[str, Any]]
    _pp_machine_mapping_debug_seen: set[tuple[int, int]]
    _carbon_market_engine: CarbonMarketEngine
    _last_carbon_price_by_region: dict[int, float]
    _pp_allowance_balance_tco2: dict[int, float]
    _machine_allowance_balance_tco2: dict[tuple[int, str, str], float]
    _machine_allowance_phase_by_key: dict[tuple[int, str, str], int]
    _machine_allowance_vintage_tco2_by_key: dict[tuple[int,
                                                       str, str], dict[int, float]]
    _allowance_expired_tco2_by_year: dict[int, float]
    _pp_cover_ratio: dict[int, float]
    _pp_carbon_history: dict[tuple[int, str, str],
                             dict[int, tuple[float, float]]]
    mac_cost_usd_tco2_by_option: dict[str, float]
    mac_options_by_type: dict[str, list[MacOption]]
    cap_intensity_by_category_tco2_mwh: dict[int, float]
    expected_price_lambda: float
    expected_price_rho: float
    enable_behavioral_learning: bool
    behavioral_learning_rate: float
    output_currency: str
    fx_idr_per_usd: dict[int, float]
    demand_growth_multiplier: float
    fuel_price_multiplier: float
    renewable_return_multiplier: float
    technology_learning_multiplier: float
    start_year: int
    final_year: int
    calibration_start_year: int
    validation_start_year: int
    policy_start_year: int
    carbon_policy_active: bool
    skip_reliability_recording: bool
    skip_detailed_market_records: bool
    _scenario_emission_constraint_enabled: bool
    scenario_name: str
    _government_transition_fund_balance_usd: float
    _government_transition_fund_inflow_usd_by_year: dict[int, float]
    _government_transition_fund_spend_usd_by_year: dict[int, float]
    _government_transition_fund_balance_usd_by_year: dict[int, float]
    _government_transition_need_usd_by_year: dict[int, float]
    enable_carbon_credit_compliance: bool
    carbon_credit_max_phase: int
    carbon_credit_fixed_cost_idr: float
    carbon_credit_variable_cost_idr_tco2: float
    enable_hysteresis_ets_pause: bool
    hysteresis_re_share_threshold: float
    hysteresis_consecutive_years: int
    _hysteresis_pause_triggered: bool
    _hysteresis_pause_year: int | None
    _carbon_credit_inventory_tco2_by_vintage: dict[int, float]
    _carbon_credit_baseline_rows: list[dict[str, Any]]
    _carbon_credit_rows: list[dict[str, Any]]
    _plant_profitability_rows: list[dict[str, Any]]
    _transition_chain_rows: list[dict[str, Any]]
    _retirement_case_rows: list[dict[str, Any]]
    _regional_emission_intensity_tco2_mwh_by_year: dict[int, dict[int, float]]
    _national_emission_intensity_tco2_mwh_by_year: dict[int, float]
    _carbon_compliance_summary_by_year: dict[int, dict[str, float]]
    enable_explicit_sell_store_rule: bool
    _behavioral_rule_weights_by_region: dict[int, dict[str, float]]
    _behavioral_forecast_archive: dict[int, dict[int, dict[str, float]]]
    _carbon_price_history_usd_by_region: dict[int, list[float]]
    steady_rise_package_enabled: bool
    enable_allowance_vintage_expiry: bool
    allowance_vintage_expiry_years: int
    enable_intra_year_expected_price_update: bool
    enforce_renewable_merit_priority: bool
    enforce_operating_lifetime_retirement: bool
    enable_regulated_passthrough_friction: bool
    passthrough_inflation_link: float
    passthrough_max_adjustment_share: float
    passthrough_generator_loss_share: float
    enable_profitability_retirement: bool
    retirement_negative_margin_years: int
    retirement_min_age_mode: str
    retirement_min_age_years: int
    retirement_max_capacity_share_per_year: float
    retirement_security_unserved_share_guard: float
    transition_fund_capex_support_max_share: float
    transition_fund_discount_elasticity: float
    enable_coal_replacement_credits: bool
    replacement_credit_price_capture: float
    replacement_credit_buffer_share: float
    rr_apply_start_year: int
    rr_candidate_min_cf_percent: float
    enable_machine_eaf_derating: bool
    machine_eaf_min: float
    machine_eaf_max: float
    top_mode: str
    top_shortfall_penalty_usd_per_mwh: float
    top_shortfall_penalty_idr_per_mwh: float
    ipp_production_percent_cf_ets_on: float
    ipp_production_percent_cf_ets_off: float
    enable_stochastic_outage_overlay: bool
    planned_outage_share_default: float
    forced_outage_rate_default: float
    machine_outage_seed_override_csv: str | None
    availability_schedule_csv: str | None
    use_prebuilt_availability_schedule: bool
    enable_annual_availability_variance: bool
    availability_variance_ipp_share: float
    availability_variance_non_ipp_share: float
    enforce_endogenous_build_construction_delay: bool
    machine_outage_seed_override: dict[tuple[int,
                                             str, str, int, int], dict[str, float]]
    availability_schedule_lookup: dict[tuple[int,
                                             int, str, str, int, int], tuple[float, int]]
    _availability_calibration_rows: list[dict[str, Any]]
    _dispatch_contract_shortfall_rows: list[dict[str, Any]]
    _dispatch_constraint_rows: list[dict[str, Any]]
    _endogenous_build_timeline_rows: list[dict[str, Any]]
    _endogenous_build_commissioned_uids: set[int]

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.start_year = int(config.start_year)
        self.year = int(config.start_year)
        self.final_year = int(config.final_year)
        # Mesa 3.x reserves `Model.scenario`; store model scenario label separately.
        self.scenario_name = str(config.scenario)

        self.data_paths = DataPaths(config.data_dir)
        self.data = load_all(
            self.data_paths,
            tech_dataset=config.tech_dataset,
            technology_csv_name=config.technology_csv_name,
            strict_tech_validation=config.strict_tech_validation,
        )

        self.technologies: list[TechnologyAgent] = []
        self.power_plants: list[PowerPlantAgent] = []
        self.regions: list[RegionAgent] = []
        self._tech_index: TechIndex = {}
        self._pp_machine_mapping_debug_rows = []
        self._pp_machine_mapping_debug_seen = set()

        self._init_globals()
        self._init_datacollector()
        self._create_agents()
        self.machine_outage_seed_override: dict[tuple[int,
                                                      str, str, int, int], dict[str, float]] = {}
        self._load_machine_outage_seed_override()
        self.availability_schedule_lookup: dict[tuple[int,
                                                      int, str, str, int, int], tuple[float, int]] = {}
        self._load_availability_schedule_lookup()
        self._national_output_rows: list[dict[str, Any]] = []
        self._regional_output_rows: list[dict[str, Any]] = []
        self._powerplant_output_rows: list[dict[str, Any]] = []
        self._reliability_rows: list[dict[str, Any]] = []
        self._infeasibility_rows: list[dict[str, Any]] = []
        self._reopt_parity_rows: list[dict[str, Any]] = []
        self._emission_parity_rows: list[dict[str, Any]] = []
        self._compact_summary_rows: list[dict[str, Any]] = []
        self._carbon_ledger_rows: list[dict[str, Any]] = []
        self._carbon_participation_rows: list[dict[str, Any]] = []
        self._compliance_rows: list[dict[str, Any]] = []
        self._free_allocation_rows: list[dict[str, Any]] = []
        self._carbon_credit_rows: list[dict[str, Any]] = list(
            self._carbon_credit_baseline_rows)
        self._dispatch_with_carbon_rows: list[dict[str, Any]] = []
        self._availability_calibration_rows: list[dict[str, Any]] = []
        self._dispatch_contract_shortfall_rows: list[dict[str, Any]] = []
        self._dispatch_constraint_rows: list[dict[str, Any]] = []
        self._plant_profitability_rows: list[dict[str, Any]] = []
        self._transition_chain_rows: list[dict[str, Any]] = []
        self._retirement_case_rows: list[dict[str, Any]] = []
        self._endogenous_build_timeline_rows: list[dict[str, Any]] = []
        self._endogenous_build_commissioned_uids: set[int] = set()
        self._rolled_up_2016 = False
        self._validate_technology_configuration()

    # ---- Initialization ----

    def _init_globals(self) -> None:
        """Initialize model-level parameters and placeholders."""
        # Mirrors NetLogo globals that we will port later.
        self.calibration_start_year = int(self.config.calibration_start_year)
        self.validation_start_year = int(self.config.validation_start_year)
        self.policy_start_year = int(self.config.policy_start_year)
        if not (
            self.calibration_start_year <= self.validation_start_year <= self.policy_start_year
        ):
            raise ValueError(
                "Invalid phase year boundaries: expected "
                "calibration_start_year <= validation_start_year <= policy_start_year."
            )

        self.CodeNumber = _clamp_int(self.config.code_number, 1, 11)
        self.sensitivity_step_percent = _clamp_float(
            self.config.sensitivity_step_percent, 0.1, 100.0)
        prob_step = self.sensitivity_step_percent / 100.0
        self.energy_price_range = _quantize(
            _clamp_float(self.config.energy_price_probability, 0.1, 5.0),
            prob_step,
        )
        self.technology_price_range = _quantize(
            _clamp_float(self.config.technology_price_probability, 0.1, 5.0),
            prob_step,
        )
        self.var_cost_range = _quantize(
            _clamp_float(self.config.var_cost_probability, 0.1, 5.0),
            prob_step,
        )
        self.cf_range = _quantize(
            self.config.cf_probability, self.sensitivity_step_percent)
        self.stochastic_enabled = bool(self.config.stochastic_enabled)
        self.stochastic_scale_percent = _clamp_float(
            self.config.stochastic_scale_percent, 0.0, 100.0)
        self.freeze_tech_to_base_year = bool(
            self.config.freeze_tech_to_base_year)
        self.tech_base_year = int(self.config.tech_base_year)
        self.tech_dataset = str(self.config.tech_dataset).strip().lower()
        self.rng_seed = int(self.config.rng_seed)
        self.rng = np.random.default_rng(self.rng_seed)
        self.enable_construction_environmental_outputs = bool(
            self.config.enable_construction_environmental_outputs
        )
        self.enable_io_economic_impact = bool(
            self.config.enable_io_economic_impact)
        self.output_currency = str(self.config.output_currency).strip().upper()
        if self.output_currency not in {"USD", "IDR"}:
            self.output_currency = "USD"
        self.fx_idr_per_usd = _build_fx_map(
            self.data.get("foreign_exchange_usd"))
        self.enable_carbon_market = bool(self.config.enable_carbon_market)
        self.skip_reliability_recording = bool(
            self.config.skip_reliability_recording)
        self.skip_detailed_market_records = bool(
            self.config.skip_detailed_market_records)
        self.enable_explicit_sell_store_rule = bool(
            self.config.enable_explicit_sell_store_rule)
        self.expected_price_lambda = _clamp_float(
            self.config.expected_price_lambda, 0.0, 1.0)
        self.expected_price_rho = _clamp_float(
            self.config.expected_price_rho, 0.0, 10.0)
        self.enable_behavioral_learning = bool(
            self.config.enable_behavioral_learning)
        self.behavioral_learning_rate = _clamp_float(
            self.config.behavioral_learning_rate, 0.0, 5.0)
        self.steady_rise_package_enabled = bool(
            self.config.steady_rise_package_enabled)
        # Anti-bank interventions are model defaults (always active in current thesis build).
        self.enable_allowance_vintage_expiry = True
        self.allowance_vintage_expiry_years = max(
            1, _safe_int(self.config.allowance_vintage_expiry_years))
        self.enable_intra_year_expected_price_update = True
        self.enforce_renewable_merit_priority = bool(
            self.config.enforce_renewable_merit_priority)
        self.enforce_operating_lifetime_retirement = bool(
            self.config.enforce_operating_lifetime_retirement
        )
        self.enable_regulated_passthrough_friction = bool(
            self.config.enable_regulated_passthrough_friction
        )
        self.passthrough_inflation_link = _clamp_float(
            self.config.passthrough_inflation_link,
            0.0,
            5.0,
        )
        self.passthrough_max_adjustment_share = _clamp_float(
            self.config.passthrough_max_adjustment_share,
            0.0,
            0.5,
        )
        self.passthrough_generator_loss_share = _clamp_float(
            self.config.passthrough_generator_loss_share,
            0.0,
            1.0,
        )
        self.enable_profitability_retirement = bool(
            self.config.enable_profitability_retirement)
        self.retirement_negative_margin_years = max(
            1, _safe_int(self.config.retirement_negative_margin_years))
        retirement_mode_raw = str(
            getattr(self.config, "retirement_min_age_mode", "lifetime")).strip().lower()
        self.retirement_min_age_mode = (
            retirement_mode_raw
            if retirement_mode_raw in {"fixed", "lifetime"}
            else "lifetime"
        )
        self.retirement_min_age_years = max(
            0, _safe_int(self.config.retirement_min_age_years))
        self.retirement_max_capacity_share_per_year = _clamp_float(
            self.config.retirement_max_capacity_share_per_year,
            0.0,
            1.0,
        )
        self.retirement_security_unserved_share_guard = _clamp_float(
            self.config.retirement_security_unserved_share_guard,
            0.0,
            1.0,
        )
        self.transition_fund_capex_support_max_share = _clamp_float(
            self.config.transition_fund_capex_support_max_share,
            0.0,
            0.9,
        )
        self.transition_fund_discount_elasticity = _clamp_float(
            self.config.transition_fund_discount_elasticity,
            0.0,
            2.0,
        )
        self.enable_coal_replacement_credits = bool(
            self.config.enable_coal_replacement_credits)
        self.replacement_credit_price_capture = _clamp_float(
            self.config.replacement_credit_price_capture,
            0.0,
            2.0,
        )
        self.replacement_credit_buffer_share = _clamp_float(
            self.config.replacement_credit_buffer_share,
            0.0,
            0.95,
        )
        self.rr_apply_start_year = max(
            self.start_year, _safe_int(self.config.rr_apply_start_year))
        self.rr_candidate_min_cf_percent = _clamp_float(
            self.config.rr_candidate_min_cf_percent,
            0.0,
            100.0,
        )
        self.enable_machine_eaf_derating = bool(
            self.config.enable_machine_eaf_derating)
        self.machine_eaf_min = _clamp_float(
            self.config.machine_eaf_min, 0.0, 1.0)
        self.machine_eaf_max = _clamp_float(
            self.config.machine_eaf_max, self.machine_eaf_min, 1.0)
        self.top_mode = "soft"
        self.top_shortfall_penalty_usd_per_mwh = max(
            0.0,
            _to_float(self.config.top_shortfall_penalty_usd_per_mwh),
        )
        self.ipp_production_percent_cf_ets_on = _clamp_float(
            _to_float(
                getattr(self.config, "ipp_production_percent_cf_ets_on", 30.0)),
            0.0,
            100.0,
        )
        self.ipp_production_percent_cf_ets_off = _clamp_float(
            _to_float(
                getattr(self.config, "ipp_production_percent_cf_ets_off", 80.0)),
            0.0,
            100.0,
        )
        self.top_shortfall_penalty_idr_per_mwh = (
            self.top_shortfall_penalty_usd_per_mwh *
            self._fx_rate_idr_per_usd(self.year)
        )
        self.enable_stochastic_outage_overlay = bool(
            self.config.enable_stochastic_outage_overlay)
        self.planned_outage_share_default = _clamp_float(
            self.config.planned_outage_share_default,
            0.0,
            0.5,
        )
        self.forced_outage_rate_default = _clamp_float(
            self.config.forced_outage_rate_default,
            0.0,
            0.5,
        )
        override_name_raw = getattr(
            self.config, "machine_outage_seed_override_csv", None)
        override_name = str(override_name_raw).strip(
        ) if override_name_raw is not None else ""
        self.machine_outage_seed_override_csv = override_name if override_name else None
        schedule_name_raw = getattr(
            self.config, "availability_schedule_csv", None)
        schedule_name = str(schedule_name_raw).strip(
        ) if schedule_name_raw is not None else ""
        self.availability_schedule_csv = schedule_name if schedule_name else None
        self.use_prebuilt_availability_schedule = bool(
            getattr(self.config, "use_prebuilt_availability_schedule", True)
        )
        self.enable_annual_availability_variance = bool(
            getattr(self.config, "enable_annual_availability_variance", True)
        )
        self.availability_variance_ipp_share = _clamp_float(
            _to_float(
                getattr(self.config, "availability_variance_ipp_share", 0.10)),
            0.0,
            0.5,
        )
        self.availability_variance_non_ipp_share = _clamp_float(
            _to_float(
                getattr(self.config, "availability_variance_non_ipp_share", 0.05)),
            0.0,
            0.5,
        )
        self.enforce_endogenous_build_construction_delay = bool(
            getattr(self.config, "enforce_endogenous_build_construction_delay", True)
        )
        self.enable_carbon_credit_compliance = bool(
            self.config.enable_carbon_credit_compliance)
        self.carbon_credit_max_phase = max(
            0, _safe_int(self.config.carbon_credit_max_phase))
        self.carbon_credit_fixed_cost_idr = max(
            0.0, _to_float(self.config.carbon_credit_fixed_cost_idr))
        self.carbon_credit_variable_cost_idr_tco2 = max(
            0.0,
            _to_float(self.config.carbon_credit_variable_cost_idr_tco2),
        )
        self.enable_hysteresis_ets_pause = bool(
            self.config.enable_hysteresis_ets_pause)
        self.hysteresis_re_share_threshold = _clamp_float(
            self.config.hysteresis_re_share_threshold,
            0.0,
            1.0,
        )
        self.hysteresis_consecutive_years = max(
            1, _safe_int(self.config.hysteresis_consecutive_years))
        self.demand_growth_multiplier = _clamp_float(
            self.config.demand_growth_multiplier, 0.01, 5.0)
        self.fuel_price_multiplier = _clamp_float(
            self.config.fuel_price_multiplier, 0.01, 5.0)
        self.renewable_return_multiplier = _clamp_float(
            self.config.renewable_return_multiplier, 0.1, 5.0)
        self.technology_learning_multiplier = _clamp_float(
            self.config.technology_learning_multiplier,
            0.1,
            5.0,
        )
        self.market_rng_seed = (
            int(self.config.market_rng_seed)
            if self.config.market_rng_seed is not None
            else int(self.config.rng_seed)
        )
        self.market_rng = np.random.default_rng(self.market_rng_seed)
        scope_schedule = {
            int(year): [str(f).strip().lower() for f in fuels]
            for year, fuels in self.config.carbon_scope_schedule.items()
        }
        self.cap_intensity_by_category_tco2_mwh = _build_cap_intensity_map(
            self.data.get("cap_emission_intensity")
        )
        self.mac_cost_usd_tco2_by_option = _build_mac_map(
            self.data.get("mac_table"))
        self.mac_options_by_type = _build_mac_options_by_type(
            self.data.get("mac_table"))
        category_phase_start_year = {
            int(k): int(v) for k, v in self.config.category_phase_start_year.items()
        }
        carbon_phase_schedule = {
            int(k): int(v) for k, v in self.config.carbon_phase_schedule.items()
        }
        stringency_roadmap = {
            int(k): _clamp_float(v, 0.0, 5.0) for k, v in self.config.stringency_roadmap.items()
        }
        self._carbon_market_engine = CarbonMarketEngine(
            CarbonPolicyConfig(
                enabled=self.enable_carbon_market,
                scope_schedule=scope_schedule,
                policy_start_year=self.policy_start_year,
                benchmark_tightening_rate=_clamp_float(
                    self.config.benchmark_tightening_rate, 0.0, 0.07),
                stringency_roadmap=stringency_roadmap,
                phase_schedule=carbon_phase_schedule,
                category_phase_start_year=category_phase_start_year,
                policy_reform_start_year=int(
                    self.config.policy_reform_start_year),
                pre_reform_trade_activity_factor=_clamp_float(
                    self.config.pre_reform_trade_activity_factor,
                    0.0,
                    1.0,
                ),
                auction_share=_clamp_float(
                    self.config.auction_share, 0.0, 1.0),
                reserve_absorb_share=_clamp_float(
                    self.config.reserve_absorb_share, 0.0, 1.0),
                scarcity_trigger=_clamp_float(
                    self.config.scarcity_trigger, 0.0, 1_000.0),
                priority_trade_overrules=bool(
                    self.config.priority_trade_overrules),
                psam_intake_rate_phi=_clamp_float(
                    self.config.psam_intake_rate_phi, 0.01, 0.95),
                psam_min_adjustment_share_rho=_clamp_float(
                    self.config.psam_min_adjustment_share_rho, 0.0, 1.0),
                psam_kappa=_clamp_float(
                    self.config.psam_bank_corridor_kappa, 0.0, 1.0),
                psam_min_adjustment_mtco2=max(0.0, _to_float(
                    self.config.psam_min_adjustment_mtco2)),
                psam_bau_margin_share=_clamp_float(
                    self.config.psam_bau_margin_share, 0.0, 0.2),
                bau_issuance_ceiling_share=_clamp_float(
                    self.config.bau_issuance_ceiling_share, 0.0, 1.0),
                enable_explicit_sell_store_rule=bool(
                    self.config.enable_explicit_sell_store_rule),
                sell_store_tightening_weight=_clamp_float(
                    self.config.sell_store_tightening_weight, 0.0, 2.0),
                sell_store_price_weight=_clamp_float(
                    self.config.sell_store_price_weight, 0.0, 2.0),
                sell_store_max_reserve_share=_clamp_float(
                    self.config.sell_store_max_reserve_share, 0.0, 0.95),
                price_floor=_clamp_float(
                    self.config.price_floor, 0.0, 1_000.0),
                price_ceiling=_clamp_float(
                    self.config.price_ceiling, 0.0, 1_000.0),
                benchmark_start_year=self.policy_start_year,
            ),
            rng=self.market_rng,
        )
        self._last_carbon_price_by_region = {}
        self._pp_allowance_balance_tco2 = {}
        self._machine_allowance_balance_tco2 = {}
        self._machine_allowance_phase_by_key = {}
        self._machine_allowance_vintage_tco2_by_key = {}
        self._allowance_expired_tco2_by_year = {}
        self._pp_cover_ratio = {}
        self._pp_carbon_history = {}
        self._government_transition_fund_balance_usd = 0.0
        self._government_transition_fund_inflow_usd_by_year = {}
        self._government_transition_fund_spend_usd_by_year = {}
        self._government_transition_fund_balance_usd_by_year = {}
        self._government_transition_need_usd_by_year = {}
        self._transition_support_rate_by_year: dict[int, float] = {}
        self._current_transition_support_rate = 0.0
        self._pp_forced_retirement_year_by_uid: dict[int, int] = {}
        self._pp_consecutive_negative_margin_years_by_uid: dict[int, int] = {}
        self._pp_cumulative_unrecovered_loss_midr_by_uid: dict[int, float] = {}
        self._generator_unrecovered_loss_midr_by_year: dict[int, float] = {}
        self._offtaker_unrecovered_loss_midr_by_year: dict[int, float] = {}
        self._policy_retired_capacity_mw_by_year: dict[int, float] = {}
        self._policy_retired_count_by_year: dict[int, int] = {}
        self._coal_replacement_credit_revenue_usd_by_year: dict[int, float] = {
        }
        self._replacement_energy_backlog_mwh_by_region: dict[int, float] = {}
        self._replacement_backlog_mwh_by_year: dict[int, float] = {}
        self._hysteresis_pause_triggered = False
        self._hysteresis_pause_year = None
        self._regional_emission_intensity_tco2_mwh_by_year = {}
        self._national_emission_intensity_tco2_mwh_by_year = {}
        self._carbon_compliance_summary_by_year = {}
        self._behavioral_rule_weights_by_region = {}
        self._behavioral_forecast_archive = {}
        self._carbon_price_history_usd_by_region = {}
        self._carbon_credit_inventory_tco2_by_vintage = _build_carbon_credit_inventory(
            self.data.get("carbon_credits")
        )
        self._carbon_credit_baseline_rows = _build_carbon_credit_project_rows(
            self.data.get("carbon_credits")
        )

        # Demand elasticities (from NetLogo load)
        self.Ee_Cust_R = 0.27
        self.Ee_Urban_R = 1.49
        self.Ee_PE_R = -0.19
        self.Ee_Urban_I = 4.16
        self.Ee_Cust_C = 0.3
        self.Ee_Urban_C = 2.79
        self.Ee_PE_C = -0.31

        # Policy shocks (from NetLogo DefaultValue)
        self.Cust_R = 0.0
        self.Cust_C = 0.0
        self.Urban = 0.0
        self.PE_R = 0.0
        self.PE_C = 0.0
        self.EnergySavingTarget_P = 0.0

        # Load period defaults (from NetLogo load)
        self.Peak_Period = 0.5
        self.Base_Period = 24.0
        self.Peak_Def = 5.0
        self.RampRate_Peak = 10.0
        self.RampRate_Cycle = 5.0
        self.min_CyclePeriod = 3.0
        self.FluctuationLimit = 20.0

        # IPP contract-floor settings (ETS-conditioned).
        self.IPP_Production = (
            self.ipp_production_percent_cf_ets_on
            if self.enable_carbon_market
            else self.ipp_production_percent_cf_ets_off
        )

        # Financing and cost parameters for revenue requirement (NetLogo defaults)
        self.BankInterest = 3.0
        self.CostOfEquity = 12.0
        self.LoanShare = 70.0
        self.VAT = 10.0
        self.DebtReserve = 100.0
        self.Inflation = 5.1
        self.DebtReserveInterest = 1.3
        self.Escalation_OMCost = 1.0
        self.Escalation_FuelCost = 0.0
        self.ProdTaxCredit = 0.0
        self.IPP_CapSubsidy = 0.0
        self.IPP_InterestSubsidy = 0.0
        self.IPP_Incentives = 0.0
        self.IPP_LoanPeriod = 15
        self.IPP_PTCPeriod = 0
        self.IPP_LifeTime = 30

        # Construction cost profiles (NetLogo load)
        self.ConstructionCostProfile = [
            [25, 25, 25, 25],  # 1 coal
            [50, 50],          # 2 PLTGU
            [50, 50],          # 3 PLTG
            [15, 15, 15, 15, 15, 15, 10],  # 4 geothermal
            [15, 15, 15, 15, 15, 15, 10],  # 5 large hydro
            [100],             # 6 small hydro
            [100],             # 7 wind
            [100],             # 8 waste to energy
            [100],             # 9 bioenergy
            [100],             # 10 solar
            [30, 30, 40],      # 11 oil
        ]

        # Fuel cost parameters (NetLogo load)
        self.coal_caloric = 17572.8
        self.gas_caloric = 1054368
        self.biodiesel_caloric = 32797.6
        self.oil_caloric = 37948.88
        self.kwh_to_kj = 3600.0

        # Energy price table (year -> price by fuel type)
        self.energy_prices = _build_energy_price_map(
            self.data["energy_prices"])
        self.l_labour_cost_2016 = _om_cost_vector(
            self.data["om_costs"], "Labour cost")
        self.l_capital_cost_2016_g = _om_cost_vector(
            self.data["om_costs"], "Average growth of capital cost")
        self.l_var_cost_2016 = _om_cost_vector(
            self.data["om_costs"], "Variable cost")

        self.leconomic_impact: list[MacroImpactRow] = []
        self.emission_constraint = False
        self.emission_growth_target = 0.0
        self.carbon_policy_active = False
        self._scenario_emission_constraint_enabled = False

        # Legacy NetLogo 11%/14% emission-constraint path is optional and OFF by default.
        if self.config.enable_legacy_emission_constraint:
            if self.scenario_name == "11% emission reduction":
                self.emission_growth_target = -11.0
                self._scenario_emission_constraint_enabled = True
            elif self.scenario_name == "14% emission reduction":
                self.emission_growth_target = -14.0
                self._scenario_emission_constraint_enabled = True
        self.emission_growth = 1.0 + (self.emission_growth_target / 100.0)
        self._sync_policy_switches()

        # Macro IO inputs (not yet sourced from data; keep explicit defaults)
        self.Industry = 0.0
        self.Services = 0.0
        self.total_ops_emission_kg = 0.0
        self.total_construction_emission_kg = 0.0
        self.total_system_emission_kg = 0.0

    def _create_agents(self) -> None:
        """Create agents from loaded data.

        Linkage:
        - Technology and power plant agents are built from CSV data.
        - Region agents merge multiple demand tables.
        """
        self.technologies.clear()
        self.power_plants.clear()
        self.regions.clear()
        self._tech_index.clear()

        for row in _iter_rows(self.data["technology"]):
            agent = TechnologyAgent(len(self.technologies), self)
            _apply_tech_record(agent, row)
            _apply_tech_nl_mappings(agent, row)
            self.technologies.append(agent)
            _index_tech(self._tech_index, agent)

        pp_rows = self._expand_power_plant_rows_by_machine(
            list(_iter_rows(self.data["power_plants"]))
        )
        for row in pp_rows:
            agent = PowerPlantAgent(len(self.power_plants), self)
            _apply_pp_record(agent, row)
            _apply_pp_nl_mappings(agent, row)
            self.power_plants.append(agent)

        region_rows = _expand_region_rows(
            list(_iter_rows(self.data["regions"])),
            target_region_count=self.config.target_region_count,
        )
        for row in region_rows:
            agent = RegionAgent(len(self.regions), self)
            _apply_region_record(agent, row)
            _apply_region_nl_mappings(agent)
            self.regions.append(agent)

    def _expand_power_plant_rows_by_machine(
        self,
        rows: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Normalize PP rows and preserve whether identity came from machine-level input.

        The capacity table is region/technology/owner aggregated, so most rows do not
        carry explicit plant + L3-machine identity. We tag those rows as `aggregated`
        so downstream machine mapping can avoid collapsing the entire owner bucket to
        a single representative plant.
        """
        normalized: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            plant_name = str(item.get("PPPowerPlantName", "") or "").strip()
            machine_name = str(item.get("PPL3Machine", "") or "").strip()
            if plant_name or machine_name:
                item["PPIdentitySource"] = "explicit"
            else:
                item["PPIdentitySource"] = "aggregated"
                item.setdefault("PPPowerPlantName", "")
                item.setdefault("PPL3Machine", "")
            normalized.append(item)
        return normalized

    def candidate_tech_pool_for_pp(
        self,
        pp: PowerPlantAgent,
    ) -> tuple[list[TechnologyAgent], str]:
        """Return technology candidates with region-first matching and fallback scope."""
        code = _safe_int(pp.PPCode)
        owner = _safe_int(pp.PPOwner)
        region = _safe_int(pp.PPRegion)
        if code <= 0:
            return [], "none"

        exact_owner = list(self._tech_index.get((code, owner), []))
        any_owner = list(self._tech_index.get((code, "any"), []))

        if region > 0 and exact_owner:
            region_exact = [t for t in exact_owner if _safe_int(
                getattr(t, "TRegion", 0)) == region]
            if region_exact:
                return region_exact, "exact_owner_region"
        if region > 0 and any_owner:
            region_any = [t for t in any_owner if _safe_int(
                getattr(t, "TRegion", 0)) == region]
            if region_any:
                return region_any, "any_owner_region"
        if exact_owner:
            return exact_owner, "exact_owner_any_region"
        if any_owner:
            return any_owner, "any_owner_any_region"
        return [], "none"

    def _record_pp_machine_mapping_debug(
        self,
        *,
        pp: PowerPlantAgent,
        mapping_scope: str,
        candidates_count: int,
        slice_rows: list[tuple[tuple[int, str, str], float, TechnologyAgent | None]],
    ) -> None:
        """Store one debug row per PP-machine mapping slice (once per PP-year)."""
        debug_key = (int(self.year), int(pp.unique_id))
        if debug_key in self._pp_machine_mapping_debug_seen:
            return
        self._pp_machine_mapping_debug_seen.add(debug_key)
        pp_capacity = max(0.0, _to_float(pp.PPCapacity))
        source = str(getattr(pp, "PPIdentitySource", "")
                     or "aggregated").strip().lower() or "aggregated"
        machine_count = len(slice_rows)
        for machine_key, share, tech in slice_rows:
            mapped_capacity = pp_capacity * max(0.0, _to_float(share))
            self._pp_machine_mapping_debug_rows.append(
                {
                    "year": int(self.year),
                    "pp_uid": int(pp.unique_id),
                    "PPYear": _safe_int(pp.PPYear),
                    "region_code": _safe_int(pp.PPRegion),
                    "tech_code": _safe_int(pp.PPCode),
                    "owner_code": _safe_int(pp.PPOwner),
                    "pp_identity_source": source,
                    "mapping_scope": mapping_scope,
                    "candidate_count": int(candidates_count),
                    "machine_count": int(machine_count),
                    "source_capacity_mw": pp_capacity,
                    "machine_capacity_share": max(0.0, _to_float(share)),
                    "mapped_capacity_mw": mapped_capacity,
                    "PPPowerPlantName": machine_key[1],
                    "PPL3Machine": machine_key[2],
                    "tech_year": _safe_int(getattr(tech, "Tyear", 0)) if tech is not None else 0,
                    "tech_region": _safe_int(getattr(tech, "TRegion", 0)) if tech is not None else 0,
                    "tech_owner": _safe_int(getattr(tech, "TOwner", 0)) if tech is not None else 0,
                    "tech_capacity_mw": _to_float(getattr(tech, "TCapacity", 0.0)) if tech is not None else 0.0,
                    "tech_carbon_trade_category": _safe_int(getattr(tech, "TCarbonTradeCategory", 0))
                    if tech is not None
                    else 0,
                }
            )

    def _validate_technology_configuration(self) -> None:
        """Validate selected technology dataset and escalation anchor coverage."""
        source_file = str(self.data.get("technology_source_file") or "")
        if not source_file:
            raise ValueError("Technology dataset source file is not recorded")

        years = {
            _safe_int(getattr(t, "Tyear", 0))
            for t in self.technologies
            if _safe_int(getattr(t, "Tyear", 0)) > 0
        }
        if not years:
            # Some source files contain no usable year field; fall back to "latest available row"
            # behavior in _select_technology by disabling base-year freeze.
            self.freeze_tech_to_base_year = False
            self.tech_base_year = 0
            return
        if self.freeze_tech_to_base_year and self.tech_base_year > 0:
            if self.tech_base_year not in years:
                eligible_years = [y for y in years if y <= self.tech_base_year]
                self.tech_base_year = max(
                    eligible_years) if eligible_years else max(years)

    # ---- Simulation step ----

    def step(self) -> None:
        if self.year > self.final_year:
            return

        self.run_year()
        self.year += 1

    def run_year(self) -> None:
        """Run all sub-models for a single simulation year.

        Order matters: sync states, compute demand, then dispatch.
        """
        self._sync_region_years()
        self._sync_policy_switches()
        self._sync_power_plants()
        self._compute_demand()
        self._optimize_dispatch()
        self._compute_emissions()
        self._run_carbon_market()
        self._compute_economic_impact()
        self._record_outputs()
        self.datacollector.collect(self)

    def _sync_policy_switches(self) -> None:
        """Sync year-dependent policy switches used by dispatch and accounting."""
        self.carbon_policy_active = self._carbon_market_engine.is_active_year(
            self.year)
        self._current_transition_support_rate = _clamp_float(
            _to_float(self._transition_support_rate_by_year.get(self.year, 0.0)),
            0.0,
            self.transition_fund_capex_support_max_share,
        )
        if (
            self.enable_hysteresis_ets_pause
            and self._hysteresis_pause_triggered
        ):
            # Hysteresis experiment keeps ETS off after trigger year to test persistence.
            self.carbon_policy_active = False
        self.emission_constraint = bool(self._scenario_emission_constraint_enabled) and (
            self.year >= self.policy_start_year
        )

    def is_pp_policy_retired(self, pp_uid: int, year: int) -> bool:
        """Return True when a PP has been flagged for policy retirement by given year."""
        forced_year = self._pp_forced_retirement_year_by_uid.get(int(pp_uid))
        return forced_year is not None and int(year) >= int(forced_year)

    # ---- Sub-model stubs (to be implemented in stages) ----

    def _compute_demand(self) -> None:
        """Compute demand and split it into peak/cycle/base periods."""
        for region in self.regions:
            year = self.year

            demand_mult = max(_to_float(self.demand_growth_multiplier), 0.0)
            commercial = _value_for_year(
                region.RCommercial_demand, year) * demand_mult
            residential = _value_for_year(
                region.RResidential_demand, year) * demand_mult
            industrial = _value_for_year(
                region.RIndustrial_demand, year) * demand_mult
            public = _value_for_year(region.RPublic_demand, year) * demand_mult

            commercial_adj = (
                1
                + (self.Ee_Cust_C * self.Cust_C / 100.0)
                + (self.Ee_Urban_C * self.Urban / 100.0)
                + (self.Ee_PE_C * self.PE_C / 100.0)
            ) * commercial
            residential_adj = (
                1
                + (self.Ee_Cust_R * self.Cust_R / 100.0)
                + (self.Ee_Urban_R * self.Urban / 100.0)
                + (self.Ee_PE_R * self.PE_R / 100.0)
            ) * residential
            industrial_adj = (
                1 + (self.Ee_Urban_I * self.Urban / 100.0)) * industrial
            public_adj = (1 - (self.EnergySavingTarget_P / 100.0)) * public

            total_demand = commercial_adj + residential_adj + industrial_adj + public_adj
            region.RTotal_demand = total_demand
            region.nl["RTotal-demand"] = total_demand

            region.daily_total_demand = (total_demand * 1000.0) / 365.0

            peak_load = _value_for_year(region.RPeak_load, year) * demand_mult
            peak_final = (
                (
                    1
                    + (self.Ee_Cust_C * self.Cust_C / 100.0)
                    + (self.Ee_Urban_C * self.Urban / 100.0)
                    + (self.Ee_PE_C * self.PE_C / 100.0)
                )
                * (_to_float(region.RCommercial_peakweight) * peak_load)
                + (
                    1
                    + (self.Ee_Cust_R * self.Cust_R / 100.0)
                    + (self.Ee_Urban_R * self.Urban / 100.0)
                    + (self.Ee_PE_R * self.PE_R / 100.0)
                )
                * (_to_float(region.RResidential_peakweight) * peak_load)
                + (1 + (self.Ee_Urban_I * self.Urban / 100.0))
                * (_to_float(region.RIndustrial_peakweight) * peak_load)
                + (1 - (self.EnergySavingTarget_P / 100.0))
                * (_to_float(region.RPublic_peakweight) * peak_load)
            )
            region.RPeak_final = peak_final
            region.nl["RPeak-final"] = peak_final

            # Load decomposition (peak, cycle, base) per NetLogo logic
            t_peak = float(self.Peak_Period)
            t_cycle = 23.0
            daily_peak_height = (self.Peak_Def / 100.0) * \
                (region.RPeak_final or 0.0)
            daily_base_height = (
                (
                    region.daily_total_demand
                    - (t_peak * daily_peak_height)
                    - (t_cycle * (region.RPeak_final or 0.0))
                    + (t_cycle * daily_peak_height)
                )
                / (self.Base_Period - t_cycle)
            )
            daily_cycle_height = (region.RPeak_final or 0.0) - \
                daily_peak_height - daily_base_height

            while (
                (self.Base_Period * daily_base_height) < (t_cycle * daily_cycle_height)
                or (daily_base_height * daily_cycle_height < 0)
            ):
                t_cycle -= 1.0
                if t_cycle < self.min_CyclePeriod:
                    break
                daily_base_height = (
                    (
                        region.daily_total_demand
                        - (t_peak * daily_peak_height)
                        - (t_cycle * (region.RPeak_final or 0.0))
                        + (t_cycle * daily_peak_height)
                    )
                    / (self.Base_Period - t_cycle)
                )
                daily_cycle_height = (
                    region.RPeak_final or 0.0) - daily_peak_height - daily_base_height

            region.Cycle_Period = t_cycle
            region.RCycle_Period = t_cycle
            region.RPeak_Period = t_peak
            region.DailyPeakHeight = daily_peak_height
            region.DailyCycleHeight = daily_cycle_height
            region.DailyBaseHeight = daily_base_height

            region.Unserved_PeakDemand = daily_peak_height * t_peak
            region.Unserved_CycleDemand = daily_cycle_height * t_cycle
            region.Unserved_BaseDemand = daily_base_height * self.Base_Period

            # NetLogo parity (2017+): scale demand served by production-reserve factor.
            # In deterministic mode we use historical mean; in stochastic mode we draw
            # from historical 2010-2016 reserve distribution and clamp to observed range.
            if self.year > 2016:
                reserve_factor = self._production_reserve_factor(
                    _safe_int(region.region_code))
                region.RProd_reserves = reserve_factor
                region.nl["RProd-reserves"] = reserve_factor
                region.Unserved_PeakDemand *= reserve_factor
                region.Unserved_CycleDemand *= reserve_factor
                region.Unserved_BaseDemand *= reserve_factor

            region.nl["RPeak-Period"] = t_peak
            region.nl["RCycle-Period"] = t_cycle
            region.nl["Unserved-PeakDemand"] = region.Unserved_PeakDemand
            region.nl["Unserved-CycleDemand"] = region.Unserved_CycleDemand
            region.nl["Unserved-BaseDemand"] = region.Unserved_BaseDemand

            if self.emission_constraint:
                emission = _value_for_year(region.REmission, year)
                region.EmissionLimit = (
                    emission * self.emission_growth) / 365.0
                region.nl["EmissionLimit"] = region.EmissionLimit
            else:
                region.EmissionLimit = 0.0
                region.nl["EmissionLimit"] = 0.0

    def _optimize_dispatch(self) -> None:
        """Linear programming dispatch per region (cost minimization)."""
        for region in self.regions:
            if region.region_code is None:
                continue
            if region.RYear != self.year:
                continue
            region.ROptimisedCost = 0.0
            region.nl["ROptimisedCost"] = 0.0
            region.nl["ReoptIterations"] = 0
            region.nl["NewPlantBuilds"] = 0
            region.nl["DispatchFeasible"] = 0

            pps = _pps_for_dispatch(
                self.power_plants,
                region_code=region.region_code,
                year=self.year,
                emission_constraint=self.emission_constraint,
                model=self,
            )
            if not pps:
                continue

            # Prevent cross-year carryover if this year's LP is infeasible.
            for pp in pps:
                pp.PPPeak_Production = 0.0
                pp.PPCycle_Production = 0.0
                pp.PPBase_Production = 0.0
                pp.nl["PPPeak-Production"] = 0.0
                pp.nl["PPCycle-Production"] = 0.0
                pp.nl["PPBase-Production"] = 0.0

            top_shortfall_penalty_cost = (
                self.top_shortfall_penalty_usd_per_mwh *
                self._fx_rate_idr_per_usd(self.year)
            )
            dispatch_stage = "initial_dispatch"
            result = _dispatch_lp(
                pps,
                _to_float(region.Unserved_PeakDemand),
                _to_float(region.Unserved_CycleDemand),
                _to_float(region.Unserved_BaseDemand),
                _to_float(region.Cycle_Period),
                float(self.Peak_Period),
                float(self.Base_Period),
                float(self.RampRate_Peak),
                float(self.RampRate_Cycle),
                fluctuation_limit=float(self.FluctuationLimit),
                emission_limit=region.EmissionLimit if self.emission_constraint else None,
                year=self.year,
                production_constraint_mode="auto",
                top_mode=self.top_mode,
                top_shortfall_penalty_cost=top_shortfall_penalty_cost,
            )

            if not result["success"]:
                self._record_infeasibility_diagnostic(
                    region=region,
                    stage="initial_dispatch",
                    pps=pps,
                    lp_result=result,
                )
                if self.year > 2016:
                    build_result = None
                    if not self.enforce_endogenous_build_construction_delay:
                        build_result = self._resolve_infeasible_with_new_build(
                            region, pps)
                    if build_result is not None:
                        region.nl["ReoptIterations"] = 0
                        region.nl["NewPlantBuilds"] = build_result["new_build_count"]
                        result = build_result
                        pps = build_result["dispatch_pps"]
                        dispatch_stage = "candidate_same_year_build"
                    else:
                        reopt_result, reopt_iterations, last_lp_result = (
                            self._reoptimize_dispatch_2017_plus(region, pps)
                        )
                        region.nl["ReoptIterations"] = reopt_iterations
                        if reopt_result is None:
                            self._record_infeasibility_diagnostic(
                                region=region,
                                stage="reopt_relaxation",
                                pps=pps,
                                lp_result=last_lp_result
                                if last_lp_result is not None
                                else {
                                    "success": False,
                                    "status": 1,
                                    "message": "Relaxation failed",
                                },
                            )
                            continue
                        region.nl["NewPlantBuilds"] = reopt_result["new_build_count"]
                        result = reopt_result
                        pps = reopt_result["dispatch_pps"]
                        dispatch_stage = "reopt_relaxation"
                else:
                    reopt_result, reopt_iterations = self._reoptimize_dispatch(
                        region, pps)
                    region.nl["ReoptIterations"] = reopt_iterations
                    if reopt_result is None:
                        self._record_infeasibility_diagnostic(
                            region=region,
                            stage="reopt_relaxation",
                            pps=pps,
                            lp_result={"success": False, "status": 1,
                                       "message": "Relaxation failed"},
                        )
                        continue
                    result = reopt_result
                    dispatch_stage = "reopt_relaxation"

            _store_dispatch_results(pps, result["x"])
            self._record_dispatch_contract_shortfall(
                region_code=_safe_int(region.region_code),
                pps=pps,
                result=result,
                penalty_cost_per_mwh=top_shortfall_penalty_cost,
            )
            self._record_dispatch_constraint_status(
                region=region,
                result=result,
                stage=dispatch_stage,
            )
            objective_cost = result.get("objective_cost")
            if isinstance(objective_cost, (int, float)):
                region.ROptimisedCost = float(
                    objective_cost) * 365.0 / 1_000_000.0
                region.nl["ROptimisedCost"] = region.ROptimisedCost
            region.nl["DispatchFeasible"] = 1

    def _reoptimize_dispatch(
        self,
        region: RegionAgent,
        pps: list[PowerPlantAgent],
    ) -> tuple[Dict[str, Any] | None, int]:
        """NetLogo-style fallback when the first LP solve is infeasible.

        Re-optimization logic follows NetLogo's load-period relaxation:
        lower cycle duration first, then lower peak duration.
        """
        max_reopt_iterations = 200
        t_peak = _to_float(getattr(region, "RPeak_Period", self.Peak_Period))
        t_cycle = _to_float(region.Cycle_Period)
        daily_peak_height = _to_float(region.DailyPeakHeight)

        for iteration in range(1, max_reopt_iterations + 1):
            if t_cycle > self.min_CyclePeriod:
                t_cycle -= 1.0
            else:
                t_peak = max(t_peak - 0.1, 0.1)

            denominator = self.Base_Period - t_cycle
            if denominator <= 0:
                continue

            daily_base_height = (
                (
                    _to_float(region.daily_total_demand)
                    - (t_peak * daily_peak_height)
                    - (t_cycle * _to_float(region.RPeak_final))
                    + (t_cycle * daily_peak_height)
                )
                / denominator
            )
            daily_cycle_height = _to_float(
                region.RPeak_final) - daily_peak_height - daily_base_height

            if (self.Base_Period * daily_base_height) < (t_cycle * daily_cycle_height):
                continue
            if (daily_base_height * daily_cycle_height) < 0:
                continue

            unserved_peak = max(daily_peak_height * t_peak, 0.0)
            unserved_cycle = max(daily_cycle_height * t_cycle, 0.0)
            unserved_base = max(daily_base_height * self.Base_Period, 0.0)

            result = _dispatch_lp(
                pps,
                unserved_peak,
                unserved_cycle,
                unserved_base,
                t_cycle,
                t_peak,
                float(self.Base_Period),
                float(self.RampRate_Peak),
                float(self.RampRate_Cycle),
                fluctuation_limit=float(self.FluctuationLimit),
                emission_limit=region.EmissionLimit if self.emission_constraint else None,
                year=self.year,
                production_constraint_mode="ub",
                top_mode=self.top_mode,
                top_shortfall_penalty_cost=(
                    self.top_shortfall_penalty_usd_per_mwh *
                    self._fx_rate_idr_per_usd(self.year)
                ),
            )
            if not result["success"]:
                continue

            region.Cycle_Period = t_cycle
            region.RCycle_Period = t_cycle
            region.RPeak_Period = t_peak
            region.DailyPeakHeight = daily_peak_height
            region.DailyCycleHeight = daily_cycle_height
            region.DailyBaseHeight = daily_base_height
            region.Unserved_PeakDemand = unserved_peak
            region.Unserved_CycleDemand = unserved_cycle
            region.Unserved_BaseDemand = unserved_base

            region.nl["RPeak-Period"] = t_peak
            region.nl["RCycle-Period"] = t_cycle
            region.nl["Unserved-PeakDemand"] = unserved_peak
            region.nl["Unserved-CycleDemand"] = unserved_cycle
            region.nl["Unserved-BaseDemand"] = unserved_base

            return result, iteration

        return None, max_reopt_iterations

    def _reoptimize_dispatch_2017_plus(
        self,
        region: RegionAgent,
        existing_pps: list[PowerPlantAgent],
    ) -> tuple[Dict[str, Any] | None, int, Dict[str, Any] | None]:
        """NetLogo Re-OptimalDispatch2017+ / Re-OptimalDispatch-Env2017+ parity path.

        This path:
        - Relaxes cycle period then peak period.
        - Solves with candidate new-build variables.
        - Keeps IPP minimum production constraints active for existing plants.
        - Applies intermittent base-load cap and emission limit when enabled.
        """
        candidate_specs = self._build_candidate_specs(region)
        if not candidate_specs:
            return (
                None,
                0,
                {
                    "success": False,
                    "status": 1,
                    "message": "No candidate technology specs available",
                },
            )

        max_reopt_iterations = 200
        t_peak = _to_float(getattr(region, "RPeak_Period", self.Peak_Period))
        t_cycle = _to_float(region.Cycle_Period)
        daily_peak_height = _to_float(region.DailyPeakHeight)
        last_lp_result: Dict[str, Any] | None = None

        for iteration in range(1, max_reopt_iterations + 1):
            if t_cycle > self.min_CyclePeriod:
                t_cycle -= 1.0
            else:
                t_peak = max(t_peak - 0.1, 0.1)

            denominator = self.Base_Period - t_cycle
            if denominator <= 0:
                continue

            daily_base_height = (
                (
                    _to_float(region.daily_total_demand)
                    - (t_peak * daily_peak_height)
                    - (t_cycle * _to_float(region.RPeak_final))
                    + (t_cycle * daily_peak_height)
                )
                / denominator
            )
            daily_cycle_height = _to_float(
                region.RPeak_final) - daily_peak_height - daily_base_height

            if (self.Base_Period * daily_base_height) < (t_cycle * daily_cycle_height):
                continue
            if (daily_base_height * daily_cycle_height) < 0:
                continue

            unserved_peak = max(daily_peak_height * t_peak, 0.0)
            unserved_cycle = max(daily_cycle_height * t_cycle, 0.0)
            unserved_base = max(daily_base_height * self.Base_Period, 0.0)

            lp_result = _dispatch_lp_with_candidates(
                existing_pps,
                candidate_specs,
                peak_demand=unserved_peak,
                cycle_demand=unserved_cycle,
                base_demand=unserved_base,
                cycle_period=t_cycle,
                peak_period=t_peak,
                base_period=float(self.Base_Period),
                ramp_rate_peak=float(self.RampRate_Peak),
                ramp_rate_cycle=float(self.RampRate_Cycle),
                fluctuation_limit=float(self.FluctuationLimit),
                emission_limit=region.EmissionLimit if self.emission_constraint else None,
                year=self.year,
                production_constraint_mode="ub",
                top_mode=self.top_mode,
                top_shortfall_penalty_cost=(
                    self.top_shortfall_penalty_usd_per_mwh *
                    self._fx_rate_idr_per_usd(self.year)
                ),
            )
            last_lp_result = lp_result
            if not lp_result["success"]:
                continue
            if self.enforce_endogenous_build_construction_delay:
                queued_count = self._queue_delayed_endogenous_builds(
                    region=region,
                    candidate_specs=candidate_specs,
                    lp_result=lp_result,
                    peak_period=t_peak,
                    cycle_period=t_cycle,
                )
                last_lp_result = dict(lp_result)
                last_lp_result["success"] = False
                last_lp_result["status"] = int(lp_result.get("status", 2))
                last_lp_result["message"] = (
                    "Endogenous builds queued with construction delay; unavailable for same-year dispatch"
                )
                last_lp_result["queued_build_count"] = queued_count
                return None, iteration, last_lp_result

            region.Cycle_Period = t_cycle
            region.RCycle_Period = t_cycle
            region.RPeak_Period = t_peak
            region.DailyPeakHeight = daily_peak_height
            region.DailyCycleHeight = daily_cycle_height
            region.DailyBaseHeight = daily_base_height
            region.Unserved_PeakDemand = unserved_peak
            region.Unserved_CycleDemand = unserved_cycle
            region.Unserved_BaseDemand = unserved_base
            region.nl["RPeak-Period"] = t_peak
            region.nl["RCycle-Period"] = t_cycle
            region.nl["Unserved-PeakDemand"] = unserved_peak
            region.nl["Unserved-CycleDemand"] = unserved_cycle
            region.nl["Unserved-BaseDemand"] = unserved_base

            return (
                self._materialize_candidate_dispatch_result(
                    region=region,
                    existing_pps=existing_pps,
                    candidate_specs=candidate_specs,
                    lp_result=lp_result,
                    peak_period=t_peak,
                    cycle_period=t_cycle,
                ),
                iteration,
                last_lp_result,
            )

        return None, max_reopt_iterations, last_lp_result

    def _record_infeasibility_diagnostic(
        self,
        *,
        region: RegionAgent,
        stage: str,
        pps: list[PowerPlantAgent],
        lp_result: Dict[str, Any],
    ) -> None:
        """Store one infeasibility diagnostic row for audit."""
        demand_peak = _to_float(region.Unserved_PeakDemand)
        demand_cycle = _to_float(region.Unserved_CycleDemand)
        demand_base = _to_float(region.Unserved_BaseDemand)
        total_demand = demand_peak + demand_cycle + demand_base

        elig_peak = sum(1 for pp in pps if _to_float(
            pp.PPRampRate) > float(self.RampRate_Peak))
        elig_cycle = sum(1 for pp in pps if _to_float(
            pp.PPRampRate) > float(self.RampRate_Cycle))
        avail_prod = sum(_to_float(pp.PPAvailableProduction) for pp in pps)
        total_cap = sum(_to_float(pp.PPCapacity) for pp in pps)
        peak_period = _to_float(
            getattr(region, "RPeak_Period", self.Peak_Period))
        cycle_period = _to_float(region.Cycle_Period)
        base_period = float(self.Base_Period)
        peak_ramp_supply = sum(
            _to_float(pp.PPCapacity) * peak_period
            for pp in pps
            if _to_float(pp.PPRampRate) > float(self.RampRate_Peak)
        )
        cycle_ramp_supply = sum(
            _to_float(pp.PPCapacity) * cycle_period
            for pp in pps
            if _to_float(pp.PPRampRate) > float(self.RampRate_Cycle)
        )
        base_supply = sum(_to_float(pp.PPCapacity) * base_period for pp in pps)
        ipp_min_total = sum(
            _to_float(pp.PPMinProduction) for pp in pps if _safe_int(pp.PPOwner) == 1
        )
        ipp_min_exceeds_available_count = sum(
            1
            for pp in pps
            if _safe_int(pp.PPOwner) == 1
            and _to_float(pp.PPMinProduction) > _to_float(pp.PPAvailableProduction) + 1e-9
        )
        emission_limit = _to_float(region.EmissionLimit)
        emission_intensity_limit = (
            emission_limit / total_demand) if total_demand > 0 else 0.0
        weighted_fe = (
            sum(_to_float(pp.PPGHGOps) * _to_float(pp.PPAvailableProduction)
                for pp in pps) / avail_prod
            if avail_prod > 0
            else 0.0
        )

        blocker_hint = "mixed_or_solver"
        if avail_prod + 1e-9 < total_demand:
            blocker_hint = "energy_capacity_shortage"
        elif peak_ramp_supply + 1e-9 < demand_peak:
            blocker_hint = "peak_ramp_shortage"
        elif cycle_ramp_supply + 1e-9 < demand_cycle:
            blocker_hint = "cycle_ramp_shortage"
        elif ipp_min_exceeds_available_count > 0:
            blocker_hint = "ipp_min_exceeds_available"
        elif ipp_min_total > total_demand + 1e-9:
            blocker_hint = "ipp_min_overbind"
        elif self.emission_constraint and emission_intensity_limit > 0 and weighted_fe > emission_intensity_limit:
            blocker_hint = "emission_limit_tight"

        expected_mode = _expected_production_mode(
            year=self.year,
            stage=stage,
            emission_constraint=self.emission_constraint,
        )
        actual_mode = str(lp_result.get(
            "production_constraint_mode") or "unknown")
        mode_match = 1 if expected_mode == actual_mode else 0

        event_id = f"{self.year}:{_safe_int(region.region_code)}:{stage}:{len(self._infeasibility_rows) + 1}"
        self._infeasibility_rows.append(
            {
                "event_id": event_id,
                "year": self.year,
                "region_code": _safe_int(region.region_code),
                "stage": stage,
                "lp_success": 1 if bool(lp_result.get("success")) else 0,
                "lp_status": _safe_int(lp_result.get("status")),
                "lp_message": str(lp_result.get("message") or ""),
                "queued_build_count": _safe_int(lp_result.get("queued_build_count")),
                "expected_production_constraint_mode": expected_mode,
                "actual_production_constraint_mode": actual_mode,
                "production_constraint_mode_match": mode_match,
                "active_pp_count": len(pps),
                "eligible_peak_count": elig_peak,
                "eligible_cycle_count": elig_cycle,
                "total_capacity_mw": total_cap,
                "available_production_mwh_day": avail_prod,
                "peak_demand_mwh_day": demand_peak,
                "cycle_demand_mwh_day": demand_cycle,
                "base_demand_mwh_day": demand_base,
                "total_demand_mwh_day": total_demand,
                "peak_ramp_supply_mwh_day": peak_ramp_supply,
                "cycle_ramp_supply_mwh_day": cycle_ramp_supply,
                "base_supply_mwh_day": base_supply,
                "ipp_min_total_mwh_day": ipp_min_total,
                "ipp_min_exceeds_available_count": ipp_min_exceeds_available_count,
                "emission_intensity_limit_kg_mwh": emission_intensity_limit,
                "weighted_available_fe_kg_mwh": weighted_fe,
                "blocker_hint": blocker_hint,
                "emission_constraint": 1 if self.emission_constraint else 0,
                "emission_limit_kg_day": _to_float(region.EmissionLimit),
                "peak_period_hours": peak_period,
                "cycle_period_hours": cycle_period,
                "ramp_rate_peak_threshold": float(self.RampRate_Peak),
                "ramp_rate_cycle_threshold": float(self.RampRate_Cycle),
            }
        )
        self._append_reopt_parity_rows(
            event_id=event_id,
            region=region,
            stage=stage,
            total_demand=total_demand,
            demand_peak=demand_peak,
            demand_cycle=demand_cycle,
            demand_base=demand_base,
            peak_ramp_supply=peak_ramp_supply,
            cycle_ramp_supply=cycle_ramp_supply,
            base_supply=base_supply,
            avail_prod=avail_prod,
            ipp_min_total=ipp_min_total,
            emission_intensity_limit=emission_intensity_limit,
            weighted_fe=weighted_fe,
            expected_mode=expected_mode,
            actual_mode=actual_mode,
        )

    def _append_reopt_parity_rows(
        self,
        *,
        event_id: str,
        region: RegionAgent,
        stage: str,
        total_demand: float,
        demand_peak: float,
        demand_cycle: float,
        demand_base: float,
        peak_ramp_supply: float,
        cycle_ramp_supply: float,
        base_supply: float,
        avail_prod: float,
        ipp_min_total: float,
        emission_intensity_limit: float,
        weighted_fe: float,
        expected_mode: str,
        actual_mode: str,
    ) -> None:
        """Append compact constraint-level parity audit rows."""

        def add_row(
            *,
            constraint_family: str,
            netlogo_rule: str,
            lhs: float,
            rhs: float,
            sense: str,
        ) -> None:
            if sense == ">=":
                gap = lhs - rhs
                ok = 1 if lhs + 1e-9 >= rhs else 0
            elif sense == "<=":
                gap = rhs - lhs
                ok = 1 if lhs <= rhs + 1e-9 else 0
            else:
                gap = abs(lhs - rhs)
                ok = 1 if abs(lhs - rhs) <= 1e-9 else 0
            self._reopt_parity_rows.append(
                {
                    "event_id": event_id,
                    "year": self.year,
                    "region_code": _safe_int(region.region_code),
                    "stage": stage,
                    "constraint_family": constraint_family,
                    "netlogo_rule": netlogo_rule,
                    "lhs": lhs,
                    "rhs": rhs,
                    "sense": sense,
                    "gap": gap,
                    "constraint_ok": ok,
                }
            )

        add_row(
            constraint_family="peak_demand",
            netlogo_rule="sum(peak_dispatch[ramp>RampRate-Peak]) >= Unserved-PeakDemand",
            lhs=peak_ramp_supply,
            rhs=demand_peak,
            sense=">=",
        )
        add_row(
            constraint_family="cycle_demand",
            netlogo_rule="sum(cycle_dispatch[ramp>RampRate-Cycle]) >= Unserved-CycleDemand",
            lhs=cycle_ramp_supply,
            rhs=demand_cycle,
            sense=">=",
        )
        add_row(
            constraint_family="base_demand",
            netlogo_rule="sum(base_dispatch) >= Unserved-BaseDemand",
            lhs=base_supply,
            rhs=demand_base,
            sense=">=",
        )
        add_row(
            constraint_family="total_energy_upper",
            netlogo_rule="sum(dispatch) <= sum(PPAvailableProduction) when production mode is ub",
            lhs=total_demand,
            rhs=avail_prod,
            sense="<=",
        )
        add_row(
            constraint_family="ipp_min_production",
            netlogo_rule="sum(dispatch[IPP]) >= sum(PPMinProduction[IPP])",
            lhs=total_demand,
            rhs=ipp_min_total,
            sense=">=",
        )
        if self.emission_constraint and emission_intensity_limit > 0:
            add_row(
                constraint_family="emission_intensity",
                netlogo_rule="weighted_fe <= EmissionLimit / total_demand",
                lhs=weighted_fe,
                rhs=emission_intensity_limit,
                sense="<=",
            )

        self._reopt_parity_rows.append(
            {
                "event_id": event_id,
                "year": self.year,
                "region_code": _safe_int(region.region_code),
                "stage": stage,
                "constraint_family": "production_mode_parity",
                "netlogo_rule": expected_mode,
                "lhs": actual_mode,
                "rhs": expected_mode,
                "sense": "==",
                "gap": 0.0 if expected_mode == actual_mode else 1.0,
                "constraint_ok": 1 if expected_mode == actual_mode else 0,
            }
        )

    def _build_candidate_specs(self, region: RegionAgent) -> list[dict[str, Any]]:
        """Build NetLogo-style 2017+ candidate technologies for re-optimization."""
        if region.region_code is None:
            return []

        def select_new_build_tech(code: int) -> TechnologyAgent | None:
            cands = [
                t
                for t in self.technologies
                if _safe_int(t.TCode) == code and _safe_int(t.TOwner) == 3
            ]
            if not cands:
                cands = [t for t in self.technologies if _safe_int(
                    t.TCode) == code]
            if not cands:
                return None
            min_cf = self.rr_candidate_min_cf_percent
            cands_with_cf = [
                t
                for t in cands
                if _to_float(getattr(t, "TCF", 0.0)) >= min_cf
            ]
            if cands_with_cf:
                cands = cands_with_cf

            def score(t: TechnologyAgent) -> tuple[int, float, float]:
                return (
                    _safe_int(getattr(t, "Tyear", 0)),
                    _to_float(getattr(t, "TCF", 0.0)),
                    _to_float(getattr(t, "TEfficiency", 0.0)),
                )

            return max(cands, key=score)

        candidate_specs: list[dict[str, Any]] = []
        for code in range(1, 12):
            tech = select_new_build_tech(code)
            if tech is None:
                continue

            # Build a 1 MW virtual IPP to estimate levelized dispatch costs.
            virtual = PowerPlantAgent(-1, self)
            _apply_pp_nl_mappings(
                virtual,
                {
                    "region_code": region.region_code,
                    "tech_code": code,
                    "owner_code": 1,
                    "owner_name": "IPP",
                    "technology": getattr(tech, "TTypeName", f"Tech {code}"),
                    "PPYear": self.year,
                    "PPCapacity": 1.0,
                },
            )
            virtual.PPRegion = region.region_code
            virtual.PPCode = code
            virtual.PPOwner = 1
            virtual.PPYear = self.year
            virtual.PPCapacity = 1.0
            virtual.PPActive = 1

            _apply_tech_to_pp(virtual, tech)
            _apply_sensitivity_controls(virtual, self)
            _apply_tech_escalation(virtual, tech, self)
            if _to_float(virtual.PPCF) < self.rr_candidate_min_cf_percent:
                continue
            virtual.PPLifetime = self.IPP_LifeTime
            virtual.nl["PPLifetime"] = virtual.PPLifetime
            _update_fuel_cost(virtual, self)
            _apply_revenue_requirement_costs(virtual, self)
            _compute_pp_derived(virtual, self)
            expected_price = self._expected_carbon_price(
                _safe_int(region.region_code))
            renewable_codes = {4, 5, 6, 7, 8, 9, 10}
            renewable_discount = 0.0
            if code in renewable_codes and expected_price > 0:
                renewable_discount = _clamp_float(
                    expected_price / 400.0, 0.0, 0.25)
            if code in renewable_codes and self._current_transition_support_rate > 0.0:
                renewable_discount = _clamp_float(
                    renewable_discount
                    + (self._current_transition_support_rate *
                       self.transition_fund_discount_elasticity),
                    0.0,
                    0.45,
                )
            region_backlog_mwh = max(
                0.0,
                _to_float(self._replacement_energy_backlog_mwh_by_region.get(
                    _safe_int(region.region_code), 0.0)),
            )
            if code in renewable_codes and region_backlog_mwh > 0.0:
                region_demand_mwh = max(1.0, _to_float(
                    region.RTotal_demand) * 1000.0)
                backlog_push = _clamp_float(
                    region_backlog_mwh / region_demand_mwh, 0.0, 0.30)
                renewable_discount = _clamp_float(
                    renewable_discount + (0.20 * backlog_push), 0.0, 0.45)
            peak_cost = _to_float(virtual.PPPeak_Cost) * \
                (1.0 - renewable_discount)
            cycle_cost = _to_float(virtual.PPCycle_Cost) * \
                (1.0 - renewable_discount)
            base_cost = _to_float(virtual.PPBase_Cost) * \
                (1.0 - renewable_discount)

            potential_attr = {
                4: "RP_Geothermal",
                5: "RP_Hydro",
                6: "RP_MHP",
                7: "RP_Wind",
                8: "RP_Biogas",
                9: "RP_Biomass",
                10: "RP_Solar",
            }.get(code)
            capacity_limit_mw: float | None = None
            if potential_attr is not None:
                raw_potential = _to_float(getattr(region, potential_attr, 0.0))
                if raw_potential > 0:
                    min_cf = min(
                        (
                            _to_float(t.TCF)
                            for t in self.technologies
                            if _safe_int(t.TCode) == code
                            and _safe_int(t.TOwner) == 3
                            and _to_float(t.TCF) > 0
                        ),
                        default=max(_to_float(virtual.PPCF), 1.0),
                    )
                    capacity_limit_mw = raw_potential * (min_cf / 100.0)

            candidate_specs.append(
                {
                    "code": code,
                    "ramp_rate": _to_float(virtual.PPRampRate),
                    "emission_factor": _to_float(virtual.PPGHGOps),
                    "peak_cost": peak_cost,
                    "cycle_cost": cycle_cost,
                    "base_cost": base_cost,
                    "capacity_limit_mw": capacity_limit_mw,
                    "renewable_discount": renewable_discount,
                    "construction_period_years": max(1, _safe_int(getattr(virtual, "PPConstruction_Period", 1))),
                }
            )
        return candidate_specs

    def _queue_delayed_endogenous_builds(
        self,
        *,
        region: RegionAgent,
        candidate_specs: list[dict[str, Any]],
        lp_result: Dict[str, Any],
        peak_period: float,
        cycle_period: float,
    ) -> int:
        """Queue endogenous builds for future commissioning (strict construction delay)."""
        x_candidates = cast(
            Sequence[float], lp_result.get("x_candidates") or [])
        queued_count = 0
        for i, spec in enumerate(candidate_specs):
            base_idx = i * 3
            if (base_idx + 2) >= len(x_candidates):
                continue
            peak = max(0.0, float(x_candidates[base_idx + 0]))
            cycle = max(0.0, float(x_candidates[base_idx + 1]))
            base = max(0.0, float(x_candidates[base_idx + 2]))
            dispatch_total = peak + cycle + base
            if dispatch_total <= 1e-9:
                continue
            construction_period_years = max(1, _safe_int(
                spec.get("construction_period_years")))
            commissioning_year = int(self.year) + construction_period_years
            queued_pp = self._construct_new_power_plant_agent(
                unique_id=len(self.power_plants),
                region=region,
                tech_code=_safe_int(spec.get("code")),
                peak_production=peak,
                cycle_production=cycle,
                base_production=base,
                peak_period=peak_period,
                cycle_period=cycle_period,
                commissioning_year=commissioning_year,
                dispatch_active_now=False,
                queued_year=self.year,
            )
            if queued_pp is None:
                continue
            self.power_plants.append(queued_pp)
            queued_count += 1
            self._endogenous_build_timeline_rows.append(
                {
                    "event": "queued",
                    "year": int(self.year),
                    "region_code": _safe_int(region.region_code),
                    "plant_uid": _safe_int(queued_pp.unique_id),
                    "PPCode": _safe_int(queued_pp.PPCode),
                    "PPOwner": _safe_int(queued_pp.PPOwner),
                    "PPPowerPlantName": str(getattr(queued_pp, "PPPowerPlantName", "") or ""),
                    "PPL3Machine": str(getattr(queued_pp, "PPL3Machine", "") or ""),
                    "queued_year": int(self.year),
                    "commissioning_year": commissioning_year,
                    "construction_period_years": construction_period_years,
                    "planned_capacity_mw": _to_float(queued_pp.PPCapacity),
                    "planned_dispatch_basis_mwh_day": dispatch_total,
                }
            )
        return queued_count

    def _materialize_candidate_dispatch_result(
        self,
        *,
        region: RegionAgent,
        existing_pps: list[PowerPlantAgent],
        candidate_specs: list[dict[str, Any]],
        lp_result: Dict[str, Any],
        peak_period: float,
        cycle_period: float,
    ) -> Dict[str, Any]:
        """Convert candidate LP result into concrete plant agents + dispatch vector."""
        x_existing = cast(Sequence[float], lp_result["x_existing"])
        x_candidates = cast(Sequence[float], lp_result["x_candidates"])
        new_pps: list[PowerPlantAgent] = []
        new_x: list[float] = []
        for i, spec in enumerate(candidate_specs):
            peak = float(x_candidates[i * 3 + 0])
            cycle = float(x_candidates[i * 3 + 1])
            base = float(x_candidates[i * 3 + 2])
            if (peak + cycle + base) <= 1e-9:
                continue
            pp = self._construct_new_power_plant_agent(
                unique_id=len(self.power_plants) + len(new_pps),
                region=region,
                tech_code=_safe_int(spec["code"]),
                peak_production=peak,
                cycle_production=cycle,
                base_production=base,
                peak_period=peak_period,
                cycle_period=cycle_period,
            )
            if pp is None:
                continue
            new_pps.append(pp)
            new_x.extend([peak, cycle, base])

        if new_pps:
            self.power_plants.extend(new_pps)

        return {
            "success": True,
            "x": list(x_existing) + new_x,
            "objective_cost": lp_result.get("objective_cost"),
            "new_build_count": len(new_pps),
            "dispatch_pps": existing_pps + new_pps,
            "status": _safe_int(lp_result.get("status")),
            "message": str(lp_result.get("message") or ""),
            "fluctuation_limit_percent": _to_float(lp_result.get("fluctuation_limit_percent")),
            "intermittent_limit_mwh_day": _to_float(lp_result.get("intermittent_limit_mwh_day")),
            "intermittent_dispatch_mwh_day": _to_float(lp_result.get("intermittent_dispatch_mwh_day")),
            "intermittent_cap_binding": _safe_int(lp_result.get("intermittent_cap_binding")),
            "contract_shortfall_total_mwh_day": _to_float(lp_result.get("contract_shortfall_total_mwh_day")),
            "contract_shortfall_penalty_cost_day": _to_float(lp_result.get("contract_shortfall_penalty_cost_day")),
            "contract_shortfall_by_uid": lp_result.get("contract_shortfall_by_uid", {}),
        }

    def _resolve_infeasible_with_new_build(
        self,
        region: RegionAgent,
        existing_pps: list[PowerPlantAgent],
    ) -> Dict[str, Any] | None:
        """One-shot candidate dispatch solve for current regional demand split."""
        if self.enforce_endogenous_build_construction_delay:
            return None
        candidate_specs = self._build_candidate_specs(region)
        if not candidate_specs:
            self._record_infeasibility_diagnostic(
                region=region,
                stage="candidate_expansion_setup",
                pps=existing_pps,
                lp_result={
                    "success": False,
                    "status": 1,
                    "message": "No candidate technology specs available",
                },
            )
            return None

        lp_result = _dispatch_lp_with_candidates(
            existing_pps,
            candidate_specs,
            peak_demand=_to_float(region.Unserved_PeakDemand),
            cycle_demand=_to_float(region.Unserved_CycleDemand),
            base_demand=_to_float(region.Unserved_BaseDemand),
            cycle_period=_to_float(region.Cycle_Period),
            peak_period=_to_float(
                getattr(region, "RPeak_Period", self.Peak_Period)),
            base_period=float(self.Base_Period),
            ramp_rate_peak=float(self.RampRate_Peak),
            ramp_rate_cycle=float(self.RampRate_Cycle),
            fluctuation_limit=float(self.FluctuationLimit),
            emission_limit=region.EmissionLimit if self.emission_constraint else None,
            year=self.year,
            production_constraint_mode="ub",
            top_mode=self.top_mode,
            top_shortfall_penalty_cost=(
                self.top_shortfall_penalty_usd_per_mwh *
                self._fx_rate_idr_per_usd(self.year)
            ),
        )
        if not lp_result["success"]:
            self._record_infeasibility_diagnostic(
                region=region,
                stage="candidate_expansion_lp",
                pps=existing_pps,
                lp_result=lp_result,
            )
            return None

        return self._materialize_candidate_dispatch_result(
            region=region,
            existing_pps=existing_pps,
            candidate_specs=candidate_specs,
            lp_result=lp_result,
            peak_period=_to_float(
                getattr(region, "RPeak_Period", self.Peak_Period)),
            cycle_period=_to_float(region.Cycle_Period),
        )

    def _construct_new_power_plant_agent(
        self,
        *,
        unique_id: int,
        region: RegionAgent,
        tech_code: int,
        peak_production: float,
        cycle_production: float,
        base_production: float,
        peak_period: float,
        cycle_period: float,
        commissioning_year: int | None = None,
        dispatch_active_now: bool = True,
        queued_year: int | None = None,
    ) -> PowerPlantAgent | None:
        """Create a new IPP power plant agent from LP dispatch for one technology."""
        if region.region_code is None:
            return None
        target_year = int(
            commissioning_year) if commissioning_year is not None else int(self.year)

        tech_candidates = [
            t
            for t in self.technologies
            if _safe_int(t.TCode) == tech_code and _safe_int(t.TOwner) == 3
        ]
        if not tech_candidates:
            tech_candidates = [
                t for t in self.technologies if _safe_int(t.TCode) == tech_code
            ]
        if not tech_candidates:
            return None

        tech = max(tech_candidates, key=lambda t: _safe_int(t.Tyear))
        pp = PowerPlantAgent(unique_id, self)
        _apply_pp_nl_mappings(
            pp,
            {
                "region_code": region.region_code,
                "tech_code": tech_code,
                "owner_code": 1,
                "owner_name": "IPP",
                "technology": getattr(tech, "TTypeName", f"Tech {tech_code}"),
                "PPYear": target_year,
                "PPCapacity": 0.0,
            },
        )
        pp.PPRegion = region.region_code
        pp.PPCode = tech_code
        pp.PPOwner = 1
        pp.PPYear = target_year
        pp.PPActive = 1
        pp.PPInterestPayment = []

        _apply_tech_to_pp(pp, tech)
        _apply_sensitivity_controls(pp, self)
        _apply_tech_escalation(pp, tech, self)
        pp.PPLifetime = self.IPP_LifeTime
        pp.nl["PPLifetime"] = pp.PPLifetime

        cf_fraction = max(_to_float(pp.PPCF) / 100.0, 1e-6)
        peak_hours = max(peak_period, 1e-6)
        cycle_hours = max(cycle_period, 1e-6)
        base_hours = max(float(self.Base_Period), 1e-6)
        pp.PPCapacity = (
            (peak_production / (cf_fraction * peak_hours))
            + (cycle_production / (cf_fraction * cycle_hours))
            + (base_production / (cf_fraction * base_hours))
        )
        pp.nl["PPCapacity"] = pp.PPCapacity

        _update_fuel_cost(pp, self)
        _apply_revenue_requirement_costs(pp, self)
        _compute_pp_derived(pp, self)

        pp.PPPeak_Production = peak_production if dispatch_active_now else 0.0
        pp.PPCycle_Production = cycle_production if dispatch_active_now else 0.0
        pp.PPBase_Production = base_production if dispatch_active_now else 0.0
        pp.nl["PPPeak-Production"] = pp.PPPeak_Production
        pp.nl["PPCycle-Production"] = pp.PPCycle_Production
        pp.nl["PPBase-Production"] = pp.PPBase_Production
        pp.nl["PPInterestPayment"] = pp.PPInterestPayment
        pp.nl["PPActive"] = pp.PPActive
        pp.PPEndogenousBuildFlag = 1
        pp.PPEndogenousBuildQueuedYear = (
            int(queued_year) if queued_year is not None else (
                int(self.year) if not dispatch_active_now else 0)
        )
        pp.PPEndogenousBuildCommissioningYear = int(target_year)
        pp.nl["PPEndogenousBuildFlag"] = pp.PPEndogenousBuildFlag
        pp.nl["PPEndogenousBuildQueuedYear"] = pp.PPEndogenousBuildQueuedYear
        pp.nl["PPEndogenousBuildCommissioningYear"] = pp.PPEndogenousBuildCommissioningYear

        return pp

    def _compute_emissions(self) -> None:
        """Compute regional operational and construction emissions."""
        self.total_ops_emission_kg = 0.0
        self.total_construction_emission_kg = 0.0
        self._emission_parity_rows = [
            row for row in self._emission_parity_rows if _safe_int(row.get("year")) != self.year
        ]
        capacity_index: dict[tuple[int, int, int, int], float] = {}
        pp_index: dict[tuple[int, int, int, int], PowerPlantAgent] = {}
        for pp in self.power_plants:
            if (
                pp.PPRegion is None
                or pp.PPCode is None
                or pp.PPOwner is None
                or pp.PPYear is None
            ):
                continue
            key = (pp.PPRegion, pp.PPCode, pp.PPOwner, pp.PPYear)
            capacity_index[key] = capacity_index.get(
                key, 0.0) + _to_float(pp.PPCapacity)
            pp_index.setdefault(key, pp)

        for region in self.regions:
            if region.region_code is None or region.RYear != self.year:
                continue

            ops = 0.0
            con = 0.0

            # Operational emissions parity:
            # - 2010-2016: PPYear == Year-Recorded
            # - 2017+: PPYear in [2016, Year-Recorded], with PPActive filter when emission constraint is ON
            pps_ops = _pps_for_cost(
                self.power_plants,
                region_code=region.region_code,
                year=self.year,
                emission_constraint=self.emission_constraint,
                model=self,
            )
            for pp in pps_ops:
                daily_mwh = (
                    _to_float(pp.PPPeak_Production)
                    + _to_float(pp.PPCycle_Production)
                    + _to_float(pp.PPBase_Production)
                )
                ops += daily_mwh * _to_float(pp.PPGHGOps) * 365.0

            # Legacy baseline (used only for audit visibility).
            legacy_ops = 0.0
            for pp in self.power_plants:
                if pp.PPRegion != region.region_code:
                    continue
                if pp.PPActive != 1 or (pp.PPYear or 0) > self.year:
                    continue
                daily_mwh = (
                    _to_float(pp.PPPeak_Production)
                    + _to_float(pp.PPCycle_Production)
                    + _to_float(pp.PPBase_Production)
                )
                legacy_ops += daily_mwh * _to_float(pp.PPGHGOps) * 365.0

            # Construction emissions (distributed across construction period)
            if self.enable_construction_environmental_outputs:
                for key, pp in pp_index.items():
                    region_code, code, owner, year = key
                    if region_code != region.region_code:
                        continue
                    if year <= 2010:
                        continue
                    construction_period = int(
                        _to_float(pp.PPConstruction_Period))
                    if construction_period <= 0:
                        continue
                    start_year = year - construction_period
                    if not (start_year <= self.year < year):
                        continue
                    capacity = capacity_index.get(key, 0.0)
                    prev_capacity = capacity_index.get(
                        (region_code, code, owner, year - 1), 0.0)
                    capacity_growth = capacity - prev_capacity
                    if capacity_growth <= 0:
                        continue
                    profile = (
                        self.ConstructionCostProfile[code - 1]
                        if 1 <= code <= len(self.ConstructionCostProfile)
                        else [100]
                    )
                    index = self.year - start_year
                    if index < 0 or index >= len(profile):
                        continue
                    share = profile[index] / 100.0
                    con += share * capacity_growth * _to_float(pp.PPGHGCon)

            region.RGHGOps = ops
            region.RGHGCon = con
            region.nl["RGHGOps"] = ops
            region.nl["RGHGCon"] = con
            self.total_ops_emission_kg += ops
            self.total_construction_emission_kg += con
            self._emission_parity_rows.append(
                {
                    "year": self.year,
                    "region_code": region.region_code,
                    "ops_filter_mode": (
                        "2010_2016_ppyear_exact"
                        if self.year <= 2016
                        else (
                            "2017_plus_active_filtered"
                            if self.emission_constraint
                            else "2017_plus_all_2016_to_year"
                        )
                    ),
                    "selected_pp_count": len(pps_ops),
                    "selected_active_pp_count": sum(1 for pp in pps_ops if _safe_int(pp.PPActive) == 1),
                    "ops_emission_kg": ops,
                    "legacy_active_ops_kg": legacy_ops,
                    "ops_delta_from_legacy_kg": ops - legacy_ops,
                    "construction_emission_kg": con,
                }
            )

        # Keep total-system emissions equivalent to operational emissions only.
        self.total_system_emission_kg = self.total_ops_emission_kg

    def _pp_fuel_group(self, pp: PowerPlantAgent) -> str:
        code = _safe_int(pp.PPCode)
        if code == 1:
            return "coal"
        if code in (2, 3, 12):
            return "gas"
        if code == 11:
            return "diesel"
        return "other"

    def _pp_carbon_trade_category(self, pp: PowerPlantAgent) -> int:
        raw = _safe_int(getattr(pp, "PPCarbonTradeCategory", 0))
        if raw > 0:
            return raw

        code = _safe_int(pp.PPCode)
        capacity = _to_float(getattr(pp, "PPCapacity", 0.0))
        if code == 1:
            name = str(getattr(pp, "PPTechnologyName", "") or "").lower()
            if "mine" in name and capacity >= 100.0:
                return 4
            if capacity >= 400.0:
                return 3
            if capacity >= 100.0:
                return 2
            return 1
        if code == 2:
            return 5
        if code == 3:
            return 6
        if code == 12:
            return 7
        if code == 11:
            return 8
        # No fallback to category 9.
        # Category 9 should only be used when explicitly provided in source data.
        return 0

    def _machine_carbon_trade_category(self, pp: PowerPlantAgent, tech: TechnologyAgent | None) -> int:
        if tech is not None:
            raw = _safe_int(getattr(tech, "TCarbonTradeCategory", 0))
            if raw > 0:
                return raw
        return self._pp_carbon_trade_category(pp)

    def _pp_carbon_entity_key(self, pp: PowerPlantAgent) -> tuple[int, str, str]:
        region = _safe_int(pp.PPRegion)
        plant_name = _normalize_token(pp.PPPowerPlantName)
        machine_name = _normalize_token(pp.PPL3Machine)
        if machine_name:
            owner_token = _normalize_token(
                pp.PPOwnerName) or f"owner-{_safe_int(pp.PPOwner)}"
            return (region, owner_token or "owner-unknown", machine_name)
        fallback = f"code-{_safe_int(pp.PPCode)}"
        owner_token = _normalize_token(
            pp.PPOwnerName) or f"owner-{_safe_int(pp.PPOwner)}"
        return (region, fallback, plant_name or owner_token)

    def _machine_entity_key(
        self,
        *,
        region_code: int,
        power_plant_name: str,
        machine_name: str,
        owner_name: str,
    ) -> tuple[int, str, str]:
        plant = _normalize_token(power_plant_name) or _normalize_token(
            owner_name) or "plant-unknown"
        machine = _normalize_token(machine_name) or f"{plant}#aggregate"
        return (int(region_code), plant, machine)

    def _machine_outage_identity_key(
        self,
        *,
        region_code: int,
        tech_code: int,
        owner_code: int,
        power_plant_name: str,
        machine_name: str,
    ) -> tuple[int, str, str, int, int]:
        plant_raw = str(power_plant_name or "").strip()
        machine_raw = str(machine_name or "").strip()
        if not _normalize_token(plant_raw):
            plant = f"code-{int(tech_code)}"
        else:
            plant = plant_raw
        if not _normalize_token(machine_raw):
            machine = f"{plant}#owner-{int(owner_code)}"
        else:
            machine = machine_raw
        return (int(region_code), plant, machine, int(tech_code), int(owner_code))

    def _load_machine_outage_seed_override(self) -> None:
        """Load optional machine outage seed/EAF override table from CSV."""
        self.machine_outage_seed_override = {}
        if not self.machine_outage_seed_override_csv:
            return
        path = Path(self.machine_outage_seed_override_csv)
        if not path.is_absolute():
            path = self.config.data_dir / path
        if not path.exists():
            return
        try:
            import pandas as pd  # type: ignore[import]
        except Exception:
            return
        try:
            df = pd.read_csv(path)
        except Exception:
            return
        required = {"PPRegion", "PPCode", "PPOwner",
                    "PPPowerPlantName", "PPL3Machine"}
        if not required.issubset(set(df.columns)):
            return
        bucket_stats: dict[tuple[int, int, int], dict[str, float]] = {}
        for row in df.to_dict(orient="records"):
            region_code = _safe_int(row.get("PPRegion"))
            tech_code = _safe_int(row.get("PPCode"))
            owner_code = _safe_int(row.get("PPOwner"))
            if region_code <= 0 or tech_code <= 0:
                continue
            bucket_key = (region_code, tech_code, owner_code)
            bucket = bucket_stats.setdefault(
                bucket_key, {"eaf_sum": 0.0, "eaf_count": 0.0})
            row_eaf = _to_float(row.get("eaf_base"))
            if row_eaf > 0.0:
                bucket["eaf_sum"] += row_eaf
                bucket["eaf_count"] += 1.0
            key = self._machine_outage_identity_key(
                region_code=region_code,
                tech_code=tech_code,
                owner_code=owner_code,
                power_plant_name=str(row.get("PPPowerPlantName") or ""),
                machine_name=str(row.get("PPL3Machine") or ""),
            )
            self.machine_outage_seed_override[key] = {
                "eaf_base": _to_float(row.get("eaf_base")),
                "outage_seed_base": _to_float(row.get("outage_seed_base")),
            }
        for (region_code, tech_code, owner_code), stats in bucket_stats.items():
            fallback_key = self._machine_outage_identity_key(
                region_code=region_code,
                tech_code=tech_code,
                owner_code=owner_code,
                power_plant_name="",
                machine_name="",
            )
            if fallback_key in self.machine_outage_seed_override:
                continue
            avg_eaf = (
                stats["eaf_sum"] / stats["eaf_count"]
                if stats["eaf_count"] > 0.0
                else 1.0
            )
            fallback_seed = _machine_seed_base_from_identity(
                region_code=region_code,
                power_plant_name=f"code-{tech_code}",
                machine_name=f"code-{tech_code}#owner-{owner_code}",
                tech_code=tech_code,
                owner_code=owner_code,
            )
            self.machine_outage_seed_override[fallback_key] = {
                "eaf_base": avg_eaf,
                "outage_seed_base": float(fallback_seed),
            }

    def _load_availability_schedule_lookup(self) -> None:
        """Load optional pre-built yearly availability variance schedule for current run seed."""
        self.availability_schedule_lookup = {}
        if not self.use_prebuilt_availability_schedule or not self.availability_schedule_csv:
            return
        path = Path(self.availability_schedule_csv)
        if not path.is_absolute():
            path = self.config.data_dir / path
        if not path.exists():
            return
        try:
            import pandas as pd  # type: ignore[import]
        except Exception:
            return
        required_cols = [
            "seed",
            "year",
            "PPRegion",
            "PPCode",
            "PPOwner",
            "PPPowerPlantName",
            "PPL3Machine",
            "availability_variance_factor",
            "forced_outage_flag",
        ]
        try:
            chunk_iter = pd.read_csv(
                path, usecols=required_cols, chunksize=250_000)
        except Exception:
            return
        target_seed = int(self.rng_seed)
        for chunk in chunk_iter:
            if chunk.empty:
                continue
            for row in chunk.to_dict(orient="records"):
                if _safe_int(row.get("seed")) != target_seed:
                    continue
                year = _safe_int(row.get("year"))
                region_code = _safe_int(row.get("PPRegion"))
                tech_code = _safe_int(row.get("PPCode"))
                owner_code = _safe_int(row.get("PPOwner"))
                if year <= 0 or region_code <= 0 or tech_code <= 0:
                    continue
                identity = self._machine_outage_identity_key(
                    region_code=region_code,
                    tech_code=tech_code,
                    owner_code=owner_code,
                    power_plant_name=str(row.get("PPPowerPlantName") or ""),
                    machine_name=str(row.get("PPL3Machine") or ""),
                )
                sched_key = (year, *identity)
                var_factor = _clamp_float(
                    _to_float(row.get("availability_variance_factor")), 0.5, 1.5)
                forced_flag = 1 if _safe_int(
                    row.get("forced_outage_flag")) == 1 else 0
                self.availability_schedule_lookup[sched_key] = (
                    var_factor, forced_flag)

    def _build_machine_outage_seed_base_rows(self) -> list[dict[str, Any]]:
        """Build deterministic outage-seed base rows from technology machine records."""
        picked: dict[tuple[int, str, str, int, int], TechnologyAgent] = {}
        for tech in self.technologies:
            region_code = _safe_int(getattr(tech, "TRegion", 0))
            if region_code <= 0:
                continue
            tech_code = _safe_int(getattr(tech, "TCode", 0))
            owner_code = _safe_int(getattr(tech, "TOwner", 0))
            identity_key = self._machine_outage_identity_key(
                region_code=region_code,
                tech_code=tech_code,
                owner_code=owner_code,
                power_plant_name=str(
                    getattr(tech, "TPowerPlantName", "") or ""),
                machine_name=str(getattr(tech, "TL3Machine", "") or ""),
            )
            _, plant_name, machine_name, _, _ = identity_key
            key = (region_code, plant_name, machine_name, tech_code, owner_code)
            prior = picked.get(key)
            if prior is None:
                picked[key] = tech
                continue
            if _safe_int(getattr(tech, "Tyear", 0)) >= _safe_int(getattr(prior, "Tyear", 0)):
                picked[key] = tech

        rows: list[dict[str, Any]] = []
        for (region_code, plant_name, machine_name, tech_code, owner_code), tech in sorted(
            picked.items(),
            key=lambda kv: kv[0],
        ):
            capacity_mw = max(0.0, _to_float(getattr(tech, "TCapacity", 0.0)))
            cf_percent = _clamp_float(
                _to_float(getattr(tech, "TCF", 0.0)), 0.0, 100.0)
            cf_fraction = _clamp_float(cf_percent / 100.0, 0.0, 1.0)
            netto_mwh_2026 = max(0.0, _to_float(
                getattr(tech, "TNettoProduction2026_MWh", 0.0)))
            eaf_fallback_reason = ""
            net_cf_2026 = 0.0
            eaf_raw_before_clip = 1.0
            eaf_base = 1.0
            if capacity_mw <= 0.0:
                eaf_fallback_reason = "missing_capacity"
            elif cf_fraction <= 1e-9:
                eaf_fallback_reason = "missing_or_zero_cf"
            elif netto_mwh_2026 <= 0.0:
                eaf_fallback_reason = "missing_or_zero_netto_2026"
            else:
                net_cf_2026 = netto_mwh_2026 / max(capacity_mw * 8760.0, 1e-9)
                eaf_raw_before_clip = net_cf_2026 / max(cf_fraction, 1e-9)
                if math.isfinite(eaf_raw_before_clip):
                    eaf_base = _clamp_float(
                        eaf_raw_before_clip, self.machine_eaf_min, self.machine_eaf_max)
                else:
                    eaf_raw_before_clip = 1.0
                    eaf_base = 1.0
                    eaf_fallback_reason = "invalid_eaf_raw"
            outage_seed_base = _machine_seed_base_from_identity(
                region_code=region_code,
                power_plant_name=plant_name,
                machine_name=machine_name,
                tech_code=tech_code,
                owner_code=owner_code,
            )
            rows.append(
                {
                    "PPRegion": region_code,
                    "PPCode": tech_code,
                    "PPOwner": owner_code,
                    "PPPowerPlantName": plant_name,
                    "PPL3Machine": machine_name,
                    "source_Tyear": _safe_int(getattr(tech, "Tyear", 0)),
                    "PPNettoProduction2026_MWh": netto_mwh_2026,
                    "PPCapacity_mw": capacity_mw,
                    "PPCF_percent": cf_percent,
                    "cf_fraction_reference": cf_fraction,
                    "net_cf_2026": net_cf_2026,
                    "eaf_raw_before_clip": eaf_raw_before_clip,
                    "eaf_base": eaf_base,
                    "outage_seed_base": outage_seed_base,
                    "eaf_fallback_reason": eaf_fallback_reason,
                    "eaf_formula": (
                        "eaf_base = clamp((netto_mwh_2026/(capacity_mw*8760))/cf_fraction, "
                        "machine_eaf_min, machine_eaf_max)"
                    ),
                }
            )
        return rows

    def build_availability_schedule_rows(
        self,
        *,
        seed: int,
        years: Sequence[int] | None = None,
    ) -> list[dict[str, Any]]:
        """Build precomputed machine-year availability variance schedule rows."""
        base_row_map: dict[tuple[int, str, str, int, int], dict[str, Any]] = {}

        for row in self._build_machine_outage_seed_base_rows():
            region_code = _safe_int(row.get("PPRegion"))
            tech_code = _safe_int(row.get("PPCode"))
            owner_code = _safe_int(row.get("PPOwner"))
            plant_name = str(row.get("PPPowerPlantName") or "")
            machine_name = str(row.get("PPL3Machine") or "")
            key = (region_code, plant_name, machine_name, tech_code, owner_code)
            base_row_map[key] = {
                "PPRegion": region_code,
                "PPCode": tech_code,
                "PPOwner": owner_code,
                "PPPowerPlantName": plant_name,
                "PPL3Machine": machine_name,
                "eaf_base": _to_float(row.get("eaf_base")),
                "outage_seed_base": _to_float(row.get("outage_seed_base")),
            }

        # Ensure every dispatch identity has a schedule row (even if not present in machine mapping).
        for pp in self.power_plants:
            region_code = _safe_int(getattr(pp, "PPRegion", 0))
            tech_code = _safe_int(getattr(pp, "PPCode", 0))
            owner_code = _safe_int(getattr(pp, "PPOwner", 0))
            if region_code <= 0 or tech_code <= 0:
                continue
            plant_name = str(getattr(pp, "PPPowerPlantName", "") or "").strip()
            machine_name = str(getattr(pp, "PPL3Machine", "") or "").strip()
            if not _normalize_token(plant_name):
                plant_name = f"code-{tech_code}"
            if not _normalize_token(machine_name):
                machine_name = f"{plant_name}#owner-{owner_code}"
            key = (region_code, plant_name, machine_name, tech_code, owner_code)
            if key in base_row_map:
                continue
            seed_base = _machine_seed_base_from_identity(
                region_code=region_code,
                power_plant_name=plant_name,
                machine_name=machine_name,
                tech_code=tech_code,
                owner_code=owner_code,
            )
            base_row_map[key] = {
                "PPRegion": region_code,
                "PPCode": tech_code,
                "PPOwner": owner_code,
                "PPPowerPlantName": plant_name,
                "PPL3Machine": machine_name,
                "eaf_base": 1.0,
                "outage_seed_base": float(seed_base),
            }

        # Override rows win when provided.
        for (region_code, plant_name, machine_name, tech_code, owner_code), vals in self.machine_outage_seed_override.items():
            key = (region_code, plant_name, machine_name, tech_code, owner_code)
            row = base_row_map.setdefault(
                key,
                {
                    "PPRegion": region_code,
                    "PPCode": tech_code,
                    "PPOwner": owner_code,
                    "PPPowerPlantName": plant_name,
                    "PPL3Machine": machine_name,
                    "eaf_base": 1.0,
                    "outage_seed_base": 0.0,
                },
            )
            override_eaf = _to_float(vals.get("eaf_base"))
            if override_eaf > 0.0:
                row["eaf_base"] = override_eaf
            override_seed = _to_float(vals.get("outage_seed_base"))
            if override_seed > 0.0:
                row["outage_seed_base"] = override_seed

        base_rows = list(base_row_map.values())
        year_list = list(years) if years is not None else list(
            range(self.start_year, self.final_year + 1))
        rows: list[dict[str, Any]] = []
        for base in base_rows:
            region_code = _safe_int(base.get("PPRegion"))
            tech_code = _safe_int(base.get("PPCode"))
            owner_code = _safe_int(base.get("PPOwner"))
            plant_name = str(base.get("PPPowerPlantName") or "")
            machine_name = str(base.get("PPL3Machine") or "")
            eaf_base = _clamp_float(
                _to_float(base.get("eaf_base")), self.machine_eaf_min, self.machine_eaf_max)
            outage_seed_base = _safe_int(base.get("outage_seed_base"))
            if outage_seed_base <= 0:
                outage_seed_base = _machine_seed_base_from_identity(
                    region_code=region_code,
                    power_plant_name=plant_name,
                    machine_name=machine_name,
                    tech_code=tech_code,
                    owner_code=owner_code,
                )
            run_seed_mix = (outage_seed_base ^ (
                int(seed) & 0xFFFFFFFF)) & 0xFFFFFFFF
            sigma = (
                self.availability_variance_ipp_share
                if owner_code == 1
                else self.availability_variance_non_ipp_share
            )
            for year in year_list:
                variance_draw = _outage_unit_draw(
                    run_seed_mix ^ 0x9E3779B9, int(year) + 100003)
                centered = (variance_draw * 2.0) - 1.0
                var_factor = _clamp_float(1.0 + (sigma * centered), 0.5, 1.5)
                forced_draw = _outage_unit_draw(run_seed_mix, int(year))
                forced_flag = 1 if forced_draw < self.forced_outage_rate_default else 0
                rows.append(
                    {
                        "seed": int(seed),
                        "year": int(year),
                        "PPRegion": region_code,
                        "PPCode": tech_code,
                        "PPOwner": owner_code,
                        "PPPowerPlantName": plant_name,
                        "PPL3Machine": machine_name,
                        "eaf_base": eaf_base,
                        "availability_variance_factor": var_factor,
                        "forced_outage_flag": forced_flag,
                    }
                )
        return rows

    def _score_tech(self, tech: TechnologyAgent) -> tuple[int, int, int, int]:
        return (
            _safe_int(getattr(tech, "Tyear", 0)),
            1 if _to_float(getattr(tech, "TEfficiency", 0.0)) > 0 else 0,
            1 if _to_float(getattr(tech, "TCF", 0.0)) > 0 else 0,
            1 if _to_float(getattr(tech, "TCapacity", 0.0)) > 0 else 0,
        )

    def _pp_machine_slices(
        self,
        pp: PowerPlantAgent,
    ) -> list[tuple[tuple[int, str, str], float, TechnologyAgent | None]]:
        """Split a PP aggregate into machine-level slices using technology table."""
        year = pp.PPYear
        candidates, mapping_scope = self.candidate_tech_pool_for_pp(pp)
        candidates_count = len(candidates)
        if not candidates:
            key = self._machine_entity_key(
                region_code=_safe_int(pp.PPRegion),
                power_plant_name=str(
                    getattr(pp, "PPPowerPlantName", "") or ""),
                machine_name=str(getattr(pp, "PPL3Machine", "") or ""),
                owner_name=str(getattr(pp, "PPOwnerName", "") or ""),
            )
            slices = [(key, 1.0, None)]
            self._record_pp_machine_mapping_debug(
                pp=pp,
                mapping_scope="none",
                candidates_count=0,
                slice_rows=slices,
            )
            return slices

        target_year = _safe_int(year)
        if self.freeze_tech_to_base_year and target_year >= self.tech_base_year:
            target_year = self.tech_base_year
        eligible = [
            t for t in candidates
            if _safe_int(getattr(t, "Tyear", 0)) > 0 and _safe_int(getattr(t, "Tyear", 0)) <= target_year
        ]
        if not eligible:
            eligible = candidates

        # Narrow tech pool to this PP identity first; without this, code/owner-only
        # indexing can pull many unrelated machines and explode machine slices.
        if _pp_identity_is_explicit(pp):
            pp_name_token = _normalize_token(
                getattr(pp, "PPPowerPlantName", ""))
            if pp_name_token:
                plant_exact = [
                    t
                    for t in eligible
                    if _normalize_token(getattr(t, "TPowerPlantName", "")) == pp_name_token
                ]
                if plant_exact:
                    eligible = plant_exact
                    mapping_scope = f"{mapping_scope}+plant_exact"
                else:
                    plant_fuzzy = [
                        t
                        for t in eligible
                        if (
                            pp_name_token in _normalize_token(
                                getattr(t, "TPowerPlantName", ""))
                            or _normalize_token(getattr(t, "TPowerPlantName", "")) in pp_name_token
                        )
                    ]
                    if plant_fuzzy:
                        eligible = plant_fuzzy
                        mapping_scope = f"{mapping_scope}+plant_fuzzy"

            pp_machine_token = _normalize_token(getattr(pp, "PPL3Machine", ""))
            if pp_machine_token:
                machine_exact = [
                    t
                    for t in eligible
                    if _normalize_token(getattr(t, "TL3Machine", "")) == pp_machine_token
                ]
                if machine_exact:
                    eligible = machine_exact
                    mapping_scope = f"{mapping_scope}+machine_exact"

        chosen_by_machine: dict[tuple[int, str, str], TechnologyAgent] = {}
        for tech in eligible:
            key = self._machine_entity_key(
                region_code=_safe_int(pp.PPRegion),
                power_plant_name=str(getattr(tech, "TPowerPlantName", "") or getattr(
                    pp, "PPPowerPlantName", "") or ""),
                machine_name=str(getattr(tech, "TL3Machine", "") or ""),
                owner_name=str(getattr(pp, "PPOwnerName", "") or ""),
            )
            prev = chosen_by_machine.get(key)
            if prev is None or self._score_tech(tech) > self._score_tech(prev):
                chosen_by_machine[key] = tech

        if not chosen_by_machine:
            key = self._machine_entity_key(
                region_code=_safe_int(pp.PPRegion),
                power_plant_name=str(
                    getattr(pp, "PPPowerPlantName", "") or ""),
                machine_name=str(getattr(pp, "PPL3Machine", "") or ""),
                owner_name=str(getattr(pp, "PPOwnerName", "") or ""),
            )
            slices = [(key, 1.0, None)]
            self._record_pp_machine_mapping_debug(
                pp=pp,
                mapping_scope=f"{mapping_scope}+no_machine_key",
                candidates_count=candidates_count,
                slice_rows=slices,
            )
            return slices

        cap_by_key = {
            key: max(_to_float(getattr(tech, "TCapacity", 0.0)), 0.0)
            for key, tech in chosen_by_machine.items()
        }
        total_cap = sum(cap_by_key.values())
        n = len(chosen_by_machine)
        slices: list[tuple[tuple[int, str, str],
                           float, TechnologyAgent | None]] = []
        for key, tech in chosen_by_machine.items():
            share = (cap_by_key[key] /
                     total_cap) if total_cap > 0 else (1.0 / float(n))
            slices.append((key, max(share, 0.0), tech))
        self._record_pp_machine_mapping_debug(
            pp=pp,
            mapping_scope=mapping_scope,
            candidates_count=candidates_count,
            slice_rows=slices,
        )
        return slices

    def _mac_price_usd_tco2_for_machine(
        self,
        pp: PowerPlantAgent,
        tech: TechnologyAgent | None,
    ) -> float:
        option_costs = self.mac_cost_usd_tco2_by_option

        def by_token(token: str) -> float | None:
            token_n = _normalize_token(token)
            if not token_n:
                return None
            hits = [
                cost for key, cost in option_costs.items()
                if token_n in key
            ]
            if not hits:
                return None
            return min(hits)

        type_name = _normalize_token(
            getattr(tech, "TTypeName", None) if tech is not None else pp.PPTechnologyName)
        code = _safe_int(pp.PPCode)

        if code == 1:
            return by_token("coal efficiency upgrade") or by_token("ultra-supercritical") or 0.0
        if code == 2:
            return by_token("ccgt") or 0.0
        if code in (3, 12):
            return by_token("ocgt") or by_token("machine gas turbine") or 0.0
        if code in (5, 6):
            return by_token("hydropower") or 0.0
        if code == 7:
            return by_token("onshore wind") or 0.0
        if code == 10:
            return by_token("solar pv") or 0.0
        if code == 4:
            return by_token("geothermal") or 110.0
        if code == 11:
            return by_token("biodiesel") or 30.0
        if code == 9:
            if "cofiring" in type_name:
                return by_token("cofiring") or 30.0
            return by_token("biomass") or 40.0
        return 50.0

    def _machine_carry_allowance_for_phase(
        self,
        machine_key: tuple[int, str, str],
        current_phase: int,
    ) -> float:
        stored_phase = self._machine_allowance_phase_by_key.get(machine_key)
        if stored_phase is None:
            self._machine_allowance_phase_by_key[machine_key] = current_phase
        elif stored_phase != current_phase:
            # Carry-over is not allowed across policy phases.
            self._machine_allowance_balance_tco2[machine_key] = 0.0
            self._machine_allowance_phase_by_key[machine_key] = current_phase
            self._machine_allowance_vintage_tco2_by_key[machine_key] = {}
            return 0.0

        vintages = self._machine_allowance_vintage_tco2_by_key.setdefault(
            machine_key, {})
        if not vintages:
            carry_seed = max(0.0, _to_float(
                self._machine_allowance_balance_tco2.get(machine_key, 0.0)))
            if carry_seed > 0.0:
                vintages[int(self.year)] = carry_seed
        self._expire_machine_allowance_vintages(
            machine_key, vintages, int(self.year))
        carry = max(0.0, sum(max(0.0, _to_float(v))
                    for v in vintages.values()))
        self._machine_allowance_balance_tco2[machine_key] = carry
        return carry

    def _expire_machine_allowance_vintages(
        self,
        machine_key: tuple[int, str, str],
        vintages: dict[int, float],
        current_year: int,
    ) -> None:
        if not self.enable_allowance_vintage_expiry or not vintages:
            return
        expiry = max(1, int(self.allowance_vintage_expiry_years))
        expired = 0.0
        for vintage in list(vintages.keys()):
            if current_year - int(vintage) <= expiry:
                continue
            expired += max(0.0, _to_float(vintages.pop(vintage, 0.0)))
        if expired > 0.0:
            self._allowance_expired_tco2_by_year[current_year] = (
                _to_float(self._allowance_expired_tco2_by_year.get(
                    current_year, 0.0))
                + expired
            )
        if not vintages:
            self._machine_allowance_vintage_tco2_by_key[machine_key] = {}

    def _set_machine_allowance_closing_balance(
        self,
        *,
        machine_key: tuple[int, str, str],
        current_phase: int,
        year: int,
        account: AllowanceAccount,
    ) -> None:
        if self._machine_allowance_phase_by_key.get(machine_key) != current_phase:
            self._machine_allowance_phase_by_key[machine_key] = current_phase
            self._machine_allowance_vintage_tco2_by_key[machine_key] = {}
        vintages = dict(
            self._machine_allowance_vintage_tco2_by_key.get(machine_key, {}))
        self._expire_machine_allowance_vintages(machine_key, vintages, year)
        if not vintages:
            carry_in = max(0.0, _to_float(account.carry_in_tco2))
            if carry_in > 0.0:
                vintages[int(year)] = carry_in

        add_qty = max(0.0, _to_float(account.allocated_free_tco2) +
                      _to_float(account.bought_tco2))
        if add_qty > 0.0:
            vintages[int(year)] = max(0.0, _to_float(
                vintages.get(int(year), 0.0))) + add_qty

        remove_qty = max(0.0, _to_float(account.sold_tco2) +
                         _to_float(account.surrendered_tco2))
        if remove_qty > 0.0:
            for vintage in sorted(vintages.keys()):
                if remove_qty <= 1e-12:
                    break
                available = max(0.0, _to_float(vintages.get(vintage, 0.0)))
                if available <= 0.0:
                    continue
                take = min(remove_qty, available)
                remain = available - take
                if remain <= 1e-12:
                    vintages.pop(vintage, None)
                else:
                    vintages[vintage] = remain
                remove_qty -= take

        closing_target = max(0.0, _to_float(account.closing_tco2))
        current_total = sum(max(0.0, _to_float(v)) for v in vintages.values())
        if current_total > closing_target + 1e-9:
            extra = current_total - closing_target
            for vintage in sorted(vintages.keys()):
                if extra <= 1e-12:
                    break
                available = max(0.0, _to_float(vintages.get(vintage, 0.0)))
                take = min(extra, available)
                remain = available - take
                if remain <= 1e-12:
                    vintages.pop(vintage, None)
                else:
                    vintages[vintage] = remain
                extra -= take
        elif closing_target > current_total + 1e-9:
            vintages[int(year)] = max(0.0, _to_float(vintages.get(int(year), 0.0))) + (
                closing_target - current_total
            )

        self._machine_allowance_vintage_tco2_by_key[machine_key] = {
            int(v): max(0.0, _to_float(q))
            for v, q in vintages.items()
            if max(0.0, _to_float(q)) > 1e-12
        }
        self._machine_allowance_balance_tco2[machine_key] = closing_target
        self._machine_allowance_phase_by_key[machine_key] = current_phase

    def _national_maximum_allowance_mtco2(self, year: int) -> float:
        """Top-down annual maximum allowance (MtCO2), anchored to ARED cap path."""
        return _series_value_for_year_bidirectional(
            _NATIONAL_ARED_CAP_EMISSION_MTCO2,
            int(year),
            clamp_non_negative=True,
        )

    def _withdraw_machine_allowance_vintage(
        self,
        *,
        machine_key: tuple[int, str, str],
        current_phase: int,
        year: int,
        quantity_tco2: float,
    ) -> float:
        """Withdraw allowance from a machine account (oldest vintages first)."""
        target = max(0.0, _to_float(quantity_tco2))
        if target <= 0.0:
            return 0.0

        self._machine_carry_allowance_for_phase(machine_key, current_phase)
        vintages = dict(
            self._machine_allowance_vintage_tco2_by_key.get(machine_key, {}))
        self._expire_machine_allowance_vintages(
            machine_key, vintages, int(year))
        if not vintages:
            self._machine_allowance_balance_tco2[machine_key] = 0.0
            return 0.0

        removed = 0.0
        remaining = target
        for vintage in sorted(vintages.keys()):
            if remaining <= 1e-12:
                break
            available = max(0.0, _to_float(vintages.get(vintage, 0.0)))
            if available <= 0.0:
                continue
            take = min(remaining, available)
            remain = available - take
            if remain <= 1e-12:
                vintages.pop(vintage, None)
            else:
                vintages[vintage] = remain
            removed += take
            remaining -= take

        cleaned = {
            int(v): max(0.0, _to_float(q))
            for v, q in vintages.items()
            if max(0.0, _to_float(q)) > 1e-12
        }
        self._machine_allowance_vintage_tco2_by_key[machine_key] = cleaned
        self._machine_allowance_balance_tco2[machine_key] = sum(
            cleaned.values())
        self._machine_allowance_phase_by_key[machine_key] = current_phase
        return removed

    def _withdraw_allowance_proportionally_to_reserve(
        self,
        *,
        region_code: int,
        machine_keys: list[tuple[int, str, str]],
        current_phase: int,
        year: int,
        target_withdraw_tco2: float,
    ) -> float:
        """Move proportional allowance shares from machine banks to government reserve."""
        target = max(0.0, _to_float(target_withdraw_tco2))
        if target <= 0.0 or not machine_keys:
            return 0.0

        balances: dict[tuple[int, str, str], float] = {}
        total_bank = 0.0
        for key in machine_keys:
            carry = max(0.0, self._machine_carry_allowance_for_phase(
                key, current_phase))
            if carry <= 0.0:
                continue
            balances[key] = carry
            total_bank += carry
        if total_bank <= 1e-12:
            return 0.0

        withdraw_qty = min(target, total_bank)
        removed_total = 0.0
        for key, balance in balances.items():
            proportional_take = withdraw_qty * (balance / total_bank)
            removed_total += self._withdraw_machine_allowance_vintage(
                machine_key=key,
                current_phase=current_phase,
                year=year,
                quantity_tco2=proportional_take,
            )

        residual = withdraw_qty - removed_total
        if residual > 1e-9:
            for key, _balance in sorted(balances.items(), key=lambda item: item[1], reverse=True):
                if residual <= 1e-9:
                    break
                taken = self._withdraw_machine_allowance_vintage(
                    machine_key=key,
                    current_phase=current_phase,
                    year=year,
                    quantity_tco2=residual,
                )
                removed_total += taken
                residual -= taken

        moved = self._carbon_market_engine.add_government_reserve(
            region_code, removed_total)
        return moved

    def _pp_type_token(self, pp: PowerPlantAgent, tech: TechnologyAgent | None) -> str:
        type_name = str(getattr(tech, "TTypeName", "")
                        or getattr(pp, "PPTechnologyName", "") or "")
        token = _normalize_token(type_name).replace(" ", "").replace("-", "")
        if token:
            return token
        code = _safe_int(getattr(pp, "PPCode", 0))
        code_map = {
            1: "pltu",
            2: "pltgu",
            3: "pltg",
            11: "pltd",
            12: "pltmg",
        }
        return code_map.get(code, "")

    def _mac_options_for_type(self, type_token: str) -> list[MacOption]:
        token = _normalize_token(type_token).replace(" ", "").replace("-", "")
        if not token:
            return []
        out: list[MacOption] = []
        for key, options in self.mac_options_by_type.items():
            key_token = _normalize_token(key).replace(" ", "").replace("-", "")
            if not key_token:
                continue
            if token == key_token or token.startswith(key_token) or key_token.startswith(token):
                out.extend(options)
                continue
            # Practical aliases for Indonesia labels in data files.
            if key_token == "pltg" and token in {"pltmg", "pltgu"}:
                out.extend(options)
                continue
            if key_token == "pltu" and token in {"coal", "steam"}:
                out.extend(options)
                continue
        return out

    def _plan_national_mac_allocation(
        self,
        *,
        year: int,
        machine_preview_rows: Sequence[dict[str, Any]],
    ) -> tuple[dict[tuple[int, str, str], float], dict[tuple[int, str, str], float]]:
        """Allocate MAC abatement nationally, cheapest option first."""
        planned_by_machine: dict[tuple[int, str, str], float] = {}
        generation_by_machine: dict[tuple[int, str, str], float] = {}
        if not machine_preview_rows:
            return planned_by_machine, generation_by_machine

        # Remaining national caps are annual and shared by all applicable plants.
        cap_remaining: dict[str, float] = {}
        for options in self.mac_options_by_type.values():
            for opt in options:
                key = opt.option_name
                cap_remaining[key] = max(
                    cap_remaining.get(key, 0.0),
                    max(0.0, float(opt.national_cap_tco2_per_year)),
                )

        # Build candidates grouped by option, then allocate option-by-option by cost.
        option_candidates: dict[str, list[dict[str, Any]]] = {}
        option_cost: dict[str, float] = {}
        for row in machine_preview_rows:
            machine_key = cast(tuple[int, str, str], row["machine_key"])
            verified = max(0.0, _to_float(row.get("verified_tco2", 0.0)))
            deficit = max(0.0, _to_float(row.get("deficit_tco2", 0.0)))
            gen = max(0.0, _to_float(row.get("generation_mwh", 0.0)))
            if deficit <= 0.0 or verified <= 0.0:
                generation_by_machine[machine_key] = gen
                continue
            generation_by_machine[machine_key] = generation_by_machine.get(
                machine_key, 0.0) + gen
            options = cast(list[MacOption], row.get("options", []))
            for opt in options:
                option_cost[opt.option_name] = float(opt.cost_usd_per_tco2)
                max_by_share = verified * \
                    _clamp_float(opt.max_share_of_baseline, 0.0, 1.0)
                if max_by_share <= 0.0:
                    continue
                option_candidates.setdefault(opt.option_name, []).append(
                    {
                        "machine_key": machine_key,
                        "deficit_tco2": deficit,
                        "max_by_share_tco2": max_by_share,
                    }
                )

        for option_name, _ in sorted(option_cost.items(), key=lambda kv: kv[1]):
            remaining_cap = max(0.0, cap_remaining.get(option_name, 0.0))
            if remaining_cap <= 0.0:
                continue
            candidates = option_candidates.get(option_name, [])
            # Deterministic priority: larger deficit first.
            candidates_sorted = sorted(
                candidates,
                key=lambda c: (-_to_float(c.get("deficit_tco2")),
                               str(c.get("machine_key"))),
            )
            for candidate in candidates_sorted:
                if remaining_cap <= 1e-12:
                    break
                machine_key = cast(
                    tuple[int, str, str], candidate["machine_key"])
                deficit_remaining = max(
                    0.0,
                    _to_float(candidate.get("deficit_tco2"))
                    - planned_by_machine.get(machine_key, 0.0),
                )
                max_by_share = max(0.0, _to_float(
                    candidate.get("max_by_share_tco2")))
                alloc = min(deficit_remaining, max_by_share, remaining_cap)
                if alloc <= 0.0:
                    continue
                planned_by_machine[machine_key] = planned_by_machine.get(
                    machine_key, 0.0) + alloc
                remaining_cap -= alloc
            cap_remaining[option_name] = remaining_cap

        return planned_by_machine, generation_by_machine

    def _entity_prev3y_weighted_stats(
        self,
        entity_key: tuple[int, str, str],
    ) -> tuple[float, float]:
        by_year = self._pp_carbon_history.get(entity_key, {})
        rows: list[tuple[float, float]] = []
        for year_offset in (1, 2, 3):
            y = self.year - year_offset
            rec = by_year.get(y)
            if rec is None:
                continue
            emissions_tco2, generation_mwh = rec
            rows.append((max(0.0, emissions_tco2), max(0.0, generation_mwh)))
        if not rows:
            return 0.0, 0.0

        total_generation = sum(g for _, g in rows)
        total_emissions = sum(e for e, _ in rows)
        if total_generation > 0:
            avg_intensity = total_emissions / total_generation
            avg_total_emissions = sum(
                (g / total_generation) * e for e, g in rows)
        else:
            avg_intensity = 0.0
            avg_total_emissions = total_emissions / float(len(rows))
        return avg_total_emissions, avg_intensity

    def _pp_prev3y_weighted_stats(
        self,
        pp: PowerPlantAgent,
    ) -> tuple[float, float]:
        """Return output-weighted avg total emissions and intensity from t-1..t-3."""
        return self._entity_prev3y_weighted_stats(self._pp_carbon_entity_key(pp))

    def _cap_intensity_tco2_per_mwh(self, pp: PowerPlantAgent, category: int) -> float:
        base = _to_float(
            self.cap_intensity_by_category_tco2_mwh.get(category, 0.0))
        if base > 0:
            return base

        # Category 9 in the benchmark file is "depends on type x 1.2".
        if category == 9:
            inferred_category = self._pp_carbon_trade_category(pp)
            if inferred_category == 9:
                code = _safe_int(pp.PPCode)
                if code == 1:
                    inferred_category = 1
                elif code == 2:
                    inferred_category = 5
                elif code == 3:
                    inferred_category = 6
                elif code == 12:
                    inferred_category = 7
                elif code == 11:
                    inferred_category = 8
            anchor = _to_float(
                self.cap_intensity_by_category_tco2_mwh.get(inferred_category, 0.0))
            if anchor > 0:
                return anchor * 1.2

        return _to_float(pp.PPGHGOps) / 1000.0

    def _expected_carbon_price(self, region_code: int) -> float:
        if not self.carbon_policy_active:
            return 0.0
        return _to_float(
            self._last_carbon_price_by_region.get(
                int(region_code),
                self._carbon_market_engine.config.price_floor,
            )
        )

    def _behavioral_initial_weights(self) -> dict[str, float]:
        n_rules = max(len(_BEHAVIORAL_RULES), 1)
        weight = 1.0 / float(n_rules)
        return {rule: weight for rule in _BEHAVIORAL_RULES}

    def _normalize_behavioral_weights(self, weights: dict[str, float]) -> dict[str, float]:
        total = sum(max(0.0, _to_float(v)) for v in weights.values())
        if total <= 0.0:
            return self._behavioral_initial_weights()
        normalized = {
            rule: max(0.0, _to_float(weights.get(rule, 0.0))) / total
            for rule in _BEHAVIORAL_RULES
        }
        residual = 1.0 - sum(normalized.values())
        if abs(residual) > 1e-9:
            normalized[_BEHAVIORAL_RULES[0]
                       ] = normalized[_BEHAVIORAL_RULES[0]] + residual
        return normalized

    def _behavioral_expected_price_update(
        self,
        *,
        region_code: int,
        year: int,
        annual_vwap: float,
        prev_expected: float,
        annual_scarcity: float,
    ) -> tuple[float, dict[str, float], dict[str, float], str]:
        floor = _to_float(self.config.price_floor)
        ceiling = _to_float(self.config.price_ceiling)
        weights = self._normalize_behavioral_weights(
            dict(self._behavioral_rule_weights_by_region.get(
                region_code, self._behavioral_initial_weights()))
        )
        archive = self._behavioral_forecast_archive.setdefault(region_code, {})
        history = self._carbon_price_history_usd_by_region.setdefault(
            region_code, [])
        observed_price = _clamp_float(annual_vwap, floor, ceiling)
        if self.behavioral_learning_rate > 0.0:
            prior_forecasts = archive.pop(year, None)
            if prior_forecasts:
                scale = max(observed_price, floor, 1.0)
                updated: dict[str, float] = {}
                for rule in _BEHAVIORAL_RULES:
                    prior = _to_float(
                        prior_forecasts.get(rule, observed_price))
                    error = abs(prior - observed_price) / scale
                    updated[rule] = max(
                        1e-12,
                        _to_float(weights.get(rule, 0.0)) *
                        math.exp(-self.behavioral_learning_rate * error),
                    )
                weights = self._normalize_behavioral_weights(updated)

        prev_market_price = _to_float(
            history[-1]) if history else observed_price
        tail = history[-5:] if len(history) >= 5 else list(history)
        if tail:
            long_mean = (sum(_to_float(v) for v in tail) +
                         observed_price) / float(len(tail) + 1)
        else:
            long_mean = observed_price
        scarcity_component = self.expected_price_rho * annual_scarcity
        forecasts = {
            "adaptive": _clamp_float(
                self.expected_price_lambda * observed_price
                + (1.0 - self.expected_price_lambda) * prev_expected
                + scarcity_component,
                floor,
                ceiling,
            ),
            "anchor": _clamp_float(prev_expected, floor, ceiling),
            "trend": _clamp_float(
                observed_price + 0.5 *
                (observed_price - prev_market_price) + scarcity_component,
                floor,
                ceiling,
            ),
            "mean_revert": _clamp_float(
                observed_price + 0.5 *
                (long_mean - observed_price) + scarcity_component,
                floor,
                ceiling,
            ),
        }
        expected_next = sum(_to_float(weights.get(rule, 0.0)) * _to_float(
            forecasts.get(rule, observed_price)) for rule in _BEHAVIORAL_RULES)
        expected_next = _clamp_float(expected_next, floor, ceiling)
        archive[year + 1] = {rule: _to_float(forecasts.get(rule, expected_next))
                             for rule in _BEHAVIORAL_RULES}
        self._behavioral_rule_weights_by_region[region_code] = weights
        history.append(observed_price)
        dominant_rule = max(_BEHAVIORAL_RULES,
                            key=lambda rule: _to_float(weights.get(rule, 0.0)))
        return expected_next, weights, forecasts, dominant_rule

    def _fx_rate_idr_per_usd(self, year: int) -> float:
        rate = _series_value_for_year(self.fx_idr_per_usd, int(year))
        if rate > 0:
            return rate
        if self.fx_idr_per_usd:
            nearest_year = max(
                (y for y in self.fx_idr_per_usd if y <= year), default=max(self.fx_idr_per_usd))
            fallback = _to_float(self.fx_idr_per_usd.get(nearest_year, 0.0))
            if fallback > 0:
                return fallback
        return 16500.0

    def _money_midr_to_display(self, value_midr: float, year: int) -> float:
        if self.output_currency == "IDR":
            return value_midr
        return value_midr / max(self._fx_rate_idr_per_usd(year), 1e-9)

    def _price_idr_to_display(self, value_idr: float, year: int) -> float:
        if self.output_currency == "IDR":
            return value_idr
        return value_idr / max(self._fx_rate_idr_per_usd(year), 1e-9)

    def _price_usd_to_display(self, value_usd: float, year: int) -> float:
        if self.output_currency == "USD":
            return value_usd
        return value_usd * self._fx_rate_idr_per_usd(year)

    @property
    def national_output_rows(self) -> list[dict[str, Any]]:
        return self._national_output_rows

    @property
    def regional_output_rows(self) -> list[dict[str, Any]]:
        return self._regional_output_rows

    @property
    def reliability_rows(self) -> list[dict[str, Any]]:
        return self._reliability_rows

    @property
    def compact_summary_rows(self) -> list[dict[str, Any]]:
        return self._compact_summary_rows

    @property
    def carbon_ledger_rows(self) -> list[dict[str, Any]]:
        return self._carbon_ledger_rows

    @property
    def compliance_rows(self) -> list[dict[str, Any]]:
        return self._compliance_rows

    @property
    def free_allocation_rows(self) -> list[dict[str, Any]]:
        return self._free_allocation_rows

    @property
    def carbon_credit_rows(self) -> list[dict[str, Any]]:
        return self._carbon_credit_rows

    @property
    def plant_profitability_rows(self) -> list[dict[str, Any]]:
        return self._plant_profitability_rows

    @property
    def transition_chain_rows(self) -> list[dict[str, Any]]:
        return self._transition_chain_rows

    @property
    def retirement_case_rows(self) -> list[dict[str, Any]]:
        return self._retirement_case_rows

    def compute_dispatch_carbon_adder(self, pp: PowerPlantAgent) -> float:
        return self._compute_dispatch_carbon_adder(pp)

    def _compute_dispatch_carbon_adder(self, pp: PowerPlantAgent) -> float:
        """Expected carbon adder used in dispatch objective (IDR/MWh internal)."""
        if not self.carbon_policy_active:
            pp.nl["PPCarbon-Cost"] = 0.0
            return 0.0
        region_code = _safe_int(pp.PPRegion)
        fuel_group = self._pp_fuel_group(pp)
        if not self._carbon_market_engine.in_scope(fuel_group, self.year):
            pp.nl["PPCarbon-Cost"] = 0.0
            return 0.0
        category = self._pp_carbon_trade_category(pp)
        if self.year < self._carbon_market_engine.category_start_year(category):
            pp.nl["PPCarbon-Cost"] = 0.0
            return 0.0
        expected_price = self._expected_carbon_price(region_code)
        ef_tco2_per_mwh = _to_float(pp.PPGHGOps) / 1000.0
        cover_ratio = _clamp_float(
            _to_float(self._pp_cover_ratio.get(pp.unique_id, 0.0)),
            0.0,
            1.0,
        )
        uncovered_share = 1.0 - cover_ratio
        adder = (
            expected_price
            * self._fx_rate_idr_per_usd(self.year)
            * ef_tco2_per_mwh
            * uncovered_share
        )
        pp.nl["PPCarbon-Cost"] = adder
        return adder

    def _carbon_credit_compliance_allowed_for_year(self, year: int) -> bool:
        if not self.enable_carbon_credit_compliance:
            return False
        if not self.carbon_policy_active:
            return False
        if self.carbon_credit_max_phase <= 0:
            return True
        current_phase = self._carbon_market_engine.phase_for_year(year)
        return current_phase > 0 and current_phase <= self.carbon_credit_max_phase

    def _available_carbon_credits_tco2(self, year: int) -> float:
        return sum(
            max(0.0, _to_float(volume))
            for vintage, volume in self._carbon_credit_inventory_tco2_by_vintage.items()
            if _safe_int(vintage) <= int(year)
        )

    def _consume_carbon_credits_tco2(self, year: int, requested_tco2: float) -> float:
        remaining = max(0.0, _to_float(requested_tco2))
        if remaining <= 0.0:
            return 0.0
        consumed = 0.0
        for vintage in sorted(self._carbon_credit_inventory_tco2_by_vintage.keys()):
            if vintage > int(year):
                continue
            available = max(0.0, _to_float(
                self._carbon_credit_inventory_tco2_by_vintage.get(vintage, 0.0)))
            if available <= 0.0:
                continue
            take = min(available, remaining)
            self._carbon_credit_inventory_tco2_by_vintage[vintage] = available - take
            remaining -= take
            consumed += take
            if remaining <= 1e-9:
                break
        return consumed

    def _last_year_national_carbon_price_usd(self) -> float:
        target_year = self.year - 1
        for row in reversed(self._compact_summary_rows):
            if _safe_int(row.get("year")) == target_year:
                price = _to_float(row.get("carbon_price_usd_tco2"))
                if price > 0.0:
                    return price
                break
        if self._last_carbon_price_by_region:
            vals = [max(0.0, _to_float(v))
                    for v in self._last_carbon_price_by_region.values()]
            vals = [v for v in vals if v > 0.0]
            if vals:
                return float(sum(vals) / len(vals))
        return max(0.0, _to_float(self.config.price_floor))

    def _last_year_region_emission_intensity_tco2_mwh(self, region_code: int) -> float:
        target_year = self.year - 1
        by_region = self._regional_emission_intensity_tco2_mwh_by_year.get(
            target_year, {})
        value = _to_float(by_region.get(_safe_int(region_code), 0.0))
        if value > 0.0:
            return value
        return max(
            0.0,
            _to_float(self._national_emission_intensity_tco2_mwh_by_year.get(
                target_year, 0.0)),
        )

    def _capacity_factor_fraction(self, raw_cf: Any) -> float:
        cf = max(0.0, _to_float(raw_cf))
        if cf > 1.0:
            cf /= 100.0
        return _clamp_float(cf, 0.0, 1.0)

    def _issue_carbon_credits_from_renewables(self, year: int) -> float:
        if not self.enable_carbon_credit_compliance:
            return 0.0
        eligible_codes = {5, 6, 7, 8, 9, 10}
        price_usd_tco2 = self._last_year_national_carbon_price_usd()
        issued_total_tco2 = 0.0
        for region in self.regions:
            region_code = _safe_int(region.region_code)
            if region_code <= 0 or _safe_int(region.RYear) != year:
                continue
            grid_intensity_tco2_mwh = self._last_year_region_emission_intensity_tco2_mwh(
                region_code)
            if grid_intensity_tco2_mwh <= 0.0:
                continue
            pps_region = _pps_for_cost(
                self.power_plants,
                region_code=region_code,
                year=year,
                emission_constraint=self.emission_constraint,
                model=self,
            )
            for pp in pps_region:
                code = _safe_int(pp.PPCode)
                if code not in eligible_codes:
                    continue
                if _safe_int(pp.PPYear) < int(self.policy_start_year):
                    continue
                if _safe_int(pp.PPActive) != 1:
                    continue
                cf = self._capacity_factor_fraction(getattr(pp, "PPCF", 0.0))
                cap_mw = max(0.0, _to_float(getattr(pp, "PPCapacity", 0.0)))
                annual_generation_mwh = cap_mw * cf * 8760.0
                if annual_generation_mwh <= 0.0:
                    continue
                potential_reduction_tco2 = grid_intensity_tco2_mwh * annual_generation_mwh
                if potential_reduction_tco2 <= 0.0:
                    continue
                revenue_usd = potential_reduction_tco2 * price_usd_tco2
                issue_cost_idr = (
                    self.carbon_credit_fixed_cost_idr
                    + self.carbon_credit_variable_cost_idr_tco2 * potential_reduction_tco2
                )
                issue_cost_usd = issue_cost_idr / \
                    max(self._fx_rate_idr_per_usd(year), 1e-9)
                feasible = revenue_usd > issue_cost_usd
                self._carbon_credit_rows.append(
                    {
                        "year": year,
                        "row_type": "issuance_check",
                        "region_code": region_code,
                        "plant_uid": _safe_int(pp.unique_id),
                        "PPPowerPlantName": getattr(pp, "PPPowerPlantName", None),
                        "PPL3Machine": getattr(pp, "PPL3Machine", None),
                        "PPCode": code,
                        "vintage_year": year,
                        "grid_intensity_tco2_mwh_prev_year": grid_intensity_tco2_mwh,
                        "annual_generation_potential_mwh": annual_generation_mwh,
                        "potential_reduction_tco2": potential_reduction_tco2,
                        "reference_price_usd_tco2": price_usd_tco2,
                        "issuance_revenue_usd": revenue_usd,
                        "issuance_cost_usd": issue_cost_usd,
                        "issuance_cost_idr": issue_cost_idr,
                        "feasible": 1 if feasible else 0,
                    }
                )
                if not feasible:
                    continue
                issued_total_tco2 += potential_reduction_tco2
                self._carbon_credit_inventory_tco2_by_vintage[year] = (
                    _to_float(
                        self._carbon_credit_inventory_tco2_by_vintage.get(year, 0.0))
                    + potential_reduction_tco2
                )
                self._carbon_credit_rows.append(
                    {
                        "year": year,
                        "row_type": "issuance",
                        "region_code": region_code,
                        "plant_uid": _safe_int(pp.unique_id),
                        "PPPowerPlantName": getattr(pp, "PPPowerPlantName", None),
                        "PPL3Machine": getattr(pp, "PPL3Machine", None),
                        "PPCode": code,
                        "vintage_year": year,
                        "issued_tco2": potential_reduction_tco2,
                        "reference_price_usd_tco2": price_usd_tco2,
                        "issuance_revenue_usd": revenue_usd,
                        "issuance_cost_usd": issue_cost_usd,
                    }
                )
        return issued_total_tco2

    def _run_carbon_market(self) -> None:
        """Run yearly carbon market settlement after verified emissions are known."""
        if not self.carbon_policy_active:
            return

        carbon_credit_issued_tco2 = self._issue_carbon_credits_from_renewables(
            self.year)
        credits_allowed_this_year = self._carbon_credit_compliance_allowed_for_year(
            self.year)
        credits_available_start_tco2 = self._available_carbon_credits_tco2(
            self.year)
        carbon_credit_used_tco2_year = 0.0
        carbon_credit_cost_usd_year = 0.0

        sessions: list[tuple[str, str]] = [
            ("base", "PPBase_Production"),
            ("cycle", "PPCycle_Production"),
            ("peak", "PPPeak_Production"),
        ]
        current_phase = self._carbon_market_engine.phase_for_year(self.year)
        trade_activity = (
            _clamp_float(
                self.config.pre_reform_trade_activity_factor, 0.0, 1.0)
            if self.year < int(self.config.policy_reform_start_year)
            else 1.0
        )
        auction_share = _clamp_float(
            self.config.auction_share, 0.0, 1.0) * trade_activity

        # National cheapest-first MAC allocation using annual machine deficits.
        years_since_policy = max(
            0, int(self.year) - int(self.config.policy_start_year))
        tightening_factor = (
            1.0 - _clamp_float(self.config.benchmark_tightening_rate, 0.0, 0.07)) ** years_since_policy
        stringency_multiplier = 1.0
        for y in sorted(int(k) for k in self.config.stringency_roadmap.keys()):
            if self.year >= y:
                stringency_multiplier = max(0.0, _to_float(
                    self.config.stringency_roadmap[y]))
            else:
                break

        machine_preview_rows: list[dict[str, Any]] = []
        for region in self.regions:
            region_code = _safe_int(region.region_code)
            if region_code <= 0 or _safe_int(region.RYear) != self.year:
                continue
            pps_region = _pps_for_cost(
                self.power_plants,
                region_code=region_code,
                year=self.year,
                emission_constraint=self.emission_constraint,
                model=self,
            )
            for pp in pps_region:
                generation_day_total = (
                    _to_float(getattr(pp, "PPBase_Production", 0.0))
                    + _to_float(getattr(pp, "PPCycle_Production", 0.0))
                    + _to_float(getattr(pp, "PPPeak_Production", 0.0))
                )
                generation_year_total = max(0.0, generation_day_total * 365.0)
                if generation_year_total <= 0:
                    continue
                for machine_key, share, tech in self._pp_machine_slices(pp):
                    if share <= 0:
                        continue
                    category = self._machine_carbon_trade_category(pp, tech)
                    if self.year < self._carbon_market_engine.category_start_year(category):
                        continue
                    if not self._carbon_market_engine.in_scope(self._pp_fuel_group(pp), self.year):
                        continue
                    generation_year = generation_year_total * share
                    if generation_year <= 0:
                        continue
                    ef_kg_mwh = _to_float(
                        getattr(tech, "TGHGOps", 0.0)) if tech is not None else 0.0
                    if ef_kg_mwh <= 0.0:
                        ef_kg_mwh = _to_float(pp.PPGHGOps)
                    verified_tco2 = max(
                        0.0, ef_kg_mwh * generation_year / 1000.0)
                    if verified_tco2 <= 0.0:
                        continue
                    avg_total_prev3y, avg_intensity_prev3y = self._entity_prev3y_weighted_stats(
                        machine_key)
                    if avg_intensity_prev3y <= 0.0:
                        avg_intensity_prev3y = max(0.0, ef_kg_mwh / 1000.0)
                    if avg_total_prev3y <= 0.0:
                        avg_total_prev3y = verified_tco2
                    benchmark = (
                        max(0.0, self._cap_intensity_tco2_per_mwh(pp, category))
                        * stringency_multiplier
                        * tightening_factor
                    )
                    formula_allowance = 0.0
                    if avg_intensity_prev3y > 0.0:
                        formula_allowance = max(
                            0.0, (benchmark / avg_intensity_prev3y) * avg_total_prev3y)
                    free_alloc_tco2 = formula_allowance * (1.0 - auction_share)
                    carry_allowance_tco2 = self._machine_carry_allowance_for_phase(
                        machine_key, current_phase)
                    deficit_tco2 = max(0.0, verified_tco2 -
                                       (carry_allowance_tco2 + free_alloc_tco2))
                    options = self._mac_options_for_type(
                        self._pp_type_token(pp, tech))
                    if deficit_tco2 > 0.0 and options:
                        machine_preview_rows.append(
                            {
                                "machine_key": machine_key,
                                "generation_mwh": generation_year,
                                "verified_tco2": verified_tco2,
                                "deficit_tco2": deficit_tco2,
                                "options": options,
                            }
                        )

        planned_annual_abatement_by_machine, planned_generation_by_machine = self._plan_national_mac_allocation(
            year=self.year,
            machine_preview_rows=machine_preview_rows,
        )
        annual_government_revenue_usd = 0.0
        record_detail = not self.skip_detailed_market_records
        year_covered_emission_tco2 = 0.0
        year_compliance_gap_tco2 = 0.0
        year_credit_used_tco2 = 0.0
        year_credit_cost_usd = 0.0
        year_compliance_cost_actual_usd = 0.0
        year_compliance_cost_no_trade_usd = 0.0
        year_demand_tco2 = 0.0
        year_supply_tco2 = 0.0
        year_offered_for_sale_tco2 = 0.0
        year_strategic_storage_tco2 = 0.0

        national_maximum_allowance_mtco2 = self._national_maximum_allowance_mtco2(
            self.year)
        national_maximum_allowance_tco2 = max(
            0.0, national_maximum_allowance_mtco2 * 1_000_000.0)
        floor_growth_years = max(
            0, int(self.year) - int(self.config.policy_start_year))
        escalated_price_floor = max(0.0, _to_float(
            self.config.price_floor)) * (1.10 ** floor_growth_years)
        escalated_price_ceiling = max(
            _to_float(self.config.price_ceiling), escalated_price_floor + 1e-6)
        regional_emission_reference_tco2: dict[int, float] = {}
        for region in self.regions:
            code = _safe_int(region.region_code)
            if code <= 0 or _safe_int(region.RYear) != self.year:
                continue
            regional_emission_reference_tco2[code] = max(
                0.0,
                _value_for_year(region.REmission, self.year) * 1_000_000.0,
            )
        regional_emission_reference_total_tco2 = sum(
            regional_emission_reference_tco2.values())
        active_region_count = max(1, len(regional_emission_reference_tco2))

        for region in self.regions:
            region_code = _safe_int(region.region_code)
            if region_code <= 0 or _safe_int(region.RYear) != self.year:
                continue

            pps_region = _pps_for_cost(
                self.power_plants,
                region_code=region_code,
                year=self.year,
                emission_constraint=self.emission_constraint,
                model=self,
            )
            session_dispatch_mwh_by_name: dict[str, float] = {}
            total_session_dispatch_mwh = 0.0
            for session_name, production_attr in sessions:
                session_dispatch_mwh = sum(
                    max(0.0, _to_float(getattr(pp, production_attr, 0.0))) * 365.0
                    for pp in pps_region
                )
                session_dispatch_mwh_by_name[session_name] = session_dispatch_mwh
                total_session_dispatch_mwh += session_dispatch_mwh
            if total_session_dispatch_mwh > 0.0:
                session_share_by_name = {
                    session_name: _to_float(
                        session_dispatch_mwh_by_name.get(session_name, 0.0))
                    / total_session_dispatch_mwh
                    for session_name, _ in sessions
                }
            else:
                equal_share = 1.0 / float(max(len(sessions), 1))
                session_share_by_name = {
                    session_name: equal_share for session_name, _ in sessions
                }
            region_reference_tco2 = max(
                0.0, regional_emission_reference_tco2.get(region_code, 0.0))
            if regional_emission_reference_total_tco2 > 0.0:
                region_share = region_reference_tco2 / regional_emission_reference_total_tco2
            else:
                region_share = 1.0 / float(active_region_count)
            maximum_allowance_tco2_region = national_maximum_allowance_tco2 * region_share
            annual_by_pp: dict[int, dict[str, float]] = {}
            machine_year_totals: dict[tuple[int,
                                            str, str], tuple[float, float]] = {}

            for pp in pps_region:
                carry_pp = sum(
                    self._machine_carry_allowance_for_phase(
                        machine_key, current_phase)
                    for machine_key, _, _ in self._pp_machine_slices(pp)
                )
                annual_by_pp[pp.unique_id] = {
                    "A_carry_tco2": carry_pp,
                    "allocated_free_tco2": 0.0,
                    "bought_tco2": 0.0,
                    "sold_tco2": 0.0,
                    "order_bid_tco2": 0.0,
                    "order_ask_tco2": 0.0,
                    "trade_buy_tco2": 0.0,
                    "trade_sell_tco2": 0.0,
                    "offered_for_sale_tco2": 0.0,
                    "strategic_storage_tco2": 0.0,
                    "surrendered_tco2": 0.0,
                    "carbon_payment_usd": 0.0,
                    "carbon_revenue_usd": 0.0,
                    "abated_tco2": 0.0,
                    "abatement_cost_usd": 0.0,
                    "formula_allowance_tco2": 0.0,
                    "benchmark_num": 0.0,
                    "benchmark_den": 0.0,
                    "avg_total_prev3y_num": 0.0,
                    "avg_total_prev3y_den": 0.0,
                    "avg_int_prev3y_num": 0.0,
                    "avg_int_prev3y_den": 0.0,
                }

            annual_trade_value = 0.0
            annual_trade_volume = 0.0
            annual_demand = 0.0
            annual_supply = 0.0
            annual_offered_for_sale_tco2 = 0.0
            annual_strategic_storage_tco2 = 0.0
            annual_reserve_released = 0.0
            annual_reserve_absorbed = 0.0
            annual_scarcity_num = 0.0
            annual_scarcity_den = 0.0
            annual_government_auction_volume_tco2 = 0.0
            annual_government_auction_revenue_usd = 0.0
            annual_issuance_total_tco2 = 0.0
            annual_issuance_ceiling_tco2 = 0.0
            annual_psam_bank_tco2_sum = 0.0
            session_prices: list[float] = []
            prev_expected_start = _to_float(
                self._last_carbon_price_by_region.get(
                    region_code, escalated_price_floor)
            )
            session_expected_price = prev_expected_start

            for session_name, production_attr in sessions:
                session_alloc_fraction = _clamp_float(
                    _to_float(session_share_by_name.get(session_name, 0.0)),
                    0.0,
                    1.0,
                )
                session_issuance_ceiling_tco2 = (
                    maximum_allowance_tco2_region
                    * session_alloc_fraction
                    * _clamp_float(self.config.bau_issuance_ceiling_share, 0.0, 1.0)
                )
                plant_states: list[PlantCarbonState] = []
                machine_uid_to_meta: dict[int, dict[str, Any]] = {}
                planned_abatement_tco2: dict[int, float] = {}
                next_machine_uid = 1
                for pp in pps_region:
                    generation_day = _to_float(
                        getattr(pp, production_attr, 0.0))
                    generation_year_pp = generation_day * 365.0
                    expected_price = max(
                        0.0, _to_float(session_expected_price))
                    machine_slices = self._pp_machine_slices(pp)
                    for machine_key, share, tech in machine_slices:
                        if share <= 0:
                            continue
                        category = self._machine_carbon_trade_category(
                            pp, tech)
                        generation_year = generation_year_pp * share
                        ef_kg_mwh = _to_float(
                            getattr(tech, "TGHGOps", 0.0)) if tech is not None else 0.0
                        if ef_kg_mwh <= 0:
                            ef_kg_mwh = _to_float(pp.PPGHGOps)
                        avg_total_prev3y, avg_intensity_prev3y = self._entity_prev3y_weighted_stats(
                            machine_key)
                        carry_allowance = self._machine_carry_allowance_for_phase(
                            machine_key, current_phase)
                        mac = self._mac_price_usd_tco2_for_machine(pp, tech)
                        machine_uid = next_machine_uid
                        next_machine_uid += 1
                        machine_uid_to_meta[machine_uid] = {
                            "pp_uid": pp.unique_id,
                            "pp": pp,
                            "machine_key": machine_key,
                            "share": share,
                            "machine_name": machine_key[2],
                            "plant_name": machine_key[1],
                            "owner": _safe_int(pp.PPOwner),
                            "code": _safe_int(pp.PPCode),
                            "generation_year": generation_year,
                            "mac_usd_tco2": mac,
                        }
                        annual_generation = max(
                            0.0,
                            _to_float(planned_generation_by_machine.get(
                                machine_key, generation_year)),
                        )
                        annual_planned_abatement = max(
                            0.0,
                            _to_float(planned_annual_abatement_by_machine.get(
                                machine_key, 0.0)),
                        )
                        if annual_planned_abatement > 0.0 and annual_generation > 0.0 and generation_year > 0.0:
                            planned_abatement_tco2[machine_uid] = annual_planned_abatement * (
                                generation_year / annual_generation
                            )
                        plant_states.append(
                            PlantCarbonState(
                                plant_uid=machine_uid,
                                fuel_group=self._pp_fuel_group(pp),
                                carbon_trade_category=category,
                                cap_intensity_tco2_mwh=self._cap_intensity_tco2_per_mwh(
                                    pp, category),
                                policy_phase_start_year=self._carbon_market_engine.category_start_year(
                                    category),
                                generation_mwh=generation_year,
                                emission_factor_kg_mwh=ef_kg_mwh,
                                carry_allowance_tco2=carry_allowance,
                                marginal_abatement_cost_usd_tco2=mac,
                                expected_price_usd_tco2=expected_price,
                                avg_total_emissions_prev3y_tco2=avg_total_prev3y,
                                avg_emission_intensity_prev3y_tco2_mwh=avg_intensity_prev3y,
                                power_plant_name=machine_key[1],
                                l3_machine=machine_key[2],
                                owner_entity=str(
                                    getattr(pp, "PPOwnerName", "") or f"owner-{_safe_int(pp.PPOwner)}"),
                            )
                        )

                result, orders, trades, accounts = self._carbon_market_engine.run_period(
                    year=self.year,
                    region_code=region_code,
                    states=plant_states,
                    session=session_name,
                    allocation_fraction=session_alloc_fraction,
                    session_share=session_alloc_fraction,
                    maximum_allowance_tco2=maximum_allowance_tco2_region,
                    issuance_ceiling_override_tco2=session_issuance_ceiling_tco2,
                    planned_abatement_tco2=planned_abatement_tco2,
                )

                session_prices.append(
                    _to_float(result.clearing_price_usd_tco2))
                annual_demand += _to_float(result.demand_tco2)
                annual_supply += _to_float(result.supply_tco2)
                annual_reserve_released += _to_float(
                    result.reserve_released_tco2)
                annual_reserve_absorbed += _to_float(
                    result.reserve_absorbed_tco2)
                annual_scarcity_num += _to_float(result.scarcity_metric) * \
                    _to_float(result.demand_tco2)
                annual_scarcity_den += _to_float(result.demand_tco2)
                annual_government_auction_volume_tco2 += _to_float(
                    result.government_auction_volume_tco2)
                annual_government_auction_revenue_usd += _to_float(
                    result.government_auction_revenue_usd)
                annual_issuance_total_tco2 += _to_float(
                    result.issuance_total_tco2)
                annual_issuance_ceiling_tco2 += _to_float(
                    result.issuance_ceiling_tco2)
                annual_psam_bank_tco2_sum += _to_float(
                    result.psam_bank_tco2) * session_alloc_fraction
                if self.enable_intra_year_expected_price_update:
                    scarcity_session = (
                        _to_float(result.scarcity_metric)
                        if _to_float(result.demand_tco2) > 0.0
                        else 0.0
                    )
                    session_expected_price = _clamp_float(
                        self.expected_price_lambda * _to_float(
                            result.clearing_price_usd_tco2)
                        + (1.0 - self.expected_price_lambda) *
                        max(0.0, _to_float(session_expected_price))
                        + self.expected_price_rho * scarcity_session,
                        escalated_price_floor,
                        escalated_price_ceiling,
                    )
                    self._last_carbon_price_by_region[region_code] = session_expected_price

                if record_detail:
                    order_rows = [
                        {
                            "year": self.year,
                            "region_code": region_code,
                            "session": session_name,
                            "policy_phase": current_phase,
                            "row_type": "order",
                            "order_id": o.order_id,
                            "plant_uid": machine_uid_to_meta.get(o.plant_uid, {}).get("pp_uid", o.plant_uid),
                            "machine_uid": o.plant_uid,
                            "PPPowerPlantName": machine_uid_to_meta.get(o.plant_uid, {}).get("plant_name"),
                            "PPL3Machine": machine_uid_to_meta.get(o.plant_uid, {}).get("machine_name"),
                            "side": o.side,
                            "source": o.source,
                            "quantity_tco2": o.quantity_tco2,
                            "price_usd_tco2": o.price_usd_tco2,
                            "clearing_price_usd_tco2": result.clearing_price_usd_tco2,
                        }
                        for o in orders
                    ]
                    self._carbon_ledger_rows.extend(order_rows)

                    trade_rows = [
                        {
                            "year": self.year,
                            "region_code": region_code,
                            "session": session_name,
                            "policy_phase": current_phase,
                            "row_type": "trade",
                            "buyer_uid": machine_uid_to_meta.get(t.buyer_uid, {}).get("pp_uid", t.buyer_uid),
                            "seller_uid": machine_uid_to_meta.get(t.seller_uid, {}).get("pp_uid", t.seller_uid),
                            "buyer_machine_uid": t.buyer_uid,
                            "seller_machine_uid": t.seller_uid,
                            "buyer_machine": machine_uid_to_meta.get(t.buyer_uid, {}).get("machine_name"),
                            "seller_machine": machine_uid_to_meta.get(t.seller_uid, {}).get("machine_name"),
                            "quantity_tco2": t.quantity_tco2,
                            "price_usd_tco2": t.price_usd_tco2,
                            "clearing_price_usd_tco2": result.clearing_price_usd_tco2,
                        }
                        for t in trades
                    ]
                    self._carbon_ledger_rows.extend(trade_rows)

                self._carbon_ledger_rows.append(
                    {
                        "year": self.year,
                        "region_code": region_code,
                        "session": session_name,
                        "policy_phase": current_phase,
                        "row_type": "session_summary",
                        "session_allocation_share": session_alloc_fraction,
                        "clearing_price_usd_tco2": result.clearing_price_usd_tco2,
                        "traded_volume_tco2": result.traded_volume_tco2,
                        "demand_tco2": result.demand_tco2,
                        "supply_tco2": result.supply_tco2,
                        "scarcity_metric": result.scarcity_metric,
                        "reserve_released_tco2": result.reserve_released_tco2,
                        "reserve_absorbed_tco2": result.reserve_absorbed_tco2,
                        "reserve_bank_tco2": result.reserve_bank_tco2,
                        "psam_bank_tco2": result.psam_bank_tco2,
                        "psam_u_tco2": result.psam_u_tco2,
                        "psam_l_tco2": result.psam_l_tco2,
                        "psam_c_tco2": result.psam_c_tco2,
                        "psam_m_tco2": result.psam_m_tco2,
                        "psam_flow_tco2": result.psam_flow_tco2,
                        "issuance_total_tco2": result.issuance_total_tco2,
                        "issuance_ceiling_tco2": result.issuance_ceiling_tco2,
                        "issuance_scale": result.issuance_scale,
                        "government_auction_volume_tco2": result.government_auction_volume_tco2,
                        "government_auction_revenue_usd": result.government_auction_revenue_usd,
                        "scope": ",".join(result.benchmark_scope),
                    }
                )

                annual_trade_volume += sum(_to_float(t.quantity_tco2)
                                           for t in trades)
                annual_trade_value += sum(
                    _to_float(t.quantity_tco2) * _to_float(t.price_usd_tco2) for t in trades
                )

                session_bid_by_pp: dict[int, float] = {}
                session_ask_by_pp: dict[int, float] = {}
                for o in orders:
                    if o.source != "plant" or _safe_int(o.plant_uid) <= 0:
                        continue
                    meta = machine_uid_to_meta.get(_safe_int(o.plant_uid))
                    if meta is None:
                        continue
                    pp_uid = _safe_int(meta.get("pp_uid"))
                    if pp_uid <= 0:
                        continue
                    if str(o.side).strip().lower() == "bid":
                        session_bid_by_pp[pp_uid] = session_bid_by_pp.get(pp_uid, 0.0) + _to_float(
                            o.quantity_tco2
                        )
                    elif str(o.side).strip().lower() == "ask":
                        session_ask_by_pp[pp_uid] = session_ask_by_pp.get(pp_uid, 0.0) + _to_float(
                            o.quantity_tco2
                        )

                session_trade_buy_by_pp: dict[int, float] = {}
                session_trade_sell_by_pp: dict[int, float] = {}
                for t in trades:
                    buyer_uid_machine = _safe_int(t.buyer_uid)
                    if buyer_uid_machine > 0:
                        meta = machine_uid_to_meta.get(buyer_uid_machine)
                        if meta is not None:
                            pp_uid = _safe_int(meta.get("pp_uid"))
                            if pp_uid > 0:
                                session_trade_buy_by_pp[pp_uid] = session_trade_buy_by_pp.get(pp_uid, 0.0) + _to_float(
                                    t.quantity_tco2
                                )
                    seller_uid_machine = _safe_int(t.seller_uid)
                    if seller_uid_machine > 0:
                        meta = machine_uid_to_meta.get(seller_uid_machine)
                        if meta is not None:
                            pp_uid = _safe_int(meta.get("pp_uid"))
                            if pp_uid > 0:
                                session_trade_sell_by_pp[pp_uid] = session_trade_sell_by_pp.get(
                                    pp_uid, 0.0
                                ) + _to_float(t.quantity_tco2)

                for pp_uid, qty in session_bid_by_pp.items():
                    agg = annual_by_pp.setdefault(
                        pp_uid, {"A_carry_tco2": 0.0})
                    agg["order_bid_tco2"] = agg.get(
                        "order_bid_tco2", 0.0) + _to_float(qty)
                for pp_uid, qty in session_ask_by_pp.items():
                    agg = annual_by_pp.setdefault(
                        pp_uid, {"A_carry_tco2": 0.0})
                    agg["order_ask_tco2"] = agg.get(
                        "order_ask_tco2", 0.0) + _to_float(qty)
                for pp_uid, qty in session_trade_buy_by_pp.items():
                    agg = annual_by_pp.setdefault(
                        pp_uid, {"A_carry_tco2": 0.0})
                    agg["trade_buy_tco2"] = agg.get(
                        "trade_buy_tco2", 0.0) + _to_float(qty)
                for pp_uid, qty in session_trade_sell_by_pp.items():
                    agg = annual_by_pp.setdefault(
                        pp_uid, {"A_carry_tco2": 0.0})
                    agg["trade_sell_tco2"] = agg.get(
                        "trade_sell_tco2", 0.0) + _to_float(qty)

                for machine_uid, account in accounts.items():
                    meta = machine_uid_to_meta.get(machine_uid)
                    if meta is None:
                        continue
                    pp = cast(PowerPlantAgent, meta["pp"])
                    pp_uid = _safe_int(meta.get("pp_uid"))
                    machine_key = cast(
                        tuple[int, str, str], meta["machine_key"])
                    generation_year = _to_float(meta.get("generation_year"))
                    # Carry within-year balance into next session with vintage accounting.
                    self._set_machine_allowance_closing_balance(
                        machine_key=machine_key,
                        current_phase=current_phase,
                        year=int(self.year),
                        account=account,
                    )
                    agg = annual_by_pp.setdefault(
                        pp_uid,
                        {"A_carry_tco2": 0.0},
                    )
                    agg["allocated_free_tco2"] = agg.get("allocated_free_tco2", 0.0) + _to_float(
                        account.allocated_free_tco2
                    )
                    agg["bought_tco2"] = agg.get(
                        "bought_tco2", 0.0) + _to_float(account.bought_tco2)
                    agg["sold_tco2"] = agg.get(
                        "sold_tco2", 0.0) + _to_float(account.sold_tco2)
                    agg["offered_for_sale_tco2"] = agg.get("offered_for_sale_tco2", 0.0) + _to_float(
                        account.offered_for_sale_tco2
                    )
                    agg["strategic_storage_tco2"] = agg.get("strategic_storage_tco2", 0.0) + _to_float(
                        account.strategic_storage_tco2
                    )
                    agg["surrendered_tco2"] = agg.get("surrendered_tco2", 0.0) + _to_float(
                        account.surrendered_tco2
                    )
                    agg["carbon_payment_usd"] = agg.get("carbon_payment_usd", 0.0) + _to_float(
                        account.carbon_payment_usd
                    )
                    agg["carbon_revenue_usd"] = agg.get("carbon_revenue_usd", 0.0) + _to_float(
                        account.carbon_revenue_usd
                    )
                    agg["abated_tco2"] = agg.get(
                        "abated_tco2", 0.0) + _to_float(account.abated_tco2)
                    agg["abatement_cost_usd"] = agg.get("abatement_cost_usd", 0.0) + (
                        _to_float(account.abated_tco2) *
                        _to_float(meta.get("mac_usd_tco2"))
                    )
                    agg["formula_allowance_tco2"] = agg.get("formula_allowance_tco2", 0.0) + _to_float(
                        account.formula_allowance_tco2
                    )

                    agg["benchmark_num"] = agg.get("benchmark_num", 0.0) + (
                        _to_float(
                            account.benchmark_intensity_tco2_mwh) * generation_year
                    )
                    agg["benchmark_den"] = agg.get(
                        "benchmark_den", 0.0) + generation_year
                    agg["avg_total_prev3y_num"] = agg.get("avg_total_prev3y_num", 0.0) + (
                        _to_float(
                            account.avg_total_emissions_prev3y_tco2) * generation_year
                    )
                    agg["avg_total_prev3y_den"] = agg.get(
                        "avg_total_prev3y_den", 0.0) + generation_year
                    agg["avg_int_prev3y_num"] = agg.get("avg_int_prev3y_num", 0.0) + (
                        _to_float(
                            account.avg_emission_intensity_prev3y_tco2_mwh) * generation_year
                    )
                    agg["avg_int_prev3y_den"] = agg.get(
                        "avg_int_prev3y_den", 0.0) + generation_year
                    annual_offered_for_sale_tco2 += _to_float(
                        account.offered_for_sale_tco2)
                    annual_strategic_storage_tco2 += _to_float(
                        account.strategic_storage_tco2)

                    if record_detail:
                        machine_share = _to_float(meta.get("share", 0.0))
                        derated_available_mwh_year = max(0.0, _to_float(
                            pp.PPDeratedAvailableProduction)) * 365.0 * machine_share
                        verified_emission_tco2 = _to_float(
                            account.surrendered_tco2) + _to_float(account.abated_tco2)
                        self._free_allocation_rows.append(
                            {
                                "year": self.year,
                                "region_code": region_code,
                                "session": session_name,
                                "policy_phase": current_phase,
                                "plant_uid": pp_uid,
                                "machine_uid": machine_uid,
                                "PPRegion": pp.PPRegion,
                                "PPCode": pp.PPCode,
                                "PPOwner": pp.PPOwner,
                                "PPPowerPlantName": meta.get("plant_name"),
                                "PPL3Machine": meta.get("machine_name"),
                                "benchmark_intensity_tco2_mwh": account.benchmark_intensity_tco2_mwh,
                                "avg_total_emissions_prev3y_tco2": account.avg_total_emissions_prev3y_tco2,
                                "avg_emission_intensity_prev3y_tco2_mwh": account.avg_emission_intensity_prev3y_tco2_mwh,
                                "formula_allowance_tco2": account.formula_allowance_tco2,
                                "allocated_free_tco2": account.allocated_free_tco2,
                                "generation_mwh_year": generation_year,
                                "verified_emission_tco2": verified_emission_tco2,
                                "eaf_base": _to_float(getattr(pp, "PPEAFBase", 1.0)),
                                "derated_available_mwh_year": derated_available_mwh_year,
                                "contract_min_mwh_year": max(0.0, _to_float(getattr(pp, "PPContractMinProduction", 0.0))) * 365.0,
                                "contract_shortfall_mwh_year": max(0.0, _to_float(getattr(pp, "PPContractShortfall", 0.0))) * 365.0,
                                "shortfall_penalty_cost_idr_year": max(0.0, _to_float(getattr(pp, "PPContractShortfallPenaltyCost", 0.0))) * 365.0,
                            }
                        )
                    prev_e, prev_g = machine_year_totals.get(
                        machine_key, (0.0, 0.0))
                    machine_year_totals[machine_key] = (
                        prev_e + _to_float(account.surrendered_tco2),
                        prev_g + generation_year,
                    )

            annual_vwap = (
                (annual_trade_value / annual_trade_volume)
                if annual_trade_volume > 0
                else (
                    sum(session_prices) / len(session_prices)
                    if session_prices
                    else _to_float(self.config.price_floor)
                )
            )
            annual_scarcity = (
                annual_scarcity_num / annual_scarcity_den
                if annual_scarcity_den > 0
                else 0.0
            )
            oversupply_excess_tco2 = max(0.0, annual_supply - annual_demand)
            oversupply_withdrawn_tco2 = 0.0
            if (
                oversupply_excess_tco2 > 0.0
                and annual_scarcity < _clamp_float(self.config.scarcity_trigger, 0.0, 1_000.0)
                and machine_year_totals
            ):
                oversupply_withdrawn_tco2 = self._withdraw_allowance_proportionally_to_reserve(
                    region_code=region_code,
                    machine_keys=list(machine_year_totals.keys()),
                    current_phase=current_phase,
                    year=int(self.year),
                    target_withdraw_tco2=oversupply_excess_tco2,
                )
                if oversupply_withdrawn_tco2 > 0.0:
                    annual_reserve_absorbed += oversupply_withdrawn_tco2
            psam_cancel_cap_tco2 = max(
                0.0, maximum_allowance_tco2_region * 0.10)
            psam_cancel_target_tco2 = min(
                annual_reserve_absorbed, psam_cancel_cap_tco2)
            annual_reserve_cancelled_tco2 = self._carbon_market_engine.cancel_reserve_bank_tco2(
                region_code,
                psam_cancel_target_tco2,
            )
            reserve_bank_after_cancellation_tco2 = self._carbon_market_engine.reserve_bank_tco2(
                region_code)
            year_demand_tco2 += annual_demand
            year_supply_tco2 += annual_supply
            year_offered_for_sale_tco2 += annual_offered_for_sale_tco2
            year_strategic_storage_tco2 += annual_strategic_storage_tco2
            prev_expected = prev_expected_start
            behavioral_weights = self._behavioral_initial_weights()
            behavioral_forecasts = {
                rule: _to_float(prev_expected) for rule in _BEHAVIORAL_RULES
            }
            behavioral_rule = "adaptive"
            if self.enable_behavioral_learning:
                expected_next, behavioral_weights, behavioral_forecasts, behavioral_rule = (
                    self._behavioral_expected_price_update(
                        region_code=region_code,
                        year=self.year,
                        annual_vwap=annual_vwap,
                        prev_expected=prev_expected,
                        annual_scarcity=annual_scarcity,
                    )
                )
            else:
                expected_next = (
                    self.expected_price_lambda * annual_vwap
                    + (1.0 - self.expected_price_lambda) * prev_expected
                    + self.expected_price_rho * annual_scarcity
                )
                expected_next = _clamp_float(
                    expected_next, escalated_price_floor, escalated_price_ceiling)
                self._carbon_price_history_usd_by_region.setdefault(
                    region_code, []).append(annual_vwap)
            self._last_carbon_price_by_region[region_code] = expected_next

            region.nl["CarbonPrice"] = annual_vwap
            region.nl["CarbonExpectedPriceNext"] = expected_next
            region.nl["CarbonTradedVolume"] = annual_trade_volume
            region.nl["CarbonOfferedForSale_tCO2"] = annual_offered_for_sale_tco2
            region.nl["CarbonStrategicStorage_tCO2"] = annual_strategic_storage_tco2
            region.nl["CarbonScarcity"] = annual_scarcity
            region.nl["MaximumAllowance_tCO2"] = maximum_allowance_tco2_region
            region.nl["OversupplyWithdrawn_tCO2"] = oversupply_withdrawn_tco2
            region.nl["PSAMReserveCancelled_tCO2"] = annual_reserve_cancelled_tco2
            region.nl["PSAMReserveBank_tCO2"] = reserve_bank_after_cancellation_tco2
            region.nl["CarbonBehavioralRule"] = behavioral_rule
            region.nl["CarbonBehavioralWeightAdaptive"] = _to_float(
                behavioral_weights.get("adaptive"))
            region.nl["CarbonBehavioralWeightAnchor"] = _to_float(
                behavioral_weights.get("anchor"))
            region.nl["CarbonBehavioralWeightTrend"] = _to_float(
                behavioral_weights.get("trend"))
            region.nl["CarbonBehavioralWeightMeanRevert"] = _to_float(
                behavioral_weights.get("mean_revert"))
            region.nl["GovernmentAuctionVolume_tCO2"] = annual_government_auction_volume_tco2
            region.nl["GovernmentAuctionRevenue_USD"] = annual_government_auction_revenue_usd
            annual_government_revenue_usd += annual_government_auction_revenue_usd

            tax_rate = 1.5 * annual_vwap
            pp_by_uid = {pp.unique_id: pp for pp in pps_region}
            credit_price_usd_tco2 = annual_vwap if annual_vwap > 0.0 else self._last_year_national_carbon_price_usd()
            region_covered_emission_tco2 = 0.0
            region_compliance_gap_tco2 = 0.0
            region_credit_used_tco2 = 0.0
            region_credit_cost_usd = 0.0
            region_compliance_cost_actual_usd = 0.0
            region_compliance_cost_no_trade_usd = 0.0

            for uid, agg in annual_by_pp.items():
                pp = pp_by_uid.get(uid)
                if pp is None:
                    continue
                dispatch_mwh_year = (
                    max(0.0, _to_float(pp.PPBase_Production))
                    + max(0.0, _to_float(pp.PPCycle_Production))
                    + max(0.0, _to_float(pp.PPPeak_Production))
                ) * 365.0
                fuel_group = self._pp_fuel_group(pp)
                category = self._pp_carbon_trade_category(pp)
                category_start_year = self._carbon_market_engine.category_start_year(
                    category)
                in_scope_year = (
                    self.carbon_policy_active
                    and category > 0
                    and self._carbon_market_engine.in_scope(fuel_group, self.year)
                    and self.year >= category_start_year
                )
                carry_in = _to_float(agg.get("A_carry_tco2", 0.0))
                allocated = _to_float(agg.get("allocated_free_tco2", 0.0))
                bought = _to_float(agg.get("bought_tco2", 0.0))
                sold = _to_float(agg.get("sold_tco2", 0.0))
                order_bid_tco2 = _to_float(agg.get("order_bid_tco2", 0.0))
                order_ask_tco2 = _to_float(agg.get("order_ask_tco2", 0.0))
                trade_buy_tco2 = _to_float(agg.get("trade_buy_tco2", 0.0))
                trade_sell_tco2 = _to_float(agg.get("trade_sell_tco2", 0.0))
                surrendered = _to_float(agg.get("surrendered_tco2", 0.0))
                closing_raw = carry_in + allocated + bought - sold - surrendered
                compliance_gap_pre_credit = max(0.0, -closing_raw)
                carbon_credit_used_tco2 = 0.0
                carbon_credit_cost_usd = 0.0
                if credits_allowed_this_year and compliance_gap_pre_credit > 0.0:
                    carbon_credit_used_tco2 = self._consume_carbon_credits_tco2(
                        self.year,
                        compliance_gap_pre_credit,
                    )
                    carbon_credit_cost_usd = carbon_credit_used_tco2 * credit_price_usd_tco2
                    carbon_credit_used_tco2_year += carbon_credit_used_tco2
                    carbon_credit_cost_usd_year += carbon_credit_cost_usd
                    if carbon_credit_used_tco2 > 0.0 and record_detail:
                        self._carbon_credit_rows.append(
                            {
                                "year": self.year,
                                "row_type": "compliance_purchase",
                                "region_code": region_code,
                                "plant_uid": uid,
                                "PPRegion": pp.PPRegion,
                                "PPCode": pp.PPCode,
                                "PPOwner": pp.PPOwner,
                                "PPPowerPlantName": getattr(pp, "PPPowerPlantName", None),
                                "PPL3Machine": getattr(pp, "PPL3Machine", None),
                                "used_tco2": carbon_credit_used_tco2,
                                "price_usd_tco2": credit_price_usd_tco2,
                                "cost_usd": carbon_credit_cost_usd,
                            }
                        )
                compliance_gap = max(
                    0.0, compliance_gap_pre_credit - carbon_credit_used_tco2)
                closing = max(0.0, closing_raw + carbon_credit_used_tco2)
                carbon_tax = compliance_gap * tax_rate
                abatement_cost_usd = _to_float(
                    agg.get("abatement_cost_usd", 0.0))
                actual_compliance_cost_usd = (
                    _to_float(agg.get("carbon_payment_usd", 0.0))
                    + carbon_credit_cost_usd
                    + carbon_tax
                    + abatement_cost_usd
                    - _to_float(agg.get("carbon_revenue_usd", 0.0))
                )
                verified_pre_abatement_tco2 = max(
                    0.0, surrendered + _to_float(agg.get("abated_tco2", 0.0)))
                no_trade_gap_tco2 = max(
                    0.0, verified_pre_abatement_tco2 - (carry_in + allocated))
                no_trade_compliance_cost_usd = no_trade_gap_tco2 * tax_rate
                compliance_cost_saving_usd = no_trade_compliance_cost_usd - actual_compliance_cost_usd
                compliance_cost_saving_share = (
                    compliance_cost_saving_usd / no_trade_compliance_cost_usd
                    if no_trade_compliance_cost_usd > 0.0
                    else 0.0
                )
                region_covered_emission_tco2 += surrendered
                region_compliance_gap_tco2 += compliance_gap
                region_credit_used_tco2 += carbon_credit_used_tco2
                region_credit_cost_usd += carbon_credit_cost_usd
                region_compliance_cost_actual_usd += actual_compliance_cost_usd
                region_compliance_cost_no_trade_usd += no_trade_compliance_cost_usd

                benchmark_den = _to_float(agg.get("benchmark_den", 0.0))
                benchmark_intensity = (
                    _to_float(agg.get("benchmark_num", 0.0)) / benchmark_den
                    if benchmark_den > 0
                    else 0.0
                )
                avg_total_den = _to_float(agg.get("avg_total_prev3y_den", 0.0))
                avg_total_prev3y = (
                    _to_float(agg.get("avg_total_prev3y_num", 0.0)) /
                    avg_total_den
                    if avg_total_den > 0
                    else 0.0
                )
                avg_int_den = _to_float(agg.get("avg_int_prev3y_den", 0.0))
                avg_int_prev3y = (
                    _to_float(agg.get("avg_int_prev3y_num", 0.0)) / avg_int_den
                    if avg_int_den > 0
                    else 0.0
                )

                self._pp_allowance_balance_tco2[uid] = closing
                if surrendered > 0:
                    covered = (carry_in + allocated + bought -
                               sold + carbon_credit_used_tco2) / surrendered
                    self._pp_cover_ratio[uid] = _clamp_float(covered, 0.0, 1.0)
                else:
                    self._pp_cover_ratio[uid] = 0.0

                pp.nl["PPAllowanceBalance_tCO2"] = closing
                pp.nl["PPCarbonPayment_USD"] = _to_float(
                    agg.get("carbon_payment_usd", 0.0))
                pp.nl["PPCarbonRevenue_USD"] = _to_float(
                    agg.get("carbon_revenue_usd", 0.0))
                pp.nl["PPComplianceGap_tCO2"] = compliance_gap
                pp.nl["PPCarbonPenalty_USD"] = carbon_tax
                pp.nl["PPCarbonCreditUsed_tCO2"] = carbon_credit_used_tco2
                pp.nl["PPCarbonCreditCost_USD"] = carbon_credit_cost_usd
                pp.nl["PPAbated_tCO2"] = _to_float(agg.get("abated_tco2", 0.0))
                pp.nl["PPCarbonTax_USD"] = carbon_tax
                pp.nl["PPOfferedForSale_tCO2"] = _to_float(
                    agg.get("offered_for_sale_tco2", 0.0))
                pp.nl["PPStrategicStorage_tCO2"] = _to_float(
                    agg.get("strategic_storage_tco2", 0.0))
                pp.nl["PPAbatementCost_USD"] = abatement_cost_usd
                pp.nl["PPComplianceCostActual_USD"] = actual_compliance_cost_usd
                pp.nl["PPComplianceCostNoTrade_USD"] = no_trade_compliance_cost_usd
                pp.nl["PPComplianceCostSaving_USD"] = compliance_cost_saving_usd
                pp.nl["PPComplianceCostSavingShare"] = compliance_cost_saving_share

                status_note = "balanced_no_order"
                if not self.carbon_policy_active:
                    status_note = "policy_inactive"
                elif not in_scope_year:
                    status_note = "not_in_scope_or_phase"
                elif dispatch_mwh_year <= 0.0 and (order_bid_tco2 + order_ask_tco2 + trade_buy_tco2 + trade_sell_tco2) <= 0.0:
                    status_note = "zero_dispatch_no_market_position"
                elif (order_bid_tco2 + order_ask_tco2) > 0.0 and (trade_buy_tco2 + trade_sell_tco2) <= 0.0:
                    status_note = "orders_submitted_no_trade_cleared"
                elif (trade_buy_tco2 + trade_sell_tco2) > 0.0:
                    status_note = "traded"

                available_mwh_year = max(0.0, _to_float(
                    pp.PPAvailableProduction)) * 365.0
                dispatch_share_of_available = (
                    dispatch_mwh_year / available_mwh_year if available_mwh_year > 0.0 else 0.0
                )
                contract_min_mwh_year = max(0.0, _to_float(
                    getattr(pp, "PPContractMinProduction", 0.0))) * 365.0
                contract_shortfall_mwh_year = max(0.0, _to_float(
                    getattr(pp, "PPContractShortfall", 0.0))) * 365.0
                shortfall_penalty_cost_idr_year = (
                    max(0.0, _to_float(
                        getattr(pp, "PPContractShortfallPenaltyCost", 0.0))) * 365.0
                )
                self._carbon_participation_rows.append(
                    {
                        "year": self.year,
                        "region_code": region_code,
                        "policy_phase": current_phase,
                        "plant_uid": uid,
                        "PPRegion": pp.PPRegion,
                        "PPCode": pp.PPCode,
                        "PPOwner": pp.PPOwner,
                        "PPPowerPlantName": getattr(pp, "PPPowerPlantName", None),
                        "PPL3Machine": getattr(pp, "PPL3Machine", None),
                        "fuel_group": fuel_group,
                        "carbon_trade_category": category,
                        "category_start_year": category_start_year,
                        "carbon_policy_active": 1 if self.carbon_policy_active else 0,
                        "in_scope_year": 1 if in_scope_year else 0,
                        "dispatch_mwh_year": dispatch_mwh_year,
                        "available_mwh_year": available_mwh_year,
                        "dispatch_share_of_available": dispatch_share_of_available,
                        "pp_min_production_mwh_year": max(0.0, _to_float(pp.PPMinProduction)) * 365.0,
                        "eaf_base": _to_float(getattr(pp, "PPEAFBase", 1.0)),
                        "derated_available_mwh": available_mwh_year,
                        "contract_min_mwh": contract_min_mwh_year,
                        "contract_shortfall_mwh": contract_shortfall_mwh_year,
                        "shortfall_penalty_cost_idr": shortfall_penalty_cost_idr_year,
                        "is_ipp_owner": 1 if _safe_int(pp.PPOwner) == 1 else 0,
                        "order_bid_tco2": order_bid_tco2,
                        "order_ask_tco2": order_ask_tco2,
                        "trade_buy_tco2": trade_buy_tco2,
                        "trade_sell_tco2": trade_sell_tco2,
                        "allocated_free_tco2": allocated,
                        "carry_in_tco2": carry_in,
                        "surrendered_tco2": surrendered,
                        "compliance_gap_tco2": compliance_gap,
                        "carbon_payment_usd": _to_float(agg.get("carbon_payment_usd", 0.0)),
                        "carbon_revenue_usd": _to_float(agg.get("carbon_revenue_usd", 0.0)),
                        "status_note": status_note,
                    }
                )

                if record_detail:
                    self._compliance_rows.append(
                        {
                            "year": self.year,
                            "region_code": region_code,
                            "policy_phase": current_phase,
                            "row_type": "annual",
                            "plant_uid": uid,
                            "PPRegion": pp.PPRegion,
                            "PPCode": pp.PPCode,
                            "PPOwner": pp.PPOwner,
                            "PPPowerPlantName": getattr(pp, "PPPowerPlantName", None),
                            "PPL3Machine": getattr(pp, "PPL3Machine", None),
                            "A_carry_tco2": carry_in,
                            "allocated_free_tco2": allocated,
                            "bought_tco2": bought,
                            "sold_tco2": sold,
                            "offered_for_sale_tco2": _to_float(agg.get("offered_for_sale_tco2", 0.0)),
                            "strategic_storage_tco2": _to_float(agg.get("strategic_storage_tco2", 0.0)),
                            "surrendered_tco2": surrendered,
                            "closing_tco2": closing,
                            "compliance_gap_pre_credit_tco2": compliance_gap_pre_credit,
                            "carbon_credit_used_tco2": carbon_credit_used_tco2,
                            "carbon_credit_cost_usd": carbon_credit_cost_usd,
                            "compliance_gap_tco2": compliance_gap,
                            "abatement_cost_usd": abatement_cost_usd,
                            "compliance_cost_actual_usd": actual_compliance_cost_usd,
                            "compliance_cost_no_trade_usd": no_trade_compliance_cost_usd,
                            "compliance_cost_saving_usd": compliance_cost_saving_usd,
                            "compliance_cost_saving_share": compliance_cost_saving_share,
                            "penalty_payment_usd": carbon_tax,
                            "carbon_tax_rate_usd_tco2": tax_rate,
                            "carbon_payment_usd": _to_float(agg.get("carbon_payment_usd", 0.0)),
                            "carbon_revenue_usd": _to_float(agg.get("carbon_revenue_usd", 0.0)),
                            "abated_tco2": _to_float(agg.get("abated_tco2", 0.0)),
                            "benchmark_intensity_tco2_mwh": benchmark_intensity,
                            "avg_total_emissions_prev3y_tco2": avg_total_prev3y,
                            "avg_emission_intensity_prev3y_tco2_mwh": avg_int_prev3y,
                            "formula_allowance_tco2": _to_float(agg.get("formula_allowance_tco2", 0.0)),
                            "clearing_price_usd_tco2": annual_vwap,
                            "expected_price_next_usd_tco2": expected_next,
                            "scarcity_metric": annual_scarcity,
                        }
                    )

            region.nl["CarbonCoveredEmissions_tCO2"] = region_covered_emission_tco2
            region.nl["CarbonComplianceGap_tCO2"] = region_compliance_gap_tco2
            region.nl["CarbonCreditUsed_tCO2"] = region_credit_used_tco2
            region.nl["CarbonCreditCost_USD"] = region_credit_cost_usd
            year_covered_emission_tco2 += region_covered_emission_tco2
            year_compliance_gap_tco2 += region_compliance_gap_tco2
            year_credit_used_tco2 += region_credit_used_tco2
            year_credit_cost_usd += region_credit_cost_usd
            year_compliance_cost_actual_usd += region_compliance_cost_actual_usd
            year_compliance_cost_no_trade_usd += region_compliance_cost_no_trade_usd

            for entity_key, totals in machine_year_totals.items():
                entity_hist = self._pp_carbon_history.setdefault(
                    entity_key, {})
                entity_hist[self.year] = totals

            bsr_demand_to_supply = (
                annual_demand / max(annual_supply, 1e-9)
                if annual_demand > 0.0
                else 0.0
            )
            compliance_cost_saving_usd_region = (
                region_compliance_cost_no_trade_usd - region_compliance_cost_actual_usd
            )
            compliance_cost_saving_share_region = (
                compliance_cost_saving_usd_region / region_compliance_cost_no_trade_usd
                if region_compliance_cost_no_trade_usd > 0.0
                else 0.0
            )
            region.nl["CarbonBSR"] = bsr_demand_to_supply
            region.nl["CarbonComplianceCostActual_USD"] = region_compliance_cost_actual_usd
            region.nl["CarbonComplianceCostNoTrade_USD"] = region_compliance_cost_no_trade_usd
            region.nl["CarbonComplianceCostSaving_USD"] = compliance_cost_saving_usd_region
            region.nl["CarbonComplianceCostSavingShare"] = compliance_cost_saving_share_region

            self._carbon_ledger_rows.append(
                {
                    "year": self.year,
                    "region_code": region_code,
                    "policy_phase": current_phase,
                    "session": "annual",
                    "row_type": "annual_summary",
                    "clearing_price_usd_tco2": annual_vwap,
                    "expected_price_next_usd_tco2": expected_next,
                    "traded_volume_tco2": annual_trade_volume,
                    "demand_tco2": annual_demand,
                    "supply_tco2": annual_supply,
                    "offered_for_sale_tco2": annual_offered_for_sale_tco2,
                    "strategic_storage_tco2": annual_strategic_storage_tco2,
                    "scarcity_metric": annual_scarcity,
                    "reserve_released_tco2": annual_reserve_released,
                    "reserve_absorbed_tco2": annual_reserve_absorbed,
                    "reserve_cancelled_tco2": annual_reserve_cancelled_tco2,
                    "reserve_bank_tco2": reserve_bank_after_cancellation_tco2,
                    "oversupply_withdrawn_tco2": oversupply_withdrawn_tco2,
                    "bsr_demand_to_supply": bsr_demand_to_supply,
                    "government_auction_volume_tco2": annual_government_auction_volume_tco2,
                    "government_auction_revenue_usd": annual_government_auction_revenue_usd,
                    "issuance_total_tco2": annual_issuance_total_tco2,
                    "issuance_ceiling_tco2": annual_issuance_ceiling_tco2,
                    "maximum_allowance_tco2": maximum_allowance_tco2_region,
                    "issuance_scale": (
                        annual_issuance_total_tco2 /
                        max(annual_issuance_ceiling_tco2, 1e-9)
                    ),
                    "compliance_cost_actual_usd": region_compliance_cost_actual_usd,
                    "compliance_cost_no_trade_usd": region_compliance_cost_no_trade_usd,
                    "compliance_cost_saving_usd": compliance_cost_saving_usd_region,
                    "compliance_cost_saving_share": compliance_cost_saving_share_region,
                    "behavioral_learning_enabled": 1 if self.enable_behavioral_learning else 0,
                    "behavioral_rule": behavioral_rule,
                    "behavioral_weight_adaptive": _to_float(behavioral_weights.get("adaptive")),
                    "behavioral_weight_anchor": _to_float(behavioral_weights.get("anchor")),
                    "behavioral_weight_trend": _to_float(behavioral_weights.get("trend")),
                    "behavioral_weight_mean_revert": _to_float(behavioral_weights.get("mean_revert")),
                    "behavioral_forecast_adaptive_usd_tco2": _to_float(behavioral_forecasts.get("adaptive")),
                    "behavioral_forecast_anchor_usd_tco2": _to_float(behavioral_forecasts.get("anchor")),
                    "behavioral_forecast_trend_usd_tco2": _to_float(behavioral_forecasts.get("trend")),
                    "behavioral_forecast_mean_revert_usd_tco2": _to_float(behavioral_forecasts.get("mean_revert")),
                    "psam_bank_tco2": annual_psam_bank_tco2_sum,
                    "scope": ",".join(sorted(self._carbon_market_engine.scope_for_year(self.year))),
                }
            )

        credits_available_end_tco2 = self._available_carbon_credits_tco2(
            self.year)
        self._carbon_credit_rows.append(
            {
                "year": self.year,
                "row_type": "annual_summary",
                "policy_phase": current_phase,
                "credits_allowed_for_compliance": 1 if credits_allowed_this_year else 0,
                "issued_tco2": carbon_credit_issued_tco2,
                "used_tco2": carbon_credit_used_tco2_year,
                "compliance_cost_usd": carbon_credit_cost_usd_year,
                "available_start_tco2": credits_available_start_tco2,
                "available_end_tco2": credits_available_end_tco2,
            }
        )

        # Route all carbon-credit compliance payments into transition-fund inflow.
        carbon_credit_sale_revenue_usd = max(0.0, year_credit_cost_usd)
        annual_government_revenue_usd += carbon_credit_sale_revenue_usd
        self._carbon_credit_rows.append(
            {
                "year": self.year,
                "row_type": "transition_fund_credit_revenue",
                "policy_phase": current_phase,
                "credit_sale_revenue_usd": carbon_credit_sale_revenue_usd,
            }
        )

        self._government_transition_fund_inflow_usd_by_year[self.year] = annual_government_revenue_usd
        self._government_transition_fund_balance_usd += annual_government_revenue_usd
        compliance_cost_saving_usd = year_compliance_cost_no_trade_usd - \
            year_compliance_cost_actual_usd
        expired_allowance_tco2 = _to_float(
            self._allowance_expired_tco2_by_year.get(self.year, 0.0))
        self._carbon_compliance_summary_by_year[self.year] = {
            "covered_emission_tco2": year_covered_emission_tco2,
            "compliance_gap_tco2": year_compliance_gap_tco2,
            "allowance_expired_tco2": expired_allowance_tco2,
            "carbon_credit_used_tco2": year_credit_used_tco2,
            "carbon_credit_cost_usd": year_credit_cost_usd,
            "carbon_credit_sale_to_transition_fund_usd": carbon_credit_sale_revenue_usd,
            "compliance_cost_actual_usd": year_compliance_cost_actual_usd,
            "compliance_cost_no_trade_usd": year_compliance_cost_no_trade_usd,
            "compliance_cost_saving_usd": compliance_cost_saving_usd,
            "compliance_cost_saving_share": (
                compliance_cost_saving_usd / year_compliance_cost_no_trade_usd
                if year_compliance_cost_no_trade_usd > 0.0
                else 0.0
            ),
            "bsr_demand_to_supply": (
                year_demand_tco2 / max(year_supply_tco2, 1e-9)
                if year_demand_tco2 > 0.0
                else 0.0
            ),
            "demand_tco2": year_demand_tco2,
            "supply_tco2": year_supply_tco2,
            "offered_for_sale_tco2": year_offered_for_sale_tco2,
            "strategic_storage_tco2": year_strategic_storage_tco2,
        }

    def _compute_economic_impact(self) -> None:
        """Compute regional cost environment and macro IO impact."""
        has_industry_value = any(
            r.industry_value is not None for r in self.regions)
        has_services_value = any(
            r.services_value is not None for r in self.regions)
        self.Industry = (
            sum(_value_for_year(r.industry_value, self.year)
                for r in self.regions)
            if has_industry_value
            else sum(_value_for_year(r.RIndustrial_demand, self.year) for r in self.regions)
        )
        self.Services = (
            sum(_value_for_year(r.services_value, self.year)
                for r in self.regions)
            if has_services_value
            else sum(_value_for_year(r.RCommercial_demand, self.year) for r in self.regions)
        )
        capacity_index: dict[tuple[int, int, int, int], float] = {}
        pp_index: dict[tuple[int, int, int, int], PowerPlantAgent] = {}
        for pp in self.power_plants:
            if (
                pp.PPRegion is None
                or pp.PPCode is None
                or pp.PPOwner is None
                or pp.PPYear is None
            ):
                continue
            key = (pp.PPRegion, pp.PPCode, pp.PPOwner, pp.PPYear)
            capacity_index[key] = capacity_index.get(
                key, 0.0) + _to_float(pp.PPCapacity)
            pp_index.setdefault(key, pp)

        pending_retire_candidates_by_region: dict[int, list[dict[str, Any]]] = {
        }
        region_unserved_share_by_code: dict[int, float] = {}
        region_new_re_generation_mwh_by_code: dict[int, float] = {}
        region_coal_credit_revenue_usd: dict[int, float] = {}
        region_peak_mw_by_code: dict[int, float] = {}
        year_generator_loss_midr = 0.0
        year_offtaker_loss_midr = 0.0
        year_policy_retired_capacity_mw = 0.0
        year_policy_retired_count = 0

        def reliability_policy_floor(region_code: int) -> float | None:
            if region_code == 4:
                return 30.0
            if region_code in {1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}:
                return 35.0
            return None

        def reliability_group(region_code: int) -> str:
            if region_code == 4:
                return "Java-Madura-Bali"
            if region_code in {1, 2, 3, 5, 6, 7, 8, 9}:
                return "Outside Java-Bali"
            if region_code in {10, 11, 12, 13, 14, 15}:
                return "Eastern Indonesia"
            return "Unspecified"

        def firm_capacity_credit(pp_code: int) -> float:
            # RM firm-credit guidance: PLTB gets 10% nameplate; PLTS gets 0%.
            if pp_code == 7:  # PLTB (wind)
                return 0.10
            if pp_code == 10:  # PLTS (solar)
                return 0.0
            return 1.0

        def reserve_margin_percent(firm_capacity_mw: float, peak_mw: float) -> float:
            if peak_mw <= 0.0:
                return 0.0
            return ((firm_capacity_mw - peak_mw) / peak_mw) * 100.0

        def lolp_proxy_percent(rm: float, floor: float | None, group: str) -> float:
            base_floor = floor if floor is not None else 35.0
            derating_penalty = 0.0
            if group == "Outside Java-Bali":
                derating_penalty = 3.0
            elif group == "Eastern Indonesia":
                derating_penalty = 6.0
            effective_rm = rm - derating_penalty
            return max(0.01, min(10.0, 0.274 * math.exp((base_floor - effective_rm) / 10.0)))

        for region in self.regions:
            if region.region_code is None or region.RYear != self.year:
                continue

            region.RInvestment_value = [0.0 for _ in range(11)]
            region.RInterestPayment = 0.0

            for key, pp in pp_index.items():
                region_code, code, owner, year = key
                if region_code != region.region_code:
                    continue
                if self.emission_constraint and self.year >= 2016 and pp.PPActive != 1:
                    continue
                if year <= 2010:
                    continue

                capacity = capacity_index.get(key, 0.0)
                prev_capacity = capacity_index.get(
                    (region_code, code, owner, year - 1), 0.0)
                capacity_growth = capacity - prev_capacity
                if capacity_growth <= 0:
                    continue

                construction_period = int(_to_float(pp.PPConstruction_Period))
                if construction_period <= 0:
                    continue

                start_year = year - construction_period
                profile = (
                    self.ConstructionCostProfile[code - 1]
                    if 1 <= code <= len(self.ConstructionCostProfile)
                    else [100]
                )

                # Parity with incremental build accounting: distribute only added capacity.
                investment_value = _to_float(
                    pp.PPCapital_Cost) * capacity_growth / 1000.0
                interest_schedule = _interest_schedule(
                    price=_to_float(pp.PPCapital_Cost),
                    capital_subsidy=self.IPP_CapSubsidy,
                    interest_subsidy=self.IPP_InterestSubsidy,
                    capacity=capacity_growth,
                    loan_period=self.IPP_LoanPeriod,
                    life_time=int(_to_float(pp.PPLifetime)),
                    construction_period=construction_period,
                    code=code,
                    model=self,
                )
                pp.PPInterestPayment = interest_schedule
                pp.nl["PPInterestPayment"] = interest_schedule

                if start_year <= self.year < year:
                    index = self.year - start_year
                    if 0 <= index < len(profile):
                        share = profile[index] / 100.0
                        region.RInvestment_value[code -
                                                 1] += share * investment_value
                    if index < len(interest_schedule):
                        region.RInterestPayment += interest_schedule[index] / 1_000_000.0
                elif self.year >= year:
                    index = construction_period + (self.year - year)
                    if index < len(interest_schedule):
                        region.RInterestPayment += interest_schedule[index] / 1_000_000.0

            pps = _pps_for_cost(
                self.power_plants,
                region_code=region.region_code,
                year=self.year,
                emission_constraint=self.emission_constraint,
                model=self,
            )

            total_demand = _to_float(region.RTotal_demand)
            if self.year <= 2016:
                if total_demand > 0:
                    region.RProd_reserves = (
                        sum(_to_float(pp.PPMinProduction) for pp in pps)
                        / (total_demand * 1000.0 / 365.0)
                    )
                else:
                    region.RProd_reserves = 0.0

            region.RTotal_production = sum(
                (
                    _to_float(pp.PPPeak_Production)
                    + _to_float(pp.PPCycle_Production)
                    + _to_float(pp.PPBase_Production)
                )
                * 365.0
                / 1000.0
                for pp in pps
            )

            region.RTotalFixCost = sum(
                _to_float(pp.PPCapacity) *
                _to_float(pp.PPFixOM_Cost) / 1_000_000.0
                for pp in pps
                if pp.PPOwner == 0
            )
            base_electricity_cost_midr = sum(
                (
                    _to_float(pp.PPPeak_Production)
                    + _to_float(pp.PPCycle_Production)
                    + _to_float(pp.PPBase_Production)
                )
                * (
                    _to_float(pp.PPFuel_Cost)
                    + _to_float(pp.PPVarOM_Cost)
                    + _to_float(pp.PPRent_Cost)
                )
                * 365.0
                / 1_000_000.0
                for pp in pps
            )
            fx_rate = self._fx_rate_idr_per_usd(self.year)
            region_carbon_net_midr = sum(
                (
                    _to_float(pp.PPCarbonPayment_USD)
                    - _to_float(pp.PPCarbonRevenue_USD)
                    + _to_float(pp.PPCarbonPenalty_USD)
                )
                * fx_rate
                / 1_000_000.0
                for pp in pps
            )
            if self.enable_regulated_passthrough_friction and self.carbon_policy_active:
                allowed_share = _clamp_float(
                    (max(0.0, _to_float(self.Inflation)) / 100.0) *
                    self.passthrough_inflation_link,
                    0.0,
                    self.passthrough_max_adjustment_share,
                )
                allowed_increment_midr = base_electricity_cost_midr * allowed_share
                if region_carbon_net_midr > 0.0:
                    recovered_carbon_midr = min(
                        region_carbon_net_midr, allowed_increment_midr)
                    unrecovered_carbon_midr = max(
                        0.0, region_carbon_net_midr - recovered_carbon_midr)
                else:
                    recovered_carbon_midr = region_carbon_net_midr
                    unrecovered_carbon_midr = 0.0
            else:
                recovered_carbon_midr = region_carbon_net_midr
                unrecovered_carbon_midr = 0.0

            generator_loss_midr = unrecovered_carbon_midr * \
                self.passthrough_generator_loss_share
            offtaker_loss_midr = unrecovered_carbon_midr - generator_loss_midr
            year_generator_loss_midr += generator_loss_midr
            year_offtaker_loss_midr += offtaker_loss_midr

            region.RElectricityCost = base_electricity_cost_midr + recovered_carbon_midr
            region.RTotalCost = _to_float(
                region.RElectricityCost) + _to_float(region.RTotalFixCost)
            if _to_float(region.RTotal_production) > 0:
                region.RSupplyCost = (
                    _to_float(region.RTotalCost) * 1000.0 /
                    _to_float(region.RTotal_production)
                )
            else:
                region.RSupplyCost = 0.0

            region.nl["RProd-reserves"] = region.RProd_reserves
            region.nl["RTotal-production"] = region.RTotal_production
            region.nl["RTotalFixCost"] = region.RTotalFixCost
            region.nl["RElectricityCost"] = region.RElectricityCost
            region.nl["RTotalCost"] = region.RTotalCost
            region.nl["RSupplyCost"] = region.RSupplyCost
            region.nl["RCarbonNetCost"] = region_carbon_net_midr
            region.nl["RCarbonRecoveredInTariff"] = recovered_carbon_midr
            region.nl["RCarbonUnrecovered"] = unrecovered_carbon_midr
            region.nl["RGeneratorCarbonLoss"] = generator_loss_midr
            region.nl["ROfftakerCarbonLoss"] = offtaker_loss_midr

            # Supply by tech and ownership (lists length 11)
            r_supply_pln: list[float] = []
            r_supply_ipp: list[float] = []
            r_supply_rent: list[float] = []
            r_supply_peak: list[float] = []
            r_supply_cycle: list[float] = []
            r_supply_base: list[float] = []
            r_supply: list[float] = []
            r_final_demand: list[float] = []

            for code in range(1, 12):
                pp_code = [pp for pp in pps if pp.PPCode == code]
                r_supply_pln.append(
                    sum(
                        (
                            _to_float(pp.PPPeak_Production)
                            + _to_float(pp.PPCycle_Production)
                            + _to_float(pp.PPBase_Production)
                        )
                        * 365.0
                        / 1000.0
                        for pp in pp_code
                        if pp.PPOwner == 0
                    )
                )
                r_supply_ipp.append(
                    sum(
                        (
                            _to_float(pp.PPPeak_Production)
                            + _to_float(pp.PPCycle_Production)
                            + _to_float(pp.PPBase_Production)
                        )
                        * 365.0
                        / 1000.0
                        for pp in pp_code
                        if pp.PPOwner == 1
                    )
                )
                r_supply_rent.append(
                    sum(
                        (
                            _to_float(pp.PPPeak_Production)
                            + _to_float(pp.PPCycle_Production)
                            + _to_float(pp.PPBase_Production)
                        )
                        * 365.0
                        / 1000.0
                        for pp in pp_code
                        if pp.PPOwner == 2
                    )
                )
                r_supply_peak.append(
                    sum(_to_float(pp.PPPeak_Production) *
                        365.0 / 1000.0 for pp in pp_code)
                )
                r_supply_cycle.append(
                    sum(_to_float(pp.PPCycle_Production)
                        * 365.0 / 1000.0 for pp in pp_code)
                )
                r_supply_base.append(
                    sum(_to_float(pp.PPBase_Production) *
                        365.0 / 1000.0 for pp in pp_code)
                )
                r_supply.append(
                    sum(
                        (
                            _to_float(pp.PPPeak_Production)
                            + _to_float(pp.PPCycle_Production)
                            + _to_float(pp.PPBase_Production)
                        )
                        * 365.0
                        / 1000.0
                        for pp in pp_code
                    )
                )
                final_demand = sum(
                    (
                        _to_float(pp.PPPeak_Production)
                        + _to_float(pp.PPCycle_Production)
                        + _to_float(pp.PPBase_Production)
                    )
                    * (
                        _to_float(pp.PPFuel_Cost)
                        + _to_float(pp.PPVarOM_Cost)
                        + _to_float(pp.PPRent_Cost)
                    )
                    * 365.0
                    / 1_000_000.0
                    for pp in pp_code
                ) + sum(
                    _to_float(pp.PPCapacity) *
                    _to_float(pp.PPFixOM_Cost) / 1_000_000.0
                    for pp in pp_code
                    if pp.PPOwner == 0
                )
                r_final_demand.append(final_demand)

            region.RSupply_PLN = r_supply_pln
            region.RSupply_IPP = r_supply_ipp
            region.RSupply_Rent = r_supply_rent
            region.RSupply_peak = r_supply_peak
            region.RSupply_cycle = r_supply_cycle
            region.RSupply_base = r_supply_base
            region.RSupply = r_supply
            region.RFinalDemand = r_final_demand

            region.nl["RSupply-PLN"] = r_supply_pln
            region.nl["RSupply-IPP"] = r_supply_ipp
            region.nl["RSupply-Rent"] = r_supply_rent
            region.nl["RSupply-peak"] = r_supply_peak
            region.nl["RSupply-cycle"] = r_supply_cycle
            region.nl["RSupply-base"] = r_supply_base
            region.nl["RSupply"] = r_supply
            region.nl["RFinalDemand"] = r_final_demand

            region.nl["RInterestPayment"] = region.RInterestPayment
            region.nl["RInvestment-value"] = region.RInvestment_value
            unserved_mwh_day = (
                max(0.0, _to_float(region.Unserved_PeakDemand)) *
                _to_float(self.Peak_Period)
                + max(0.0, _to_float(region.Unserved_CycleDemand)) *
                max(0.0, _to_float(region.Cycle_Period))
                + max(0.0, _to_float(region.Unserved_BaseDemand)) * max(0.0,
                                                                        _to_float(self.Base_Period) - _to_float(region.Cycle_Period))
            )
            region_unserved_share = (
                unserved_mwh_day /
                max(1e-9, _to_float(region.daily_total_demand))
                if _to_float(region.daily_total_demand) > 0.0
                else 0.0
            )
            region_unserved_share_by_code[_safe_int(
                region.region_code)] = region_unserved_share
            region_peak_mw_by_code[_safe_int(region.region_code)] = max(
                0.0, _to_float(region.RPeak_final))

            positive_carbon_midr_by_uid: dict[int, float] = {}
            for pp in pps:
                carbon_net_midr = (
                    (
                        _to_float(pp.PPCarbonPayment_USD)
                        - _to_float(pp.PPCarbonRevenue_USD)
                        + _to_float(pp.PPCarbonPenalty_USD)
                    )
                    * fx_rate
                    / 1_000_000.0
                )
                if carbon_net_midr > 0.0:
                    positive_carbon_midr_by_uid[pp.unique_id] = carbon_net_midr
            total_positive_carbon_midr = sum(
                positive_carbon_midr_by_uid.values())
            renewable_codes = {4, 5, 6, 7, 8, 9, 10}
            fossil_codes = {1, 2, 3, 11}
            region_candidates = pending_retire_candidates_by_region.setdefault(
                _safe_int(region.region_code), [])
            for pp in pps:
                generation_mwh_year = (
                    max(0.0, _to_float(pp.PPPeak_Production))
                    + max(0.0, _to_float(pp.PPCycle_Production))
                    + max(0.0, _to_float(pp.PPBase_Production))
                ) * 365.0
                noncarbon_cost_midr = (
                    generation_mwh_year
                    * (
                        _to_float(pp.PPFuel_Cost)
                        + _to_float(pp.PPVarOM_Cost)
                        + _to_float(pp.PPRent_Cost)
                    )
                    / 1_000_000.0
                )
                if _safe_int(pp.PPOwner) == 0:
                    noncarbon_cost_midr += (
                        _to_float(pp.PPCapacity) *
                        _to_float(pp.PPFixOM_Cost) / 1_000_000.0
                    )
                carbon_net_midr = (
                    (
                        _to_float(pp.PPCarbonPayment_USD)
                        - _to_float(pp.PPCarbonRevenue_USD)
                        + _to_float(pp.PPCarbonPenalty_USD)
                    )
                    * fx_rate
                    / 1_000_000.0
                )
                if total_positive_carbon_midr > 1e-9 and carbon_net_midr > 0.0:
                    share = carbon_net_midr / total_positive_carbon_midr
                    recovered_alloc_midr = max(
                        0.0, recovered_carbon_midr) * share
                    generator_loss_alloc_midr = generator_loss_midr * share
                else:
                    recovered_alloc_midr = 0.0
                    generator_loss_alloc_midr = 0.0
                if carbon_net_midr > 0.0:
                    plant_carbon_burden_midr = max(
                        0.0, carbon_net_midr - recovered_alloc_midr)
                    plant_carbon_burden_midr = generator_loss_alloc_midr if plant_carbon_burden_midr > 0.0 else 0.0
                else:
                    # Net seller / credit-revenue positions reduce operating burden.
                    plant_carbon_burden_midr = carbon_net_midr
                implied_revenue_midr = generation_mwh_year * \
                    _to_float(region.RSupplyCost) / 1_000_000.0
                operating_margin_midr = implied_revenue_midr - \
                    noncarbon_cost_midr - plant_carbon_burden_midr

                pp_code = _safe_int(pp.PPCode)
                is_fossil = pp_code in fossil_codes
                is_renewable = pp_code in renewable_codes
                if is_renewable and _safe_int(pp.PPYear) == self.year:
                    region_new_re_generation_mwh_by_code[_safe_int(region.region_code)] = (
                        _to_float(region_new_re_generation_mwh_by_code.get(
                            _safe_int(region.region_code), 0.0))
                        + generation_mwh_year
                    )

                prev_neg = _safe_int(
                    self._pp_consecutive_negative_margin_years_by_uid.get(pp.unique_id, 0))
                if is_fossil and generation_mwh_year > 0.0 and operating_margin_midr < 0.0:
                    neg_years = prev_neg + 1
                    self._pp_cumulative_unrecovered_loss_midr_by_uid[pp.unique_id] = (
                        _to_float(self._pp_cumulative_unrecovered_loss_midr_by_uid.get(
                            pp.unique_id, 0.0))
                        + abs(operating_margin_midr)
                    )
                else:
                    neg_years = 0 if is_fossil else prev_neg
                self._pp_consecutive_negative_margin_years_by_uid[pp.unique_id] = neg_years

                commissioning_year = _safe_int(pp.PPYear)
                age_years = max(
                    0, int(self.year) - commissioning_year) if commissioning_year > 0 else 0
                plant_lifetime_years = _safe_int(getattr(pp, "PPLifetime", 0))
                min_age_required_years = self.retirement_min_age_years
                retirement_age_fallback_used = 0
                if self.retirement_min_age_mode == "lifetime":
                    if plant_lifetime_years > 0:
                        min_age_required_years = plant_lifetime_years
                    else:
                        retirement_age_fallback_used = 1
                eligible_for_policy_retire = (
                    self.enable_profitability_retirement
                    and is_fossil
                    and generation_mwh_year > 0.0
                    and age_years >= min_age_required_years
                    and neg_years >= self.retirement_negative_margin_years
                    and pp.unique_id not in self._pp_forced_retirement_year_by_uid
                )
                if eligible_for_policy_retire:
                    region_candidates.append(
                        {
                            "pp": pp,
                            "margin_midr": operating_margin_midr,
                            "capacity_mw": _to_float(pp.PPCapacity),
                            "generation_mwh_year": generation_mwh_year,
                            "age_years": age_years,
                            "plant_lifetime_years": plant_lifetime_years,
                            "min_age_required_years": min_age_required_years,
                            "retirement_age_fallback_used": retirement_age_fallback_used,
                            "consecutive_negative_margin_years": neg_years,
                            "pp_code": pp_code,
                        }
                    )

                pp.nl["PPOperatingMargin_MIDR"] = operating_margin_midr
                pp.nl["PPOperatingMargin_USD"] = operating_margin_midr * \
                    1_000_000.0 / max(fx_rate, 1e-9)
                pp.nl["PPConsecutiveNegativeMarginYears"] = neg_years
                pp.nl["PPPolicyRetirementEligible"] = 1 if eligible_for_policy_retire else 0
                pp.nl["PPUnrecoveredCarbonLoss_MIDR"] = generator_loss_alloc_midr
                pp.nl["PPCarbonBurdenForMargin_MIDR"] = plant_carbon_burden_midr
                self._plant_profitability_rows.append(
                    {
                        "year": self.year,
                        "region_code": _safe_int(region.region_code),
                        "pp_uid": pp.unique_id,
                        "PPPowerPlantName": getattr(pp, "PPPowerPlantName", None),
                        "PPL3Machine": getattr(pp, "PPL3Machine", None),
                        "pp_code": pp_code,
                        "generation_mwh_year": generation_mwh_year,
                        "implied_revenue_midr": implied_revenue_midr,
                        "noncarbon_cost_midr": noncarbon_cost_midr,
                        "carbon_net_midr": carbon_net_midr,
                        "recovered_carbon_alloc_midr": recovered_alloc_midr,
                        "unrecovered_carbon_alloc_midr": generator_loss_alloc_midr,
                        "operating_margin_midr": operating_margin_midr,
                        "operating_margin_usd": operating_margin_midr * 1_000_000.0 / max(fx_rate, 1e-9),
                        "consecutive_negative_margin_years": neg_years,
                        "cumulative_loss_midr": _to_float(
                            self._pp_cumulative_unrecovered_loss_midr_by_uid.get(
                                pp.unique_id, 0.0)
                        ),
                        "age_years": age_years,
                        "plant_lifetime_years": plant_lifetime_years,
                        "retirement_min_age_mode": self.retirement_min_age_mode,
                        "retirement_min_age_required_years": min_age_required_years,
                        "retirement_age_fallback_used": retirement_age_fallback_used,
                        "is_fossil": 1 if is_fossil else 0,
                        "policy_retirement_eligible": 1 if eligible_for_policy_retire else 0,
                    }
                )

        for region_code, candidates in pending_retire_candidates_by_region.items():
            if not candidates:
                continue
            renewable_codes = {4, 5, 6, 7, 8, 9, 10}
            region_obj = next(
                (
                    r
                    for r in self.regions
                    if _safe_int(r.region_code) == region_code and _safe_int(r.RYear) == self.year
                ),
                None,
            )
            if region_obj is None:
                continue
            region_name = str(getattr(region_obj, "region_name", "") or "")
            unserved_share = _to_float(
                region_unserved_share_by_code.get(region_code, 0.0))
            peak_mw = _to_float(region_peak_mw_by_code.get(region_code, 0.0))
            floor = reliability_policy_floor(region_code)
            group = reliability_group(region_code)
            dispatch_pool = _pps_for_dispatch(
                self.power_plants,
                region_code=region_code,
                year=self.year,
                emission_constraint=self.emission_constraint,
                model=self,
            )
            active_firm_capacity_by_uid = {
                pp.unique_id: (
                    max(0.0, _to_float(pp.PPCapacity))
                    * firm_capacity_credit(_safe_int(pp.PPCode))
                )
                for pp in dispatch_pool
            }
            firm_total_pre_mw = sum(active_firm_capacity_by_uid.values())
            largest_firm_pre_mw = max(
                active_firm_capacity_by_uid.values(), default=0.0)
            rm_pre = reserve_margin_percent(firm_total_pre_mw, peak_mw)
            lolp_pre = lolp_proxy_percent(rm_pre, floor, group)
            n_minus_1_pre_mw = (firm_total_pre_mw -
                                largest_firm_pre_mw) - peak_mw
            reliability_pre_pass = (
                (floor is None or rm_pre >= floor)
                and (lolp_pre <= 0.274)
                and (n_minus_1_pre_mw >= 0.0)
            )
            # Legacy annual capacity cap is intentionally disabled for transition challenge mode.
            capacity_cap_mw = 0.0
            retired_uid_set: set[int] = set()

            def append_case(
                item: dict[str, Any],
                decision: str,
                *,
                reason: str,
                rm_after: float,
                lolp_after: float,
                n_minus_1_after: float,
                replacement_new_build_count: int = 0,
                replacement_new_generation_mwh: float = 0.0,
                replacement_new_renewable_mwh: float = 0.0,
            ) -> None:
                pp = cast(PowerPlantAgent, item["pp"])
                self._retirement_case_rows.append(
                    {
                        "year": self.year,
                        "region_code": region_code,
                        "region_name": region_name,
                        "pp_uid": pp.unique_id,
                        "pp_name": getattr(pp, "PPPowerPlantName", None),
                        "machine_name": getattr(pp, "PPL3Machine", None),
                        "pp_code": _safe_int(item.get("pp_code", _to_float(pp.PPCode))),
                        "capacity_mw": max(0.0, _to_float(item.get("capacity_mw", _to_float(pp.PPCapacity)))),
                        "firm_capacity_mw": max(0.0, _to_float(active_firm_capacity_by_uid.get(pp.unique_id, 0.0))),
                        "generation_mwh_year": max(0.0, _to_float(item.get("generation_mwh_year"))),
                        "operating_margin_midr": _to_float(item.get("margin_midr")),
                        "age_years": _safe_int(item.get("age_years")),
                        "plant_lifetime_years": _safe_int(item.get("plant_lifetime_years")),
                        "retirement_min_age_mode": self.retirement_min_age_mode,
                        "retirement_min_age_required_years": _safe_int(item.get("min_age_required_years")),
                        "retirement_age_fallback_used": _safe_int(item.get("retirement_age_fallback_used")),
                        "consecutive_negative_margin_years": _safe_int(
                            item.get("consecutive_negative_margin_years")
                        ),
                        "region_unserved_share": unserved_share,
                        "capacity_cap_mw": capacity_cap_mw,
                        "decision": decision,
                        "reason": reason,
                        "rm_percent_pre": rm_pre,
                        "lolp_proxy_percent_pre": lolp_pre,
                        "n_minus_1_margin_mw_pre": n_minus_1_pre_mw,
                        "rm_percent_after": rm_after,
                        "lolp_proxy_percent_after": lolp_after,
                        "n_minus_1_margin_mw_after": n_minus_1_after,
                        "reliability_floor_percent": floor,
                        "reliability_group": group,
                        "replacement_plan_new_build_count": replacement_new_build_count,
                        "replacement_plan_new_generation_mwh": replacement_new_generation_mwh,
                        "replacement_plan_new_renewable_mwh": replacement_new_renewable_mwh,
                    }
                )

            if not reliability_pre_pass:
                for item in candidates:
                    append_case(
                        item,
                        "skipped",
                        reason="reliability_gate_precheck",
                        rm_after=rm_pre,
                        lolp_after=lolp_pre,
                        n_minus_1_after=n_minus_1_pre_mw,
                    )
                continue

            # Retire worst-performing units first (most negative margin).
            for item in sorted(candidates, key=lambda r: _to_float(r.get("margin_midr")), reverse=False):
                pp = cast(PowerPlantAgent, item["pp"])
                capacity_mw = max(0.0, _to_float(
                    item.get("capacity_mw", _to_float(pp.PPCapacity))))
                if capacity_mw <= 0.0:
                    append_case(
                        item,
                        "skipped",
                        reason="non_positive_capacity",
                        rm_after=rm_pre,
                        lolp_after=lolp_pre,
                        n_minus_1_after=n_minus_1_pre_mw,
                    )
                    continue

                candidate_uid = pp.unique_id
                remaining_firm_caps = [
                    cap
                    for uid, cap in active_firm_capacity_by_uid.items()
                    if uid not in retired_uid_set and uid != candidate_uid
                ]
                firm_after_mw = sum(remaining_firm_caps)
                largest_after_mw = max(remaining_firm_caps, default=0.0)
                rm_after = reserve_margin_percent(firm_after_mw, peak_mw)
                lolp_after = lolp_proxy_percent(rm_after, floor, group)
                n_minus_1_after_mw = (
                    firm_after_mw - largest_after_mw) - peak_mw
                reliability_after_pass = (
                    (floor is None or rm_after >= floor)
                    and (lolp_after <= 0.274)
                    and (n_minus_1_after_mw >= 0.0)
                )
                if not reliability_after_pass:
                    append_case(
                        item,
                        "skipped",
                        reason="reliability_gate_after_candidate",
                        rm_after=rm_after,
                        lolp_after=lolp_after,
                        n_minus_1_after=n_minus_1_after_mw,
                    )
                    continue

                # Transition challenge mode: require a same-year expansion plan to stay feasible
                # after removing the candidate unit.
                remaining_dispatch_pool = [
                    pp_dispatch
                    for pp_dispatch in dispatch_pool
                    if pp_dispatch.unique_id not in retired_uid_set and pp_dispatch.unique_id != candidate_uid
                ]
                replacement_plan = self._resolve_infeasible_with_new_build(
                    region_obj,
                    remaining_dispatch_pool,
                )
                if replacement_plan is None or not bool(replacement_plan.get("success")):
                    append_case(
                        item,
                        "skipped",
                        reason="replacement_plan_infeasible",
                        rm_after=rm_after,
                        lolp_after=lolp_after,
                        n_minus_1_after=n_minus_1_after_mw,
                    )
                    continue
                replacement_new_build_count = _safe_int(
                    replacement_plan.get("new_build_count"))
                replacement_new_generation_mwh = 0.0
                replacement_new_renewable_mwh = 0.0
                if replacement_new_build_count > 0:
                    dispatch_pps_planned = cast(
                        list[PowerPlantAgent],
                        replacement_plan.get("dispatch_pps", []),
                    )
                    new_pps_planned = dispatch_pps_planned[len(
                        remaining_dispatch_pool):]
                    replacement_new_generation_mwh = sum(
                        (
                            _to_float(new_pp.PPPeak_Production)
                            + _to_float(new_pp.PPCycle_Production)
                            + _to_float(new_pp.PPBase_Production)
                        )
                        * 365.0
                        for new_pp in new_pps_planned
                    )
                    replacement_new_renewable_mwh = sum(
                        (
                            _to_float(new_pp.PPPeak_Production)
                            + _to_float(new_pp.PPCycle_Production)
                            + _to_float(new_pp.PPBase_Production)
                        )
                        * 365.0
                        for new_pp in new_pps_planned
                        if _safe_int(new_pp.PPCode) in renewable_codes
                    )
                    if replacement_new_renewable_mwh > 0.0:
                        region_new_re_generation_mwh_by_code[region_code] = (
                            _to_float(region_new_re_generation_mwh_by_code.get(
                                region_code, 0.0))
                            + replacement_new_renewable_mwh
                        )
                self._pp_forced_retirement_year_by_uid[pp.unique_id] = self.year + 1
                pp.nl["PPForcedRetirementYear"] = self.year + 1
                pp.nl["PPRetiredByPolicy"] = 1
                retired_uid_set.add(candidate_uid)
                year_policy_retired_capacity_mw += capacity_mw
                year_policy_retired_count += 1
                append_case(
                    item,
                    "retired",
                    reason="profitability_retirement_rule_with_expansion_plan",
                    rm_after=rm_after,
                    lolp_after=lolp_after,
                    n_minus_1_after=n_minus_1_after_mw,
                    replacement_new_build_count=replacement_new_build_count,
                    replacement_new_generation_mwh=replacement_new_generation_mwh,
                    replacement_new_renewable_mwh=replacement_new_renewable_mwh,
                )
                if self.enable_coal_replacement_credits and _safe_int(pp.PPCode) == 1:
                    retired_generation_mwh = max(
                        0.0, _to_float(item.get("generation_mwh_year")))
                    ef_tco2_per_mwh = max(0.0, _to_float(pp.PPGHGOps) / 1000.0)
                    avoided_tco2 = retired_generation_mwh * ef_tco2_per_mwh * (
                        1.0 - self.replacement_credit_buffer_share
                    )
                    carbon_price_usd = max(
                        0.0,
                        _to_float(self._last_carbon_price_by_region.get(
                            region_code, self.config.price_floor)),
                    )
                    credit_revenue_usd = avoided_tco2 * carbon_price_usd * \
                        self.replacement_credit_price_capture
                    if credit_revenue_usd > 0.0:
                        region_coal_credit_revenue_usd[region_code] = (
                            _to_float(region_coal_credit_revenue_usd.get(
                                region_code, 0.0))
                            + credit_revenue_usd
                        )
                        self._government_transition_fund_balance_usd += credit_revenue_usd
                    self._replacement_energy_backlog_mwh_by_region[region_code] = (
                        _to_float(self._replacement_energy_backlog_mwh_by_region.get(
                            region_code, 0.0))
                        + retired_generation_mwh
                    )

        # codes 4..10 in 0-based indexing
        renewable_indices = (3, 4, 5, 6, 7, 8, 9)
        renewable_investment_need_midr = sum(
            _to_float(region.RInvestment_value[idx])
            for region in self.regions
            for idx in renewable_indices
            if region.RInvestment_value is not None and idx < len(region.RInvestment_value)
        )
        renewable_investment_need_usd = max(
            0.0,
            (renewable_investment_need_midr * 1_000_000.0) /
            max(self._fx_rate_idr_per_usd(self.year), 1e-9),
        )
        spend_usd = min(self._government_transition_fund_balance_usd,
                        renewable_investment_need_usd)
        self._government_transition_fund_balance_usd = max(
            0.0,
            self._government_transition_fund_balance_usd - spend_usd,
        )
        self._government_transition_need_usd_by_year[self.year] = renewable_investment_need_usd
        self._government_transition_fund_spend_usd_by_year[self.year] = spend_usd
        self._government_transition_fund_balance_usd_by_year[
            self.year] = self._government_transition_fund_balance_usd
        support_rate_next = (
            _clamp_float(spend_usd / renewable_investment_need_usd, 0.0, 1.0)
            * self.transition_fund_capex_support_max_share
            if renewable_investment_need_usd > 0.0
            else 0.0
        )
        self._transition_support_rate_by_year[self.year +
                                              1] = support_rate_next

        # Replacement backlog decays with newly-added renewable generation.
        for region_code, new_re_generation_mwh in region_new_re_generation_mwh_by_code.items():
            if new_re_generation_mwh <= 0.0:
                continue
            current_backlog = max(
                0.0,
                _to_float(self._replacement_energy_backlog_mwh_by_region.get(
                    region_code, 0.0)),
            )
            self._replacement_energy_backlog_mwh_by_region[region_code] = max(
                0.0,
                current_backlog - new_re_generation_mwh,
            )

        coal_credit_revenue_usd = sum(
            _to_float(v) for v in region_coal_credit_revenue_usd.values())
        self._government_transition_fund_inflow_usd_by_year[self.year] = (
            _to_float(
                self._government_transition_fund_inflow_usd_by_year.get(self.year, 0.0))
            + coal_credit_revenue_usd
        )
        self._coal_replacement_credit_revenue_usd_by_year[self.year] = coal_credit_revenue_usd
        self._generator_unrecovered_loss_midr_by_year[self.year] = year_generator_loss_midr
        self._offtaker_unrecovered_loss_midr_by_year[self.year] = year_offtaker_loss_midr
        self._policy_retired_capacity_mw_by_year[self.year] = year_policy_retired_capacity_mw
        self._policy_retired_count_by_year[self.year] = year_policy_retired_count
        self._replacement_backlog_mwh_by_year[self.year] = sum(
            max(0.0, _to_float(v)) for v in self._replacement_energy_backlog_mwh_by_region.values()
        )

        total_generation_mwh = sum(
            (
                max(0.0, _to_float(pp.PPPeak_Production))
                + max(0.0, _to_float(pp.PPCycle_Production))
                + max(0.0, _to_float(pp.PPBase_Production))
            )
            * 365.0
            for pp in self.power_plants
            if _safe_int(pp.PPYear) <= self.year
        )
        fossil_generation_mwh = sum(
            (
                max(0.0, _to_float(pp.PPPeak_Production))
                + max(0.0, _to_float(pp.PPCycle_Production))
                + max(0.0, _to_float(pp.PPBase_Production))
            )
            * 365.0
            for pp in self.power_plants
            if _safe_int(pp.PPCode) in {1, 2, 3, 11}
            and _safe_int(pp.PPYear) <= self.year
        )
        carbon_price_usd = _to_float(self._carbon_compliance_summary_by_year.get(
            self.year, {}).get("carbon_price_usd_tco2"))
        if carbon_price_usd <= 0.0:
            yearly_prices = [
                _to_float(r.get("clearing_price_usd_tco2"))
                for r in self._carbon_ledger_rows
                if _safe_int(r.get("year")) == self.year and str(r.get("row_type")) == "annual_summary"
            ]
            carbon_price_usd = float(
                np.mean(yearly_prices)) if yearly_prices else 0.0
        self._transition_chain_rows.append(
            {
                "year": self.year,
                "carbon_price_usd_tco2": carbon_price_usd,
                "generator_unrecovered_loss_midr": year_generator_loss_midr,
                "offtaker_unrecovered_loss_midr": year_offtaker_loss_midr,
                "policy_retired_capacity_mw": year_policy_retired_capacity_mw,
                "policy_retired_count": year_policy_retired_count,
                "coal_replacement_credit_revenue_usd": coal_credit_revenue_usd,
                "replacement_backlog_mwh": _to_float(self._replacement_backlog_mwh_by_year.get(self.year, 0.0)),
                "transition_fund_support_rate_next": support_rate_next,
                "fossil_generation_share": (
                    fossil_generation_mwh / total_generation_mwh if total_generation_mwh > 0.0 else 0.0
                ),
            }
        )

        macro = 0.0
        if self.enable_io_economic_impact:
            macro = _compute_macro_impact(
                self.regions,
                self.data.get("io_matrix", []),
                self.Industry,
                self.Services,
            )
        self.leconomic_impact.append(
            {"year": self.year, "macro_impact": macro})

    def _production_reserve_factor(self, region_code: int) -> float:
        """NetLogo-style production reserve draw from 2010-2016 history."""
        baseline = [
            _to_float(row.get("Production reserves"))
            for row in self._regional_output_rows
            if _safe_int(row.get("Region")) == region_code
            and 2010 <= _safe_int(row.get("year")) <= 2016
            and _to_float(row.get("Production reserves")) > 0
        ]
        if not baseline:
            return 1.0

        avg = sum(baseline) / len(baseline)
        min_v = min(baseline)
        max_v = max(baseline)
        if len(baseline) <= 1:
            return _clamp_float(avg, min_v, max_v)

        variance = sum((x - avg) ** 2 for x in baseline) / (len(baseline) - 1)
        std = math.sqrt(max(variance, 0.0))

        if self.stochastic_enabled and std > 0:
            draw = float(self.rng.normal(loc=avg, scale=std))
        else:
            draw = avg
        return _clamp_float(draw, min_v, max_v)

    def _record_outputs(self) -> None:
        year = self.year
        region_rows: list[dict[str, Any]] = []
        fx_rate = self._fx_rate_idr_per_usd(year)

        def list_item(values: list[float] | None, idx: int) -> float:
            if values is None or idx >= len(values):
                return 0.0
            return float(values[idx] or 0.0)

        def _identity(x: float) -> float:
            return x

        def _div_fx(x: float) -> float:
            return x / max(fx_rate, 1e-9)

        def _mul_fx(x: float) -> float:
            return x * fx_rate

        def _convert_series_like(value: Any, convert_fn: Callable[[float], float]) -> Any:
            if isinstance(value, list):
                typed_values = cast(list[Any], value)
                converted: list[float] = []
                for raw_item in typed_values:
                    converted.append(convert_fn(_to_float(raw_item)))
                return converted
            return convert_fn(_to_float(value))

        def _apply_currency_views(row: dict[str, Any]) -> None:
            snapshot = list(row.items())
            for key, value in snapshot:
                if "(million USD)" in key:
                    idr_key = key.replace("(million USD)", "(million IDR)")
                    disp_key = key.replace("USD", self.output_currency)
                    value_idr = _convert_series_like(value, _identity)
                    value_usd = _convert_series_like(value, _div_fx)
                    row[key] = value_usd
                    row[idr_key] = value_idr
                    if disp_key != key:
                        row[disp_key] = (
                            value_idr if self.output_currency == "IDR" else value_usd
                        )
                elif "(USD/MWh)" in key:
                    idr_key = key.replace("(USD/MWh)", "(IDR/MWh)")
                    disp_key = key.replace("USD", self.output_currency)
                    value_idr = _convert_series_like(value, _identity)
                    value_usd = _convert_series_like(value, _div_fx)
                    row[key] = value_usd
                    row[idr_key] = value_idr
                    if disp_key != key:
                        row[disp_key] = (
                            value_idr if self.output_currency == "IDR" else value_usd
                        )
                elif "(USD/tCO2)" in key:
                    idr_key = key.replace("(USD/tCO2)", "(IDR/tCO2)")
                    disp_key = key.replace("USD", self.output_currency)
                    value_usd = _convert_series_like(value, _identity)
                    value_idr = _convert_series_like(value, _mul_fx)
                    row[key] = value_usd
                    row[idr_key] = value_idr
                    if disp_key != key:
                        row[disp_key] = (
                            value_idr if self.output_currency == "IDR" else value_usd
                        )
                elif key.endswith("_USD_MWh") or key.endswith("_USD_MW") or key.endswith("_USD_kW"):
                    idr_key = (
                        key.replace("_USD_MWh", "_IDR_MWh")
                        .replace("_USD_MW", "_IDR_MW")
                        .replace("_USD_kW", "_IDR_kW")
                    )
                    disp_key = key.replace("USD", self.output_currency)
                    value_idr = _convert_series_like(value, _identity)
                    value_usd = _convert_series_like(value, _div_fx)
                    row[key] = value_usd
                    row[idr_key] = value_idr
                    if disp_key != key:
                        row[disp_key] = (
                            value_idr if self.output_currency == "IDR" else value_usd
                        )
                elif key.endswith("_million_USD"):
                    idr_key = key.replace("_million_USD", "_million_IDR")
                    disp_key = key.replace("USD", self.output_currency)
                    value_idr = _convert_series_like(value, _identity)
                    value_usd = _convert_series_like(value, _div_fx)
                    row[key] = value_usd
                    row[idr_key] = value_idr
                    if disp_key != key:
                        row[disp_key] = (
                            value_idr if self.output_currency == "IDR" else value_usd
                        )
                elif key.endswith("_series_USD"):
                    idr_key = key.replace("_series_USD", "_series_IDR")
                    disp_key = key.replace("USD", self.output_currency)
                    value_idr = _convert_series_like(value, _identity)
                    value_usd = _convert_series_like(value, _div_fx)
                    row[key] = value_usd
                    row[idr_key] = value_idr
                    if disp_key != key:
                        row[disp_key] = (
                            value_idr if self.output_currency == "IDR" else value_usd
                        )
                elif key == "DispatchCost_day_USD":
                    value_idr = _convert_series_like(value, _identity)
                    value_usd = _convert_series_like(value, _div_fx)
                    row[key] = value_usd
                    row["DispatchCost_day_IDR"] = value_idr
                    if self.output_currency == "IDR":
                        row["DispatchCost_day_display"] = value_idr
                    else:
                        row["DispatchCost_day_display"] = value_usd

        def pps_for_year() -> list[PowerPlantAgent]:
            if year <= 2016:
                return [
                    pp
                    for pp in self.power_plants
                    if pp.PPYear == year and _is_pp_within_operating_lifetime(pp, year, self)
                ]
            candidates = [
                pp
                for pp in self.power_plants
                if pp.PPYear is not None and 2016 <= pp.PPYear <= year
                and _is_pp_within_operating_lifetime(pp, year, self)
            ]
            if self.emission_constraint:
                return [pp for pp in candidates if pp.PPActive == 1]
            return candidates

        region_intensity_by_region: dict[int, float] = {}
        for region in self.regions:
            if region.RYear != year:
                continue

            pps_region = _pps_for_cost(
                self.power_plants,
                region_code=region.region_code or 0,
                year=year,
                emission_constraint=self.emission_constraint,
                model=self,
            )

            capacities = [
                sum(_to_float(pp.PPCapacity)
                    for pp in pps_region if pp.PPCode == code)
                for code in range(1, 12)
            ]
            region_prod_gwh = _to_float(region.RTotal_production)
            region_ops_kg = _to_float(region.RGHGOps)
            region_emission_intensity_tco2_mwh = (
                region_ops_kg / max(region_prod_gwh * 1_000_000.0, 1e-9)
                if region_prod_gwh > 0.0
                else 0.0
            )
            compliance_gap_region_tco2 = _to_float(
                region.nl.get("CarbonComplianceGap_tCO2"))

            row: dict[str, Any] = {
                "year": year,
                "Region": region.region_code,
                "Display currency": self.output_currency,
                "Dispatch feasible (0/1)": _to_float(region.nl.get("DispatchFeasible")),
                "Peak duration (hours)": _to_float(getattr(region, "RPeak_Period", self.Peak_Period)),
                "Cycle load duration (hours)": _to_float(region.Cycle_Period),
                "Re-Optimization iterations": _to_float(region.nl.get("ReoptIterations")),
                "New power plants built (count)": _to_float(region.nl.get("NewPlantBuilds")),
                "Optimised electricity production cost (million USD)": _to_float(region.ROptimisedCost),
                "Production reserves": _to_float(region.RProd_reserves),
                "Electricity production (GWh)": region_prod_gwh,
                "Electricity demand (GWh)": _to_float(region.RTotal_demand),
                "Unfulfilled demand (GWh)": max(
                    _to_float(region.RTotal_demand) -
                    _to_float(region.RTotal_production),
                    0.0,
                ),
                "Emissions from power plant operations (kg CO2e)": region_ops_kg,
                "Operational emission intensity (tCO2/MWh)": region_emission_intensity_tco2_mwh,
                "Operational emission intensity (kgCO2/MWh)": region_emission_intensity_tco2_mwh * 1000.0,
                "Fix costs (million USD)": _to_float(region.RTotalFixCost),
                "Variable costs (million USD)": _to_float(region.RElectricityCost),
                "Carbon net costs (million USD)": _to_float(region.nl.get("RCarbonNetCost")),
                "Carbon recovered in tariff (million USD)": _to_float(region.nl.get("RCarbonRecoveredInTariff")),
                "Carbon unrecovered (million USD)": _to_float(region.nl.get("RCarbonUnrecovered")),
                "Generator carbon loss (million USD)": _to_float(region.nl.get("RGeneratorCarbonLoss")),
                "Offtaker carbon loss (million USD)": _to_float(region.nl.get("ROfftakerCarbonLoss")),
                "Total production costs (million USD)": _to_float(region.RTotalCost),
                "Average electricity production (USD/MWh)": _to_float(region.RSupplyCost),
                "Carbon market price (USD/tCO2)": _to_float(region.nl.get("CarbonPrice")),
                "Carbon traded volume (tCO2)": _to_float(region.nl.get("CarbonTradedVolume")),
                "Carbon compliance gap (tCO2)": compliance_gap_region_tco2,
                "Electricity production for each PLN's power plant types (GWh)": region.RSupply_PLN,
                "Electricity production for each IPP's power plant types (GWh)": region.RSupply_IPP,
                "Electricity production for each rented power plant types (GWh)": region.RSupply_Rent,
                "Steam PP's production (GWh)": list_item(region.RSupply, 0),
                "PLTGU's production (GWh)": list_item(region.RSupply, 1),
                "PLTG's production (GWh)": list_item(region.RSupply, 2),
                "Geo PP's production (GWh)": list_item(region.RSupply, 3),
                "Hydro PP's production (GWh)": list_item(region.RSupply, 4),
                "MHP's production (GWh)": list_item(region.RSupply, 5),
                "Wind PP's production (GWh)": list_item(region.RSupply, 6),
                "WTE's production (GWh)": list_item(region.RSupply, 7),
                "Biomass PP's production (GWh)": list_item(region.RSupply, 8),
                "Solar PP' production (GWh)": list_item(region.RSupply, 9),
                "Oil PP's production (GWh)": list_item(region.RSupply, 10),
                "Interest Payment (million USD)": _to_float(region.RInterestPayment),
                "Investment values of each power plant types (million USD)": region.RInvestment_value,
                "Steam PP's production value (million USD)": list_item(region.RFinalDemand, 0),
                "PLTGU's production value (million USD)": list_item(region.RFinalDemand, 1),
                "PLTG's production value (million USD)": list_item(region.RFinalDemand, 2),
                "Geo PP's production value (million USD)": list_item(region.RFinalDemand, 3),
                "Hydro PP's production value (million USD)": list_item(region.RFinalDemand, 4),
                "MHP's production value (million USD)": list_item(region.RFinalDemand, 5),
                "Wind PP's production value (million USD)": list_item(region.RFinalDemand, 6),
                "WTE's production value (million USD)": list_item(region.RFinalDemand, 7),
                "Biomass PP's production value (million USD)": list_item(region.RFinalDemand, 8),
                "Solar PP' production value (million USD)": list_item(region.RFinalDemand, 9),
                "Oil PP's production value (million USD)": list_item(region.RFinalDemand, 10),
                "Steam PP's investment value (million USD)": list_item(region.RInvestment_value, 0),
                "PLTGU's investment value (million USD)": list_item(region.RInvestment_value, 1),
                "PLTG's investment value (million USD)": list_item(region.RInvestment_value, 2),
                "Geo PP's investment value (million USD)": list_item(region.RInvestment_value, 3),
                "Hydro PP's investment value (million USD)": list_item(region.RInvestment_value, 4),
                "MHP's investment value (million USD)": list_item(region.RInvestment_value, 5),
                "Wind PP's investment value (million USD)": list_item(region.RInvestment_value, 6),
                "WTE PP's investment value (million USD)": list_item(region.RInvestment_value, 7),
                "Biomass PP's investment value (million USD)": list_item(region.RInvestment_value, 8),
                "Solar PP' investment value (million USD)": list_item(region.RInvestment_value, 9),
                "Oil PP's investment value (million USD)": list_item(region.RInvestment_value, 10),
                "Steam PP capacity (MW)": capacities[0],
                "PLTGU capacity (MW)": capacities[1],
                "PLTG capacity (MW)": capacities[2],
                "Geo PP capacity (MW)": capacities[3],
                "Hydro PP capacity (MW)": capacities[4],
                "MHP capacity (MW)": capacities[5],
                "Wind PP capacity (MW)": capacities[6],
                "WTE PP capacity (MW)": capacities[7],
                "Biomass PP capacity (MW)": capacities[8],
                "Solar PP capacity (MW)": capacities[9],
                "Oil PP capacity (MW)": capacities[10],
                "Emission projection (kg CO2e)": _value_for_year(region.REmission, year),
                "Steam PP for peak load (GWh)": list_item(region.RSupply_peak, 0),
                "PLTGU for peak load (GWh)": list_item(region.RSupply_peak, 1),
                "PLTG for peak load (GWh)": list_item(region.RSupply_peak, 2),
                "Geo PP for peak load (GWh)": list_item(region.RSupply_peak, 3),
                "Hydro PP for peak load (GWh)": list_item(region.RSupply_peak, 4),
                "MHP PP for peak load (GWh)": list_item(region.RSupply_peak, 5),
                "Wind PP for peak load (GWh)": list_item(region.RSupply_peak, 6),
                "WTE PP for peak load (GWh)": list_item(region.RSupply_peak, 7),
                "Biomass PP for peak load (GWh)": list_item(region.RSupply_peak, 8),
                "Solar PP for peak load (GWh)": list_item(region.RSupply_peak, 9),
                "Oil PP for peak load (GWh)": list_item(region.RSupply_peak, 10),
                "Steam PP for cycle load (GWh)": list_item(region.RSupply_cycle, 0),
                "PLTGU for cycle load (GWh)": list_item(region.RSupply_cycle, 1),
                "PLTG for cycle load (GWh)": list_item(region.RSupply_cycle, 2),
                "Geo PP for cycle load (GWh)": list_item(region.RSupply_cycle, 3),
                "Hydro PP for cycle load (GWh)": list_item(region.RSupply_cycle, 4),
                "MHP PP for cycle load (GWh)": list_item(region.RSupply_cycle, 5),
                "Wind PP for cycle load (GWh)": list_item(region.RSupply_cycle, 6),
                "WTE PP for cycle load (GWh)": list_item(region.RSupply_cycle, 7),
                "Biomass PP for cycle load (GWh)": list_item(region.RSupply_cycle, 8),
                "Solar PP for cycle load (GWh)": list_item(region.RSupply_cycle, 9),
                "Oil PP for cycle load (GWh)": list_item(region.RSupply_cycle, 10),
                "Steam PP for base load (GWh)": list_item(region.RSupply_base, 0),
                "PLTGU for base load (GWh)": list_item(region.RSupply_base, 1),
                "PLTG for base load (GWh)": list_item(region.RSupply_base, 2),
                "Geo PP for base load (GWh)": list_item(region.RSupply_base, 3),
                "Hydro PP for base load (GWh)": list_item(region.RSupply_base, 4),
                "MHP PP for base load (GWh)": list_item(region.RSupply_base, 5),
                "Wind PP for base load (GWh)": list_item(region.RSupply_base, 6),
                "WTE PP for base load (GWh)": list_item(region.RSupply_base, 7),
                "Biomass PP for base load (GWh)": list_item(region.RSupply_base, 8),
                "Solar PP for base load (GWh)": list_item(region.RSupply_base, 9),
                "Oil PP for base load (GWh)": list_item(region.RSupply_base, 10),
            }
            if self.enable_construction_environmental_outputs:
                row["Emissions from power plant construction (kg CO2e)"] = _to_float(
                    region.RGHGCon)
                row["Steel uses in power plant construction (tonne)"] = _to_float(
                    region.RSteel)
                row["Aluminium uses in power plant construction (tonne)"] = _to_float(
                    region.RAluminium)
                row["Concrete uses in power plant construction (tonne)"] = _to_float(
                    region.RConcrete)
                row["Energy uses in power plant construction (GJ)"] = _to_float(
                    region.REnergy)
            _apply_currency_views(row)

            region_rows.append(row)
            region_intensity_by_region[_safe_int(
                region.region_code)] = region_emission_intensity_tco2_mwh

        self._regional_output_rows.extend(region_rows)
        self._regional_emission_intensity_tco2_mwh_by_year[year] = region_intensity_by_region

        # National aggregation
        regions_year = [r for r in self.regions if r.RYear == year]

        def mean(vals: list[float]) -> float:
            return sum(vals) / len(vals) if vals else 0.0

        avg_peak = mean(
            [_to_float(getattr(r, "RPeak_Period", self.Peak_Period)) for r in regions_year])
        avg_cycle = mean([_to_float(r.Cycle_Period) for r in regions_year])
        avg_reserves = mean([_to_float(r.RProd_reserves)
                            for r in regions_year])
        tr_total_prod = sum(_to_float(r.RTotal_production)
                            for r in regions_year)
        tr_total_cost = sum(_to_float(r.RTotalCost) for r in regions_year)
        total_ops_kg_national = sum(_to_float(r.RGHGOps) for r in regions_year)
        national_emission_intensity_tco2_mwh = (
            total_ops_kg_national / max(tr_total_prod * 1_000_000.0, 1e-9)
            if tr_total_prod > 0.0
            else 0.0
        )

        def sum_list(attr: str, idx: int) -> float:
            return sum(list_item(getattr(r, attr), idx) for r in regions_year)

        pps_nat = pps_for_year()
        capacities_nat = [
            sum(_to_float(pp.PPCapacity)
                for pp in pps_nat if pp.PPCode == code)
            for code in range(1, 12)
        ]

        macro = 0.0
        if self.leconomic_impact:
            last = self.leconomic_impact[-1]
            if last["year"] == year:
                macro = float(last["macro_impact"])

        national_row = {
            "year": year,
            "Display currency": self.output_currency,
            "System peak demand (MW)": sum(_to_float(r.RPeak_final) for r in regions_year),
            "System peak_period (MW)": sum(_to_float(r.RPeak_final) for r in regions_year),
            "System peak period (hours)": avg_peak,
            "Dispatch feasible regions (count)": sum(_to_float(r.nl.get("DispatchFeasible")) for r in regions_year),
            "Average peak load duration (hours)": avg_peak,
            "Average cycle load duration (hours)": avg_cycle,
            "Max re-optimization iterations": max(
                (_to_float(r.nl.get("ReoptIterations")) for r in regions_year),
                default=0.0,
            ),
            "New power plants built (count)": sum(
                _to_float(r.nl.get("NewPlantBuilds")) for r in regions_year
            ),
            "Optimised electricity production cost (million USD)": sum(_to_float(r.ROptimisedCost) for r in regions_year),
            "Average production reserves": avg_reserves,
            "Electricity production (GWh)": tr_total_prod,
            "Electricity demand (GWh)": sum(_to_float(r.RTotal_demand) for r in regions_year),
            "Unfulfilled demand (GWh)": sum(
                max(_to_float(r.RTotal_demand) -
                    _to_float(r.RTotal_production), 0.0)
                for r in regions_year
            ),
            "Emissions from power plant operations (kg CO2e)": total_ops_kg_national,
            "Operational emission intensity (tCO2/MWh)": national_emission_intensity_tco2_mwh,
            "Operational emission intensity (kgCO2/MWh)": national_emission_intensity_tco2_mwh * 1000.0,
            "Fix costs (million USD)": sum(_to_float(r.RTotalFixCost) for r in regions_year),
            "Variable costs (million USD)": sum(_to_float(r.RElectricityCost) for r in regions_year),
            "Carbon net costs (million USD)": sum(_to_float(r.nl.get("RCarbonNetCost")) for r in regions_year),
            "Total production costs (million USD)": tr_total_cost,
            "Average electricity production (USD/MWh)": (tr_total_cost * 1000.0 / tr_total_prod) if tr_total_prod else 0.0,
            "Carbon market price (USD/tCO2)": (
                sum(_to_float(r.nl.get("CarbonPrice"))
                    for r in regions_year) / len(regions_year)
                if regions_year
                else 0.0
            ),
            "Carbon traded volume (tCO2)": sum(_to_float(r.nl.get("CarbonTradedVolume")) for r in regions_year),
            "Carbon compliance gap (tCO2)": sum(
                _to_float(r.nl.get("CarbonComplianceGap_tCO2")) for r in regions_year
            ),
            "Steam PP's production (GWh)": sum_list("RSupply", 0),
            "PLTGU's production (GWh)": sum_list("RSupply", 1),
            "PLTG's production (GWh)": sum_list("RSupply", 2),
            "Geo PP's production (GWh)": sum_list("RSupply", 3),
            "Hydro PP's production (GWh)": sum_list("RSupply", 4),
            "MHP's production (GWh)": sum_list("RSupply", 5),
            "Wind PP's production (GWh)": sum_list("RSupply", 6),
            "WTE's production (GWh)": sum_list("RSupply", 7),
            "Biomass PP's production (GWh)": sum_list("RSupply", 8),
            "Solar PP' production (GWh)": sum_list("RSupply", 9),
            "Oil PP's production (GWh)": sum_list("RSupply", 10),
            "Interest Payment (million USD)": sum(_to_float(r.RInterestPayment) for r in regions_year),
            "Economic output (million USD)": macro,
            "Steam PP's production value (million USD)": sum_list("RFinalDemand", 0),
            "PLTGU's production value (million USD)": sum_list("RFinalDemand", 1),
            "PLTG's production value (million USD)": sum_list("RFinalDemand", 2),
            "Geo PP's production value (million USD)": sum_list("RFinalDemand", 3),
            "Hydro PP's production value (million USD)": sum_list("RFinalDemand", 4),
            "MHP's production value (million USD)": sum_list("RFinalDemand", 5),
            "Wind PP's production value (million USD)": sum_list("RFinalDemand", 6),
            "WTE's production value (million USD)": sum_list("RFinalDemand", 7),
            "Biomass's production value (million USD)": sum_list("RFinalDemand", 8),
            "Solar PP' production value (million USD)": sum_list("RFinalDemand", 9),
            "Oil PP's production value (million USD)": sum_list("RFinalDemand", 10),
            "Steam PP's investment value (million USD)": sum_list("RInvestment_value", 0),
            "PLTGU's investment value (million USD)": sum_list("RInvestment_value", 1),
            "PLTG's investment value (million USD)": sum_list("RInvestment_value", 2),
            "Geo PP's investment value (million USD)": sum_list("RInvestment_value", 3),
            "Hydro PP's investment value (million USD)": sum_list("RInvestment_value", 4),
            "MHP's investment value (million USD)": sum_list("RInvestment_value", 5),
            "Wind PP's investment value (million USD)": sum_list("RInvestment_value", 6),
            "WTE's investment value (million USD)": sum_list("RInvestment_value", 7),
            "Biomass PP's investment value (million USD)": sum_list("RInvestment_value", 8),
            "Solar PP' investment value (million USD)": sum_list("RInvestment_value", 9),
            "Oil PP's investment value (million USD)": sum_list("RInvestment_value", 10),
            "Steam PP capacity (MW)": capacities_nat[0],
            "PLTGU capacity (MW)": capacities_nat[1],
            "PLTG capacity (MW)": capacities_nat[2],
            "Geo PP capacity (MW)": capacities_nat[3],
            "Hydro PP capacity (MW)": capacities_nat[4],
            "MHP capacity (MW)": capacities_nat[5],
            "Wind PP capacity (MW)": capacities_nat[6],
            "WTE PP capacity (MW)": capacities_nat[7],
            "Biomass PP capacity (MW)": capacities_nat[8],
            "Solar PP capacity (MW)": capacities_nat[9],
            "Oil PP capacity (MW)": capacities_nat[10],
            "Steam PP for peak load (GWh)": sum_list("RSupply_peak", 0),
            "PLTGU for peak load (GWh)": sum_list("RSupply_peak", 1),
            "PLTG for peak load (GWh)": sum_list("RSupply_peak", 2),
            "Geo PP for peak load (GWh)": sum_list("RSupply_peak", 3),
            "Hydro PP for peak load (GWh)": sum_list("RSupply_peak", 4),
            "MHP PP for peak load (GWh)": sum_list("RSupply_peak", 5),
            "Wind PP for peak load (GWh)": sum_list("RSupply_peak", 6),
            "WTE PP for peak load (GWh)": sum_list("RSupply_peak", 7),
            "Biomass PP for peak load (GWh)": sum_list("RSupply_peak", 8),
            "Solar PP for peak load (GWh)": sum_list("RSupply_peak", 9),
            "Oil PP for peak load (GWh)": sum_list("RSupply_peak", 10),
            "Steam PP for cycle load (GWh)": sum_list("RSupply_cycle", 0),
            "PLTGU for cycle load (GWh)": sum_list("RSupply_cycle", 1),
            "PLTG for cycle load (GWh)": sum_list("RSupply_cycle", 2),
            "Geo PP for cycle load (GWh)": sum_list("RSupply_cycle", 3),
            "Hydro PP for cycle load (GWh)": sum_list("RSupply_cycle", 4),
            "MHP PP for cycle load (GWh)": sum_list("RSupply_cycle", 5),
            "Wind PP for cycle load (GWh)": sum_list("RSupply_cycle", 6),
            "WTE PP for cycle load (GWh)": sum_list("RSupply_cycle", 7),
            "Biomass PP for cycle load (GWh)": sum_list("RSupply_cycle", 8),
            "Solar PP for cycle load (GWh)": sum_list("RSupply_cycle", 9),
            "Oil PP for cycle load (GWh)": sum_list("RSupply_cycle", 10),
            "Steam PP for base load (GWh)": sum_list("RSupply_base", 0),
            "PLTGU for base load (GWh)": sum_list("RSupply_base", 1),
            "PLTG for base load (GWh)": sum_list("RSupply_base", 2),
            "Geo PP for base load (GWh)": sum_list("RSupply_base", 3),
            "Hydro PP for base load (GWh)": sum_list("RSupply_base", 4),
            "MHP PP for base load (GWh)": sum_list("RSupply_base", 5),
            "Wind PP for base load (GWh)": sum_list("RSupply_base", 6),
            "WTE PP for base load (GWh)": sum_list("RSupply_base", 7),
            "Biomass PP for base load (GWh)": sum_list("RSupply_base", 8),
            "Solar PP for base load (GWh)": sum_list("RSupply_base", 9),
            "Oil PP for base load (GWh)": sum_list("RSupply_base", 10),
        }
        if self.enable_construction_environmental_outputs:
            national_row["Emissions from power plant construction (kg CO2e)"] = sum(
                _to_float(r.RGHGCon) for r in regions_year
            )
            national_row["Steel uses in power plant construction (tonne)"] = sum(
                _to_float(r.RSteel) for r in regions_year
            )
            national_row["Aluminium uses in power plant construction (tonne)"] = sum(
                _to_float(r.RAluminium) for r in regions_year
            )
            national_row["Concrete uses in power plant construction (tonne)"] = sum(
                _to_float(r.RConcrete) for r in regions_year
            )
            national_row["Energy uses in power plant construction (GJ)"] = sum(
                _to_float(r.REnergy) for r in regions_year
            )
        _apply_currency_views(national_row)

        self._national_output_rows.append(national_row)
        self._national_emission_intensity_tco2_mwh_by_year[year] = national_emission_intensity_tco2_mwh

        # Per-power-plant audit rows (yearly snapshot).
        def current_interest_payment_musd(pp: PowerPlantAgent) -> float:
            series = pp.PPInterestPayment
            if not isinstance(series, list) or not series:
                return 0.0
            construction_period = int(_to_float(pp.PPConstruction_Period))
            pp_year = _safe_int(pp.PPYear)
            start_year = pp_year - construction_period
            idx = year - start_year
            if 0 <= idx < len(series):
                return _to_float(series[idx]) / 1_000_000.0
            return 0.0

        pp_rows: list[dict[str, Any]] = []
        for pp in pps_nat:
            row_pp: dict[str, Any] = {
                "year": year,
                "PPRegion": pp.PPRegion,
                "PPYear": pp.PPYear,
                "PPCode": pp.PPCode,
                "PPOwner": pp.PPOwner,
                "PPActive": pp.PPActive,
                "PPCapacity_MW": _to_float(pp.PPCapacity),
                "PPCF_percent": _to_float(pp.PPCF),
                "PPMinLoad_percent": _to_float(pp.PPMinLoad),
                "PPRampRate": _to_float(pp.PPRampRate),
                "PPPeak_Production_MWh_day": _to_float(pp.PPPeak_Production),
                "PPCycle_Production_MWh_day": _to_float(pp.PPCycle_Production),
                "PPBase_Production_MWh_day": _to_float(pp.PPBase_Production),
                "PPAvailableProduction_MWh_day": _to_float(pp.PPAvailableProduction),
                "PPMinProduction_MWh_day": _to_float(pp.PPMinProduction),
                "PPPeak_Cost_USD_MWh": _to_float(pp.PPPeak_Cost),
                "PPCycle_Cost_USD_MWh": _to_float(pp.PPCycle_Cost),
                "PPBase_Cost_USD_MWh": _to_float(pp.PPBase_Cost),
                "PPFuel_Cost_USD_MWh": _to_float(pp.PPFuel_Cost),
                "PPVarOM_Cost_USD_MWh": _to_float(pp.PPVarOM_Cost),
                "PPFixOM_Cost_USD_MW": _to_float(pp.PPFixOM_Cost),
                "PPRent_Cost_USD_MWh": _to_float(pp.PPRent_Cost),
                "PPCapital_Cost_USD_kW": _to_float(pp.PPCapital_Cost),
                "PPGHGOps_kg_MWh": _to_float(pp.PPGHGOps),
                "PPGHGCon_kg_MW": _to_float(pp.PPGHGCon),
                "PPConstruction_Period_years": _to_float(pp.PPConstruction_Period),
                "PPLifetime_years": _to_float(pp.PPLifetime),
                "PPInterestPayment_series_USD": pp.PPInterestPayment if isinstance(pp.PPInterestPayment, list) else [],
                "PPInterestPayment_current_million_USD": current_interest_payment_musd(pp),
                "PPAllowanceBalance_tCO2": _to_float(pp.PPAllowanceBalance_tCO2),
                "PPCarbon_Cost_USD_MWh": _to_float(pp.PPCarbon_Cost),
                "PPCarbonPayment_USD": _to_float(pp.PPCarbonPayment_USD),
                "PPCarbonRevenue_USD": _to_float(pp.PPCarbonRevenue_USD),
                "PPComplianceGap_tCO2": _to_float(pp.PPComplianceGap_tCO2),
                "PPCarbonPenalty_USD": _to_float(pp.PPCarbonPenalty_USD),
                "PPAbated_tCO2": _to_float(pp.PPAbated_tCO2),
                "PPRetiredByPolicy": _safe_int(pp.nl.get("PPRetiredByPolicy")),
                "PPForcedRetirementYear": _safe_int(pp.nl.get("PPForcedRetirementYear")),
                "PPOperatingMargin_MIDR": _to_float(pp.nl.get("PPOperatingMargin_MIDR")),
                "PPConsecutiveNegativeMarginYears": _safe_int(pp.nl.get("PPConsecutiveNegativeMarginYears")),
                "PPUnrecoveredCarbonLoss_MIDR": _to_float(pp.nl.get("PPUnrecoveredCarbonLoss_MIDR")),
                "PPRRApplied": _safe_int(pp.nl.get("PPRRApplied")),
                "PPRRReferenceCF_percent": _to_float(pp.nl.get("PPRRReferenceCF")),
            }
            dispatch_cost_usd_day = (
                _to_float(pp.PPPeak_Production) * _to_float(pp.PPPeak_Cost)
                + _to_float(pp.PPCycle_Production) * _to_float(pp.PPCycle_Cost)
                + _to_float(pp.PPBase_Production) * _to_float(pp.PPBase_Cost)
            )
            row_pp["DispatchCost_day_USD"] = dispatch_cost_usd_day
            row_pp["DispatchCost_year_million_USD"] = (
                dispatch_cost_usd_day * 365.0) / 1_000_000.0
            _apply_currency_views(row_pp)
            pp_rows.append(row_pp)
            self._dispatch_with_carbon_rows.append(
                {
                    "year": year,
                    "PPRegion": pp.PPRegion,
                    "PPYear": pp.PPYear,
                    "PPCode": pp.PPCode,
                    "PPOwner": pp.PPOwner,
                    "PPActive": pp.PPActive,
                    "PPPeak_Production_MWh_day": _to_float(pp.PPPeak_Production),
                    "PPCycle_Production_MWh_day": _to_float(pp.PPCycle_Production),
                    "PPBase_Production_MWh_day": _to_float(pp.PPBase_Production),
                    "fuel_var_rent_cost_idr_mwh": (
                        _to_float(pp.PPFuel_Cost)
                        + _to_float(pp.PPVarOM_Cost)
                        + _to_float(pp.PPRent_Cost)
                    ),
                    "carbon_cost_idr_mwh": _to_float(pp.PPCarbon_Cost),
                    "effective_cost_idr_mwh": _to_float(pp.PPPeak_Cost),
                    "allowance_balance_tco2": _to_float(pp.PPAllowanceBalance_tCO2),
                    "carbon_payment_usd": _to_float(pp.PPCarbonPayment_USD),
                    "carbon_revenue_usd": _to_float(pp.PPCarbonRevenue_USD),
                    "compliance_gap_tco2": _to_float(pp.PPComplianceGap_tCO2),
                    "operating_margin_midr": _to_float(pp.nl.get("PPOperatingMargin_MIDR")),
                    "unrecovered_carbon_loss_midr": _to_float(pp.nl.get("PPUnrecoveredCarbonLoss_MIDR")),
                    "retired_by_policy": _safe_int(pp.nl.get("PPRetiredByPolicy")),
                }
            )

        self._powerplant_output_rows.extend(pp_rows)
        if not self.skip_reliability_recording:
            self._record_reliability_matrix(year, regions_year)
        self._record_compact_summary(year, regions_year)

    def _record_compact_summary(self, year: int, regions_year: list[RegionAgent]) -> None:
        total_demand = sum(_to_float(r.RTotal_demand) for r in regions_year)
        total_prod = sum(_to_float(r.RTotal_production) for r in regions_year)
        unfulfilled = sum(max(_to_float(
            r.RTotal_demand) - _to_float(r.RTotal_production), 0.0) for r in regions_year)
        total_cost = sum(_to_float(r.RTotalCost) for r in regions_year)
        total_ops_kg = sum(_to_float(r.RGHGOps) for r in regions_year)
        ops_intensity_tco2_mwh = (
            total_ops_kg / max(total_prod * 1_000_000.0, 1e-9)) if total_prod > 0 else 0.0
        total_con_kg = sum(_to_float(r.RGHGCon) for r in regions_year)
        avg_peak_period = (
            sum(_to_float(getattr(r, "RPeak_Period", 0.0))
                for r in regions_year) / len(regions_year)
            if regions_year
            else 0.0
        )
        avg_cycle_period = (
            sum(_to_float(r.Cycle_Period)
                for r in regions_year) / len(regions_year)
            if regions_year
            else 0.0
        )
        carbon_rows_year = [
            row for row in self._carbon_ledger_rows if _safe_int(row.get("year")) == year]
        auction_rows = [row for row in carbon_rows_year if str(
            row.get("row_type")) == "annual_summary"]
        compliance_summary = self._carbon_compliance_summary_by_year.get(year)
        credit_rows_year = [
            row
            for row in self._carbon_credit_rows
            if _safe_int(row.get("year")) == year
        ]
        carbon_price = (
            sum(_to_float(row.get("clearing_price_usd_tco2"))
                for row in auction_rows) / len(auction_rows)
            if auction_rows
            else 0.0
        )
        carbon_volume = sum(_to_float(row.get("traded_volume_tco2"))
                            for row in auction_rows)
        if compliance_summary is not None:
            covered_emission_tco2 = _to_float(
                compliance_summary.get("covered_emission_tco2"))
            compliance_gap_tco2 = _to_float(
                compliance_summary.get("compliance_gap_tco2"))
            carbon_credit_used_tco2 = _to_float(
                compliance_summary.get("carbon_credit_used_tco2"))
            carbon_credit_cost_usd = _to_float(
                compliance_summary.get("carbon_credit_cost_usd"))
            compliance_cost_actual_usd = _to_float(
                compliance_summary.get("compliance_cost_actual_usd"))
            compliance_cost_no_trade_usd = _to_float(
                compliance_summary.get("compliance_cost_no_trade_usd"))
            compliance_cost_saving_usd = _to_float(
                compliance_summary.get("compliance_cost_saving_usd"))
            compliance_cost_saving_share = _to_float(
                compliance_summary.get("compliance_cost_saving_share"))
            bsr_demand_to_supply = _to_float(
                compliance_summary.get("bsr_demand_to_supply"))
            offered_for_sale_tco2 = _to_float(
                compliance_summary.get("offered_for_sale_tco2"))
            strategic_storage_tco2 = _to_float(
                compliance_summary.get("strategic_storage_tco2"))
        else:
            compliance_rows_year = [
                row
                for row in self._compliance_rows
                if _safe_int(row.get("year")) == year and str(row.get("row_type", "annual")) == "annual"
            ]
            covered_emission_tco2 = sum(
                _to_float(row.get("surrendered_tco2")) for row in compliance_rows_year)
            compliance_gap_tco2 = sum(
                _to_float(row.get("compliance_gap_tco2")) for row in compliance_rows_year)
            carbon_credit_used_tco2 = sum(
                _to_float(row.get("carbon_credit_used_tco2")) for row in compliance_rows_year)
            carbon_credit_cost_usd = sum(
                _to_float(row.get("carbon_credit_cost_usd")) for row in compliance_rows_year)
            compliance_cost_actual_usd = sum(_to_float(
                row.get("compliance_cost_actual_usd")) for row in compliance_rows_year)
            compliance_cost_no_trade_usd = sum(
                _to_float(row.get("compliance_cost_no_trade_usd")) for row in compliance_rows_year
            )
            compliance_cost_saving_usd = compliance_cost_no_trade_usd - compliance_cost_actual_usd
            compliance_cost_saving_share = (
                compliance_cost_saving_usd / compliance_cost_no_trade_usd
                if compliance_cost_no_trade_usd > 0.0
                else 0.0
            )
            demand_sum = sum(_to_float(row.get("demand_tco2"))
                             for row in auction_rows)
            supply_sum = sum(_to_float(row.get("supply_tco2"))
                             for row in auction_rows)
            bsr_demand_to_supply = (
                demand_sum / max(supply_sum, 1e-9)) if demand_sum > 0.0 else 0.0
            offered_for_sale_tco2 = sum(
                _to_float(row.get("offered_for_sale_tco2")) for row in auction_rows)
            strategic_storage_tco2 = sum(
                _to_float(row.get("strategic_storage_tco2")) for row in auction_rows)
        credit_summary_row: dict[str, Any] = next(
            (row for row in credit_rows_year if str(
                row.get("row_type")) == "annual_summary"),
            cast(dict[str, Any], {}),
        )
        carbon_credit_issued_tco2 = _to_float(
            credit_summary_row.get("issued_tco2"))
        carbon_credit_inventory_start_tco2 = _to_float(
            credit_summary_row.get(
                "available_start_tco2", self._available_carbon_credits_tco2(year))
        )
        carbon_credit_inventory_end_tco2 = _to_float(
            credit_summary_row.get("available_end_tco2",
                                   self._available_carbon_credits_tco2(year))
        )
        carbon_credit_allowed_for_compliance = _safe_int(
            credit_summary_row.get("credits_allowed_for_compliance")
        )
        issuance_total_tco2 = sum(
            _to_float(row.get("issuance_total_tco2")) for row in auction_rows)
        issuance_ceiling_tco2 = sum(
            _to_float(row.get("issuance_ceiling_tco2")) for row in auction_rows)
        government_auction_volume_tco2 = sum(
            _to_float(row.get("government_auction_volume_tco2"))
            for row in auction_rows
        )
        government_auction_revenue_usd = sum(
            _to_float(row.get("government_auction_revenue_usd"))
            for row in auction_rows
        )
        transition_fund_inflow_usd = _to_float(
            self._government_transition_fund_inflow_usd_by_year.get(year, 0.0))
        transition_fund_spend_usd = _to_float(
            self._government_transition_fund_spend_usd_by_year.get(year, 0.0))
        transition_fund_balance_usd = _to_float(
            self._government_transition_fund_balance_usd_by_year.get(
                year,
                self._government_transition_fund_balance_usd,
            )
        )
        transition_need_usd = _to_float(
            self._government_transition_need_usd_by_year.get(year, 0.0))
        fx_rate = self._fx_rate_idr_per_usd(year)
        total_cost_musd = total_cost / max(fx_rate, 1e-9)
        avg_cost_usd_mwh = ((total_cost * 1000.0 / total_prod) /
                            max(fx_rate, 1e-9)) if total_prod > 0 else 0.0
        carbon_price_idr_tco2 = carbon_price * fx_rate
        renewable_prod = sum(
            _to_float(row.get("Wind PP's production (GWh)"))
            + _to_float(row.get("Solar PP' production (GWh)"))
            + _to_float(row.get("Hydro PP's production (GWh)"))
            + _to_float(row.get("Geo PP's production (GWh)"))
            + _to_float(row.get("MHP's production (GWh)"))
            + _to_float(row.get("Biomass PP's production (GWh)"))
            + _to_float(row.get("WTE's production (GWh)"))
            for row in self._national_output_rows
            if _safe_int(row.get("year")) == year
        )
        renewable_share = (
            renewable_prod / total_prod) if total_prod > 0 else 0.0
        self._compact_summary_rows.append(
            {
                "year": year,
                "regions_count": len(regions_year),
                "dispatch_feasible_regions": sum(_to_float(r.nl.get("DispatchFeasible")) for r in regions_year),
                "new_build_count": sum(_to_float(r.nl.get("NewPlantBuilds")) for r in regions_year),
                "reopt_max_iterations": max((_to_float(r.nl.get("ReoptIterations")) for r in regions_year), default=0.0),
                "total_demand_gwh": total_demand,
                "total_production_gwh": total_prod,
                "unfulfilled_demand_gwh": unfulfilled,
                "unfulfilled_share": (unfulfilled / total_demand) if total_demand > 0 else 0.0,
                "total_cost_midr": total_cost,
                "average_cost_idr_mwh": (total_cost * 1000.0 / total_prod) if total_prod > 0 else 0.0,
                "total_cost_musd": total_cost_musd,
                "average_cost_usd_mwh": avg_cost_usd_mwh,
                "display_currency": self.output_currency,
                "total_cost_display_million": (
                    self._money_midr_to_display(total_cost, year)
                ),
                "average_cost_display_mwh": (
                    self._price_idr_to_display(
                        (total_cost * 1000.0 / total_prod), year)
                    if total_prod > 0
                    else 0.0
                ),
                "ops_emission_kg": total_ops_kg,
                "ops_emission_intensity_tco2_mwh": ops_intensity_tco2_mwh,
                "ops_emission_intensity_kg_mwh": ops_intensity_tco2_mwh * 1000.0,
                "construction_emission_kg": total_con_kg if self.enable_construction_environmental_outputs else 0.0,
                "avg_peak_period_hours": avg_peak_period,
                "avg_cycle_period_hours": avg_cycle_period,
                "io_enabled": 1 if self.enable_io_economic_impact else 0,
                "construction_environment_enabled": 1 if self.enable_construction_environmental_outputs else 0,
                "carbon_market_enabled": 1 if self.enable_carbon_market else 0,
                "carbon_price_usd_tco2": carbon_price,
                "carbon_price_idr_tco2": carbon_price_idr_tco2,
                "carbon_price_display_tco2": self._price_usd_to_display(carbon_price, year),
                "carbon_traded_volume_tco2": carbon_volume,
                "bsr_demand_to_supply": bsr_demand_to_supply,
                "offered_for_sale_tco2": offered_for_sale_tco2,
                "strategic_storage_tco2": strategic_storage_tco2,
                "carbon_covered_emissions_tco2": covered_emission_tco2,
                "carbon_compliance_gap_tco2": compliance_gap_tco2,
                "carbon_credit_issued_tco2": carbon_credit_issued_tco2,
                "carbon_credit_used_tco2": carbon_credit_used_tco2,
                "carbon_credit_cost_usd": carbon_credit_cost_usd,
                "carbon_credit_inventory_start_tco2": carbon_credit_inventory_start_tco2,
                "carbon_credit_inventory_end_tco2": carbon_credit_inventory_end_tco2,
                "carbon_credit_allowed_for_compliance": carbon_credit_allowed_for_compliance,
                "allowance_issuance_total_tco2": issuance_total_tco2,
                "allowance_issuance_ceiling_tco2": issuance_ceiling_tco2,
                "government_auction_volume_tco2": government_auction_volume_tco2,
                "government_auction_revenue_usd": government_auction_revenue_usd,
                "government_auction_revenue_idr": government_auction_revenue_usd * fx_rate,
                "government_auction_revenue_display": self._price_usd_to_display(
                    government_auction_revenue_usd, year
                ),
                "compliance_cost_actual_usd": compliance_cost_actual_usd,
                "compliance_cost_no_trade_usd": compliance_cost_no_trade_usd,
                "compliance_cost_saving_usd": compliance_cost_saving_usd,
                "compliance_cost_saving_share": compliance_cost_saving_share,
                "compliance_cost_actual_display": self._price_usd_to_display(compliance_cost_actual_usd, year),
                "compliance_cost_no_trade_display": self._price_usd_to_display(compliance_cost_no_trade_usd, year),
                "compliance_cost_saving_display": self._price_usd_to_display(compliance_cost_saving_usd, year),
                "transition_fund_inflow_usd": transition_fund_inflow_usd,
                "transition_fund_spend_usd": transition_fund_spend_usd,
                "transition_fund_balance_usd": transition_fund_balance_usd,
                "transition_fund_inflow_display": self._price_usd_to_display(transition_fund_inflow_usd, year),
                "transition_fund_spend_display": self._price_usd_to_display(transition_fund_spend_usd, year),
                "transition_fund_balance_display": self._price_usd_to_display(transition_fund_balance_usd, year),
                "transition_investment_need_usd": transition_need_usd,
                "transition_fund_coverage_share": (
                    transition_fund_spend_usd / transition_need_usd if transition_need_usd > 0 else 0.0
                ),
                "generator_unrecovered_carbon_loss_midr": _to_float(
                    self._generator_unrecovered_loss_midr_by_year.get(
                        year, 0.0)
                ),
                "offtaker_unrecovered_carbon_loss_midr": _to_float(
                    self._offtaker_unrecovered_loss_midr_by_year.get(year, 0.0)
                ),
                "policy_retired_capacity_mw": _to_float(
                    self._policy_retired_capacity_mw_by_year.get(year, 0.0)
                ),
                "policy_retired_count": _safe_int(
                    self._policy_retired_count_by_year.get(year, 0)
                ),
                "coal_replacement_credit_revenue_usd": _to_float(
                    self._coal_replacement_credit_revenue_usd_by_year.get(
                        year, 0.0)
                ),
                "coal_replacement_credit_revenue_display": self._price_usd_to_display(
                    _to_float(
                        self._coal_replacement_credit_revenue_usd_by_year.get(year, 0.0)),
                    year,
                ),
                "replacement_backlog_mwh": _to_float(
                    self._replacement_backlog_mwh_by_year.get(year, 0.0)
                ),
                "transition_support_rate_next": _to_float(
                    self._transition_support_rate_by_year.get(year + 1, 0.0)
                ),
                "renewable_share_of_generation": renewable_share,
                "hysteresis_ets_pause_enabled": 1 if self.enable_hysteresis_ets_pause else 0,
                "hysteresis_ets_paused": (
                    1
                    if (
                        self.enable_hysteresis_ets_pause
                        and self._hysteresis_pause_year is not None
                        and year >= int(self._hysteresis_pause_year)
                    )
                    else 0
                ),
            }
        )

        if self.enable_hysteresis_ets_pause and not self._hysteresis_pause_triggered:
            recent = [
                _to_float(row.get("renewable_share_of_generation"))
                for row in self._compact_summary_rows[-self.hysteresis_consecutive_years:]
            ]
            if len(recent) >= self.hysteresis_consecutive_years and all(
                value >= self.hysteresis_re_share_threshold for value in recent
            ):
                self._hysteresis_pause_triggered = True
                self._hysteresis_pause_year = year + 1

    def _record_reliability_matrix(self, year: int, regions_year: list[RegionAgent]) -> None:
        """Record reliability screening matrix for current vs post-expansion condition.

        Notes:
        - Capacity credit parity: wind gets 10% nameplate credit, solar gets 0% for RM.
        - LOLP is a screening proxy from RM (not a full probabilistic simulation).
        - N-1 is screened via largest-firm-unit outage check.
        """

        def policy_for_region(region_code: int) -> tuple[str, str, str, float | None, float | None]:
            if region_code == 4:
                return (
                    "Java-Madura-Bali",
                    "30%-38%",
                    "Mature grid, tighter RM band with probabilistic security handling.",
                    30.0,
                    38.0,
                )
            if region_code in {1, 2, 3, 5, 6, 7, 8, 9}:
                return (
                    "Outside Java-Bali",
                    ">=35%",
                    "Higher buffer for smaller units, derating risk, and contingencies.",
                    35.0,
                    None,
                )
            if region_code in {10, 11, 12, 13, 14, 15}:
                return (
                    "Eastern Indonesia",
                    "Supply-driven high (>=35% screening floor)",
                    "Supply-driven build-out to stimulate growth and readiness.",
                    35.0,
                    None,
                )
            return (
                "Unspecified",
                "N/A",
                "No explicit RUPTL band mapped for this padded region code.",
                None,
                None,
            )

        def firm_capacity_credit(code: int) -> float:
            # RM firm-credit guidance: PLTB gets 10% nameplate; PLTS gets 0%.
            if code == 7:  # PLTB (wind)
                return 0.10
            if code == 10:  # PLTS (solar)
                return 0.0
            return 1.0

        def reserve_margin_percent(firm_capacity_mw: float, peak_mw: float) -> float:
            if peak_mw <= 0:
                return 0.0
            return ((firm_capacity_mw - peak_mw) / peak_mw) * 100.0

        def rm_status(rm: float, floor: float | None, ceiling: float | None) -> str:
            if floor is None:
                return "not_applicable"
            if ceiling is not None:
                if rm < floor:
                    return "below_band"
                if rm > ceiling:
                    return "above_band"
                return "within_band"
            return "meets_floor" if rm >= floor else "below_floor"

        def lolp_proxy_percent(rm: float, floor: float | None, system_group: str) -> float:
            # Screening only: maps RM shortfall/surplus into a proxy outage probability.
            base_floor = floor if floor is not None else 35.0
            derating_penalty = 0.0
            if system_group == "Outside Java-Bali":
                derating_penalty = 3.0
            elif system_group == "Eastern Indonesia":
                derating_penalty = 6.0
            effective_rm = rm - derating_penalty
            return max(0.01, min(10.0, 0.274 * math.exp((base_floor - effective_rm) / 10.0)))

        for region in regions_year:
            code = _safe_int(region.region_code)
            if code <= 0:
                continue

            group, target_rule, rationale, floor, ceiling = policy_for_region(
                code)
            peak_mw = _to_float(region.RPeak_final)

            pre_pps = [
                pp for pp in self.power_plants
                if _safe_int(pp.PPRegion) == code and _safe_int(pp.PPYear) < year
            ]
            post_pps = [
                pp for pp in self.power_plants
                if _safe_int(pp.PPRegion) == code and _safe_int(pp.PPYear) <= year
            ]

            firm_pre = sum(
                max(_to_float(pp.PPCapacity), 0.0) *
                firm_capacity_credit(_safe_int(pp.PPCode))
                for pp in pre_pps
            )
            firm_post = sum(
                max(_to_float(pp.PPCapacity), 0.0) *
                firm_capacity_credit(_safe_int(pp.PPCode))
                for pp in post_pps
            )
            vre_nameplate_post = sum(
                max(_to_float(pp.PPCapacity), 0.0)
                for pp in post_pps
                if _safe_int(pp.PPCode) in (7, 10)
            )
            storage_firming_post = sum(
                max(_to_float(pp.PPCapacity), 0.0)
                for pp in post_pps
                if any(
                    token in str(getattr(pp, "PPTechnology", "")).lower()
                    for token in ("storage", "battery", "bess", "pumped")
                )
            )

            rm_pre = reserve_margin_percent(firm_pre, peak_mw)
            rm_post = reserve_margin_percent(firm_post, peak_mw)
            rm_pre_status = rm_status(rm_pre, floor, ceiling)
            rm_post_status = rm_status(rm_post, floor, ceiling)

            lolp_pre = lolp_proxy_percent(rm_pre, floor, group)
            lolp_post = lolp_proxy_percent(rm_post, floor, group)
            lolp_target = 0.274

            largest_firm_unit_post = max(
                (
                    max(_to_float(pp.PPCapacity), 0.0) *
                    firm_capacity_credit(_safe_int(pp.PPCode))
                    for pp in post_pps
                ),
                default=0.0,
            )
            n_minus_1_margin_mw = (
                firm_post - largest_firm_unit_post) - peak_mw
            n_minus_1_pass = 1 if n_minus_1_margin_mw >= 0 else 0

            self._reliability_rows.append(
                {
                    "year": year,
                    "region_code": code,
                    "region_name": str(getattr(region, "region_name", "") or ""),
                    "system_group": group,
                    "planning_rationale": rationale,
                    "rm_target_rule": target_rule,
                    "peak_demand_mw": peak_mw,
                    "firm_capacity_current_mw": firm_pre,
                    "firm_capacity_post_expansion_mw": firm_post,
                    "reserve_margin_current_percent": rm_pre,
                    "reserve_margin_post_expansion_percent": rm_post,
                    "reserve_margin_current_status": rm_pre_status,
                    "reserve_margin_post_status": rm_post_status,
                    "lolp_target_percent": lolp_target,
                    "lolp_proxy_current_percent": lolp_pre,
                    "lolp_proxy_post_percent": lolp_post,
                    "lolp_proxy_current_pass": 1 if lolp_pre <= lolp_target else 0,
                    "lolp_proxy_post_pass": 1 if lolp_post <= lolp_target else 0,
                    "vre_nameplate_post_mw": vre_nameplate_post,
                    "vre_firm_capacity_credit_policy": "wind=10% nameplate, solar=0% in firm RM",
                    "storage_firming_target_gw": 10.25,
                    "storage_firming_available_post_mw": storage_firming_post,
                    "n_minus_1_proxy_margin_mw": n_minus_1_margin_mw,
                    "n_minus_1_proxy_pass": n_minus_1_pass,
                    "super_grid_proxy_note": "not explicitly modelled; treat as planning assumption",
                }
            )

    def _init_datacollector(self) -> None:
        self.datacollector: DataCollector = DataCollector(
            model_reporters={
                "year": lambda m: cast(CarbonTippingABMModel, m).year,
                "total_demand_gwh": lambda m: sum(
                    (r.RTotal_demand or 0.0) for r in cast(CarbonTippingABMModel, m).regions
                ),
                "total_peak_mw": lambda m: sum(
                    (r.RPeak_final or 0.0) for r in cast(CarbonTippingABMModel, m).regions
                ),
                "system_peak_period_hours": lambda m: (
                    sum(
                        _to_float(getattr(r, "RPeak_Period", 0.0))
                        for r in cast(CarbonTippingABMModel, m).regions
                    )
                    / len(cast(CarbonTippingABMModel, m).regions)
                    if cast(CarbonTippingABMModel, m).regions
                    else 0.0
                ),
                "active_pp": lambda m: sum(
                    1 for p in cast(CarbonTippingABMModel, m).power_plants if p.PPActive == 1
                ),
                "total_pp": lambda m: len(cast(CarbonTippingABMModel, m).power_plants),
                "ops_emission_kg": lambda m: cast(CarbonTippingABMModel, m).total_ops_emission_kg,
                "construction_emission_kg": lambda m: cast(CarbonTippingABMModel, m).total_construction_emission_kg,
                "system_emission_kg": lambda m: cast(CarbonTippingABMModel, m).total_system_emission_kg,
                "ops_emission_intensity_tco2_mwh": lambda m: (
                    (
                        cast(CarbonTippingABMModel, m).total_ops_emission_kg
                        / (
                            sum((_to_float(r.RTotal_production)
                                for r in cast(CarbonTippingABMModel, m).regions))
                            * 1_000_000.0
                        )
                    )
                    if sum((_to_float(r.RTotal_production) for r in cast(CarbonTippingABMModel, m).regions)) > 0.0
                    else 0.0
                ),
                "carbon_market_enabled": lambda m: 1 if cast(CarbonTippingABMModel, m).enable_carbon_market else 0,
                "avg_carbon_price_usd_tco2": lambda m: (
                    sum(
                        _to_float(r.nl.get("CarbonPrice"))
                        for r in cast(CarbonTippingABMModel, m).regions
                    )
                    / len(cast(CarbonTippingABMModel, m).regions)
                    if cast(CarbonTippingABMModel, m).regions
                    else 0.0
                ),
            },
            agent_reporters={
                "region_code": lambda a: _region_value(a, "region_code"),
                "region_name": lambda a: _region_value(a, "region_name"),
                "RYear": lambda a: _region_value(a, "RYear"),
                "RTotal-demand": lambda a: _region_value(a, "RTotal_demand"),
                "RPeak-final": lambda a: _region_value(a, "RPeak_final"),
                "daily_total_demand": lambda a: _region_value(a, "daily_total_demand"),
                "REmission": lambda a: _region_value(a, "REmission"),
                "RGHGOps": lambda a: _region_value(a, "RGHGOps"),
                "RGHGCon": lambda a: _region_value(a, "RGHGCon"),
                "RTotalFixCost": lambda a: _region_value(a, "RTotalFixCost"),
                "RElectricityCost": lambda a: _region_value(a, "RElectricityCost"),
                "RTotalCost": lambda a: _region_value(a, "RTotalCost"),
                "ROptimisedCost": lambda a: _region_value(a, "ROptimisedCost"),
                "RSupplyCost": lambda a: _region_value(a, "RSupplyCost"),
            },
        )

    def export_csv(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        model_df = self.datacollector.get_model_vars_dataframe()
        agent_df = self.datacollector.get_agent_vars_dataframe()
        model_df.to_csv(out_dir / "mesa-model-results.csv", index=False)
        agent_df.to_csv(out_dir / "mesa-region-results.csv", index=False)

        # NetLogo-aligned outputs
        if self._national_output_rows:
            national_df = _to_output_df(self._national_output_rows)
        else:
            national_df = model_df
        if self._regional_output_rows:
            regional_df = _to_output_df(self._regional_output_rows)
        else:
            regional_df = agent_df

        national = _build_national_output(
            national_df, Path("data") / "Report Header Template.xlsx")
        regional = _build_regional_output(
            regional_df, Path("data") / "Report Header Template.xlsx")
        national.to_csv(out_dir / "cek-NationalResults.csv", index=False)
        regional.to_csv(out_dir / "cek-RegionalResults.csv", index=False)

        if self._powerplant_output_rows:
            pp_df = _to_output_df(self._powerplant_output_rows)
            pp_df.to_csv(out_dir / "cek-AllPowerPlant.csv", index=False)
        if self._reliability_rows:
            reliability_df = _to_output_df(self._reliability_rows)
            reliability_df.to_csv(
                out_dir / "cek-ReliabilityMatrix.csv", index=False)
        if self._infeasibility_rows:
            infeas_df = _to_output_df(self._infeasibility_rows)
            infeas_df.to_csv(
                out_dir / "cek-InfeasibilityDebug.csv", index=False)
            infeas_summary_df = _build_infeasibility_summary(
                self._infeasibility_rows)
            infeas_summary_df.to_csv(
                out_dir / "cek-InfeasibilitySummary.csv", index=False)
        if self._reopt_parity_rows:
            parity_df = _to_output_df(self._reopt_parity_rows)
            parity_df.to_csv(out_dir / "cek-ReoptParityAudit.csv", index=False)
        if self._emission_parity_rows:
            emission_parity_df = _to_output_df(self._emission_parity_rows)
            emission_parity_df.to_csv(
                out_dir / "cek-EmissionParity.csv", index=False)
        if self._compact_summary_rows:
            compact_df = _to_output_df(self._compact_summary_rows)
            compact_df.to_csv(out_dir / "cek-CompactSummary.csv", index=False)
        if self._carbon_ledger_rows:
            carbon_ledger_df = _to_output_df(self._carbon_ledger_rows)
            carbon_ledger_df.to_csv(
                out_dir / "cek-CarbonMarketLedger.csv", index=False)
        if self._compliance_rows:
            compliance_df = _to_output_df(self._compliance_rows)
            compliance_df.to_csv(
                out_dir / "cek-ComplianceStatus.csv", index=False)
        if self._carbon_participation_rows:
            participation_df = _to_output_df(self._carbon_participation_rows)
            participation_df.to_csv(
                out_dir / "cek-CarbonParticipationDebug.csv", index=False)
        if self._free_allocation_rows:
            free_alloc_df = _to_output_df(self._free_allocation_rows)
            group_cols = [
                "year",
                "region_code",
                "PPRegion",
                "PPPowerPlantName",
                "PPL3Machine",
            ]
            if all(col in free_alloc_df.columns for col in group_cols):
                agg_map = {
                    "allocated_free_tco2": "sum",
                    "formula_allowance_tco2": "sum",
                    "avg_total_emissions_prev3y_tco2": "sum",
                }
                if "benchmark_intensity_tco2_mwh" in free_alloc_df.columns:
                    agg_map["benchmark_intensity_tco2_mwh"] = "mean"
                if "avg_emission_intensity_prev3y_tco2_mwh" in free_alloc_df.columns:
                    agg_map["avg_emission_intensity_prev3y_tco2_mwh"] = "mean"
                if "generation_mwh_year" in free_alloc_df.columns:
                    agg_map["generation_mwh_year"] = "sum"
                if "verified_emission_tco2" in free_alloc_df.columns:
                    agg_map["verified_emission_tco2"] = "sum"
                if "eaf_base" in free_alloc_df.columns:
                    agg_map["eaf_base"] = "mean"
                if "derated_available_mwh_year" in free_alloc_df.columns:
                    agg_map["derated_available_mwh_year"] = "sum"
                if "contract_min_mwh_year" in free_alloc_df.columns:
                    agg_map["contract_min_mwh_year"] = "sum"
                if "contract_shortfall_mwh_year" in free_alloc_df.columns:
                    agg_map["contract_shortfall_mwh_year"] = "sum"
                if "shortfall_penalty_cost_idr_year" in free_alloc_df.columns:
                    agg_map["shortfall_penalty_cost_idr_year"] = "sum"
                free_alloc_df = (
                    free_alloc_df.groupby(
                        group_cols, dropna=False, as_index=False)
                    .agg(agg_map)
                )
            free_alloc_df.to_csv(
                out_dir / "cek-FreeAllocationAudit.csv", index=False)
        if self._pp_machine_mapping_debug_rows:
            mapping_debug_df = _to_output_df(
                self._pp_machine_mapping_debug_rows)
            mapping_debug_df.to_csv(
                out_dir / "cek-PPMachineMappingDebug.csv", index=False)
        if self._availability_calibration_rows:
            availability_df = _to_output_df(
                self._availability_calibration_rows)
            availability_df.to_csv(
                out_dir / "cek-AvailabilityCalibrationMachine.csv", index=False)
        machine_seed_rows = self._build_machine_outage_seed_base_rows()
        if machine_seed_rows:
            machine_seed_df = _to_output_df(machine_seed_rows)
            machine_seed_df.to_csv(
                out_dir / "cek-MachineOutageSeedBase.csv", index=False)
        if self._dispatch_contract_shortfall_rows:
            shortfall_df = _to_output_df(
                self._dispatch_contract_shortfall_rows)
            shortfall_df.to_csv(
                out_dir / "cek-DispatchContractShortfall.csv", index=False)
        if self._dispatch_constraint_rows:
            dispatch_constraint_df = _to_output_df(
                self._dispatch_constraint_rows)
            dispatch_constraint_df.to_csv(
                out_dir / "cek-DispatchConstraintStatus.csv", index=False)
        if self._carbon_credit_rows:
            carbon_credit_df = _to_output_df(self._carbon_credit_rows)
            carbon_credit_df.to_csv(
                out_dir / "cek-CarbonCreditLedger.csv", index=False)
        if self._dispatch_with_carbon_rows:
            dispatch_carbon_df = _to_output_df(self._dispatch_with_carbon_rows)
            dispatch_carbon_df.to_csv(
                out_dir / "cek-DispatchWithCarbon.csv", index=False)
        if self._plant_profitability_rows:
            profitability_df = _to_output_df(self._plant_profitability_rows)
            profitability_df.to_csv(
                out_dir / "cek-PlantProfitability.csv", index=False)
        if self._transition_chain_rows:
            transition_chain_df = _to_output_df(self._transition_chain_rows)
            transition_chain_df.to_csv(
                out_dir / "cek-TransitionSignalChain.csv", index=False)
            self._export_transition_signal_plots(out_dir, transition_chain_df)
        if self._retirement_case_rows:
            retirement_case_df = _to_output_df(self._retirement_case_rows)
            retirement_case_df.to_csv(
                out_dir / "cek-RetirementCases.csv", index=False)
        if self._endogenous_build_timeline_rows:
            endogenous_build_df = _to_output_df(
                self._endogenous_build_timeline_rows)
            endogenous_build_df.to_csv(
                out_dir / "cek-EndogenousBuildTimeline.csv", index=False)

        parity_validation_df = self._build_parity_validation_rows()
        parity_validation_df.to_csv(
            out_dir / "cek-ParityValidation.csv", index=False)

        run_config = self._build_run_config()
        (out_dir / "run-config.json").write_text(
            json.dumps(run_config, indent=2),
            encoding="utf-8",
        )

    def _export_transition_signal_plots(self, out_dir: Path, transition_chain_df: "pd.DataFrame") -> None:
        """Export thesis-facing diagnostic plot for policy-to-transition signal chain."""
        try:
            # pyright: ignore[reportMissingModuleSource]
            import matplotlib.pyplot as plt
        except Exception:  # noqa: BLE001
            return
        if transition_chain_df.empty:
            return
        try:
            years = transition_chain_df["year"].astype(float).to_numpy()
            carbon_price = transition_chain_df["carbon_price_usd_tco2"].astype(
                float).to_numpy()
            fossil_share = transition_chain_df["fossil_generation_share"].astype(
                float).to_numpy()
            retired_capacity = transition_chain_df["policy_retired_capacity_mw"].astype(
                float).to_numpy()
            backlog = transition_chain_df["replacement_backlog_mwh"].astype(
                float).to_numpy() / 1_000_000.0
            gen_loss = transition_chain_df["generator_unrecovered_loss_midr"].astype(
                float).to_numpy()

            plt_any: Any = plt
            fig, axes = plt_any.subplots(2, 2, figsize=(
                12.0, 6.8), constrained_layout=True)
            ax1, ax2, ax3, ax4 = axes.flatten()

            ax1.plot(years, carbon_price, color="#7B1FA2", linewidth=1.6)
            ax1.set_title("Carbon Price Signal (USD/tCO2)")
            ax1.grid(alpha=0.22)

            ax2.plot(years, fossil_share, color="#455A64",
                     linewidth=1.6, label="Fossil share")
            ax2.axhline(0.5, color="#9E9E9E", linestyle="--",
                        linewidth=0.9, alpha=0.8)
            ax2.set_title("Dispatch Outcome (Fossil Share)")
            ax2.set_ylim(0.0, 1.0)
            ax2.grid(alpha=0.22)

            ax3.bar(years, retired_capacity, color="#D84315",
                    alpha=0.82, width=0.8, label="Retired MW")
            ax3.set_title("Policy Retirement (MW/year)")
            ax3.grid(alpha=0.22, axis="y")

            ax4.plot(years, backlog, color="#00897B", linewidth=1.5,
                     label="Replacement backlog (TWh)")
            ax4.plot(years, gen_loss, color="#5D4037", linewidth=1.2,
                     linestyle="--", label="Generator loss (MIDR)")
            ax4.set_title("Replacement + Loss Pressure")
            ax4.grid(alpha=0.22)
            ax4.legend(fontsize=7, loc="best")

            for ax in (ax1, ax2, ax3, ax4):
                ax.set_xlabel("Year")

            fig_any: Any = fig
            fig_any.suptitle(
                "Carbon Signal -> Dispatch Shift -> Fossil Loss -> Retirement -> Replacement",
                fontsize=11,
            )
            fig_any.savefig(out_dir / "cek-TransitionSignalChain.png", dpi=160)
            plt.close(fig)
        except Exception:  # noqa: BLE001
            try:
                plt.close("all")
            except Exception:  # noqa: BLE001
                pass

    def _build_run_config(self) -> dict[str, Any]:
        """Create a serializable run configuration summary for auditing."""
        return {
            "scenario": self.scenario_name,
            "start_year": self.config.start_year,
            "final_year": self.config.final_year,
            "calibration_start_year": self.calibration_start_year,
            "validation_start_year": self.validation_start_year,
            "policy_start_year": self.policy_start_year,
            "target_region_count": self.config.target_region_count,
            "code_number": self.CodeNumber,
            "sensitivity_step_percent": self.sensitivity_step_percent,
            "energy_price_probability": self.energy_price_range,
            "technology_price_probability": self.technology_price_range,
            "var_cost_probability": self.var_cost_range,
            "cf_probability": self.cf_range,
            "stochastic_enabled": self.stochastic_enabled,
            "stochastic_scale_percent": self.stochastic_scale_percent,
            "freeze_tech_to_base_year": self.freeze_tech_to_base_year,
            "tech_base_year": self.tech_base_year,
            "tech_dataset": self.tech_dataset,
            "technology_csv_name": self.config.technology_csv_name,
            "technology_source_file": self.data.get("technology_source_file"),
            "technology_validation": self.data.get("technology_validation"),
            "foreign_exchange_years_loaded": sorted(self.fx_idr_per_usd.keys()),
            "rng_seed": self.rng_seed,
            "market_rng_seed": self.market_rng_seed,
            "enable_construction_environmental_outputs": self.enable_construction_environmental_outputs,
            "enable_io_economic_impact": self.enable_io_economic_impact,
            "output_currency": self.output_currency,
            "enable_carbon_market": self.enable_carbon_market,
            "carbon_policy_active_last_year": self.carbon_policy_active,
            "carbon_scope_schedule": self.config.carbon_scope_schedule,
            "benchmark_tightening_rate": self.config.benchmark_tightening_rate,
            "stringency_roadmap": self.config.stringency_roadmap,
            "carbon_phase_schedule": self.config.carbon_phase_schedule,
            "category_phase_start_year": self.config.category_phase_start_year,
            "policy_reform_start_year": self.config.policy_reform_start_year,
            "pre_reform_trade_activity_factor": self.config.pre_reform_trade_activity_factor,
            "auction_share": self.config.auction_share,
            "reserve_absorb_share": self.config.reserve_absorb_share,
            "scarcity_trigger": self.config.scarcity_trigger,
            "priority_trade_overrules": self.config.priority_trade_overrules,
            "psam_intake_rate_phi": self.config.psam_intake_rate_phi,
            "psam_min_adjustment_share_rho": self.config.psam_min_adjustment_share_rho,
            "psam_bank_corridor_kappa": self.config.psam_bank_corridor_kappa,
            "psam_min_adjustment_mtco2": self.config.psam_min_adjustment_mtco2,
            "psam_bau_margin_share": self.config.psam_bau_margin_share,
            "bau_issuance_ceiling_share": self.config.bau_issuance_ceiling_share,
            "steady_rise_package_enabled": self.steady_rise_package_enabled,
            "enable_allowance_vintage_expiry": self.enable_allowance_vintage_expiry,
            "allowance_vintage_expiry_years": self.allowance_vintage_expiry_years,
            "enable_intra_year_expected_price_update": self.enable_intra_year_expected_price_update,
            "enforce_renewable_merit_priority": self.enforce_renewable_merit_priority,
            "enforce_operating_lifetime_retirement": self.enforce_operating_lifetime_retirement,
            "enable_regulated_passthrough_friction": self.enable_regulated_passthrough_friction,
            "passthrough_inflation_link": self.passthrough_inflation_link,
            "passthrough_max_adjustment_share": self.passthrough_max_adjustment_share,
            "passthrough_generator_loss_share": self.passthrough_generator_loss_share,
            "enable_profitability_retirement": self.enable_profitability_retirement,
            "retirement_negative_margin_years": self.retirement_negative_margin_years,
            "retirement_min_age_mode": self.retirement_min_age_mode,
            "retirement_min_age_years": self.retirement_min_age_years,
            "retirement_max_capacity_share_per_year": self.retirement_max_capacity_share_per_year,
            "retirement_security_unserved_share_guard": self.retirement_security_unserved_share_guard,
            "retirement_capacity_share_cap_enabled": False,
            "retirement_unserved_share_guard_enabled": False,
            "retirement_transition_challenge_enabled": True,
            "transition_fund_capex_support_max_share": self.transition_fund_capex_support_max_share,
            "transition_fund_discount_elasticity": self.transition_fund_discount_elasticity,
            "enable_coal_replacement_credits": self.enable_coal_replacement_credits,
            "replacement_credit_price_capture": self.replacement_credit_price_capture,
            "replacement_credit_buffer_share": self.replacement_credit_buffer_share,
            "rr_apply_start_year": self.rr_apply_start_year,
            "rr_candidate_min_cf_percent": self.rr_candidate_min_cf_percent,
            "enable_machine_eaf_derating": self.enable_machine_eaf_derating,
            "machine_eaf_min": self.machine_eaf_min,
            "machine_eaf_max": self.machine_eaf_max,
            "top_mode": self.top_mode,
            "top_shortfall_penalty_usd_per_mwh": self.top_shortfall_penalty_usd_per_mwh,
            "ipp_production_percent_cf_ets_on": self.ipp_production_percent_cf_ets_on,
            "ipp_production_percent_cf_ets_off": self.ipp_production_percent_cf_ets_off,
            "ipp_production_percent_cf_active": self.IPP_Production,
            "enable_stochastic_outage_overlay": self.enable_stochastic_outage_overlay,
            "planned_outage_share_default": self.planned_outage_share_default,
            "forced_outage_rate_default": self.forced_outage_rate_default,
            "machine_outage_seed_override_csv": self.machine_outage_seed_override_csv,
            "availability_schedule_csv": self.availability_schedule_csv,
            "use_prebuilt_availability_schedule": self.use_prebuilt_availability_schedule,
            "enable_annual_availability_variance": self.enable_annual_availability_variance,
            "availability_variance_ipp_share": self.availability_variance_ipp_share,
            "availability_variance_non_ipp_share": self.availability_variance_non_ipp_share,
            "enforce_endogenous_build_construction_delay": self.enforce_endogenous_build_construction_delay,
            "enable_explicit_sell_store_rule": self.config.enable_explicit_sell_store_rule,
            "sell_store_tightening_weight": self.config.sell_store_tightening_weight,
            "sell_store_price_weight": self.config.sell_store_price_weight,
            "sell_store_max_reserve_share": self.config.sell_store_max_reserve_share,
            "price_floor": self.config.price_floor,
            "price_ceiling": self.config.price_ceiling,
            "expected_price_lambda": self.config.expected_price_lambda,
            "expected_price_rho": self.config.expected_price_rho,
            "enable_behavioral_learning": self.enable_behavioral_learning,
            "behavioral_learning_rate": self.behavioral_learning_rate,
            "enable_carbon_credit_compliance": self.enable_carbon_credit_compliance,
            "carbon_credit_max_phase": self.carbon_credit_max_phase,
            "carbon_credit_fixed_cost_idr": self.carbon_credit_fixed_cost_idr,
            "carbon_credit_variable_cost_idr_tco2": self.carbon_credit_variable_cost_idr_tco2,
            "baseline_carbon_credit_rows": len(self._carbon_credit_baseline_rows),
            "enable_hysteresis_ets_pause": self.enable_hysteresis_ets_pause,
            "hysteresis_re_share_threshold": self.hysteresis_re_share_threshold,
            "hysteresis_consecutive_years": self.hysteresis_consecutive_years,
            "hysteresis_pause_year": self._hysteresis_pause_year,
            "demand_growth_multiplier": self.demand_growth_multiplier,
            "fuel_price_multiplier": self.fuel_price_multiplier,
            "renewable_return_multiplier": self.renewable_return_multiplier,
            "technology_learning_multiplier": self.technology_learning_multiplier,
            "emission_constraint": self.emission_constraint,
            "scenario_emission_constraint_enabled": self._scenario_emission_constraint_enabled,
            "skip_detailed_market_records": self.skip_detailed_market_records,
            "enable_legacy_emission_constraint": self.config.enable_legacy_emission_constraint,
            "emission_growth_target_percent": self.emission_growth_target,
            "ipp_production_percent_of_cf": self.IPP_Production,
            "sensitivity_parameters": [
                "energy_price_probability",
                "technology_price_probability",
                "var_cost_probability",
                "cf_probability",
                "code_number",
                "sensitivity_step_percent",
            ],
        }

    def build_run_config(self) -> dict[str, Any]:
        """Public wrapper for dashboard and analysis exports."""
        return self._build_run_config()

    def _build_parity_validation_rows(self) -> "pd.DataFrame":
        """Build compact parity checks across emissions, IO/economic outputs, and region coverage."""
        rows: list[dict[str, Any]] = []

        def add(
            *,
            check_name: str,
            expected: float,
            actual: float,
            year: int | None = None,
            detail: str = "",
        ) -> None:
            rows.append(
                {
                    "check_name": check_name,
                    "year": year,
                    "expected": expected,
                    "actual": actual,
                    "abs_delta": abs(actual - expected),
                    "pass": 1 if abs(actual - expected) <= 1e-6 else 0,
                    "detail": detail,
                }
            )

        region_codes = {
            _safe_int(r.region_code)
            for r in self.regions
            if _safe_int(r.region_code) > 0
        }
        add(
            check_name="region_count_target",
            expected=float(self.config.target_region_count),
            actual=float(len(region_codes)),
            detail="Distinct region codes in active model state",
        )

        years = sorted(
            {
                _safe_int(row.get("year"))
                for row in self._regional_output_rows
                if _safe_int(row.get("year")) > 0
            }
        )
        for year in years:
            reg_rows = [row for row in self._regional_output_rows if _safe_int(
                row.get("year")) == year]
            add(
                check_name="regional_rows_per_year",
                year=year,
                expected=float(self.config.target_region_count),
                actual=float(len(reg_rows)),
                detail="Regional output rows in yearly report",
            )

            regional_ops = sum(_to_float(
                row.get("Emissions from power plant operations (kg CO2e)")) for row in reg_rows)
            regional_con = sum(_to_float(row.get(
                "Emissions from power plant construction (kg CO2e)")) for row in reg_rows)
            nat_row = next((r for r in self._national_output_rows if _safe_int(
                r.get("year")) == year), None)
            nat_ops = _to_float(nat_row.get(
                "Emissions from power plant operations (kg CO2e)")) if nat_row else 0.0
            nat_con = _to_float(nat_row.get(
                "Emissions from power plant construction (kg CO2e)")) if nat_row else 0.0

            add(
                check_name="national_vs_regional_ops_emission",
                year=year,
                expected=regional_ops,
                actual=nat_ops,
                detail="National ops emission equals sum of regional ops emissions",
            )
            add(
                check_name="national_vs_regional_construction_emission",
                year=year,
                expected=regional_con,
                actual=nat_con,
                detail="National construction emission equals sum of regional construction emissions",
            )

            macro_rows = [r for r in self.leconomic_impact if _safe_int(
                r.get("year")) == year]
            macro_expected = _to_float(
                macro_rows[-1]["macro_impact"]) if macro_rows else 0.0
            macro_actual = _to_float(nat_row.get(
                "Economic output (million USD)")) if nat_row else 0.0
            add(
                check_name="economic_output_alignment",
                year=year,
                expected=macro_expected,
                actual=macro_actual,
                detail="National economic output aligned with LEconomicImpact",
            )

            emission_rows = [
                row for row in self._emission_parity_rows if _safe_int(row.get("year")) == year
            ]
            add(
                check_name="emission_parity_row_count",
                year=year,
                expected=float(self.config.target_region_count),
                actual=float(len(emission_rows)),
                detail="Emission parity rows produced per region",
            )

            if self.enable_carbon_market:
                if self.skip_detailed_market_records:
                    bought = 0.0
                    sold = 0.0
                    trade_balance_detail = (
                        "Skipped: detailed trade rows are disabled by fast mode "
                        "(--skip-detailed-market-records)."
                    )
                else:
                    trade_rows = [
                        r
                        for r in self._carbon_ledger_rows
                        if _safe_int(r.get("year")) == year and str(r.get("row_type")) == "trade"
                    ]
                    bought = sum(
                        _to_float(r.get("quantity_tco2"))
                        for r in trade_rows
                        if _safe_int(r.get("buyer_uid")) > 0 and _safe_int(r.get("seller_uid")) > 0
                    )
                    sold = sum(
                        _to_float(r.get("quantity_tco2"))
                        for r in trade_rows
                        if _safe_int(r.get("buyer_uid")) > 0 and _safe_int(r.get("seller_uid")) > 0
                    )
                    trade_balance_detail = (
                        "Plant-level allowance bought volume equals sold volume "
                        "(auction excluded)."
                    )
                add(
                    check_name="carbon_trade_balance",
                    year=year,
                    expected=bought,
                    actual=sold,
                    detail=trade_balance_detail,
                )
                gap = _to_float(self._carbon_compliance_summary_by_year.get(
                    year, {}).get("compliance_gap_tco2"))
                if gap <= 0.0:
                    comp_rows = [r for r in self._compliance_rows if _safe_int(
                        r.get("year")) == year]
                    gap = sum(_to_float(r.get("compliance_gap_tco2"))
                              for r in comp_rows)
                add(
                    check_name="carbon_compliance_gap_non_negative",
                    year=year,
                    expected=max(gap, 0.0),
                    actual=gap,
                    detail="Compliance gap is non-negative by construction.",
                )

        return _to_output_df(rows)

    def _sync_region_years(self) -> None:
        """Keep RegionAgent RYear aligned with the model year."""
        for region in self.regions:
            region.RYear = self.year
            region.nl["RYear"] = self.year

    def _sync_power_plants(self) -> None:
        """Sync PPActive and copy tech attributes into power plants for current year."""
        if self.year == 2016 and not self._rolled_up_2016:
            self._apply_2016_capacity_rollup()
            self._rolled_up_2016 = True
        owner_derated_mwh_day: dict[int, float] = {}
        total_derated_mwh_day = 0.0
        for pp in self.power_plants:
            if _safe_int(getattr(pp, "PPEndogenousBuildFlag", 0)) == 1:
                commissioning_year = _safe_int(
                    getattr(pp, "PPEndogenousBuildCommissioningYear", getattr(pp, "PPYear", 0)))
                if (
                    commissioning_year > 0
                    and self.year >= commissioning_year
                    and pp.unique_id not in self._endogenous_build_commissioned_uids
                ):
                    self._endogenous_build_commissioned_uids.add(pp.unique_id)
                    self._endogenous_build_timeline_rows.append(
                        {
                            "event": "commissioned",
                            "year": int(self.year),
                            "region_code": _safe_int(pp.PPRegion),
                            "plant_uid": _safe_int(pp.unique_id),
                            "PPCode": _safe_int(pp.PPCode),
                            "PPOwner": _safe_int(pp.PPOwner),
                            "PPPowerPlantName": str(getattr(pp, "PPPowerPlantName", "") or ""),
                            "PPL3Machine": str(getattr(pp, "PPL3Machine", "") or ""),
                            "queued_year": _safe_int(getattr(pp, "PPEndogenousBuildQueuedYear", 0)),
                            "commissioning_year": commissioning_year,
                            "construction_period_years": max(
                                0,
                                commissioning_year -
                                _safe_int(
                                    getattr(pp, "PPEndogenousBuildQueuedYear", self.year)),
                            ),
                            "planned_capacity_mw": _to_float(pp.PPCapacity),
                            "planned_dispatch_basis_mwh_day": 0.0,
                        }
                    )
            lifetime_active = _is_pp_within_operating_lifetime(
                pp, self.year, self)
            policy_retire_year = self._pp_forced_retirement_year_by_uid.get(
                pp.unique_id)
            policy_retired = policy_retire_year is not None and self.year >= int(
                policy_retire_year)
            # NetLogo parity convention:
            # - 2010-2016 path does not use PPActive as a selector.
            # - 2017+ non-emission path uses ActiveStatus=0 selection.
            # - 2017+ emission path uses ActiveStatus=1 selection.
            if policy_retired:
                pp.PPActive = 0
            elif not lifetime_active:
                pp.PPActive = 0
            elif pp.PPYear is None or pp.PPYear > self.year:
                pp.PPActive = 0
            elif self.year <= 2016:
                pp.PPActive = 1
            elif self.emission_constraint:
                pp.PPActive = 1
            else:
                pp.PPActive = 0
            pp.nl["PPActive"] = pp.PPActive
            pp.nl["PPRetiredByLifetime"] = 0 if lifetime_active else 1
            pp.nl["PPRetiredByPolicy"] = 1 if policy_retired else 0
            if not isinstance(pp.PPInterestPayment, list):
                pp.PPInterestPayment = []
            pp.nl["PPInterestPayment"] = pp.PPInterestPayment
            pp.PPAllowanceBalance_tCO2 = _to_float(
                self._pp_allowance_balance_tco2.get(pp.unique_id, 0.0)
            )
            pp.PPCarbonPayment_USD = _to_float(
                pp.nl.get("PPCarbonPayment_USD"))
            pp.PPCarbonRevenue_USD = _to_float(
                pp.nl.get("PPCarbonRevenue_USD"))
            pp.PPComplianceGap_tCO2 = _to_float(
                pp.nl.get("PPComplianceGap_tCO2"))
            pp.PPCarbonPenalty_USD = _to_float(
                pp.nl.get("PPCarbonPenalty_USD"))
            pp.PPAbated_tCO2 = _to_float(pp.nl.get("PPAbated_tCO2"))
            pp.nl["PPAllowanceBalance_tCO2"] = pp.PPAllowanceBalance_tCO2

            tech = _select_technology(self._tech_index, pp, self)
            if tech is None:
                # Keep dispatch inputs physically valid even when tech mapping is missing.
                _compute_pp_derived(pp, self)
            else:
                _apply_tech_to_pp(pp, tech)
                _apply_sensitivity_controls(pp, self)
                _apply_tech_escalation(pp, tech, self)
                _update_fuel_cost(pp, self)
                _apply_revenue_requirement_costs(pp, self)
                _compute_pp_derived(pp, self)

            derated = max(0.0, _to_float(pp.PPDeratedAvailableProduction))
            total_derated_mwh_day += derated
            owner_code = _safe_int(pp.PPOwner)
            owner_derated_mwh_day[owner_code] = owner_derated_mwh_day.get(
                owner_code, 0.0) + derated
            self._availability_calibration_rows.append(
                {
                    "year": self.year,
                    "row_type": "machine",
                    "plant_uid": _safe_int(pp.unique_id),
                    "PPRegion": _safe_int(pp.PPRegion),
                    "PPCode": _safe_int(pp.PPCode),
                    "PPOwner": owner_code,
                    "PPPowerPlantName": str(getattr(pp, "PPPowerPlantName", "") or ""),
                    "PPL3Machine": str(getattr(pp, "PPL3Machine", "") or ""),
                    "PPCapacity_mw": _to_float(pp.PPCapacity),
                    "PPCF_percent": _to_float(pp.PPCF),
                    "PPNettoProduction2026_MWh": _to_float(getattr(pp, "PPNettoProduction2026_MWh", 0.0)),
                    "net_cf_2026": _to_float(getattr(pp, "PPNetCF2026", 0.0)),
                    "cf_fraction_reference": _clamp_float(_to_float(pp.PPCF) / 100.0, 0.0, 1.0),
                    "eaf_raw_before_clip": _to_float(getattr(pp, "PPEAFRaw", 1.0)),
                    "eaf_base": _to_float(getattr(pp, "PPEAFBase", 1.0)),
                    "eaf_effective": _to_float(getattr(pp, "PPEAFEffective", 1.0)),
                    "planned_outage_share": _to_float(getattr(pp, "PPPlannedOutageShare", 0.0)),
                    "forced_outage_flag": _safe_int(getattr(pp, "PPForcedOutageFlag", 0)),
                    "outage_seed_base": _safe_int(getattr(pp, "PPOutageSeedBase", 0)),
                    "outage_draw_u01": _to_float(getattr(pp, "PPOutageDrawU01", 0.0)),
                    "availability_variance_factor": _to_float(getattr(pp, "PPAvailabilityVarianceFactor", 1.0)),
                    "outage_override_applied": _safe_int(getattr(pp, "PPOutageOverrideApplied", 0)),
                    "outage_schedule_applied": _safe_int(getattr(pp, "PPOutageScheduleApplied", 0)),
                    "eaf_fallback_flag": _safe_int(getattr(pp, "PPEAFFallbackFlag", 0)),
                    "eaf_fallback_reason": str(getattr(pp, "PPEAFFallbackReason", "") or ""),
                    "derated_available_mwh_day": derated,
                    "derated_available_mwh_year": derated * 365.0,
                }
            )

        total_derated_mwh_year = total_derated_mwh_day * 365.0
        for owner_code, owner_derated in sorted(owner_derated_mwh_day.items()):
            share = owner_derated / total_derated_mwh_day if total_derated_mwh_day > 0.0 else 0.0
            self._availability_calibration_rows.append(
                {
                    "year": self.year,
                    "row_type": "owner_share_check",
                    "PPOwner": owner_code,
                    "owner_derated_available_mwh_day": owner_derated,
                    "owner_derated_available_mwh_year": owner_derated * 365.0,
                    "owner_share_of_derated_available": share,
                    "system_derated_available_mwh_year": total_derated_mwh_year,
                }
            )

    def _record_dispatch_contract_shortfall(
        self,
        *,
        region_code: int,
        pps: list[PowerPlantAgent],
        result: Dict[str, Any],
        penalty_cost_per_mwh: float,
    ) -> None:
        shortfall_map_raw = result.get("contract_shortfall_by_uid", {})
        shortfall_map = (
            cast(dict[int, float], shortfall_map_raw)
            if isinstance(shortfall_map_raw, dict)
            else {}
        )
        for pp in pps:
            if _safe_int(pp.PPOwner) != 1:
                pp.PPContractShortfall = 0.0
                pp.PPContractShortfallPenaltyCost = 0.0
                pp.nl["PPContractShortfall"] = 0.0
                pp.nl["PPContractShortfallPenaltyCost"] = 0.0
                continue
            dispatch_total = (
                max(0.0, _to_float(pp.PPPeak_Production))
                + max(0.0, _to_float(pp.PPCycle_Production))
                + max(0.0, _to_float(pp.PPBase_Production))
            )
            contract_min = max(0.0, _to_float(pp.PPContractMinProduction))
            solver_shortfall = max(0.0, _to_float(
                shortfall_map.get(_safe_int(pp.unique_id), 0.0)))
            computed_shortfall = max(0.0, contract_min - dispatch_total)
            contract_shortfall = max(solver_shortfall, computed_shortfall)
            penalty_cost = contract_shortfall * max(0.0, penalty_cost_per_mwh)
            pp.PPContractShortfall = contract_shortfall
            pp.PPContractShortfallPenaltyCost = penalty_cost
            pp.nl["PPContractShortfall"] = contract_shortfall
            pp.nl["PPContractShortfallPenaltyCost"] = penalty_cost
            self._dispatch_contract_shortfall_rows.append(
                {
                    "year": self.year,
                    "region_code": region_code,
                    "plant_uid": _safe_int(pp.unique_id),
                    "PPRegion": _safe_int(pp.PPRegion),
                    "PPCode": _safe_int(pp.PPCode),
                    "PPOwner": _safe_int(pp.PPOwner),
                    "PPPowerPlantName": str(getattr(pp, "PPPowerPlantName", "") or ""),
                    "PPL3Machine": str(getattr(pp, "PPL3Machine", "") or ""),
                    "contract_min_mwh_day": contract_min,
                    "dispatch_total_mwh_day": dispatch_total,
                    "contract_shortfall_mwh_day": contract_shortfall,
                    "shortfall_penalty_cost_idr_day": penalty_cost,
                    "shortfall_penalty_cost_usd_day": penalty_cost / max(self._fx_rate_idr_per_usd(self.year), 1e-9),
                    "top_mode": self.top_mode,
                    "ipp_production_percent_cf": self.IPP_Production,
                    "ets_enabled": 1 if self.enable_carbon_market else 0,
                    "fluctuation_limit_percent": _to_float(result.get("fluctuation_limit_percent")),
                    "intermittent_limit_mwh_day": _to_float(result.get("intermittent_limit_mwh_day")),
                    "intermittent_dispatch_mwh_day": _to_float(result.get("intermittent_dispatch_mwh_day")),
                    "intermittent_cap_binding": _safe_int(result.get("intermittent_cap_binding")),
                }
            )

    def _record_dispatch_constraint_status(
        self,
        *,
        region: RegionAgent,
        result: Dict[str, Any],
        stage: str,
    ) -> None:
        region_code = _safe_int(getattr(region, "region_code", 0))
        intermittent_limit = max(0.0, _to_float(
            result.get("intermittent_limit_mwh_day")))
        intermittent_dispatch = max(0.0, _to_float(
            result.get("intermittent_dispatch_mwh_day")))
        intermittent_binding = _safe_int(
            result.get("intermittent_cap_binding"))
        if intermittent_binding not in {0, 1}:
            intermittent_binding = 1 if (
                intermittent_limit > 0.0 and intermittent_dispatch >= (
                    intermittent_limit - 1e-9)
            ) else 0
        self._dispatch_constraint_rows.append(
            {
                "year": self.year,
                "region_code": region_code,
                "stage": stage,
                "dispatch_success": 1 if bool(result.get("success", True)) else 0,
                "ets_enabled": 1 if self.enable_carbon_market else 0,
                "ipp_production_percent_cf": self.IPP_Production,
                "fluctuation_limit_percent": _to_float(result.get("fluctuation_limit_percent", self.FluctuationLimit)),
                "intermittent_limit_mwh_day": intermittent_limit,
                "intermittent_dispatch_mwh_day": intermittent_dispatch,
                "intermittent_cap_binding": intermittent_binding,
                "contract_shortfall_total_mwh_day": _to_float(result.get("contract_shortfall_total_mwh_day")),
                "contract_shortfall_penalty_cost_idr_day": _to_float(result.get("contract_shortfall_penalty_cost_day")),
                "top_mode": self.top_mode,
            }
        )

    def _apply_2016_capacity_rollup(self) -> None:
        """NetLogo 2016 parity: merge 2015 capacities into 2016 PP agents."""
        by_key_2015: dict[tuple[int, int, int], list[PowerPlantAgent]] = {}
        by_key_2016: dict[tuple[int, int, int], list[PowerPlantAgent]] = {}
        for pp in self.power_plants:
            region = _safe_int(pp.PPRegion)
            code = _safe_int(pp.PPCode)
            owner = _safe_int(pp.PPOwner)
            if region <= 0 or code <= 0 or owner < 0:
                continue
            key = (region, code, owner)
            if _safe_int(pp.PPYear) == 2015:
                by_key_2015.setdefault(key, []).append(pp)
            elif _safe_int(pp.PPYear) == 2016:
                by_key_2016.setdefault(key, []).append(pp)

        if not by_key_2015:
            return

        new_agents: list[PowerPlantAgent] = []
        for key, pps_2015 in by_key_2015.items():
            cap_2015 = sum(_to_float(pp.PPCapacity) for pp in pps_2015)
            if cap_2015 <= 0:
                continue

            existing_2016 = by_key_2016.get(key, [])
            if existing_2016:
                target = existing_2016[0]
                target.PPCapacity = _to_float(target.PPCapacity) + cap_2015
                target.nl["PPCapacity"] = target.PPCapacity
                continue

            # Create missing 2016 PP agent by cloning first 2015 agent (NetLogo hatch parity).
            source = pps_2015[0]
            clone = PowerPlantAgent(
                len(self.power_plants) + len(new_agents), self)
            clone.PPRegion = source.PPRegion
            clone.PPCode = source.PPCode
            clone.PPOwner = source.PPOwner
            clone.PPOwnerName = source.PPOwnerName
            clone.PPTechnologyName = source.PPTechnologyName
            clone.PPIdentitySource = source.PPIdentitySource
            clone.PPPowerPlantName = source.PPPowerPlantName
            clone.PPL3Machine = source.PPL3Machine
            clone.PPCarbonTradeCategory = source.PPCarbonTradeCategory
            clone.PPYear = 2016
            clone.PPCapacity = cap_2015
            clone.nl = dict(source.nl)
            clone.nl["PPYear"] = 2016
            clone.nl["PPCapacity"] = cap_2015
            new_agents.append(clone)

        if new_agents:
            self.power_plants.extend(new_agents)

    def validate_power_plants(self) -> Dict[str, Any]:
        """Quick sanity checks for power plant agent expansion."""
        by_year: Dict[int, int] = {}
        by_region: Dict[int, int] = {}

        for pp in self.power_plants:
            year = pp.PPYear
            region = pp.PPRegion
            if isinstance(year, int):
                by_year[year] = by_year.get(year, 0) + 1
            if isinstance(region, int):
                by_region[region] = by_region.get(region, 0) + 1

        return {
            "total": len(self.power_plants),
            "by_year": dict(sorted(by_year.items())),
            "by_region": dict(sorted(by_region.items())),
        }

    def validate_regions(self) -> Dict[str, Any]:
        """Quick sanity checks for region-agent parity and code coverage."""
        codes = sorted(
            {
                _safe_int(region.region_code)
                for region in self.regions
                if _safe_int(region.region_code) > 0
            }
        )
        return {
            "total": len(self.regions),
            "codes": codes,
            "min_code": min(codes) if codes else None,
            "max_code": max(codes) if codes else None,
            "has_target_count": len(codes) == self.config.target_region_count,
        }

    def get_model_outputs(self) -> "pd.DataFrame":
        return self.datacollector.get_model_vars_dataframe()

    def get_region_outputs(self) -> "pd.DataFrame":
        df = self.datacollector.get_agent_vars_dataframe()
        if "region_code" in df.columns:
            return df[df["region_code"].notna()].copy()
        return df


# ---- Helpers ----

def _iter_rows(data: Any) -> Iterable[Dict[str, Any]]:
    # pandas.DataFrame
    if hasattr(data, "to_dict"):
        return data.to_dict(orient="records")  # type: ignore

    # list of dict rows
    if isinstance(data, list):
        return cast(list[Dict[str, Any]], data)

    raise TypeError("Unsupported data type for rows")


def _expand_region_rows(
    rows: list[Dict[str, Any]],
    *,
    target_region_count: int,
) -> list[Dict[str, Any]]:
    """Pad region rows so model can run with a target region count."""
    if target_region_count <= 0:
        return rows

    by_code: dict[int, Dict[str, Any]] = {}
    for row in rows:
        code = _safe_int(row.get("region_code"))
        if code <= 0:
            continue
        by_code[code] = row

    for code in range(1, target_region_count + 1):
        if code in by_code:
            continue
        by_code[code] = {
            "region_code": code,
            "region_name": f"Region {code}",
            "commercial_demand": {},
            "residential_demand": {},
            "industrial_demand": {},
            "public_demand": {},
            "peak_load": {},
            "emission": {},
            "demand_share": {
                "households": 0.0,
                "industry": 0.0,
                "business": 0.0,
                "public": 0.0,
            },
        }

    return [by_code[code] for code in sorted(by_code.keys())]


def _apply_region_nl_mappings(region: RegionAgent) -> None:
    """Attach NetLogo-style variable names to RegionAgent.

    We keep a `nl` dict for exact NetLogo names and also assign Python-friendly
    attributes using underscores for downstream logic.
    """

    nl: Dict[str, Any] = {}

    def set_var(nl_name: str, value: Any) -> None:
        nl[nl_name] = value
        py_name = nl_name.replace("-", "_")
        setattr(region, py_name, value)

    set_var("RCode-r", region.region_code)
    set_var("RYear", None)

    set_var("RCommercial-demand", region.commercial_demand or {})
    set_var("RResidential-demand", region.residential_demand or {})
    set_var("RIndustrial-demand", region.industrial_demand or {})
    set_var("RPublic-demand", region.public_demand or {})
    set_var("RPeak-load", region.peak_load or {})
    set_var("RTotal-demand", None)

    set_var("RCommercial-peakweight", None)
    set_var("RResidential-peakweight", None)
    set_var("RIndustrial-peakweight", None)
    set_var("RPublic-peakweight", None)
    set_var("RPeak-Period", None)
    set_var("RPeak-final", None)

    set_var("RGHGOps", None)
    set_var("RGHGCon", None)
    set_var("RSteel", None)
    set_var("RAluminium", None)
    set_var("RConcrete", None)
    set_var("REnergy", None)

    set_var("REmission", region.emission or {})
    set_var("RTotalFixCost", None)
    set_var("RElectricityCost", None)
    set_var("RTotalCost", None)
    set_var("ROptimisedCost", None)
    set_var("RSupplyCost", None)

    set_var("RSupply-PLN", None)
    set_var("RSupply-IPP", None)
    set_var("RSupply-Rent", None)
    set_var("RSupply-peak", None)
    set_var("RSupply-cycle", None)
    set_var("RSupply-base", None)
    set_var("RSupply", None)
    set_var("RInvestment-value", None)
    set_var("RFinalDemand", None)
    set_var("RInterestPayment", None)

    set_var("RP_MHP", None)
    set_var("RP_Hydro", None)
    set_var("RP_Solar", None)
    set_var("RP_Wind", None)
    set_var("RP_Geothermal", None)
    set_var("RP_Biomass", None)
    set_var("RP_Biogas", None)

    # Demand share from 2010 (households/industry/business/public)
    demand_share = region.demand_share or {}
    set_var("RCommercial-peakweight", demand_share.get("business"))
    set_var("RResidential-peakweight", demand_share.get("households"))
    set_var("RIndustrial-peakweight", demand_share.get("industry"))
    set_var("RPublic-peakweight", demand_share.get("public"))

    region.nl = nl


def _value_for_year(series: Any, year: int) -> float:
    if isinstance(series, dict):
        return _series_value_for_year(series, int(year), clamp_non_negative=True)
    return float(series or 0.0)


def _series_value_for_year(
    series: Any,
    year: int,
    *,
    clamp_non_negative: bool = True,
) -> float:
    """Return yearly value with interpolation/extrapolation support.

    Rules:
    - Exact year: return exact value.
    - Missing year inside known range: linear interpolation.
    - Year before first point: hold first value.
    - Year after last point: linear trend from last up-to-5 points.
    """
    points = _series_points(series)
    if not points:
        return 0.0

    values_by_year = {y: v for y, v in points}
    if year in values_by_year:
        value = values_by_year[year]
        return max(value, 0.0) if clamp_non_negative else value

    first_year, first_val = points[0]
    last_year, last_val = points[-1]

    if year < first_year:
        return max(first_val, 0.0) if clamp_non_negative else first_val

    # Interpolate if the requested year is between known points.
    if year < last_year:
        left: tuple[int, float] | None = None
        right: tuple[int, float] | None = None
        for y, v in points:
            if y < year:
                left = (y, v)
                continue
            if y > year:
                right = (y, v)
                break
        if left is not None and right is not None and right[0] != left[0]:
            frac = (year - left[0]) / (right[0] - left[0])
            value = left[1] + frac * (right[1] - left[1])
            return max(value, 0.0) if clamp_non_negative else value
        value = last_val
        return max(value, 0.0) if clamp_non_negative else value

    # Extrapolate beyond last known point with linear trend (last up-to-5 points).
    window = points[-min(5, len(points)):]
    if len(window) >= 2:
        x = np.asarray([float(y) for y, _ in window], dtype=float)
        yv = np.asarray([float(v) for _, v in window], dtype=float)
        if np.std(x) > 0:
            slope = float(np.polyfit(x, yv, 1)[0])
        else:
            slope = 0.0
        value = last_val + slope * float(year - last_year)
    else:
        value = last_val
    return max(value, 0.0) if clamp_non_negative else value


def _series_value_for_year_bidirectional(
    series: Any,
    year: int,
    *,
    clamp_non_negative: bool = True,
    edge_window: int = 5,
) -> float:
    """Return value with interpolation and linear extrapolation on both sides.

    This is used for policy trajectories where we only have anchor years
    (for example 2025-2034) but need a full simulation horizon.
    """
    points = _series_points(series)
    if not points:
        return 0.0

    values_by_year = {y: v for y, v in points}
    if year in values_by_year:
        value = values_by_year[year]
        return max(value, 0.0) if clamp_non_negative else value

    first_year, first_val = points[0]
    last_year, last_val = points[-1]

    if first_year < year < last_year:
        left: tuple[int, float] | None = None
        right: tuple[int, float] | None = None
        for y, v in points:
            if y < year:
                left = (y, v)
                continue
            if y > year:
                right = (y, v)
                break
        if left is not None and right is not None and right[0] != left[0]:
            frac = (year - left[0]) / (right[0] - left[0])
            value = left[1] + frac * (right[1] - left[1])
            return max(value, 0.0) if clamp_non_negative else value
        value = first_val
        return max(value, 0.0) if clamp_non_negative else value

    # Backward extrapolation (before first anchor).
    if year < first_year:
        window = points[: min(max(2, edge_window), len(points))]
        if len(window) >= 2:
            x = np.asarray([float(y) for y, _ in window], dtype=float)
            yv = np.asarray([float(v) for _, v in window], dtype=float)
            slope = float(np.polyfit(x, yv, 1)[0]) if np.std(x) > 0 else 0.0
            value = first_val - slope * float(first_year - year)
        else:
            value = first_val
        return max(value, 0.0) if clamp_non_negative else value

    # Forward extrapolation (after last anchor).
    window = points[-min(max(2, edge_window), len(points)):]
    if len(window) >= 2:
        x = np.asarray([float(y) for y, _ in window], dtype=float)
        yv = np.asarray([float(v) for _, v in window], dtype=float)
        slope = float(np.polyfit(x, yv, 1)[0]) if np.std(x) > 0 else 0.0
        value = last_val + slope * float(year - last_year)
    else:
        value = last_val
    return max(value, 0.0) if clamp_non_negative else value


def _series_points(series: Any) -> list[tuple[int, float]]:
    if not isinstance(series, dict):
        return []
    out: list[tuple[int, float]] = []
    for raw_year, raw_value in cast(Dict[Any, Any], series).items():
        year: int | None
        if isinstance(raw_year, int):
            year = raw_year
        else:
            text = str(raw_year).strip()
            year = int(text) if text.isdigit() else None
        if year is None:
            continue
        out.append((year, _to_float(raw_value)))
    out.sort(key=lambda item: item[0])
    # Common input pattern: future columns exist but are empty in CSVs and become trailing zeros.
    # Treat those trailing zeros as missing so interpolation/extrapolation can continue from
    # the last informative point.
    if out:
        last_nonzero_idx = -1
        for idx, (_y, val) in enumerate(out):
            if abs(val) > 1e-12:
                last_nonzero_idx = idx
        if 0 <= last_nonzero_idx < (len(out) - 1):
            out = out[: last_nonzero_idx + 1]
    return out


def _apply_tech_nl_mappings(tech: TechnologyAgent, row: Dict[str, Any]) -> None:
    """Attach NetLogo-style variable names to TechnologyAgent."""
    nl: Dict[str, Any] = {}

    def set_var(nl_name: str, value: Any) -> None:
        nl[nl_name] = value
        py_name = nl_name.replace("-", "_")
        setattr(tech, py_name, value)

    int_fields = {"TCode", "Tyear", "TRegion", "TOwner", "TLifetime"}
    int_fields.add("TCarbonTradeCategory")
    float_fields = {
        "TCapacity",
        "TCF",
        "TAnnual-Efficiency-Loss",
        "TCapital-Cost",
        "TFuel-Cost",
        "TVarOM-Cost",
        "TDepreciation",
        "TLabourCost",
        "TRent-Cost",
        "TConstruction-Period",
        "TGHGCon",
        "TSteel",
        "TAluminium",
        "TConcrete",
        "TEnergy",
        "TGHGOps",
        "TEfficiency",
        "TMinLoad",
        "TRampRate",
        "TNettoProduction2026_MWh",
    }
    for csv_col, nl_name in TECH_COLUMN_MAP.items():
        if csv_col in row:
            value = row[csv_col]
            if nl_name in int_fields:
                set_var(nl_name, _safe_int(value))
            elif nl_name in float_fields:
                set_var(nl_name, _to_float(value))
            else:
                set_var(nl_name, value)
        else:
            if nl_name not in nl:
                set_var(nl_name, None)

    tech.nl = nl


def _apply_pp_nl_mappings(pp: PowerPlantAgent, row: Dict[str, Any]) -> None:
    """Attach NetLogo-style variable names to PowerPlantAgent."""
    nl: Dict[str, Any] = {}

    def set_var(nl_name: str, value: Any) -> None:
        nl[nl_name] = value
        py_name = nl_name.replace("-", "_")
        setattr(pp, py_name, value)

    int_fields = {"PPYear", "PPRegion", "PPCode",
                  "PPOwner", "PPCarbonTradeCategory"}
    float_fields = {"PPCapacity", "PPNettoProduction2026_MWh"}
    for field, nl_name in PP_RECORD_MAP.items():
        if field in row:
            value = row[field]
            if nl_name in int_fields:
                set_var(nl_name, _safe_int(value))
            elif nl_name in float_fields:
                set_var(nl_name, _to_float(value))
            else:
                set_var(nl_name, value)
        else:
            set_var(nl_name, None)

    # Ensure base fields exist even if missing in row
    if "PPYear" not in nl:
        set_var("PPYear", None)

    # Additional NetLogo PowerPlants-own fields (placeholders for later stages)
    extra_fields = [
        "PPRegion",
        "PPCode",
        "PPCapacity",
        "PPCF",
        "PPAnnual-Efficiency-Loss",
        "PPCapital-Cost",
        "PPFuel-Cost",
        "PPVarOM-Cost",
        "PPFixOM-Cost",
        "PPDepreciation",
        "PPLabourCost",
        "PPRent-Cost",
        "PPConstruction-Period",
        "PPGHGCon",
        "PPSteel",
        "PPAluminium",
        "PPConcrete",
        "PPEnergy",
        "PPGHGOps",
        "PPEfficiency",
        "PPMinLoad",
        "PPRampRate",
        "PPInterestPayment",
        "PPOwner",
        "PPLifetime",
        "PPPeak-Production",
        "PPCycle-Production",
        "PPBase-Production",
        "PPMinProduction",
        "PPPeak-Cost",
        "PPCycle-Cost",
        "PPBase-Cost",
        "PPAvailableProduction",
        "PPMaxDailyProduction",
        "PPActive",
        "PPMaxProduction",
        "PPPowerPlantName",
        "PPL3Machine",
        "PPCarbonTradeCategory",
        "PPIdentitySource",
        "PPNettoProduction2026_MWh",
        "PPEAFBase",
        "PPEAFEffective",
        "PPDeratedAvailableProduction",
        "PPContractMinProduction",
        "PPContractShortfall",
        "PPContractShortfallPenaltyCost",
        "PPEAFFallbackFlag",
        "PPEAFFallbackReason",
        "PPPlannedOutageShare",
        "PPForcedOutageFlag",
        "PPNetCF2026",
        "PPEAFRaw",
        "PPOutageSeedBase",
        "PPOutageDrawU01",
        "PPAvailabilityVarianceFactor",
        "PPOutageOverrideApplied",
        "PPOutageScheduleApplied",
        "PPCarbonTax_USD",
    ]

    for name in extra_fields:
        if name not in nl:
            set_var(name, None)

    pp.nl = nl


def _apply_region_record(region: RegionAgent, row: Dict[str, Any]) -> None:
    region.region_code = row.get("region_code")
    region.region_name = row.get("region_name")
    region.commercial_demand = row.get("commercial_demand")
    region.residential_demand = row.get("residential_demand")
    region.industrial_demand = row.get("industrial_demand")
    region.public_demand = row.get("public_demand")
    region.peak_load = row.get("peak_load")
    region.emission = row.get("emission")
    region.demand_share = row.get("demand_share")
    region.industry_value = row.get("industry_value")
    region.services_value = row.get("services_value")


def _apply_tech_record(tech: TechnologyAgent, row: Dict[str, Any]) -> None:
    if "Code" in row:
        tech.TCode = _safe_int(row.get("Code"))
    if "Type" in row:
        tech.TTypeName = row.get("Type")


def _apply_pp_record(pp: PowerPlantAgent, row: Dict[str, Any]) -> None:
    if "region_code" in row:
        pp.PPRegion = _safe_int(row.get("region_code"))
    if "tech_code" in row:
        pp.PPCode = _safe_int(row.get("tech_code"))
    if "owner_code" in row:
        pp.PPOwner = _safe_int(row.get("owner_code"))
    if "owner_name" in row:
        pp.PPOwnerName = row.get("owner_name")
    if "technology" in row:
        pp.PPTechnologyName = row.get("technology")
    if "PPPowerPlantName" in row:
        pp.PPPowerPlantName = str(row.get("PPPowerPlantName") or "").strip()
    if "PPL3Machine" in row:
        pp.PPL3Machine = str(row.get("PPL3Machine") or "").strip()
    if "PPCarbonTradeCategory" in row:
        pp.PPCarbonTradeCategory = _safe_int(row.get("PPCarbonTradeCategory"))
    if "PPIdentitySource" in row:
        pp.PPIdentitySource = str(
            row.get("PPIdentitySource") or "").strip().lower()
    else:
        has_explicit_identity = bool(
            _normalize_token(pp.PPPowerPlantName) or _normalize_token(
                pp.PPL3Machine)
        )
        pp.PPIdentitySource = "explicit" if has_explicit_identity else "aggregated"
    if "PPYear" in row:
        pp.PPYear = _safe_int(row.get("PPYear"))
    if "PPCapacity" in row:
        pp.PPCapacity = _to_float(row.get("PPCapacity"))


def _index_tech(index: TechIndex, tech: TechnologyAgent) -> None:
    code = tech.TCode
    owner = tech.TOwner
    key: TechKey = (code, owner)
    index.setdefault(key, []).append(tech)
    index.setdefault((code, "any"), []).append(tech)


def _select_technology(
    index: TechIndex,
    pp: PowerPlantAgent,
    model: CarbonTippingABMModel,
) -> TechnologyAgent | None:
    _ = index

    def score(t: TechnologyAgent) -> tuple[int, int, int, int]:
        return (
            _safe_int(getattr(t, "Tyear", 0)),
            1 if _to_float(getattr(t, "TEfficiency", 0.0)) > 0 else 0,
            1 if _to_float(getattr(t, "TCF", 0.0)) > 0 else 0,
            1 if _to_float(getattr(t, "TCapacity", 0.0)) > 0 else 0,
        )

    year = pp.PPYear
    candidates, _ = model.candidate_tech_pool_for_pp(pp)
    if not candidates:
        return None
    if _pp_identity_is_explicit(pp):
        pp_name_token = _normalize_token(getattr(pp, "PPPowerPlantName", ""))
        if pp_name_token:
            plant_exact = [
                t
                for t in candidates
                if _normalize_token(getattr(t, "TPowerPlantName", "")) == pp_name_token
            ]
            if plant_exact:
                candidates = plant_exact
            else:
                plant_fuzzy = [
                    t
                    for t in candidates
                    if (
                        pp_name_token in _normalize_token(
                            getattr(t, "TPowerPlantName", ""))
                        or _normalize_token(getattr(t, "TPowerPlantName", "")) in pp_name_token
                    )
                ]
                if plant_fuzzy:
                    candidates = plant_fuzzy
        pp_machine_token = _normalize_token(getattr(pp, "PPL3Machine", ""))
        if pp_machine_token:
            machine_exact = [
                t
                for t in candidates
                if _normalize_token(getattr(t, "TL3Machine", "")) == pp_machine_token
            ]
            if machine_exact:
                candidates = machine_exact
    if isinstance(year, int):
        target_year = year
        if model.freeze_tech_to_base_year and year >= model.tech_base_year:
            target_year = model.tech_base_year
        eligible = [t for t in candidates if isinstance(
            t.Tyear, int) and t.Tyear <= target_year]
        if eligible:
            return max(eligible, key=score)
    return max(candidates, key=score)


def _apply_tech_to_pp(pp: PowerPlantAgent, tech: TechnologyAgent) -> None:
    mappings = {
        "PPCF": "TCF",
        "PPAnnual-Efficiency-Loss": "TAnnual-Efficiency-Loss",
        "PPCapital-Cost": "TCapital-Cost",
        "PPFuel-Cost": "TFuel-Cost",
        "PPVarOM-Cost": "TVarOM-Cost",
        "PPDepreciation": "TDepreciation",
        "PPLabourCost": "TLabourCost",
        "PPRent-Cost": "TRent-Cost",
        "PPConstruction-Period": "TConstruction-Period",
        "PPGHGCon": "TGHGCon",
        "PPSteel": "TSteel",
        "PPAluminium": "TAluminium",
        "PPConcrete": "TConcrete",
        "PPEnergy": "TEnergy",
        "PPGHGOps": "TGHGOps",
        "PPEfficiency": "TEfficiency",
        "PPMinLoad": "TMinLoad",
        "PPRampRate": "TRampRate",
        "PPLifetime": "TLifetime",
        "PPCarbonTradeCategory": "TCarbonTradeCategory",
        "PPSystemTransmission": "TSystemTransmission",
        "PPPowerPlantName": "TPowerPlantName",
        "PPL3Machine": "TL3Machine",
        "PPNettoProduction2026_MWh": "TNettoProduction2026_MWh",
    }
    for pp_field, tech_field in mappings.items():
        if pp_field in {"PPPowerPlantName", "PPL3Machine"} and not _pp_identity_is_explicit(pp):
            continue
        value = getattr(tech, tech_field.replace("-", "_"), None)
        setattr(pp, pp_field.replace("-", "_"), value)
        pp.nl[pp_field] = value


def _apply_sensitivity_controls(pp: PowerPlantAgent, model: CarbonTippingABMModel) -> None:
    code = int(_to_float(pp.PPCode))
    _, technology_mult, var_mult, cf_delta = _sensitivity_for_code(model, code)

    pp.PPCapital_Cost = _to_float(pp.PPCapital_Cost) * technology_mult
    pp.PPVarOM_Cost = _to_float(pp.PPVarOM_Cost) * var_mult
    pp.PPCF = _clamp_float(_to_float(pp.PPCF) + cf_delta, 0.0, 100.0)

    if model.stochastic_enabled and model.stochastic_scale_percent > 0:
        pp.PPCapital_Cost *= _stochastic_multiplier(model)
        pp.PPVarOM_Cost *= _stochastic_multiplier(model)
        pp.PPCF = _clamp_float(
            pp.PPCF * _stochastic_multiplier(model), 0.0, 100.0)

    pp.nl["PPCapital-Cost"] = pp.PPCapital_Cost
    pp.nl["PPVarOM-Cost"] = pp.PPVarOM_Cost
    pp.nl["PPCF"] = pp.PPCF


def _apply_tech_escalation(
    pp: PowerPlantAgent,
    tech: TechnologyAgent,
    model: CarbonTippingABMModel,
) -> None:
    """Escalate post-2016 costs using NetLogo-style growth rules."""
    year = int(_to_float(pp.PPYear))
    if year <= model.tech_base_year:
        return

    code = int(_to_float(pp.PPCode))
    years_since_2015 = max(year - 2015, 0)
    years_since_2016 = max(year - 2016, 0)

    cap_growth = _code_value(model.l_capital_cost_2016_g, code)
    pp.PPCapital_Cost = _to_float(
        pp.PPCapital_Cost) * ((1.0 + (cap_growth / 100.0)) ** years_since_2015)

    base_var = _code_value(model.l_var_cost_2016, code)
    var_ref = base_var if base_var > 0 else _to_float(pp.PPVarOM_Cost)
    pp.PPVarOM_Cost = var_ref * \
        ((1.0 + (model.Escalation_OMCost / 100.0)) ** years_since_2015)

    base_labour = _code_value(model.l_labour_cost_2016, code)
    labour_ref = base_labour if base_labour > 0 else _to_float(pp.PPLabourCost)
    pp.PPLabourCost = labour_ref * \
        ((1.0 + (model.Escalation_OMCost / 100.0)) ** years_since_2016)

    # Keep efficiency trajectory endogenous for later data updates.
    if _to_float(pp.PPAnnual_Efficiency_Loss) > 0:
        annual_loss = _to_float(pp.PPAnnual_Efficiency_Loss) / 100.0
        pp.PPEfficiency = _to_float(
            pp.PPEfficiency) * ((1.0 - annual_loss) ** years_since_2016)

    pp.nl["PPCapital-Cost"] = pp.PPCapital_Cost
    pp.nl["PPVarOM-Cost"] = pp.PPVarOM_Cost
    pp.nl["PPLabourCost"] = pp.PPLabourCost
    pp.nl["PPEfficiency"] = pp.PPEfficiency


def _is_pp_within_operating_lifetime(
    pp: PowerPlantAgent,
    year: int,
    model: CarbonTippingABMModel,
) -> bool:
    if model.is_pp_policy_retired(pp.unique_id, year):
        return False
    if not model.enforce_operating_lifetime_retirement:
        return True
    commissioning_year = _safe_int(getattr(pp, "PPYear", 0))
    if commissioning_year <= 0:
        return True
    lifetime_years = _safe_int(getattr(pp, "PPLifetime", 0))
    if lifetime_years <= 0:
        return True
    return int(year) < (commissioning_year + lifetime_years)


def _pps_for_cost(
    pps: list[PowerPlantAgent],
    *,
    region_code: int,
    year: int,
    emission_constraint: bool,
    model: CarbonTippingABMModel | None = None,
) -> list[PowerPlantAgent]:
    def lifetime_ok(pp: PowerPlantAgent) -> bool:
        if model is None:
            return True
        return _is_pp_within_operating_lifetime(pp, year, model)

    if year <= 2016:
        return [
            pp
            for pp in pps
            if pp.PPRegion == region_code and pp.PPYear == year
            and lifetime_ok(pp)
        ]

    candidates = [
        pp
        for pp in pps
        if pp.PPRegion == region_code
        and pp.PPYear is not None
        and 2016 <= pp.PPYear <= year
        and lifetime_ok(pp)
    ]
    if emission_constraint:
        return [pp for pp in candidates if pp.PPActive == 1]
    return candidates


def _pps_for_dispatch(
    pps: list[PowerPlantAgent],
    *,
    region_code: int,
    year: int,
    emission_constraint: bool,
    model: CarbonTippingABMModel | None = None,
) -> list[PowerPlantAgent]:
    """Select dispatch pool with NetLogo year-window parity."""
    def lifetime_ok(pp: PowerPlantAgent) -> bool:
        if model is None:
            return True
        return _is_pp_within_operating_lifetime(pp, year, model)

    if year <= 2016:
        return [
            pp
            for pp in pps
            if pp.PPRegion == region_code and pp.PPYear == year
            and lifetime_ok(pp)
        ]

    candidates = [
        pp
        for pp in pps
        if pp.PPRegion == region_code
        and pp.PPYear is not None
        and 2016 <= pp.PPYear <= year
        and lifetime_ok(pp)
    ]
    if emission_constraint:
        return [pp for pp in candidates if _safe_int(pp.PPActive) == 1]
    return candidates


def _region_value(agent: Any, attr: str) -> Any:
    if isinstance(agent, RegionAgent):
        return getattr(agent, attr, None)
    return None


def _compute_macro_impact(
    regions: list[RegionAgent],
    io_matrix: list[list[float]],
    industry: float,
    services: float,
) -> float:
    if not io_matrix:
        return 0.0
    year = regions[0].RYear if regions else None
    if year is None:
        return 0.0

    def sum_list_item(values: list[float] | None, idx: int) -> float:
        if values is None or idx >= len(values):
            return 0.0
        return float(values[idx] or 0.0)

    coal = sum(sum_list_item(r.RFinalDemand, 0) +
               sum_list_item(r.RInvestment_value, 0) for r in regions)
    ccgt = sum(sum_list_item(r.RFinalDemand, 1) +
               sum_list_item(r.RInvestment_value, 1) for r in regions)
    ocgt = sum(sum_list_item(r.RFinalDemand, 2) +
               sum_list_item(r.RInvestment_value, 2) for r in regions)
    geo = sum(sum_list_item(r.RFinalDemand, 3) +
              sum_list_item(r.RInvestment_value, 3) for r in regions)
    hydro = sum(sum_list_item(r.RFinalDemand, 4) +
                sum_list_item(r.RInvestment_value, 4) for r in regions)
    mhp = sum(sum_list_item(r.RFinalDemand, 5) +
              sum_list_item(r.RInvestment_value, 5) for r in regions)
    wind = sum(sum_list_item(r.RFinalDemand, 6) +
               sum_list_item(r.RInvestment_value, 6) for r in regions)
    waste = sum(sum_list_item(r.RFinalDemand, 7) +
                sum_list_item(r.RInvestment_value, 7) for r in regions)
    biom = sum(sum_list_item(r.RFinalDemand, 8) +
               sum_list_item(r.RInvestment_value, 8) for r in regions)
    pv = sum(sum_list_item(r.RFinalDemand, 9) +
             sum_list_item(r.RInvestment_value, 9) for r in regions)
    diesel = sum(sum_list_item(r.RFinalDemand, 10) +
                 sum_list_item(r.RInvestment_value, 10) for r in regions)
    interest = sum(_to_float(r.RInterestPayment) for r in regions)

    final_demand = [
        industry,
        services,
        coal,
        ccgt,
        ocgt,
        geo,
        hydro,
        mhp,
        wind,
        waste,
        biom,
        pv,
        diesel,
        interest,
    ]

    n = min(len(io_matrix), len(final_demand))
    if n == 0:
        return 0.0
    total_effect = 0.0
    for i in range(n):
        row = io_matrix[i]
        total_effect += sum(_to_float(row[j]) * final_demand[j]
                            for j in range(min(len(row), n)))
    return total_effect


def _read_header(path: Path, sheet: str) -> list[str]:
    import pandas as pd

    pd_any: Any = pd
    df = cast("pd.DataFrame", pd_any.read_excel(path, sheet_name=sheet, header=None))
    return [str(c) for c in df.iloc[0].tolist()]


def _build_national_output(model_df: "pd.DataFrame", template_path: Path) -> "pd.DataFrame":
    headers = _read_header(template_path, "cek-NationalResults")
    out: "pd.DataFrame" = model_df.copy()
    if "year" not in out.columns:
        out["year"] = None
    extra = [col for col in out.columns if col not in headers]
    return out.reindex(columns=headers + extra)


def _to_output_df(rows: list[dict[str, Any]]) -> "pd.DataFrame":
    import pandas as pd

    return pd.DataFrame(rows)


def _build_regional_output(agent_df: "pd.DataFrame", template_path: Path) -> "pd.DataFrame":
    headers = _read_header(template_path, "cek-RegionalResults")
    out: "pd.DataFrame" = agent_df.copy()
    extra = [col for col in out.columns if col not in headers]
    return out.reindex(columns=headers + extra)


def _build_infeasibility_summary(rows: list[dict[str, Any]]) -> "pd.DataFrame":
    """Build a compact infeasibility summary grouped by year and region."""
    grouped: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for row in rows:
        key = (_safe_int(row.get("year")), _safe_int(row.get("region_code")))
        grouped.setdefault(key, []).append(row)

    summary_rows: list[dict[str, Any]] = []
    for (year, region_code), events in sorted(grouped.items()):
        if not events:
            continue
        first = events[0]
        last = events[-1]
        stages = [str(e.get("stage") or "") for e in events]
        unique_stages: list[str] = []
        for s in stages:
            if s and s not in unique_stages:
                unique_stages.append(s)

        active_pp = max(_safe_int(e.get("active_pp_count")) for e in events)
        elig_peak = max(_safe_int(e.get("eligible_peak_count"))
                        for e in events)
        elig_cycle = max(_safe_int(e.get("eligible_cycle_count"))
                         for e in events)
        total_demand = max(_to_float(e.get("total_demand_mwh_day"))
                           for e in events)
        avail_prod = max(_to_float(e.get("available_production_mwh_day"))
                         for e in events)
        blocker_counts: dict[str, int] = {}
        for e in events:
            hint = str(e.get("blocker_hint") or "")
            if hint:
                blocker_counts[hint] = blocker_counts.get(hint, 0) + 1
        dominant_blocker = (
            max(blocker_counts.items(), key=lambda kv: kv[1])[
                0] if blocker_counts else ""
        )
        peak_ramp_supply = max(
            _to_float(e.get("peak_ramp_supply_mwh_day")) for e in events)
        cycle_ramp_supply = max(
            _to_float(e.get("cycle_ramp_supply_mwh_day")) for e in events)
        base_supply = max(_to_float(e.get("base_supply_mwh_day"))
                          for e in events)
        peak_demand = max(_to_float(e.get("peak_demand_mwh_day"))
                          for e in events)
        cycle_demand = max(_to_float(e.get("cycle_demand_mwh_day"))
                           for e in events)
        base_demand = max(_to_float(e.get("base_demand_mwh_day"))
                          for e in events)

        summary_rows.append(
            {
                "year": year,
                "region_code": region_code,
                "events": len(events),
                "stages": " | ".join(unique_stages),
                "first_stage": unique_stages[0] if unique_stages else "",
                "last_stage": str(last.get("stage") or ""),
                "last_lp_status": _safe_int(last.get("lp_status")),
                "last_lp_message": str(last.get("lp_message") or ""),
                "expected_production_constraint_mode": str(
                    last.get("expected_production_constraint_mode") or ""
                ),
                "actual_production_constraint_mode": str(
                    last.get("actual_production_constraint_mode") or ""
                ),
                "production_mode_mismatch_events": sum(
                    1
                    for e in events
                    if _safe_int(e.get("production_constraint_mode_match")) == 0
                ),
                "active_pp_count": active_pp,
                "eligible_peak_count": elig_peak,
                "eligible_cycle_count": elig_cycle,
                "eligible_peak_share": (elig_peak / active_pp) if active_pp > 0 else 0.0,
                "eligible_cycle_share": (elig_cycle / active_pp) if active_pp > 0 else 0.0,
                "total_capacity_mw": max(_to_float(e.get("total_capacity_mw")) for e in events),
                "available_production_mwh_day": avail_prod,
                "total_demand_mwh_day": total_demand,
                "supply_to_demand_ratio": (avail_prod / total_demand) if total_demand > 0 else 0.0,
                "peak_demand_mwh_day": peak_demand,
                "cycle_demand_mwh_day": cycle_demand,
                "base_demand_mwh_day": base_demand,
                "peak_ramp_supply_mwh_day": peak_ramp_supply,
                "cycle_ramp_supply_mwh_day": cycle_ramp_supply,
                "base_supply_mwh_day": base_supply,
                "peak_ramp_supply_ratio": (peak_ramp_supply / peak_demand) if peak_demand > 0 else 0.0,
                "cycle_ramp_supply_ratio": (cycle_ramp_supply / cycle_demand) if cycle_demand > 0 else 0.0,
                "base_supply_ratio": (base_supply / base_demand) if base_demand > 0 else 0.0,
                "ipp_min_total_mwh_day": max(_to_float(e.get("ipp_min_total_mwh_day")) for e in events),
                "ipp_min_exceeds_available_count": max(
                    _safe_int(e.get("ipp_min_exceeds_available_count")) for e in events
                ),
                "emission_intensity_limit_kg_mwh": max(
                    _to_float(e.get("emission_intensity_limit_kg_mwh")) for e in events
                ),
                "weighted_available_fe_kg_mwh": max(
                    _to_float(e.get("weighted_available_fe_kg_mwh")) for e in events
                ),
                "dominant_blocker_hint": dominant_blocker,
                "blocker_hints": " | ".join(sorted(blocker_counts.keys())),
                "emission_constraint": _safe_int(first.get("emission_constraint")),
                "emission_limit_kg_day": _to_float(first.get("emission_limit_kg_day")),
                "peak_period_hours": _to_float(first.get("peak_period_hours")),
                "cycle_period_hours": _to_float(first.get("cycle_period_hours")),
                "ramp_rate_peak_threshold": _to_float(first.get("ramp_rate_peak_threshold")),
                "ramp_rate_cycle_threshold": _to_float(first.get("ramp_rate_cycle_threshold")),
            }
        )

    return _to_output_df(summary_rows)


def _apply_revenue_requirement_costs(pp: PowerPlantAgent, model: CarbonTippingABMModel) -> None:
    """Apply revenue requirement-based costs to PP based on ownership.

    Linkage:
    - Mirrors NetLogo CommercialInvestment and FixPPCost usage.
    - Updates PPVarOM-Cost for IPP, PPRent-Cost for rent, and PPFixOM for PLN.
    """
    owner = pp.PPOwner
    code = int(_to_float(pp.PPCode))
    price = _to_float(pp.PPCapital_Cost)
    if code in (4, 5, 6, 7, 8, 9, 10):
        price *= max(_to_float(model.renewable_return_multiplier), 0.0)
        price *= max(_to_float(model.technology_learning_multiplier), 0.0)
        support_rate = _clamp_float(
            _to_float(getattr(model, "_current_transition_support_rate", 0.0)),
            0.0,
            _to_float(
                getattr(model, "transition_fund_capex_support_max_share", 0.0)),
        )
        # Transition-fund support lowers effective capex hurdle for renewable projects.
        price *= max(0.0, 1.0 - support_rate)
    capacity = _to_float(pp.PPCapacity)
    cf = _to_float(pp.PPCF)
    life = int(_to_float(pp.PPLifetime))
    construction_period = int(_to_float(pp.PPConstruction_Period))
    var_om = _to_float(pp.PPVarOM_Cost)
    fuel = _to_float(pp.PPFuel_Cost)
    labour = _to_float(pp.PPLabourCost)

    elec_prod = capacity * (cf / 100.0) * 365.0 * 24.0
    pp.nl["PPRRApplied"] = 0
    pp.nl["PPRRReferenceCF"] = cf

    if owner == 0:
        pp.PPDepreciation = _fix_pp_cost(price, capacity, life, model)
        pp.PPFixOM_Cost = pp.PPDepreciation + labour
        pp.nl["PPDepreciation"] = pp.PPDepreciation
        pp.nl["PPFixOM-Cost"] = pp.PPFixOM_Cost
        return

    if owner == 1:
        commissioning_year = _safe_int(pp.PPYear)
        if commissioning_year < model.rr_apply_start_year:
            pp.nl["PPVarOM-Cost"] = _to_float(pp.PPVarOM_Cost)
            return
        rr_cf = max(cf, model.rr_candidate_min_cf_percent)
        rr_elec_prod = capacity * (rr_cf / 100.0) * 365.0 * 24.0
        rr = _commercial_investment(
            price=price,
            capital_subsidy=model.IPP_CapSubsidy,
            interest_subsidy=model.IPP_InterestSubsidy,
            capacity=capacity,
            cf=rr_cf,
            loan_period=model.IPP_LoanPeriod,
            life_time=model.IPP_LifeTime,
            incentives=model.IPP_Incentives,
            fix_om_cost=labour,
            var_om_cost=var_om,
            fuel_cost=fuel,
            escalation_fuel_cost=_to_float(pp.Escalation_FuelCost),
            ptc_period=model.IPP_PTCPeriod,
            elec_prod=rr_elec_prod,
            construction_period=construction_period,
            code=code,
            model=model,
        )
        pp.PPVarOM_Cost = rr
        pp.nl["PPVarOM-Cost"] = rr
        pp.nl["PPRRApplied"] = 1
        pp.nl["PPRRReferenceCF"] = rr_cf
        return

    if owner == 2:
        rent = _commercial_investment(
            price=price,
            capital_subsidy=model.IPP_CapSubsidy,
            interest_subsidy=model.IPP_InterestSubsidy,
            capacity=capacity,
            cf=cf,
            loan_period=model.IPP_LoanPeriod,
            life_time=life,
            incentives=model.IPP_Incentives,
            fix_om_cost=0.0,
            var_om_cost=var_om,
            fuel_cost=0.0,
            escalation_fuel_cost=_to_float(pp.Escalation_FuelCost),
            ptc_period=model.IPP_PTCPeriod,
            elec_prod=elec_prod,
            construction_period=construction_period,
            code=code,
            model=model,
        )
        pp.PPRent_Cost = rent
        pp.nl["PPRent-Cost"] = rent


def _update_fuel_cost(pp: PowerPlantAgent, model: CarbonTippingABMModel) -> None:
    """Apply NetLogo EnergyPrice logic to compute fuel cost and escalation."""
    code = int(_to_float(pp.PPCode))
    year = int(_to_float(pp.PPYear))
    efficiency = _to_float(pp.PPEfficiency)
    owner = pp.PPOwner

    if year == 0:
        return

    price = _energy_price(model, code, year)
    prev_price = _energy_price(model, code, year - 1) if year > 2010 else None
    escalation = 0.0
    eff_ratio = (efficiency / 100.0) if efficiency > 0 else 0.0

    if code == 1:  # coal
        cost = ((model.kwh_to_kj / eff_ratio) / model.coal_caloric) * \
            price if eff_ratio > 0 else 0.0
        if year > 2016 and prev_price:
            escalation = 100.0 * (price - prev_price) / prev_price
    elif code in (2, 3):  # gas
        cost = ((model.kwh_to_kj / eff_ratio) / model.gas_caloric) * \
            (price * 1000.0) if eff_ratio > 0 else 0.0
        if year > 2016 and prev_price:
            escalation = 100.0 * (price - prev_price) / prev_price
    elif code == 4:  # geothermal
        if owner == 0 and pp.PPYear == 2016:
            cost = price
        else:
            cost = 0.0
        if year > 2016:
            escalation = model.Escalation_OMCost
    elif code in (5, 6):  # hydro
        cost = price
        if year > 2016 and prev_price:
            escalation = 100.0 * (price - prev_price) / prev_price
    elif code == 7:  # wind
        cost = price
        escalation = 0.0
    elif code == 8:  # waste to energy
        cost = price
        escalation = 0.0
    elif code == 9:  # bioenergy
        cost = ((model.kwh_to_kj / eff_ratio) /
                model.biodiesel_caloric) * price if eff_ratio > 0 else 0.0
        if year > 2016 and prev_price:
            escalation = 100.0 * (price - prev_price) / prev_price
    elif code == 10:  # solar
        cost = price
        escalation = 0.0
    elif code == 11:  # oil
        cost = ((model.kwh_to_kj / eff_ratio) / model.oil_caloric) * \
            price if eff_ratio > 0 else 0.0
        if year > 2016 and prev_price:
            escalation = 100.0 * (price - prev_price) / prev_price
    else:
        cost = 0.0

    pp.PPFuel_Cost = cost
    pp.Escalation_FuelCost = escalation
    pp.nl["PPFuel-Cost"] = cost
    pp.nl["Escalation-FuelCost"] = escalation


def _build_energy_price_map(table: Any) -> Dict[str, Dict[int, float]]:
    prices: Dict[str, Dict[int, float]] = {}
    if hasattr(table, "to_dict"):
        rows: Iterable[Dict[str, Any]] = table.to_dict(
            orient="records")  # type: ignore
    else:
        rows = cast(Iterable[Dict[str, Any]], table)
    for row in rows:
        key = _normalize_key(
            str(row.get("Energy types (price unit)", "")).strip())
        series = {}
        for k, v in row.items():
            if k.isdigit():
                series[int(k)] = _to_float(v)
        prices[key] = series
    return prices


def _build_cap_intensity_map(table: Any) -> dict[int, float]:
    """Map carbon-trade category to cap intensity (tCO2e/MWh)."""
    caps: dict[int, float] = {}
    if table is None:
        return caps

    if hasattr(table, "to_dict"):
        rows: Iterable[Dict[str, Any]] = table.to_dict(
            orient="records")  # type: ignore
    else:
        rows = cast(Iterable[Dict[str, Any]], table)

    for row in rows:
        category = _safe_int(row.get("Category"))
        if category <= 0:
            continue
        cap_raw = str(row.get("Intensity Cap (tCO2e/MWh)", "")).strip()
        try:
            cap = float(cap_raw)
        except ValueError:
            continue
        if cap > 0:
            caps[category] = cap
    return caps


def _build_mac_map(table: Any) -> dict[str, float]:
    """Map abatement option labels to conservative MAC values (USD/tCO2e)."""
    mac: dict[str, float] = {}
    if table is None:
        return mac
    if hasattr(table, "to_dict"):
        rows: Iterable[Dict[str, Any]] = table.to_dict(
            orient="records")  # type: ignore
    else:
        rows = cast(Iterable[Dict[str, Any]], table)
    for row in rows:
        option = _normalize_token(
            row.get("Abatement technology option (power sector)")
            or row.get("Abatement technology option")
            or row.get("option")
        )
        if not option:
            continue
        conservative = _to_float(
            row.get("Conservative cost to (USD/tCO2e)")
            or row.get("Conservative cost (USD/tCO2e)")
        )
        if conservative <= 0:
            conservative = 0.0
        mac[option] = conservative
    return mac


def _parse_percent_fraction(value: Any) -> float:
    text = str(value or "").strip()
    if not text:
        return 0.0
    if text.endswith("%"):
        return _clamp_float(_to_float(text[:-1]) / 100.0, 0.0, 1.0)
    raw = _to_float(text)
    if raw > 1.0:
        raw = raw / 100.0
    return _clamp_float(raw, 0.0, 1.0)


def _build_mac_options_by_type(table: Any) -> dict[str, list[MacOption]]:
    by_type: dict[str, list[MacOption]] = {}
    if table is None:
        return by_type
    if hasattr(table, "to_dict"):
        rows: Iterable[Dict[str, Any]] = table.to_dict(
            orient="records")  # type: ignore
    else:
        rows = cast(Iterable[Dict[str, Any]], table)

    for row in rows:
        option_name = str(
            row.get("technology")
            or row.get("Abatement technology option (power sector)")
            or row.get("Abatement technology option")
            or row.get("option")
            or ""
        ).strip()
        applicability = str(
            row.get("direct_applicability")
            or row.get("Direct applicability")
            or row.get("technology_type")
            or ""
        ).strip()
        if not option_name or not applicability:
            continue
        max_share = _parse_percent_fraction(
            row.get("max_share_of_baseline")
            or row.get("Maximum abatement share")
            or row.get("max_share")
        )
        cap_tco2 = max(
            0.0,
            _to_float(
                row.get("national_cap_tco2_per_year")
                or row.get("national_cap_tco2")
                or row.get("abatement_cap_tco2")
                or row.get("abatement cap (tco2/year)")
            ),
        )
        cost_usd = _to_float(
            row.get("cost_usd_per_tco2")
            or row.get("Conservative cost to (USD/tCO2e)")
            or row.get("Conservative cost (USD/tCO2e)")
        )
        option = MacOption(
            option_name=option_name,
            direct_applicability=applicability,
            max_share_of_baseline=max_share,
            national_cap_tco2_per_year=cap_tco2,
            cost_usd_per_tco2=max(0.0, cost_usd),
        )
        key = _normalize_token(applicability).replace(" ", "").replace("-", "")
        by_type.setdefault(key, []).append(option)

    for key, options in by_type.items():
        by_type[key] = sorted(options, key=lambda opt: (
            float(opt.cost_usd_per_tco2), opt.option_name))
    return by_type


def _parse_credit_volume_tco2(value: Any) -> float:
    text = str(value or "").strip()
    if not text:
        return 0.0
    cleaned = text.replace(" ", "").replace(",", "")
    if "." in cleaned:
        parts = cleaned.split(".")
        if all(part.isdigit() for part in parts) and len(parts[-1]) == 3:
            cleaned = "".join(parts)
    return max(0.0, _to_float(cleaned))


def _build_carbon_credit_project_rows(table: Any) -> list[dict[str, Any]]:
    rows_out: list[dict[str, Any]] = []
    if table is None:
        return rows_out
    for row in _iter_rows(table):
        holder = str(
            row.get("Account Holder")
            or row.get("account_holder")
            or row.get("Owner")
            or ""
        ).strip()
        registry_id = str(
            row.get("Registry ID")
            or row.get("registry_id")
            or row.get("project_id")
            or ""
        ).strip()
        vintage_year = _safe_int(
            row.get("Start Vintage")
            or row.get("start_vintage")
            or row.get("vintage_year")
        )
        volume_tco2 = _parse_credit_volume_tco2(
            row.get("Assigned for Carbon Exchange")
            or row.get("assigned_for_carbon_exchange")
            or row.get("volume_tco2")
            or row.get("credits_tco2")
        )
        if vintage_year <= 0 or volume_tco2 <= 0.0:
            continue
        rows_out.append(
            {
                "year": vintage_year,
                "row_type": "baseline_project",
                "issuer": holder,
                "registry_id": registry_id,
                "vintage_year": vintage_year,
                "issued_tco2": volume_tco2,
                "available_tco2": volume_tco2,
            }
        )
    return rows_out


def _build_carbon_credit_inventory(table: Any) -> dict[int, float]:
    inventory: dict[int, float] = {}
    for row in _build_carbon_credit_project_rows(table):
        vintage = _safe_int(row.get("vintage_year"))
        issued = max(0.0, _to_float(row.get("issued_tco2")))
        inventory[vintage] = inventory.get(vintage, 0.0) + issued
    return inventory


def _build_fx_map(table: Any) -> dict[int, float]:
    """Map year to IDR/USD exchange rate."""
    fx: dict[int, float] = {}
    if table is None:
        return fx
    if hasattr(table, "to_dict"):
        rows: Iterable[Dict[str, Any]] = table.to_dict(
            orient="records")  # type: ignore
    else:
        rows = cast(Iterable[Dict[str, Any]], table)
    for row in rows:
        label_value = ""
        for k, v in row.items():
            if _normalize_key(str(k)).startswith("foreign exchange"):
                label_value = str(v)
                break
        label = _normalize_key(label_value)
        if "idr/usd" not in label:
            continue
        for k, v in row.items():
            text = str(k).strip()
            if text.isdigit():
                fx[int(text)] = _to_float(v)
    return fx


def _energy_price(model: CarbonTippingABMModel, code: int, year: int) -> float:
    mapping = {
        1: ("coal (rupiah/ ton)", "coal (usd/ ton)"),
        2: ("natural gas (rupiah/ mscf)", "natural gas (usd/mscf)"),
        3: ("natural gas (rupiah/ mscf)", "natural gas (usd/mscf)"),
        4: ("geothermal (rupiah/ kwh)", "geothermal (usd/ mwh)"),
        5: ("hydro (rupiah/ kwh)", "hydro (usd/ mwh)"),
        6: ("hydro (rupiah/ kwh)", "hydro (usd/ mwh)"),
        7: ("wind turbine (rupiah/mwh)", "wind turbine (usd/mwh)"),
        8: ("waste to energy (rupiah/ mwh)", "waste to energy (usd/ mwh)"),
        9: ("bioenergy (rupiah/ kiloliter)", "bioenergy (usd/ kiloliter)"),
        10: ("solar energy (rupiah/ mwh)", "solar energy (usd/ mwh)"),
        11: ("oil (rupiah/kl)", "oil (usd/kl)"),
    }
    keys = mapping.get(code)
    if not keys:
        return 0.0
    base_price = 0.0
    for key in keys:
        base_price = _series_value_for_year(
            model.energy_prices.get(key, {}), int(year))
        if base_price > 0:
            break
    energy_mult, _, _, _ = _sensitivity_for_code(model, code)
    price = base_price * energy_mult * \
        max(_to_float(model.fuel_price_multiplier), 0.0)
    if model.stochastic_enabled and model.stochastic_scale_percent > 0:
        price *= _stochastic_multiplier(model)
    return price


def _sensitivity_for_code(
    model: CarbonTippingABMModel,
    code: int,
) -> tuple[float, float, float, float]:
    if code != model.CodeNumber:
        return (1.0, 1.0, 1.0, 0.0)
    return (
        _to_float(model.energy_price_range),
        _to_float(model.technology_price_range),
        _to_float(model.var_cost_range),
        _to_float(model.cf_range),
    )


def _stochastic_multiplier(model: CarbonTippingABMModel) -> float:
    sigma = _to_float(model.stochastic_scale_percent) / 100.0
    if sigma <= 0:
        return 1.0
    draw = float(model.rng.normal(loc=1.0, scale=sigma))
    return max(0.0, draw)


def _commercial_investment(
    *,
    price: float,
    capital_subsidy: float,
    interest_subsidy: float,
    capacity: float,
    cf: float,
    loan_period: int,
    life_time: int,
    incentives: float,
    fix_om_cost: float,
    var_om_cost: float,
    fuel_cost: float,
    escalation_fuel_cost: float,
    ptc_period: int,
    elec_prod: float,
    construction_period: int,
    code: int,
    model: CarbonTippingABMModel,
) -> float:
    """Revenue requirement calculation (NetLogo CommercialInvestment)."""
    if code < 4 or code > 10:
        capital_subsidy = 0.0
        interest_subsidy = 0.0

    cap_cost = 1000.0 * price * (1.0 - (capital_subsidy / 100.0))
    loan_interest = model.BankInterest - interest_subsidy
    invest_cost = cap_cost * capacity

    if life_time == 0:
        return invest_cost

    project_years = 1
    remaining_equity = 0.0
    remaining_debt = 0.0
    total_dr = 0.0
    tot_present_worth = 0.0
    equity_recovery = 0.0
    debt_payment = 0.0
    total_invest_cost = 0.0
    crf = 0.0

    profile = model.ConstructionCostProfile[code - 1] if 1 <= code <= len(
        model.ConstructionCostProfile) else [100]

    # Construction phase
    construction_year = project_years - construction_period
    cost_year = 0
    while construction_year < project_years and cost_year < len(profile):
        share = profile[cost_year] / 100.0

        if loan_period == 0:
            urban_loan = 0.0
            crf_loan = 0.0
        else:
            urban_loan = share * invest_cost * (model.LoanShare / 100.0)
            if loan_interest == 0:
                crf_loan = 1.0 / loan_period
            else:
                crf_loan = (
                    (loan_interest / 100.0) *
                    (1 + (loan_interest / 100.0)) ** (loan_period - cost_year)
                ) / (((1 + (loan_interest / 100.0)) ** (loan_period - cost_year)) - 1)

        equity = share * invest_cost * (1 - (model.LoanShare / 100.0))
        if model.CostOfEquity == 0:
            crf_equity = 0.0
            crf = 0.0
        else:
            crf_equity = (
                (model.CostOfEquity / 100.0)
                * (1 + (model.CostOfEquity / 100.0)) ** (life_time + construction_period - cost_year)
            ) / (
                ((1 + (model.CostOfEquity / 100.0)) **
                 (life_time + construction_period - cost_year)) - 1
            )
            crf = (
                (model.CostOfEquity / 100.0)
                * (1 + (model.CostOfEquity / 100.0)) ** (life_time + construction_period)
            ) / (((1 + (model.CostOfEquity / 100.0)) ** (life_time + construction_period)) - 1)

        equity_recovery = (equity + remaining_equity) * crf_equity
        equity_interest = (equity + remaining_equity) * \
            (model.CostOfEquity / 100.0)
        equity_paid = equity_recovery - equity_interest
        remaining_equity = (equity + remaining_equity) - equity_paid

        debt_payment = (urban_loan + remaining_debt) * crf_loan
        debt_interest = (urban_loan + remaining_debt) * (loan_interest / 100.0)
        debt_paid = debt_payment - debt_interest
        remaining_debt = (urban_loan + remaining_debt) - debt_paid

        dr = ((model.DebtReserve / 100.0) * debt_payment) - total_dr
        total_dr += dr
        annual_reserve_int = (model.DebtReserveInterest / 100.0) * total_dr

        taxes = ((model.VAT / 100.0) / (1 - (model.VAT / 100.0))) * (
            equity_interest + equity_paid + debt_paid + dr
        )

        revenue_req = equity_recovery + debt_payment + dr + taxes - annual_reserve_int
        tot_present_worth += revenue_req * \
            ((1 + (model.CostOfEquity / 100.0)) ** (-1 * construction_year))

        total_invest_cost = equity_paid + remaining_equity + debt_paid + remaining_debt

        construction_year += 1
        cost_year += 1

    # Operation phase
    while project_years <= life_time:
        annual_cost = ((fix_om_cost * capacity) + (var_om_cost * elec_prod)) * (
            (1 + (model.Escalation_OMCost / 100.0)) ** (project_years - 1)
        )
        annual_fuel_cost = (fuel_cost * elec_prod) * (
            (1 + (escalation_fuel_cost / 100.0)) ** (project_years - 1)
        )

        equity_interest = remaining_equity * (model.CostOfEquity / 100.0)
        equity_paid = equity_recovery - equity_interest
        remaining_equity -= equity_paid

        debt_interest = remaining_debt * (loan_interest / 100.0)
        debt_paid = debt_payment - debt_interest
        remaining_debt -= debt_paid

        if project_years == (loan_period - construction_period):
            dr = -1 * total_dr
        else:
            dr = 0.0

        annual_reserve_int = (model.DebtReserveInterest / 100.0) * total_dr
        other_incentives = (incentives / 100.0) * annual_cost

        if (loan_period - construction_period) < project_years:
            debt_paid = 0.0
            debt_payment = 0.0
            remaining_debt = 0.0
            debt_interest = 0.0
            annual_reserve_int = 0.0

        if project_years <= ptc_period:
            ptc = model.ProdTaxCredit * elec_prod
        else:
            ptc = 0.0

        depreciation = total_invest_cost * (1.0 / life_time)
        taxes = ((model.VAT / 100.0) / (1 - (model.VAT / 100.0))) * (
            equity_interest + equity_paid + debt_paid + dr - depreciation - ptc
        )

        inv_cost = 0.0
        revenue_req = (
            equity_recovery
            + debt_payment
            + annual_cost
            + annual_fuel_cost
            + dr
            + taxes
            + inv_cost
            - annual_reserve_int
            - other_incentives
        )
        tot_present_worth += revenue_req * \
            ((1 + (model.CostOfEquity / 100.0)) ** (-1 * project_years))

        project_years += 1

    # Levelized cost (current values)
    if elec_prod == 0:
        return tot_present_worth
    return (tot_present_worth * crf) / elec_prod


def _interest_schedule(
    *,
    price: float,
    capital_subsidy: float,
    interest_subsidy: float,
    capacity: float,
    loan_period: int,
    life_time: int,
    construction_period: int,
    code: int,
    model: CarbonTippingABMModel,
) -> list[float]:
    if code < 4 or code > 10:
        capital_subsidy = 0.0
        interest_subsidy = 0.0

    cap_cost = 1000.0 * price * (1.0 - (capital_subsidy / 100.0))
    loan_interest = model.BankInterest - interest_subsidy
    invest_cost = cap_cost * capacity

    if life_time == 0:
        return []

    project_years = 1
    remaining_equity = 0.0
    remaining_debt = 0.0
    total_dr = 0.0
    debt_payment = 0.0
    interest: list[float] = []

    profile = model.ConstructionCostProfile[code - 1] if 1 <= code <= len(
        model.ConstructionCostProfile) else [100]
    construction_year = project_years - construction_period
    cost_year = 0
    while construction_year < project_years and cost_year < len(profile):
        share = profile[cost_year] / 100.0

        if loan_period == 0:
            urban_loan = 0.0
            crf_loan = 0.0
        else:
            urban_loan = share * invest_cost * (model.LoanShare / 100.0)
            if loan_interest == 0:
                crf_loan = 1.0 / loan_period
            else:
                crf_loan = (
                    (loan_interest / 100.0) *
                    (1 + (loan_interest / 100.0)) ** (loan_period - cost_year)
                ) / (((1 + (loan_interest / 100.0)) ** (loan_period - cost_year)) - 1)

        equity = share * invest_cost * (1 - (model.LoanShare / 100.0))
        if model.CostOfEquity == 0:
            crf_equity = 0.0
        else:
            crf_equity = (
                (model.CostOfEquity / 100.0)
                * (1 + (model.CostOfEquity / 100.0)) ** (life_time + construction_period - cost_year)
            ) / (
                ((1 + (model.CostOfEquity / 100.0)) **
                 (life_time + construction_period - cost_year)) - 1
            )

        equity_recovery = (equity + remaining_equity) * crf_equity
        equity_interest = (equity + remaining_equity) * \
            (model.CostOfEquity / 100.0)
        equity_paid = equity_recovery - equity_interest
        remaining_equity = (equity + remaining_equity) - equity_paid

        debt_payment = (urban_loan + remaining_debt) * crf_loan
        debt_interest = (urban_loan + remaining_debt) * (loan_interest / 100.0)
        debt_paid = debt_payment - debt_interest
        remaining_debt = (urban_loan + remaining_debt) - debt_paid

        dr = ((model.DebtReserve / 100.0) * debt_payment) - total_dr
        total_dr += dr

        interest.append(debt_interest)

        construction_year += 1
        cost_year += 1

    while project_years <= life_time:
        debt_interest = remaining_debt * (loan_interest / 100.0)
        debt_paid = debt_payment - debt_interest
        remaining_debt -= debt_paid

        if (loan_period - construction_period) < project_years:
            debt_paid = 0.0
            debt_payment = 0.0
            remaining_debt = 0.0
            debt_interest = 0.0

        interest.append(debt_interest)
        project_years += 1

    return interest


def _fix_pp_cost(price: float, capacity: float, life_time: int, model: CarbonTippingABMModel) -> float:
    """PLN fixed OM cost approximation from NetLogo FixPPCost."""
    pln_capital_cost = 1000.0 * price
    pln_invest_cost = (pln_capital_cost * capacity) * (1 - (model.LoanShare / 100.0)) + (
        (pln_capital_cost * capacity) * (model.LoanShare / 100.0) *
        (1 + ((model.BankInterest / 100.0) / 12)) ** (12 * model.IPP_LoanPeriod)
    )
    return (pln_invest_cost / life_time) / capacity if capacity else 0.0


def _machine_seed_base_from_identity(
    *,
    region_code: int,
    power_plant_name: str,
    machine_name: str,
    tech_code: int,
    owner_code: int,
) -> int:
    """Return deterministic machine seed used for outage draw reproducibility."""
    token = "|".join(
        [
            str(int(region_code)),
            _normalize_token(power_plant_name),
            _normalize_token(machine_name),
            str(int(tech_code)),
            str(int(owner_code)),
        ]
    )
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest[:4], byteorder="big", signed=False)


def _machine_outage_seed_base(pp: PowerPlantAgent) -> int:
    return _machine_seed_base_from_identity(
        region_code=_safe_int(getattr(pp, "PPRegion", 0)),
        power_plant_name=str(getattr(pp, "PPPowerPlantName", "") or ""),
        machine_name=str(getattr(pp, "PPL3Machine", "") or ""),
        tech_code=_safe_int(getattr(pp, "PPCode", 0)),
        owner_code=_safe_int(getattr(pp, "PPOwner", 0)),
    )


def _outage_unit_draw(seed_base: int, year: int) -> float:
    """Stable [0, 1) draw from machine seed and year without stateful RNG."""
    token = f"{int(seed_base)}|{int(year)}"
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    value = int.from_bytes(digest, byteorder="big", signed=False)
    return (value + 0.5) / float(1 << 64)


def _compute_pp_derived(pp: PowerPlantAgent, model: CarbonTippingABMModel) -> None:
    """Compute derived PP metrics for dispatch and constraints."""
    cf = _clamp_float(_to_float(pp.PPCF), 0.0, 100.0)
    capacity = max(_to_float(pp.PPCapacity), 0.0)
    min_load = _clamp_float(_to_float(pp.PPMinLoad), 0.0, 100.0)
    owner = pp.PPOwner

    pp.PPCF = cf
    pp.PPCapacity = capacity
    pp.PPMinLoad = min_load
    pp.nl["PPCF"] = cf
    pp.nl["PPCapacity"] = capacity
    pp.nl["PPMinLoad"] = min_load

    cf_fraction = _clamp_float(cf / 100.0, 0.0, 1.0)
    pp.PPMaxProduction = (cf / 100.0) * capacity * 24.0
    pp.PPMaxProduction = max(pp.PPMaxProduction, 0.0)

    fallback_reason = ""
    eaf_base = 1.0
    raw_eaf = 1.0
    net_cf_2026 = 0.0
    seed_base = _machine_outage_seed_base(pp)
    override_applied = 0
    owner_code = _safe_int(owner)
    code = _safe_int(getattr(pp, "PPCode", 0))
    region_code = _safe_int(getattr(pp, "PPRegion", 0))
    plant_name = str(getattr(pp, "PPPowerPlantName", "") or "").strip()
    machine_name = str(getattr(pp, "PPL3Machine", "") or "").strip()
    if not _normalize_token(plant_name):
        plant_name = f"code-{code}"
    if not _normalize_token(machine_name):
        machine_name = f"{plant_name}#owner-{owner_code}"
    override_key = (region_code, plant_name, machine_name, code, owner_code)
    override_row = model.machine_outage_seed_override.get(override_key)
    if override_row is None and code > 0:
        fallback_override_key = (
            region_code,
            f"code-{code}",
            f"code-{code}#owner-{owner_code}",
            code,
            owner_code,
        )
        override_row = model.machine_outage_seed_override.get(
            fallback_override_key)
    if model.enable_machine_eaf_derating:
        netto_mwh_2026 = max(0.0, _to_float(
            getattr(pp, "PPNettoProduction2026_MWh", 0.0)))
        if capacity <= 0.0:
            fallback_reason = "missing_capacity"
        elif cf_fraction <= 1e-9:
            fallback_reason = "missing_or_zero_cf"
        elif netto_mwh_2026 <= 0.0:
            fallback_reason = "missing_or_zero_netto_2026"
        else:
            net_cf_2026 = netto_mwh_2026 / max(capacity * 8760.0, 1e-9)
            raw_eaf = net_cf_2026 / max(cf_fraction, 1e-9)
            eaf_base = _clamp_float(
                raw_eaf, model.machine_eaf_min, model.machine_eaf_max)
            if not math.isfinite(raw_eaf):
                fallback_reason = "invalid_eaf_raw"
                eaf_base = 1.0
                raw_eaf = 1.0

    if override_row:
        override_applied = 1
        override_seed = _safe_int(override_row.get("outage_seed_base"))
        if override_seed > 0:
            seed_base = override_seed
        override_eaf_base = _to_float(override_row.get("eaf_base"))
        if override_eaf_base > 0.0:
            eaf_base = _clamp_float(
                override_eaf_base, model.machine_eaf_min, model.machine_eaf_max)
            fallback_reason = "override_csv"

    variance_sigma = (
        model.availability_variance_ipp_share
        if owner_code == 1
        else model.availability_variance_non_ipp_share
    )
    schedule_key = (int(model.year), *override_key)
    schedule_entry = model.availability_schedule_lookup.get(schedule_key)
    if schedule_entry is None and code > 0:
        fallback_schedule_key = (
            int(model.year),
            region_code,
            f"code-{code}",
            f"code-{code}#owner-{owner_code}",
            code,
            owner_code,
        )
        schedule_entry = model.availability_schedule_lookup.get(
            fallback_schedule_key)
    schedule_applied = 0
    run_seed_mix = (seed_base ^ (
        int(model.rng_seed) & 0xFFFFFFFF)) & 0xFFFFFFFF
    outage_draw_u01 = _outage_unit_draw(run_seed_mix, model.year)
    variance_factor = 1.0
    if schedule_entry is not None:
        schedule_applied = 1
        variance_factor = _clamp_float(_to_float(schedule_entry[0]), 0.5, 1.5)
    elif model.enable_annual_availability_variance and variance_sigma > 0.0:
        variance_draw_u01 = _outage_unit_draw(
            run_seed_mix ^ 0x9E3779B9, model.year + 100003)
        centered = (variance_draw_u01 * 2.0) - 1.0
        variance_factor = _clamp_float(
            1.0 + (variance_sigma * centered), 0.5, 1.5)

    eaf_effective = _clamp_float(eaf_base * variance_factor, 0.0, 1.0)
    planned_outage_share = 0.0
    forced_outage_flag = 0
    if model.enable_stochastic_outage_overlay:
        planned_outage_share = _clamp_float(
            model.planned_outage_share_default, 0.0, 0.95)
        eaf_effective *= (1.0 - planned_outage_share)
        if schedule_entry is not None:
            forced_outage_flag = 1 if _safe_int(schedule_entry[1]) == 1 else 0
        else:
            forced_outage_rate = _clamp_float(
                model.forced_outage_rate_default, 0.0, 1.0)
            if forced_outage_rate > 0.0 and outage_draw_u01 < forced_outage_rate:
                forced_outage_flag = 1
        if forced_outage_flag == 1:
            forced_outage_flag = 1
            eaf_effective = 0.0

    pp.PPEAFBase = eaf_base
    pp.PPEAFEffective = _clamp_float(eaf_effective, 0.0, 1.0)
    pp.PPNetCF2026 = net_cf_2026
    pp.PPEAFRaw = raw_eaf
    pp.PPOutageSeedBase = seed_base
    pp.PPOutageDrawU01 = outage_draw_u01
    pp.PPAvailabilityVarianceFactor = variance_factor
    pp.PPOutageOverrideApplied = override_applied
    pp.PPOutageScheduleApplied = schedule_applied
    pp.PPEAFFallbackFlag = 1 if fallback_reason else 0
    pp.PPEAFFallbackReason = fallback_reason
    pp.PPPlannedOutageShare = planned_outage_share
    pp.PPForcedOutageFlag = forced_outage_flag

    pp.PPAvailableProduction = max(pp.PPMaxProduction * pp.PPEAFEffective, 0.0)
    pp.PPDeratedAvailableProduction = pp.PPAvailableProduction
    pp.PPMaxDailyProduction = pp.PPAvailableProduction

    if owner == 1:
        min_target = capacity * (model.IPP_Production * cf / 10000.0) * 24.0
    else:
        # Algebraically equal to (min_load / cf) * PPMaxDailyProduction when cf > 0.
        min_target = capacity * (min_load / 100.0) * 24.0
    min_target = max(min_target, 0.0)
    pp.PPContractMinProduction = min(min_target, pp.PPMaxProduction)
    if owner == 1:
        # Contract minimum can exceed derated availability; soft-ToP shortfall absorbs the gap.
        pp.PPMinProduction = pp.PPContractMinProduction
    else:
        pp.PPMinProduction = min(min_target, pp.PPAvailableProduction)
    pp.PPContractShortfall = 0.0
    pp.PPContractShortfallPenaltyCost = 0.0

    fuel = _to_float(pp.PPFuel_Cost)
    var_om = _to_float(pp.PPVarOM_Cost)
    rent = _to_float(pp.PPRent_Cost)
    carbon_adder = model.compute_dispatch_carbon_adder(pp)
    total_cost = fuel + var_om + rent + carbon_adder
    if model.enforce_renewable_merit_priority:
        code = _safe_int(pp.PPCode)
        if code in {4, 5, 6, 7, 8, 9, 10}:
            total_cost = min(total_cost, 0.0001)
    pp.PPPeak_Production = _to_float(pp.PPPeak_Production)
    pp.PPCycle_Production = _to_float(pp.PPCycle_Production)
    pp.PPBase_Production = _to_float(pp.PPBase_Production)

    pp.PPCarbon_Cost = carbon_adder
    pp.PPPeak_Cost = total_cost
    pp.PPCycle_Cost = total_cost
    pp.PPBase_Cost = total_cost

    pp.nl["PPMaxProduction"] = pp.PPMaxProduction
    pp.nl["PPAvailableProduction"] = pp.PPAvailableProduction
    pp.nl["PPDeratedAvailableProduction"] = pp.PPDeratedAvailableProduction
    pp.nl["PPMaxDailyProduction"] = pp.PPMaxDailyProduction
    pp.nl["PPMinProduction"] = pp.PPMinProduction
    pp.nl["PPContractMinProduction"] = pp.PPContractMinProduction
    pp.nl["PPEAFBase"] = pp.PPEAFBase
    pp.nl["PPEAFEffective"] = pp.PPEAFEffective
    pp.nl["PPNetCF2026"] = pp.PPNetCF2026
    pp.nl["PPEAFRaw"] = pp.PPEAFRaw
    pp.nl["PPOutageSeedBase"] = pp.PPOutageSeedBase
    pp.nl["PPOutageDrawU01"] = pp.PPOutageDrawU01
    pp.nl["PPAvailabilityVarianceFactor"] = pp.PPAvailabilityVarianceFactor
    pp.nl["PPOutageOverrideApplied"] = pp.PPOutageOverrideApplied
    pp.nl["PPOutageScheduleApplied"] = pp.PPOutageScheduleApplied
    pp.nl["PPEAFFallbackFlag"] = pp.PPEAFFallbackFlag
    pp.nl["PPEAFFallbackReason"] = pp.PPEAFFallbackReason
    pp.nl["PPPlannedOutageShare"] = pp.PPPlannedOutageShare
    pp.nl["PPForcedOutageFlag"] = pp.PPForcedOutageFlag
    pp.nl["PPContractShortfall"] = pp.PPContractShortfall
    pp.nl["PPContractShortfallPenaltyCost"] = pp.PPContractShortfallPenaltyCost
    pp.nl["PPCarbon-Cost"] = pp.PPCarbon_Cost
    pp.nl["PPPeak-Cost"] = pp.PPPeak_Cost
    pp.nl["PPCycle-Cost"] = pp.PPCycle_Cost
    pp.nl["PPBase-Cost"] = pp.PPBase_Cost


def _solve_linprog_sparse(
    *,
    c: Sequence[float],
    A_ub: Any,
    b_ub: Any,
    A_eq: Any,
    b_eq: Any,
    bounds: Sequence[tuple[float, float | None]],
    method: str = "highs",
) -> Any:
    """Typed wrapper for SciPy sparse LP solve (runtime supports sparse matrices, stubs lag)."""
    return cast(Any, linprog)(
        c=c,
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=bounds,
        method=method,
    )


def _dispatch_lp(
    pps: list[PowerPlantAgent],
    peak_demand: float,
    cycle_demand: float,
    base_demand: float,
    cycle_period: float,
    peak_period: float,
    base_period: float,
    ramp_rate_peak: float,
    ramp_rate_cycle: float,
    fluctuation_limit: float,
    emission_limit: float | None,
    year: int,
    production_constraint_mode: str = "auto",
    top_mode: str = "soft",
    top_shortfall_penalty_cost: float = 0.0,
) -> Dict[str, Any]:
    num_pp = len(pps)
    top_mode_norm = str(top_mode).strip().lower()
    if top_mode_norm != "soft":
        top_mode_norm = "soft"
    shortfall_penalty_cost = max(0.0, float(top_shortfall_penalty_cost))
    ipp_indices = [i for i, pp in enumerate(pps) if _safe_int(pp.PPOwner) == 1]
    ipp_shortfall_col_by_index = {
        pp_idx: (num_pp * 3 + offset)
        for offset, pp_idx in enumerate(ipp_indices)
    }
    num_vars = (num_pp * 3) + len(ipp_indices)

    costs: list[float] = []
    for pp in pps:
        costs.extend(
            [
                _to_float(pp.PPPeak_Cost),
                _to_float(pp.PPCycle_Cost),
                _to_float(pp.PPBase_Cost),
            ]
        )
    costs.extend(shortfall_penalty_cost for _ in ipp_indices)

    total_demand = max(peak_demand + cycle_demand + base_demand, 0.0)
    final_fe: float | None = None
    current_fe = 0.0
    apply_fe_gate = False
    if emission_limit is not None and total_demand > 0:
        final_fe = emission_limit / total_demand
        avail_total = sum(_to_float(pp.PPAvailableProduction) for pp in pps)
        if avail_total > 0:
            current_fe = sum(
                _to_float(pp.PPGHGOps) * _to_float(pp.PPAvailableProduction) for pp in pps
            ) / avail_total
        apply_fe_gate = year > 2016 and current_fe > final_fe

    def is_new_pp(pp: PowerPlantAgent) -> bool:
        return (pp.PPYear or 0) >= year

    def eligible_peak(pp: PowerPlantAgent) -> bool:
        if _to_float(pp.PPRampRate) <= ramp_rate_peak:
            return False
        if not apply_fe_gate or not is_new_pp(pp) or final_fe is None:
            return True
        return _to_float(pp.PPGHGOps) < final_fe

    def eligible_cycle(pp: PowerPlantAgent) -> bool:
        if _to_float(pp.PPRampRate) <= ramp_rate_cycle:
            return False
        if not apply_fe_gate or not is_new_pp(pp) or final_fe is None:
            return True
        return _to_float(pp.PPGHGOps) <= final_fe

    def eligible_base(pp: PowerPlantAgent) -> bool:
        if not apply_fe_gate or not is_new_pp(pp) or final_fe is None:
            return True
        return _to_float(pp.PPGHGOps) <= final_fe

    peak_ok = [eligible_peak(pp) for pp in pps]
    cycle_ok = [eligible_cycle(pp) for pp in pps]
    base_ok = [eligible_base(pp) for pp in pps]

    ub_rows: list[int] = []
    ub_cols: list[int] = []
    ub_data: list[float] = []
    b_ub: list[float] = []
    ub_row_count = 0

    eq_rows: list[int] = []
    eq_cols: list[int] = []
    eq_data: list[float] = []
    b_eq: list[float] = []
    eq_row_count = 0

    def add_ub(entries: list[tuple[int, float]], rhs: float) -> None:
        nonlocal ub_row_count
        for col_idx, value in entries:
            if value != 0.0:
                ub_rows.append(ub_row_count)
                ub_cols.append(col_idx)
                ub_data.append(float(value))
        b_ub.append(float(rhs))
        ub_row_count += 1

    def add_eq(entries: list[tuple[int, float]], rhs: float) -> None:
        nonlocal eq_row_count
        for col_idx, value in entries:
            if value != 0.0:
                eq_rows.append(eq_row_count)
                eq_cols.append(col_idx)
                eq_data.append(float(value))
        b_eq.append(float(rhs))
        eq_row_count += 1

    # Peak/Cycle/Base demand constraints: sum(x_stage) >= demand -> -sum(x_stage) <= -demand.
    add_ub(
        [(i * 3 + 0, -1.0) for i in range(num_pp) if peak_ok[i]],
        -peak_demand,
    )
    add_ub(
        [(i * 3 + 1, -1.0) for i in range(num_pp) if cycle_ok[i]],
        -cycle_demand,
    )
    add_ub(
        [(i * 3 + 2, -1.0) for i in range(num_pp) if base_ok[i]],
        -base_demand,
    )

    mode = production_constraint_mode.strip().lower()
    if mode == "auto":
        if year <= 2016 and emission_limit is not None:
            mode = "ge_available"
        else:
            mode = "eq" if year <= 2016 else "mixed_2017"

    # Production constraint per PP.
    # - eq: NetLogo OptimalDispatch in 2010-2016.
    # - ub: NetLogo Re-OptimalDispatch relaxation (all technologies upper-bounded).
    # - mixed_2017: post-2016 parity path used by initial 2017+ dispatch.
    for i, pp in enumerate(pps):
        entries: list[tuple[int, float]] = []
        if peak_ok[i]:
            entries.append((i * 3 + 0, 1.0))
        if cycle_ok[i]:
            entries.append((i * 3 + 1, 1.0))
        if base_ok[i]:
            entries.append((i * 3 + 2, 1.0))
        max_prod = _to_float(pp.PPAvailableProduction)
        pp_code = _safe_int(pp.PPCode)
        if mode == "eq":
            add_eq(entries, max_prod)
        elif mode == "ge_available":
            add_ub([(col, -val) for col, val in entries], -max_prod)
        elif mode == "ub":
            add_ub(entries, max_prod)
        else:
            if pp_code in (7, 10):
                add_eq(entries, max_prod)
            else:
                add_ub(entries, max_prod)

    # Minimum production constraint for IPP.
    for i, pp in enumerate(pps):
        if pp.PPOwner != 1:
            continue
        min_prod = _to_float(pp.PPMinProduction)
        entries: list[tuple[int, float]] = [(i * 3 + 2, -1.0)]
        if peak_ok[i]:
            entries.append((i * 3 + 0, -1.0))
        if cycle_ok[i]:
            entries.append((i * 3 + 1, -1.0))
        if top_mode_norm == "soft":
            shortfall_col = ipp_shortfall_col_by_index.get(i)
            if shortfall_col is not None:
                entries.append((shortfall_col, -1.0))
        add_ub(entries, -min_prod)

    # Capacity constraint per PP.
    peak_hours = max(float(peak_period), 1e-6)
    cycle_hours = max(float(cycle_period), 1e-6)
    base_hours = max(float(base_period), 1e-6)
    for i, pp in enumerate(pps):
        ramp = _to_float(pp.PPRampRate)
        entries: list[tuple[int, float]] = [(i * 3 + 2, 1.0 / base_hours)]
        if ramp > ramp_rate_peak:
            entries.append((i * 3 + 0, 1.0 / peak_hours))
        if ramp > ramp_rate_cycle:
            entries.append((i * 3 + 1, 1.0 / cycle_hours))
        add_ub(entries, _to_float(pp.PPCapacity))

    # Emission constraint.
    if emission_limit is not None:
        emission_entries: list[tuple[int, float]] = []
        for i, pp in enumerate(pps):
            ef = _to_float(pp.PPGHGOps)
            if ef == 0.0:
                continue
            emission_entries.extend(
                [
                    (i * 3 + 0, ef),
                    (i * 3 + 1, ef),
                    (i * 3 + 2, ef),
                ]
            )
        add_ub(emission_entries, emission_limit)

    # Maximum intermittent renewables share (wind + solar on base load).
    intermittent_limit = max((fluctuation_limit / 100.0) * total_demand, 0.0)
    intermittent_entries = [
        (i * 3 + 2, 1.0) for i, pp in enumerate(pps) if _safe_int(pp.PPCode) in (7, 10)]
    add_ub(intermittent_entries, intermittent_limit)

    bounds: list[tuple[float, float | None]] = [
        (0.0, None) for _ in range(num_vars)]
    A_ub_mat = sparse.csr_matrix(
        (np.asarray(ub_data, dtype=float), (np.asarray(
            ub_rows, dtype=int), np.asarray(ub_cols, dtype=int))),
        shape=(ub_row_count, num_vars),
        dtype=float,
    )
    b_ub_vec = np.asarray(b_ub, dtype=float)
    A_eq_mat = None
    b_eq_vec = None
    if eq_row_count > 0:
        A_eq_mat = sparse.csr_matrix(
            (np.asarray(eq_data, dtype=float), (np.asarray(
                eq_rows, dtype=int), np.asarray(eq_cols, dtype=int))),
            shape=(eq_row_count, num_vars),
            dtype=float,
        )
        b_eq_vec = np.asarray(b_eq, dtype=float)

    try:
        result: Any = _solve_linprog_sparse(
            c=costs,
            A_ub=A_ub_mat,
            b_ub=b_ub_vec,
            A_eq=A_eq_mat,
            b_eq=b_eq_vec,
            bounds=bounds,
            method="highs",
        )
    except MemoryError:
        return {
            "success": False,
            "x": None,
            "objective_cost": None,
            "status": -99,
            "message": "LP memory allocation failed",
            "production_constraint_mode": mode,
            "top_mode": top_mode_norm,
        }
    except Exception as exc:
        return {
            "success": False,
            "x": None,
            "objective_cost": None,
            "status": -98,
            "message": f"LP solver exception: {exc}",
            "production_constraint_mode": mode,
            "top_mode": top_mode_norm,
        }

    objective_cost = float(
        result.fun) if result.success and result.fun is not None else None
    intermittent_dispatch = 0.0
    intermittent_binding = 0
    if result.success and result.x is not None:
        x_vec_result = cast(Sequence[float], result.x)
        for i, pp in enumerate(pps):
            if _safe_int(pp.PPCode) in (7, 10):
                col_idx = i * 3 + 2
                if col_idx < len(x_vec_result):
                    intermittent_dispatch += max(0.0,
                                                 _to_float(x_vec_result[col_idx]))
        if intermittent_limit > 0.0 and intermittent_dispatch >= (intermittent_limit - 1e-9):
            intermittent_binding = 1
    contract_shortfall_by_uid: dict[int, float] = {}
    contract_shortfall_total = 0.0
    contract_shortfall_penalty_cost_day = 0.0
    if result.success and result.x is not None and ipp_shortfall_col_by_index:
        x_vec = cast(Sequence[float], result.x)
        for pp_idx, col_idx in ipp_shortfall_col_by_index.items():
            if col_idx >= len(x_vec):
                continue
            shortfall = max(0.0, _to_float(x_vec[col_idx]))
            contract_shortfall_by_uid[_safe_int(
                pps[pp_idx].unique_id)] = shortfall
            contract_shortfall_total += shortfall
        contract_shortfall_penalty_cost_day = contract_shortfall_total * shortfall_penalty_cost
    return {
        "success": result.success,
        "x": result.x if result.success else None,
        "objective_cost": objective_cost,
        "status": int(result.status),
        "message": str(result.message),
        "production_constraint_mode": mode,
        "top_mode": top_mode_norm,
        "contract_shortfall_by_uid": contract_shortfall_by_uid,
        "contract_shortfall_total_mwh_day": contract_shortfall_total,
        "contract_shortfall_penalty_cost_per_mwh": shortfall_penalty_cost,
        "contract_shortfall_penalty_cost_day": contract_shortfall_penalty_cost_day,
        "fluctuation_limit_percent": float(fluctuation_limit),
        "intermittent_limit_mwh_day": intermittent_limit,
        "intermittent_dispatch_mwh_day": intermittent_dispatch,
        "intermittent_cap_binding": intermittent_binding,
    }


def _dispatch_lp_with_candidates(
    existing_pps: list[PowerPlantAgent],
    candidate_specs: list[dict[str, Any]],
    *,
    peak_demand: float,
    cycle_demand: float,
    base_demand: float,
    cycle_period: float,
    peak_period: float,
    base_period: float,
    ramp_rate_peak: float,
    ramp_rate_cycle: float,
    fluctuation_limit: float,
    emission_limit: float | None,
    year: int,
    production_constraint_mode: str = "mixed_2017",
    top_mode: str = "soft",
    top_shortfall_penalty_cost: float = 0.0,
) -> Dict[str, Any]:
    """LP dispatch with existing PP variables plus candidate new-build variables."""
    mode = production_constraint_mode.strip().lower()
    top_mode_norm = str(top_mode).strip().lower()
    if top_mode_norm != "soft":
        top_mode_norm = "soft"
    shortfall_penalty_cost = max(0.0, float(top_shortfall_penalty_cost))
    if mode == "auto":
        if year <= 2016 and emission_limit is not None:
            mode = "ge_available"
        else:
            mode = "mixed_2017"

    num_existing = len(existing_pps)
    num_candidates = len(candidate_specs)
    num_units = num_existing + num_candidates
    ipp_existing_indices = [
        i for i, pp in enumerate(existing_pps) if _safe_int(pp.PPOwner) == 1
    ]
    ipp_shortfall_col_by_existing_index = {
        pp_idx: (num_units * 3 + offset)
        for offset, pp_idx in enumerate(ipp_existing_indices)
    }
    num_vars = (num_units * 3) + len(ipp_existing_indices)
    if num_units == 0:
        return {
            "success": False,
            "x_existing": None,
            "x_candidates": None,
            "objective_cost": None,
            "production_constraint_mode": mode,
            "top_mode": top_mode_norm,
        }

    peak_hours = max(peak_period, 1e-6)
    cycle_hours = max(cycle_period, 1e-6)
    base_hours = max(base_period, 1e-6)

    costs: list[float] = []
    for pp in existing_pps:
        costs.extend(
            [
                _to_float(pp.PPPeak_Cost),
                _to_float(pp.PPCycle_Cost),
                _to_float(pp.PPBase_Cost),
            ]
        )
    for spec in candidate_specs:
        costs.extend(
            [
                _to_float(spec.get("peak_cost")),
                _to_float(spec.get("cycle_cost")),
                _to_float(spec.get("base_cost")),
            ]
        )
    costs.extend(shortfall_penalty_cost for _ in ipp_existing_indices)

    total_demand = max(peak_demand + cycle_demand + base_demand, 0.0)
    final_fe: float | None = None
    current_fe = 0.0
    apply_fe_gate = False
    if emission_limit is not None and total_demand > 0:
        final_fe = emission_limit / total_demand
        avail_total = sum(_to_float(pp.PPAvailableProduction)
                          for pp in existing_pps)
        if avail_total > 0:
            current_fe = sum(
                _to_float(pp.PPGHGOps) * _to_float(pp.PPAvailableProduction)
                for pp in existing_pps
            ) / avail_total
        apply_fe_gate = year > 2016 and current_fe > final_fe

    def is_existing(unit_index: int) -> bool:
        return unit_index < num_existing

    def unit_code(unit_index: int) -> int:
        if is_existing(unit_index):
            return _safe_int(existing_pps[unit_index].PPCode)
        spec_idx = unit_index - num_existing
        return _safe_int(candidate_specs[spec_idx].get("code"))

    def unit_ramp(unit_index: int) -> float:
        if is_existing(unit_index):
            return _to_float(existing_pps[unit_index].PPRampRate)
        spec_idx = unit_index - num_existing
        return _to_float(candidate_specs[spec_idx].get("ramp_rate"))

    def unit_ef(unit_index: int) -> float:
        if is_existing(unit_index):
            return _to_float(existing_pps[unit_index].PPGHGOps)
        spec_idx = unit_index - num_existing
        return _to_float(candidate_specs[spec_idx].get("emission_factor"))

    def unit_capacity_limit(unit_index: int) -> float:
        if is_existing(unit_index):
            return _to_float(existing_pps[unit_index].PPCapacity)
        spec_idx = unit_index - num_existing
        cap = candidate_specs[spec_idx].get("capacity_limit_mw")
        if cap is None:
            return 10_000_000.0
        return max(_to_float(cap), 0.0)

    def eligible_peak(unit_index: int) -> bool:
        ramp = unit_ramp(unit_index)
        if ramp <= ramp_rate_peak:
            return False
        if not apply_fe_gate or is_existing(unit_index) or final_fe is None:
            return True
        return unit_ef(unit_index) < final_fe

    def eligible_cycle(unit_index: int) -> bool:
        ramp = unit_ramp(unit_index)
        if ramp <= ramp_rate_cycle:
            return False
        if not apply_fe_gate or is_existing(unit_index) or final_fe is None:
            return True
        return unit_ef(unit_index) <= final_fe

    def eligible_base(unit_index: int) -> bool:
        if not apply_fe_gate or is_existing(unit_index) or final_fe is None:
            return True
        return unit_ef(unit_index) <= final_fe

    peak_ok = [eligible_peak(u) for u in range(num_units)]
    cycle_ok = [eligible_cycle(u) for u in range(num_units)]
    base_ok = [eligible_base(u) for u in range(num_units)]

    ub_rows: list[int] = []
    ub_cols: list[int] = []
    ub_data: list[float] = []
    b_ub: list[float] = []
    ub_row_count = 0

    eq_rows: list[int] = []
    eq_cols: list[int] = []
    eq_data: list[float] = []
    b_eq: list[float] = []
    eq_row_count = 0

    def add_ub(entries: list[tuple[int, float]], rhs: float) -> None:
        nonlocal ub_row_count
        for col_idx, value in entries:
            if value != 0.0:
                ub_rows.append(ub_row_count)
                ub_cols.append(col_idx)
                ub_data.append(float(value))
        b_ub.append(float(rhs))
        ub_row_count += 1

    def add_eq(entries: list[tuple[int, float]], rhs: float) -> None:
        nonlocal eq_row_count
        for col_idx, value in entries:
            if value != 0.0:
                eq_rows.append(eq_row_count)
                eq_cols.append(col_idx)
                eq_data.append(float(value))
        b_eq.append(float(rhs))
        eq_row_count += 1

    # Peak/Cycle/Base demand constraints: sum(x_stage) >= demand -> -sum(x_stage) <= -demand.
    add_ub(
        [(u * 3 + 0, -1.0) for u in range(num_units) if peak_ok[u]],
        -peak_demand,
    )
    add_ub(
        [(u * 3 + 1, -1.0) for u in range(num_units) if cycle_ok[u]],
        -cycle_demand,
    )
    add_ub(
        [(u * 3 + 2, -1.0) for u in range(num_units) if base_ok[u]],
        -base_demand,
    )

    # Existing plant production constraints.
    for i, pp in enumerate(existing_pps):
        entries: list[tuple[int, float]] = []
        if peak_ok[i]:
            entries.append((i * 3 + 0, 1.0))
        if cycle_ok[i]:
            entries.append((i * 3 + 1, 1.0))
        if base_ok[i]:
            entries.append((i * 3 + 2, 1.0))
        max_prod = _to_float(pp.PPAvailableProduction)
        pp_code = _safe_int(pp.PPCode)
        if mode == "eq":
            add_eq(entries, max_prod)
        elif mode == "ge_available":
            add_ub([(col, -val) for col, val in entries], -max_prod)
        elif mode == "ub":
            add_ub(entries, max_prod)
        else:
            if pp_code in (7, 10):
                add_eq(entries, max_prod)
            else:
                add_ub(entries, max_prod)

    # IPP minimum production constraints for existing plants.
    for i, pp in enumerate(existing_pps):
        if _safe_int(pp.PPOwner) != 1:
            continue
        min_prod = _to_float(pp.PPMinProduction)
        entries: list[tuple[int, float]] = [(i * 3 + 2, -1.0)]
        if peak_ok[i]:
            entries.append((i * 3 + 0, -1.0))
        if cycle_ok[i]:
            entries.append((i * 3 + 1, -1.0))
        if top_mode_norm == "soft":
            shortfall_col = ipp_shortfall_col_by_existing_index.get(i)
            if shortfall_col is not None:
                entries.append((shortfall_col, -1.0))
        add_ub(entries, -min_prod)

    # Capacity constraints for all units.
    for u in range(num_units):
        entries: list[tuple[int, float]] = [(u * 3 + 2, 1.0 / base_hours)]
        if peak_ok[u]:
            entries.append((u * 3 + 0, 1.0 / peak_hours))
        if cycle_ok[u]:
            entries.append((u * 3 + 1, 1.0 / cycle_hours))
        add_ub(entries, unit_capacity_limit(u))

    # Emission constraint (if enabled).
    if emission_limit is not None:
        emission_entries: list[tuple[int, float]] = []
        for u in range(num_units):
            ef = unit_ef(u)
            if ef == 0.0:
                continue
            emission_entries.extend(
                [
                    (u * 3 + 0, ef),
                    (u * 3 + 1, ef),
                    (u * 3 + 2, ef),
                ]
            )
        add_ub(emission_entries, emission_limit)

    # Maximum intermittent renewables share (wind + solar on base load).
    intermittent_limit = max((fluctuation_limit / 100.0) * total_demand, 0.0)
    intermittent_entries = [(u * 3 + 2, 1.0)
                            for u in range(num_units) if unit_code(u) in (7, 10)]
    add_ub(intermittent_entries, intermittent_limit)

    bounds: list[tuple[float, float | None]] = [
        (0.0, None) for _ in range(num_vars)]
    A_ub_mat = sparse.csr_matrix(
        (np.asarray(ub_data, dtype=float), (np.asarray(
            ub_rows, dtype=int), np.asarray(ub_cols, dtype=int))),
        shape=(ub_row_count, num_vars),
        dtype=float,
    )
    b_ub_vec = np.asarray(b_ub, dtype=float)
    A_eq_mat = None
    b_eq_vec = None
    if eq_row_count > 0:
        A_eq_mat = sparse.csr_matrix(
            (np.asarray(eq_data, dtype=float), (np.asarray(
                eq_rows, dtype=int), np.asarray(eq_cols, dtype=int))),
            shape=(eq_row_count, num_vars),
            dtype=float,
        )
        b_eq_vec = np.asarray(b_eq, dtype=float)

    try:
        result: Any = _solve_linprog_sparse(
            c=costs,
            A_ub=A_ub_mat,
            b_ub=b_ub_vec,
            A_eq=A_eq_mat,
            b_eq=b_eq_vec,
            bounds=bounds,
            method="highs",
        )
    except MemoryError:
        return {
            "success": False,
            "x_existing": None,
            "x_candidates": None,
            "objective_cost": None,
            "status": -99,
            "message": "LP memory allocation failed",
            "production_constraint_mode": mode,
            "top_mode": top_mode_norm,
        }
    except Exception as exc:
        return {
            "success": False,
            "x_existing": None,
            "x_candidates": None,
            "objective_cost": None,
            "status": -98,
            "message": f"LP solver exception: {exc}",
            "production_constraint_mode": mode,
            "top_mode": top_mode_norm,
        }

    if not result.success or result.x is None:
        return {
            "success": False,
            "x_existing": None,
            "x_candidates": None,
            "objective_cost": None,
            "status": int(result.status),
            "message": str(result.message),
            "production_constraint_mode": mode,
            "top_mode": top_mode_norm,
        }

    x = cast(Sequence[float], result.x)
    existing_end = num_existing * 3
    candidate_end = existing_end + (num_candidates * 3)
    objective_cost = float(result.fun) if result.fun is not None else None
    intermittent_dispatch = 0.0
    for u in range(num_units):
        if unit_code(u) in (7, 10):
            col_idx = u * 3 + 2
            if col_idx < len(x):
                intermittent_dispatch += max(0.0, _to_float(x[col_idx]))
    intermittent_binding = 1 if intermittent_limit > 0.0 and intermittent_dispatch >= (
        intermittent_limit - 1e-9) else 0
    contract_shortfall_by_uid: dict[int, float] = {}
    contract_shortfall_total = 0.0
    contract_shortfall_penalty_cost_day = 0.0
    if ipp_shortfall_col_by_existing_index:
        for existing_idx, col_idx in ipp_shortfall_col_by_existing_index.items():
            if col_idx >= len(x):
                continue
            shortfall = max(0.0, _to_float(x[col_idx]))
            contract_shortfall_by_uid[_safe_int(
                existing_pps[existing_idx].unique_id)] = shortfall
            contract_shortfall_total += shortfall
        contract_shortfall_penalty_cost_day = contract_shortfall_total * shortfall_penalty_cost
    return {
        "success": True,
        "x_existing": list(x[:existing_end]),
        "x_candidates": list(x[existing_end:candidate_end]),
        "objective_cost": objective_cost,
        "status": int(result.status),
        "message": str(result.message),
        "production_constraint_mode": mode,
        "top_mode": top_mode_norm,
        "contract_shortfall_by_uid": contract_shortfall_by_uid,
        "contract_shortfall_total_mwh_day": contract_shortfall_total,
        "contract_shortfall_penalty_cost_per_mwh": shortfall_penalty_cost,
        "contract_shortfall_penalty_cost_day": contract_shortfall_penalty_cost_day,
        "fluctuation_limit_percent": float(fluctuation_limit),
        "intermittent_limit_mwh_day": intermittent_limit,
        "intermittent_dispatch_mwh_day": intermittent_dispatch,
        "intermittent_cap_binding": intermittent_binding,
    }


def _store_dispatch_results(pps: list[PowerPlantAgent], x: Sequence[float] | None) -> None:
    if x is None:
        return
    for i, pp in enumerate(pps):
        pp.PPPeak_Production = x[i * 3 + 0]
        pp.PPCycle_Production = x[i * 3 + 1]
        pp.PPBase_Production = x[i * 3 + 2]
        pp.nl["PPPeak-Production"] = pp.PPPeak_Production
        pp.nl["PPCycle-Production"] = pp.PPCycle_Production
        pp.nl["PPBase-Production"] = pp.PPBase_Production


def _to_float(value: Any) -> float:
    if value is None:
        return 0.0
    try:
        val = float(value)
        if math.isnan(val):
            return 0.0
        return val
    except (TypeError, ValueError):
        return 0.0


def _safe_int(value: Any) -> int:
    if value is None:
        return 0
    try:
        val = float(value)
        if math.isnan(val):
            return 0
        return int(val)
    except (TypeError, ValueError):
        return 0


def _clamp_float(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, float(value)))


def _clamp_int(value: int, lower: int, upper: int) -> int:
    return max(lower, min(upper, int(value)))


def _quantize(value: float, step: float) -> float:
    if step <= 0:
        return float(value)
    return round(float(value) / step) * step


def _expected_production_mode(*, year: int, stage: str, emission_constraint: bool) -> str:
    stage_key = stage.lower().strip()
    if "reopt" in stage_key or "candidate_expansion" in stage_key:
        return "ub"
    if year <= 2016:
        return "eq" if not emission_constraint else "ge_available"
    return "mixed_2017"


def _code_value(values: list[float], code: int) -> float:
    idx = code - 1
    if idx < 0 or idx >= len(values):
        return 0.0
    return _to_float(values[idx])


def _om_cost_vector(table: Any, row_prefix: str) -> list[float]:
    for row in _iter_rows(table):
        first_col = next(iter(row.values()), "")
        if row_prefix.lower() in str(first_col).lower():
            aliases: list[list[str]] = [
                ["PLTU"],
                ["PLTGU", "CCGT"],
                ["PLTG", "OCGT"],
                ["PLTP"],
                ["PLTA"],
                ["PLTMH", "PLTM"],
                ["PLTB"],
                ["PLTSA", "PLTSA", "PLTSa", "WTE"],
                ["PLTBIO", "PLTBio", "PLTBM", "BIOMASS"],
                ["PLTS", "PV", "SOLAR"],
                ["PLTD", "DIESEL"],
            ]
            by_name: list[float] = []
            row_keys = {str(k).strip().upper(): k for k in row.keys()}
            for group in aliases:
                value = 0.0
                for alias in group:
                    key = row_keys.get(alias.strip().upper())
                    if key is not None:
                        value = _to_float(row.get(key))
                        break
                by_name.append(value)

            # If named columns are missing/zero, fall back to historical positional order.
            if sum(abs(v) for v in by_name) > 0:
                return by_name
            vals = list(row.values())[1:12]
            return [_to_float(v) for v in vals]
    return [0.0] * 11


def _pp_identity_is_explicit(pp: PowerPlantAgent) -> bool:
    return str(getattr(pp, "PPIdentitySource", "") or "").strip().lower() == "explicit"


def _normalize_key(text: str) -> str:
    return " ".join(text.lower().split())


def _normalize_token(value: object) -> str:
    text = _normalize_key(str(value or ""))
    if text in {"", "nan", "none", "null"}:
        return ""
    return text
