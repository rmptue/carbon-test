"""Carbon market modules for hybrid carbon pricing integration.

This module is intentionally framework-like and deterministic by seed:
- Scope expands by policy schedule (coal -> gas -> diesel by default).
- Benchmark stringency tightens over time.
- Periodic double-auction style matching clears buy/sell orders.
- Price-supply adjustment can absorb auction supply into a reserve bank.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, float(value)))


def _norm_token(value: object) -> str:
    text = str(value or "").strip().lower()
    if text in {"", "nan", "none", "null"}:
        return ""
    return text


def _owner_group(owner_entity: object) -> str:
    token = _norm_token(owner_entity)
    if not token:
        return "other"
    token_flat = token.replace(" ", "")
    if "plnip" in token_flat or "pln ip" in token:
        return "pln_ip"
    if "plnnp" in token_flat or "pln np" in token:
        return "pln_np"
    if "pln" in token:
        return "pln"
    if "ipp" in token:
        return "ipp"
    return "other"


def _is_priority_owner_group(group: str) -> bool:
    return group in {"pln", "pln_ip", "pln_np"}


@dataclass(frozen=True)
class CapSchedule:
    scope_schedule: dict[int, list[str]]

    def scope_for_year(self, year: int) -> set[str]:
        active: list[str] = []
        for y in sorted(self.scope_schedule):
            if year >= y:
                active = self.scope_schedule[y]
            else:
                break
        return {s.strip().lower() for s in active}


@dataclass(frozen=True)
class BenchmarkSchedule:
    tightening_rate: float
    start_year: int
    base_kg_per_mwh: dict[str, float]

    def benchmark_for(self, fuel_group: str, year: int) -> float:
        base = float(self.base_kg_per_mwh.get(fuel_group.lower(), 0.0))
        years = max(0, int(year) - int(self.start_year))
        factor = (1.0 - _clamp(self.tightening_rate, 0.0, 0.95)) ** years
        return max(base * factor, 0.0)


@dataclass(frozen=True)
class PriceSupplyAdjustmentConfig:
    price_floor: float
    price_ceiling: float
    reserve_absorb_share: float


@dataclass(frozen=True)
class CarbonPolicyConfig:
    enabled: bool
    scope_schedule: dict[int, list[str]]
    policy_start_year: int
    benchmark_tightening_rate: float
    stringency_roadmap: dict[int, float]
    phase_schedule: dict[int, int]
    category_phase_start_year: dict[int, int]
    policy_reform_start_year: int
    pre_reform_trade_activity_factor: float
    auction_share: float
    reserve_absorb_share: float
    scarcity_trigger: float
    priority_trade_overrules: bool
    price_floor: float
    price_ceiling: float
    psam_intake_rate_phi: float = 0.24
    psam_min_adjustment_share_rho: float = 0.05
    psam_kappa: float = 0.50
    psam_min_adjustment_mtco2: float = 10.0
    psam_bau_margin_share: float = 0.01
    bau_issuance_ceiling_share: float = 1.0
    penalty_price: float = 150.0
    benchmark_start_year: int = 2010
    enable_explicit_sell_store_rule: bool = True
    sell_store_tightening_weight: float = 0.60
    sell_store_price_weight: float = 0.20
    sell_store_max_reserve_share: float = 0.70


@dataclass(frozen=True)
class PlantCarbonState:
    plant_uid: int
    fuel_group: str
    carbon_trade_category: int
    cap_intensity_tco2_mwh: float
    policy_phase_start_year: int
    generation_mwh: float
    emission_factor_kg_mwh: float
    carry_allowance_tco2: float
    marginal_abatement_cost_usd_tco2: float
    expected_price_usd_tco2: float
    avg_total_emissions_prev3y_tco2: float = 0.0
    avg_emission_intensity_prev3y_tco2_mwh: float = 0.0
    power_plant_name: str = ""
    l3_machine: str = ""
    owner_entity: str = ""


@dataclass(frozen=True)
class Order:
    order_id: str
    plant_uid: int
    side: str  # "bid" or "ask"
    quantity_tco2: float
    price_usd_tco2: float
    source: str  # "plant" or "auction"


@dataclass(frozen=True)
class Trade:
    buyer_uid: int
    seller_uid: int
    quantity_tco2: float
    price_usd_tco2: float


@dataclass(frozen=True)
class AuctionResult:
    year: int
    region_code: int
    session: str
    clearing_price_usd_tco2: float
    traded_volume_tco2: float
    demand_tco2: float
    supply_tco2: float
    scarcity_metric: float
    reserve_released_tco2: float
    reserve_absorbed_tco2: float
    reserve_bank_tco2: float
    psam_bank_tco2: float
    psam_u_tco2: float
    psam_l_tco2: float
    psam_c_tco2: float
    psam_m_tco2: float
    psam_flow_tco2: float
    issuance_total_tco2: float
    issuance_ceiling_tco2: float
    issuance_scale: float
    government_auction_volume_tco2: float
    government_auction_revenue_usd: float
    benchmark_scope: tuple[str, ...]


@dataclass(frozen=True)
class AllowanceAccount:
    plant_uid: int
    carry_in_tco2: float
    allocated_free_tco2: float
    bought_tco2: float
    sold_tco2: float
    surrendered_tco2: float
    closing_tco2: float
    compliance_gap_tco2: float
    penalty_payment_usd: float
    carbon_payment_usd: float
    carbon_revenue_usd: float
    abated_tco2: float
    benchmark_intensity_tco2_mwh: float
    avg_total_emissions_prev3y_tco2: float
    avg_emission_intensity_prev3y_tco2_mwh: float
    formula_allowance_tco2: float
    strategic_storage_tco2: float
    offered_for_sale_tco2: float


class CarbonMarketEngine:
    def __init__(self, config: CarbonPolicyConfig, rng: np.random.Generator):
        self.config = config
        self.rng = rng
        self.cap_schedule = CapSchedule(config.scope_schedule)
        self.benchmark_schedule = BenchmarkSchedule(
            tightening_rate=config.benchmark_tightening_rate,
            start_year=config.benchmark_start_year,
            base_kg_per_mwh={
                "coal": 950.0,
                "gas": 490.0,
                "diesel": 740.0,
            },
        )
        self.psa = PriceSupplyAdjustmentConfig(
            price_floor=config.price_floor,
            price_ceiling=config.price_ceiling,
            reserve_absorb_share=config.reserve_absorb_share,
        )
        self._reserve_bank_tco2_by_region: dict[int, float] = {}

    def is_active_year(self, year: int) -> bool:
        return bool(self.config.enabled) and int(year) >= int(self.config.policy_start_year)

    def scope_for_year(self, year: int) -> set[str]:
        if not self.is_active_year(year):
            return set()
        return self.cap_schedule.scope_for_year(year)

    def in_scope(self, fuel_group: str, year: int) -> bool:
        return fuel_group.lower() in self.scope_for_year(year)

    def category_start_year(self, category: int) -> int:
        return int(self.config.category_phase_start_year.get(int(category), self.config.policy_start_year))

    def phase_for_year(self, year: int) -> int:
        if not self.is_active_year(year):
            return 0
        declared = {int(k): int(v) for k, v in self.config.phase_schedule.items()}
        if not declared:
            stage_years = sorted(int(y) for y in self.config.scope_schedule.keys() if int(y) >= int(self.config.policy_start_year))
            if not stage_years:
                return 1
            phase = 1
            for idx, y in enumerate(stage_years):
                if year >= y:
                    phase = idx + 1
                else:
                    break
            return phase
        phase = int(min(declared.values()))
        for y in sorted(declared.keys()):
            if year >= y:
                phase = int(declared[y])
            else:
                break
        return phase

    def _stringency_multiplier(self, year: int) -> float:
        roadmap = {int(k): float(v) for k, v in self.config.stringency_roadmap.items()}
        if not roadmap:
            return 1.0
        active = 1.0
        for y in sorted(roadmap.keys()):
            if year >= y:
                active = float(roadmap[y])
            else:
                break
        return max(active, 0.0)

    def _trade_activity_factor(self, year: int) -> float:
        if year < int(self.config.policy_reform_start_year):
            return _clamp(self.config.pre_reform_trade_activity_factor, 0.0, 1.0)
        return 1.0

    def _effective_price_bounds(self, year: int) -> tuple[float, float]:
        """Apply annual floor escalation while keeping a valid [floor, ceiling] corridor."""
        years = max(0, int(year) - int(self.config.policy_start_year))
        floor = max(0.0, float(self.psa.price_floor)) * (1.10 ** years)
        ceiling = max(float(self.psa.price_ceiling), floor + 1e-6)
        return floor, ceiling

    def add_government_reserve(self, region_code: int, quantity_tco2: float) -> float:
        """Inject withdrawn allowances into the regional government reserve bank."""
        qty = max(0.0, float(quantity_tco2))
        if qty <= 0.0:
            return 0.0
        self._reserve_bank_tco2_by_region[region_code] = (
            float(self._reserve_bank_tco2_by_region.get(region_code, 0.0)) + qty
        )
        return qty

    def reserve_bank_tco2(self, region_code: int) -> float:
        return max(0.0, float(self._reserve_bank_tco2_by_region.get(region_code, 0.0)))

    def cancel_reserve_bank_tco2(self, region_code: int, quantity_tco2: float) -> float:
        """Cancel allowances from government reserve stock, bounded by available bank."""
        qty = max(0.0, float(quantity_tco2))
        if qty <= 0.0:
            return 0.0
        bank = self.reserve_bank_tco2(region_code)
        cancelled = min(bank, qty)
        self._reserve_bank_tco2_by_region[region_code] = bank - cancelled
        return cancelled

    def run_period(
        self,
        *,
        year: int,
        region_code: int,
        states: Sequence[PlantCarbonState],
        session: str = "annual",
        allocation_fraction: float = 1.0,
        session_share: float = 1.0,
        maximum_allowance_tco2: float | None = None,
        issuance_ceiling_override_tco2: float | None = None,
        planned_abatement_tco2: dict[int, float] | None = None,
    ) -> tuple[AuctionResult, list[Order], list[Trade], dict[int, AllowanceAccount]]:
        alloc_fraction = _clamp(allocation_fraction, 0.0, 1.0)
        session_share = _clamp(session_share, 0.0, 1.0)
        price_floor, price_ceiling = self._effective_price_bounds(year)
        if not self.is_active_year(year):
            accounts = {
                s.plant_uid: AllowanceAccount(
                    plant_uid=s.plant_uid,
                    carry_in_tco2=max(0.0, s.carry_allowance_tco2),
                    allocated_free_tco2=0.0,
                    bought_tco2=0.0,
                    sold_tco2=0.0,
                    surrendered_tco2=0.0,
                    closing_tco2=max(0.0, s.carry_allowance_tco2),
                    compliance_gap_tco2=0.0,
                    penalty_payment_usd=0.0,
                    carbon_payment_usd=0.0,
                    carbon_revenue_usd=0.0,
                    abated_tco2=0.0,
                    benchmark_intensity_tco2_mwh=0.0,
                    avg_total_emissions_prev3y_tco2=0.0,
                    avg_emission_intensity_prev3y_tco2_mwh=0.0,
                    formula_allowance_tco2=0.0,
                    strategic_storage_tco2=0.0,
                    offered_for_sale_tco2=0.0,
                )
                for s in states
            }
            result = AuctionResult(
                year=year,
                region_code=region_code,
                session=session,
                clearing_price_usd_tco2=0.0,
                traded_volume_tco2=0.0,
                demand_tco2=0.0,
                supply_tco2=0.0,
                scarcity_metric=0.0,
                reserve_released_tco2=0.0,
                reserve_absorbed_tco2=0.0,
                reserve_bank_tco2=float(self._reserve_bank_tco2_by_region.get(region_code, 0.0)),
                psam_bank_tco2=0.0,
                psam_u_tco2=0.0,
                psam_l_tco2=0.0,
                psam_c_tco2=0.0,
                psam_m_tco2=0.0,
                psam_flow_tco2=0.0,
                issuance_total_tco2=0.0,
                issuance_ceiling_tco2=0.0,
                issuance_scale=1.0,
                government_auction_volume_tco2=0.0,
                government_auction_revenue_usd=0.0,
                benchmark_scope=tuple(),
            )
            return result, [], [], accounts

        scope = self.scope_for_year(year)
        reserve_bank = float(self._reserve_bank_tco2_by_region.get(region_code, 0.0))
        auction_supply = 0.0
        trade_activity = self._trade_activity_factor(year)
        auction_share = _clamp(self.config.auction_share, 0.0, 1.0) * trade_activity

        orders: list[Order] = []
        surrendered_tco2: dict[int, float] = {}
        free_alloc_tco2: dict[int, float] = {}
        abated_tco2: dict[int, float] = {}
        benchmark_intensity_tco2_mwh: dict[int, float] = {}
        avg_total_prev3y_tco2: dict[int, float] = {}
        avg_intensity_prev3y_tco2_mwh: dict[int, float] = {}
        formula_allowance_tco2: dict[int, float] = {}
        issuance_raw_by_plant: dict[int, float] = {}
        verified_by_plant: dict[int, float] = {}
        expected_price_by_plant: dict[int, float] = {}
        mac_by_plant: dict[int, float] = {}
        strategic_storage_by_plant: dict[int, float] = {}
        offered_for_sale_by_plant: dict[int, float] = {}

        tightening_step = 1.0 - _clamp(self.config.benchmark_tightening_rate, 0.0, 0.07)
        stringency_now = self._stringency_multiplier(year)
        stringency_next = self._stringency_multiplier(year + 1)
        shrink_ratio = tightening_step * (stringency_next / max(stringency_now, 1e-9))
        benchmark_shrink_signal = max(0.0, 1.0 - shrink_ratio)

        for s in states:
            cat_start = max(self.config.policy_start_year, int(s.policy_phase_start_year))
            if s.fuel_group.lower() not in scope or year < cat_start:
                surrendered_tco2[s.plant_uid] = 0.0
                free_alloc_tco2[s.plant_uid] = 0.0
                abated_tco2[s.plant_uid] = 0.0
                benchmark_intensity_tco2_mwh[s.plant_uid] = 0.0
                avg_total_prev3y_tco2[s.plant_uid] = 0.0
                avg_intensity_prev3y_tco2_mwh[s.plant_uid] = 0.0
                formula_allowance_tco2[s.plant_uid] = 0.0
                issuance_raw_by_plant[s.plant_uid] = 0.0
                verified_by_plant[s.plant_uid] = 0.0
                expected_price_by_plant[s.plant_uid] = _clamp(
                    s.expected_price_usd_tco2,
                    price_floor,
                    price_ceiling,
                )
                mac_by_plant[s.plant_uid] = max(0.0, s.marginal_abatement_cost_usd_tco2)
                strategic_storage_by_plant[s.plant_uid] = 0.0
                offered_for_sale_by_plant[s.plant_uid] = 0.0
                continue

            years = max(0, int(year) - int(self.config.policy_start_year))
            base_benchmark = max(0.0, float(s.cap_intensity_tco2_mwh))
            tightening_factor = (1.0 - _clamp(self.config.benchmark_tightening_rate, 0.0, 0.07)) ** years
            benchmark = base_benchmark * self._stringency_multiplier(year) * tightening_factor
            verified = max(0.0, s.emission_factor_kg_mwh * max(s.generation_mwh, 0.0) / 1000.0)
            avg_intensity = max(
                0.0,
                float(s.avg_emission_intensity_prev3y_tco2_mwh),
            )
            if avg_intensity <= 0:
                avg_intensity = max(0.0, float(s.emission_factor_kg_mwh) / 1000.0)
            avg_total = max(0.0, float(s.avg_total_emissions_prev3y_tco2))
            if avg_total <= 0:
                avg_total = verified
            # PTBAE-PU formula:
            # free-allocation baseline = (benchmark / avg_intensity_prev3y) * avg_total_emission_prev3y
            cap_allow = (benchmark / max(avg_intensity, 1e-9)) * avg_total
            cap_allow = max(0.0, cap_allow)
            benchmark_intensity_tco2_mwh[s.plant_uid] = benchmark
            avg_total_prev3y_tco2[s.plant_uid] = avg_total
            avg_intensity_prev3y_tco2_mwh[s.plant_uid] = avg_intensity
            formula_allowance_tco2[s.plant_uid] = cap_allow * alloc_fraction
            issuance_raw_by_plant[s.plant_uid] = cap_allow * alloc_fraction
            verified_by_plant[s.plant_uid] = verified

            expected_price = _clamp(
                s.expected_price_usd_tco2,
                price_floor,
                price_ceiling,
            )
            expected_price_by_plant[s.plant_uid] = expected_price
            mac_by_plant[s.plant_uid] = max(0.0, s.marginal_abatement_cost_usd_tco2)

        issuance_total_raw = sum(max(0.0, v) for v in issuance_raw_by_plant.values())
        issuance_ceiling = float("inf")
        issuance_scale = 1.0
        if issuance_ceiling_override_tco2 is not None:
            issuance_ceiling = max(0.0, float(issuance_ceiling_override_tco2))
            if issuance_total_raw > issuance_ceiling + 1e-12:
                issuance_scale = issuance_ceiling / max(issuance_total_raw, 1e-12)
        elif maximum_allowance_tco2 is not None:
            issuance_ceiling = (
                max(0.0, float(maximum_allowance_tco2))
                * _clamp(self.config.bau_issuance_ceiling_share, 0.0, 1.0)
            )
            if issuance_total_raw > issuance_ceiling + 1e-12:
                issuance_scale = issuance_ceiling / max(issuance_total_raw, 1e-12)

        for s in states:
            issued_total = issuance_raw_by_plant.get(s.plant_uid, 0.0) * issuance_scale
            formula_allowance_tco2[s.plant_uid] = issued_total
            free_alloc = issued_total * (1.0 - auction_share)
            free_alloc_tco2[s.plant_uid] = free_alloc
            auction_supply += issued_total * auction_share

            verified = verified_by_plant.get(s.plant_uid, 0.0)
            expected_price = expected_price_by_plant.get(
                s.plant_uid,
                _clamp(
                    s.expected_price_usd_tco2,
                    price_floor,
                    price_ceiling,
                ),
            )
            mac = mac_by_plant.get(s.plant_uid, max(0.0, s.marginal_abatement_cost_usd_tco2))

            # Abatement choice:
            # - If a national planner provides per-plant abatement, use that directly.
            # - Otherwise use endogenous MAC-vs-expected-price rule.
            deficit_before_abatement = max(0.0, verified - (s.carry_allowance_tco2 + free_alloc))
            abate = 0.0
            if deficit_before_abatement > 0:
                if planned_abatement_tco2 is not None:
                    planned_raw = planned_abatement_tco2.get(s.plant_uid, 0.0)
                    try:
                        planned_value = float(planned_raw)
                    except (TypeError, ValueError):
                        planned_value = 0.0
                    abate = _clamp(
                        planned_value,
                        0.0,
                        deficit_before_abatement,
                    )
                elif mac <= expected_price:
                    advantage = max(expected_price - mac, 0.0)
                    abate_share = _clamp(advantage / max(expected_price, 1e-6), 0.0, 0.6)
                    abate = deficit_before_abatement * abate_share
            surrendered = max(0.0, verified - abate)
            net_need = surrendered - (s.carry_allowance_tco2 + free_alloc)

            surrendered_tco2[s.plant_uid] = surrendered
            abated_tco2[s.plant_uid] = abate
            strategic_storage_by_plant[s.plant_uid] = 0.0
            offered_for_sale_by_plant[s.plant_uid] = 0.0

            if net_need > 0:
                qty = net_need * trade_activity
                buyer_cap = min(
                    max(price_floor, price_ceiling),
                    max(price_floor, self.config.penalty_price),
                )
                if mac > 0:
                    buyer_cap = min(buyer_cap, max(mac, price_floor))
                buyer_cap = min(buyer_cap, max(expected_price, price_floor))
                bid_price = _clamp(
                    buyer_cap * (1.0 - float(self.rng.uniform(0.0, 0.05))),
                    price_floor,
                    price_ceiling,
                )
                orders.append(
                    Order(
                        order_id=f"{year}-{region_code}-{session}-bid-{s.plant_uid}",
                        plant_uid=s.plant_uid,
                        side="bid",
                        quantity_tco2=qty,
                        price_usd_tco2=bid_price,
                        source="plant",
                    )
                )
            elif net_need < 0:
                surplus_qty = abs(net_need)
                reserve_qty = 0.0
                if self.config.enable_explicit_sell_store_rule:
                    price_span = max(price_ceiling - price_floor, 1e-9)
                    price_signal = _clamp((expected_price - price_floor) / price_span, 0.0, 1.0)
                    reserve_share = _clamp(
                        benchmark_shrink_signal * _clamp(self.config.sell_store_tightening_weight, 0.0, 2.0)
                        + price_signal * _clamp(self.config.sell_store_price_weight, 0.0, 2.0),
                        0.0,
                        _clamp(self.config.sell_store_max_reserve_share, 0.0, 0.95),
                    )
                    reserve_qty = surplus_qty * reserve_share
                strategic_storage_by_plant[s.plant_uid] = reserve_qty
                offered_for_sale_qty = max(0.0, surplus_qty - reserve_qty)
                offered_for_sale_by_plant[s.plant_uid] = offered_for_sale_qty
                qty = offered_for_sale_qty * trade_activity
                if qty <= 1e-12:
                    continue
                reservation_price = max(expected_price * (1.0 - float(self.rng.uniform(0.0, 0.05))), mac)
                ask_price = _clamp(
                    reservation_price,
                    price_floor,
                    price_ceiling,
                )
                orders.append(
                    Order(
                        order_id=f"{year}-{region_code}-{session}-ask-{s.plant_uid}",
                        plant_uid=s.plant_uid,
                        side="ask",
                        quantity_tco2=qty,
                        price_usd_tco2=ask_price,
                        source="plant",
                    )
                )

        # PSAM-style reserve flow using maximum-allowance reference.
        bank_total = sum(
            max(
                0.0,
                float(s.carry_allowance_tco2)
                + float(free_alloc_tco2.get(s.plant_uid, 0.0))
                - float(surrendered_tco2.get(s.plant_uid, 0.0)),
            )
            for s in states
        )
        allowance_ref = max(0.0, float(maximum_allowance_tco2)) if maximum_allowance_tco2 is not None else sum(
            max(0.0, float(v)) for v in surrendered_tco2.values()
        )
        allowance_ref *= session_share
        phi = _clamp(self.config.psam_intake_rate_phi, 0.01, 0.95)
        rho = _clamp(self.config.psam_min_adjustment_share_rho, 0.0, 1.0)
        kappa = _clamp(self.config.psam_kappa, 0.0, 1.0)
        m_min = max(0.0, float(self.config.psam_min_adjustment_mtco2) * 1_000_000.0 * session_share)
        m_t = max(m_min, rho * allowance_ref)
        u_t = (m_t / phi) if phi > 0 else 0.0
        l_t = kappa * u_t
        c_t = (u_t / (1.0 - phi)) if phi < 1.0 else u_t
        psam_flow = 0.0
        if bank_total > c_t:
            psam_flow = phi * bank_total
        elif bank_total > u_t:
            psam_flow = bank_total - u_t
        elif bank_total < l_t:
            psam_flow = -min(m_t, reserve_bank)

        reserve_released = 0.0
        reserve_absorbed = 0.0
        if psam_flow > 0:
            absorb = min(psam_flow, auction_supply)
            auction_supply -= absorb
            reserve_bank += absorb
            reserve_absorbed += absorb
        elif psam_flow < 0:
            release = min(-psam_flow, reserve_bank)
            reserve_bank -= release
            auction_supply += release
            reserve_released += release

        if auction_supply > 0:
            orders.append(
                Order(
                    order_id=f"{year}-{region_code}-{session}-ask-auction",
                    plant_uid=-1,
                    side="ask",
                    quantity_tco2=auction_supply,
                    price_usd_tco2=price_floor,
                    source="auction",
                )
            )

        raw_bids = [o for o in orders if o.side == "bid" and o.quantity_tco2 > 0]
        raw_asks = [o for o in orders if o.side == "ask" and o.quantity_tco2 > 0]
        demand_raw = sum(o.quantity_tco2 for o in raw_bids)
        supply_raw = sum(o.quantity_tco2 for o in raw_asks)
        scarcity_metric = (demand_raw / max(supply_raw, 1e-9)) if demand_raw > 0 else 0.0

        bids = sorted([o for o in orders if o.side == "bid" and o.quantity_tco2 > 0], key=lambda o: o.price_usd_tco2, reverse=True)
        asks = sorted([o for o in orders if o.side == "ask" and o.quantity_tco2 > 0], key=lambda o: o.price_usd_tco2)

        state_by_uid = {s.plant_uid: s for s in states}

        owner_group_by_uid = {
            s.plant_uid: _owner_group(s.owner_entity)
            for s in states
        }

        def trade_pair_allowed(buyer_uid: int, seller_uid: int) -> bool:
            if buyer_uid <= 0 or seller_uid <= 0:
                return True
            buyer = state_by_uid.get(buyer_uid)
            seller = state_by_uid.get(seller_uid)
            if buyer is None or seller is None:
                return True
            buyer_entity = _norm_token(buyer.power_plant_name)
            seller_entity = _norm_token(seller.power_plant_name)
            buyer_machine = _norm_token(buyer.l3_machine)
            seller_machine = _norm_token(seller.l3_machine)
            if buyer_entity and seller_entity and buyer_entity == seller_entity:
                return False
            if buyer_machine and seller_machine and buyer_machine == seller_machine:
                return False
            return True

        def trade_priority_rank(buyer_uid: int, seller_uid: int) -> int:
            if not self.config.priority_trade_overrules:
                return 1
            buyer_group = owner_group_by_uid.get(buyer_uid, "other")
            seller_group = owner_group_by_uid.get(seller_uid, "other")
            if _is_priority_owner_group(buyer_group) or _is_priority_owner_group(seller_group):
                return 0 if (_is_priority_owner_group(buyer_group) and _is_priority_owner_group(seller_group)) else 1
            return 1

        trades: list[Trade] = []
        rem_bid = [o.quantity_tco2 for o in bids]
        rem_ask = [o.quantity_tco2 for o in asks]
        clearing_price = price_floor
        matched_pairs: list[tuple[int, int, float, float]] = []
        price_eps = 1e-9
        while True:
            matched_i: int | None = None
            matched_j: int | None = None
            for i in range(len(bids)):
                if rem_bid[i] <= 1e-12:
                    continue
                best_market_price: float | None = None
                candidate_js_at_market_price: list[int] = []
                for j in range(len(asks)):
                    if rem_ask[j] <= 1e-12:
                        continue
                    if bids[i].price_usd_tco2 + price_eps < asks[j].price_usd_tco2:
                        break
                    if not trade_pair_allowed(bids[i].plant_uid, asks[j].plant_uid):
                        continue
                    price = asks[j].price_usd_tco2
                    if best_market_price is None or price < (best_market_price - price_eps):
                        best_market_price = price
                        candidate_js_at_market_price = [j]
                    elif abs(price - best_market_price) <= price_eps:
                        candidate_js_at_market_price.append(j)
                if candidate_js_at_market_price:
                    if self.config.priority_trade_overrules:
                        best_j = min(
                            candidate_js_at_market_price,
                            key=lambda j: (
                                trade_priority_rank(bids[i].plant_uid, asks[j].plant_uid),
                                -rem_ask[j],
                                j,
                            ),
                        )
                    else:
                        best_j = min(candidate_js_at_market_price)
                    matched_i = i
                    matched_j = best_j
                    break
            if matched_i is None or matched_j is None:
                break
            i = matched_i
            j = matched_j
            qty = min(rem_bid[i], rem_ask[j])
            if qty <= 0:
                continue
            price = _clamp(
                (bids[i].price_usd_tco2 + asks[j].price_usd_tco2) / 2.0,
                price_floor,
                price_ceiling,
            )
            clearing_price = price
            matched_pairs.append((i, j, qty, price))
            rem_bid[i] -= qty
            rem_ask[j] -= qty

        use_uniform_auction = (
            reserve_released > 0
            or reserve_absorbed > 0
            or abs(psam_flow) > 1e-9
        )
        if matched_pairs:
            if use_uniform_auction:
                total_qty = sum(qty for _, _, qty, _ in matched_pairs)
                if total_qty > 0:
                    uniform_price = _clamp(
                        sum(qty * px for _, _, qty, px in matched_pairs) / total_qty,
                        price_floor,
                        price_ceiling,
                    )
                else:
                    uniform_price = price_floor
                clearing_price = uniform_price
                for i, j, qty, _ in matched_pairs:
                    trades.append(
                        Trade(
                            buyer_uid=bids[i].plant_uid,
                            seller_uid=asks[j].plant_uid,
                            quantity_tco2=qty,
                            price_usd_tco2=uniform_price,
                        )
                    )
            else:
                for i, j, qty, px in matched_pairs:
                    trades.append(
                        Trade(
                            buyer_uid=bids[i].plant_uid,
                            seller_uid=asks[j].plant_uid,
                            quantity_tco2=qty,
                            price_usd_tco2=px,
                        )
                    )

        # Price-supply adjustment: absorb part of auction allowances when no trade clears.
        if not trades and auction_supply > 0:
            reserve_absorbed += auction_supply * _clamp(self.psa.reserve_absorb_share, 0.0, 1.0)
            reserve_bank += reserve_absorbed

        demand_total = sum(o.quantity_tco2 for o in bids)
        supply_total = sum(o.quantity_tco2 for o in asks)
        traded_total = sum(t.quantity_tco2 for t in trades)

        # Use corridor controls when demand exists but market did not clear.
        if demand_total > 0 and traded_total <= 0:
            clearing_price = price_floor

        self._reserve_bank_tco2_by_region[region_code] = reserve_bank

        bought_by_plant: dict[int, float] = {}
        sold_by_plant: dict[int, float] = {}
        payment_by_plant: dict[int, float] = {}
        revenue_by_plant: dict[int, float] = {}
        for t in trades:
            bought_by_plant[t.buyer_uid] = bought_by_plant.get(t.buyer_uid, 0.0) + t.quantity_tco2
            sold_by_plant[t.seller_uid] = sold_by_plant.get(t.seller_uid, 0.0) + t.quantity_tco2
            payment_by_plant[t.buyer_uid] = payment_by_plant.get(t.buyer_uid, 0.0) + (t.quantity_tco2 * t.price_usd_tco2)
            revenue_by_plant[t.seller_uid] = revenue_by_plant.get(t.seller_uid, 0.0) + (t.quantity_tco2 * t.price_usd_tco2)

        government_auction_volume_tco2 = sum(
            t.quantity_tco2 for t in trades if t.seller_uid <= 0
        )
        government_auction_revenue_usd = sum(
            t.quantity_tco2 * t.price_usd_tco2 for t in trades if t.seller_uid <= 0
        )

        accounts: dict[int, AllowanceAccount] = {}
        for s in states:
            carry_in = max(0.0, s.carry_allowance_tco2)
            alloc = free_alloc_tco2.get(s.plant_uid, 0.0)
            bought = bought_by_plant.get(s.plant_uid, 0.0)
            sold = sold_by_plant.get(s.plant_uid, 0.0)
            surrendered = surrendered_tco2.get(s.plant_uid, 0.0)
            closing_raw = carry_in + alloc + bought - sold - surrendered
            compliance_gap = max(0.0, -closing_raw)
            penalty = 0.0
            closing = max(0.0, closing_raw)
            accounts[s.plant_uid] = AllowanceAccount(
                plant_uid=s.plant_uid,
                carry_in_tco2=carry_in,
                allocated_free_tco2=alloc,
                bought_tco2=bought,
                sold_tco2=sold,
                surrendered_tco2=surrendered,
                closing_tco2=closing,
                compliance_gap_tco2=compliance_gap,
                penalty_payment_usd=penalty,
                carbon_payment_usd=payment_by_plant.get(s.plant_uid, 0.0),
                carbon_revenue_usd=revenue_by_plant.get(s.plant_uid, 0.0),
                abated_tco2=abated_tco2.get(s.plant_uid, 0.0),
                benchmark_intensity_tco2_mwh=benchmark_intensity_tco2_mwh.get(s.plant_uid, 0.0),
                avg_total_emissions_prev3y_tco2=avg_total_prev3y_tco2.get(s.plant_uid, 0.0),
                avg_emission_intensity_prev3y_tco2_mwh=avg_intensity_prev3y_tco2_mwh.get(s.plant_uid, 0.0),
                formula_allowance_tco2=formula_allowance_tco2.get(s.plant_uid, 0.0),
                strategic_storage_tco2=strategic_storage_by_plant.get(s.plant_uid, 0.0),
                offered_for_sale_tco2=offered_for_sale_by_plant.get(s.plant_uid, 0.0),
            )

        result = AuctionResult(
            year=year,
            region_code=region_code,
            session=session,
            clearing_price_usd_tco2=clearing_price,
            traded_volume_tco2=traded_total,
            demand_tco2=demand_total,
            supply_tco2=supply_total,
            scarcity_metric=scarcity_metric,
            reserve_released_tco2=reserve_released,
            reserve_absorbed_tco2=reserve_absorbed,
            reserve_bank_tco2=reserve_bank,
            psam_bank_tco2=bank_total,
            psam_u_tco2=u_t,
            psam_l_tco2=l_t,
            psam_c_tco2=c_t,
            psam_m_tco2=m_t,
            psam_flow_tco2=psam_flow,
            issuance_total_tco2=issuance_total_raw * issuance_scale,
            issuance_ceiling_tco2=issuance_ceiling if math.isfinite(issuance_ceiling) else 0.0,
            issuance_scale=issuance_scale,
            government_auction_volume_tco2=government_auction_volume_tco2,
            government_auction_revenue_usd=government_auction_revenue_usd,
            benchmark_scope=tuple(sorted(scope)),
        )
        return result, orders, trades, accounts
