"""Agent definitions for CarbonTippingABM (Mesa scaffold).

Notes:
- These classes define explicit instance attributes for strict type checking.
- Model logic lives in carbontipping_abm/model.py and assigns values each year.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, TYPE_CHECKING, TypeAlias

from mesa.agent import Agent as MesaAgent

if TYPE_CHECKING:
    from mesa.agent import Agent as MesaAgentTyped
    from carbontipping_abm.model import CarbonTippingABMModel
    AgentBase: TypeAlias = MesaAgentTyped["CarbonTippingABMModel"]
else:
    AgentBase: TypeAlias = MesaAgent


class TechnologyAgent(AgentBase):
    """Represents a technology type (static or time-varying parameters)."""

    def __init__(self, unique_id: int, model: "CarbonTippingABMModel") -> None:
        super().__init__(model)
        self.unique_id = unique_id

        self.TCode: Optional[int] = None
        self.TTypeName: Optional[str] = None
        self.TCapacity: Optional[float] = None
        self.TCF: Optional[float] = None
        self.TAnnual_Efficiency_Loss: Optional[float] = None
        self.TCapital_Cost: Optional[float] = None
        self.TFuel_Cost: Optional[float] = None
        self.TVarOM_Cost: Optional[float] = None
        self.TDepreciation: Optional[float] = None
        self.TLabourCost: Optional[float] = None
        self.TRent_Cost: Optional[float] = None
        self.TConstruction_Period: Optional[float] = None
        self.TGHGCon: Optional[float] = None
        self.TSteel: Optional[float] = None
        self.TAluminium: Optional[float] = None
        self.TConcrete: Optional[float] = None
        self.TEnergy: Optional[float] = None
        self.TGHGOps: Optional[float] = None
        self.TEfficiency: Optional[float] = None
        self.Tyear: Optional[int] = None
        self.TRegion: Optional[int] = None
        self.TMinLoad: Optional[float] = None
        self.TRampRate: Optional[float] = None
        self.TOwner: Optional[int] = None
        self.TLifetime: Optional[int] = None
        self.TCarbonTradeCategory: Optional[int] = None
        self.TSystemTransmission: Optional[str] = None
        self.TPowerPlantName: Optional[str] = None
        self.TL3Machine: Optional[str] = None
        self.TNettoProduction2026_MWh: Optional[float] = None
        self.nl: Dict[str, Any] = {}


class PowerPlantAgent(AgentBase):
    """Represents an individual power plant (per region, per year)."""

    def __init__(self, unique_id: int, model: "CarbonTippingABMModel") -> None:
        super().__init__(model)
        self.unique_id = unique_id

        self.PPYear: Optional[int] = None
        self.PPRegion: Optional[int] = None
        self.PPCode: Optional[int] = None
        self.PPOwner: Optional[int] = None
        self.PPOwnerName: Optional[str] = None
        self.PPTechnologyName: Optional[str] = None
        self.PPIdentitySource: Optional[str] = None
        self.PPCapacity: Optional[float] = None
        self.PPCF: Optional[float] = None
        self.PPAnnual_Efficiency_Loss: Optional[float] = None
        self.PPCapital_Cost: Optional[float] = None
        self.PPFuel_Cost: Optional[float] = None
        self.PPVarOM_Cost: Optional[float] = None
        self.PPFixOM_Cost: Optional[float] = None
        self.PPDepreciation: Optional[float] = None
        self.PPLabourCost: Optional[float] = None
        self.PPRent_Cost: Optional[float] = None
        self.PPConstruction_Period: Optional[float] = None
        self.PPGHGCon: Optional[float] = None
        self.PPSteel: Optional[float] = None
        self.PPAluminium: Optional[float] = None
        self.PPConcrete: Optional[float] = None
        self.PPEnergy: Optional[float] = None
        self.PPGHGOps: Optional[float] = None
        self.PPEfficiency: Optional[float] = None
        self.PPMinLoad: Optional[float] = None
        self.PPRampRate: Optional[float] = None
        self.PPInterestPayment: Optional[List[float]] = None
        self.PPLifetime: Optional[int] = None
        self.PPPeak_Production: Optional[float] = None
        self.PPCycle_Production: Optional[float] = None
        self.PPBase_Production: Optional[float] = None
        self.PPMinProduction: Optional[float] = None
        self.PPPeak_Cost: Optional[float] = None
        self.PPCycle_Cost: Optional[float] = None
        self.PPBase_Cost: Optional[float] = None
        self.PPCarbon_Cost: Optional[float] = None
        self.PPCarbonTradeCategory: Optional[int] = None
        self.PPAvailableProduction: Optional[float] = None
        self.PPMaxDailyProduction: Optional[float] = None
        self.PPActive: Optional[int] = None
        self.PPMaxProduction: Optional[float] = None
        self.Escalation_FuelCost: Optional[float] = None
        self.PPAllowanceBalance_tCO2: Optional[float] = None
        self.PPCarbonPayment_USD: Optional[float] = None
        self.PPCarbonRevenue_USD: Optional[float] = None
        self.PPComplianceGap_tCO2: Optional[float] = None
        self.PPCarbonPenalty_USD: Optional[float] = None
        self.PPAbated_tCO2: Optional[float] = None
        self.PPPowerPlantName: Optional[str] = None
        self.PPL3Machine: Optional[str] = None
        self.PPNettoProduction2026_MWh: Optional[float] = None
        self.PPEAFBase: Optional[float] = None
        self.PPEAFEffective: Optional[float] = None
        self.PPDeratedAvailableProduction: Optional[float] = None
        self.PPContractMinProduction: Optional[float] = None
        self.PPContractShortfall: Optional[float] = None
        self.PPContractShortfallPenaltyCost: Optional[float] = None
        self.PPEAFFallbackFlag: Optional[int] = None
        self.PPEAFFallbackReason: Optional[str] = None
        self.PPPlannedOutageShare: Optional[float] = None
        self.PPForcedOutageFlag: Optional[int] = None
        self.PPNetCF2026: Optional[float] = None
        self.PPEAFRaw: Optional[float] = None
        self.PPOutageSeedBase: Optional[int] = None
        self.PPOutageDrawU01: Optional[float] = None
        self.PPAvailabilityVarianceFactor: Optional[float] = None
        self.PPOutageOverrideApplied: Optional[int] = None
        self.PPOutageScheduleApplied: Optional[int] = None
        self.PPEndogenousBuildFlag: Optional[int] = None
        self.PPEndogenousBuildQueuedYear: Optional[int] = None
        self.PPEndogenousBuildCommissioningYear: Optional[int] = None
        self.nl: Dict[str, Any] = {}


class RegionAgent(AgentBase):
    """Represents a region and its aggregated demand/supply state."""

    def __init__(self, unique_id: int, model: "CarbonTippingABMModel") -> None:
        super().__init__(model)
        self.unique_id = unique_id

        self.region_code: Optional[int] = None
        self.region_name: Optional[str] = None
        self.commercial_demand: Optional[Dict[int, float]] = None
        self.residential_demand: Optional[Dict[int, float]] = None
        self.industrial_demand: Optional[Dict[int, float]] = None
        self.public_demand: Optional[Dict[int, float]] = None
        self.peak_load: Optional[Dict[int, float]] = None
        self.emission: Optional[Dict[int, float]] = None
        self.demand_share: Optional[Dict[str, float]] = None
        self.industry_value: Optional[Dict[int, float]] = None
        self.services_value: Optional[Dict[int, float]] = None

        self.RCode_r: Optional[int] = None
        self.RYear: Optional[int] = None
        self.RTotal_demand: Optional[float] = None
        self.RCommercial_demand: Optional[Dict[int, float]] = None
        self.RResidential_demand: Optional[Dict[int, float]] = None
        self.RIndustrial_demand: Optional[Dict[int, float]] = None
        self.RPublic_demand: Optional[Dict[int, float]] = None
        self.RPeak_load: Optional[Dict[int, float]] = None
        self.RProd_reserves: Optional[float] = None
        self.RCycle_Period: Optional[float] = None
        self.RPeak_Period: Optional[float] = None
        self.RCommercial_peakweight: Optional[float] = None
        self.RResidential_peakweight: Optional[float] = None
        self.RIndustrial_peakweight: Optional[float] = None
        self.RPublic_peakweight: Optional[float] = None
        self.RPeak_final: Optional[float] = None
        self.RTotal_production: Optional[float] = None
        self.RGHGOps: Optional[float] = None
        self.RGHGCon: Optional[float] = None
        self.RSteel: Optional[float] = None
        self.RAluminium: Optional[float] = None
        self.RConcrete: Optional[float] = None
        self.REnergy: Optional[float] = None
        self.REmission: Optional[Dict[int, float]] = None
        self.RTotalFixCost: Optional[float] = None
        self.RElectricityCost: Optional[float] = None
        self.RTotalCost: Optional[float] = None
        self.ROptimisedCost: Optional[float] = None
        self.RSupplyCost: Optional[float] = None
        self.RP_MHP: Optional[float] = None
        self.RP_Hydro: Optional[float] = None
        self.RP_Solar: Optional[float] = None
        self.RP_Wind: Optional[float] = None
        self.RP_Geothermal: Optional[float] = None
        self.RP_Biomass: Optional[float] = None
        self.RP_Biogas: Optional[float] = None
        self.RSupply_PLN: Optional[List[float]] = None
        self.RSupply_IPP: Optional[List[float]] = None
        self.RSupply_Rent: Optional[List[float]] = None
        self.RSupply_peak: Optional[List[float]] = None
        self.RSupply_cycle: Optional[List[float]] = None
        self.RSupply_base: Optional[List[float]] = None
        self.RSupply: Optional[List[float]] = None
        self.RInvestment_value: Optional[List[float]] = None
        self.RFinalDemand: Optional[List[float]] = None
        self.RInterestPayment: Optional[float] = None

        self.daily_total_demand: Optional[float] = None
        self.Cycle_Period: Optional[float] = None
        self.DailyPeakHeight: Optional[float] = None
        self.DailyCycleHeight: Optional[float] = None
        self.DailyBaseHeight: Optional[float] = None
        self.Unserved_PeakDemand: Optional[float] = None
        self.Unserved_CycleDemand: Optional[float] = None
        self.Unserved_BaseDemand: Optional[float] = None
        self.EmissionLimit: Optional[float] = None
        self.nl: Dict[str, Any] = {}
