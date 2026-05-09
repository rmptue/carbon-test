"""CarbonTippingABM package exports.

This module keeps imports lightweight by loading heavy submodules lazily.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .agents import PowerPlantAgent, RegionAgent, TechnologyAgent
    from .model import CarbonTippingABMModel, ModelConfig

__all__ = [
    "ModelConfig",
    "CarbonTippingABMModel",
    "TechnologyAgent",
    "PowerPlantAgent",
    "RegionAgent",
]


def __getattr__(name: str) -> Any:
    if name in {"ModelConfig", "CarbonTippingABMModel"}:
        from .model import CarbonTippingABMModel, ModelConfig

        return {"ModelConfig": ModelConfig, "CarbonTippingABMModel": CarbonTippingABMModel}[name]
    if name in {"TechnologyAgent", "PowerPlantAgent", "RegionAgent"}:
        from .agents import PowerPlantAgent, RegionAgent, TechnologyAgent

        return {
            "TechnologyAgent": TechnologyAgent,
            "PowerPlantAgent": PowerPlantAgent,
            "RegionAgent": RegionAgent,
        }[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
