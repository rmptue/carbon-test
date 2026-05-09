"""Lightweight matched rerun for retirement ON/OFF pipeline auditing.

This avoids the heavy full mechanism export and writes only the tables needed
to check whether fossil disappearance is coming from profitability retirement
counters or from the operating-lifetime filter.
"""

from __future__ import annotations

import json
import sys
import argparse
from dataclasses import fields
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from carbontipping_abm.model import CarbonTippingABMModel, ModelConfig


SOURCE_ROOT = ROOT / "output" / "dashboard-live" / "strong_benchmark_psam"
OUT_ROOT = ROOT / "output" / "retirement_pipeline_audit" / "light_rerun"


RUNS = {
    "on": SOURCE_ROOT / "retire1_mech1" / "selected_full_mechanism" / "run-config.json",
    "off": SOURCE_ROOT / "retire0_mech1" / "selected_mechanism_output" / "run-config.json",
}


def _load_config(path: Path, final_year: int) -> ModelConfig:
    raw = json.loads(path.read_text(encoding="utf-8"))
    allowed = {f.name for f in fields(ModelConfig)}
    cfg: dict[str, Any] = {k: v for k, v in raw.items() if k in allowed}
    for key in [
        "stringency_roadmap",
        "category_phase_start_year",
        "carbon_phase_schedule",
        "carbon_scope_schedule",
    ]:
        if key in cfg and isinstance(cfg[key], dict):
            cfg[key] = _coerce_int_keys(cfg[key])
    cfg["data_dir"] = ROOT / "data"
    cfg["start_year"] = 2010
    cfg["final_year"] = final_year
    cfg["skip_reliability_recording"] = True
    cfg["skip_detailed_market_records"] = True
    return ModelConfig(**cfg)


def _coerce_int_keys(value: dict[str, Any]) -> dict[int | str, Any]:
    coerced: dict[int | str, Any] = {}
    for key, item in value.items():
        try:
            coerced[int(key)] = item
        except (TypeError, ValueError):
            coerced[key] = item
    return coerced


def _write_audit(label: str, model: CarbonTippingABMModel, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    compact = pd.DataFrame(model.compact_summary_rows)
    profit = pd.DataFrame(model.plant_profitability_rows)
    compact.to_csv(out_dir / "cek-CompactSummary.csv", index=False)
    profit.to_csv(out_dir / "cek-PlantProfitability.csv", index=False)
    if model.retirement_case_rows:
        pd.DataFrame(model.retirement_case_rows).to_csv(out_dir / "cek-RetirementCases.csv", index=False)

    if not compact.empty:
        cols = [
            "year",
            "policy_retired_capacity_mw",
            "policy_retired_count",
            "renewable_share_of_generation",
            "ops_emission_intensity_tco2_mwh",
            "carbon_price_usd_tco2",
        ]
        have = [c for c in cols if c in compact.columns]
        print(f"\n[{label}] compact tail")
        print(compact[have].tail(8).to_string(index=False))

    if not profit.empty:
        for col in [
            "year",
            "generation_mwh_year",
            "is_fossil",
            "policy_retirement_eligible",
            "age_years",
            "plant_lifetime_years",
            "consecutive_negative_margin_years",
        ]:
            if col in profit.columns:
                profit[col] = pd.to_numeric(profit[col], errors="coerce").fillna(0)
        fossil = profit[profit["is_fossil"].eq(1)].copy()
        yearly = fossil.groupby("year").agg(
            fossil_rows=("generation_mwh_year", "size"),
            fossil_generation_mwh=("generation_mwh_year", "sum"),
            eligible_rows=("policy_retirement_eligible", "sum"),
            age_ge_life_rows=("age_years", lambda s: int((s >= fossil.loc[s.index, "plant_lifetime_years"]).sum())),
            neg5_rows=("consecutive_negative_margin_years", lambda s: int((s >= 5).sum())),
        ).reset_index()
        yearly.to_csv(out_dir / "fossil_profitability_yearly_audit.csv", index=False)
        print(f"\n[{label}] fossil audit tail")
        print(yearly.tail(8).to_string(index=False))


def run_one(label: str, config_path: Path, final_year: int) -> None:
    cfg = _load_config(config_path, final_year)
    model = CarbonTippingABMModel(cfg)
    print(f"[{label}] start: lifetime={cfg.enforce_operating_lifetime_retirement}, "
          f"profitability={cfg.enable_profitability_retirement}, neg_years={cfg.retirement_negative_margin_years}",
          flush=True)
    while model.year <= model.final_year:
        model.step()
        if model.year % 5 == 0 or model.year > model.final_year:
            print(f"[{label}] completed {model.year - 1}", flush=True)
    suffix = "" if final_year == 2060 else f"_to_{final_year}"
    _write_audit(label, model, OUT_ROOT / f"{label}{suffix}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Lightweight matched rerun for retirement ON/OFF pipeline auditing."
    )
    parser.add_argument("labels", nargs="*", choices=sorted(RUNS))
    parser.add_argument("--final-year", type=int, default=2060)
    args = parser.parse_args()
    labels = args.labels or list(RUNS)
    for label in labels:
        if label not in RUNS:
            known = ", ".join(sorted(RUNS))
            raise SystemExit(f"Unknown run label {label!r}; expected one of: {known}")
        run_one(label, RUNS[label], args.final_year)


if __name__ == "__main__":
    main()
