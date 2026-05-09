"""Simple Tkinter dashboard for CarbonTippingABM sensitivity controls."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk, messagebox
from pathlib import Path
from typing import Any

from carbontipping_abm.model import ModelConfig, CarbonTippingABMModel


def _quantize(value: float, step: float) -> float:
    if step <= 0:
        return value
    return round(value / step) * step


def _parse_year_value_map(raw: str, *, as_int: bool) -> dict[int, float] | dict[int, int]:
    text = str(raw).strip()
    if not text:
        return {}
    out: dict[int, float] | dict[int, int] = {}
    for part in text.split(","):
        token = part.strip()
        if not token:
            continue
        if "=" not in token:
            continue
        y_raw, v_raw = token.split("=", 1)
        year = int(y_raw.strip())
        if as_int:
            out[year] = int(float(v_raw.strip()))
        else:
            out[year] = float(v_raw.strip())
    return out


class Dashboard:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        root.title("CarbonTippingABM Dashboard")
        root.geometry("860x760")

        self.step_mode = tk.IntVar(value=5)
        self.data_dir = tk.StringVar(value="data")
        self.output_dir = tk.StringVar(value="output")
        self.start_year = tk.IntVar(value=2010)
        self.final_year = tk.IntVar(value=2025)
        self.calibration_start_year = tk.IntVar(value=2010)
        self.validation_start_year = tk.IntVar(value=2017)
        self.policy_start_year = tk.IntVar(value=2023)
        self.scenario = tk.StringVar(value="RUPTL (existing plan)")
        self.output_currency = tk.StringVar(value="USD")
        self.target_region_count = tk.IntVar(value=26)
        self.code_number = tk.IntVar(value=1)
        self.energy_price_probability = tk.DoubleVar(value=1.0)
        self.technology_price_probability = tk.DoubleVar(value=1.0)
        self.var_cost_probability = tk.DoubleVar(value=1.0)
        self.cf_probability = tk.DoubleVar(value=0.0)
        self.stochastic_enabled = tk.BooleanVar(value=False)
        self.stochastic_scale_percent = tk.DoubleVar(value=0.0)
        self.freeze_tech_to_base_year = tk.BooleanVar(value=True)
        self.tech_base_year = tk.IntVar(value=2016)
        self.tech_dataset = tk.StringVar(value="2016")
        self.technology_csv_name = tk.StringVar(value="")
        self.strict_tech_validation = tk.BooleanVar(value=True)
        self.enable_carbon_market = tk.BooleanVar(value=False)
        self.benchmark_tightening_rate = tk.DoubleVar(value=0.02)
        self.stringency_roadmap = tk.StringVar(value="2023=1.0,2025=0.95,2028=0.90")
        self.category_phase_start_year = tk.StringVar(
            value="1=2024,2=2023,3=2023,4=2023,5=2025,6=2025,7=2025,8=2028,9=2028"
        )
        self.policy_reform_start_year = tk.IntVar(value=2025)
        self.pre_reform_trade_activity_factor = tk.DoubleVar(value=0.15)
        self.auction_share = tk.DoubleVar(value=0.30)
        self.reserve_absorb_share = tk.DoubleVar(value=0.20)
        self.scarcity_trigger = tk.DoubleVar(value=1.05)
        self.bau_issuance_ceiling_share = tk.DoubleVar(value=1.0)
        self.price_floor = tk.DoubleVar(value=5.0)
        self.price_ceiling = tk.DoubleVar(value=80.0)
        self.expected_price_lambda = tk.DoubleVar(value=0.70)
        self.expected_price_rho = tk.DoubleVar(value=0.20)
        self.market_rng_seed = tk.IntVar(value=42)
        self.scope_gas_year = tk.IntVar(value=2025)
        self.scope_diesel_year = tk.IntVar(value=2028)
        self.demand_growth_multiplier = tk.DoubleVar(value=1.0)
        self.fuel_price_multiplier = tk.DoubleVar(value=1.0)
        self.renewable_return_multiplier = tk.DoubleVar(value=1.0)
        self.technology_learning_multiplier = tk.DoubleVar(value=1.0)
        self.benchmark_tightening_label = tk.StringVar(value="")
        self.summary_card = tk.StringVar(value="No run yet.")

        self._build()

    def _build(self) -> None:
        frm = ttk.Frame(self.root, padding=10)
        frm.pack(fill=tk.BOTH, expand=True)

        row = 0
        ttk.Label(frm, text="Data dir").grid(row=row, column=0, sticky="w")
        ttk.Entry(frm, textvariable=self.data_dir, width=30).grid(row=row, column=1, sticky="w")
        row += 1
        ttk.Label(frm, text="Output dir").grid(row=row, column=0, sticky="w")
        ttk.Entry(frm, textvariable=self.output_dir, width=30).grid(row=row, column=1, sticky="w")
        row += 1

        ttk.Label(frm, text="Scenario").grid(row=row, column=0, sticky="w")
        scenario_combo = ttk.Combobox(
            frm,
            textvariable=self.scenario,
            values=["RUPTL (existing plan)", "11% emission reduction", "14% emission reduction"],
            width=28,
            state="readonly",
        )
        scenario_combo.grid(row=row, column=1, sticky="w")
        row += 1
        ttk.Label(frm, text="Output currency").grid(row=row, column=0, sticky="w")
        ttk.Combobox(
            frm,
            textvariable=self.output_currency,
            values=["USD", "IDR"],
            width=10,
            state="readonly",
        ).grid(row=row, column=1, sticky="w")
        row += 1

        ttk.Label(frm, text="Start year").grid(row=row, column=0, sticky="w")
        ttk.Spinbox(frm, from_=2010, to=2050, textvariable=self.start_year, width=8).grid(row=row, column=1, sticky="w")
        row += 1
        ttk.Label(frm, text="Final year").grid(row=row, column=0, sticky="w")
        ttk.Spinbox(frm, from_=2010, to=2050, textvariable=self.final_year, width=8).grid(row=row, column=1, sticky="w")
        row += 1
        ttk.Label(frm, text="Target region count").grid(row=row, column=0, sticky="w")
        ttk.Spinbox(frm, from_=1, to=100, textvariable=self.target_region_count, width=8).grid(row=row, column=1, sticky="w")
        row += 1
        ttk.Label(frm, text="Calibration start year").grid(row=row, column=0, sticky="w")
        ttk.Spinbox(frm, from_=2010, to=2050, textvariable=self.calibration_start_year, width=8).grid(row=row, column=1, sticky="w")
        row += 1
        ttk.Label(frm, text="Validation start year").grid(row=row, column=0, sticky="w")
        ttk.Spinbox(frm, from_=2010, to=2050, textvariable=self.validation_start_year, width=8).grid(row=row, column=1, sticky="w")
        row += 1
        ttk.Label(frm, text="Policy start year").grid(row=row, column=0, sticky="w")
        ttk.Spinbox(frm, from_=2010, to=2050, textvariable=self.policy_start_year, width=8).grid(row=row, column=1, sticky="w")
        row += 1

        ttk.Label(frm, text="Step mode").grid(row=row, column=0, sticky="w")
        ttk.Radiobutton(frm, text="5%", variable=self.step_mode, value=5).grid(row=row, column=1, sticky="w")
        ttk.Radiobutton(frm, text="10%", variable=self.step_mode, value=10).grid(row=row, column=2, sticky="w")
        row += 1

        ttk.Label(frm, text="CodeNumber").grid(row=row, column=0, sticky="w")
        ttk.Scale(frm, from_=1, to=11, variable=self.code_number, orient=tk.HORIZONTAL).grid(
            row=row, column=1, columnspan=2, sticky="ew"
        )
        row += 1

        ttk.Label(frm, text="EnergyPrice-Probability").grid(row=row, column=0, sticky="w")
        ttk.Scale(frm, from_=0.5, to=1.5, variable=self.energy_price_probability, orient=tk.HORIZONTAL).grid(
            row=row, column=1, columnspan=2, sticky="ew"
        )
        row += 1

        ttk.Label(frm, text="TechnologyPrice-Probability").grid(row=row, column=0, sticky="w")
        ttk.Scale(frm, from_=0.5, to=1.5, variable=self.technology_price_probability, orient=tk.HORIZONTAL).grid(
            row=row, column=1, columnspan=2, sticky="ew"
        )
        row += 1

        ttk.Label(frm, text="VarCost-Probability").grid(row=row, column=0, sticky="w")
        ttk.Scale(frm, from_=0.5, to=1.5, variable=self.var_cost_probability, orient=tk.HORIZONTAL).grid(
            row=row, column=1, columnspan=2, sticky="ew"
        )
        row += 1

        ttk.Label(frm, text="CF-Probability (percentage points)").grid(row=row, column=0, sticky="w")
        ttk.Scale(frm, from_=-10, to=10, variable=self.cf_probability, orient=tk.HORIZONTAL).grid(
            row=row, column=1, columnspan=2, sticky="ew"
        )
        row += 1

        ttk.Checkbutton(frm, text="Enable stochastic noise", variable=self.stochastic_enabled).grid(
            row=row, column=0, columnspan=2, sticky="w"
        )
        row += 1
        ttk.Label(frm, text="Stochastic scale (%)").grid(row=row, column=0, sticky="w")
        ttk.Scale(frm, from_=0.0, to=30.0, variable=self.stochastic_scale_percent, orient=tk.HORIZONTAL).grid(
            row=row, column=1, columnspan=2, sticky="ew"
        )
        row += 1

        ttk.Checkbutton(frm, text="Freeze technology to base year", variable=self.freeze_tech_to_base_year).grid(
            row=row, column=0, columnspan=2, sticky="w"
        )
        row += 1

        ttk.Label(frm, text="Technology base year").grid(row=row, column=0, sticky="w")
        ttk.Spinbox(frm, from_=2000, to=2050, textvariable=self.tech_base_year, width=8).grid(row=row, column=1, sticky="w")
        row += 1

        ttk.Label(frm, text="Technology dataset").grid(row=row, column=0, sticky="w")
        ttk.Combobox(
            frm,
            textvariable=self.tech_dataset,
            values=["2016", "2020", "auto"],
            width=28,
            state="readonly",
        ).grid(row=row, column=1, sticky="w")
        row += 1

        ttk.Label(frm, text="Technology CSV override").grid(row=row, column=0, sticky="w")
        ttk.Entry(frm, textvariable=self.technology_csv_name, width=30).grid(row=row, column=1, sticky="w")
        row += 1

        ttk.Checkbutton(frm, text="Strict technology validation", variable=self.strict_tech_validation).grid(
            row=row, column=0, columnspan=2, sticky="w"
        )
        row += 1

        ttk.Checkbutton(frm, text="Enable carbon market", variable=self.enable_carbon_market).grid(
            row=row, column=0, columnspan=2, sticky="w"
        )
        row += 1
        ttk.Label(frm, text="Benchmark tightening rate (0-5%/yr)").grid(row=row, column=0, sticky="w")
        ttk.Scale(frm, from_=0.0, to=0.05, variable=self.benchmark_tightening_rate, orient=tk.HORIZONTAL).grid(
            row=row, column=1, columnspan=2, sticky="ew"
        )
        row += 1
        ttk.Label(frm, textvariable=self.benchmark_tightening_label).grid(row=row, column=1, columnspan=2, sticky="w")
        row += 1
        ttk.Label(frm, text="Stringency roadmap").grid(row=row, column=0, sticky="w")
        ttk.Entry(frm, textvariable=self.stringency_roadmap, width=40).grid(row=row, column=1, columnspan=2, sticky="ew")
        row += 1
        ttk.Label(frm, text="Category phase start").grid(row=row, column=0, sticky="w")
        ttk.Entry(frm, textvariable=self.category_phase_start_year, width=40).grid(row=row, column=1, columnspan=2, sticky="ew")
        row += 1
        ttk.Label(frm, text="Policy reform start year").grid(row=row, column=0, sticky="w")
        ttk.Spinbox(frm, from_=2010, to=2050, textvariable=self.policy_reform_start_year, width=8).grid(row=row, column=1, sticky="w")
        row += 1
        ttk.Label(frm, text="Pre-reform trade factor").grid(row=row, column=0, sticky="w")
        ttk.Scale(frm, from_=0.0, to=1.0, variable=self.pre_reform_trade_activity_factor, orient=tk.HORIZONTAL).grid(
            row=row, column=1, columnspan=2, sticky="ew"
        )
        row += 1
        ttk.Label(frm, text="Auction share").grid(row=row, column=0, sticky="w")
        ttk.Scale(frm, from_=0.0, to=1.0, variable=self.auction_share, orient=tk.HORIZONTAL).grid(
            row=row, column=1, columnspan=2, sticky="ew"
        )
        row += 1
        ttk.Label(frm, text="Reserve absorb share").grid(row=row, column=0, sticky="w")
        ttk.Scale(frm, from_=0.0, to=1.0, variable=self.reserve_absorb_share, orient=tk.HORIZONTAL).grid(
            row=row, column=1, columnspan=2, sticky="ew"
        )
        row += 1
        ttk.Label(frm, text="Scarcity trigger S_t").grid(row=row, column=0, sticky="w")
        ttk.Entry(frm, textvariable=self.scarcity_trigger, width=12).grid(row=row, column=1, sticky="w")
        row += 1
        ttk.Label(frm, text="BAU issuance ceiling share").grid(row=row, column=0, sticky="w")
        ttk.Scale(frm, from_=0.0, to=1.0, variable=self.bau_issuance_ceiling_share, orient=tk.HORIZONTAL).grid(
            row=row, column=1, columnspan=2, sticky="ew"
        )
        row += 1
        ttk.Label(frm, text="Price floor (USD/tCO2)").grid(row=row, column=0, sticky="w")
        ttk.Entry(frm, textvariable=self.price_floor, width=12).grid(row=row, column=1, sticky="w")
        row += 1
        ttk.Label(frm, text="Price ceiling (USD/tCO2)").grid(row=row, column=0, sticky="w")
        ttk.Entry(frm, textvariable=self.price_ceiling, width=12).grid(row=row, column=1, sticky="w")
        row += 1
        ttk.Label(frm, text="Expected price lambda").grid(row=row, column=0, sticky="w")
        ttk.Scale(frm, from_=0.0, to=1.0, variable=self.expected_price_lambda, orient=tk.HORIZONTAL).grid(
            row=row, column=1, columnspan=2, sticky="ew"
        )
        row += 1
        ttk.Label(frm, text="Expected price rho").grid(row=row, column=0, sticky="w")
        ttk.Entry(frm, textvariable=self.expected_price_rho, width=12).grid(row=row, column=1, sticky="w")
        row += 1
        ttk.Label(frm, text="Scope gas start year").grid(row=row, column=0, sticky="w")
        ttk.Spinbox(frm, from_=2010, to=2050, textvariable=self.scope_gas_year, width=8).grid(row=row, column=1, sticky="w")
        row += 1
        ttk.Label(frm, text="Scope diesel start year").grid(row=row, column=0, sticky="w")
        ttk.Spinbox(frm, from_=2010, to=2050, textvariable=self.scope_diesel_year, width=8).grid(row=row, column=1, sticky="w")
        row += 1
        ttk.Label(frm, text="Demand growth multiplier").grid(row=row, column=0, sticky="w")
        ttk.Scale(frm, from_=0.5, to=1.5, variable=self.demand_growth_multiplier, orient=tk.HORIZONTAL).grid(
            row=row, column=1, columnspan=2, sticky="ew"
        )
        row += 1
        ttk.Label(frm, text="Fuel price multiplier").grid(row=row, column=0, sticky="w")
        ttk.Scale(frm, from_=0.5, to=1.5, variable=self.fuel_price_multiplier, orient=tk.HORIZONTAL).grid(
            row=row, column=1, columnspan=2, sticky="ew"
        )
        row += 1
        ttk.Label(frm, text="Renewable return multiplier").grid(row=row, column=0, sticky="w")
        ttk.Scale(frm, from_=0.5, to=1.5, variable=self.renewable_return_multiplier, orient=tk.HORIZONTAL).grid(
            row=row, column=1, columnspan=2, sticky="ew"
        )
        row += 1
        ttk.Label(frm, text="Tech learning multiplier").grid(row=row, column=0, sticky="w")
        ttk.Scale(frm, from_=0.5, to=1.5, variable=self.technology_learning_multiplier, orient=tk.HORIZONTAL).grid(
            row=row, column=1, columnspan=2, sticky="ew"
        )
        row += 1
        ttk.Label(frm, text="Market RNG seed").grid(row=row, column=0, sticky="w")
        ttk.Spinbox(frm, from_=0, to=999999, textvariable=self.market_rng_seed, width=10).grid(row=row, column=1, sticky="w")
        row += 1

        ttk.Label(frm, text="Run config preview").grid(row=row, column=0, sticky="w")
        row += 1
        self.preview = tk.Text(frm, height=12, width=90)
        self.preview.grid(row=row, column=0, columnspan=3, sticky="nsew")
        row += 1

        summary_box = ttk.LabelFrame(frm, text="Scenario Summary Card")
        summary_box.grid(row=row, column=0, columnspan=3, sticky="ew", pady=(8, 4))
        ttk.Label(summary_box, textvariable=self.summary_card, wraplength=820, justify=tk.LEFT).pack(anchor="w", padx=8, pady=6)
        row += 1

        btns = ttk.Frame(frm)
        btns.grid(row=row, column=0, columnspan=3, sticky="w", pady=12)
        ttk.Button(btns, text="Refresh Config", command=self.refresh_preview).pack(side=tk.LEFT)
        ttk.Button(btns, text="Run Full Horizon", command=self.run_model).pack(side=tk.LEFT, padx=8)

        for c in range(3):
            frm.columnconfigure(c, weight=1)
        frm.rowconfigure(row - 1, weight=1)
        self.benchmark_tightening_rate.trace_add("write", self._on_benchmark_tightening_trace)
        self._sync_labels()
        self.refresh_preview()

    def _on_benchmark_tightening_trace(self, *_args: object) -> None:
        self._sync_labels()

    def _sync_labels(self) -> None:
        q = _quantize(self.benchmark_tightening_rate.get(), 0.002)
        self.benchmark_tightening_label.set(f"Current: {q*100:.1f}% per year (step 0.2%)")

    @staticmethod
    def _renewable_share_nat(row: dict[str, Any]) -> float:
        renewable = (
            float(row.get("Wind PP's production (GWh)", 0.0) or 0.0)
            + float(row.get("Solar PP' production (GWh)", 0.0) or 0.0)
            + float(row.get("Hydro PP's production (GWh)", 0.0) or 0.0)
            + float(row.get("Geo PP's production (GWh)", 0.0) or 0.0)
            + float(row.get("MHP's production (GWh)", 0.0) or 0.0)
            + float(row.get("Biomass PP's production (GWh)", 0.0) or 0.0)
            + float(row.get("WTE's production (GWh)", 0.0) or 0.0)
        )
        total = float(row.get("Electricity production (GWh)", 0.0) or 0.0)
        return (renewable / total) if total > 0 else 0.0

    def _build_config_dict(self) -> dict[str, Any]:
        step = 0.05 if self.step_mode.get() == 5 else 0.10
        cf_step = 5.0 if self.step_mode.get() == 5 else 10.0
        policy_start_year = int(self.policy_start_year.get())
        scope_schedule = {
            policy_start_year: ["coal"],
            int(self.scope_gas_year.get()): ["coal", "gas"],
            int(self.scope_diesel_year.get()): ["coal", "gas", "diesel"],
        }
        return {
            "data_dir": Path(self.data_dir.get()),
            "start_year": self.start_year.get(),
            "final_year": self.final_year.get(),
            "calibration_start_year": self.calibration_start_year.get(),
            "validation_start_year": self.validation_start_year.get(),
            "policy_start_year": policy_start_year,
            "scenario": self.scenario.get(),
            "output_currency": self.output_currency.get(),
            "target_region_count": self.target_region_count.get(),
            "code_number": int(_quantize(self.code_number.get(), 1.0)),
            "energy_price_probability": _quantize(self.energy_price_probability.get(), step),
            "technology_price_probability": _quantize(self.technology_price_probability.get(), step),
            "var_cost_probability": _quantize(self.var_cost_probability.get(), step),
            "cf_probability": _quantize(self.cf_probability.get(), cf_step),
            "sensitivity_step_percent": float(self.step_mode.get()),
            "stochastic_enabled": self.stochastic_enabled.get(),
            "stochastic_scale_percent": self.stochastic_scale_percent.get(),
            "freeze_tech_to_base_year": self.freeze_tech_to_base_year.get(),
            "tech_base_year": self.tech_base_year.get(),
            "tech_dataset": self.tech_dataset.get(),
            "technology_csv_name": (self.technology_csv_name.get().strip() or None),
            "strict_tech_validation": self.strict_tech_validation.get(),
            "enable_carbon_market": self.enable_carbon_market.get(),
            "carbon_scope_schedule": dict(sorted(scope_schedule.items(), key=lambda kv: kv[0])),
            "benchmark_tightening_rate": _quantize(self.benchmark_tightening_rate.get(), 0.002),
            "stringency_roadmap": _parse_year_value_map(self.stringency_roadmap.get(), as_int=False),
            "category_phase_start_year": _parse_year_value_map(self.category_phase_start_year.get(), as_int=True),
            "policy_reform_start_year": self.policy_reform_start_year.get(),
            "pre_reform_trade_activity_factor": self.pre_reform_trade_activity_factor.get(),
            "auction_share": self.auction_share.get(),
            "reserve_absorb_share": self.reserve_absorb_share.get(),
            "scarcity_trigger": self.scarcity_trigger.get(),
            "bau_issuance_ceiling_share": self.bau_issuance_ceiling_share.get(),
            "price_floor": self.price_floor.get(),
            "price_ceiling": self.price_ceiling.get(),
            "expected_price_lambda": self.expected_price_lambda.get(),
            "expected_price_rho": self.expected_price_rho.get(),
            "market_rng_seed": int(self.market_rng_seed.get()),
            "demand_growth_multiplier": self.demand_growth_multiplier.get(),
            "fuel_price_multiplier": self.fuel_price_multiplier.get(),
            "renewable_return_multiplier": self.renewable_return_multiplier.get(),
            "technology_learning_multiplier": self.technology_learning_multiplier.get(),
            "enable_legacy_emission_constraint": False,
        }

    def refresh_preview(self) -> None:
        cfg = self._build_config_dict()
        cfg_print = {k: (str(v) if isinstance(v, Path) else v) for k, v in cfg.items()}
        cfg_print["sensitivity_parameters"] = [
            "energy_price_probability",
            "technology_price_probability",
            "var_cost_probability",
            "cf_probability",
            "code_number",
            "sensitivity_step_percent",
        ]
        self.preview.delete("1.0", tk.END)
        self.preview.insert("1.0", str(cfg_print))

    def run_model(self) -> None:
        config_kwargs = self._build_config_dict()
        config = ModelConfig(**config_kwargs)
        model = CarbonTippingABMModel(config)
        while model.year <= model.final_year:
            model.step()

        baseline_kwargs = dict(config_kwargs)
        baseline_kwargs["enable_carbon_market"] = True
        baseline_kwargs["benchmark_tightening_rate"] = 0.0
        baseline_kwargs["auction_share"] = 0.0
        baseline_kwargs["reserve_absorb_share"] = 0.0
        baseline_kwargs["pre_reform_trade_activity_factor"] = 0.0
        baseline = CarbonTippingABMModel(ModelConfig(**baseline_kwargs))
        while baseline.year <= baseline.final_year:
            baseline.step()

        out = Path(self.output_dir.get())
        model.export_csv(out)
        sel = model.national_output_rows[-1] if model.national_output_rows else {}
        base = baseline.national_output_rows[-1] if baseline.national_output_rows else {}
        sel_re = self._renewable_share_nat(sel)
        base_re = self._renewable_share_nat(base)
        sel_em = float(sel.get("Emissions from power plant operations (kg CO2e)", 0.0) or 0.0) / 1_000_000_000.0
        base_em = float(base.get("Emissions from power plant operations (kg CO2e)", 0.0) or 0.0) / 1_000_000_000.0
        sel_price = float(sel.get("Carbon market price (USD/tCO2)", 0.0) or 0.0)
        base_price = float(base.get("Carbon market price (USD/tCO2)", 0.0) or 0.0)
        self.summary_card.set(
            "Baseline (no PSAM + weak benchmark) vs Selected: "
            f"RE share {base_re*100:.1f}% -> {sel_re*100:.1f}% (Δ {((sel_re-base_re)*100):+.1f} pp), "
            f"Ops emissions {base_em:.2f} -> {sel_em:.2f} GtCO2e (Δ {(sel_em-base_em):+.2f}), "
            f"Carbon price {base_price:.2f} -> {sel_price:.2f} USD/tCO2."
        )
        messagebox.showinfo("Run complete", f"Finished through {model.final_year}\nOutputs: {out}")


def main() -> None:
    root = tk.Tk()
    Dashboard(root)
    root.mainloop()


if __name__ == "__main__":
    main()
