"""Run matched single-case trajectories and export dashboard-bottom style figures/tables.

This script executes one dedicated single run per policy case using:
- the same central-uncertainty settings (1.0 multipliers)
- the same matched seed across all four case folders
- case-specific toggles taken from each case's parameter documentation CSV

Outputs are written into an existing Chapter 4 pack folder.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import fields
from pathlib import Path
from typing import Any
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from carbontipping_abm.model import CarbonTippingABMModel, ModelConfig


CASE_FOLDERS = {
    "no_psam_weak_benchmark": "no_psam_weak_benchmark_bench0.000_auc0.10_phi0.30_rho0.021_mmin7_cap1.00_credit1_hys1_ets0_steady1_s001",
    "strong_benchmark_only": "strong_benchmark_only_bench0.018_auc0.10_phi0.30_rho0.021_mmin7_cap1.00_credit1_hys1_steady1_s001",
    "psam_only": "psam_only_bench0.000_auc0.10_phi0.30_rho0.021_mmin7_cap1.00_credit1_hys1_steady1_s001",
    "strong_benchmark_psam": "strong_benchmark_psam_bench0.018_auc0.10_phi0.30_rho0.021_mmin7_cap1.00_credit1_hys1_steady1_s001",
}

CASE_ORDER = [
    "no_psam_weak_benchmark",
    "strong_benchmark_only",
    "psam_only",
    "strong_benchmark_psam",
]

CASE_LABELS = {
    "no_psam_weak_benchmark": "ETS-off null",
    "strong_benchmark_only": "Strong benchmark only",
    "psam_only": "PSAM only",
    "strong_benchmark_psam": "Strong benchmark + PSAM",
}

# Colorblind-friendly palette + distinct line styles/markers
CASE_STYLES = {
    "no_psam_weak_benchmark": {"color": "#000000", "linestyle": "-", "marker": "o"},
    "strong_benchmark_only": {"color": "#0072B2", "linestyle": "--", "marker": "s"},
    "psam_only": {"color": "#D55E00", "linestyle": "-.", "marker": "^"},
    "strong_benchmark_psam": {"color": "#009E73", "linestyle": ":", "marker": "D"},
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run single-run bottom trajectories for Chapter 4.2 support.")
    parser.add_argument("--source-root", type=Path, default=Path("output/tipping-study"))
    parser.add_argument("--pack-dir", type=Path, default=Path("output/chapter4/ch4_pack_20260405_143841"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Matched seed to use for all 4 policy cases. If omitted, auto-pick min common central seed.",
    )
    parser.add_argument("--start-year", type=int, default=2022)
    parser.add_argument("--final-year", type=int, default=2060)
    return parser.parse_args()


def _central_mask(df: pd.DataFrame) -> pd.Series:
    return (
        pd.to_numeric(df["demand_growth_level"], errors="coerce").fillna(np.nan) == 1.0
    ) & (
        pd.to_numeric(df["fuel_price_level"], errors="coerce").fillna(np.nan) == 1.0
    ) & (
        pd.to_numeric(df["renewable_return_level"], errors="coerce").fillna(np.nan) == 1.0
    ) & (
        pd.to_numeric(df["learning_multiplier"], errors="coerce").fillna(np.nan) == 1.0
    )


def _read_case_summary(source_root: Path, case_name: str) -> pd.DataFrame:
    folder = source_root / CASE_FOLDERS[case_name]
    path = folder / "tipping_run_summary.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing tipping summary: {path}")
    return pd.read_csv(path)


def _read_case_params(source_root: Path, case_name: str) -> pd.Series:
    folder = source_root / CASE_FOLDERS[case_name]
    path = folder / "tipping_parameter_documentation_wide.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing parameter documentation: {path}")
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Parameter documentation empty: {path}")
    return df.iloc[0]


def _pick_common_seed(case_summaries: dict[str, pd.DataFrame]) -> int:
    sets: list[set[int]] = []
    for case_name in CASE_ORDER:
        df = case_summaries[case_name]
        central = df[_central_mask(df)].copy()
        if central.empty:
            raise ValueError(f"No central rows found in {case_name}.")
        seeds = set(pd.to_numeric(central["seed"], errors="coerce").dropna().astype(int).tolist())
        sets.append(seeds)
    common = set.intersection(*sets)
    if not common:
        raise ValueError("No common seed across all four policy cases for central uncertainty rows.")
    return min(common)


def _parse_cell_value(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, float) and np.isnan(value):
        return None
    if isinstance(value, (bool, int, float, dict, list)):
        return value
    text = str(value).strip()
    if text == "":
        return None
    if text.lower() in {"true", "false"}:
        return text.lower() == "true"
    if text[0] in {"{", "["}:
        try:
            return json.loads(text)
        except Exception:
            return text
    try:
        if "." in text or "e" in text.lower():
            return float(text)
        return int(text)
    except Exception:
        return text


def _build_model_config_from_param_doc(
    param_row: pd.Series,
    *,
    data_dir: Path,
    seed: int,
    start_year: int,
    final_year: int,
    demand_mult: float,
    fuel_mult: float,
    return_mult: float,
    learning_mult: float,
) -> ModelConfig:
    cfg = ModelConfig(data_dir=data_dir)
    field_names = {f.name for f in fields(ModelConfig)}
    force_str_fields = {
        "tech_dataset",
        "technology_csv_name",
        "scenario",
        "output_currency",
        "top_mode",
        "retirement_min_age_mode",
        "machine_outage_seed_override_csv",
        "availability_schedule_csv",
    }

    for col, raw in param_row.items():
        if not str(col).startswith("model_config__"):
            continue
        name = str(col).split("model_config__", 1)[1]
        if name not in field_names or name == "data_dir":
            continue
        parsed = _parse_cell_value(raw)
        if parsed is None:
            continue
        if name in force_str_fields and parsed is not None:
            parsed = str(parsed)
        try:
            setattr(cfg, name, parsed)
        except Exception:
            # Keep robust against stale/new metadata columns.
            continue

    def _normalize_int_key_map(value: Any) -> Any:
        if not isinstance(value, dict):
            return value
        out: dict[Any, Any] = {}
        for k, v in value.items():
            try:
                key = int(k)
            except Exception:
                key = k
            out[key] = v
        return out

    cfg.stringency_roadmap = _normalize_int_key_map(cfg.stringency_roadmap)
    cfg.carbon_phase_schedule = _normalize_int_key_map(cfg.carbon_phase_schedule)
    cfg.category_phase_start_year = _normalize_int_key_map(cfg.category_phase_start_year)
    cfg.carbon_scope_schedule = _normalize_int_key_map(cfg.carbon_scope_schedule)

    cfg.data_dir = data_dir
    cfg.start_year = int(start_year)
    cfg.final_year = int(final_year)
    cfg.rng_seed = int(seed)
    cfg.market_rng_seed = int(seed)
    cfg.demand_growth_multiplier = float(demand_mult)
    cfg.fuel_price_multiplier = float(fuel_mult)
    cfg.renewable_return_multiplier = float(return_mult)
    cfg.technology_learning_multiplier = float(learning_mult)
    return cfg


def _run_case(case_name: str, cfg: ModelConfig) -> tuple[pd.DataFrame, dict[str, Any]]:
    model = CarbonTippingABMModel(cfg)
    while model.year <= model.final_year:
        model.step()

    compact = pd.DataFrame(model.compact_summary_rows).copy()
    if compact.empty:
        raise RuntimeError(f"No compact summary rows produced for case {case_name}.")
    compact["year"] = pd.to_numeric(compact["year"], errors="coerce").astype("Int64")
    compact = compact.dropna(subset=["year"]).copy()
    compact["year"] = compact["year"].astype(int)

    # Metric derivations aligned with dashboard-bottom concepts.
    total_prod_gwh = pd.to_numeric(compact.get("total_production_gwh", 0.0), errors="coerce").fillna(0.0)
    ops_em_kg = pd.to_numeric(compact.get("ops_emission_kg", 0.0), errors="coerce").fillna(0.0)
    compact["renewable_share"] = pd.to_numeric(
        compact.get("renewable_share_of_generation", 0.0), errors="coerce"
    ).fillna(0.0)
    compact["carbon_price_usd_tco2"] = pd.to_numeric(
        compact.get("carbon_price_usd_tco2", 0.0), errors="coerce"
    ).fillna(0.0)
    compact["emission_intensity_tco2_mwh"] = np.where(
        total_prod_gwh > 0.0,
        ops_em_kg / (total_prod_gwh * 1_000_000.0),
        np.nan,
    )
    compact["operational_emissions_mtco2"] = ops_em_kg / 1_000_000_000.0
    compact["policy_case"] = case_name
    compact["policy_label"] = CASE_LABELS.get(case_name, case_name)

    out_cols = [
        "year",
        "policy_case",
        "policy_label",
        "renewable_share",
        "carbon_price_usd_tco2",
        "emission_intensity_tco2_mwh",
        "operational_emissions_mtco2",
        "total_production_gwh",
        "ops_emission_kg",
    ]
    yearly = compact[out_cols].sort_values("year").reset_index(drop=True)
    meta = {
        "final_year_re_share": float(yearly["renewable_share"].iloc[-1]),
        "final_year_carbon_price": float(yearly["carbon_price_usd_tco2"].iloc[-1]),
        "final_year_emission_intensity": float(yearly["emission_intensity_tco2_mwh"].iloc[-1]),
        "final_year_ops_emissions_mtco2": float(yearly["operational_emissions_mtco2"].iloc[-1]),
    }
    return yearly, meta


def _plot_panel(yearly_df: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), sharex=True)
    axes = axes.flatten()

    metric_specs = [
        ("renewable_share", "Renewable Share Trajectory", "Renewable share of generation"),
        ("carbon_price_usd_tco2", "Carbon Price Trajectory", "Carbon price (USD/tCO2)"),
        ("emission_intensity_tco2_mwh", "National Emission Intensity", "Emission intensity (tCO2/MWh)"),
        ("operational_emissions_mtco2", "Operational Emissions", "Operational emissions (MtCO2)"),
    ]

    for ax, (metric, title, ylabel) in zip(axes, metric_specs):
        for case_name in CASE_ORDER:
            case_df = yearly_df[yearly_df["policy_case"] == case_name].copy()
            if case_df.empty:
                continue
            st = CASE_STYLES[case_name]
            ax.plot(
                case_df["year"].to_numpy(dtype=int),
                case_df[metric].to_numpy(dtype=float),
                label=CASE_LABELS.get(case_name, case_name),
                color=st["color"],
                linestyle=st["linestyle"],
                marker=st["marker"],
                linewidth=1.9,
                markersize=4.0,
                markevery=max(1, len(case_df) // 10),
            )
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, loc="best")

    axes[2].set_xlabel("Year")
    axes[3].set_xlabel("Year")
    fig.suptitle("Dashboard Bottom Trajectories (Matched central single runs, all policy cases)", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=230, bbox_inches="tight")
    plt.close(fig)


def _plot_re_only(yearly_df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 5.5))
    for case_name in CASE_ORDER:
        case_df = yearly_df[yearly_df["policy_case"] == case_name].copy()
        if case_df.empty:
            continue
        st = CASE_STYLES[case_name]
        ax.plot(
            case_df["year"].to_numpy(dtype=int),
            case_df["renewable_share"].to_numpy(dtype=float),
            label=CASE_LABELS.get(case_name, case_name),
            color=st["color"],
            linestyle=st["linestyle"],
            marker=st["marker"],
            linewidth=2.2,
            markersize=4.2,
            markevery=max(1, len(case_df) // 10),
        )
    ax.set_title("Renewable Share Trajectory (All cases, style-safe for color-blind readers)")
    ax.set_xlabel("Year")
    ax.set_ylabel("Renewable share of generation")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9, loc="best")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=230, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = _parse_args()

    # Load all summaries once and pick a shared central row seed.
    case_summaries = {case: _read_case_summary(args.source_root, case) for case in CASE_ORDER}
    seed = int(args.seed) if args.seed is not None else _pick_common_seed(case_summaries)

    all_yearly: list[pd.DataFrame] = []
    case_settings_rows: list[dict[str, Any]] = []

    for case_name in CASE_ORDER:
        summary_df = case_summaries[case_name]
        central_rows = summary_df[_central_mask(summary_df)].copy()
        selected = central_rows[pd.to_numeric(central_rows["seed"], errors="coerce").fillna(-1).astype(int) == seed]
        if selected.empty:
            raise ValueError(f"Seed {seed} not found in central rows for case {case_name}.")
        selected_row = selected.iloc[0]
        param_row = _read_case_params(args.source_root, case_name)

        cfg = _build_model_config_from_param_doc(
            param_row,
            data_dir=args.data_dir,
            seed=seed,
            start_year=args.start_year,
            final_year=args.final_year,
            demand_mult=float(selected_row.get("demand_growth_level", 1.0)),
            fuel_mult=float(selected_row.get("fuel_price_level", 1.0)),
            return_mult=float(selected_row.get("renewable_return_level", 1.0)),
            learning_mult=float(selected_row.get("learning_multiplier", 1.0)),
        )

        yearly, meta = _run_case(case_name, cfg)
        all_yearly.append(yearly)

        case_settings_rows.append(
            {
                "policy_case": case_name,
                "policy_label": CASE_LABELS.get(case_name, case_name),
                "series_folder": CASE_FOLDERS[case_name],
                "seed": seed,
                "sample_id": int(selected_row.get("sample_id", 0)),
                "tipping_year_from_summary": int(pd.to_numeric(selected_row.get("tipping_year", 0), errors="coerce")),
                "demand_growth_level": float(selected_row.get("demand_growth_level", np.nan)),
                "fuel_price_level": float(selected_row.get("fuel_price_level", np.nan)),
                "renewable_return_level": float(selected_row.get("renewable_return_level", np.nan)),
                "learning_multiplier": float(selected_row.get("learning_multiplier", np.nan)),
                "learning_level_label": str(selected_row.get("learning_level_label", "")),
                "enable_carbon_market": bool(cfg.enable_carbon_market),
                "benchmark_tightening_rate": float(cfg.benchmark_tightening_rate),
                "auction_share": float(cfg.auction_share),
                "reserve_absorb_share": float(cfg.reserve_absorb_share),
                "psam_intake_rate_phi": float(cfg.psam_intake_rate_phi),
                "psam_min_adjustment_share_rho": float(cfg.psam_min_adjustment_share_rho),
                "psam_min_adjustment_mtco2": float(cfg.psam_min_adjustment_mtco2),
                "bau_issuance_ceiling_share": float(cfg.bau_issuance_ceiling_share),
                "enable_hysteresis_ets_pause": bool(cfg.enable_hysteresis_ets_pause),
                "steady_rise_package_enabled": bool(cfg.steady_rise_package_enabled),
                **meta,
            }
        )

    yearly_df = pd.concat(all_yearly, ignore_index=True)
    settings_df = pd.DataFrame(case_settings_rows)

    fig_dir = args.pack_dir / "figures"
    tab_dir = args.pack_dir / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    # Tables
    yearly_path = tab_dir / "tab_4_2_dashboard_single_run_yearly.csv"
    yearly_df.to_csv(yearly_path, index=False)

    settings_path = tab_dir / "tab_4_2_dashboard_single_run_case_settings.csv"
    settings_df.to_csv(settings_path, index=False)

    pivot = yearly_df.pivot_table(
        index="year",
        columns="policy_case",
        values=[
            "renewable_share",
            "carbon_price_usd_tco2",
            "emission_intensity_tco2_mwh",
            "operational_emissions_mtco2",
        ],
        aggfunc="first",
    )
    pivot.columns = [f"{metric}__{case}" for metric, case in pivot.columns]
    wide_path = tab_dir / "tab_4_2_dashboard_single_run_yearly_wide.csv"
    pivot.reset_index().to_csv(wide_path, index=False)

    # Figures
    panel_path = fig_dir / "fig_4_2_supplement_dashboard_bottom_trajectories_all_cases.png"
    _plot_panel(yearly_df, panel_path)
    re_only_path = fig_dir / "fig_4_2_supplement_dashboard_re_trajectory_all_cases.png"
    _plot_re_only(yearly_df, re_only_path)

    print(f"[ok] seed={seed}")
    print(f"[ok] figure_panel={panel_path}")
    print(f"[ok] figure_re_only={re_only_path}")
    print(f"[ok] table_yearly={yearly_path}")
    print(f"[ok] table_settings={settings_path}")
    print(f"[ok] table_wide={wide_path}")


if __name__ == "__main__":
    main()
