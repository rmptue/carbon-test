"""Batch experiment harness for tipping-point research outputs."""

from __future__ import annotations

import gc
import json
import os
from datetime import datetime
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Callable, Literal, Sequence, TYPE_CHECKING, cast

import matplotlib

# Tipping studies and sensitivity campaigns run in background Python
# subprocesses launched from the Tk dashboard. Force a non-GUI backend here so
# Matplotlib never creates Tk objects in those worker processes; otherwise
# Windows can fail at shutdown with "main thread is not in main loop".
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt  # pyright: ignore[reportMissingModuleSource]
import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from .model import CarbonTippingABMModel, ModelConfig
else:
    ModelConfig = Any
    CarbonTippingABMModel = Any

_TIPPING_START_YEAR = 2022
_TIPPING_FINAL_YEAR = 2060
# Case ID is kept for backward compatibility; in thesis use this as ETS-off null
# only when ETS is explicitly OFF (`enable_carbon_market=False`).
_EOI_CONTROL_CASE = "no_psam_weak_benchmark"
_EOI_CALIBRATION_QUANTILE = 0.95
_EOI_TAU_GATE = 0.0
_UNCERTAINTY_LEVELS = [0.75, 1.00, 1.25]
_LEARNING_LEVELS = [1.25, 1.00, 0.75]  # slow, central, fast
_LEARNING_NAMES = ["slow", "central", "fast"]
_POLICY_CASE_ORDER = [
    "no_psam_weak_benchmark",
    "strong_benchmark_only",
    "psam_only",
    "strong_benchmark_psam",
]
_POLICY_CASE_LABELS: dict[str, str] = {
    "no_psam_weak_benchmark": "ETS-off null",
    "strong_benchmark_only": "Strong benchmark only",
    "psam_only": "PSAM only",
    "strong_benchmark_psam": "Strong benchmark + PSAM",
}
_POLICY_CASE_COLORS: dict[str, str] = {
    "no_psam_weak_benchmark": "#607D8B",
    "strong_benchmark_only": "#1E88E5",
    "psam_only": "#8E24AA",
    "strong_benchmark_psam": "#2E7D32",
}
# Marker-first styling for accessibility in dense scatter plots.
_POLICY_CASE_MARKERS: dict[str, str] = {
    "no_psam_weak_benchmark": "o",  # filled dot
    "strong_benchmark_only": "x",   # little x
    "psam_only": "s",               # hollow square
    "strong_benchmark_psam": "^",   # filled triangle
}
_FINAL_INDEX_WEIGHTS: dict[str, float] = {
    "price": 0.20,
    "eoi": 0.25,
    "renewable": 0.25,
    "pressure": 0.15,
    "saving": 0.15,
}
_SENSITIVITY_COMPACT5_LEVELS: dict[str, list[float]] = {
    # Strong-benchmark cases are floored at 2% in the policy switchboard, so
    # the sensitivity grid starts at the active thesis design and explores
    # stronger tightening rather than plotting impossible 0-1% "strong" runs.
    "benchmark_tightening_rate": [0.02, 0.03, 0.04, 0.05, 0.07],
    "auction_share": [0.00, 0.10, 0.20, 0.30],
    "psam_intake_rate_phi": [0.15, 0.20, 0.25, 0.30, 0.35],
    "psam_min_adjustment_share_rho": [0.008, 0.015, 0.021, 0.028, 0.035],
    "psam_min_adjustment_mtco2": [3.0, 7.0, 10.0, 14.0, 18.0],
    "bau_issuance_ceiling_share": [0.70, 0.80, 0.90, 0.95, 1.00],
}
_SENSITIVITY_FACTOR_LABELS: dict[str, str] = {
    "benchmark_tightening_rate": "Benchmark tightening",
    "auction_share": "Auction share",
    "psam_intake_rate_phi": "PSAM phi",
    "psam_min_adjustment_share_rho": "PSAM rho",
    "psam_min_adjustment_mtco2": "PSAM m_min",
    "bau_issuance_ceiling_share": "Allowance cap share",
}
_SENSITIVITY_FACTORS_REQUIRING_PSAM: set[str] = {
    "psam_intake_rate_phi",
    "psam_min_adjustment_share_rho",
    "psam_min_adjustment_mtco2",
    "bau_issuance_ceiling_share",
}
_SENSITIVITY_FACTORS_REQUIRING_STRONG_BENCHMARK: set[str] = {
    "benchmark_tightening_rate",
    "auction_share",
}
_SENSITIVITY_FIXED_AUCTION_SHARE = 0.10
_SENSITIVITY_FIXED_RESERVE_ABSORB_SHARE = _SENSITIVITY_FIXED_AUCTION_SHARE * 0.60
_SENSITIVITY_SUMMARY_OUTCOMES = [
    "tipping_year",
    "re_gradient_pre_tipping_5y",
    "mean_carbon_price_usd_tco2_policy",
    "peak_carbon_price_usd_tco2",
    "max_carbon_price_usd_tco2_policy",
    "carbon_price_at_tipping_year_usd_tco2",
    "carbon_price_at_tipping_year_available_flag",
    "carbon_price_slope_usd_tco2_per_year",
    "price_trajectory_auc_policy",
    "mean_ops_emission_kg_policy",
    "mean_ops_emission_intensity_tco2_mwh_policy",
    "max_ops_emission_intensity_tco2_mwh_policy",
    "emission_intensity_slope_tco2_mwh_per_year",
    "emission_intensity_auc_policy",
    "mean_generation_cost_usd_mwh_policy",
    "generation_cost_auc_policy",
    "mean_bsr_demand_to_supply_policy",
    "effective_compliance_burden_usd_mwh",
    "mean_compliance_cost_saving_share",
    "mean_compliance_cost_saving_usd",
    "success_raw_tipping",
    "reliability_pass",
    "success",
    "mean_final_tipping_monitor_index",
]
_TARGETED_INTERACTION_DESIGNS: dict[str, dict[str, Any]] = {
    "benchmark_phi": {
        "label": "Benchmark tightening x PSAM phi",
        "selected_case": "strong_benchmark_psam",
        "factor_a": "benchmark_tightening_rate",
        "factor_b": "psam_intake_rate_phi",
        "factor_a_label": "Benchmark tightening",
        "factor_b_label": "PSAM phi",
        "fixed_values": {
            "psam_min_adjustment_share_rho": 0.021,
            "psam_min_adjustment_mtco2": 7.3,
            "bau_issuance_ceiling_share": 1.00,
        },
        "combos": [
            {"combo_id": "LL", "combo_label": "low benchmark / low phi", "benchmark_tightening_rate": 0.02, "psam_intake_rate_phi": 0.20},
            {"combo_id": "LH", "combo_label": "low benchmark / high phi", "benchmark_tightening_rate": 0.02, "psam_intake_rate_phi": 0.35},
            {"combo_id": "HL", "combo_label": "high benchmark / low phi", "benchmark_tightening_rate": 0.05, "psam_intake_rate_phi": 0.20},
            {"combo_id": "HH", "combo_label": "high benchmark / high phi", "benchmark_tightening_rate": 0.05, "psam_intake_rate_phi": 0.35},
            {"combo_id": "C", "combo_label": "center benchmark / center phi", "benchmark_tightening_rate": 0.03, "psam_intake_rate_phi": 0.30},
        ],
    },
    "phi_rho": {
        "label": "PSAM phi x PSAM rho",
        "selected_case": "strong_benchmark_psam",
        "factor_a": "psam_intake_rate_phi",
        "factor_b": "psam_min_adjustment_share_rho",
        "factor_a_label": "PSAM phi",
        "factor_b_label": "PSAM rho",
        "fixed_values": {
            "benchmark_tightening_rate": 0.02,
            "psam_min_adjustment_mtco2": 7.3,
            "bau_issuance_ceiling_share": 1.00,
        },
        "combos": [
            {"combo_id": "LL", "combo_label": "low phi / low rho", "psam_intake_rate_phi": 0.20, "psam_min_adjustment_share_rho": 0.015},
            {"combo_id": "LH", "combo_label": "low phi / high rho", "psam_intake_rate_phi": 0.20, "psam_min_adjustment_share_rho": 0.035},
            {"combo_id": "HL", "combo_label": "high phi / low rho", "psam_intake_rate_phi": 0.35, "psam_min_adjustment_share_rho": 0.015},
            {"combo_id": "HH", "combo_label": "high phi / high rho", "psam_intake_rate_phi": 0.35, "psam_min_adjustment_share_rho": 0.035},
            {"combo_id": "C", "combo_label": "center phi / center rho", "psam_intake_rate_phi": 0.30, "psam_min_adjustment_share_rho": 0.021},
        ],
    },
}

_INTERACTION_FIGURE_OUTCOMES: tuple[tuple[str, str], ...] = (
    ("tipping_year", "Tipping year"),
    ("mean_carbon_price_usd_tco2_policy", "Mean carbon price"),
    ("carbon_price_at_tipping_year_usd_tco2", "Price at tipping"),
    ("mean_ops_emission_intensity_tco2_mwh_policy", "Mean emission intensity"),
    ("mean_bsr_demand_to_supply_policy", "BSR"),
    ("effective_compliance_burden_usd_mwh", "Compliance burden"),
    ("mean_compliance_cost_saving_share", "Compliance saving share"),
    ("mean_final_tipping_monitor_index", "Final monitor index"),
)


def _case_has_psam(policy_case: str) -> bool:
    return str(policy_case) in {"psam_only", "strong_benchmark_psam"}


def _case_has_strong_benchmark(policy_case: str) -> bool:
    return str(policy_case) in {"strong_benchmark_only", "strong_benchmark_psam"}


def _to_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _to_int(value: Any, default: int = 0) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _df_series(df: pd.DataFrame, column: str, *, dtype: str = "float64") -> pd.Series:
    """Return a typed Series fallback instead of DataFrame.get(None)."""
    if column in df.columns:
        return df[column]
    return pd.Series(dtype=dtype)


def _numeric_series(df: pd.DataFrame, column: str) -> pd.Series:
    """Coerce a DataFrame column to numeric with a typed empty fallback."""
    return pd.to_numeric(_df_series(df, column), errors="coerce")


def _slugify_name(text: str, *, fallback: str = "run") -> str:
    cleaned = "".join(ch if ch.isalnum() else "_" for ch in str(text).strip().lower())
    cleaned = "_".join(part for part in cleaned.split("_") if part)
    if not cleaned:
        return fallback
    return cleaned[:100]


def _policy_label(policy_case: str) -> str:
    return _POLICY_CASE_LABELS.get(str(policy_case), str(policy_case))


def _policy_color(policy_case: str) -> str:
    return _POLICY_CASE_COLORS.get(str(policy_case), "#546E7A")


def _policy_scatter_style(policy_case: str) -> dict[str, Any]:
    """Accessible per-policy scatter style (color + shape + fill semantics)."""
    case = str(policy_case)
    color = _policy_color(case)
    marker = _POLICY_CASE_MARKERS.get(case, "o")
    if case == "no_psam_weak_benchmark":
        # Filled little dot
        return {
            "marker": marker,
            "s": 18,
            "alpha": 0.75,
            "facecolors": color,
            "edgecolors": color,
            "linewidths": 0.3,
        }
    if case == "strong_benchmark_only":
        # Little x
        return {
            "marker": marker,
            "s": 22,
            "alpha": 0.85,
            "color": color,
            "linewidths": 1.0,
        }
    if case == "psam_only":
        # Hollow square
        return {
            "marker": marker,
            "s": 26,
            "alpha": 0.85,
            "facecolors": "none",
            "edgecolors": color,
            "linewidths": 1.1,
        }
    if case == "strong_benchmark_psam":
        # Filled triangle
        return {
            "marker": marker,
            "s": 24,
            "alpha": 0.78,
            "facecolors": color,
            "edgecolors": color,
            "linewidths": 0.4,
        }
    return {
        "marker": marker,
        "s": 20,
        "alpha": 0.75,
        "facecolors": color,
        "edgecolors": color,
        "linewidths": 0.4,
    }


def _iter_scenario_output_dirs(output_dir: Path) -> list[Path]:
    """Return likely per-scenario folders inside an aggregate tipping-study folder."""
    try:
        children = [p for p in output_dir.iterdir() if p.is_dir()]
    except OSError:
        return []
    scenario_like = [
        p
        for p in children
        if ("bench" in p.name and "cap" in p.name and "phi" in p.name)
    ]
    return sorted(scenario_like, key=lambda p: p.name)


def _save_figure_with_run_label(
    fig: Any,
    output_dir: Path,
    filename: str,
    *,
    dpi: int = 180,
    also_copy_to_scenario_dirs: bool = True,
) -> None:
    """Save figure in run folder, with run label, and (optionally) in each scenario subfolder."""
    main_path = output_dir / filename
    fig.savefig(main_path, dpi=dpi)
    stem = main_path.stem
    suffix = _slugify_name(output_dir.name)
    labeled_path = output_dir / f"{stem}__{suffix}.png"
    if labeled_path != main_path:
        fig.savefig(labeled_path, dpi=dpi)
    if not also_copy_to_scenario_dirs:
        return
    for scenario_dir in _iter_scenario_output_dirs(output_dir):
        scenario_main = scenario_dir / filename
        fig.savefig(scenario_main, dpi=dpi)
        scenario_suffix = _slugify_name(scenario_dir.name)
        scenario_labeled = scenario_dir / f"{stem}__{scenario_suffix}.png"
        if scenario_labeled != scenario_main:
            fig.savefig(scenario_labeled, dpi=dpi)


def _json_safe(value: Any) -> Any:
    """Convert nested objects into JSON-safe primitives."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        safe_dict = cast(dict[Any, Any], value)
        return {str(k): _json_safe(v) for k, v in safe_dict.items()}
    if isinstance(value, (list, tuple, set)):
        safe_iter = cast(list[Any] | tuple[Any, ...] | set[Any], value)
        return [_json_safe(v) for v in safe_iter]
    if isinstance(value, np.generic):
        return cast(Any, value.item())
    return value


def _value_to_text(value: Any) -> str:
    """Serialize a value for parameter-documentation CSV."""
    safe = _json_safe(value)
    if safe is None:
        return ""
    if isinstance(safe, bool):
        return "true" if safe else "false"
    if isinstance(safe, (int, float, str)):
        return str(safe)
    return json.dumps(safe, ensure_ascii=False, sort_keys=True)


def _safe_auc(years: np.ndarray, values: np.ndarray) -> float:
    """Area-under-curve helper with defensive shape handling."""
    if years.size < 2 or values.size != years.size:
        return 0.0
    if not np.all(np.isfinite(values)):
        values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
    return float(np.sum((values[1:] + values[:-1]) * 0.5 * np.diff(years)))


def _re_gradient_pre_tipping_window(
    years: list[int],
    re_share: list[float],
    policy_start_year: int,
    tipping_year: int | None,
) -> tuple[float, int, int, int]:
    """Compute mean annual RE-share gradient in [t_tip-5, t_tip], with fallback."""
    if len(years) < 2 or len(re_share) < 2:
        return 0.0, 0, 0, 1
    years_arr = np.asarray(years, dtype=int)
    re_arr = np.asarray(re_share, dtype=float)

    fallback = 0
    if tipping_year is not None and tipping_year > 0:
        end_year = int(tipping_year)
        start_year = int(tipping_year - 5)
        mask = (years_arr >= start_year) & (years_arr <= end_year)
    else:
        fallback = 1
        policy_years = years_arr[years_arr >= int(policy_start_year)]
        if policy_years.size == 0:
            end_year = int(years_arr[-1])
        else:
            end_year = int(policy_years[-1])
        start_year = int(end_year - 5)
        mask = (years_arr >= start_year) & (years_arr <= end_year)

    selected_years = years_arr[mask]
    selected_re = re_arr[mask]
    if selected_years.size < 2:
        fallback = 1
        tail_count = min(6, years_arr.size)
        selected_years = years_arr[-tail_count:]
        selected_re = re_arr[-tail_count:]
    if selected_years.size < 2:
        return 0.0, int(selected_years[-1]), int(selected_years[-1]), 1

    dy = np.diff(selected_years.astype(float))
    dy = np.where(np.abs(dy) < 1e-9, 1.0, dy)
    gradient = float(np.mean(np.diff(selected_re.astype(float)) / dy))
    return gradient, int(selected_years[0]), int(selected_years[-1]), int(fallback)


def _series_value_at_year(
    years: list[int],
    values: list[float],
    target_year: int | None,
) -> tuple[float, int]:
    """Return the annual series value at a detected target year."""
    if target_year is None or target_year <= 0 or len(years) != len(values):
        return float("nan"), 0
    for year_value, series_value in zip(years, values):
        if int(year_value) == int(target_year):
            return _to_float(series_value), 1
    return float("nan"), 0


def _arc_elasticity(
    x1: float,
    x2: float,
    y1: float,
    y2: float,
) -> tuple[float, int, str]:
    """Midpoint arc elasticity with explicit status flags."""
    x_mid = 0.5 * (x1 + x2)
    y_mid = 0.5 * (y1 + y2)
    if not np.isfinite(x_mid) or not np.isfinite(y_mid):
        return float("nan"), 0, "non_finite_midpoint"
    if abs(x2 - x1) < 1e-12:
        return float("nan"), 0, "zero_delta_x"
    if abs(x_mid) < 1e-12:
        return float("nan"), 0, "zero_x_midpoint"
    if abs(y_mid) < 1e-12:
        return float("nan"), 0, "zero_y_midpoint"
    num = (y2 - y1) / y_mid
    den = (x2 - x1) / x_mid
    if abs(den) < 1e-12:
        return float("nan"), 0, "zero_elasticity_denominator"
    val = num / den
    if not np.isfinite(val):
        return float("nan"), 0, "non_finite_elasticity"
    return float(val), 1, "ok"


def _write_tipping_parameter_documentation(
    *,
    output_dir: Path,
    base_config: ModelConfig,
    case_names: list[str],
    active_uncertainties: set[str],
    lhs_samples: int,
    seeds_per_sample: int,
    eoi_window: int,
    parallel_workers: int,
    fast_mode_skip_reliability: bool,
    fast_mode_skip_detailed_market_records: bool,
    worker_max_tasks_per_child: int,
    max_queued_futures_per_worker: int,
    export_outputs: bool,
    right_panel_only: bool,
    right_panel_policy_scope: Literal["current", "cumulative"],
) -> None:
    """Export full tipping-study parameter documentation (CSV + per-case subfolders)."""
    study_settings: dict[str, Any] = {
        "lhs_samples": int(lhs_samples),
        "seeds_per_sample": int(seeds_per_sample),
        "eoi_window_years": int(eoi_window),
        "parallel_workers": int(parallel_workers),
        "worker_max_tasks_per_child": int(worker_max_tasks_per_child),
        "max_queued_futures_per_worker": int(max_queued_futures_per_worker),
        "fast_mode_skip_reliability": bool(fast_mode_skip_reliability),
        "fast_mode_skip_detailed_market_records": bool(fast_mode_skip_detailed_market_records),
        "export_outputs": bool(export_outputs),
        "right_panel_only": bool(right_panel_only),
        "right_panel_policy_scope": str(right_panel_policy_scope),
        "tipping_start_year": int(_TIPPING_START_YEAR),
        "tipping_final_year": int(_TIPPING_FINAL_YEAR),
        "eoi_ets_off_null_policy_case": _EOI_CONTROL_CASE,
        "eoi_calibration_quantile": float(_EOI_CALIBRATION_QUANTILE),
    }
    uncertainty_design: dict[str, Any] = {
        "active_uncertainties": sorted(active_uncertainties),
        "active_uncertainty_count": int(len(active_uncertainties)),
        "uncertainty_levels": list(_UNCERTAINTY_LEVELS),
        "learning_levels": {
            name: float(level)
            for name, level in zip(_LEARNING_NAMES, _LEARNING_LEVELS)
        },
    }

    rows: list[dict[str, Any]] = []
    case_payloads: dict[str, dict[str, Any]] = {}
    for case_name in case_names:
        case_cfg = _policy_case_config(base_config, case_name)
        effective_cfg = replace(
            case_cfg,
            start_year=_TIPPING_START_YEAR,
            final_year=_TIPPING_FINAL_YEAR,
        )
        cfg_dict = asdict(effective_cfg)
        case_payload = {
            "policy_case": case_name,
            "study_settings": _json_safe(study_settings),
            "uncertainty_design": _json_safe(uncertainty_design),
            "model_config": _json_safe(cfg_dict),
        }
        case_payloads[case_name] = case_payload

        for key, value in sorted(study_settings.items()):
            rows.append(
                {
                    "policy_case": case_name,
                    "section": "study_settings",
                    "parameter": key,
                    "value": _value_to_text(value),
                }
            )
        for key, value in sorted(uncertainty_design.items()):
            rows.append(
                {
                    "policy_case": case_name,
                    "section": "uncertainty_design",
                    "parameter": key,
                    "value": _value_to_text(value),
                }
            )
        for key, value in sorted(cfg_dict.items()):
            rows.append(
                {
                    "policy_case": case_name,
                    "section": "model_config",
                    "parameter": key,
                    "value": _value_to_text(value),
                }
            )

    if not rows:
        return

    doc_df = pd.DataFrame(rows).sort_values(
        by=["policy_case", "section", "parameter"],
        ascending=[True, True, True],
    )
    doc_df.to_csv(output_dir / "tipping_parameter_documentation.csv", index=False)
    wide_df = (
        doc_df.assign(column_key=doc_df["section"].astype(str) + "__" + doc_df["parameter"].astype(str))
        .pivot(index="policy_case", columns="column_key", values="value")
        .reset_index()
    )
    wide_df.to_csv(output_dir / "tipping_parameter_documentation_wide.csv", index=False)

    for case_name in case_names:
        case_slug = _slugify_name(case_name, fallback="policy_case")
        case_dir = output_dir / f"scenario_{case_slug}"
        case_dir.mkdir(parents=True, exist_ok=True)
        case_df = doc_df[doc_df["policy_case"] == case_name]
        case_df.to_csv(case_dir / "tipping_parameter_documentation.csv", index=False)
        payload = case_payloads.get(case_name, {})
        (case_dir / "run-config.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )


def _write_tipping_design_matrix(
    *,
    output_dir: Path,
    tasks: list[dict[str, Any]],
    lhs_samples: int,
    seeds_per_sample: int,
) -> None:
    """Export per-run sampled settings for full transparency and reproducibility."""
    if not tasks:
        return
    design_rows: list[dict[str, Any]] = []
    for task in tasks:
        sample_idx = int(task.get("sample_idx", 0))
        seed_idx = int(task.get("seed_idx", 0))
        design_rows.append(
            {
                "sample_id": sample_idx + 1,
                "seed_idx": seed_idx + 1,
                "run_seed": int(task.get("run_seed", 0)),
                "policy_case": str(task.get("case_name", "")),
                "demand_growth_multiplier": _to_float(task.get("demand_mult")),
                "fuel_price_multiplier": _to_float(task.get("fuel_mult")),
                "renewable_return_multiplier": _to_float(task.get("return_mult")),
                "technology_learning_multiplier": _to_float(task.get("learning_mult")),
                "learning_level": str(task.get("learning_name", "")),
            }
        )
    design_df = pd.DataFrame(design_rows)
    if design_df.empty:
        return
    design_df = design_df.sort_values(
        by=["policy_case", "sample_id", "seed_idx"],
        ascending=[True, True, True],
    ).reset_index(drop=True)
    design_df.to_csv(output_dir / "tipping_run_design_matrix.csv", index=False)

    manifest_rows = (
        design_df.groupby("policy_case", as_index=False)
        .agg(
            runs=("run_seed", "count"),
            unique_samples=("sample_id", "nunique"),
            unique_seed_replicates=("seed_idx", "nunique"),
        )
    )
    manifest_rows["expected_runs"] = int(lhs_samples * seeds_per_sample)
    manifest_rows.to_csv(output_dir / "tipping_run_design_manifest.csv", index=False)

    for case_name, case_group in design_df.groupby("policy_case", sort=True):
        case_slug = _slugify_name(str(case_name), fallback="policy_case")
        case_dir = output_dir / f"scenario_{case_slug}"
        case_dir.mkdir(parents=True, exist_ok=True)
        case_group.to_csv(case_dir / "tipping_run_design_matrix.csv", index=False)


def _latin_hypercube(n_samples: int, n_dims: int, rng: np.random.Generator) -> np.ndarray:
    """Generate an LHS matrix in [0, 1] with one shuffled stratified sample per dimension."""
    cut = np.linspace(0.0, 1.0, n_samples + 1)
    out = np.zeros((n_samples, n_dims), dtype=float)
    for dim in range(n_dims):
        u = rng.uniform(size=n_samples)
        points = cut[:n_samples] + u * (cut[1:] - cut[:n_samples])
        rng.shuffle(points)
        out[:, dim] = points
    return out


def _policy_case_config(base: ModelConfig, case_name: str) -> ModelConfig:
    """Apply one policy-case switchboard to a base config (benchmark strength + PSAM on/off).

    Important: this helper does not force ETS ON. It preserves
    `enable_carbon_market` from the provided base config so the same case IDs
    can be run in ETS ON (`ets1`) and ETS OFF (`ets0`) modes.
    """
    strong_tightening = max(0.02, _to_float(base.benchmark_tightening_rate))
    weak_tightening = max(0.0, min(0.5 * strong_tightening, 0.01))
    psam_on = _case_has_psam(case_name)
    benchmark_strong = _case_has_strong_benchmark(case_name)
    return replace(
        base,
        enable_carbon_market=bool(base.enable_carbon_market),
        benchmark_tightening_rate=strong_tightening if benchmark_strong else weak_tightening,
        # Auctioning is an ETS allocation design lever, not a PSAM-only lever.
        # It remains active in benchmark-only sensitivity campaigns so auction
        # share can be tested as a direct reduction in freely allocated permits.
        auction_share=base.auction_share
        if bool(base.enable_carbon_market) and (psam_on or benchmark_strong)
        else 0.0,
        reserve_absorb_share=base.reserve_absorb_share if psam_on else 0.0,
        psam_intake_rate_phi=base.psam_intake_rate_phi if psam_on else 0.01,
        psam_min_adjustment_share_rho=base.psam_min_adjustment_share_rho if psam_on else 0.0,
    )


def _renewable_share(row: dict[str, Any]) -> float:
    renewable = (
        _to_float(row.get("Wind PP's production (GWh)"))
        + _to_float(row.get("Solar PP' production (GWh)"))
        + _to_float(row.get("Hydro PP's production (GWh)"))
        + _to_float(row.get("Geo PP's production (GWh)"))
        + _to_float(row.get("MHP's production (GWh)"))
        + _to_float(row.get("Biomass PP's production (GWh)"))
        + _to_float(row.get("WTE's production (GWh)"))
    )
    total = _to_float(row.get("Electricity production (GWh)"))
    if total <= 0:
        return 0.0
    return renewable / total


def _coal_share(row: dict[str, Any]) -> float:
    coal = _to_float(row.get("Steam PP's production (GWh)"))
    total = _to_float(row.get("Electricity production (GWh)"))
    if total <= 0:
        return 0.0
    return coal / total


def _first_sustained_threshold_year(
    years: list[int],
    values: list[float],
    *,
    threshold: float = 0.5,
    run_length: int = 3,
) -> int | None:
    count = 0
    for idx, value in enumerate(values):
        if value >= threshold:
            count += 1
            if count >= run_length:
                return int(years[max(0, idx - run_length + 1)])
        else:
            count = 0
    return None


def _detrended_residual(years: np.ndarray, values: np.ndarray) -> np.ndarray:
    if len(values) < 2:
        return values * 0.0
    slope, intercept = np.polyfit(years, values, 1)
    trend = slope * years + intercept
    return values - trend


def _rolling_eoi(
    years: list[int],
    values: list[float],
    window: int,
) -> tuple[float, float]:
    """Return Kendall tau trends of detrended rolling AC(1) and rolling variance."""
    t_vals, ac1_vals, var_vals = _rolling_eoi_components(years, values, window)
    tau_ac = _kendall_tau_trend(t_vals, ac1_vals)
    tau_var = _kendall_tau_trend(t_vals, var_vals)
    return tau_ac, tau_var


def _kendall_tau_trend(t_vals: np.ndarray, signal: np.ndarray) -> float:
    if len(t_vals) < 3 or len(signal) < 3:
        return 0.0
    t = np.asarray(t_vals, dtype=float)
    x = np.asarray(signal, dtype=float)
    mask = np.isfinite(t) & np.isfinite(x)
    t = t[mask]
    x = x[mask]
    n = int(len(t))
    if n < 3:
        return 0.0

    concordant = 0
    discordant = 0
    total_pairs = n * (n - 1) // 2
    if total_pairs <= 0:
        return 0.0

    for i in range(n - 1):
        base = float(x[i])
        for j in range(i + 1, n):
            diff = float(x[j]) - base
            if diff > 0.0:
                concordant += 1
            elif diff < 0.0:
                discordant += 1
            # ties are ignored (counted as 0 contribution)

    tau = (concordant - discordant) / float(total_pairs)
    if not np.isfinite(tau):
        return 0.0
    return float(max(-1.0, min(1.0, tau)))


def _rolling_eoi_components(
    years: list[int],
    values: list[float],
    window: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (window-end years, rolling AC1, rolling variance) on detrended residuals."""
    if len(values) < max(window, 4):
        return (
            np.zeros(0, dtype=float),
            np.zeros(0, dtype=float),
            np.zeros(0, dtype=float),
        )
    x = np.asarray(years, dtype=float)
    y = np.asarray(values, dtype=float)
    resid = _detrended_residual(x, y)
    t_vals: list[float] = []
    ac1_vals: list[float] = []
    var_vals: list[float] = []
    for i in range(window - 1, len(resid)):
        seg = resid[i - window + 1 : i + 1]
        t_vals.append(float(years[i]))
        var_vals.append(float(np.var(seg, ddof=1)))
        if np.std(seg[:-1]) > 0 and np.std(seg[1:]) > 0:
            ac1_vals.append(float(np.corrcoef(seg[:-1], seg[1:])[0, 1]))
        else:
            ac1_vals.append(0.0)
    return (
        np.asarray(t_vals, dtype=float),
        np.asarray(ac1_vals, dtype=float),
        np.asarray(var_vals, dtype=float),
    )


def _rolling_ac2_components(
    years: list[int],
    values: list[float],
    window: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (window-end years, rolling AC2) on detrended residuals."""
    if len(values) < max(window, 5):
        return (np.zeros(0, dtype=float), np.zeros(0, dtype=float))
    x = np.asarray(years, dtype=float)
    y = np.asarray(values, dtype=float)
    resid = _detrended_residual(x, y)
    t_vals: list[float] = []
    ac2_vals: list[float] = []
    for i in range(window - 1, len(resid)):
        seg = resid[i - window + 1 : i + 1]
        t_vals.append(float(years[i]))
        if (
            len(seg) >= 3
            and np.std(seg[:-2]) > 0.0
            and np.std(seg[2:]) > 0.0
        ):
            ac2_vals.append(float(np.corrcoef(seg[:-2], seg[2:])[0, 1]))
        else:
            ac2_vals.append(0.0)
    return (np.asarray(t_vals, dtype=float), np.asarray(ac2_vals, dtype=float))


def _reliability_failure_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    failures: list[dict[str, Any]] = []
    for row in rows:
        status = str(row.get("reserve_margin_post_status", "")).lower()
        if status.startswith("below"):
            failures.append(row)
    return failures


def _reliability_pass(model: CarbonTippingABMModel) -> bool:
    return len(_reliability_failure_rows(model.reliability_rows)) == 0


def _reliability_diagnostics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    checks_total = len(rows)
    failures = _reliability_failure_rows(rows)
    fail_rows = len(failures)

    fail_region_codes = sorted(
        {_to_int(r.get("region_code")) for r in failures if _to_int(r.get("region_code")) > 0}
    )
    fail_region_names = sorted(
        {
            str(r.get("region_name", "")).strip()
            for r in failures
            if str(r.get("region_name", "")).strip()
        }
    )
    fail_years = sorted(
        {_to_int(r.get("year")) for r in failures if _to_int(r.get("year")) > 0}
    )

    worst_row: dict[str, Any] | None = None
    worst_rm = float("inf")
    for row in rows:
        rm_val = _to_float(row.get("reserve_margin_post_expansion_percent"))
        if rm_val < worst_rm:
            worst_rm = rm_val
            worst_row = row

    pass_share = ((checks_total - fail_rows) / checks_total) if checks_total > 0 else 1.0
    lolp_fail_rows = sum(1 for row in rows if _to_int(row.get("lolp_proxy_post_pass"), 1) == 0)
    n_minus_1_fail_rows = sum(1 for row in rows if _to_int(row.get("n_minus_1_proxy_pass"), 1) == 0)

    return {
        "reliability_gate_mode": "strict_any_region_below_rm",
        "reliability_checks_total": checks_total,
        "reliability_fail_rows": fail_rows,
        "reliability_pass_share_rows": pass_share,
        "reliability_fail_region_count": len(fail_region_codes),
        "reliability_fail_regions": "|".join(str(code) for code in fail_region_codes),
        "reliability_fail_region_names": "|".join(fail_region_names),
        "reliability_fail_year_count": len(fail_years),
        "reliability_fail_years": "|".join(str(year) for year in fail_years),
        "reliability_lolp_fail_rows": lolp_fail_rows,
        "reliability_n_minus_1_fail_rows": n_minus_1_fail_rows,
        "reliability_worst_rm_post_percent": (
            _to_float(worst_row.get("reserve_margin_post_expansion_percent")) if worst_row is not None else 0.0
        ),
        "reliability_worst_region_code": (_to_int(worst_row.get("region_code")) if worst_row is not None else 0),
        "reliability_worst_region_name": (
            str(worst_row.get("region_name", "")).strip() if worst_row is not None else ""
        ),
        "reliability_worst_year": (_to_int(worst_row.get("year")) if worst_row is not None else 0),
    }


def _median_positive_tipping_year(values: "pd.Series[Any]") -> float:
    arr = np.asarray(values, dtype=float)
    positive = arr[arr > 0.0]
    if positive.size == 0:
        return 0.0
    return float(np.median(positive))


def _series_quantile_10(values: "pd.Series[Any]") -> float:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return 0.0
    return float(np.quantile(arr, 0.10))


def _series_quantile_90(values: "pd.Series[Any]") -> float:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return 0.0
    return float(np.quantile(arr, 0.90))


def _records_with_str_keys(df: "pd.DataFrame") -> list[dict[str, Any]]:
    records = df.to_dict(orient="records")
    return [{str(key): value for key, value in row.items()} for row in records]


def _rolling_linear_slope(years: list[int], values: list[float], window: int = 5) -> float:
    """Estimate a recent linear trend (per year) from the last `window` points."""
    if len(values) < max(3, window):
        return 0.0
    x = np.asarray(years[-window:], dtype=float)
    y = np.asarray(values[-window:], dtype=float)
    if np.allclose(x, x[0]) or np.allclose(y, y[0]):
        return 0.0
    return float(np.polyfit(x, y, 1)[0])


def _frontier_curve(
    x: np.ndarray,
    y: np.ndarray,
    *,
    n_bins: int = 10,
) -> tuple[pd.DataFrame, float]:
    """Build a binned median response curve and its first positive-response crossing."""
    valid = np.isfinite(x) & np.isfinite(y)
    x = np.asarray(x[valid], dtype=float)
    y = np.asarray(y[valid], dtype=float)
    if x.size < 4:
        return pd.DataFrame(columns=["x_center", "y_median", "count"]), 0.0

    quantiles = np.linspace(0.0, 1.0, max(3, n_bins) + 1)
    edges = np.unique(np.quantile(x, quantiles))
    if edges.size < 3:
        return pd.DataFrame(columns=["x_center", "y_median", "count"]), 0.0

    centers: list[float] = []
    medians: list[float] = []
    counts: list[int] = []
    for idx in range(len(edges) - 1):
        lo = float(edges[idx])
        hi = float(edges[idx + 1])
        if idx == len(edges) - 2:
            mask = (x >= lo) & (x <= hi)
        else:
            mask = (x >= lo) & (x < hi)
        n = int(np.sum(mask))
        if n == 0:
            continue
        centers.append((lo + hi) * 0.5)
        medians.append(float(np.median(y[mask])))
        counts.append(n)

    curve = pd.DataFrame(
        {
            "x_center": centers,
            "y_median": medians,
            "count": counts,
        }
    )
    if curve.empty:
        return curve, 0.0

    crossing = curve[curve["y_median"] > 0.0]
    threshold = float(crossing["x_center"].iloc[0]) if not crossing.empty else 0.0
    return curve, threshold


def _discretize_series(values: np.ndarray, *, bins: int = 8) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return np.zeros(0, dtype=int)
    valid = np.isfinite(arr)
    if not np.any(valid):
        return np.zeros(arr.size, dtype=int)
    finite = arr[valid]
    if np.allclose(finite, finite[0]):
        return np.zeros(arr.size, dtype=int)
    quantiles = np.linspace(0.0, 1.0, max(2, int(bins)) + 1)
    edges = np.unique(np.quantile(finite, quantiles))
    if edges.size <= 2:
        return np.zeros(arr.size, dtype=int)
    cut_points = edges[1:-1]
    out = np.zeros(arr.size, dtype=int)
    out[valid] = np.digitize(arr[valid], cut_points, right=False)
    return out


def _lz_phrase_count(symbols: np.ndarray) -> int:
    seq = np.asarray(symbols, dtype=int)
    n = int(seq.size)
    if n <= 0:
        return 0
    dictionary: set[tuple[int, ...]] = set()
    i = 0
    phrases = 0
    while i < n:
        length = 1
        while (i + length) <= n and tuple(seq[i : i + length].tolist()) in dictionary:
            length += 1
        dictionary.add(tuple(seq[i : min(n, i + length)].tolist()))
        phrases += 1
        i += length
    return phrases


def _normalized_kc(symbols: np.ndarray) -> float:
    n = int(np.asarray(symbols).size)
    if n < 2:
        return 0.0
    phrases = float(_lz_phrase_count(np.asarray(symbols, dtype=int)))
    norm = (phrases * np.log2(float(n))) / float(n)
    return float(np.clip(norm, 0.0, 1.0))


def _rolling_kc_series(
    years: np.ndarray,
    values: np.ndarray,
    *,
    window: int = 9,
    bins: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(years, dtype=float)
    v = np.asarray(values, dtype=float)
    if y.size < max(4, int(window)) or v.size != y.size:
        return np.zeros(0, dtype=float), np.zeros(0, dtype=float)
    tokens = _discretize_series(v, bins=bins)
    t_vals: list[float] = []
    kc_vals: list[float] = []
    for i in range(window - 1, len(tokens)):
        seg = tokens[i - window + 1 : i + 1]
        t_vals.append(float(y[i]))
        kc_vals.append(_normalized_kc(seg))
    return np.asarray(t_vals, dtype=float), np.asarray(kc_vals, dtype=float)


def _susceptibility_series(
    years: np.ndarray,
    emissions_kg: np.ndarray,
    production_gwh: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(years, dtype=float)
    e = np.asarray(emissions_kg, dtype=float)
    p = np.asarray(production_gwh, dtype=float)
    if y.size < 2 or e.size != y.size or p.size != y.size:
        return np.zeros(0, dtype=float), np.zeros(0, dtype=float)
    t_vals: list[float] = []
    sus_vals: list[float] = []
    for i in range(1, len(y)):
        de_mt = (e[i] - e[i - 1]) / 1_000_000_000.0
        dp_twh = (p[i] - p[i - 1]) / 1000.0
        t_vals.append(float(y[i]))
        if abs(dp_twh) <= 1e-9:
            sus_vals.append(np.nan)
        else:
            sus_vals.append(float(de_mt / dp_twh))
    arr = np.asarray(sus_vals, dtype=float)
    finite = arr[np.isfinite(arr)]
    if finite.size >= 6:
        lo = float(np.quantile(finite, 0.01))
        hi = float(np.quantile(finite, 0.99))
        arr = np.clip(arr, lo, hi)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return np.asarray(t_vals, dtype=float), arr


def _export_kc_tracking_figures(
    *,
    summary_df: pd.DataFrame,
    yearly_df: pd.DataFrame,
    output_dir: Path,
    case_names: list[str],
) -> None:
    if yearly_df.empty:
        return

    required_cols = {
        "policy_case",
        "sample_id",
        "seed",
        "year",
        "renewable_share",
        "coal_share",
        "ops_emission_intensity_tco2_mwh",
        "carbon_price_usd_tco2",
        "ops_emission_kg",
        "total_production_gwh",
    }
    if not required_cols.issubset(set(yearly_df.columns)):
        return

    mpl: Any = plt
    metric_map = [
        ("renewable_share", "KC(renewable share)", "#2E7D32", "-"),
        ("coal_share", "KC(coal share)", "#455A64", "--"),
        ("ops_emission_intensity_tco2_mwh", "KC(emission intensity)", "#1565C0", ":"),
    ]

    available_cases = [
        str(c)
        for c in case_names
        if str(c) in set(yearly_df["policy_case"].astype(str).unique())
    ]
    if not available_cases:
        available_cases = sorted(yearly_df["policy_case"].astype(str).unique().tolist())

    for case_name in available_cases:
        case_df = yearly_df[yearly_df["policy_case"].astype(str) == case_name].copy()
        if case_df.empty:
            continue

        run_ids = (
            case_df[["sample_id", "seed"]]
            .drop_duplicates()
            .sort_values(["sample_id", "seed"])
            .itertuples(index=False, name=None)
        )
        kc_rows: list[dict[str, Any]] = []
        carbon_rows: list[dict[str, Any]] = []
        sus_rows: list[dict[str, Any]] = []

        for sample_id, seed in run_ids:
            run_df = case_df[
                (pd.to_numeric(case_df["sample_id"], errors="coerce") == _to_float(sample_id))
                & (pd.to_numeric(case_df["seed"], errors="coerce") == _to_float(seed))
            ].sort_values("year")
            if len(run_df) < 6:
                continue
            years = run_df["year"].to_numpy(dtype=float)
            emissions = run_df["ops_emission_kg"].to_numpy(dtype=float)
            prod = run_df["total_production_gwh"].to_numpy(dtype=float)
            for metric, metric_label, _, _ in metric_map:
                vals = run_df[metric].to_numpy(dtype=float)
                t_vals, kc_vals = _rolling_kc_series(years, vals, window=9, bins=8)
                for t, kc in zip(t_vals, kc_vals):
                    kc_rows.append(
                        {
                            "policy_case": case_name,
                            "sample_id": sample_id,
                            "seed": seed,
                            "year": int(round(float(t))),
                            "metric": metric,
                            "metric_label": metric_label,
                            "kc_norm": float(kc),
                        }
                    )
            for t, cp in zip(years, run_df["carbon_price_usd_tco2"].to_numpy(dtype=float)):
                carbon_rows.append(
                    {
                        "policy_case": case_name,
                        "sample_id": sample_id,
                        "seed": seed,
                        "year": int(round(float(t))),
                        "carbon_price_usd_tco2": float(cp),
                    }
                )
            t_sus, sus_vals = _susceptibility_series(years, emissions, prod)
            for t, sus in zip(t_sus, sus_vals):
                sus_rows.append(
                    {
                        "policy_case": case_name,
                        "sample_id": sample_id,
                        "seed": seed,
                        "year": int(round(float(t))),
                        "susceptibility_delta_emission_over_delta_production": float(sus),
                    }
                )

        if not kc_rows:
            continue

        kc_df = pd.DataFrame(kc_rows)
        carbon_df = pd.DataFrame(carbon_rows)
        sus_df = pd.DataFrame(sus_rows)

        kc_band = (
            kc_df.groupby(["metric", "metric_label", "year"], as_index=False)
            .agg(
                kc_p10=("kc_norm", _series_quantile_10),
                kc_p50=("kc_norm", "median"),
                kc_p90=("kc_norm", _series_quantile_90),
            )
            .sort_values(["metric", "year"])
        )
        carbon_band = (
            carbon_df.groupby("year", as_index=False)
            .agg(
                price_p10=("carbon_price_usd_tco2", _series_quantile_10),
                price_p50=("carbon_price_usd_tco2", "median"),
                price_p90=("carbon_price_usd_tco2", _series_quantile_90),
            )
            .sort_values("year")
        )
        sus_band = (
            sus_df.groupby("year", as_index=False)
            .agg(
                sus_p10=("susceptibility_delta_emission_over_delta_production", _series_quantile_10),
                sus_p50=("susceptibility_delta_emission_over_delta_production", "median"),
                sus_p90=("susceptibility_delta_emission_over_delta_production", _series_quantile_90),
            )
            .sort_values("year")
            if not sus_df.empty
            else pd.DataFrame(columns=["year", "sus_p10", "sus_p50", "sus_p90"])
        )

        case_slug = _slugify_name(case_name, fallback="policy")
        kc_df.to_csv(output_dir / f"graph_values_kc_tracking_raw__{case_slug}.csv", index=False)
        kc_band.to_csv(output_dir / f"graph_values_kc_tracking_band__{case_slug}.csv", index=False)
        carbon_band.to_csv(output_dir / f"graph_values_kc_carbon_band__{case_slug}.csv", index=False)
        sus_band.to_csv(output_dir / f"graph_values_kc_susceptibility_band__{case_slug}.csv", index=False)

        fig, axes = mpl.subplots(
            2,
            1,
            figsize=(10.2, 6.8),
            sharex=True,
            gridspec_kw={"height_ratios": [2.4, 1.0]},
        )
        ax_top = axes[0]
        for metric, metric_label, color, style in metric_map:
            sub = kc_band[kc_band["metric"] == metric].sort_values("year")
            if sub.empty:
                continue
            x = sub["year"].to_numpy(dtype=float)
            p10 = sub["kc_p10"].to_numpy(dtype=float)
            p50 = sub["kc_p50"].to_numpy(dtype=float)
            p90 = sub["kc_p90"].to_numpy(dtype=float)
            ax_top.fill_between(x, p10, p90, color=color, alpha=0.16)
            ax_top.plot(x, p50, linestyle=style, linewidth=1.8, color=color, label=metric_label)

        if not carbon_band.empty:
            ax_price = ax_top.twinx()
            cx = carbon_band["year"].to_numpy(dtype=float)
            cp50 = carbon_band["price_p50"].to_numpy(dtype=float)
            cp10 = carbon_band["price_p10"].to_numpy(dtype=float)
            cp90 = carbon_band["price_p90"].to_numpy(dtype=float)
            ax_price.fill_between(cx, cp10, cp90, color="#B0BEC5", alpha=0.22)
            ax_price.plot(cx, cp50, color="#616161", linestyle="--", linewidth=1.7, label="Carbon price (median)")
            ax_price.set_ylabel("Carbon price (USD/tCO2)")

        tip_vals = summary_df[
            (summary_df["policy_case"].astype(str) == case_name)
            & (pd.to_numeric(summary_df["tipping_year"], errors="coerce") > 0.0)
        ]["tipping_year"]
        tip_year = float(np.median(pd.to_numeric(tip_vals, errors="coerce"))) if len(tip_vals) > 0 else 0.0
        if tip_year > 0.0:
            ax_top.axvline(tip_year, color="#7B1FA2", linestyle=":", linewidth=1.2)

        policy_starts = pd.to_numeric(
            case_df.loc[pd.to_numeric(case_df["policy_active"], errors="coerce") > 0.0, "year"],
            errors="coerce",
        ).dropna()
        if len(policy_starts) > 0:
            y0 = float(np.min(pd.to_numeric(case_df["year"], errors="coerce")))
            y1 = float(np.min(policy_starts))
            if y1 > y0:
                ax_top.axvspan(y0, y1, color="#ECEFF1", alpha=0.45)

        ax_top.set_ylabel("Normalized KC (rolling window)")
        ax_top.set_ylim(0.0, 1.0)
        ax_top.set_title(f"KC Tracking Band (policy: {case_name})")
        ax_top.grid(alpha=0.18, axis="both")
        ax_top.legend(fontsize=8, loc="upper left")

        ax_bottom = axes[1]
        if not sus_band.empty:
            sx = sus_band["year"].to_numpy(dtype=float)
            sp10 = sus_band["sus_p10"].to_numpy(dtype=float)
            sp50 = sus_band["sus_p50"].to_numpy(dtype=float)
            sp90 = sus_band["sus_p90"].to_numpy(dtype=float)
            ax_bottom.fill_between(sx, sp10, sp90, color="#CFD8DC", alpha=0.40)
            ax_bottom.plot(
                sx,
                sp50,
                color="#212121",
                linewidth=1.6,
                label="Susceptibility (median)",
            )
            ax_bottom.legend(fontsize=8, loc="upper right")
        else:
            ax_bottom.text(
                0.5,
                0.5,
                "No susceptibility series available.",
                ha="center",
                va="center",
                transform=ax_bottom.transAxes,
            )
        if tip_year > 0.0:
            ax_bottom.axvline(tip_year, color="#7B1FA2", linestyle=":", linewidth=1.2)
        ax_bottom.axhline(0.0, color="#455A64", linewidth=1.0, alpha=0.6)
        ax_bottom.set_ylabel("Susceptibility\n(ΔMtCO2 / ΔTWh)")
        ax_bottom.set_xlabel("Year")
        ax_bottom.grid(alpha=0.18, axis="both")

        fig.tight_layout()
        _save_figure_with_run_label(
            fig,
            output_dir,
            f"fig_kc_tracking_band__{case_slug}.png",
        )
        mpl.close(fig)


def _write_robust_region_map(
    *,
    summary_df: "pd.DataFrame",
    output_path: Path,
    title: str,
) -> None:
    if summary_df.empty:
        return
    robust = summary_df.assign(
        benchmark=np.where(summary_df["policy_case"].str.contains("strong_benchmark"), "strong", "weak"),
        psam=np.where(summary_df["policy_case"].str.contains("psam"), "on", "off"),
    )
    robust_map = (
        robust.groupby(["benchmark", "psam"], as_index=False)["success"]
        .mean()
        .pivot(index="benchmark", columns="psam", values="success")
        .reindex(index=["weak", "strong"], columns=["off", "on"])
    )
    mpl: Any = plt
    mpl.figure(figsize=(6, 4))
    image = np.asarray(robust_map.values, dtype=float)
    masked = np.ma.masked_invalid(image)
    cmap = mpl.cm.get_cmap("viridis")
    if hasattr(cmap, "copy"):
        cmap = cmap.copy()
    if hasattr(cmap, "set_bad"):
        cmap.set_bad("#E0E0E0")
    mpl.imshow(masked, vmin=0.0, vmax=1.0, cmap=cmap)
    mpl.xticks([0, 1], ["PSAM off", "PSAM on"])
    mpl.yticks([0, 1], ["Weak benchmark", "Strong benchmark"])
    mpl.colorbar(label="Success probability")
    mpl.title(title)
    mpl.tight_layout()
    _save_figure_with_run_label(
        mpl.gcf(),
        output_path.parent,
        output_path.name,
        dpi=180,
    )
    mpl.close()


def _refresh_cumulative_robust_outputs(
    aggregate_root: Path,
    *,
    series_dirs: list[Path] | None = None,
) -> pd.DataFrame:
    if series_dirs:
        summary_paths = sorted(
            [
                (series_dir / "tipping_run_summary.csv")
                for series_dir in series_dirs
                if series_dir.exists() and series_dir.is_dir()
            ]
        )
    else:
        summary_paths = sorted(aggregate_root.glob("*/tipping_run_summary.csv"))
    if not summary_paths:
        return pd.DataFrame()
    frames: list[pd.DataFrame] = []
    for path in summary_paths:
        try:
            df = pd.read_csv(path)
        except Exception:
            continue
        if df.empty:
            continue
        df["series_folder"] = path.parent.name
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    combined = pd.concat(frames, ignore_index=True)
    combined.to_csv(aggregate_root / "tipping_run_summary_cumulative.csv", index=False)
    _write_robust_region_map(
        summary_df=combined,
        output_path=aggregate_root / "fig_robust_region_map_cumulative.png",
        title="Robust Region Map (Cumulative Across Series)",
    )
    return combined


def build_tipping_cumulative_report(
    *,
    aggregate_root: Path,
    series_dirs: list[Path] | None = None,
    include_right_panel: bool = True,
    progress_callback: Callable[[float, str], None] | None = None,
) -> None:
    """Build cumulative tipping-study package from selected series folders."""
    def _report(pct: float, msg: str) -> None:
        if progress_callback is None:
            return
        try:
            progress_callback(float(pct), str(msg))
        except Exception:
            return

    aggregate_root.mkdir(parents=True, exist_ok=True)
    _report(8.0, "Cumulative package: scanning selected study folders...")
    combined = _refresh_cumulative_robust_outputs(
        aggregate_root,
        series_dirs=series_dirs,
    )
    if combined.empty:
        raise ValueError(
            "No valid tipping_run_summary.csv files found for cumulative report."
        )
    _report(58.0, "Cumulative package: writing right-panel summaries and figures...")
    if include_right_panel:
        _write_right_panel_outputs(
            combined,
            aggregate_root,
            aggregate_root=aggregate_root,
            policy_source_mode="current",
            policy_comparison_scope_override="selected_series_cumulative",
        )
        required_eoi_pack_files = [
            aggregate_root / "right_panel_rq_eoi_by_run.csv",
            aggregate_root / "right_panel_rq_eoi_by_policy.csv",
            aggregate_root / "right_panel_eoi_thresholds.csv",
            aggregate_root / "right_panel_eoi_ets_off_null_distribution.csv",
        ]
        missing_eoi_pack_files = [
            path.name for path in required_eoi_pack_files if not path.exists()
        ]
        if missing_eoi_pack_files:
            _report(76.0, "Cumulative package: skipping EOI visual pack (no ETS-off null rows).")
            (aggregate_root / "eoi_literature_pack_skipped.md").write_text(
                "\n".join(
                    [
                        "# EOI Literature Pack Skipped",
                        "",
                        "The cumulative package was built successfully, but the EOI literature pack was not generated.",
                        "",
                        "Reason: this selected-series package does not contain a usable ETS-off null control distribution.",
                        "",
                        "Missing required files:",
                        *[f"- `{name}`" for name in missing_eoi_pack_files],
                        "",
                        "This is expected for selected-case slider sensitivity campaigns. "
                        "Use the sensitivity tables and figures under the campaign `sensitivity/` folder.",
                    ]
                ),
                encoding="utf-8",
            )
        else:
            _report(76.0, "Cumulative package: creating literature-style EOI visual pack...")
            _write_eoi_literature_pack(aggregate_root)
    _report(100.0, "Cumulative package complete.")


def _policy_order_for_df(df: pd.DataFrame) -> list[str]:
    available: set[str] = (
        {str(v) for v in df["policy_case"].astype(str).tolist()}
        if "policy_case" in df.columns
        else set()
    )
    ordered = [case for case in _POLICY_CASE_ORDER if case in available]
    ordered.extend(sorted(available - set(ordered)))
    return ordered


def _write_eoi_literature_pack(aggregate_root: Path) -> Path:
    """Create a timestamped literature-style visualization pack from cumulative right-panel outputs."""
    run_path = aggregate_root / "right_panel_rq_eoi_by_run.csv"
    policy_path = aggregate_root / "right_panel_rq_eoi_by_policy.csv"
    threshold_path = aggregate_root / "right_panel_eoi_thresholds.csv"
    control_path = aggregate_root / "right_panel_eoi_ets_off_null_distribution.csv"
    if not run_path.exists() or not policy_path.exists() or not threshold_path.exists() or not control_path.exists():
        raise FileNotFoundError(
            "Missing right-panel CSVs required for literature pack. "
            "Run cumulative right-panel generation first."
        )

    run_df = pd.read_csv(run_path)
    policy_df = pd.read_csv(policy_path)
    threshold_df = pd.read_csv(threshold_path)
    control_df = pd.read_csv(control_path)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    pack_dir = aggregate_root / f"eoi_literature_pack_{stamp}"
    pack_dir.mkdir(parents=True, exist_ok=True)

    # Companion tables
    policy_df.to_csv(pack_dir / "eoi_literature_policy_table.csv", index=False)
    run_df.to_csv(pack_dir / "eoi_literature_run_table.csv", index=False)
    threshold_df.to_csv(pack_dir / "eoi_literature_thresholds.csv", index=False)

    ac_star = _to_float(threshold_df.get("ac_threshold_calibrated", pd.Series([float("nan")])).iloc[0])
    var_star = _to_float(threshold_df.get("var_threshold_calibrated", pd.Series([float("nan")])).iloc[0])
    coal_ac_star = _to_float(threshold_df.get("coal_ac_threshold_calibrated", pd.Series([float("nan")])).iloc[0])
    coal_var_star = _to_float(threshold_df.get("coal_var_threshold_calibrated", pd.Series([float("nan")])).iloc[0])
    coal_ac2_star = _to_float(threshold_df.get("coal_ac2_threshold_calibrated", pd.Series([float("nan")])).iloc[0])

    mpl: Any = plt
    policy_order = _policy_order_for_df(policy_df)

    # 1) RE ETS-off null distributions (pre-max AC & VAR)
    fig1, axes1 = mpl.subplots(1, 2, figsize=(10.8, 4.2))
    axes1[0].hist(
        pd.to_numeric(control_df["eoi_ac_max_pre_transition"], errors="coerce").dropna().to_numpy(dtype=float),
        bins=30,
        color="#90CAF9",
        edgecolor="#1565C0",
        alpha=0.85,
        label="ETS-off null runs",
    )
    axes1[0].axvline(ac_star, color="#6A1B9A", linestyle="--", linewidth=1.8, label=f"AC*={ac_star:.6f}")
    axes1[0].set_title("RE ETS-off null distribution: AC pre-max")
    axes1[0].set_xlabel("Rolling AC(1) pre-transition maximum")
    axes1[0].set_ylabel("Run count")
    axes1[0].legend(fontsize=8)
    axes1[0].grid(alpha=0.2, axis="y")

    axes1[1].hist(
        pd.to_numeric(control_df["eoi_var_max_pre_transition"], errors="coerce").dropna().to_numpy(dtype=float),
        bins=30,
        color="#A5D6A7",
        edgecolor="#2E7D32",
        alpha=0.85,
        label="ETS-off null runs",
    )
    axes1[1].axvline(var_star, color="#E65100", linestyle="--", linewidth=1.8, label=f"VAR*={var_star:.6f}")
    axes1[1].set_title("RE ETS-off null distribution: VAR pre-max")
    axes1[1].set_xlabel("Rolling variance pre-transition maximum")
    axes1[1].set_ylabel("Run count")
    axes1[1].legend(fontsize=8)
    axes1[1].grid(alpha=0.2, axis="y")
    fig1.suptitle("EOI calibration from ETS-off null control (pre-max symmetric basis)", fontsize=11)
    fig1.tight_layout()
    fig1.savefig(pack_dir / "fig01_re_ets_off_null_premax_distributions.png", dpi=200)
    mpl.close(fig1)

    # 2) Coal ETS-off null distributions (pre-max AC, VAR, AC2)
    fig2, axes2 = mpl.subplots(1, 3, figsize=(14.0, 4.2))
    coal_specs = [
        ("coal_eoi_ac_max_pre_transition", coal_ac_star, "Coal AC pre-max", "#BBDEFB", "#0D47A1"),
        ("coal_eoi_var_max_pre_transition", coal_var_star, "Coal VAR pre-max", "#C8E6C9", "#1B5E20"),
        ("coal_eoi_ac2_max_pre_transition", coal_ac2_star, "Coal AC2 pre-max", "#FFECB3", "#E65100"),
    ]
    for idx, (col, thr, title, fill_color, edge_color) in enumerate(coal_specs):
        vals = pd.to_numeric(control_df[col], errors="coerce").dropna().to_numpy(dtype=float)
        axes2[idx].hist(vals, bins=30, color=fill_color, edgecolor=edge_color, alpha=0.85, label="ETS-off null runs")
        axes2[idx].axvline(thr, color="#6A1B9A", linestyle="--", linewidth=1.7, label=f"Threshold={thr:.6f}")
        axes2[idx].set_title(title)
        axes2[idx].set_xlabel("Pre-transition maximum")
        axes2[idx].set_ylabel("Run count")
        axes2[idx].legend(fontsize=8)
        axes2[idx].grid(alpha=0.2, axis="y")
    fig2.suptitle("Coal-Side Resilience-Loss Threshold Calibration (Pre-Max Symmetric Basis)", fontsize=11)
    fig2.tight_layout()
    fig2.savefig(pack_dir / "fig02_coal_ets_off_null_premax_distributions.png", dpi=200)
    mpl.close(fig2)

    # 3) RE trend vs level vs calibrated alert shares
    fig3, ax3 = mpl.subplots(figsize=(10.5, 4.5))
    p_re = policy_df.set_index("policy_case").reindex(policy_order).reset_index()
    x = np.arange(len(p_re), dtype=float)
    width = 0.24
    ax3.bar(
        x - width,
        pd.to_numeric(p_re["trend_gate_share"], errors="coerce").fillna(0.0).to_numpy(dtype=float),
        width,
        label="Trend gate share (Kendall τ)",
        color="#42A5F5",
    )
    ax3.bar(
        x,
        pd.to_numeric(p_re["calibrated_level_gate_share"], errors="coerce").fillna(0.0).to_numpy(dtype=float),
        width,
        label="Level gate share (pre-max symmetric)",
        color="#EF5350",
    )
    ax3.bar(
        x + width,
        pd.to_numeric(p_re["calibrated_early_warning_share"], errors="coerce").fillna(0.0).to_numpy(dtype=float),
        width,
        label="Calibrated alert share (trend ∩ level)",
        color="#AB47BC",
    )
    ax3.set_xticks(x)
    ax3.set_xticklabels([_policy_label(str(v)) for v in p_re["policy_case"]], rotation=20, ha="right")
    ax3.set_ylim(0.0, 1.0)
    ax3.set_ylabel("Share across runs")
    ax3.set_title("Renewable-Side EOI Gate Decomposition by Policy")
    ax3.legend(fontsize=8, loc="upper left")
    ax3.grid(alpha=0.2, axis="y")
    fig3.tight_layout()
    fig3.savefig(pack_dir / "fig03_re_gate_decomposition_by_policy.png", dpi=200)
    mpl.close(fig3)

    # 4) Coal trend vs level vs resilience-loss shares
    fig4, ax4 = mpl.subplots(figsize=(10.5, 4.5))
    ax4.bar(
        x - width,
        pd.to_numeric(p_re["coal_trend_gate_share"], errors="coerce").fillna(0.0).to_numpy(dtype=float),
        width,
        label="Coal trend gate share (Kendall τ)",
        color="#26A69A",
    )
    ax4.bar(
        x,
        pd.to_numeric(p_re["coal_level_gate_share"], errors="coerce").fillna(0.0).to_numpy(dtype=float),
        width,
        label="Coal level gate share (pre-max symmetric)",
        color="#FFA726",
    )
    ax4.bar(
        x + width,
        pd.to_numeric(p_re["coal_resilience_loss_share"], errors="coerce").fillna(0.0).to_numpy(dtype=float),
        width,
        label="Coal resilience-loss share (trend ∩ level)",
        color="#8D6E63",
    )
    ax4.set_xticks(x)
    ax4.set_xticklabels([_policy_label(str(v)) for v in p_re["policy_case"]], rotation=20, ha="right")
    ax4.set_ylim(0.0, 1.0)
    ax4.set_ylabel("Share across runs")
    ax4.set_title("Coal-Side Resilience-Loss Gate Decomposition by Policy")
    ax4.legend(fontsize=8, loc="upper left")
    ax4.grid(alpha=0.2, axis="y")
    fig4.tight_layout()
    fig4.savefig(pack_dir / "fig04_coal_gate_decomposition_by_policy.png", dpi=200)
    mpl.close(fig4)

    # 5) RE joint tau scatter (color + shape, accessibility-safe).
    fig5, ax5 = mpl.subplots(figsize=(8.2, 6.0))
    for case_name in policy_order:
        case_df = run_df[run_df["policy_case"].astype(str) == case_name]
        if case_df.empty:
            continue
        style = _policy_scatter_style(case_name)
        ax5.scatter(
            pd.to_numeric(case_df["tau_ac_re_share"], errors="coerce").to_numpy(dtype=float),
            pd.to_numeric(case_df["tau_var_re_share"], errors="coerce").to_numpy(dtype=float),
            label=f"{_policy_label(case_name)} (n={len(case_df)})",
            **style,
        )
    ax5.axvline(0.0, color="#616161", linestyle="--", linewidth=1.0, label="τ_AC = 0 gate")
    ax5.axhline(0.0, color="#9E9E9E", linestyle=":", linewidth=1.0, label="τ_VAR = 0 gate")
    ax5.set_xlabel("Kendall τ of rolling AC(1)")
    ax5.set_ylabel("Kendall τ of rolling variance")
    ax5.set_title("Renewable-Side Trend Signal Space (Kendall τ)")
    ax5.legend(fontsize=7, loc="best")
    ax5.grid(alpha=0.2)
    fig5.tight_layout()
    fig5.savefig(pack_dir / "fig05_re_joint_tau_scatter.png", dpi=200)
    mpl.close(fig5)

    # 6) Coal joint tau scatter (color + shape, accessibility-safe).
    fig6, ax6 = mpl.subplots(figsize=(8.2, 6.0))
    for case_name in policy_order:
        case_df = run_df[run_df["policy_case"].astype(str) == case_name]
        if case_df.empty:
            continue
        style = _policy_scatter_style(case_name)
        ax6.scatter(
            pd.to_numeric(case_df["tau_ac_coal_share"], errors="coerce").to_numpy(dtype=float),
            pd.to_numeric(case_df["tau_var_coal_share"], errors="coerce").to_numpy(dtype=float),
            label=f"{_policy_label(case_name)} (n={len(case_df)})",
            **style,
        )
    ax6.axvline(0.0, color="#616161", linestyle="--", linewidth=1.0, label="τ_AC = 0 gate")
    ax6.axhline(0.0, color="#9E9E9E", linestyle=":", linewidth=1.0, label="τ_VAR = 0 gate")
    ax6.set_xlabel("Kendall τ of coal AC(1)")
    ax6.set_ylabel("Kendall τ of coal variance")
    ax6.set_title("Coal-Side Trend Signal Space (Kendall τ)")
    ax6.legend(fontsize=7, loc="best")
    ax6.grid(alpha=0.2)
    fig6.tight_layout()
    fig6.savefig(pack_dir / "fig06_coal_joint_tau_scatter.png", dpi=200)
    mpl.close(fig6)

    # 7) RE pre-max frontier with threshold lines (color + shape, accessibility-safe).
    fig7, ax7 = mpl.subplots(figsize=(8.6, 6.2))
    for case_name in policy_order:
        case_df = run_df[run_df["policy_case"].astype(str) == case_name]
        if case_df.empty:
            continue
        style = _policy_scatter_style(case_name)
        ax7.scatter(
            pd.to_numeric(case_df["eoi_ac_max_pre_transition"], errors="coerce").to_numpy(dtype=float),
            pd.to_numeric(case_df["eoi_var_max_pre_transition"], errors="coerce").to_numpy(dtype=float),
            label=f"{_policy_label(case_name)} (n={len(case_df)})",
            **style,
        )
    ax7.axvline(ac_star, color="#AD1457", linestyle="--", linewidth=1.4, label=f"AC*={ac_star:.6f}")
    ax7.axhline(var_star, color="#EF6C00", linestyle="--", linewidth=1.4, label=f"VAR*={var_star:.6f}")
    ax7.set_xlabel("RE AC pre-transition maximum")
    ax7.set_ylabel("RE VAR pre-transition maximum")
    ax7.set_title("Renewable Pre-Max Frontier (Control-Calibrated Threshold Overlay)")
    ax7.legend(fontsize=7, loc="best")
    ax7.grid(alpha=0.2)
    fig7.tight_layout()
    fig7.savefig(pack_dir / "fig07_re_premax_frontier_threshold_overlay.png", dpi=200)
    mpl.close(fig7)

    # 8) Tipping timeline distribution with trend context
    fig8, ax8 = mpl.subplots(figsize=(10.8, 4.8))
    labels: list[str] = []
    series: list[np.ndarray] = []
    colors: list[str] = []
    trend_lookup = {
        str(row.get("policy_case", "")): _to_float(row.get("trend_gate_share"))
        for row in _records_with_str_keys(p_re)
    }
    for case_name in policy_order:
        case_years = pd.to_numeric(
            run_df.loc[run_df["policy_case"].astype(str) == case_name, "tipping_year"],
            errors="coerce",
        )
        case_years = case_years[case_years > 0.0]
        if case_years.empty:
            continue
        labels.append(_policy_label(case_name))
        series.append(case_years.to_numpy(dtype=float))
        colors.append(_policy_color(case_name))
    if series:
        bplot = ax8.boxplot(series, labels=labels, patch_artist=True, showfliers=False)
        for patch, color in zip(bplot["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.40)
        for median in bplot["medians"]:
            median.set_color("#1A1A1A")
            median.set_linewidth(1.5)
        for idx, case_name in enumerate([c for c in policy_order if _policy_label(c) in labels], start=1):
            ax8.text(
                idx,
                ax8.get_ylim()[1] if np.isfinite(ax8.get_ylim()[1]) else 2060.0,
                f"trend={trend_lookup.get(case_name, 0.0)*100.0:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7,
                color="#37474F",
            )
    ax8.set_ylabel("First sustained tipping year")
    ax8.set_title("Tipping-Year Distributions with Trend-Gate Context")
    for case_name in policy_order:
        if case_name in trend_lookup:
            ax8.plot([], [], color=_policy_color(case_name), marker="s", linestyle="", label=_policy_label(case_name))
    ax8.legend(fontsize=8, loc="upper left")
    ax8.grid(alpha=0.2, axis="y")
    fig8.tight_layout()
    fig8.savefig(pack_dir / "fig08_tipping_timeline_distribution_with_trend_context.png", dpi=200)
    mpl.close(fig8)

    readme_lines = [
        "# EOI Literature Pack (Cumulative)",
        "",
        "This pack is generated from cumulative right-panel outputs with **symmetric pre-max level-gate semantics**.",
        "",
        "## Basis",
        "- Calibration basis: `pre_max_ets_off_null_q95`",
        "- Level-gate basis: `pre_max_scenario`",
        "- Trend gate basis: Kendall tau of rolling AC(1) and rolling variance (`tau > 0`).",
        "",
        "## Files",
        "- `eoi_literature_policy_table.csv`: policy-level summary used for bar charts.",
        "- `eoi_literature_run_table.csv`: run-level table used for scatter/frontier/timeline charts.",
        "- `eoi_literature_thresholds.csv`: calibrated thresholds and metadata.",
        "",
        "## Figure Guide",
        "1. `fig01_re_ets_off_null_premax_distributions.png`: RE ETS-off null calibration distributions and thresholds.",
        "2. `fig02_coal_ets_off_null_premax_distributions.png`: coal-side ETS-off null distributions and thresholds.",
        "3. `fig03_re_gate_decomposition_by_policy.png`: renewable trend/level/alert shares by policy.",
        "4. `fig04_coal_gate_decomposition_by_policy.png`: coal trend/level/resilience-loss shares by policy.",
        "5. `fig05_re_joint_tau_scatter.png`: renewable Kendall-tau signal space.",
        "6. `fig06_coal_joint_tau_scatter.png`: coal Kendall-tau signal space.",
        "7. `fig07_re_premax_frontier_threshold_overlay.png`: RE pre-max frontier with threshold overlay.",
        "8. `fig08_tipping_timeline_distribution_with_trend_context.png`: tipping-year distributions with trend context.",
        "",
        "## Literature Anchors",
        "- Dakos et al. (2012): early-warning indicators, rolling-window AC/VAR and trend testing.",
        "- Lenton et al. (2012): robustness and method comparison for climate tipping early warning.",
        "- Boettiger & Hastings (2012): caution on false positives and conditional selection in warning studies.",
        "",
        "Interpretation default for RQ1 in this study: trend-based Kendall evidence is primary,",
        "while calibrated binary alerts are conservative secondary diagnostics.",
    ]
    (pack_dir / "README_EOI_LITERATURE_PACK.md").write_text("\n".join(readme_lines), encoding="utf-8")
    return pack_dir


def _collect_eoi_control_rows(summary_df: pd.DataFrame, aggregate_root: Path | None) -> tuple[pd.DataFrame, str]:
    """Collect control-case rows for threshold calibration, preferring non-tipping controls."""
    needed = {
        "policy_case",
        "success",
        "eoi_ac_max_pre_transition",
        "eoi_var_max_pre_transition",
        "coal_eoi_ac_max_pre_transition",
        "coal_eoi_var_max_pre_transition",
        "coal_eoi_ac2_max_pre_transition",
    }
    local = summary_df.copy()
    for col in needed:
        if col not in local.columns:
            local[col] = 0.0
    success_local = pd.to_numeric(local["success"], errors="coerce")
    if bool(success_local.notna().any()):
        local["success_filter"] = success_local
    elif "success_raw_tipping" in local.columns:
        local["success_filter"] = pd.to_numeric(local["success_raw_tipping"], errors="coerce").fillna(0.0)
    else:
        local["success_filter"] = 0.0
    local_control = local[local["policy_case"].astype(str) == _EOI_CONTROL_CASE].copy()
    source = "current_series_all_ets_off_null"
    if not local_control.empty and (local_control["success_filter"].astype(float) <= 0.0).any():
        local_non_tipping = local_control[local_control["success_filter"].astype(float) <= 0.0].copy()
        if len(local_non_tipping) >= 5:
            local_control = local_non_tipping
            source = "current_series_non_tipping_control"

    if len(local_control) >= 10 or aggregate_root is None:
        return local_control, source

    cumulative_path = aggregate_root / "tipping_run_summary_cumulative.csv"
    if not cumulative_path.exists():
        return local_control, source
    try:
        cumulative = pd.read_csv(cumulative_path)
    except Exception:
        return local_control, source
    for col in needed:
        if col not in cumulative.columns:
            cumulative[col] = 0.0
    success_cum = pd.to_numeric(cumulative["success"], errors="coerce")
    if bool(success_cum.notna().any()):
        cumulative["success_filter"] = success_cum
    elif "success_raw_tipping" in cumulative.columns:
        cumulative["success_filter"] = pd.to_numeric(cumulative["success_raw_tipping"], errors="coerce").fillna(0.0)
    else:
        cumulative["success_filter"] = 0.0
    cumulative_control = cumulative[cumulative["policy_case"].astype(str) == _EOI_CONTROL_CASE].copy()
    if cumulative_control.empty:
        return local_control, source
    if (cumulative_control["success_filter"].astype(float) <= 0.0).any():
        cumulative_non_tipping = cumulative_control[cumulative_control["success_filter"].astype(float) <= 0.0].copy()
        if len(cumulative_non_tipping) >= 5:
            cumulative_control = cumulative_non_tipping
            source = "cumulative_non_tipping_ets_off_null"
        else:
            source = "cumulative_all_ets_off_null"
    else:
        source = "cumulative_all_ets_off_null"
    return cumulative_control, source


def _ets_off_null_snapshot_paths(output_dir: Path, aggregate_root: Path | None) -> list[Path]:
    paths: list[Path] = []
    if aggregate_root is not None:
        paths.append(aggregate_root / "right_panel_eoi_ets_off_null_thresholds.csv")
    local = output_dir / "right_panel_eoi_ets_off_null_thresholds.csv"
    if local not in paths:
        paths.append(local)
    return paths


def _read_ets_off_null_threshold_snapshot(output_dir: Path, aggregate_root: Path | None) -> dict[str, float] | None:
    needed = (
        "ac_threshold_calibrated",
        "var_threshold_calibrated",
        "coal_ac_threshold_calibrated",
        "coal_var_threshold_calibrated",
        "coal_ac2_threshold_calibrated",
    )
    for path in _ets_off_null_snapshot_paths(output_dir, aggregate_root):
        if not path.exists():
            continue
        try:
            snap = pd.read_csv(path)
        except Exception:
            continue
        if snap.empty:
            continue
        row = snap.iloc[0]
        parsed: dict[str, float] = {}
        ok = True
        for key in needed:
            value = pd.to_numeric(pd.Series([row.get(key)]), errors="coerce").iloc[0]
            if pd.isna(value):
                ok = False
                break
            parsed[key] = float(value)
        if ok:
            return parsed
    return None


def _write_ets_off_null_threshold_snapshot(
    *,
    output_dir: Path,
    aggregate_root: Path | None,
    ac_star: float,
    var_star: float,
    coal_ac_star: float,
    coal_var_star: float,
    coal_ac2_star: float,
    ets_off_null_runs_used: int,
) -> None:
    snapshot_df = pd.DataFrame(
        [
            {
                "ets_off_null_policy_case": _EOI_CONTROL_CASE,
                "calibration_quantile": _EOI_CALIBRATION_QUANTILE,
                "ac_threshold_calibrated": ac_star,
                "var_threshold_calibrated": var_star,
                "coal_ac_threshold_calibrated": coal_ac_star,
                "coal_var_threshold_calibrated": coal_var_star,
                "coal_ac2_threshold_calibrated": coal_ac2_star,
                "ets_off_null_runs_used": int(ets_off_null_runs_used),
                "snapshot_source": "ets_off_null_run",
            }
        ]
    )
    for path in _ets_off_null_snapshot_paths(output_dir, aggregate_root):
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            snapshot_df.to_csv(path, index=False)
        except Exception:
            continue


def _write_eoi_calibration_graphs(
    control_df: pd.DataFrame,
    *,
    ac_star: float,
    var_star: float,
    output_dir: Path,
) -> None:
    """Export calibration diagnostic figures for EOI thresholding."""
    if control_df.empty:
        return
    mpl: Any = plt

    ac_vals = control_df["eoi_ac_max_pre_transition"].to_numpy(dtype=float)
    var_vals = control_df["eoi_var_max_pre_transition"].to_numpy(dtype=float)
    n = int(ac_vals.size)
    if n <= 0:
        return
    bins = max(8, min(40, int(np.sqrt(max(1, n)) * 2)))
    ac_q95 = float(np.quantile(ac_vals, _EOI_CALIBRATION_QUANTILE))
    var_q95 = float(np.quantile(var_vals, _EOI_CALIBRATION_QUANTILE))
    calibrated_fpr = float(np.mean((ac_vals >= ac_star) & (var_vals >= var_star)))

    fig, axes = mpl.subplots(1, 2, figsize=(10.4, 4.2))
    axes[0].hist(ac_vals, bins=bins, color="#90CAF9", edgecolor="#1565C0", alpha=0.85)
    axes[0].axvline(ac_star, color="#6A1B9A", linestyle="--", linewidth=1.6, label="AC* calibrated")
    axes[0].axvline(ac_q95, color="#1E88E5", linestyle="-", linewidth=1.2, label="AC q95 ETS-off null")
    axes[0].set_title("ETS-off null: ACmax")
    axes[0].set_xlabel("Rolling AC(1) maximum (pre-transition)")
    axes[0].set_ylabel("ETS-off null runs")
    axes[0].legend(fontsize=7, loc="best")
    axes[0].grid(alpha=0.15, axis="y")

    axes[1].hist(var_vals, bins=bins, color="#A5D6A7", edgecolor="#2E7D32", alpha=0.85)
    axes[1].axvline(var_star, color="#6A1B9A", linestyle="--", linewidth=1.6, label="VAR* calibrated")
    axes[1].axvline(var_q95, color="#2E7D32", linestyle="-", linewidth=1.2, label="VAR q95 ETS-off null")
    axes[1].set_title("ETS-off null: VARmax")
    axes[1].set_xlabel("Rolling variance maximum (pre-transition)")
    axes[1].legend(fontsize=7, loc="best")
    axes[1].grid(alpha=0.15, axis="y")

    fig.suptitle(
        f"EOI ETS-off null distributions (n={n}, q={_EOI_CALIBRATION_QUANTILE:.2f})",
        fontsize=11,
    )
    if n < 20:
        fig.text(
            0.5,
            0.01,
            "Small ETS-off null sample: thresholds are indicative; prefer >=20-30 runs for stable calibration.",
            ha="center",
            va="bottom",
            fontsize=8,
            color="#6D4C41",
        )
    fig.tight_layout()
    _save_figure_with_run_label(fig, output_dir, "fig_eoi_calibration_null_distributions.png")
    mpl.close(fig)

    fig2, ax2 = mpl.subplots(figsize=(6.2, 5.0))
    if n >= 25:
        hb = ax2.hexbin(ac_vals, var_vals, gridsize=26, mincnt=1, cmap="Blues", alpha=0.85)
        cbar = fig2.colorbar(hb, ax=ax2)
        cbar.set_label("Control-run density")
    else:
        ax2.scatter(ac_vals, var_vals, alpha=0.70, s=24, color="#546E7A", label="ETS-off null runs")

    ax2.axvline(ac_star, color="#6A1B9A", linestyle="--", linewidth=1.3, label="AC* calibrated")
    ax2.axhline(var_star, color="#00695C", linestyle="--", linewidth=1.3, label="VAR* calibrated")
    ax2.set_xlabel("ACmax (pre-transition)")
    ax2.set_ylabel("VARmax (pre-transition)")
    ax2.set_title("EOI Calibration Frontier in Control Runs")
    ax2.grid(alpha=0.2)
    if n < 20:
        ax2.text(
            0.98,
            0.02,
            "Low n\n(calibration uncertainty high)",
            transform=ax2.transAxes,
            ha="right",
            va="bottom",
            fontsize=7,
            color="#6D4C41",
        )
    ax2.text(
        0.02,
        0.98,
        (
            f"n={n}\n"
            f"calibrated FPR={calibrated_fpr*100.0:.1f}%"
        ),
        transform=ax2.transAxes,
        va="top",
        ha="left",
        fontsize=8,
        bbox={"facecolor": "#FFFDE7", "edgecolor": "#9E9D24", "alpha": 0.9},
    )
    handles, labels = ax2.get_legend_handles_labels()
    if handles and labels:
        ax2.legend(fontsize=7, loc="best")
    fig2.tight_layout()
    _save_figure_with_run_label(fig2, output_dir, "fig_eoi_calibration_scatter.png")
    mpl.close(fig2)


def _with_eoi_gates(
    df: pd.DataFrame,
    *,
    ac_star: float,
    var_star: float,
    coal_ac_star: float,
    coal_var_star: float,
    coal_ac2_star: float,
) -> pd.DataFrame:
    out = df.copy()
    out["eoi_trend_gate"] = (
        (out["tau_ac_re_share"].astype(float) > _EOI_TAU_GATE)
        & (out["tau_var_re_share"].astype(float) > _EOI_TAU_GATE)
    ).astype(int)
    # Symmetric pre-max gate semantics:
    # - calibration_basis = pre_max_ets_off_null_q95
    # - level_gate_basis = pre_max_scenario
    out["eoi_level_gate_calibrated"] = (
        (out["eoi_ac_max_pre_transition"].astype(float) >= ac_star)
        & (out["eoi_var_max_pre_transition"].astype(float) >= var_star)
    ).astype(int)
    out["legacy_early_warning_flag"] = np.nan
    out["early_warning_flag"] = (
        (out["eoi_trend_gate"].astype(int) == 1)
        & (out["eoi_level_gate_calibrated"].astype(int) == 1)
    ).astype(int)
    out["coal_eoi_trend_gate"] = (
        (out["tau_ac_coal_share"].astype(float) > _EOI_TAU_GATE)
        & (out["tau_var_coal_share"].astype(float) > _EOI_TAU_GATE)
        & (out["tau_ac2_coal_share"].astype(float) > _EOI_TAU_GATE)
    ).astype(int)
    out["coal_eoi_level_gate_calibrated"] = (
        (out["coal_eoi_ac_max_pre_transition"].astype(float) >= coal_ac_star)
        & (out["coal_eoi_var_max_pre_transition"].astype(float) >= coal_var_star)
        & (out["coal_eoi_ac2_max_pre_transition"].astype(float) >= coal_ac2_star)
    ).astype(int)
    out["coal_resilience_loss_flag"] = (
        (out["coal_eoi_trend_gate"].astype(int) == 1)
        & (out["coal_eoi_level_gate_calibrated"].astype(int) == 1)
    ).astype(int)
    if "success_raw_tipping" in out.columns:
        tipping_source = pd.to_numeric(out["success_raw_tipping"], errors="coerce").fillna(0.0)
    elif "tipping_year" in out.columns:
        tipping_source = (pd.to_numeric(out["tipping_year"], errors="coerce").fillna(0.0) > 0.0).astype(float)
    else:
        tipping_source = (pd.to_numeric(out["success"], errors="coerce").fillna(0.0) > 0.0).astype(float)
    out["tipping_detected_flag"] = (tipping_source.astype(float) > 0.0).astype(int)
    return out


def _with_final_index(df: pd.DataFrame) -> pd.DataFrame:
    """Attach right-panel component scores and one composite final index [0..1]."""
    out = df.copy()
    slope = out["carbon_price_slope_usd_tco2_per_year"].astype(float).to_numpy(dtype=float)
    trend_price_component = np.clip(np.where(slope <= 0.0, 0.0, slope / 0.25), 0.0, 1.0)

    eoi_component = (
        0.5 * out["eoi_trend_gate"].astype(float).to_numpy(dtype=float)
        + 0.5 * out["eoi_level_gate_calibrated"].astype(float).to_numpy(dtype=float)
    )

    latest_re_share = np.clip(out["latest_renewable_share"].astype(float).to_numpy(dtype=float), 0.0, 1.0)
    switching = out["switching_response_re_share_per_year"].astype(float).to_numpy(dtype=float)
    switching_component = np.clip((switching + 0.02) / 0.04, 0.0, 1.0)  # -2pp/yr..+2pp/yr
    renewable_momentum_component = 0.6 * latest_re_share + 0.4 * switching_component

    bsr = out["mean_bsr_demand_to_supply"].astype(float).to_numpy(dtype=float)
    demand_pressure_component = np.clip((bsr - 0.80) / 0.40, 0.0, 1.0)  # scarcity signal around 1.0+

    saving_share = out["mean_compliance_cost_saving_share"].astype(float).to_numpy(dtype=float)
    compliance_saving_component = np.clip(saving_share / 0.50, 0.0, 1.0)

    final_index = (
        _FINAL_INDEX_WEIGHTS["price"] * trend_price_component
        + _FINAL_INDEX_WEIGHTS["eoi"] * eoi_component
        + _FINAL_INDEX_WEIGHTS["renewable"] * renewable_momentum_component
        + _FINAL_INDEX_WEIGHTS["pressure"] * demand_pressure_component
        + _FINAL_INDEX_WEIGHTS["saving"] * compliance_saving_component
    )
    final_index = np.clip(final_index, 0.0, 1.0)

    out["component_price_signal"] = trend_price_component
    out["component_early_warning"] = eoi_component
    out["component_renewable_momentum"] = renewable_momentum_component
    out["component_demand_pressure"] = demand_pressure_component
    out["component_compliance_saving"] = compliance_saving_component
    out["final_tipping_monitor_index"] = final_index
    out["final_tipping_monitor_label"] = np.where(
        final_index >= 0.67,
        "high-opportunity",
        np.where(final_index >= 0.40, "watch", "low-opportunity"),
    )
    return out


def _write_right_panel_outputs(
    summary_df: pd.DataFrame,
    output_dir: Path,
    *,
    aggregate_root: Path | None = None,
    policy_source_mode: Literal["current", "cumulative"] = "current",
    policy_comparison_scope_override: str | None = None,
) -> None:
    """Export compact tipping-study metrics aligned with dashboard right-panel RQ/EOI monitoring."""
    if summary_df.empty:
        return

    has_carbon_market_flag = "carbon_market_enabled" in summary_df.columns
    run_cols = [
        "sample_id",
        "seed",
        "policy_case",
        "demand_growth_level",
        "fuel_price_level",
        "renewable_return_level",
        "learning_level",
        "learning_multiplier",
        "learning_level_label",
        "success",
        "success_raw_tipping",
        "tipping_year",
        "reliability_pass",
        "reliability_skipped",
        "mean_carbon_price_usd_tco2",
        "peak_carbon_price_usd_tco2",
        "effective_compliance_burden_usd_mwh",
        "mean_bsr_demand_to_supply",
        "mean_compliance_cost_saving_share",
        "mean_compliance_cost_saving_usd",
        "carbon_price_slope_usd_tco2_per_year",
        "latest_renewable_share",
        "latest_coal_share",
        "latest_emission_intensity_tco2_mwh",
        "tau_ac_re_share",
        "tau_var_re_share",
        "tau_ac_coal_share",
        "tau_var_coal_share",
        "tau_ac2_coal_share",
        "switching_response_re_share_per_year",
        "emission_intensity_slope_tco2_mwh_per_year",
        "eoi_ac_latest",
        "eoi_var_latest",
        "eoi_ac_max_pre_transition",
        "eoi_var_max_pre_transition",
        "coal_eoi_ac_latest",
        "coal_eoi_var_latest",
        "coal_eoi_ac2_latest",
        "coal_eoi_ac_max_pre_transition",
        "coal_eoi_var_max_pre_transition",
        "coal_eoi_ac2_max_pre_transition",
        "carbon_market_enabled",
    ]
    run_df = summary_df.copy()
    for col in run_cols:
        if col not in run_df.columns:
            run_df[col] = 0.0

    control_df, ets_off_null_source = _collect_eoi_control_rows(run_df, aggregate_root)
    calibration_status = "calibrated"
    if control_df.empty:
        snap = _read_ets_off_null_threshold_snapshot(output_dir, aggregate_root)
        if snap is not None:
            ac_star = float(snap["ac_threshold_calibrated"])
            var_star = float(snap["var_threshold_calibrated"])
            coal_ac_star = float(snap["coal_ac_threshold_calibrated"])
            coal_var_star = float(snap["coal_var_threshold_calibrated"])
            coal_ac2_star = float(snap["coal_ac2_threshold_calibrated"])
            source_note = "fallback_ets_off_null_snapshot"
            calibration_status = "fallback_ets_off_null_snapshot"
        else:
            ac_star = float("nan")
            var_star = float("nan")
            coal_ac_star = float("nan")
            coal_var_star = float("nan")
            coal_ac2_star = float("nan")
            source_note = "unavailable_no_ets_off_null"
            calibration_status = "unavailable_no_ets_off_null"
    else:
        ac_star = float(np.quantile(control_df["eoi_ac_max_pre_transition"].to_numpy(dtype=float), _EOI_CALIBRATION_QUANTILE))
        var_star = float(np.quantile(control_df["eoi_var_max_pre_transition"].to_numpy(dtype=float), _EOI_CALIBRATION_QUANTILE))
        coal_ac_star = float(
            np.quantile(
                control_df["coal_eoi_ac_max_pre_transition"].to_numpy(dtype=float),
                _EOI_CALIBRATION_QUANTILE,
            )
        )
        coal_var_star = float(
            np.quantile(
                control_df["coal_eoi_var_max_pre_transition"].to_numpy(dtype=float),
                _EOI_CALIBRATION_QUANTILE,
            )
        )
        coal_ac2_star = float(
            np.quantile(
                control_df["coal_eoi_ac2_max_pre_transition"].to_numpy(dtype=float),
                _EOI_CALIBRATION_QUANTILE,
            )
        )
        source_note = ets_off_null_source
        calibration_status = "calibrated"

        policy_cases_present = {str(v) for v in run_df["policy_case"].astype(str).unique().tolist()}
        carbon_off = bool(
            has_carbon_market_flag
            and pd.to_numeric(run_df["carbon_market_enabled"], errors="coerce").fillna(1.0).astype(float).le(0.0).all()
        )
        if policy_cases_present == {_EOI_CONTROL_CASE} and carbon_off:
            _write_ets_off_null_threshold_snapshot(
                output_dir=output_dir,
                aggregate_root=aggregate_root,
                ac_star=ac_star,
                var_star=var_star,
                coal_ac_star=coal_ac_star,
                coal_var_star=coal_var_star,
                coal_ac2_star=coal_ac2_star,
                ets_off_null_runs_used=int(len(control_df)),
            )

    threshold_df = pd.DataFrame(
        [
            {
                "ets_off_null_policy_case": _EOI_CONTROL_CASE,
                "calibration_quantile": _EOI_CALIBRATION_QUANTILE,
                "ac_threshold_calibrated": ac_star,
                "var_threshold_calibrated": var_star,
                "coal_ac_threshold_calibrated": coal_ac_star,
                "coal_var_threshold_calibrated": coal_var_star,
                "coal_ac2_threshold_calibrated": coal_ac2_star,
                "tau_gate": _EOI_TAU_GATE,
                "legacy_ac_threshold": float("nan"),
                "legacy_var_threshold": float("nan"),
                "legacy_ac2_threshold": float("nan"),
                "ets_off_null_runs_used": int(len(control_df)),
                "ets_off_null_source": source_note,
                "calibration_status": calibration_status,
                "calibration_basis": "pre_max_ets_off_null_q95",
                "level_gate_basis": "pre_max_scenario",
            }
        ]
    )
    threshold_df.to_csv(output_dir / "right_panel_eoi_thresholds.csv", index=False)
    if not control_df.empty:
        control_df[
            [
                "sample_id",
                "seed",
                "policy_case",
                "success",
                "eoi_ac_max_pre_transition",
                "eoi_var_max_pre_transition",
                "coal_eoi_ac_max_pre_transition",
                "coal_eoi_var_max_pre_transition",
                "coal_eoi_ac2_max_pre_transition",
            ]
        ].to_csv(output_dir / "right_panel_eoi_ets_off_null_distribution.csv", index=False)
        _write_eoi_calibration_graphs(control_df, ac_star=ac_star, var_star=var_star, output_dir=output_dir)

    run_df = _with_eoi_gates(
        run_df,
        ac_star=ac_star,
        var_star=var_star,
        coal_ac_star=coal_ac_star,
        coal_var_star=coal_var_star,
        coal_ac2_star=coal_ac2_star,
    )
    run_df = _with_final_index(run_df)

    run_out = run_df[
        run_cols
        + [
            "eoi_trend_gate",
            "eoi_level_gate_calibrated",
            "legacy_early_warning_flag",
            "early_warning_flag",
            "coal_eoi_trend_gate",
            "coal_eoi_level_gate_calibrated",
            "coal_resilience_loss_flag",
            "tipping_detected_flag",
            "component_price_signal",
            "component_early_warning",
            "component_renewable_momentum",
            "component_demand_pressure",
            "component_compliance_saving",
            "final_tipping_monitor_index",
            "final_tipping_monitor_label",
        ]
    ].copy()
    run_out["ac_threshold_calibrated"] = ac_star
    run_out["var_threshold_calibrated"] = var_star
    run_out["coal_ac_threshold_calibrated"] = coal_ac_star
    run_out["coal_var_threshold_calibrated"] = coal_var_star
    run_out["coal_ac2_threshold_calibrated"] = coal_ac2_star
    run_out["calibration_status"] = calibration_status
    run_out["calibration_basis"] = "pre_max_ets_off_null_q95"
    run_out["level_gate_basis"] = "pre_max_scenario"

    # Human-readable right-panel answers (run level).
    run_out["rightpanel_price_signal_answer"] = np.where(
        run_out["carbon_price_slope_usd_tco2_per_year"].astype(float) > 0.0,
        "Carbon price direction: rising.",
        "Carbon price direction: flat or falling.",
    )
    run_records = cast(list[dict[str, Any]], run_out.to_dict(orient="records"))

    eoi_signal_answers: list[str] = []
    re_momentum_answers: list[str] = []
    bsr_answers: list[str] = []
    compliance_saving_answers: list[str] = []
    rq1_answers: list[str] = []
    rq2_answers: list[str] = []
    rq3_answers: list[str] = []
    final_index_answers: list[str] = []
    for rec in run_records:
        coal_flag = int(_to_float(rec.get("coal_resilience_loss_flag")))
        eoi_signal_answers.append(
            "Early warning signal: "
            + ("Triggered (calibrated two-stage)." if int(_to_float(rec.get("early_warning_flag"))) == 1 else "Not triggered.")
            + " Level gate uses pre-max symmetric basis."
            + f" AC_pre_max={_to_float(rec.get('eoi_ac_max_pre_transition')):.2f} (AC*={ac_star:.2f}),"
            + f" VAR_pre_max={_to_float(rec.get('eoi_var_max_pre_transition')):.4f} (VAR*={var_star:.4f})."
            + " Coal resilience-loss gate: "
            + ("Triggered." if coal_flag == 1 else "Not triggered.")
            + f" Coal AC_pre_max={_to_float(rec.get('coal_eoi_ac_max_pre_transition')):.2f} (AC*={coal_ac_star:.2f}),"
            + f" Coal VAR_pre_max={_to_float(rec.get('coal_eoi_var_max_pre_transition')):.4f} (VAR*={coal_var_star:.4f}),"
            + f" Coal AC2_pre_max={_to_float(rec.get('coal_eoi_ac2_max_pre_transition')):.2f} (AC2*={coal_ac2_star:.2f})."
        )
        re_momentum_answers.append(
            f"Renewable generation momentum: renewable share={_to_float(rec.get('latest_renewable_share'))*100.0:.1f}%"
            + f", switching response={_to_float(rec.get('switching_response_re_share_per_year'))*100.0:+.2f} percentage-points/year."
        )
        bsr_answers.append(
            f"Demand-to-supply pressure ratio: {_to_float(rec.get('mean_bsr_demand_to_supply')):.2f}."
        )
        compliance_saving_answers.append(
            "Compliance cost saving: "
            + f"{_to_float(rec.get('mean_compliance_cost_saving_share'))*100.0:.1f}%"
            + f" | {_to_float(rec.get('mean_compliance_cost_saving_usd'))/1_000_000.0:.2f} MUSD."
        )
        rq1_answers.append(
            "Research question 1 (early opportunities): "
            + (
                "Approaching tipping boundary."
                if int(_to_float(rec.get("early_warning_flag"))) == 1
                else "No strong early-warning signal yet."
            )
            + f" RE tauAC={_to_float(rec.get('tau_ac_re_share')):.2f}, RE tauVAR={_to_float(rec.get('tau_var_re_share')):.2f}."
            + f" Coal tauAC={_to_float(rec.get('tau_ac_coal_share')):.2f},"
            + f" Coal tauVAR={_to_float(rec.get('tau_var_coal_share')):.2f},"
            + f" Coal tauAC2={_to_float(rec.get('tau_ac2_coal_share')):.2f}."
        )
        rq2_answers.append(
            "Research question 2 (evidence and timeline): "
            + (
                f"Tipping event detected from {int(_to_float(rec.get('tipping_year')))}."
                if int(_to_float(rec.get("tipping_detected_flag"))) == 1
                else "No sustained tipping event detected yet."
            )
        )
        rq3_answers.append(
            "Research question 3 (design drivers): "
            + f"mean carbon price={_to_float(rec.get('mean_carbon_price_usd_tco2')):.2f} USD/tCO2, "
            + f"compliance burden={_to_float(rec.get('effective_compliance_burden_usd_mwh')):.3f} USD/MWh, "
            + f"latest RE share={_to_float(rec.get('latest_renewable_share'))*100.0:.1f}%."
        )
        final_index_answers.append(
            "Final tipping monitor index: "
            + f"{_to_float(rec.get('final_tipping_monitor_index')):.3f} "
            + f"({_to_float(rec.get('component_price_signal')):.2f} price, "
            + f"{_to_float(rec.get('component_early_warning')):.2f} warning, "
            + f"{_to_float(rec.get('component_renewable_momentum')):.2f} renewable, "
            + f"{_to_float(rec.get('component_demand_pressure')):.2f} pressure, "
            + f"{_to_float(rec.get('component_compliance_saving')):.2f} saving) "
            + f"-> {str(rec.get('final_tipping_monitor_label', 'watch'))}."
        )

    run_out["rightpanel_eoi_signal_answer"] = eoi_signal_answers
    run_out["rightpanel_re_momentum_answer"] = re_momentum_answers
    run_out["rightpanel_bsr_answer"] = bsr_answers
    run_out["rightpanel_compliance_saving_answer"] = compliance_saving_answers
    run_out["rightpanel_rq1_answer"] = rq1_answers
    run_out["rightpanel_rq2_answer"] = rq2_answers
    run_out["rightpanel_rq3_answer"] = rq3_answers
    run_out["rightpanel_final_index_answer"] = final_index_answers
    run_out["policy_label"] = run_out["policy_case"].astype(str).map(_policy_label).fillna(
        run_out["policy_case"].astype(str)
    )
    run_out.to_csv(output_dir / "right_panel_rq_eoi_by_run.csv", index=False)
    run_out[
        [
            "sample_id",
            "seed",
            "policy_case",
            "policy_label",
            "rightpanel_price_signal_answer",
            "rightpanel_eoi_signal_answer",
            "rightpanel_re_momentum_answer",
            "rightpanel_bsr_answer",
            "rightpanel_compliance_saving_answer",
            "rightpanel_rq1_answer",
            "rightpanel_rq2_answer",
            "rightpanel_rq3_answer",
            "rightpanel_final_index_answer",
        ]
    ].to_csv(output_dir / "right_panel_answers_by_run.csv", index=False)

    policy_source = run_out.copy()
    policy_comparison_scope = "current_series_only"
    use_cumulative_policy = (
        policy_source_mode == "cumulative" and aggregate_root is not None
    )
    if use_cumulative_policy and aggregate_root is not None:
        cumulative_path = aggregate_root / "tipping_run_summary_cumulative.csv"
        if cumulative_path.exists():
            try:
                cumulative_summary = pd.read_csv(cumulative_path)
            except Exception:
                cumulative_summary = pd.DataFrame()
            if not cumulative_summary.empty:
                for col in run_cols:
                    if col not in cumulative_summary.columns:
                        cumulative_summary[col] = 0.0
                cumulative_prepared = _with_eoi_gates(
                    cumulative_summary[run_cols].copy(),
                    ac_star=ac_star,
                    var_star=var_star,
                    coal_ac_star=coal_ac_star,
                    coal_var_star=coal_var_star,
                    coal_ac2_star=coal_ac2_star,
                )
                cumulative_prepared = _with_final_index(cumulative_prepared)
                compare_cols = [
                    col for col in run_out.columns if col in cumulative_prepared.columns
                ]
                policy_source = cumulative_prepared[compare_cols].copy()
                policy_comparison_scope = "cumulative_across_series"
    if policy_comparison_scope_override is not None:
        policy_comparison_scope = str(policy_comparison_scope_override)

    policy_df = (
        policy_source.groupby("policy_case", as_index=False)
        .agg(
            n_runs=("sample_id", "count"),
            n_success_evaluable=("success", "count"),
            success_probability=("success", "mean"),
            median_tipping_year=("tipping_year", _median_positive_tipping_year),
            reliability_pass_rate=("reliability_pass", "mean"),
            reliability_skipped_share=("reliability_skipped", "mean"),
            mean_carbon_price_usd_tco2=("mean_carbon_price_usd_tco2", "mean"),
            mean_compliance_burden_usd_mwh=("effective_compliance_burden_usd_mwh", "mean"),
            mean_bsr_demand_to_supply=("mean_bsr_demand_to_supply", "mean"),
            mean_compliance_cost_saving_share=("mean_compliance_cost_saving_share", "mean"),
            mean_compliance_cost_saving_usd=("mean_compliance_cost_saving_usd", "mean"),
            mean_carbon_price_slope_usd_tco2_per_year=("carbon_price_slope_usd_tco2_per_year", "mean"),
            median_latest_renewable_share=("latest_renewable_share", "median"),
            median_latest_coal_share=("latest_coal_share", "median"),
            mean_latest_emission_intensity_tco2_mwh=("latest_emission_intensity_tco2_mwh", "mean"),
            mean_tau_ac_re_share=("tau_ac_re_share", "mean"),
            mean_tau_var_re_share=("tau_var_re_share", "mean"),
            mean_tau_ac_coal_share=("tau_ac_coal_share", "mean"),
            mean_tau_var_coal_share=("tau_var_coal_share", "mean"),
            mean_tau_ac2_coal_share=("tau_ac2_coal_share", "mean"),
            mean_switching_response=("switching_response_re_share_per_year", "mean"),
            mean_emission_intensity_slope=("emission_intensity_slope_tco2_mwh_per_year", "mean"),
            trend_gate_share=("eoi_trend_gate", "mean"),
            calibrated_level_gate_share=("eoi_level_gate_calibrated", "mean"),
            calibrated_early_warning_share=("early_warning_flag", "mean"),
            coal_trend_gate_share=("coal_eoi_trend_gate", "mean"),
            coal_level_gate_share=("coal_eoi_level_gate_calibrated", "mean"),
            coal_resilience_loss_share=("coal_resilience_loss_flag", "mean"),
            legacy_early_warning_share=("legacy_early_warning_flag", "mean"),
            mean_component_price_signal=("component_price_signal", "mean"),
            mean_component_early_warning=("component_early_warning", "mean"),
            mean_component_renewable_momentum=("component_renewable_momentum", "mean"),
            mean_component_demand_pressure=("component_demand_pressure", "mean"),
            mean_component_compliance_saving=("component_compliance_saving", "mean"),
            mean_final_tipping_monitor_index=("final_tipping_monitor_index", "mean"),
            p50_final_tipping_monitor_index=("final_tipping_monitor_index", "median"),
        )
    )
    policy_df = policy_df.set_index("policy_case").reindex(_POLICY_CASE_ORDER).reset_index()
    if "n_runs" in policy_df.columns:
        policy_df["n_runs"] = policy_df["n_runs"].fillna(0).astype(int)
    if "n_success_evaluable" in policy_df.columns:
        policy_df["n_success_evaluable"] = policy_df["n_success_evaluable"].fillna(0).astype(int)
    zero_run_mask = (
        policy_df["n_runs"].astype(int) <= 0
        if "n_runs" in policy_df.columns
        else pd.Series(False, index=policy_df.index)
    )
    for col in policy_df.columns:
        if col in {"policy_case", "n_runs", "n_success_evaluable"}:
            continue
        policy_df.loc[zero_run_mask, col] = policy_df.loc[zero_run_mask, col].fillna(0.0)
    policy_df["policy_comparison_scope"] = policy_comparison_scope
    policy_df["calibration_basis"] = "pre_max_ets_off_null_q95"
    policy_df["level_gate_basis"] = "pre_max_scenario"
    policy_df["policy_label"] = policy_df["policy_case"].astype(str).map(_policy_label).fillna(
        policy_df["policy_case"].astype(str)
    )
    policy_df.to_csv(output_dir / "right_panel_rq_eoi_by_policy.csv", index=False)
    policy_answers = policy_df.copy()
    policy_answers["rightpanel_price_signal_answer"] = np.where(
        policy_answers["mean_carbon_price_slope_usd_tco2_per_year"].astype(float) > 0.0,
        "Carbon price direction: rising.",
        "Carbon price direction: flat or falling.",
    )
    policy_records = cast(list[dict[str, Any]], policy_answers.to_dict(orient="records"))

    p_eoi_signal_answers: list[str] = []
    p_re_momentum_answers: list[str] = []
    p_bsr_answers: list[str] = []
    p_compliance_saving_answers: list[str] = []
    p_rq1_answers: list[str] = []
    p_rq2_answers: list[str] = []
    p_rq3_answers: list[str] = []
    p_final_index_answers: list[str] = []
    for rec in policy_records:
        n_runs = int(_to_float(rec.get("n_runs")))
        success_prob = _to_float(rec.get("success_probability"))
        success_prob_is_finite = bool(np.isfinite(success_prob))
        reliability_skipped_share = _to_float(rec.get("reliability_skipped_share"))
        if n_runs <= 0:
            p_eoi_signal_answers.append("Early warning signal: no runs yet for this policy case.")
            p_re_momentum_answers.append("Renewable generation momentum: no runs yet for this policy case.")
            p_bsr_answers.append("Demand-to-supply pressure ratio: no runs yet for this policy case.")
            p_compliance_saving_answers.append("Compliance cost saving: no runs yet for this policy case.")
            p_rq1_answers.append("Research question 1 (early opportunities): run this policy case to populate evidence.")
            p_rq2_answers.append("Research question 2 (evidence and timeline): run this policy case to detect tipping timeline.")
            p_rq3_answers.append("Research question 3 (design drivers): run this policy case to estimate design impact.")
            p_final_index_answers.append("Final tipping monitor index: no runs yet for this policy case.")
            continue
        p_eoi_signal_answers.append(
            "Early warning signal: "
            + f"calibrated alerts in {_to_float(rec.get('calibrated_early_warning_share'))*100.0:.1f}% runs "
            + f"(trend gate {_to_float(rec.get('trend_gate_share'))*100.0:.1f}%, "
            + f"level gate pre-max symmetric {_to_float(rec.get('calibrated_level_gate_share'))*100.0:.1f}%). "
            + f"Coal resilience-loss gate in {_to_float(rec.get('coal_resilience_loss_share'))*100.0:.1f}% runs "
            + f"(trend {_to_float(rec.get('coal_trend_gate_share'))*100.0:.1f}%, "
            + f"level pre-max symmetric {_to_float(rec.get('coal_level_gate_share'))*100.0:.1f}%)."
        )
        p_re_momentum_answers.append(
            f"Renewable generation momentum: median latest renewable share={_to_float(rec.get('median_latest_renewable_share'))*100.0:.1f}%"
            + f", mean switching response={_to_float(rec.get('mean_switching_response'))*100.0:+.2f} percentage-points/year."
        )
        p_bsr_answers.append(
            f"Demand-to-supply pressure ratio: {_to_float(rec.get('mean_bsr_demand_to_supply')):.2f}."
        )
        p_compliance_saving_answers.append(
            "Compliance cost saving: "
            + f"{_to_float(rec.get('mean_compliance_cost_saving_share'))*100.0:.1f}%"
            + f" | {_to_float(rec.get('mean_compliance_cost_saving_usd'))/1_000_000.0:.2f} MUSD."
        )
        p_rq1_answers.append(
            "Research question 1 (early opportunities): "
            + (
                "Approaching tipping boundary at policy level."
                if _to_float(rec.get("calibrated_early_warning_share")) >= 0.50
                else "No strong early-warning signal at policy level."
            )
            + f" calibrated alert share={_to_float(rec.get('calibrated_early_warning_share'))*100.0:.1f}%"
            + f", coal resilience-loss share={_to_float(rec.get('coal_resilience_loss_share'))*100.0:.1f}%."
        )
        if not success_prob_is_finite and reliability_skipped_share > 0.0:
            p_rq2_answers.append(
                "Research question 2 (evidence and timeline): "
                "reliability gate skipped in fast mode, so gated success is not evaluated (NaN)."
            )
            p_rq3_answers.append(
                "Research question 3 (design drivers): "
                + "gated success probability=NaN (reliability skipped), "
                + f"mean carbon price={_to_float(rec.get('mean_carbon_price_usd_tco2')):.2f} USD/tCO2, "
                + f"compliance burden={_to_float(rec.get('mean_compliance_burden_usd_mwh')):.3f} USD/MWh."
            )
        else:
            p_rq2_answers.append(
                "Research question 2 (evidence and timeline): "
                + (
                    f"Tipping observed; median tipping year={int(_to_float(rec.get('median_tipping_year')))}."
                    if success_prob > 0.0 and _to_float(rec.get("median_tipping_year")) > 0.0
                    else "No robust tipping event detected."
                )
            )
            p_rq3_answers.append(
                "Research question 3 (design drivers): "
                + f"success probability={success_prob*100.0:.1f}%, "
                + f"mean carbon price={_to_float(rec.get('mean_carbon_price_usd_tco2')):.2f} USD/tCO2, "
                + f"compliance burden={_to_float(rec.get('mean_compliance_burden_usd_mwh')):.3f} USD/MWh."
            )
        p_final_index_answers.append(
            "Final tipping monitor index: "
            + f"mean={_to_float(rec.get('mean_final_tipping_monitor_index')):.3f}, "
            + f"median={_to_float(rec.get('p50_final_tipping_monitor_index')):.3f} "
            + f"({_to_float(rec.get('mean_component_price_signal')):.2f} price, "
            + f"{_to_float(rec.get('mean_component_early_warning')):.2f} warning, "
            + f"{_to_float(rec.get('mean_component_renewable_momentum')):.2f} renewable, "
            + f"{_to_float(rec.get('mean_component_demand_pressure')):.2f} pressure, "
            + f"{_to_float(rec.get('mean_component_compliance_saving')):.2f} saving)."
        )

    policy_answers["rightpanel_eoi_signal_answer"] = p_eoi_signal_answers
    policy_answers["rightpanel_re_momentum_answer"] = p_re_momentum_answers
    policy_answers["rightpanel_bsr_answer"] = p_bsr_answers
    policy_answers["rightpanel_compliance_saving_answer"] = p_compliance_saving_answers
    policy_answers["rightpanel_rq1_answer"] = p_rq1_answers
    policy_answers["rightpanel_rq2_answer"] = p_rq2_answers
    policy_answers["rightpanel_rq3_answer"] = p_rq3_answers
    policy_answers["rightpanel_final_index_answer"] = p_final_index_answers
    policy_answers[
        [
            "policy_case",
            "policy_label",
            "rightpanel_price_signal_answer",
            "rightpanel_eoi_signal_answer",
            "rightpanel_re_momentum_answer",
            "rightpanel_bsr_answer",
            "rightpanel_compliance_saving_answer",
            "rightpanel_rq1_answer",
            "rightpanel_rq2_answer",
            "rightpanel_rq3_answer",
            "rightpanel_final_index_answer",
        ]
    ].to_csv(output_dir / "right_panel_answers_by_policy.csv", index=False)

    md_lines = [
        "# Right Panel Answers (Tipping Study)",
        "",
        f"- ETS-off null policy case for calibration: `{_EOI_CONTROL_CASE}` (`{_policy_label(_EOI_CONTROL_CASE)}`; thesis baseline uses ETS OFF)",
        f"- Calibration quantile: `{_EOI_CALIBRATION_QUANTILE:.2f}`",
        f"- Calibration status: `{calibration_status}` (source: `{source_note}`)",
        f"- Calibrated thresholds: `AC*={ac_star:.3f}`, `VAR*={var_star:.6f}`",
        f"- Coal gate thresholds: `AC*={coal_ac_star:.3f}`, `VAR*={coal_var_star:.6f}`, `AC2*={coal_ac2_star:.3f}`",
        "- Calibration basis: `pre_max_ets_off_null_q95`",
        "- Level-gate basis: `pre_max_scenario` (symmetric pre-max comparison).",
        f"- Policy comparison scope: `{policy_comparison_scope}`",
        "",
    ]
    if calibration_status == "unavailable_no_ets_off_null":
        md_lines.extend(
            [
                "- Note: calibrated EOI thresholds are unavailable because no ETS-off null rows were found and no `right_panel_eoi_ets_off_null_thresholds.csv` snapshot was available.",
                "",
            ]
        )
    sorted_policy_records = cast(
        list[dict[str, Any]],
        policy_answers.sort_values("policy_case").to_dict(orient="records"),
    )
    for rec in sorted_policy_records:
        policy_case_name = str(rec.get("policy_case", "unknown"))
        policy_label_name = str(rec.get("policy_label", _policy_label(policy_case_name)))
        md_lines.extend(
            [
                f"## {policy_label_name} (`{policy_case_name}`)",
                f"- {str(rec.get('rightpanel_price_signal_answer', ''))}",
                f"- {str(rec.get('rightpanel_eoi_signal_answer', ''))}",
                f"- {str(rec.get('rightpanel_re_momentum_answer', ''))}",
                f"- {str(rec.get('rightpanel_bsr_answer', ''))}",
                f"- {str(rec.get('rightpanel_compliance_saving_answer', ''))}",
                f"- {str(rec.get('rightpanel_rq1_answer', ''))}",
                f"- {str(rec.get('rightpanel_rq2_answer', ''))}",
                f"- {str(rec.get('rightpanel_rq3_answer', ''))}",
                f"- {str(rec.get('rightpanel_final_index_answer', ''))}",
                "",
            ]
        )
    (output_dir / "right_panel_answers_summary.md").write_text(
        "\n".join(md_lines),
        encoding="utf-8",
    )

    for col, default_val in [
        ("n_runs", 0),
        ("legacy_early_warning_share", float("nan")),
        ("calibrated_early_warning_share", 0.0),
        ("coal_resilience_loss_share", 0.0),
    ]:
        if col not in policy_df.columns:
            policy_df[col] = default_val

    compare_df = policy_df[
        [
            "policy_case",
            "policy_label",
            "n_runs",
            "legacy_early_warning_share",
            "calibrated_early_warning_share",
            "coal_resilience_loss_share",
        ]
    ].copy()
    compare_df["n_runs"] = compare_df["n_runs"].astype(int)
    compare_df["legacy_early_warning_share"] = compare_df["legacy_early_warning_share"].astype(float)
    compare_df.loc[compare_df["n_runs"] <= 0, "legacy_early_warning_share"] = np.nan
    compare_df["calibrated_early_warning_share"] = compare_df["calibrated_early_warning_share"].astype(float).fillna(0.0)
    compare_df["coal_resilience_loss_share"] = compare_df["coal_resilience_loss_share"].astype(float).fillna(0.0)
    compare_df.to_csv(output_dir / "right_panel_eoi_alert_rate_comparison.csv", index=False)

    mpl: Any = plt
    fig, ax = mpl.subplots(figsize=(8.6, 4.8))
    x = np.arange(len(compare_df), dtype=float)
    width = 0.35
    calibrated_vals = compare_df["calibrated_early_warning_share"].to_numpy(dtype=float)
    coal_vals = compare_df["coal_resilience_loss_share"].to_numpy(dtype=float)
    ax.bar(
        x - (width / 2.0),
        calibrated_vals,
        width,
        label="Calibrated two-stage (pre-max symmetric)",
        color="#F17CB0",
    )
    ax.bar(
        x + (width / 2.0),
        coal_vals,
        width,
        label="Coal resilience-loss gate (pre-max symmetric)",
        color="#60BD68",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(compare_df["policy_label"].astype(str).to_list(), rotation=20, ha="right")
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Alert share across runs")
    ax.set_title("EOI Alert Rates by Policy Case (Pre-Max Symmetric Level Gate)")
    for idx, runs in enumerate(compare_df["n_runs"].to_numpy(dtype=int)):
        ax.text(x[idx], 0.98, f"n={runs}", ha="center", va="top", fontsize=8, color="#455A64")
    if int(compare_df["n_runs"].min()) < 5:
        ax.text(
            0.98,
            0.98,
            "Low runs/case can hide alert-rate differences.",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8,
            color="#6D4C41",
        )
    if np.allclose(calibrated_vals + coal_vals, 0.0):
        ax.text(
            0.02,
            0.08,
            "All alert rates are 0. This usually means no detected warning windows\n"
            "or too few runs/variation for detection.",
            transform=ax.transAxes,
            fontsize=8,
            color="#455A64",
            bbox={"facecolor": "#FFFDE7", "edgecolor": "#9E9D24", "alpha": 0.9},
        )
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.2, axis="y")
    fig.tight_layout()
    _save_figure_with_run_label(fig, output_dir, "fig_eoi_alert_rate_comparison.png")
    mpl.close(fig)


def _run_single_tipping_task(
    *,
    base_config: ModelConfig,
    sample_idx: int,
    run_seed: int,
    case_name: str,
    demand_mult: float,
    fuel_mult: float,
    return_mult: float,
    learning_mult: float,
    learning_name: str,
    eoi_window: int,
    collect_yearly: bool,
    fast_mode_skip_reliability: bool,
    fast_mode_skip_detailed_market_records: bool,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Run one (sample, seed, policy-case) experiment and return run summary + yearly rows."""
    case_cfg = _policy_case_config(base_config, case_name)
    cfg: ModelConfig = replace(
        case_cfg,
        start_year=_TIPPING_START_YEAR,
        final_year=_TIPPING_FINAL_YEAR,
        rng_seed=run_seed,
        market_rng_seed=run_seed,
        demand_growth_multiplier=demand_mult,
        fuel_price_multiplier=fuel_mult,
        renewable_return_multiplier=return_mult,
        technology_learning_multiplier=learning_mult,
        skip_reliability_recording=fast_mode_skip_reliability,
        skip_detailed_market_records=fast_mode_skip_detailed_market_records,
    )
    from .model import CarbonTippingABMModel

    model = CarbonTippingABMModel(cfg)
    while model.year <= model.final_year:
        model.step()

    nat_rows = sorted(
        (row for row in model.national_output_rows if _to_float(row.get("year")) > 0),
        key=lambda r: int(_to_float(r.get("year"))),
    )
    nat_by_year = {
        int(_to_float(row.get("year"))): row
        for row in nat_rows
    }
    years = [int(_to_float(r.get("year"))) for r in nat_rows]
    re_share = [_renewable_share(r) for r in nat_rows]
    coal_share = [_coal_share(r) for r in nat_rows]
    emissions = [_to_float(r.get("Emissions from power plant operations (kg CO2e)")) for r in nat_rows]
    compact_rows = sorted(
        (row for row in model.compact_summary_rows if _to_float(row.get("year")) > 0),
        key=lambda r: int(_to_float(r.get("year"))),
    )
    compact_by_year = {
        int(_to_float(row.get("year"))): row
        for row in compact_rows
    }
    policy_start_year = int(base_config.policy_start_year)

    yearly_rows: list[dict[str, Any]] = []
    carbon_prices_yearly: list[float] = []
    emission_intensity_yearly: list[float] = []
    compliance_cost_actual_yearly: list[float] = []
    total_production_gwh_yearly: list[float] = []
    generation_cost_usd_mwh_yearly: list[float] = []
    bsr_yearly: list[float] = []
    compliance_saving_share_yearly: list[float] = []
    compliance_saving_usd_yearly: list[float] = []
    if collect_yearly:
        for y, r_share, c_share, em in zip(years, re_share, coal_share, emissions):
            nat_row = nat_by_year.get(y, {})
            compact = compact_by_year.get(y, {})
            total_prod_gwh = _to_float(
                compact.get("total_production_gwh", _to_float(nat_row.get("Electricity production (GWh)")))
            )
            carbon_price = _to_float(
                compact.get(
                    "carbon_price_usd_tco2",
                    _to_float(
                        nat_row.get(
                            "Carbon market price (USD/tCO2)",
                            nat_row.get("carbon_price_usd_tco2", 0.0),
                        )
                    ),
                )
            )
            unfulfilled_share = _to_float(compact.get("unfulfilled_share"))
            if unfulfilled_share <= 0.0 and total_prod_gwh > 0.0:
                unfulfilled_gwh = _to_float(
                    compact.get(
                        "unfulfilled_demand_gwh",
                        _to_float(nat_row.get("Unfulfilled demand (GWh)", 0.0)),
                    )
                )
                unfulfilled_share = max(0.0, unfulfilled_gwh / total_prod_gwh)
            bsr = _to_float(compact.get("bsr_demand_to_supply", nat_row.get("bsr_demand_to_supply", 0.0)))
            emission_intensity = _to_float(
                compact.get(
                    "ops_emission_intensity_tco2_mwh",
                    _to_float(nat_row.get("Operational emission intensity (tCO2/MWh)", 0.0)),
                )
            )
            compliance_cost_actual_usd = _to_float(compact.get("compliance_cost_actual_usd", 0.0))
            compliance_saving_share = _to_float(compact.get("compliance_cost_saving_share", 0.0))
            compliance_saving_usd = _to_float(compact.get("compliance_cost_saving_usd", 0.0))
            generation_cost_usd_mwh = _to_float(compact.get("average_cost_usd_mwh", 0.0))
            carbon_prices_yearly.append(carbon_price)
            emission_intensity_yearly.append(emission_intensity)
            compliance_cost_actual_yearly.append(compliance_cost_actual_usd)
            total_production_gwh_yearly.append(total_prod_gwh)
            generation_cost_usd_mwh_yearly.append(generation_cost_usd_mwh)
            bsr_yearly.append(bsr)
            compliance_saving_share_yearly.append(compliance_saving_share)
            compliance_saving_usd_yearly.append(compliance_saving_usd)
            yearly_rows.append(
                {
                    "sample_id": sample_idx,
                    "seed": run_seed,
                    "policy_case": case_name,
                    "year": y,
                    "renewable_share": r_share,
                    "coal_share": c_share,
                    "ops_emission_kg": em,
                    "ops_emission_intensity_tco2_mwh": emission_intensity,
                    "carbon_price_usd_tco2": carbon_price,
                    "unfulfilled_share": unfulfilled_share,
                    "bsr_demand_to_supply": bsr,
                    "compliance_cost_actual_usd": compliance_cost_actual_usd,
                    "compliance_cost_saving_share": compliance_saving_share,
                    "compliance_cost_saving_usd": compliance_saving_usd,
                    "total_production_gwh": total_prod_gwh,
                    "generation_cost_usd_mwh": generation_cost_usd_mwh,
                    "policy_active": 1 if y >= policy_start_year else 0,
                    "demand_growth_level": demand_mult,
                    "fuel_price_level": fuel_mult,
                    "renewable_return_level": return_mult,
                    "learning_level": learning_name,
                    "learning_multiplier": learning_mult,
                }
            )
    else:
        for y, r in zip(years, nat_rows):
            compact = compact_by_year.get(y, {})
            carbon_prices_yearly.append(
                _to_float(
                    compact.get(
                        "carbon_price_usd_tco2",
                        _to_float(r.get("Carbon market price (USD/tCO2)", r.get("carbon_price_usd_tco2", 0.0))),
                    )
                )
            )
            emission_intensity_yearly.append(
                _to_float(
                    compact.get(
                        "ops_emission_intensity_tco2_mwh",
                        _to_float(r.get("Operational emission intensity (tCO2/MWh)", 0.0)),
                    )
                )
            )
            compliance_cost_actual_yearly.append(_to_float(compact.get("compliance_cost_actual_usd", 0.0)))
            total_production_gwh_yearly.append(
                _to_float(compact.get("total_production_gwh", _to_float(r.get("Electricity production (GWh)"))))
            )
            generation_cost_usd_mwh_yearly.append(_to_float(compact.get("average_cost_usd_mwh", 0.0)))
            bsr_yearly.append(_to_float(compact.get("bsr_demand_to_supply", r.get("bsr_demand_to_supply", 0.0))))
            compliance_saving_share_yearly.append(_to_float(compact.get("compliance_cost_saving_share", 0.0)))
            compliance_saving_usd_yearly.append(_to_float(compact.get("compliance_cost_saving_usd", 0.0)))

    policy_mask = np.asarray([int(y >= policy_start_year) for y in years], dtype=int)
    prices_arr = np.asarray(carbon_prices_yearly, dtype=float)
    if prices_arr.size == 0:
        prices_arr = np.zeros(len(years), dtype=float)
    intensity_slope = _rolling_linear_slope(years, emission_intensity_yearly, window=5)
    if len(re_share) > 1:
        re_diff = np.diff(np.asarray(re_share, dtype=float))
        diff_years = np.asarray(years[1:], dtype=int)
        policy_diff = re_diff[diff_years >= policy_start_year]
        switching_response = (
            float(np.mean(policy_diff))
            if policy_diff.size > 0
            else float(np.mean(re_diff))
        )
    else:
        switching_response = 0.0
    policy_prices = prices_arr[policy_mask == 1]
    mean_carbon_price = float(np.mean(policy_prices)) if policy_prices.size > 0 else float(np.mean(prices_arr))
    peak_carbon_price = float(np.max(policy_prices)) if policy_prices.size > 0 else float(np.max(prices_arr))
    max_carbon_price_policy = peak_carbon_price
    years_arr = np.asarray(years, dtype=float)
    policy_years_arr = years_arr[policy_mask == 1] if policy_mask.size == years_arr.size else np.asarray([], dtype=float)
    emission_kg_arr = np.asarray(emissions, dtype=float)
    gen_cost_arr = np.asarray(generation_cost_usd_mwh_yearly, dtype=float)
    intensity_arr = np.asarray(emission_intensity_yearly, dtype=float)
    policy_emission_kg = emission_kg_arr[policy_mask == 1] if policy_mask.size == emission_kg_arr.size else emission_kg_arr
    policy_intensity_arr = intensity_arr[policy_mask == 1] if policy_mask.size == intensity_arr.size else intensity_arr
    policy_gen_cost_arr = gen_cost_arr[policy_mask == 1] if policy_mask.size == gen_cost_arr.size else gen_cost_arr
    mean_ops_emission_kg_policy = float(np.mean(policy_emission_kg)) if policy_emission_kg.size > 0 else 0.0
    mean_ops_emission_intensity_policy = (
        float(np.mean(policy_intensity_arr)) if policy_intensity_arr.size > 0 else 0.0
    )
    max_ops_emission_intensity_policy = (
        float(np.max(policy_intensity_arr)) if policy_intensity_arr.size > 0 else 0.0
    )
    mean_generation_cost_usd_mwh_policy = (
        float(np.mean(policy_gen_cost_arr)) if policy_gen_cost_arr.size > 0 else 0.0
    )
    price_trajectory_auc_policy = (
        _safe_auc(policy_years_arr, policy_prices) if policy_prices.size == policy_years_arr.size else 0.0
    )
    emission_intensity_auc_policy = (
        _safe_auc(policy_years_arr, policy_intensity_arr)
        if policy_intensity_arr.size == policy_years_arr.size
        else 0.0
    )
    generation_cost_auc_policy = (
        _safe_auc(policy_years_arr, policy_gen_cost_arr)
        if policy_gen_cost_arr.size == policy_years_arr.size
        else 0.0
    )
    compliance_arr = np.asarray(compliance_cost_actual_yearly, dtype=float)
    prod_arr_mwh = np.asarray(total_production_gwh_yearly, dtype=float) * 1000.0
    bsr_arr = np.asarray(bsr_yearly, dtype=float)
    saving_share_arr = np.asarray(compliance_saving_share_yearly, dtype=float)
    saving_usd_arr = np.asarray(compliance_saving_usd_yearly, dtype=float)
    if policy_mask.size == compliance_arr.size:
        compliance_arr = compliance_arr[policy_mask == 1]
        prod_arr_mwh = prod_arr_mwh[policy_mask == 1]
        bsr_arr = bsr_arr[policy_mask == 1]
        saving_share_arr = saving_share_arr[policy_mask == 1]
        saving_usd_arr = saving_usd_arr[policy_mask == 1]
    total_comp_cost = float(np.sum(compliance_arr))
    total_prod_mwh = float(np.sum(prod_arr_mwh))
    compliance_burden_usd_mwh = (total_comp_cost / total_prod_mwh) if total_prod_mwh > 0.0 else 0.0
    mean_bsr = float(np.mean(bsr_arr)) if bsr_arr.size > 0 else 0.0
    mean_saving_share = float(np.mean(saving_share_arr)) if saving_share_arr.size > 0 else 0.0
    mean_saving_usd = float(np.mean(saving_usd_arr)) if saving_usd_arr.size > 0 else 0.0
    carbon_price_slope = (
        float(np.polyfit(np.asarray(years, dtype=float), prices_arr, 1)[0])
        if len(years) > 1 and prices_arr.size == len(years)
        else 0.0
    )
    tipping_year = _first_sustained_threshold_year(years, re_share, threshold=0.50, run_length=3)
    carbon_price_at_tipping_year, carbon_price_at_tipping_year_available = _series_value_at_year(
        years,
        carbon_prices_yearly,
        tipping_year,
    )
    re_gradient_pre_tip_5y, re_grad_start, re_grad_end, re_grad_fallback = _re_gradient_pre_tipping_window(
        years,
        re_share,
        policy_start_year,
        tipping_year,
    )
    latest_re_share = float(re_share[-1]) if len(re_share) > 0 else 0.0
    latest_coal_share = float(coal_share[-1]) if len(coal_share) > 0 else 0.0
    latest_emission_intensity = (
        float(emission_intensity_yearly[-1]) if len(emission_intensity_yearly) > 0 else 0.0
    )
    tipping_detected = tipping_year is not None
    reliability_skipped = bool(cfg.skip_reliability_recording)
    reliability_diag = _reliability_diagnostics(model.reliability_rows) if not reliability_skipped else {
        "reliability_gate_mode": "skipped",
        "reliability_checks_total": 0,
        "reliability_fail_rows": 0,
        "reliability_pass_share_rows": float("nan"),
        "reliability_fail_region_count": 0,
        "reliability_fail_regions": "",
        "reliability_fail_region_names": "",
        "reliability_fail_year_count": 0,
        "reliability_fail_years": "",
        "reliability_lolp_fail_rows": 0,
        "reliability_n_minus_1_fail_rows": 0,
        "reliability_worst_rm_post_percent": float("nan"),
        "reliability_worst_region_code": 0,
        "reliability_worst_region_name": "",
        "reliability_worst_year": 0,
    }
    rel_pass: bool | None = None if reliability_skipped else _reliability_pass(model)
    if reliability_skipped:
        success = float("nan")
        rel_pass_value = float("nan")
    else:
        success = 1.0 if (tipping_detected and bool(rel_pass)) else 0.0
        rel_pass_value = 1.0 if bool(rel_pass) else 0.0

    tau_ac_re, tau_var_re = _rolling_eoi(years, re_share, eoi_window)
    tau_ac_coal, tau_var_coal = _rolling_eoi(years, coal_share, eoi_window)
    tau_ac_em, tau_var_em = _rolling_eoi(years, emissions, eoi_window)
    coal_t2, coal_ac2_series = _rolling_ac2_components(years, coal_share, eoi_window)
    tau_ac2_coal = _kendall_tau_trend(coal_t2, coal_ac2_series)
    re_t, re_ac_series, re_var_series = _rolling_eoi_components(years, re_share, eoi_window)
    coal_t, coal_ac_series, coal_var_series = _rolling_eoi_components(years, coal_share, eoi_window)
    if re_ac_series.size > 0:
        eoi_ac_latest = float(re_ac_series[-1])
        eoi_var_latest = float(re_var_series[-1])
    else:
        eoi_ac_latest = 0.0
        eoi_var_latest = 0.0
    if coal_ac_series.size > 0:
        coal_eoi_ac_latest = float(coal_ac_series[-1])
        coal_eoi_var_latest = float(coal_var_series[-1])
    else:
        coal_eoi_ac_latest = 0.0
        coal_eoi_var_latest = 0.0
    if coal_ac2_series.size > 0:
        coal_eoi_ac2_latest = float(coal_ac2_series[-1])
    else:
        coal_eoi_ac2_latest = 0.0
    if tipping_year is not None and re_t.size > 0:
        pre_mask = re_t < float(tipping_year)
        if not np.any(pre_mask):
            pre_mask = np.ones_like(re_t, dtype=bool)
    elif re_t.size > 0:
        pre_mask = np.ones_like(re_t, dtype=bool)
    else:
        pre_mask = np.zeros(0, dtype=bool)
    if re_ac_series.size > 0 and pre_mask.size == re_ac_series.size and np.any(pre_mask):
        eoi_ac_max_pre = float(np.max(re_ac_series[pre_mask]))
        eoi_var_max_pre = float(np.max(re_var_series[pre_mask]))
    elif re_ac_series.size > 0:
        eoi_ac_max_pre = float(np.max(re_ac_series))
        eoi_var_max_pre = float(np.max(re_var_series))
    else:
        eoi_ac_max_pre = 0.0
        eoi_var_max_pre = 0.0

    if tipping_year is not None and coal_t.size > 0:
        coal_pre_mask = coal_t < float(tipping_year)
        if not np.any(coal_pre_mask):
            coal_pre_mask = np.ones_like(coal_t, dtype=bool)
    elif coal_t.size > 0:
        coal_pre_mask = np.ones_like(coal_t, dtype=bool)
    else:
        coal_pre_mask = np.zeros(0, dtype=bool)
    if coal_ac_series.size > 0 and coal_pre_mask.size == coal_ac_series.size and np.any(coal_pre_mask):
        coal_eoi_ac_max_pre = float(np.max(coal_ac_series[coal_pre_mask]))
        coal_eoi_var_max_pre = float(np.max(coal_var_series[coal_pre_mask]))
    elif coal_ac_series.size > 0:
        coal_eoi_ac_max_pre = float(np.max(coal_ac_series))
        coal_eoi_var_max_pre = float(np.max(coal_var_series))
    else:
        coal_eoi_ac_max_pre = 0.0
        coal_eoi_var_max_pre = 0.0

    if tipping_year is not None and coal_t2.size > 0:
        coal_pre_mask_ac2 = coal_t2 < float(tipping_year)
        if not np.any(coal_pre_mask_ac2):
            coal_pre_mask_ac2 = np.ones_like(coal_t2, dtype=bool)
    elif coal_t2.size > 0:
        coal_pre_mask_ac2 = np.ones_like(coal_t2, dtype=bool)
    else:
        coal_pre_mask_ac2 = np.zeros(0, dtype=bool)
    if coal_ac2_series.size > 0 and coal_pre_mask_ac2.size == coal_ac2_series.size and np.any(coal_pre_mask_ac2):
        coal_eoi_ac2_max_pre = float(np.max(coal_ac2_series[coal_pre_mask_ac2]))
    elif coal_ac2_series.size > 0:
        coal_eoi_ac2_max_pre = float(np.max(coal_ac2_series))
    else:
        coal_eoi_ac2_max_pre = 0.0

    summary_row: dict[str, Any] = {
        "sample_id": sample_idx,
        "seed": run_seed,
        "policy_case": case_name,
        "demand_growth_level": demand_mult,
        "fuel_price_level": fuel_mult,
        "renewable_return_level": return_mult,
        "learning_level": learning_name,
        "learning_multiplier": learning_mult,
        "learning_level_label": f"{learning_name} ({learning_mult:.2f}x)",
        "success": success,
        "success_raw_tipping": 1 if tipping_detected else 0,
        "tipping_year": tipping_year if tipping_year is not None else 0,
        "reliability_pass": rel_pass_value,
        "reliability_skipped": 1 if reliability_skipped else 0,
        "carbon_market_enabled": 1 if bool(model.enable_carbon_market) else 0,
        "tau_ac_re_share": tau_ac_re,
        "tau_var_re_share": tau_var_re,
        "tau_ac_coal_share": tau_ac_coal,
        "tau_var_coal_share": tau_var_coal,
        "tau_ac2_coal_share": tau_ac2_coal,
        "tau_ac_emission": tau_ac_em,
        "tau_var_emission": tau_var_em,
        "eoi_ac_latest": eoi_ac_latest,
        "eoi_var_latest": eoi_var_latest,
        "eoi_ac_max_pre_transition": eoi_ac_max_pre,
        "eoi_var_max_pre_transition": eoi_var_max_pre,
        "coal_eoi_ac_latest": coal_eoi_ac_latest,
        "coal_eoi_var_latest": coal_eoi_var_latest,
        "coal_eoi_ac2_latest": coal_eoi_ac2_latest,
        "coal_eoi_ac_max_pre_transition": coal_eoi_ac_max_pre,
        "coal_eoi_var_max_pre_transition": coal_eoi_var_max_pre,
        "coal_eoi_ac2_max_pre_transition": coal_eoi_ac2_max_pre,
        "carbon_pressure_proxy_usd_tco2": mean_carbon_price,
        "mean_carbon_price_usd_tco2": mean_carbon_price,
        "mean_carbon_price_usd_tco2_policy": mean_carbon_price,
        "peak_carbon_price_usd_tco2": peak_carbon_price,
        "max_carbon_price_usd_tco2_policy": max_carbon_price_policy,
        "carbon_price_at_tipping_year_usd_tco2": carbon_price_at_tipping_year,
        "carbon_price_at_tipping_year_available_flag": carbon_price_at_tipping_year_available,
        "price_trajectory_auc_policy": price_trajectory_auc_policy,
        "effective_compliance_burden_usd_mwh": compliance_burden_usd_mwh,
        "mean_bsr_demand_to_supply": mean_bsr,
        "mean_bsr_demand_to_supply_policy": mean_bsr,
        "mean_compliance_cost_saving_share": mean_saving_share,
        "mean_compliance_cost_saving_usd": mean_saving_usd,
        "carbon_price_slope_usd_tco2_per_year": carbon_price_slope,
        "mean_ops_emission_kg_policy": mean_ops_emission_kg_policy,
        "mean_ops_emission_intensity_tco2_mwh_policy": mean_ops_emission_intensity_policy,
        "max_ops_emission_intensity_tco2_mwh_policy": max_ops_emission_intensity_policy,
        "emission_intensity_auc_policy": emission_intensity_auc_policy,
        "mean_generation_cost_usd_mwh_policy": mean_generation_cost_usd_mwh_policy,
        "generation_cost_auc_policy": generation_cost_auc_policy,
        "re_gradient_pre_tipping_5y": re_gradient_pre_tip_5y,
        "re_gradient_window_start_year": re_grad_start,
        "re_gradient_window_end_year": re_grad_end,
        "re_gradient_window_fallback_flag": re_grad_fallback,
        "latest_renewable_share": latest_re_share,
        "latest_coal_share": latest_coal_share,
        "latest_emission_intensity_tco2_mwh": latest_emission_intensity,
        "switching_response_re_share_per_year": switching_response,
        "emission_intensity_slope_tco2_mwh_per_year": intensity_slope,
        "mean_final_tipping_monitor_index": float("nan"),
        **reliability_diag,
    }

    reliability_rows_out: list[dict[str, Any]] = []
    if collect_yearly and model.reliability_rows:
        for row in model.reliability_rows:
            out_row = dict(row)
            status = str(out_row.get("reserve_margin_post_status", "")).lower()
            out_row["sample_id"] = sample_idx
            out_row["seed"] = run_seed
            out_row["policy_case"] = case_name
            out_row["rm_gate_fail"] = 1 if status.startswith("below") else 0
            reliability_rows_out.append(out_row)

    model.regional_output_rows.clear()
    model.national_output_rows.clear()
    model.compact_summary_rows.clear()
    model.carbon_ledger_rows.clear()
    model.compliance_rows.clear()
    model.free_allocation_rows.clear()
    model.carbon_credit_rows.clear()
    model.reliability_rows.clear()
    del model
    gc.collect()

    return summary_row, yearly_rows, reliability_rows_out


def _failed_tipping_summary(task: dict[str, Any], error_message: str) -> dict[str, Any]:
    """Build a zeroed summary row so failed tasks don't abort the full study batch."""
    skip_reliability = bool(task.get("skip_reliability", False))
    success_val: float = float("nan") if skip_reliability else 0.0
    reliability_pass_val: float = float("nan") if skip_reliability else 0.0
    return {
        "sample_id": int(task["sample_idx"]),
        "seed": int(task["run_seed"]),
        "policy_case": str(task["case_name"]),
        "demand_growth_level": _to_float(task["demand_mult"]),
        "fuel_price_level": _to_float(task["fuel_mult"]),
        "renewable_return_level": _to_float(task["return_mult"]),
        "learning_level": str(task["learning_name"]),
        "learning_multiplier": _to_float(task["learning_mult"]),
        "learning_level_label": str(task["learning_label"]),
        "success": success_val,
        "success_raw_tipping": 0,
        "tipping_year": 0,
        "reliability_pass": reliability_pass_val,
        "reliability_skipped": 1 if skip_reliability else 0,
        "tau_ac_re_share": 0.0,
        "tau_var_re_share": 0.0,
        "tau_ac_coal_share": 0.0,
        "tau_var_coal_share": 0.0,
        "tau_ac2_coal_share": 0.0,
        "tau_ac_emission": 0.0,
        "tau_var_emission": 0.0,
        "eoi_ac_latest": 0.0,
        "eoi_var_latest": 0.0,
        "eoi_ac_max_pre_transition": 0.0,
        "eoi_var_max_pre_transition": 0.0,
        "coal_eoi_ac_latest": 0.0,
        "coal_eoi_var_latest": 0.0,
        "coal_eoi_ac2_latest": 0.0,
        "coal_eoi_ac_max_pre_transition": 0.0,
        "coal_eoi_var_max_pre_transition": 0.0,
        "coal_eoi_ac2_max_pre_transition": 0.0,
        "carbon_pressure_proxy_usd_tco2": 0.0,
        "mean_carbon_price_usd_tco2": 0.0,
        "mean_carbon_price_usd_tco2_policy": 0.0,
        "peak_carbon_price_usd_tco2": 0.0,
        "max_carbon_price_usd_tco2_policy": 0.0,
        "carbon_price_at_tipping_year_usd_tco2": float("nan"),
        "carbon_price_at_tipping_year_available_flag": 0,
        "price_trajectory_auc_policy": 0.0,
        "effective_compliance_burden_usd_mwh": 0.0,
        "mean_bsr_demand_to_supply": 0.0,
        "mean_bsr_demand_to_supply_policy": 0.0,
        "mean_compliance_cost_saving_share": 0.0,
        "mean_compliance_cost_saving_usd": 0.0,
        "carbon_price_slope_usd_tco2_per_year": 0.0,
        "mean_ops_emission_kg_policy": 0.0,
        "mean_ops_emission_intensity_tco2_mwh_policy": 0.0,
        "max_ops_emission_intensity_tco2_mwh_policy": 0.0,
        "emission_intensity_auc_policy": 0.0,
        "mean_generation_cost_usd_mwh_policy": 0.0,
        "generation_cost_auc_policy": 0.0,
        "re_gradient_pre_tipping_5y": 0.0,
        "re_gradient_window_start_year": 0,
        "re_gradient_window_end_year": 0,
        "re_gradient_window_fallback_flag": 1,
        "latest_renewable_share": 0.0,
        "latest_coal_share": 0.0,
        "latest_emission_intensity_tco2_mwh": 0.0,
        "switching_response_re_share_per_year": 0.0,
        "emission_intensity_slope_tco2_mwh_per_year": 0.0,
        "mean_final_tipping_monitor_index": float("nan"),
        "reliability_gate_mode": "skipped" if skip_reliability else "strict_any_region_below_rm",
        "reliability_checks_total": 0,
        "reliability_fail_rows": 0,
        "reliability_pass_share_rows": float("nan") if skip_reliability else 0.0,
        "reliability_fail_region_count": 0,
        "reliability_fail_regions": "",
        "reliability_fail_region_names": "",
        "reliability_fail_year_count": 0,
        "reliability_fail_years": "",
        "reliability_lolp_fail_rows": 0,
        "reliability_n_minus_1_fail_rows": 0,
        "reliability_worst_rm_post_percent": float("nan") if skip_reliability else 0.0,
        "reliability_worst_region_code": 0,
        "reliability_worst_region_name": "",
        "reliability_worst_year": 0,
        "run_error_message": str(error_message),
    }


def run_tipping_study(
    *,
    base_config: ModelConfig,
    output_dir: Path,
    lhs_samples: int = 60,
    seeds_per_sample: int = 10,
    eoi_window: int = 5,
    active_uncertainties: list[str] | None = None,
    policy_cases: list[str] | None = None,
    export_outputs: bool = True,
    parallel_workers: int = 1,
    fast_mode_skip_reliability: bool = False,
    fast_mode_skip_detailed_market_records: bool = False,
    aggregate_root: Path | None = None,
    worker_max_tasks_per_child: int = 6,
    max_queued_futures_per_worker: int = 2,
    right_panel_only: bool = False,
    right_panel_policy_scope: Literal["current", "cumulative"] = "current",
) -> None:
    """Run the full tipping-study batch, then export summary tables and report figures."""
    output_dir.mkdir(parents=True, exist_ok=True)
    if right_panel_policy_scope not in {"current", "cumulative"}:
        raise ValueError(
            "right_panel_policy_scope must be 'current' or 'cumulative'."
        )

    rng = np.random.default_rng(base_config.rng_seed)
    lhs = _latin_hypercube(lhs_samples, 4, rng)

    demand_levels = list(_UNCERTAINTY_LEVELS)
    fuel_levels = list(_UNCERTAINTY_LEVELS)
    return_levels = list(_UNCERTAINTY_LEVELS)
    learning_levels = list(_LEARNING_LEVELS)
    learning_names = list(_LEARNING_NAMES)

    case_names = policy_cases or [
        "no_psam_weak_benchmark",
        "strong_benchmark_only",
        "psam_only",
        "strong_benchmark_psam",
    ]
    active = set(
        ["demand_growth", "fuel_price", "renewable_return", "learning"]
        if active_uncertainties is None
        else active_uncertainties
    )
    collect_yearly = bool(export_outputs) and (not right_panel_only)

    summary_rows: list[dict[str, Any]] = []
    yearly_rows: list[dict[str, Any]] = []
    reliability_rows: list[dict[str, Any]] = []

    _write_tipping_parameter_documentation(
        output_dir=output_dir,
        base_config=base_config,
        case_names=case_names,
        active_uncertainties=active,
        lhs_samples=lhs_samples,
        seeds_per_sample=seeds_per_sample,
        eoi_window=eoi_window,
        parallel_workers=parallel_workers,
        fast_mode_skip_reliability=fast_mode_skip_reliability,
        fast_mode_skip_detailed_market_records=fast_mode_skip_detailed_market_records,
        worker_max_tasks_per_child=worker_max_tasks_per_child,
        max_queued_futures_per_worker=max_queued_futures_per_worker,
        export_outputs=export_outputs,
        right_panel_only=right_panel_only,
        right_panel_policy_scope=right_panel_policy_scope,
    )

    tasks: list[dict[str, Any]] = []
    for sample_idx in range(lhs_samples):
        lvl_idx = np.minimum((lhs[sample_idx] * 3).astype(int), 2)
        demand_mult = demand_levels[int(lvl_idx[0])] if "demand_growth" in active else 1.0
        fuel_mult = fuel_levels[int(lvl_idx[1])] if "fuel_price" in active else 1.0
        return_mult = return_levels[int(lvl_idx[2])] if "renewable_return" in active else 1.0
        learn_idx = int(lvl_idx[3])
        learning_mult = learning_levels[learn_idx] if "learning" in active else 1.0
        learning_name = learning_names[learn_idx] if "learning" in active else "central"
        learning_label = f"{learning_name} ({learning_mult:.2f}x)"

        for seed_idx in range(seeds_per_sample):
            run_seed = int(base_config.rng_seed + sample_idx * 100 + seed_idx)
            for case_name in case_names:
                tasks.append(
                    {
                        "sample_idx": sample_idx,
                        "seed_idx": seed_idx,
                        "run_seed": run_seed,
                        "case_name": case_name,
                        "demand_mult": demand_mult,
                        "fuel_mult": fuel_mult,
                        "return_mult": return_mult,
                        "learning_mult": learning_mult,
                        "learning_name": learning_name,
                        "learning_label": learning_label,
                        "skip_reliability": bool(fast_mode_skip_reliability),
                    }
                )

    _write_tipping_design_matrix(
        output_dir=output_dir,
        tasks=tasks,
        lhs_samples=lhs_samples,
        seeds_per_sample=seeds_per_sample,
    )

    total_runs = max(1, len(tasks))
    run_counter = 0
    requested_worker_count = max(1, int(parallel_workers))
    worker_count = min(4, requested_worker_count)
    if worker_count != requested_worker_count:
        print(
            f"[INFO] Worker count capped from {requested_worker_count} to {worker_count} for stability.",
            flush=True,
        )
    launched_counter = 0

    def _task_suffix(task: dict[str, Any]) -> str:
        return (
            f"sample={int(task['sample_idx']) + 1}/{lhs_samples} "
            f"seed={int(task['seed_idx']) + 1}/{seeds_per_sample} "
            f"case={task['case_name']}"
        )

    def _announce_task_launch(task: dict[str, Any]) -> None:
        nonlocal launched_counter
        launched_counter += 1
        print(
            f"[RUNNING] {launched_counter}/{total_runs} {_task_suffix(task)}",
            flush=True,
        )

    def _submit_task(exe: ProcessPoolExecutor, task: dict[str, Any]) -> Any:
        return exe.submit(
            _run_single_tipping_task,
            base_config=base_config,
            sample_idx=int(task["sample_idx"]),
            run_seed=int(task["run_seed"]),
            case_name=str(task["case_name"]),
            demand_mult=_to_float(task["demand_mult"]),
            fuel_mult=_to_float(task["fuel_mult"]),
            return_mult=_to_float(task["return_mult"]),
            learning_mult=_to_float(task["learning_mult"]),
            learning_name=str(task["learning_name"]),
            eoi_window=eoi_window,
            collect_yearly=collect_yearly,
            fast_mode_skip_reliability=fast_mode_skip_reliability,
            fast_mode_skip_detailed_market_records=fast_mode_skip_detailed_market_records,
        )

    def _consume_task_result(
        task: dict[str, Any],
        result_pair: tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]],
    ) -> None:
        nonlocal run_counter
        run_counter += 1
        print(
            f"[PROGRESS] {run_counter}/{total_runs} {_task_suffix(task)}",
            flush=True,
        )
        summary, yearly, reliability = result_pair
        summary_rows.append(summary)
        if collect_yearly:
            yearly_rows.extend(yearly)
            reliability_rows.extend(reliability)

    def _consume_task_failure(task: dict[str, Any], exc: Exception) -> None:
        nonlocal run_counter
        run_counter += 1
        print(
            f"[PROGRESS] {run_counter}/{total_runs} {_task_suffix(task)} "
            f"| failed={type(exc).__name__}",
            flush=True,
        )
        summary_rows.append(_failed_tipping_summary(task, f"{type(exc).__name__}: {exc}"))

    print(
        f"[RUNNING] 0/{total_runs} initializing workers={worker_count}",
        flush=True,
    )

    if worker_count <= 1 and os.name == "nt":
        # Windows-safe memory containment: recycle a single worker process in small chunks.
        recycle_every = max(1, int(worker_max_tasks_per_child)) if int(worker_max_tasks_per_child) > 0 else 6
        for start in range(0, len(tasks), recycle_every):
            chunk = tasks[start : start + recycle_every]
            with ProcessPoolExecutor(max_workers=1) as executor:
                for task in chunk:
                    _announce_task_launch(task)
                    future = _submit_task(executor, task)
                    try:
                        result_pair = future.result()
                    except Exception as exc:
                        _consume_task_failure(task, exc)
                    else:
                        _consume_task_result(task, result_pair)
            gc.collect()
    elif worker_count <= 1:
        for task in tasks:
            _announce_task_launch(task)
            try:
                result_pair = _run_single_tipping_task(
                    base_config=base_config,
                    sample_idx=int(task["sample_idx"]),
                    run_seed=int(task["run_seed"]),
                    case_name=str(task["case_name"]),
                    demand_mult=_to_float(task["demand_mult"]),
                    fuel_mult=_to_float(task["fuel_mult"]),
                    return_mult=_to_float(task["return_mult"]),
                    learning_mult=_to_float(task["learning_mult"]),
                    learning_name=str(task["learning_name"]),
                    eoi_window=eoi_window,
                    collect_yearly=collect_yearly,
                    fast_mode_skip_reliability=fast_mode_skip_reliability,
                    fast_mode_skip_detailed_market_records=fast_mode_skip_detailed_market_records,
                )
            except Exception as exc:
                _consume_task_failure(task, exc)
            else:
                _consume_task_result(task, result_pair)
    else:
        executor_kwargs: dict[str, Any] = {
            "max_workers": worker_count,
        }
        # Windows note:
        # ProcessPool recycling via max_tasks_per_child can trigger intermittent
        # semaphore permission failures (WinError 5) under long runs.
        # Keep queue-limiting enabled, but disable recycling on Windows for stability.
        recycle_allowed = os.name != "nt"
        if int(worker_max_tasks_per_child) > 0 and recycle_allowed:
            executor_kwargs["max_tasks_per_child"] = max(1, int(worker_max_tasks_per_child))
        elif int(worker_max_tasks_per_child) > 0 and not recycle_allowed:
            print(
                "[INFO] Worker recycle disabled on Windows for stability; "
                "continuing with bounded in-flight futures.",
                flush=True,
            )
        try:
            executor = ProcessPoolExecutor(**executor_kwargs)
        except TypeError:
            # Compatibility fallback for Python runtimes without max_tasks_per_child.
            executor_kwargs.pop("max_tasks_per_child", None)
            executor = ProcessPoolExecutor(**executor_kwargs)

        max_in_flight = max(
            worker_count,
            worker_count * max(1, int(max_queued_futures_per_worker)),
        )

        with executor:
            in_flight: dict[Any, dict[str, Any]] = {}
            task_iter = iter(tasks)

            def _submit_next() -> bool:
                try:
                    next_task = next(task_iter)
                except StopIteration:
                    return False
                _announce_task_launch(next_task)
                fut = _submit_task(executor, next_task)
                in_flight[fut] = next_task
                return True

            while len(in_flight) < min(max_in_flight, total_runs) and _submit_next():
                pass

            while in_flight:
                done, _pending = wait(set(in_flight.keys()), return_when=FIRST_COMPLETED)
                for future in done:
                    task = in_flight.pop(future)
                    try:
                        result_pair = future.result()
                    except Exception as exc:
                        _consume_task_failure(task, exc)
                    else:
                        _consume_task_result(task, result_pair)
                while len(in_flight) < max_in_flight and _submit_next():
                    pass

    summary_df = pd.DataFrame(summary_rows)
    yearly_df = pd.DataFrame(yearly_rows)
    reliability_df = pd.DataFrame(reliability_rows)
    rm_fail_columns = [
        "sample_id",
        "seed",
        "policy_case",
        "year",
        "region_code",
        "region_name",
        "reserve_margin_post_expansion_percent",
        "rm_target_rule",
        "system_group",
        "peak_demand_mw",
        "firm_capacity_post_expansion_mw",
        "lolp_proxy_post_percent",
        "n_minus_1_proxy_margin_mw",
        "rm_gate_fail",
    ]
    rm_fail_df = pd.DataFrame(columns=rm_fail_columns)
    reliability_triage_policy_df = pd.DataFrame(
        columns=[
            "policy_case",
            "reliability_top_fail_regions_by_frequency",
            "reliability_worst_rm_gap_by_region",
            "reliability_first_fail_year_by_region",
        ]
    )
    if export_outputs and collect_yearly and not reliability_df.empty:
        reliability_df = reliability_df.sort_values(
            by=["sample_id", "seed", "policy_case", "year", "region_code"],
            ascending=[True, True, True, True, True],
        ).reset_index(drop=True)

        fail_df = reliability_df[reliability_df["rm_gate_fail"].astype(int) == 1].copy()
        if not fail_df.empty:
            rm_fail_df = fail_df.loc[:, [col for col in rm_fail_columns if col in fail_df.columns]].copy()
            if "rm_gate_fail" not in rm_fail_df.columns:
                rm_fail_df["rm_gate_fail"] = 1
            else:
                rm_fail_df["rm_gate_fail"] = 1
            for col in rm_fail_columns:
                if col not in rm_fail_df.columns:
                    rm_fail_df[col] = np.nan
            rm_fail_df = rm_fail_df.loc[:, rm_fail_columns]

            fail_df["region_code_int"] = pd.to_numeric(
                fail_df["region_code"],
                errors="coerce",
            ).fillna(0).astype(int)
            rm_floor_series = np.where(
                fail_df["region_code_int"].to_numpy(dtype=int) == 4,
                30.0,
                35.0,
            )
            rm_post_series = pd.to_numeric(
                fail_df["reserve_margin_post_expansion_percent"],
                errors="coerce",
            ).fillna(0.0).to_numpy(dtype=float)
            fail_df["rm_gap_percent"] = np.maximum(
                0.0,
                rm_floor_series - rm_post_series,
            )
            fail_df["year_int"] = pd.to_numeric(
                fail_df["year"],
                errors="coerce",
            ).fillna(0).astype(int)

            triage_rows: list[dict[str, Any]] = []
            for policy_case, case_df in fail_df.groupby("policy_case", as_index=False):
                freq_df = (
                    case_df.groupby(["region_code_int", "region_name"], as_index=False)
                    .agg(fail_rows=("rm_gate_fail", "sum"))
                    .sort_values(by=["fail_rows", "region_code_int"], ascending=[False, True])
                    .head(5)
                )
                gap_df = (
                    case_df.groupby(["region_code_int", "region_name"], as_index=False)
                    .agg(worst_rm_gap_percent=("rm_gap_percent", "max"))
                    .sort_values(by=["worst_rm_gap_percent", "region_code_int"], ascending=[False, True])
                    .head(5)
                )
                first_df = (
                    case_df.groupby(["region_code_int", "region_name"], as_index=False)
                    .agg(first_fail_year=("year_int", "min"))
                    .sort_values(by=["first_fail_year", "region_code_int"], ascending=[True, True])
                    .head(5)
                )

                top_regions = "|".join(
                    f"{int(_to_float(r['region_code_int']))}:{str(r.get('region_name', '')).strip()}(n={int(_to_float(r['fail_rows']))})"
                    for _, r in freq_df.iterrows()
                )
                worst_gaps = "|".join(
                    f"{int(_to_float(r['region_code_int']))}:{str(r.get('region_name', '')).strip()}({float(_to_float(r['worst_rm_gap_percent'])):.2f}pp)"
                    for _, r in gap_df.iterrows()
                )
                first_years = "|".join(
                    f"{int(_to_float(r['region_code_int']))}:{str(r.get('region_name', '')).strip()}({int(_to_float(r['first_fail_year']))})"
                    for _, r in first_df.iterrows()
                )
                triage_rows.append(
                    {
                        "policy_case": str(policy_case),
                        "reliability_top_fail_regions_by_frequency": top_regions,
                        "reliability_worst_rm_gap_by_region": worst_gaps,
                        "reliability_first_fail_year_by_region": first_years,
                    }
                )
            reliability_triage_policy_df = pd.DataFrame(triage_rows)

    if export_outputs:
        rm_fail_df.to_csv(output_dir / "tipping_rm_fail_region_year.csv", index=False)
    if export_outputs and not yearly_df.empty:
        yearly_df = yearly_df.sort_values(
            by=["sample_id", "seed", "policy_case", "year"],
            ascending=[True, True, True, True],
        ).reset_index(drop=True)
        yearly_df["stress_unfulfilled"] = 0
        yearly_df["stress_bsr"] = 0
        yearly_df["stress_price_jump"] = 0
        yearly_df["stress_emission_rebound"] = 0
        yearly_df["stress_event"] = 0
        yearly_df["yoy_carbon_price_jump"] = 0.0

        # Rule-based instability triggers (kept explicit for thesis traceability).
        unfulfilled_threshold = 0.01
        bsr_threshold = 1.05
        yoy_price_jump_threshold = 0.40
        emission_rebound_threshold = 0.02

        run_rows: list[dict[str, Any]] = []
        yearly_records = _records_with_str_keys(yearly_df)
        grouped_row_ids: dict[tuple[int, int, str], list[int]] = {}
        for ridx, row in enumerate(yearly_records):
            key = (
                int(_to_float(row.get("sample_id"))),
                int(_to_float(row.get("seed"))),
                str(row.get("policy_case", "")),
            )
            grouped_row_ids.setdefault(key, []).append(ridx)

        for (sample_id_val, seed_val, policy_case_val), row_ids in grouped_row_ids.items():
            row_ids_sorted = sorted(row_ids, key=lambda i: _to_float(yearly_records[i].get("year")))
            group_len = len(row_ids_sorted)
            if group_len == 0:
                continue

            idx = np.asarray(row_ids_sorted, dtype=int)
            group_years = np.asarray(
                [int(_to_float(yearly_records[i].get("year"))) for i in row_ids_sorted],
                dtype=int,
            )
            unfulfilled = np.asarray(
                [_to_float(yearly_records[i].get("unfulfilled_share")) for i in row_ids_sorted],
                dtype=float,
            )
            bsr = np.asarray(
                [_to_float(yearly_records[i].get("bsr_demand_to_supply")) for i in row_ids_sorted],
                dtype=float,
            )
            prices = np.asarray(
                [_to_float(yearly_records[i].get("carbon_price_usd_tco2")) for i in row_ids_sorted],
                dtype=float,
            )
            intensity = np.asarray(
                [_to_float(yearly_records[i].get("ops_emission_intensity_tco2_mwh")) for i in row_ids_sorted],
                dtype=float,
            )
            policy_active = np.asarray(
                [int(_to_float(yearly_records[i].get("policy_active"))) for i in row_ids_sorted],
                dtype=int,
            )

            yoy_jump = np.zeros(group_len, dtype=float)
            for i in range(1, group_len):
                prev = max(1e-9, prices[i - 1])
                yoy_jump[i] = abs((prices[i] - prev) / prev)

            stress_unfulfilled = (unfulfilled > unfulfilled_threshold).astype(int)
            stress_bsr = (bsr > bsr_threshold).astype(int)
            stress_price_jump = ((policy_active == 1) & (yoy_jump > yoy_price_jump_threshold)).astype(int)
            stress_emission_rebound = np.zeros(group_len, dtype=int)
            for i in range(1, group_len):
                if (
                    policy_active[i] == 1
                    and intensity[i - 1] > 0.0
                    and intensity[i] > intensity[i - 1] * (1.0 + emission_rebound_threshold)
                ):
                    stress_emission_rebound[i] = 1

            # Any stress trigger flags the year as unstable.
            stress_event = (
                (stress_unfulfilled + stress_bsr + stress_price_jump + stress_emission_rebound) > 0
            ).astype(int)

            yearly_df.loc[idx, "yoy_carbon_price_jump"] = yoy_jump
            yearly_df.loc[idx, "stress_unfulfilled"] = stress_unfulfilled
            yearly_df.loc[idx, "stress_bsr"] = stress_bsr
            yearly_df.loc[idx, "stress_price_jump"] = stress_price_jump
            yearly_df.loc[idx, "stress_emission_rebound"] = stress_emission_rebound
            yearly_df.loc[idx, "stress_event"] = stress_event

            stress_years = int(np.sum(stress_event))
            first_stress_year = int(group_years[int(np.argmax(stress_event))]) if stress_years > 0 else 0
            run_rows.append(
                {
                    "sample_id": sample_id_val,
                    "seed": seed_val,
                    "policy_case": policy_case_val,
                    "stress_years": stress_years,
                    "stress_share": (stress_years / group_len) if group_len > 0 else 0.0,
                    "first_stress_year": first_stress_year,
                    "stress_unfulfilled_years": int(np.sum(stress_unfulfilled)),
                    "stress_bsr_years": int(np.sum(stress_bsr)),
                    "stress_price_jump_years": int(np.sum(stress_price_jump)),
                    "stress_emission_rebound_years": int(np.sum(stress_emission_rebound)),
                }
            )

        instability_run_df = pd.DataFrame(run_rows)
        if not instability_run_df.empty:
            summary_df = summary_df.merge(
                instability_run_df,
                on=["sample_id", "seed", "policy_case"],
                how="left",
            )
            for col in [
                "stress_years",
                "stress_share",
                "first_stress_year",
                "stress_unfulfilled_years",
                "stress_bsr_years",
                "stress_price_jump_years",
                "stress_emission_rebound_years",
            ]:
                if col in summary_df.columns:
                    summary_df[col] = summary_df[col].fillna(0.0)
            instability_run_df.to_csv(output_dir / "instability_summary_by_run.csv", index=False)

            instability_policy_df = (
                instability_run_df.groupby("policy_case", as_index=False)
                .agg(
                    mean_stress_share=("stress_share", "mean"),
                    mean_stress_years=("stress_years", "mean"),
                    p50_first_stress_year=("first_stress_year", _median_positive_tipping_year),
                    mean_unfulfilled_stress_years=("stress_unfulfilled_years", "mean"),
                    mean_bsr_stress_years=("stress_bsr_years", "mean"),
                    mean_price_jump_stress_years=("stress_price_jump_years", "mean"),
                    mean_emission_rebound_stress_years=("stress_emission_rebound_years", "mean"),
                )
            )
            instability_policy_df.to_csv(output_dir / "instability_summary_by_policy.csv", index=False)
            instability_policy_df.to_csv(output_dir / "graph_values_instability_policy.csv", index=False)

    for col in [
        "stress_years",
        "stress_share",
        "first_stress_year",
        "stress_unfulfilled_years",
        "stress_bsr_years",
        "stress_price_jump_years",
        "stress_emission_rebound_years",
    ]:
        if col not in summary_df.columns:
            summary_df[col] = 0.0

    summary_df.to_csv(output_dir / "tipping_run_summary.csv", index=False)
    if aggregate_root is not None:
        aggregate_root.mkdir(parents=True, exist_ok=True)
        _refresh_cumulative_robust_outputs(aggregate_root)
    _write_right_panel_outputs(
        summary_df,
        output_dir,
        aggregate_root=aggregate_root,
        policy_source_mode=right_panel_policy_scope,
    )
    # Backfill run-summary final index from right-panel run outputs.
    right_panel_run_path = output_dir / "right_panel_rq_eoi_by_run.csv"
    if right_panel_run_path.exists() and not summary_df.empty:
        try:
            rp_run_df = pd.read_csv(right_panel_run_path)
        except Exception:
            rp_run_df = pd.DataFrame()
        if (
            not rp_run_df.empty
            and "final_tipping_monitor_index" in rp_run_df.columns
            and all(col in summary_df.columns for col in ["sample_id", "seed", "policy_case"])
            and all(col in rp_run_df.columns for col in ["sample_id", "seed", "policy_case"])
        ):
            merge_cols = ["sample_id", "seed", "policy_case", "final_tipping_monitor_index"]
            rp_merge = rp_run_df.loc[:, [c for c in merge_cols if c in rp_run_df.columns]].copy()
            summary_df = summary_df.merge(
                rp_merge,
                on=["sample_id", "seed", "policy_case"],
                how="left",
                suffixes=("", "_rp"),
            )
            summary_df["mean_final_tipping_monitor_index"] = _numeric_series(
                summary_df,
                "final_tipping_monitor_index",
            ).fillna(_numeric_series(summary_df, "mean_final_tipping_monitor_index"))
            if "final_tipping_monitor_index" in summary_df.columns:
                summary_df = summary_df.drop(columns=["final_tipping_monitor_index"])
            summary_df.to_csv(output_dir / "tipping_run_summary.csv", index=False)
    if right_panel_only:
        return
    robust_values_df: pd.DataFrame = (
        summary_df.assign(
            benchmark=np.where(summary_df["policy_case"].str.contains("strong_benchmark"), "strong", "weak"),
            psam=np.where(summary_df["policy_case"].str.contains("psam"), "on", "off"),
        )
        .groupby(["benchmark", "psam"], as_index=False)
        .agg(success_probability=("success", "mean"))
    )
    robust_values_df.to_csv(output_dir / "graph_values_robust_region_map.csv", index=False)
    _write_robust_region_map(
        summary_df=summary_df,
        output_path=output_dir / "fig_robust_region_map.png",
        title="Robust Region Map",
    )
    if not export_outputs:
        return

    yearly_df.to_csv(output_dir / "tipping_yearly_series.csv", index=False)
    _export_kc_tracking_figures(
        summary_df=summary_df,
        yearly_df=yearly_df,
        output_dir=output_dir,
        case_names=case_names,
    )

    policy_table = (
        summary_df.groupby("policy_case", as_index=False)
        .agg(
            success_probability=("success", "mean"),
            success_evaluable_runs=("success", "count"),
            reliability_skipped_share=("reliability_skipped", "mean"),
            median_tipping_year=("tipping_year", _median_positive_tipping_year),
            mean_tau_ac_re_share=("tau_ac_re_share", "mean"),
            mean_tau_var_re_share=("tau_var_re_share", "mean"),
            mean_tau_ac_coal_share=("tau_ac_coal_share", "mean"),
            mean_tau_var_coal_share=("tau_var_coal_share", "mean"),
            mean_tau_ac2_coal_share=("tau_ac2_coal_share", "mean"),
            mean_switching_response=("switching_response_re_share_per_year", "mean"),
            mean_emission_intensity_slope=("emission_intensity_slope_tco2_mwh_per_year", "mean"),
            mean_carbon_pressure_proxy=("carbon_pressure_proxy_usd_tco2", "mean"),
            mean_compliance_burden_usd_mwh=("effective_compliance_burden_usd_mwh", "mean"),
            mean_stress_share=("stress_share", "mean"),
            runs=("sample_id", "count"),
        )
    )
    if not reliability_triage_policy_df.empty:
        policy_table = policy_table.merge(
            reliability_triage_policy_df,
            on="policy_case",
            how="left",
        )
    else:
        policy_table["reliability_top_fail_regions_by_frequency"] = ""
        policy_table["reliability_worst_rm_gap_by_region"] = ""
        policy_table["reliability_first_fail_year_by_region"] = ""
    for triage_col in [
        "reliability_top_fail_regions_by_frequency",
        "reliability_worst_rm_gap_by_region",
        "reliability_first_fail_year_by_region",
    ]:
        if triage_col in policy_table.columns:
            policy_table[triage_col] = policy_table[triage_col].fillna("").astype(str)
    policy_table.to_csv(output_dir / "tipping_policy_summary.csv", index=False)
    policy_table.to_csv(output_dir / "graph_values_policy_summary.csv", index=False)

    mpl: Any = plt

    case_year_bands = (
        yearly_df.groupby(["policy_case", "year"], as_index=False)
        .agg(
            renewable_p10=("renewable_share", _series_quantile_10),
            renewable_p50=("renewable_share", "median"),
            renewable_p90=("renewable_share", _series_quantile_90),
            coal_p50=("coal_share", "median"),
            emission_p50_kg=("ops_emission_kg", "median"),
        )
    )
    case_year_bands.to_csv(output_dir / "graph_values_case_year_bands.csv", index=False)

    band_rows: list[dict[str, Any]] = []
    for case_name in case_names:
        case_yearly = yearly_df[yearly_df["policy_case"] == case_name]
        if case_yearly.empty:
            continue
        band_case = (
            case_yearly.groupby("year")["renewable_share"]
            .quantile(np.asarray([0.1, 0.5, 0.9], dtype=float))
            .unstack()
            .reset_index()
            .rename(columns={0.1: "p10", 0.5: "p50", 0.9: "p90"})
        )
        for row in _records_with_str_keys(band_case):
            band_rows.append(
                {
                    "policy_case": case_name,
                    "year": int(_to_float(row.get("year"))),
                    "p10": _to_float(row.get("p10")),
                    "p50": _to_float(row.get("p50")),
                    "p90": _to_float(row.get("p90")),
                }
            )
    if band_rows:
        band = pd.DataFrame(band_rows).sort_values(["policy_case", "year"]).reset_index(drop=True)
        band.to_csv(output_dir / "graph_values_renewable_share_band.csv", index=False)

        preferred_case = "strong_benchmark_psam"
        available_cases = sorted({str(row.get("policy_case", "")) for row in band_rows if row.get("policy_case")})
        focus_case = preferred_case if preferred_case in available_cases else str(available_cases[0])
        fig, ax = mpl.subplots(figsize=(8.0, 4.4))
        case_colors = {
            "no_psam_weak_benchmark": "#607D8B",
            "strong_benchmark_only": "#1E88E5",
            "psam_only": "#8E24AA",
            "strong_benchmark_psam": "#2E7D32",
        }
        for case_name in available_cases:
            case_points = [
                row for row in band_rows if str(row.get("policy_case", "")) == case_name
            ]
            case_points.sort(key=lambda row: _to_float(row.get("year")))
            years_band = np.asarray([_to_float(row.get("year")) for row in case_points], dtype=float)
            p10 = np.asarray([_to_float(row.get("p10")) for row in case_points], dtype=float)
            p50 = np.asarray([_to_float(row.get("p50")) for row in case_points], dtype=float)
            p90 = np.asarray([_to_float(row.get("p90")) for row in case_points], dtype=float)
            color = case_colors.get(case_name, "#546E7A")
            is_focus = case_name == focus_case
            if is_focus:
                ax.fill_between(years_band, p10, p90, alpha=0.20, color=color, label=f"{case_name} (10-90%)")
                ax.plot(years_band, p50, linewidth=2.2, color=color, label=f"{case_name} median")
            else:
                ax.plot(
                    years_band,
                    p50,
                    linewidth=1.4,
                    linestyle="--",
                    color=color,
                    alpha=0.9,
                    label=f"{case_name} median",
                )
        ax.axhline(0.5, linestyle="--", linewidth=1.0, color="black", label="50% threshold")
        ax.set_ylim(0.0, 1.0)
        ax.set_ylabel("Renewable share")
        ax.set_xlabel("Year")
        ax.set_title(f"Renewable Share Band (focus: {focus_case})")
        if len(available_cases) == 1:
            only_case = available_cases[0]
            only_points = [row for row in band_rows if str(row.get("policy_case", "")) == only_case]
            only_p10 = np.asarray([_to_float(row.get("p10")) for row in only_points], dtype=float)
            only_p90 = np.asarray([_to_float(row.get("p90")) for row in only_points], dtype=float)
            narrow = np.allclose(
                only_p10,
                only_p90,
            )
            if narrow:
                ax.text(
                    0.98,
                    0.05,
                    "Single run per year: p10/p90 collapse to median.",
                    transform=ax.transAxes,
                    ha="right",
                    va="bottom",
                    fontsize=8,
                    color="#6D4C41",
                )
        ax.legend(fontsize=7, ncol=2, loc="best")
        ax.grid(alpha=0.2, axis="y")
        fig.tight_layout()
        _save_figure_with_run_label(fig, output_dir, "fig_renewable_share_band.png")
        mpl.close(fig)

    if "stress_event" in yearly_df.columns and not yearly_df.empty:
        stress_by_year = (
            yearly_df.groupby(["policy_case", "year"], as_index=False)
            .agg(
                stress_probability=("stress_event", "mean"),
                stress_unfulfilled=("stress_unfulfilled", "mean"),
                stress_bsr=("stress_bsr", "mean"),
                stress_price_jump=("stress_price_jump", "mean"),
                stress_emission_rebound=("stress_emission_rebound", "mean"),
            )
        )
        stress_by_year.to_csv(output_dir / "graph_values_stress_signals_by_year.csv", index=False)
        fig, ax = mpl.subplots(figsize=(8.4, 4.2))
        plotted_any = False
        for case_name in case_names:
            subset = stress_by_year[stress_by_year["policy_case"] == case_name]
            if subset.empty:
                continue
            ax.plot(
                subset["year"].to_numpy(dtype=float),
                subset["stress_probability"].to_numpy(dtype=float),
                linewidth=1.4,
                label=case_name,
            )
            plotted_any = True
        ax.set_ylim(0.0, 1.0)
        ax.set_ylabel("Stress-event probability")
        ax.set_xlabel("Year")
        ax.set_title("Instability Stress Signal by Policy Case")
        if plotted_any:
            ax.legend(fontsize=8)
        else:
            ax.text(0.5, 0.5, "No stress-signal data available.", ha="center", va="center", transform=ax.transAxes)
        ax.grid(alpha=0.2, axis="y")
        fig.tight_layout()
        _save_figure_with_run_label(fig, output_dir, "fig_instability_stress_signal.png")
        mpl.close(fig)

    frontier_points = summary_df[
        [
            "policy_case",
            "success",
            "carbon_pressure_proxy_usd_tco2",
            "effective_compliance_burden_usd_mwh",
            "switching_response_re_share_per_year",
        ]
    ].copy()
    frontier_points.to_csv(output_dir / "graph_values_frontier_points.csv", index=False)
    # Frontier view: where median switching response crosses from <=0 to >0.
    x_price = frontier_points["carbon_pressure_proxy_usd_tco2"].to_numpy(dtype=float)
    x_burden = frontier_points["effective_compliance_burden_usd_mwh"].to_numpy(dtype=float)
    y_switch = frontier_points["switching_response_re_share_per_year"].to_numpy(dtype=float)
    price_curve_df, price_threshold = _frontier_curve(x_price, y_switch, n_bins=10)
    burden_curve_df, burden_threshold = _frontier_curve(x_burden, y_switch, n_bins=10)
    if not price_curve_df.empty:
        price_curve_df = price_curve_df.assign(metric="carbon_price_proxy_usd_tco2")
    if not burden_curve_df.empty:
        burden_curve_df = burden_curve_df.assign(metric="compliance_burden_usd_mwh")
    frontier_curve_df = pd.concat([price_curve_df, burden_curve_df], ignore_index=True)
    frontier_curve_df.to_csv(output_dir / "graph_values_frontier_curve.csv", index=False)
    pd.DataFrame(
        [
            {"metric": "carbon_price_proxy_usd_tco2", "frontier_threshold": price_threshold},
            {"metric": "compliance_burden_usd_mwh", "frontier_threshold": burden_threshold},
        ]
    ).to_csv(output_dir / "graph_values_frontier_thresholds.csv", index=False)

    fig, axes = mpl.subplots(1, 2, figsize=(10.6, 4.4), sharey=True)
    cmap = mpl.cm.get_cmap("RdYlGn")
    color_values = frontier_points["success"].to_numpy(dtype=float)

    ax_price = axes[0]
    ax_price.scatter(x_price, y_switch, c=color_values, cmap=cmap, vmin=0.0, vmax=1.0, alpha=0.35, s=14)
    if not price_curve_df.empty:
        ax_price.plot(
            price_curve_df["x_center"].to_numpy(dtype=float),
            price_curve_df["y_median"].to_numpy(dtype=float),
            color="#6A1B9A",
            linewidth=2.0,
            label="Median response curve",
        )
    if price_threshold > 0.0:
        ax_price.axvline(price_threshold, color="#37474F", linestyle="--", linewidth=1.0, label="Frontier")
    ax_price.axhline(0.0, color="#455A64", linewidth=1.0, alpha=0.8)
    ax_price.set_title("Frontier vs carbon price proxy")
    ax_price.set_xlabel("Carbon pressure proxy (USD/tCO2)")
    ax_price.set_ylabel("Switching response (delta RE-share/year)")
    ax_price.grid(alpha=0.2)
    price_handles, price_labels = ax_price.get_legend_handles_labels()
    if price_handles and price_labels:
        ax_price.legend(fontsize=7, loc="best")

    ax_burden = axes[1]
    ax_burden.scatter(x_burden, y_switch, c=color_values, cmap=cmap, vmin=0.0, vmax=1.0, alpha=0.35, s=14)
    if not burden_curve_df.empty:
        ax_burden.plot(
            burden_curve_df["x_center"].to_numpy(dtype=float),
            burden_curve_df["y_median"].to_numpy(dtype=float),
            color="#00695C",
            linewidth=2.0,
            label="Median response curve",
        )
    if burden_threshold > 0.0:
        ax_burden.axvline(burden_threshold, color="#37474F", linestyle="--", linewidth=1.0, label="Frontier")
    ax_burden.axhline(0.0, color="#455A64", linewidth=1.0, alpha=0.8)
    ax_burden.set_title("Frontier vs compliance burden")
    ax_burden.set_xlabel("Effective compliance burden (USD/MWh)")
    ax_burden.grid(alpha=0.2)
    burden_handles, burden_labels = ax_burden.get_legend_handles_labels()
    if burden_handles and burden_labels:
        ax_burden.legend(fontsize=7, loc="best")

    fig.suptitle("Switching Frontier (no readiness taxonomy)", fontsize=11)
    if len(frontier_points) < 30:
        fig.text(
            0.5,
            0.01,
            "Low run count: frontier shape may be unstable. Prefer >=30 runs for interpretation.",
            ha="center",
            va="bottom",
            fontsize=8,
            color="#6D4C41",
        )
    fig.tight_layout()
    _save_figure_with_run_label(fig, output_dir, "fig_switching_frontier.png")
    mpl.close(fig)

    tornado_rows: list[dict[str, Any]] = []
    for col, label in [
        ("demand_growth_level", "Demand growth"),
        ("fuel_price_level", "Fuel price"),
        ("renewable_return_level", "Renewable return requirement"),
        ("learning_level", "Technology learning"),
    ]:
        cols_needed = [col, "success"]
        if not all(c in summary_df.columns for c in cols_needed):
            tornado_rows.append(
                {
                    "uncertainty": label,
                    "delta_low_to_high": 0.0,
                    "effect_size": 0.0,
                    "n_levels": 0,
                    "low_level": "",
                    "high_level": "",
                }
            )
            continue
        src = summary_df.loc[:, [col, "success"]].copy()
        src_records = _records_with_str_keys(src)
        grouped_levels: list[str]
        grouped_map: dict[str, list[float]]
        if col == "learning_level":
            level_order = {"slow": 0, "central": 1, "fast": 2}
            grouped_map = {}
            for row in src_records:
                lvl = str(row.get(col, ""))
                grouped_map.setdefault(lvl, []).append(_to_float(row.get("success")))
            grouped_levels = sorted(grouped_map.keys(), key=lambda lvl: (level_order.get(lvl, 999), lvl))
        else:
            grouped_map_num: dict[float, list[float]] = {}
            for row in src_records:
                lvl = _to_float(row.get(col))
                grouped_map_num.setdefault(lvl, []).append(_to_float(row.get("success")))
            sorted_numeric_levels = sorted(grouped_map_num.keys())
            grouped_levels = [str(level) for level in sorted_numeric_levels]
            grouped_map = {str(level): grouped_map_num[level] for level in sorted_numeric_levels}

        if not grouped_levels:
            tornado_rows.append(
                {
                    "uncertainty": label,
                    "delta_low_to_high": 0.0,
                    "effect_size": 0.0,
                    "n_levels": 0,
                    "low_level": "",
                    "high_level": "",
                }
            )
            continue

        grouped_success = np.asarray(
            [
                float(np.mean(np.asarray(grouped_map[level], dtype=float)))
                if grouped_map[level]
                else 0.0
                for level in grouped_levels
            ],
            dtype=float,
        )
        low_level = str(grouped_levels[0]) if grouped_levels else ""
        high_level = str(grouped_levels[-1]) if grouped_levels else ""
        if grouped_success.size >= 2:
            delta = float(grouped_success[-1] - grouped_success[0])
            effect = float(np.max(grouped_success) - np.min(grouped_success))
        else:
            delta = 0.0
            effect = 0.0
        tornado_rows.append(
            {
                "uncertainty": label,
                "delta_low_to_high": delta,
                "effect_size": effect,
                "n_levels": int(len(grouped_levels)),
                "low_level": low_level,
                "high_level": high_level,
            }
        )

    tornado_df = pd.DataFrame(tornado_rows).sort_values("effect_size", ascending=True)
    tornado_df.to_csv(output_dir / "tornado_uncertainty_ranking.csv", index=False)
    tornado_df.to_csv(output_dir / "graph_values_tornado.csv", index=False)

    fig, ax = mpl.subplots(figsize=(8.0, 4.5))
    if not tornado_df.empty:
        y_labels = tornado_df["uncertainty"].astype(str).to_list()
        vals = tornado_df["delta_low_to_high"].to_numpy(dtype=float)
        colors = ["#2E7D32" if v >= 0.0 else "#C62828" for v in vals]
        bars = ax.barh(y_labels, vals, color=colors, alpha=0.85)
        ax.axvline(0.0, color="#455A64", linewidth=1.0)
        for bar, val in zip(bars, vals):
            xpos = val + (0.01 if val >= 0 else -0.01)
            align = "left" if val >= 0 else "right"
            ax.text(
                xpos,
                bar.get_y() + bar.get_height() / 2.0,
                f"{val:+.3f}",
                va="center",
                ha=align,
                fontsize=8,
                color="#263238",
            )
        if np.allclose(vals, 0.0):
            ax.text(
                0.98,
                0.08,
                "No measurable effect range.\nLikely too few runs or inactive uncertainty switches.",
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=8,
                color="#6D4C41",
                bbox={"facecolor": "#FFFDE7", "edgecolor": "#9E9D24", "alpha": 0.9},
            )
    else:
        ax.text(0.5, 0.5, "No uncertainty summary available.", ha="center", va="center", transform=ax.transAxes)
    ax.set_xlabel("Change in success probability (high level - low level)")
    ax.set_title("Tornado: Uncertainty Effect on Success Probability")
    ax.grid(alpha=0.2, axis="x")
    fig.tight_layout()
    _save_figure_with_run_label(fig, output_dir, "fig_tornado_uncertainty.png")
    mpl.close(fig)


def _campaign_root_from_paths(
    *,
    campaign_series_root: Path,
    campaign_cumulative_root: Path,
    campaign_manifest_root: Path,
) -> Path:
    """Infer campaign root from canonical campaign subfolders."""
    parent_candidates = [
        campaign_series_root.parent,
        campaign_cumulative_root.parent,
        campaign_manifest_root.parent,
    ]
    if (
        parent_candidates[0] == parent_candidates[1]
        and parent_candidates[1] == parent_candidates[2]
    ):
        return parent_candidates[0]
    return campaign_series_root


def run_tipping_slider_sensitivity(
    *,
    base_config: ModelConfig,
    campaign_series_root: Path,
    campaign_cumulative_root: Path,
    campaign_manifest_root: Path,
    campaign_id: str,
    selected_case: str,
    factors: list[str] | None = None,
    level_set: str = "compact5",
    seeds_per_sample: int = 10,
    eoi_window: int = 5,
    parallel_workers: int = 1,
    fast_mode_skip_reliability: bool = False,
    fast_mode_skip_detailed_market_records: bool = False,
    worker_max_tasks_per_child: int = 6,
    max_queued_futures_per_worker: int = 2,
    export_outputs: bool = True,
) -> None:
    """Run campaignized slider sensitivity with compact one-factor sweeps."""
    if str(level_set).strip().lower() != "compact5":
        raise ValueError("Only level_set='compact5' is supported in slider sensitivity mode.")

    # Thesis sensitivity campaigns fix auction design at the original tipping-study value.
    sensitivity_base_config = replace(
        base_config,
        auction_share=_SENSITIVITY_FIXED_AUCTION_SHARE,
        reserve_absorb_share=_SENSITIVITY_FIXED_RESERVE_ABSORB_SHARE,
    )
    selected_case = str(selected_case).strip() or "strong_benchmark_psam"
    requested_factors = factors or list(_SENSITIVITY_COMPACT5_LEVELS.keys())
    valid_factors = [str(f).strip() for f in requested_factors if str(f).strip()]

    campaign_series_root.mkdir(parents=True, exist_ok=True)
    campaign_cumulative_root.mkdir(parents=True, exist_ok=True)
    campaign_manifest_root.mkdir(parents=True, exist_ok=True)
    campaign_root = _campaign_root_from_paths(
        campaign_series_root=campaign_series_root,
        campaign_cumulative_root=campaign_cumulative_root,
        campaign_manifest_root=campaign_manifest_root,
    )
    sensitivity_root = campaign_root / "sensitivity"
    sensitivity_root.mkdir(parents=True, exist_ok=True)

    run_design_rows: list[dict[str, Any]] = []
    run_frames: list[pd.DataFrame] = []
    run_series_dirs: list[Path] = []
    skipped_factors: list[dict[str, Any]] = []

    def _compact_series_name(factor_name: str, level_idx: int, level_val: float) -> str:
        return _slugify_name(
            f"{selected_case}__{factor_name}__l{level_idx + 1:02d}_{level_val:.6f}",
            fallback="series",
        )

    print("[SENSITIVITY] Starting campaignized slider sweep...")
    for factor_name in valid_factors:
        levels = _SENSITIVITY_COMPACT5_LEVELS.get(factor_name)
        if levels is None:
            skipped_factors.append(
                {
                    "factor": factor_name,
                    "skip_reason": "unknown_factor",
                }
            )
            continue
        if factor_name in _SENSITIVITY_FACTORS_REQUIRING_PSAM and not _case_has_psam(selected_case):
            skipped_factors.append(
                {
                    "factor": factor_name,
                    "skip_reason": "factor_requires_psam_case",
                }
            )
            continue
        if (
            factor_name in _SENSITIVITY_FACTORS_REQUIRING_STRONG_BENCHMARK
            and not _case_has_strong_benchmark(selected_case)
        ):
            skipped_factors.append(
                {
                    "factor": factor_name,
                    "skip_reason": "factor_requires_strong_benchmark_case",
                }
            )
            continue

        for level_idx, level_val in enumerate(levels):
            series_name = _compact_series_name(factor_name, level_idx, float(level_val))
            series_dir = campaign_series_root / series_name
            series_dir.mkdir(parents=True, exist_ok=True)
            level_cfg: ModelConfig = replace(
                sensitivity_base_config,
                demand_growth_multiplier=1.0,
                fuel_price_multiplier=1.0,
                renewable_return_multiplier=1.0,
                technology_learning_multiplier=1.0,
            )
            level_cfg = replace(level_cfg, **{factor_name: float(level_val)})
            applied_case_cfg = _policy_case_config(level_cfg, selected_case)
            actual_level_value = _to_float(getattr(applied_case_cfg, factor_name, level_val))

            print(
                f"[SENSITIVITY] factor={factor_name} level={level_val:.6g} "
                f"-> series={series_name}",
                flush=True,
            )
            run_tipping_study(
                base_config=level_cfg,
                output_dir=series_dir,
                lhs_samples=1,
                seeds_per_sample=max(1, int(seeds_per_sample)),
                eoi_window=max(3, int(eoi_window)),
                active_uncertainties=[],
                policy_cases=[selected_case],
                export_outputs=bool(export_outputs),
                parallel_workers=max(1, int(parallel_workers)),
                fast_mode_skip_reliability=bool(fast_mode_skip_reliability),
                fast_mode_skip_detailed_market_records=bool(fast_mode_skip_detailed_market_records),
                aggregate_root=None,
                worker_max_tasks_per_child=max(0, int(worker_max_tasks_per_child)),
                max_queued_futures_per_worker=max(1, int(max_queued_futures_per_worker)),
                right_panel_only=True,
                right_panel_policy_scope="current",
            )

            summary_path = series_dir / "tipping_run_summary.csv"
            right_panel_path = series_dir / "right_panel_rq_eoi_by_run.csv"
            if not summary_path.exists():
                run_design_rows.append(
                    {
                        "campaign_id": campaign_id,
                        "policy_case": selected_case,
                        "factor": factor_name,
                        "factor_label": _SENSITIVITY_FACTOR_LABELS.get(factor_name, factor_name),
                        "level_set": "compact5",
                        "level_index": level_idx,
                        "level_value": float(level_val),
                        "actual_level_value": actual_level_value,
                        "series_folder": series_name,
                        "series_dir": str(series_dir),
                        "run_status": "missing_summary",
                    }
                )
                continue

            run_df = pd.read_csv(summary_path)
            if run_df.empty:
                run_design_rows.append(
                    {
                        "campaign_id": campaign_id,
                        "policy_case": selected_case,
                        "factor": factor_name,
                        "factor_label": _SENSITIVITY_FACTOR_LABELS.get(factor_name, factor_name),
                        "level_set": "compact5",
                        "level_index": level_idx,
                        "level_value": float(level_val),
                        "actual_level_value": actual_level_value,
                        "series_folder": series_name,
                        "series_dir": str(series_dir),
                        "run_status": "empty_summary",
                    }
                )
                continue

            if right_panel_path.exists():
                rp_df = pd.read_csv(right_panel_path)
                if not rp_df.empty and "final_tipping_monitor_index" in rp_df.columns:
                    merge_cols = ["sample_id", "seed", "policy_case", "final_tipping_monitor_index"]
                    rp_merge = rp_df.loc[:, [c for c in merge_cols if c in rp_df.columns]].copy()
                    if all(c in run_df.columns for c in ["sample_id", "seed", "policy_case"]):
                        run_df = run_df.merge(
                            rp_merge,
                            on=["sample_id", "seed", "policy_case"],
                            how="left",
                            suffixes=("", "_rp"),
                        )
                        run_df["mean_final_tipping_monitor_index"] = _numeric_series(
                            run_df,
                            "final_tipping_monitor_index",
                        ).fillna(_numeric_series(run_df, "mean_final_tipping_monitor_index"))

            run_df["campaign_id"] = campaign_id
            run_df["factor"] = factor_name
            run_df["factor_label"] = _SENSITIVITY_FACTOR_LABELS.get(factor_name, factor_name)
            run_df["level_set"] = "compact5"
            run_df["level_index"] = int(level_idx)
            run_df["level_value"] = float(level_val)
            run_df["actual_level_value"] = actual_level_value
            run_df["series_folder"] = series_name
            run_df["series_dir"] = str(series_dir)
            run_frames.append(run_df)
            run_series_dirs.append(series_dir)
            run_design_rows.append(
                {
                    "campaign_id": campaign_id,
                    "policy_case": selected_case,
                    "factor": factor_name,
                    "factor_label": _SENSITIVITY_FACTOR_LABELS.get(factor_name, factor_name),
                    "level_set": "compact5",
                    "level_index": level_idx,
                    "level_value": float(level_val),
                    "actual_level_value": actual_level_value,
                    "series_folder": series_name,
                    "series_dir": str(series_dir),
                    "run_status": "ok",
                }
            )

    for skipped in skipped_factors:
        run_design_rows.append(
            {
                "campaign_id": campaign_id,
                "policy_case": selected_case,
                "factor": str(skipped.get("factor", "")),
                "factor_label": _SENSITIVITY_FACTOR_LABELS.get(str(skipped.get("factor", "")), str(skipped.get("factor", ""))),
                "level_set": "compact5",
                "level_index": -1,
                "level_value": float("nan"),
                "series_folder": "",
                "series_dir": "",
                "run_status": f"skipped:{str(skipped.get('skip_reason', 'unknown'))}",
            }
        )

    if not run_frames:
        pd.DataFrame(run_design_rows).to_csv(sensitivity_root / "sweep_design_matrix.csv", index=False)
        manifest_payload: dict[str, Any] = {
            "campaign_id": campaign_id,
            "generated_at": datetime.now().isoformat(),
            "selected_case": selected_case,
            "selected_case_label": _policy_label(selected_case),
            "ets_mode": "ets_on" if bool(getattr(sensitivity_base_config, "enable_carbon_market", False)) else "ets_off",
            "level_set": "compact5",
            "factor_levels": _SENSITIVITY_COMPACT5_LEVELS,
            "requested_factors": valid_factors,
            "completed_factors": [],
            "skipped_factors": skipped_factors,
            "lhs_samples": 1,
            "seeds_per_sample": int(max(1, int(seeds_per_sample))),
            "status": "no_valid_runs",
            "paths": {
                "campaign_root": str(campaign_root),
                "series_root": str(campaign_series_root),
                "cumulative_root": str(campaign_cumulative_root),
                "sensitivity_root": str(sensitivity_root),
                "manifest_root": str(campaign_manifest_root),
            },
        }
        for out_path in [
            campaign_manifest_root / "campaign_manifest.json",
            sensitivity_root / "campaign_manifest.json",
        ]:
            out_path.write_text(
                json.dumps(_json_safe(manifest_payload), indent=2),
                encoding="utf-8",
            )
        print(
            "[SENSITIVITY] No valid runs were launched (all requested factors skipped).",
            flush=True,
        )
        return

    all_runs = pd.concat(run_frames, ignore_index=True)
    pd.DataFrame(run_design_rows).to_csv(sensitivity_root / "sweep_design_matrix.csv", index=False)
    all_runs.to_csv(sensitivity_root / "sensitivity_seed_level_runs.csv", index=False)

    # Campaign-local cumulative package (no-scatter).
    if run_series_dirs:
        build_tipping_cumulative_report(
            aggregate_root=campaign_cumulative_root,
            series_dirs=run_series_dirs,
            include_right_panel=True,
        )

    outcomes_for_summary = list(_SENSITIVITY_SUMMARY_OUTCOMES)

    summary_rows: list[dict[str, Any]] = []
    for (factor_name, level_idx, level_val), group in all_runs.groupby(
        ["factor", "level_index", "level_value"],
        sort=True,
    ):
        rec_base: dict[str, Any] = {
            "campaign_id": campaign_id,
            "policy_case": selected_case,
            "factor": str(factor_name),
            "factor_label": _SENSITIVITY_FACTOR_LABELS.get(str(factor_name), str(factor_name)),
            "level_set": "compact5",
            "level_index": _to_int(level_idx),
            "level_value": _to_float(level_val),
            "actual_level_value": float(
                _numeric_series(group, "actual_level_value").dropna().median()
            )
            if "actual_level_value" in group.columns
            and not _numeric_series(group, "actual_level_value").dropna().empty
            else _to_float(level_val),
            "seed_count": int(len(group)),
            "series_count": int(group["series_folder"].astype(str).nunique()) if "series_folder" in group.columns else 0,
            "re_gradient_window_fallback_count": int(
                _numeric_series(group, "re_gradient_window_fallback_flag")
                .fillna(0.0)
                .astype(float)
                .sum()
            ),
        }
        for outcome_name in outcomes_for_summary:
            values = _numeric_series(group, outcome_name).dropna().to_numpy(dtype=float)
            if values.size == 0:
                rec_base[f"{outcome_name}_median"] = float("nan")
                rec_base[f"{outcome_name}_q1"] = float("nan")
                rec_base[f"{outcome_name}_q3"] = float("nan")
                rec_base[f"{outcome_name}_iqr"] = float("nan")
                rec_base[f"{outcome_name}_mean"] = float("nan")
                rec_base[f"{outcome_name}_n"] = 0
                continue
            q1, med, q3 = np.quantile(values, [0.25, 0.50, 0.75])
            rec_base[f"{outcome_name}_median"] = float(med)
            rec_base[f"{outcome_name}_q1"] = float(q1)
            rec_base[f"{outcome_name}_q3"] = float(q3)
            rec_base[f"{outcome_name}_iqr"] = float(q3 - q1)
            rec_base[f"{outcome_name}_mean"] = float(np.mean(values))
            rec_base[f"{outcome_name}_n"] = int(values.size)
        summary_rows.append(rec_base)

    summary_df = pd.DataFrame(summary_rows).sort_values(
        by=["factor", "level_index", "level_value"],
        ascending=[True, True, True],
    )
    summary_df.to_csv(sensitivity_root / "sensitivity_outcome_summary_by_level.csv", index=False)

    metric_map = {
        "tipping_year": "tipping_year_median",
        "re_gradient_pre_tipping_5y": "re_gradient_pre_tipping_5y_median",
        "mean_carbon_price_usd_tco2_policy": "mean_carbon_price_usd_tco2_policy_median",
        "peak_carbon_price_usd_tco2": "peak_carbon_price_usd_tco2_median",
        "max_carbon_price_usd_tco2_policy": "max_carbon_price_usd_tco2_policy_median",
        "carbon_price_at_tipping_year_usd_tco2": "carbon_price_at_tipping_year_usd_tco2_median",
        "carbon_price_slope_usd_tco2_per_year": "carbon_price_slope_usd_tco2_per_year_median",
        "price_trajectory_auc_policy": "price_trajectory_auc_policy_median",
        "mean_ops_emission_kg_policy": "mean_ops_emission_kg_policy_median",
        "mean_ops_emission_intensity_tco2_mwh_policy": "mean_ops_emission_intensity_tco2_mwh_policy_median",
        "max_ops_emission_intensity_tco2_mwh_policy": "max_ops_emission_intensity_tco2_mwh_policy_median",
        "emission_intensity_slope_tco2_mwh_per_year": "emission_intensity_slope_tco2_mwh_per_year_median",
        "emission_intensity_auc_policy": "emission_intensity_auc_policy_median",
        "mean_generation_cost_usd_mwh_policy": "mean_generation_cost_usd_mwh_policy_median",
        "generation_cost_auc_policy": "generation_cost_auc_policy_median",
        "mean_bsr_demand_to_supply_policy": "mean_bsr_demand_to_supply_policy_median",
        "effective_compliance_burden_usd_mwh": "effective_compliance_burden_usd_mwh_median",
        "mean_compliance_cost_saving_share": "mean_compliance_cost_saving_share_median",
        "mean_compliance_cost_saving_usd": "mean_compliance_cost_saving_usd_median",
        "success_raw_tipping": "success_raw_tipping_median",
        "reliability_pass": "reliability_pass_median",
        "success": "success_median",
        "mean_final_tipping_monitor_index": "mean_final_tipping_monitor_index_median",
    }
    base_value_map: dict[str, float] = {
        "benchmark_tightening_rate": _to_float(getattr(sensitivity_base_config, "benchmark_tightening_rate", 0.0)),
        "psam_intake_rate_phi": _to_float(getattr(sensitivity_base_config, "psam_intake_rate_phi", 0.0)),
        "psam_min_adjustment_share_rho": _to_float(getattr(sensitivity_base_config, "psam_min_adjustment_share_rho", 0.0)),
        "psam_min_adjustment_mtco2": _to_float(getattr(sensitivity_base_config, "psam_min_adjustment_mtco2", 0.0)),
        "bau_issuance_ceiling_share": _to_float(getattr(sensitivity_base_config, "bau_issuance_ceiling_share", 0.0)),
    }

    effect_rows: list[dict[str, Any]] = []
    elasticity_base_rows: list[dict[str, Any]] = []
    elasticity_adjacent_rows: list[dict[str, Any]] = []
    for factor_name, factor_group in summary_df.groupby("factor", sort=True):
        levels_available = pd.to_numeric(factor_group["level_value"], errors="coerce").to_numpy(dtype=float)
        if levels_available.size <= 0:
            continue
        base_guess = base_value_map.get(str(factor_name), float("nan"))
        if np.isfinite(base_guess):
            base_idx_pos = int(np.argmin(np.abs(levels_available - base_guess)))
        else:
            base_idx_pos = int(np.floor(levels_available.size / 2))
        base_row = factor_group.iloc[base_idx_pos]
        base_level = float(_to_float(base_row.get("level_value")))
        for outcome_name, med_col in metric_map.items():
            if med_col not in factor_group.columns:
                continue
            base_y = _to_float(base_row.get(med_col))
            for _row in factor_group.itertuples(index=False):
                level_val = _to_float(getattr(_row, "level_value"))
                level_idx_val = _to_int(getattr(_row, "level_index"))
                med_val = _to_float(getattr(_row, med_col))
                effect_rows.append(
                    {
                        "campaign_id": campaign_id,
                        "policy_case": selected_case,
                        "factor": str(factor_name),
                        "factor_label": _SENSITIVITY_FACTOR_LABELS.get(str(factor_name), str(factor_name)),
                        "outcome": outcome_name,
                        "base_level_value": base_level,
                        "level_index": int(level_idx_val),
                        "level_value": float(level_val),
                        "base_median": base_y,
                        "level_median": med_val,
                        "delta_vs_base": float(med_val - base_y),
                        "percent_delta_vs_base": float((med_val - base_y) / base_y * 100.0) if abs(base_y) > 1e-12 else float("nan"),
                    }
                )
                if abs(level_val - base_level) < 1e-12:
                    continue
                elasticity_value, elasticity_defined, elasticity_status = _arc_elasticity(
                    base_level,
                    level_val,
                    base_y,
                    med_val,
                )
                elasticity_base_rows.append(
                    {
                        "campaign_id": campaign_id,
                        "policy_case": selected_case,
                        "factor": str(factor_name),
                        "factor_label": _SENSITIVITY_FACTOR_LABELS.get(str(factor_name), str(factor_name)),
                        "outcome": outcome_name,
                        "base_level_value": base_level,
                        "level_value": float(level_val),
                        "base_median": base_y,
                        "level_median": med_val,
                        "arc_elasticity": elasticity_value,
                        "elasticity_defined_flag": int(elasticity_defined),
                        "elasticity_status": str(elasticity_status),
                    }
                )

            sorted_fg = factor_group.sort_values(by=["level_index", "level_value"])
            for left_idx in range(len(sorted_fg) - 1):
                left_row = sorted_fg.iloc[left_idx]
                right_row = sorted_fg.iloc[left_idx + 1]
                y1 = _to_float(left_row.get(med_col))
                y2 = _to_float(right_row.get(med_col))
                x1 = _to_float(left_row.get("level_value"))
                x2 = _to_float(right_row.get("level_value"))
                elasticity_value, elasticity_defined, elasticity_status = _arc_elasticity(x1, x2, y1, y2)
                elasticity_adjacent_rows.append(
                    {
                        "campaign_id": campaign_id,
                        "policy_case": selected_case,
                        "factor": str(factor_name),
                        "factor_label": _SENSITIVITY_FACTOR_LABELS.get(str(factor_name), str(factor_name)),
                        "outcome": outcome_name,
                        "left_level_value": x1,
                        "right_level_value": x2,
                        "left_median": y1,
                        "right_median": y2,
                        "arc_elasticity": elasticity_value,
                        "elasticity_defined_flag": int(elasticity_defined),
                        "elasticity_status": str(elasticity_status),
                    }
                )

    effect_df = pd.DataFrame(effect_rows)
    effect_df.to_csv(sensitivity_root / "sensitivity_effect_vs_base.csv", index=False)
    elasticity_base_df = pd.DataFrame(elasticity_base_rows)
    elasticity_base_df.to_csv(sensitivity_root / "sensitivity_elasticity_arc_vs_base.csv", index=False)
    elasticity_adjacent_df = pd.DataFrame(elasticity_adjacent_rows)
    elasticity_adjacent_df.to_csv(sensitivity_root / "sensitivity_elasticity_arc_adjacent.csv", index=False)

    trajectory_cols = [
        "mean_carbon_price_usd_tco2_policy_median",
        "carbon_price_slope_usd_tco2_per_year_median",
        "carbon_price_at_tipping_year_usd_tco2_median",
        "carbon_price_at_tipping_year_available_flag_median",
        "price_trajectory_auc_policy_median",
        "mean_ops_emission_intensity_tco2_mwh_policy_median",
        "emission_intensity_slope_tco2_mwh_per_year_median",
        "emission_intensity_auc_policy_median",
        "mean_generation_cost_usd_mwh_policy_median",
        "generation_cost_auc_policy_median",
        "mean_bsr_demand_to_supply_policy_median",
    ]
    available_trajectory_cols = [c for c in trajectory_cols if c in summary_df.columns]
    trajectory_df = summary_df.loc[
        :,
        ["campaign_id", "policy_case", "factor", "factor_label", "level_index", "level_value"] + available_trajectory_cols,
    ].copy()
    trajectory_df.to_csv(sensitivity_root / "sensitivity_trajectory_summary_by_level.csv", index=False)

    mpl: Any = plt
    factor_order = [f for f in valid_factors if f in set(summary_df["factor"].astype(str))]

    def _line_band_figure(outcome_prefix: str, ylabel: str, title: str, filename: str) -> None:
        fig, axes = mpl.subplots(2, 3, figsize=(15.0, 8.2), sharex=False)
        flat_axes = np.asarray(axes).reshape(-1)
        for ax_idx, ax in enumerate(flat_axes):
            if ax_idx >= len(factor_order):
                ax.axis("off")
                continue
            fac = factor_order[ax_idx]
            fac_df = summary_df[summary_df["factor"].astype(str) == str(fac)].sort_values(by=["level_index", "level_value"])
            x = pd.to_numeric(fac_df["level_value"], errors="coerce").to_numpy(dtype=float)
            y = _numeric_series(fac_df, f"{outcome_prefix}_median").to_numpy(dtype=float)
            q1 = _numeric_series(fac_df, f"{outcome_prefix}_q1").to_numpy(dtype=float)
            q3 = _numeric_series(fac_df, f"{outcome_prefix}_q3").to_numpy(dtype=float)
            ax.plot(x, y, marker="o", linewidth=1.8, color="#1E88E5")
            if q1.size == y.size and q3.size == y.size:
                ax.fill_between(x, q1, q3, alpha=0.20, color="#90CAF9", label="IQR")
            ax.set_title(_SENSITIVITY_FACTOR_LABELS.get(str(fac), str(fac)), fontsize=10)
            ax.set_xlabel("Slider level")
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.25, axis="both")
        fig.suptitle(title, fontsize=12)
        fig.tight_layout()
        fig.savefig(sensitivity_root / filename, dpi=200)
        mpl.close(fig)

    _line_band_figure(
        "tipping_year",
        "Tipping year (median, IQR)",
        "Sensitivity: Tipping Year vs Slider (median + IQR)",
        "fig_sensitivity_tipping_year_vs_slider.png",
    )
    _line_band_figure(
        "re_gradient_pre_tipping_5y",
        "RE gradient in [t_tip-5, t_tip]",
        "Sensitivity: Renewable Gradient Before Tipping vs Slider (median + IQR)",
        "fig_sensitivity_re_gradient_pretip_vs_slider.png",
    )

    fig3, axes3 = mpl.subplots(2, 3, figsize=(15.0, 8.2), sharex=False)
    flat3 = np.asarray(axes3).reshape(-1)
    for ax_idx, ax in enumerate(flat3):
        if ax_idx >= len(factor_order):
            ax.axis("off")
            continue
        fac = factor_order[ax_idx]
        fac_df = summary_df[summary_df["factor"].astype(str) == str(fac)].sort_values(by=["level_index", "level_value"])
        x = pd.to_numeric(fac_df["level_value"], errors="coerce").to_numpy(dtype=float)
        mean_price = _numeric_series(
            fac_df,
            "mean_carbon_price_usd_tco2_policy_median",
        ).to_numpy(dtype=float)
        tip_price = _numeric_series(
            fac_df,
            "carbon_price_at_tipping_year_usd_tco2_median",
        ).to_numpy(dtype=float)
        max_price = _numeric_series(
            fac_df,
            "max_carbon_price_usd_tco2_policy_median",
        ).fillna(_numeric_series(fac_df, "peak_carbon_price_usd_tco2_median")).to_numpy(dtype=float)
        slope_price = _numeric_series(
            fac_df,
            "carbon_price_slope_usd_tco2_per_year_median",
        ).to_numpy(dtype=float)
        auc_price = _numeric_series(
            fac_df,
            "price_trajectory_auc_policy_median",
        ).to_numpy(dtype=float)
        ax.plot(x, mean_price, marker="o", linewidth=1.7, color="#1565C0", label="Mean price")
        ax.plot(x, max_price, marker="P", linewidth=1.3, linestyle="--", color="#0D47A1", label="Maximum price")
        ax.plot(x, tip_price, marker="D", linewidth=1.4, linestyle="-.", color="#00897B", label="Price at tipping year")
        ax2 = ax.twinx()
        ax2.plot(x, slope_price, marker="s", linewidth=1.3, linestyle="--", color="#6A1B9A", label="Price slope")
        ax2.plot(x, auc_price, marker="^", linewidth=1.2, linestyle=":", color="#EF6C00", label="Price AUC")
        ax.set_title(_SENSITIVITY_FACTOR_LABELS.get(str(fac), str(fac)), fontsize=10)
        ax.set_xlabel("Slider level")
        ax.set_ylabel("Mean carbon price")
        ax2.set_ylabel("Slope / AUC")
        ax.grid(alpha=0.2)
        handles_l, labels_l = ax.get_legend_handles_labels()
        handles_r, labels_r = ax2.get_legend_handles_labels()
        ax.legend(handles_l + handles_r, labels_l + labels_r, fontsize=7, loc="best")
    fig3.suptitle("Sensitivity: Carbon Price Trajectory Proxies vs Slider", fontsize=12)
    fig3.tight_layout()
    fig3.savefig(sensitivity_root / "fig_sensitivity_carbon_price_trajectory_vs_slider.png", dpi=200)
    mpl.close(fig3)

    fig4, axes4 = mpl.subplots(2, 3, figsize=(15.0, 8.2), sharex=False)
    flat4 = np.asarray(axes4).reshape(-1)
    for ax_idx, ax in enumerate(flat4):
        if ax_idx >= len(factor_order):
            ax.axis("off")
            continue
        fac = factor_order[ax_idx]
        fac_df = summary_df[summary_df["factor"].astype(str) == str(fac)].sort_values(by=["level_index", "level_value"])
        x = pd.to_numeric(fac_df["level_value"], errors="coerce").to_numpy(dtype=float)
        em_int = _numeric_series(
            fac_df,
            "mean_ops_emission_intensity_tco2_mwh_policy_median",
        ).to_numpy(dtype=float)
        max_em_int = _numeric_series(
            fac_df,
            "max_ops_emission_intensity_tco2_mwh_policy_median",
        ).to_numpy(dtype=float)
        gen_cost = _numeric_series(
            fac_df,
            "mean_generation_cost_usd_mwh_policy_median",
        ).to_numpy(dtype=float)
        bsr = _numeric_series(
            fac_df,
            "mean_bsr_demand_to_supply_policy_median",
        ).to_numpy(dtype=float)
        ax.plot(x, em_int, marker="o", linewidth=1.6, color="#2E7D32", label="Emission intensity")
        ax.plot(x, max_em_int, marker="P", linewidth=1.2, linestyle="--", color="#1B5E20", label="Max emission intensity")
        ax2 = ax.twinx()
        ax2.plot(x, gen_cost, marker="s", linewidth=1.3, linestyle="--", color="#C62828", label="Generation cost")
        ax2.plot(x, bsr, marker="^", linewidth=1.2, linestyle=":", color="#6D4C41", label="BSR")
        ax.set_title(_SENSITIVITY_FACTOR_LABELS.get(str(fac), str(fac)), fontsize=10)
        ax.set_xlabel("Slider level")
        ax.set_ylabel("Emission intensity")
        ax2.set_ylabel("Cost / BSR")
        ax.grid(alpha=0.2)
        handles_l, labels_l = ax.get_legend_handles_labels()
        handles_r, labels_r = ax2.get_legend_handles_labels()
        ax.legend(handles_l + handles_r, labels_l + labels_r, fontsize=7, loc="best")
    fig4.suptitle("Sensitivity: Emission, Cost, and BSR vs Slider", fontsize=12)
    fig4.tight_layout()
    fig4.savefig(sensitivity_root / "fig_sensitivity_emission_cost_bsr_vs_slider.png", dpi=200)
    mpl.close(fig4)

    heatmap_outcomes = [
        "tipping_year",
        "re_gradient_pre_tipping_5y",
        "mean_carbon_price_usd_tco2_policy",
        "carbon_price_at_tipping_year_usd_tco2",
        "price_trajectory_auc_policy",
        "mean_ops_emission_intensity_tco2_mwh_policy",
        "mean_generation_cost_usd_mwh_policy",
        "mean_bsr_demand_to_supply_policy",
        "success",
        "reliability_pass",
        "mean_final_tipping_monitor_index",
    ]
    heat_rows: list[dict[str, Any]] = []
    for fac in factor_order:
        fac_df = (
            elasticity_base_df[elasticity_base_df["factor"].astype(str) == str(fac)]
            if not elasticity_base_df.empty
            else pd.DataFrame()
        )
        if fac_df.empty:
            continue
        for outcome_name in heatmap_outcomes:
            sub = fac_df[fac_df["outcome"].astype(str) == str(outcome_name)].copy()
            if sub.empty:
                continue
            sub["distance_to_base"] = (
                pd.to_numeric(sub["level_value"], errors="coerce")
                - pd.to_numeric(sub["base_level_value"], errors="coerce")
            ).abs()
            sub = sub.sort_values(by=["distance_to_base"], ascending=False)
            rec = _records_with_str_keys(sub.iloc[[0]])[0]
            heat_rows.append(
                {
                    "factor": str(fac),
                    "outcome": outcome_name,
                    "arc_elasticity": _to_float(rec.get("arc_elasticity")),
                    "elasticity_defined_flag": _to_int(rec.get("elasticity_defined_flag")),
                }
            )
    heat_df = pd.DataFrame(heat_rows)
    if not heat_df.empty:
        pivot = heat_df.pivot(index="outcome", columns="factor", values="arc_elasticity")
        mat = pivot.to_numpy(dtype=float)
        finite_abs = np.abs(mat[np.isfinite(mat)])
        vmax = float(np.max(finite_abs)) if finite_abs.size > 0 else 1.0
        vmax = max(1e-6, vmax)
        fig5, ax5 = mpl.subplots(figsize=(12.5, 6.5))
        img = ax5.imshow(mat, cmap="coolwarm", vmin=-vmax, vmax=vmax, aspect="auto")
        ax5.set_xticks(np.arange(pivot.shape[1], dtype=int))
        ax5.set_yticks(np.arange(pivot.shape[0], dtype=int))
        ax5.set_xticklabels(
            [_SENSITIVITY_FACTOR_LABELS.get(str(v), str(v)) for v in pivot.columns.tolist()],
            rotation=30,
            ha="right",
        )
        ax5.set_yticklabels(pivot.index.tolist())
        for r in range(pivot.shape[0]):
            for c in range(pivot.shape[1]):
                val = mat[r, c]
                if not np.isfinite(val):
                    label = "NA"
                    text_color = "black"
                else:
                    label = f"{val:.2f}"
                    text_color = "white" if abs(val) > (0.55 * vmax) else "black"
                ax5.text(c, r, label, ha="center", va="center", fontsize=8, color=text_color)
        ax5.set_title("Arc Elasticity Heatmap vs Base Level (median outcomes)")
        cbar = fig5.colorbar(img, ax=ax5)
        cbar.set_label("Arc elasticity")
        fig5.tight_layout()
        fig5.savefig(sensitivity_root / "fig_sensitivity_elasticity_heatmap.png", dpi=200)
        mpl.close(fig5)
    else:
        fig5, ax5 = mpl.subplots(figsize=(8.0, 4.0))
        ax5.text(
            0.5,
            0.5,
            "No finite elasticity values available.",
            ha="center",
            va="center",
            transform=ax5.transAxes,
        )
        ax5.axis("off")
        fig5.tight_layout()
        fig5.savefig(sensitivity_root / "fig_sensitivity_elasticity_heatmap.png", dpi=200)
        mpl.close(fig5)

    manifest_payload: dict[str, Any] = {
        "campaign_id": campaign_id,
        "generated_at": datetime.now().isoformat(),
        "selected_case": selected_case,
        "selected_case_label": _policy_label(selected_case),
        "ets_mode": "ets_on" if bool(getattr(sensitivity_base_config, "enable_carbon_market", False)) else "ets_off",
        "level_set": "compact5",
        "factor_levels": _SENSITIVITY_COMPACT5_LEVELS,
        "requested_factors": valid_factors,
        "completed_factors": sorted(summary_df["factor"].astype(str).unique().tolist()),
        "skipped_factors": skipped_factors,
        "lhs_samples": 1,
        "seeds_per_sample": int(max(1, int(seeds_per_sample))),
        "fixed_uncertainty_lock": {
            "active_uncertainties": [],
            "demand_growth_multiplier": 1.0,
            "fuel_price_multiplier": 1.0,
            "renewable_return_multiplier": 1.0,
            "technology_learning_multiplier": 1.0,
            "auction_share": f"{_SENSITIVITY_FIXED_AUCTION_SHARE} unless auction_share is the active sweep factor",
            "reserve_absorb_share": _SENSITIVITY_FIXED_RESERVE_ABSORB_SHARE,
        },
        "metrics": {
            "elasticity_method": "arc",
            "aggregation": "median_iqr",
            "tipping_window_definition": "[t_tip-5, t_tip] fallback_last5_policy_years",
            "trajectory_representation": [
                "mean_carbon_price_usd_tco2_policy",
                "carbon_price_at_tipping_year_usd_tco2",
                "carbon_price_slope_usd_tco2_per_year",
                "price_trajectory_auc_policy",
                "mean_ops_emission_intensity_tco2_mwh_policy",
                "emission_intensity_slope_tco2_mwh_per_year",
                "emission_intensity_auc_policy",
                "mean_generation_cost_usd_mwh_policy",
                "generation_cost_auc_policy",
            ],
        },
        "fallback_counts": {
            "re_gradient_window_fallback_count": int(
                _numeric_series(all_runs, "re_gradient_window_fallback_flag")
                .fillna(0.0)
                .sum()
            ),
        },
        "paths": {
            "campaign_root": str(campaign_root),
            "series_root": str(campaign_series_root),
            "cumulative_root": str(campaign_cumulative_root),
            "sensitivity_root": str(sensitivity_root),
            "manifest_root": str(campaign_manifest_root),
        },
    }

    for out_path in [
        campaign_manifest_root / "campaign_manifest.json",
        sensitivity_root / "campaign_manifest.json",
    ]:
        out_path.write_text(
            json.dumps(_json_safe(manifest_payload), indent=2),
            encoding="utf-8",
        )

    print(f"[SENSITIVITY] Complete. Campaign root: {campaign_root}", flush=True)


def _write_targeted_interaction_figures(
    *,
    interaction_root: Path,
    summary_df: pd.DataFrame,
    contrast_summary_df: pd.DataFrame,
    design: dict[str, Any],
) -> list[str]:
    """Write thesis-oriented factorial interaction figures from compact runs."""
    figure_names: list[str] = []
    if summary_df.empty:
        return figure_names

    factor_a = str(design.get("factor_a", "factor_a"))
    factor_b = str(design.get("factor_b", "factor_b"))
    factor_a_label = str(design.get("factor_a_label", _SENSITIVITY_FACTOR_LABELS.get(factor_a, factor_a)))
    factor_b_label = str(design.get("factor_b_label", _SENSITIVITY_FACTOR_LABELS.get(factor_b, factor_b)))

    combo_map: dict[str, pd.Series[Any]] = {}
    for _, row in summary_df.iterrows():
        combo_map[str(row.get("combo_id", ""))] = row

    # Older targeted-interaction outputs only stored combo IDs/labels in the
    # summary table, while the actual low/high/center factor values live in
    # the design definition. Keep the plotter backward-compatible so existing
    # campaigns can be given figures without rerunning the simulations.
    design_combo_map: dict[str, dict[str, Any]] = {}
    for combo_obj in cast(Sequence[Any], design.get("combos", [])):
        if isinstance(combo_obj, dict):
            combo = cast(dict[str, Any], combo_obj)
            combo_id = str(combo.get("combo_id", ""))
            if combo_id:
                design_combo_map[combo_id] = combo

    def _value(combo_id: str, outcome_name: str) -> float:
        row = combo_map.get(combo_id)
        if row is None:
            return float("nan")
        return _to_float(row.get(f"{outcome_name}_median", float("nan")))

    def _combo_axis_value(combo_id: str, factor_name: str) -> float:
        row = combo_map.get(combo_id)
        if row is not None:
            for col_name in (
                f"{factor_name}_value",
                factor_name,
                "factor_a_value" if factor_name == factor_a else "factor_b_value",
            ):
                val = _to_float(row.get(col_name, float("nan")))
                if np.isfinite(val):
                    return val
        combo = design_combo_map.get(combo_id)
        if combo is not None:
            val = _to_float(combo.get(factor_name, float("nan")))
            if np.isfinite(val):
                return val
        return float("nan")

    x_low = _combo_axis_value("LL", factor_a)
    x_high = _combo_axis_value("HL", factor_a)
    if not np.isfinite(x_low):
        x_low = _combo_axis_value("LH", factor_a)
    if not np.isfinite(x_high):
        x_high = _combo_axis_value("HH", factor_a)
    x_vals = np.asarray([x_low, x_high], dtype=float)
    b_low = _combo_axis_value("LL", factor_b)
    b_high = _combo_axis_value("LH", factor_b)
    if not np.isfinite(b_low):
        b_low = _combo_axis_value("HL", factor_b)
    if not np.isfinite(b_high):
        b_high = _combo_axis_value("HH", factor_b)

    plt_any: Any = plt
    fig, axes = plt_any.subplots(2, 4, figsize=(16.0, 7.8), sharex=False)
    fig_any: Any = fig
    flat_axes = np.asarray(axes).reshape(-1)
    for ax_idx, (outcome_name, outcome_label) in enumerate(_INTERACTION_FIGURE_OUTCOMES):
        ax: Any = flat_axes[ax_idx]
        y_low_b = np.asarray([_value("LL", outcome_name), _value("HL", outcome_name)], dtype=float)
        y_high_b = np.asarray([_value("LH", outcome_name), _value("HH", outcome_name)], dtype=float)
        ax.plot(
            x_vals,
            y_low_b,
            marker="o",
            linestyle="-",
            linewidth=1.4,
            color="#1565C0",
            label=f"{factor_b_label} low ({b_low:g})" if np.isfinite(b_low) else f"{factor_b_label} low",
        )
        ax.plot(
            x_vals,
            y_high_b,
            marker="s",
            linestyle="--",
            linewidth=1.4,
            color="#C62828",
            label=f"{factor_b_label} high ({b_high:g})" if np.isfinite(b_high) else f"{factor_b_label} high",
        )
        center_y = _value("C", outcome_name)
        center_x = _combo_axis_value("C", factor_a)
        if np.isfinite(center_x) and np.isfinite(center_y):
            ax.scatter(
                [center_x],
                [center_y],
                marker="*",
                s=80,
                color="#F9A825",
                edgecolor="#333333",
                linewidth=0.4,
                label="Center",
                zorder=4,
            )
        y_all = np.concatenate([y_low_b, y_high_b, np.asarray([center_y], dtype=float)])
        finite_y = y_all[np.isfinite(y_all)]
        if finite_y.size > 0 and np.ptp(finite_y) <= 1e-10:
            center = float(finite_y[0])
            pad = 2.0 if outcome_name == "tipping_year" else max(abs(center) * 0.01, 1e-6)
            ax.set_ylim(center - pad, center + pad)
        ax.set_title(outcome_label, fontsize=9)
        ax.set_xlabel(factor_a_label, fontsize=8)
        ax.grid(alpha=0.22)
        ax.tick_params(axis="both", labelsize=8)
        if ax_idx == 0:
            ax.legend(fontsize=7, loc="best")
    fig_any.suptitle(
        f"Targeted interaction response: {factor_a_label} x {factor_b_label}",
        fontsize=13,
    )
    fig_any.tight_layout(rect=(0, 0, 1, 0.95))
    out_name = "fig_interaction_factorial_response.png"
    fig_any.savefig(interaction_root / out_name, dpi=220)
    plt.close(fig)
    figure_names.append(out_name)

    fig_h, axes_h = plt_any.subplots(2, 4, figsize=(16.0, 7.8))
    fig_h_any: Any = fig_h
    flat_h = np.asarray(axes_h).reshape(-1)
    for ax_idx, (outcome_name, outcome_label) in enumerate(_INTERACTION_FIGURE_OUTCOMES):
        ax: Any = flat_h[ax_idx]
        matrix = np.asarray(
            [
                [_value("LL", outcome_name), _value("HL", outcome_name)],
                [_value("LH", outcome_name), _value("HH", outcome_name)],
            ],
            dtype=float,
        )
        finite = matrix[np.isfinite(matrix)]
        if finite.size == 0:
            ax.axis("off")
            continue
        im = ax.imshow(matrix, cmap="viridis", aspect="auto")
        ax.set_title(outcome_label, fontsize=9)
        ax.set_xticks([0, 1], labels=[f"low\n{x_low:g}", f"high\n{x_high:g}"])
        ax.set_yticks([0, 1], labels=[f"low\n{b_low:g}", f"high\n{b_high:g}"])
        ax.set_xlabel(factor_a_label, fontsize=8)
        ax.set_ylabel(factor_b_label, fontsize=8)
        ax.tick_params(axis="both", labelsize=8)
        for r in range(2):
            for c in range(2):
                val = matrix[r, c]
                if np.isfinite(val):
                    ax.text(c, r, f"{val:.3g}", ha="center", va="center", fontsize=8, color="white")
        fig_h_any.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
    fig_h_any.suptitle(
        f"Targeted interaction 2x2 outcome surface: {factor_a_label} x {factor_b_label}",
        fontsize=13,
    )
    fig_h_any.tight_layout(rect=(0, 0, 1, 0.95))
    out_name = "fig_interaction_outcome_heatmaps.png"
    fig_h_any.savefig(interaction_root / out_name, dpi=220)
    plt.close(fig_h)
    figure_names.append(out_name)

    if not contrast_summary_df.empty:
        contrast_plot = contrast_summary_df[
            contrast_summary_df["outcome"].astype(str).isin([name for name, _ in _INTERACTION_FIGURE_OUTCOMES])
        ].copy()
        if not contrast_plot.empty:
            label_map = dict(_INTERACTION_FIGURE_OUTCOMES)
            contrast_plot["label"] = contrast_plot["outcome"].astype(str).map(label_map).fillna(
                contrast_plot["outcome"].astype(str)
            )
            contrast_plot = contrast_plot.iloc[::-1].reset_index(drop=True)
            med = _numeric_series(contrast_plot, "median_interaction_contrast").to_numpy(dtype=float)
            q1 = _numeric_series(contrast_plot, "q1_interaction_contrast").to_numpy(dtype=float)
            q3 = _numeric_series(contrast_plot, "q3_interaction_contrast").to_numpy(dtype=float)
            left_err = np.maximum(med - q1, 0.0)
            right_err = np.maximum(q3 - med, 0.0)
            y = np.arange(len(contrast_plot))
            fig_c, ax_c = plt_any.subplots(figsize=(10.5, 6.2))
            fig_c_any: Any = fig_c
            ax_c_any: Any = ax_c
            ax_c_any.axvline(0.0, color="#444444", linewidth=0.9, linestyle="--")
            ax_c_any.errorbar(
                med,
                y,
                xerr=np.vstack([left_err, right_err]),
                fmt="o",
                color="#1565C0",
                ecolor="#1565C0",
                elinewidth=1.1,
                capsize=3,
            )
            ax_c_any.set_yticks(y, labels=contrast_plot["label"].astype(str).tolist())
            ax_c_any.set_xlabel("Interaction contrast HH - LH - HL + LL (median with IQR)")
            ax_c_any.set_title(f"Targeted interaction contrast: {factor_a_label} x {factor_b_label}")
            ax_c_any.grid(axis="x", alpha=0.22)
            fig_c_any.tight_layout()
            out_name = "fig_interaction_contrast_summary.png"
            fig_c_any.savefig(interaction_root / out_name, dpi=220)
            plt.close(fig_c)
            figure_names.append(out_name)

    pd.DataFrame(
        [
            {
                "figure": name,
                "description": {
                    "fig_interaction_factorial_response.png": "Line response plot for low/high levels of each factor plus the center design point.",
                    "fig_interaction_outcome_heatmaps.png": "2x2 outcome-surface heatmaps for low/high factor combinations.",
                    "fig_interaction_contrast_summary.png": "Median interaction contrast with IQR by outcome.",
                }.get(name, ""),
            }
            for name in figure_names
        ]
    ).to_csv(interaction_root / "interaction_figure_manifest.csv", index=False)
    return figure_names


def run_tipping_targeted_interaction(
    *,
    base_config: ModelConfig,
    campaign_series_root: Path,
    campaign_cumulative_root: Path,
    campaign_manifest_root: Path,
    campaign_id: str,
    interaction_design: str,
    seeds_per_sample: int = 3,
    eoi_window: int = 5,
    parallel_workers: int = 1,
    fast_mode_skip_reliability: bool = False,
    fast_mode_skip_detailed_market_records: bool = False,
    worker_max_tasks_per_child: int = 6,
    max_queued_futures_per_worker: int = 2,
    export_outputs: bool = True,
) -> None:
    """Run a small 2x2+center interaction campaign for thesis sensitivity checks."""
    design_key = str(interaction_design).strip().lower()
    design = _TARGETED_INTERACTION_DESIGNS.get(design_key)
    if design is None:
        valid = ", ".join(sorted(_TARGETED_INTERACTION_DESIGNS))
        raise ValueError(f"Unknown interaction_design={interaction_design!r}. Valid: {valid}")

    campaign_series_root.mkdir(parents=True, exist_ok=True)
    campaign_cumulative_root.mkdir(parents=True, exist_ok=True)
    campaign_manifest_root.mkdir(parents=True, exist_ok=True)
    campaign_root = _campaign_root_from_paths(
        campaign_series_root=campaign_series_root,
        campaign_cumulative_root=campaign_cumulative_root,
        campaign_manifest_root=campaign_manifest_root,
    )
    interaction_root = campaign_root / "sensitivity" / f"interaction_{design_key}"
    interaction_root.mkdir(parents=True, exist_ok=True)

    selected_case = str(design.get("selected_case", "strong_benchmark_psam"))
    factor_a = str(design["factor_a"])
    factor_b = str(design["factor_b"])
    fixed_values = cast(dict[str, float], design.get("fixed_values", {}))
    combos = cast(list[dict[str, Any]], design.get("combos", []))
    run_design_rows: list[dict[str, Any]] = []
    run_frames: list[pd.DataFrame] = []
    run_series_dirs: list[Path] = []

    sensitivity_base_config = replace(
        base_config,
        auction_share=_SENSITIVITY_FIXED_AUCTION_SHARE,
        reserve_absorb_share=_SENSITIVITY_FIXED_RESERVE_ABSORB_SHARE,
        demand_growth_multiplier=1.0,
        fuel_price_multiplier=1.0,
        renewable_return_multiplier=1.0,
        technology_learning_multiplier=1.0,
    )

    print(f"[INTERACTION] Starting targeted interaction: {design_key}", flush=True)
    for combo_idx, combo in enumerate(combos):
        combo_id = str(combo.get("combo_id", f"C{combo_idx + 1}"))
        combo_label = str(combo.get("combo_label", combo_id))
        combo_values: dict[str, float] = {
            key: _to_float(value)
            for key, value in {**fixed_values, **combo}.items()
            if key not in {"combo_id", "combo_label"}
        }
        level_cfg = replace(sensitivity_base_config, **combo_values)
        series_name = _slugify_name(
            f"{selected_case}__interaction_{design_key}__{combo_id}",
            fallback="interaction_series",
        )
        series_dir = campaign_series_root / series_name
        series_dir.mkdir(parents=True, exist_ok=True)

        print(
            f"[INTERACTION] design={design_key} combo={combo_id} "
            f"{factor_a}={combo_values.get(factor_a, float('nan')):.6g} "
            f"{factor_b}={combo_values.get(factor_b, float('nan')):.6g}",
            flush=True,
        )
        run_tipping_study(
            base_config=level_cfg,
            output_dir=series_dir,
            lhs_samples=1,
            seeds_per_sample=max(1, int(seeds_per_sample)),
            eoi_window=max(3, int(eoi_window)),
            active_uncertainties=[],
            policy_cases=[selected_case],
            export_outputs=bool(export_outputs),
            parallel_workers=max(1, int(parallel_workers)),
            fast_mode_skip_reliability=bool(fast_mode_skip_reliability),
            fast_mode_skip_detailed_market_records=bool(fast_mode_skip_detailed_market_records),
            aggregate_root=None,
            worker_max_tasks_per_child=max(0, int(worker_max_tasks_per_child)),
            max_queued_futures_per_worker=max(1, int(max_queued_futures_per_worker)),
        )
        summary_path = series_dir / "tipping_run_summary.csv"
        if summary_path.exists():
            frame = pd.read_csv(summary_path)
            frame["campaign_id"] = campaign_id
            frame["interaction_design"] = design_key
            frame["interaction_label"] = str(design.get("label", design_key))
            frame["combo_id"] = combo_id
            frame["combo_label"] = combo_label
            frame["factor_a"] = factor_a
            frame["factor_b"] = factor_b
            frame["factor_a_value"] = combo_values.get(factor_a, float("nan"))
            frame["factor_b_value"] = combo_values.get(factor_b, float("nan"))
            frame["series_folder"] = str(series_dir)
            run_frames.append(frame)
        run_series_dirs.append(series_dir)

        design_row = {
            "campaign_id": campaign_id,
            "interaction_design": design_key,
            "interaction_label": str(design.get("label", design_key)),
            "selected_case": selected_case,
            "combo_index": combo_idx,
            "combo_id": combo_id,
            "combo_label": combo_label,
            "factor_a": factor_a,
            "factor_a_label": str(design.get("factor_a_label", factor_a)),
            "factor_a_value": combo_values.get(factor_a, float("nan")),
            "factor_b": factor_b,
            "factor_b_label": str(design.get("factor_b_label", factor_b)),
            "factor_b_value": combo_values.get(factor_b, float("nan")),
            "benchmark_tightening_rate": _to_float(getattr(level_cfg, "benchmark_tightening_rate", 0.0)),
            "psam_intake_rate_phi": _to_float(getattr(level_cfg, "psam_intake_rate_phi", 0.0)),
            "psam_min_adjustment_share_rho": _to_float(getattr(level_cfg, "psam_min_adjustment_share_rho", 0.0)),
            "psam_min_adjustment_mtco2": _to_float(getattr(level_cfg, "psam_min_adjustment_mtco2", 0.0)),
            "bau_issuance_ceiling_share": _to_float(getattr(level_cfg, "bau_issuance_ceiling_share", 0.0)),
            "auction_share": _to_float(getattr(level_cfg, "auction_share", 0.0)),
            "reserve_absorb_share": _to_float(getattr(level_cfg, "reserve_absorb_share", 0.0)),
            "demand_growth_multiplier": _to_float(getattr(level_cfg, "demand_growth_multiplier", 0.0)),
            "fuel_price_multiplier": _to_float(getattr(level_cfg, "fuel_price_multiplier", 0.0)),
            "renewable_return_multiplier": _to_float(getattr(level_cfg, "renewable_return_multiplier", 0.0)),
            "technology_learning_multiplier": _to_float(getattr(level_cfg, "technology_learning_multiplier", 0.0)),
            "series_folder": str(series_dir),
        }
        run_design_rows.append(design_row)

    design_df = pd.DataFrame(run_design_rows)
    design_df.to_csv(interaction_root / "interaction_design_matrix.csv", index=False)
    design_df.to_csv(campaign_manifest_root / f"interaction_{design_key}_design_matrix.csv", index=False)

    if run_series_dirs:
        build_tipping_cumulative_report(
            aggregate_root=campaign_cumulative_root,
            series_dirs=run_series_dirs,
            include_right_panel=True,
        )

    all_runs = pd.concat(run_frames, ignore_index=True) if run_frames else pd.DataFrame()
    all_runs.to_csv(interaction_root / "interaction_seed_runs.csv", index=False)

    summary_rows: list[dict[str, Any]] = []
    if not all_runs.empty:
        for combo_id, group in all_runs.groupby("combo_id", sort=True):
            combo_match = design_df[design_df["combo_id"].astype(str) == str(combo_id)]
            base_row = combo_match.iloc[0].to_dict() if not combo_match.empty else {}
            rec: dict[str, Any] = {
                "campaign_id": campaign_id,
                "interaction_design": design_key,
                "combo_id": str(combo_id),
                "combo_label": str(base_row.get("combo_label", combo_id)),
                "factor_a_value": _to_float(base_row.get("factor_a_value")),
                "factor_b_value": _to_float(base_row.get("factor_b_value")),
                "seed_count": int(len(group)),
            }
            for outcome_name in _SENSITIVITY_SUMMARY_OUTCOMES:
                values = _numeric_series(group, outcome_name).dropna().to_numpy(dtype=float)
                if values.size == 0:
                    rec[f"{outcome_name}_median"] = float("nan")
                    rec[f"{outcome_name}_q1"] = float("nan")
                    rec[f"{outcome_name}_q3"] = float("nan")
                    rec[f"{outcome_name}_n"] = 0
                    continue
                q1, med, q3 = np.quantile(values, [0.25, 0.50, 0.75])
                rec[f"{outcome_name}_median"] = float(med)
                rec[f"{outcome_name}_q1"] = float(q1)
                rec[f"{outcome_name}_q3"] = float(q3)
                rec[f"{outcome_name}_n"] = int(values.size)
            summary_rows.append(rec)
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(interaction_root / "interaction_outcome_summary_by_combo.csv", index=False)

    contrast_rows: list[dict[str, Any]] = []
    contrast_summary_rows: list[dict[str, Any]] = []
    if not all_runs.empty and {"LL", "LH", "HL", "HH"}.issubset(set(all_runs["combo_id"].astype(str))):
        for seed_key, seed_group in all_runs.groupby(["sample_id", "seed"], sort=True):
            combo_map = {
                str(row["combo_id"]): row
                for _, row in seed_group.drop_duplicates(subset=["combo_id"]).iterrows()
            }
            if not {"LL", "LH", "HL", "HH"}.issubset(combo_map):
                continue
            sample_id, seed = seed_key
            for outcome_name in _SENSITIVITY_SUMMARY_OUTCOMES:
                vals = {
                    cid: _to_float(combo_map[cid].get(outcome_name))
                    for cid in ("LL", "LH", "HL", "HH")
                }
                if not all(np.isfinite(v) for v in vals.values()):
                    continue
                contrast = vals["HH"] - vals["LH"] - vals["HL"] + vals["LL"]
                contrast_rows.append(
                    {
                        "campaign_id": campaign_id,
                        "interaction_design": design_key,
                        "sample_id": _to_int(sample_id),
                        "seed": _to_int(seed),
                        "outcome": outcome_name,
                        "interaction_contrast_hh_minus_lh_minus_hl_plus_ll": float(contrast),
                        "ll_value": vals["LL"],
                        "lh_value": vals["LH"],
                        "hl_value": vals["HL"],
                        "hh_value": vals["HH"],
                    }
                )
    contrast_df = pd.DataFrame(contrast_rows)
    contrast_df.to_csv(interaction_root / "interaction_contrast_by_seed.csv", index=False)
    if not contrast_df.empty:
        for outcome_name, group in contrast_df.groupby("outcome", sort=True):
            values = _numeric_series(group, "interaction_contrast_hh_minus_lh_minus_hl_plus_ll").dropna().to_numpy(dtype=float)
            if values.size == 0:
                continue
            q1, med, q3 = np.quantile(values, [0.25, 0.50, 0.75])
            pos = int(np.sum(values > 0.0))
            neg = int(np.sum(values < 0.0))
            zero = int(np.sum(np.isclose(values, 0.0)))
            contrast_summary_rows.append(
                {
                    "campaign_id": campaign_id,
                    "interaction_design": design_key,
                    "outcome": outcome_name,
                    "n": int(values.size),
                    "median_interaction_contrast": float(med),
                    "q1_interaction_contrast": float(q1),
                    "q3_interaction_contrast": float(q3),
                    "min_interaction_contrast": float(np.min(values)),
                    "max_interaction_contrast": float(np.max(values)),
                    "positive_count": pos,
                    "negative_count": neg,
                    "zero_count": zero,
                    "sign_consistency_share": float(max(pos, neg, zero) / values.size),
                }
            )
    contrast_summary_df = pd.DataFrame(contrast_summary_rows)
    contrast_summary_df.to_csv(
        interaction_root / "interaction_contrast_summary.csv",
        index=False,
    )
    figure_names = _write_targeted_interaction_figures(
        interaction_root=interaction_root,
        summary_df=summary_df,
        contrast_summary_df=contrast_summary_df,
        design=design,
    )

    manifest_payload = {
        "campaign_id": campaign_id,
        "mode": "targeted_interaction",
        "interaction_design": design_key,
        "interaction_label": str(design.get("label", design_key)),
        "selected_case": selected_case,
        "design": _json_safe(design),
        "seeds_per_combo": max(1, int(seeds_per_sample)),
        "fixed_assumptions": {
            "auction_share": _SENSITIVITY_FIXED_AUCTION_SHARE,
            "reserve_absorb_share": _SENSITIVITY_FIXED_RESERVE_ABSORB_SHARE,
            "demand_growth_multiplier": 1.0,
            "fuel_price_multiplier": 1.0,
            "renewable_return_multiplier": 1.0,
            "technology_learning_multiplier": 1.0,
        },
        "interaction_formula": "HH - LH - HL + LL",
        "figures": figure_names,
        "paths": {
            "campaign_root": str(campaign_root),
            "series_root": str(campaign_series_root),
            "cumulative_root": str(campaign_cumulative_root),
            "interaction_root": str(interaction_root),
            "manifest_root": str(campaign_manifest_root),
        },
    }
    for out_path in [
        campaign_manifest_root / f"interaction_{design_key}_manifest.json",
        interaction_root / "interaction_manifest.json",
    ]:
        out_path.write_text(json.dumps(_json_safe(manifest_payload), indent=2), encoding="utf-8")

    print(f"[INTERACTION] Complete. Campaign root: {campaign_root}", flush=True)
