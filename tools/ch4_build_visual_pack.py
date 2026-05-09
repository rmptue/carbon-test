"""Build a Chapter 4 visual and table pack from cumulative tipping-study outputs.

This is a no-rerun builder: it only reads existing cumulative artifacts in
`output/tipping-study` and writes a timestamped package in `output/chapter4`.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch


DEFAULT_SOURCE_ROOT = Path("output/tipping-study")
DEFAULT_OUTPUT_ROOT = Path("output/chapter4")
DEFAULT_CONTROL_CASE = "no_psam_weak_benchmark"
DEFAULT_PREFERRED_PACKAGE = "strong_benchmark_psam"

POLICY_ORDER = [
    "no_psam_weak_benchmark",
    "strong_benchmark_only",
    "psam_only",
    "strong_benchmark_psam",
]

POLICY_LABEL_FALLBACK = {
    "no_psam_weak_benchmark": "ETS-off null baseline (no policy)",
    "strong_benchmark_only": "Strong benchmark only",
    "psam_only": "PSAM only",
    "strong_benchmark_psam": "Strong benchmark + PSAM",
}

POLICY_COLORS = {
    "no_psam_weak_benchmark": "#607D8B",
    "strong_benchmark_only": "#1E88E5",
    "psam_only": "#8E24AA",
    "strong_benchmark_psam": "#2E7D32",
}

POLICY_HATCHES = {
    "no_psam_weak_benchmark": "..",   # polkadot-like
    "strong_benchmark_only": "///",   # diagonal
    "psam_only": "xx",                # cross hatch
    "strong_benchmark_psam": "\\\\",  # reverse diagonal
}


@dataclass
class SourceData:
    source_root: Path
    run_df: pd.DataFrame
    policy_df: pd.DataFrame
    thresholds_df: pd.DataFrame
    control_dist_df: pd.DataFrame
    summary_df: pd.DataFrame
    answers_policy_df: pd.DataFrame
    answers_run_df: pd.DataFrame
    control_is_ets_off_null: bool
    warnings: list[str]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Chapter 4 figure/table pack (no rerun).")
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--control-case", type=str, default=DEFAULT_CONTROL_CASE)
    parser.add_argument("--preferred-package", type=str, default=DEFAULT_PREFERRED_PACKAGE)
    parser.add_argument(
        "--timestamp",
        type=str,
        default=datetime.now().strftime("%Y%m%d_%H%M%S"),
        help="Timestamp token for output folder naming.",
    )
    return parser.parse_args()


def _require_columns(df: pd.DataFrame, columns: list[str], file_label: str) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required columns in {file_label}: {missing}. "
            "Use a cumulative tipping pack with right-panel outputs."
        )


def _read_csv(path: Path, label: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path} ({label})")
    return pd.read_csv(path)


def _policy_label_map(policy_df: pd.DataFrame, answers_policy_df: pd.DataFrame) -> dict[str, str]:
    labels: dict[str, str] = {}
    if "policy_label" in policy_df.columns:
        for _, row in policy_df.iterrows():
            labels[str(row["policy_case"])] = str(row.get("policy_label", "")).strip()
    if "policy_label" in answers_policy_df.columns:
        for _, row in answers_policy_df.iterrows():
            labels[str(row["policy_case"])] = str(row.get("policy_label", "")).strip()
    for case, fallback in POLICY_LABEL_FALLBACK.items():
        labels[case] = labels.get(case, "") or fallback
    # Public-facing Chapter 4 figures should name the control substantively.
    # The technical case id remains no_psam_weak_benchmark in tables/manifests.
    labels[DEFAULT_CONTROL_CASE] = POLICY_LABEL_FALLBACK[DEFAULT_CONTROL_CASE]
    return labels


def _find_policy_row(policy_df: pd.DataFrame, policy_case: str) -> pd.Series:
    rows = policy_df[policy_df["policy_case"].astype(str) == str(policy_case)]
    if rows.empty:
        raise ValueError(f"Policy case '{policy_case}' missing in right_panel_rq_eoi_by_policy.csv")
    return rows.iloc[0]


def _is_ets_off_control(
    run_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    control_case: str,
) -> tuple[bool, str]:
    control_run = run_df[run_df["policy_case"].astype(str) == control_case]
    if control_run.empty:
        return False, "Control case rows are missing in run-level right-panel outputs."

    if "carbon_market_enabled" in control_run.columns:
        vals = pd.to_numeric(control_run["carbon_market_enabled"], errors="coerce").dropna().unique()
        if len(vals) > 0:
            if np.all(vals == 0):
                return True, "Verified from run-level `carbon_market_enabled=0`."
            return False, f"Control case has non-zero ETS flags: {vals.tolist()}"

    control_summary = summary_df[summary_df["policy_case"].astype(str) == control_case]
    if not control_summary.empty and "carbon_market_enabled" in control_summary.columns:
        vals = pd.to_numeric(control_summary["carbon_market_enabled"], errors="coerce").dropna().unique()
        if len(vals) > 0:
            if np.all(vals == 0):
                return True, "Verified from cumulative summary `carbon_market_enabled=0`."
            return False, f"Summary control rows have non-zero ETS flags: {vals.tolist()}"

    if not control_summary.empty and "series_folder" in control_summary.columns:
        series_names = control_summary["series_folder"].astype(str).dropna().unique()
        if len(series_names) > 0:
            if all("_ets0_" in s for s in series_names):
                return True, "Verified from series token `_ets0_` in summary folders."
            return False, "Control series folders do not consistently include `_ets0_` token."

    return False, "Could not determine ETS mode for control case from available cumulative files."


def _load_source_data(source_root: Path, control_case: str) -> SourceData:
    run_df = _read_csv(source_root / "right_panel_rq_eoi_by_run.csv", "run-level right panel")
    policy_df = _read_csv(source_root / "right_panel_rq_eoi_by_policy.csv", "policy-level right panel")
    thresholds_df = _read_csv(source_root / "right_panel_eoi_thresholds.csv", "EOI thresholds")
    control_dist_df = _read_csv(
        source_root / "right_panel_eoi_ets_off_null_distribution.csv",
        "EOI ETS-off null distribution",
    )
    summary_df = _read_csv(source_root / "tipping_run_summary_cumulative.csv", "cumulative tipping summary")
    answers_policy_df = _read_csv(source_root / "right_panel_answers_by_policy.csv", "answers by policy")
    answers_run_df = _read_csv(source_root / "right_panel_answers_by_run.csv", "answers by run")

    _require_columns(
        run_df,
        [
            "policy_case",
            "sample_id",
            "seed",
            "success_raw_tipping",
            "success",
            "reliability_pass",
            "tipping_year",
            "latest_renewable_share",
            "switching_response_re_share_per_year",
            "tau_ac_re_share",
            "tau_var_re_share",
            "tau_ac_coal_share",
            "tau_var_coal_share",
            "eoi_ac_max_pre_transition",
            "eoi_var_max_pre_transition",
            "coal_eoi_ac_max_pre_transition",
            "coal_eoi_var_max_pre_transition",
            "coal_eoi_ac2_max_pre_transition",
            "eoi_trend_gate",
            "eoi_level_gate_calibrated",
            "early_warning_flag",
            "coal_eoi_trend_gate",
            "coal_eoi_level_gate_calibrated",
            "coal_resilience_loss_flag",
            "demand_growth_level",
            "fuel_price_level",
            "renewable_return_level",
            "learning_level",
        ],
        "right_panel_rq_eoi_by_run.csv",
    )
    _require_columns(
        policy_df,
        [
            "policy_case",
            "n_runs",
            "success_probability",
            "median_tipping_year",
            "reliability_pass_rate",
            "trend_gate_share",
            "calibrated_level_gate_share",
            "calibrated_early_warning_share",
            "coal_trend_gate_share",
            "coal_level_gate_share",
            "coal_resilience_loss_share",
            "mean_carbon_price_usd_tco2",
            "mean_compliance_burden_usd_mwh",
            "mean_bsr_demand_to_supply",
            "mean_compliance_cost_saving_share",
            "mean_switching_response",
            "mean_final_tipping_monitor_index",
            "median_latest_renewable_share",
            "calibration_basis",
            "level_gate_basis",
        ],
        "right_panel_rq_eoi_by_policy.csv",
    )
    _require_columns(
        thresholds_df,
        [
            "ets_off_null_policy_case",
            "ac_threshold_calibrated",
            "var_threshold_calibrated",
            "coal_ac_threshold_calibrated",
            "coal_var_threshold_calibrated",
            "coal_ac2_threshold_calibrated",
            "calibration_basis",
            "level_gate_basis",
            "ets_off_null_source",
            "calibration_status",
        ],
        "right_panel_eoi_thresholds.csv",
    )
    _require_columns(
        control_dist_df,
        [
            "policy_case",
            "eoi_ac_max_pre_transition",
            "eoi_var_max_pre_transition",
            "coal_eoi_ac_max_pre_transition",
            "coal_eoi_var_max_pre_transition",
            "coal_eoi_ac2_max_pre_transition",
        ],
        "right_panel_eoi_ets_off_null_distribution.csv",
    )

    control_ok, note = _is_ets_off_control(run_df, summary_df, control_case)
    if not control_ok:
        raise RuntimeError(
            "ETS-off null data contract failed: control rows are missing or ETS mode is ambiguous. "
            f"Details: {note}"
        )

    warnings: list[str] = []
    if "calibration_basis" in policy_df.columns:
        basis_values = set(policy_df["calibration_basis"].astype(str).str.strip().tolist())
        if basis_values != {"pre_max_ets_off_null_q95"}:
            warnings.append(
                "Policy CSV contains mixed calibration_basis values; expected only `pre_max_ets_off_null_q95`."
            )
    if "level_gate_basis" in policy_df.columns:
        basis_values = set(policy_df["level_gate_basis"].astype(str).str.strip().tolist())
        if basis_values != {"pre_max_scenario"}:
            warnings.append(
                "Policy CSV contains mixed level_gate_basis values; expected only `pre_max_scenario`."
            )

    return SourceData(
        source_root=source_root,
        run_df=run_df,
        policy_df=policy_df,
        thresholds_df=thresholds_df,
        control_dist_df=control_dist_df,
        summary_df=summary_df,
        answers_policy_df=answers_policy_df,
        answers_run_df=answers_run_df,
        control_is_ets_off_null=True,
        warnings=warnings,
    )


def _ordered_cases(df: pd.DataFrame) -> list[str]:
    present = {str(v) for v in df["policy_case"].astype(str).unique()}
    ordered = [c for c in POLICY_ORDER if c in present]
    extras = sorted(present - set(POLICY_ORDER))
    return ordered + extras


def _case_labels(cases: list[str], label_map: dict[str, str]) -> list[str]:
    return [label_map.get(c, c) for c in cases]


def _save_table(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def _save_fig(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _build_4_1_primary(
    data: SourceData,
    figure_path: Path,
    table_path: Path,
) -> pd.DataFrame:
    thr = data.thresholds_df.iloc[0]
    dist = data.control_dist_df.copy()
    metrics = [
        (
            "eoi_ac_max_pre_transition",
            "(a) Renewable AC(1)\npre-max persistence",
            float(thr["ac_threshold_calibrated"]),
        ),
        (
            "eoi_var_max_pre_transition",
            "(b) Renewable variance\npre-max fluctuation",
            float(thr["var_threshold_calibrated"]),
        ),
        (
            "coal_eoi_ac_max_pre_transition",
            "(c) Coal AC(1)\npre-max persistence",
            float(thr["coal_ac_threshold_calibrated"]),
        ),
        (
            "coal_eoi_var_max_pre_transition",
            "(d) Coal variance\npre-max fluctuation",
            float(thr["coal_var_threshold_calibrated"]),
        ),
        (
            "coal_eoi_ac2_max_pre_transition",
            "(e) Coal AC(2)\npre-max longer-memory",
            float(thr["coal_ac2_threshold_calibrated"]),
        ),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes_flat = axes.flatten()
    summary_rows: list[dict[str, Any]] = []
    for idx, (col, title, threshold) in enumerate(metrics):
        ax = axes_flat[idx]
        vals = pd.to_numeric(dist[col], errors="coerce").dropna().to_numpy(dtype=float)
        if vals.size == 0:
            ax.text(0.5, 0.5, "No data", ha="center", va="center")
            ax.set_title(title)
            continue
        ax.hist(vals, bins=28, color="#90CAF9", edgecolor="#0D47A1", alpha=0.85)
        ax.axvline(threshold, color="#D32F2F", linestyle="--", linewidth=1.6, label="Threshold")
        ax.set_title(title)
        ax.grid(alpha=0.2)
        ax.legend(loc="best", fontsize=8)
        summary_rows.append(
            {
                "metric": col,
                "display_name": title.replace("\n", " - "),
                "n": int(vals.size),
                "p50": float(np.quantile(vals, 0.50)),
                "p95": float(np.quantile(vals, 0.95)),
                "max": float(np.max(vals)),
                "threshold": threshold,
                "share_above_threshold": float(np.mean(vals >= threshold)),
            }
        )

    info_ax = axes_flat[-1]
    info_ax.axis("off")
    raw_control_case = str(thr.get("ets_off_null_policy_case", "")).strip()
    if raw_control_case == DEFAULT_CONTROL_CASE:
        control_case_label = "ETS-off null baseline (no policy)"
        case_id_line = f"case id: {raw_control_case}"
    else:
        control_case_label = raw_control_case
        case_id_line = ""
    info_lines = ["Calibration metadata", f"ETS-off null case: {control_case_label}"]
    if case_id_line:
        info_lines.append(case_id_line)
    info_lines.extend(
        [
            f"ETS-off null source: {thr.get('ets_off_null_source', '')}",
            f"calibration status: {thr.get('calibration_status', '')}",
            f"calibration basis: {thr.get('calibration_basis', '')}",
            f"level-gate basis: {thr.get('level_gate_basis', '')}",
            f"quantile: {float(thr.get('calibration_quantile', np.nan)):.2f}",
        ]
    )
    info_text = "\n".join(info_lines)
    info_ax.text(
        0.02,
        0.98,
        info_text,
        va="top",
        ha="left",
        fontsize=10,
        bbox={"facecolor": "#F9FBE7", "edgecolor": "#9E9D24", "alpha": 0.9},
    )
    fig.suptitle("4.1 Primary - ETS-off null calibration distributions (pre-max basis)", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save_fig(fig, figure_path)

    out_table = pd.DataFrame(summary_rows).sort_values("display_name")
    _save_table(out_table, table_path)
    return out_table


def _build_4_1_supplement(
    figure_path: Path,
    table_path: Path,
) -> pd.DataFrame:
    fig, ax = plt.subplots(figsize=(14, 4.5))
    ax.axis("off")

    nodes = [
        ("Series Prep", "Detrend RE/coal shares -> rolling AC(1), VAR, AC2"),
        ("Trend Gate", "Kendall tau: tau_ac > 0 and tau_var > 0 (coal also tau_ac2 > 0)"),
        ("Level Gate", "Pre-max scenario metrics >= calibrated ETS-off null thresholds"),
        ("Calibrated Alert", "Trend Gate AND Level Gate"),
    ]

    x_pos = [0.05, 0.31, 0.58, 0.83]
    for i, (title, text) in enumerate(nodes):
        ax.text(
            x_pos[i],
            0.55,
            f"{title}\n\n{text}",
            ha="center",
            va="center",
            fontsize=10,
            bbox={"boxstyle": "round,pad=0.6", "facecolor": "#E3F2FD", "edgecolor": "#1565C0"},
            transform=ax.transAxes,
        )
        if i < len(nodes) - 1:
            ax.annotate(
                "",
                xy=(x_pos[i + 1] - 0.09, 0.55),
                xytext=(x_pos[i] + 0.09, 0.55),
                arrowprops={"arrowstyle": "->", "lw": 2, "color": "#37474F"},
                xycoords=ax.transAxes,
                textcoords=ax.transAxes,
            )

    ax.set_title("4.1 Supplement - Corrected EOI Gate Logic (Trend + Pre-max Level)", fontsize=14, pad=14)
    _save_fig(fig, figure_path)

    table = pd.DataFrame(
        {
            "step_order": [1, 2, 3, 4],
            "step": [n[0] for n in nodes],
            "rule": [n[1] for n in nodes],
        }
    )
    _save_table(table, table_path)
    return table


def _build_4_1_policy_vs_thresholds(
    data: SourceData,
    label_map: dict[str, str],
    figure_path: Path,
    table_path: Path,
) -> pd.DataFrame:
    thr = data.thresholds_df.iloc[0]
    run = data.run_df.copy()
    cases = _ordered_cases(run)
    run = run[run["policy_case"].astype(str).isin(cases)].copy()

    ac_star = float(thr["ac_threshold_calibrated"])
    var_star = float(thr["var_threshold_calibrated"])
    coal_ac_star = float(thr["coal_ac_threshold_calibrated"])
    coal_var_star = float(thr["coal_var_threshold_calibrated"])
    coal_ac2_star = float(thr["coal_ac2_threshold_calibrated"])

    run["re_ac_exceed"] = (
        pd.to_numeric(run["eoi_ac_max_pre_transition"], errors="coerce").fillna(-np.inf) >= ac_star
    ).astype(float)
    run["re_var_exceed"] = (
        pd.to_numeric(run["eoi_var_max_pre_transition"], errors="coerce").fillna(-np.inf) >= var_star
    ).astype(float)
    run["re_joint_level"] = ((run["re_ac_exceed"] > 0.5) & (run["re_var_exceed"] > 0.5)).astype(float)

    run["coal_ac_exceed"] = (
        pd.to_numeric(run["coal_eoi_ac_max_pre_transition"], errors="coerce").fillna(-np.inf) >= coal_ac_star
    ).astype(float)
    run["coal_var_exceed"] = (
        pd.to_numeric(run["coal_eoi_var_max_pre_transition"], errors="coerce").fillna(-np.inf) >= coal_var_star
    ).astype(float)
    run["coal_ac2_exceed"] = (
        pd.to_numeric(run["coal_eoi_ac2_max_pre_transition"], errors="coerce").fillna(-np.inf) >= coal_ac2_star
    ).astype(float)
    run["coal_joint_level"] = (
        (run["coal_ac_exceed"] > 0.5) & (run["coal_var_exceed"] > 0.5) & (run["coal_ac2_exceed"] > 0.5)
    ).astype(float)

    grouped = (
        run.groupby("policy_case", as_index=False)
        .agg(
            n_runs=("sample_id", "count"),
            share_re_ac_exceed=("re_ac_exceed", "mean"),
            share_re_var_exceed=("re_var_exceed", "mean"),
            share_re_joint_level=("re_joint_level", "mean"),
            share_coal_ac_exceed=("coal_ac_exceed", "mean"),
            share_coal_var_exceed=("coal_var_exceed", "mean"),
            share_coal_ac2_exceed=("coal_ac2_exceed", "mean"),
            share_coal_joint_level=("coal_joint_level", "mean"),
            trend_gate_share=("eoi_trend_gate", "mean"),
            calibrated_level_gate_share=("eoi_level_gate_calibrated", "mean"),
            calibrated_early_warning_share=("early_warning_flag", "mean"),
        )
        .copy()
    )
    grouped["policy_label"] = grouped["policy_case"].map(label_map)

    # Include policy-level reference for quick QA transparency.
    policy_ref = data.policy_df[["policy_case", "calibrated_level_gate_share"]].rename(
        columns={"calibrated_level_gate_share": "policy_csv_calibrated_level_gate_share"}
    )
    grouped = grouped.merge(policy_ref, on="policy_case", how="left")
    grouped["calibrated_level_gate_abs_diff"] = (
        grouped["calibrated_level_gate_share"] - grouped["policy_csv_calibrated_level_gate_share"]
    ).abs()

    grouped = grouped.sort_values(
        by="policy_case",
        key=lambda s: s.map({c: i for i, c in enumerate(cases)}).fillna(999),
    ).reset_index(drop=True)

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # Panel A: AC pre-max distribution by policy with threshold line.
    ax_a = axes[0, 0]
    ac_series = [
        pd.to_numeric(
            run.loc[run["policy_case"].astype(str) == c, "eoi_ac_max_pre_transition"],
            errors="coerce",
        ).dropna().to_numpy(dtype=float)
        for c in cases
    ]
    bp_a = ax_a.boxplot(ac_series, tick_labels=_case_labels(cases, label_map), patch_artist=True, showfliers=False)
    for patch, case in zip(bp_a["boxes"], cases):
        patch.set_facecolor(POLICY_COLORS.get(case, "#90A4AE"))
        patch.set_alpha(0.65)
    ax_a.axhline(ac_star, color="#D32F2F", linestyle="--", linewidth=1.4, label=f"AC* threshold = {ac_star:.6f}")
    ax_a.set_title("(a) Renewable AC(1) pre-max\npolicy distributions vs calibrated threshold")
    ax_a.set_ylabel("Pre-max AC(1)")
    ax_a.grid(axis="y", alpha=0.2)
    ax_a.tick_params(axis="x", rotation=15)
    ax_a.legend(loc="best", fontsize=8)

    # Panel B: VAR pre-max distribution by policy with threshold line.
    ax_b = axes[0, 1]
    var_series = [
        pd.to_numeric(
            run.loc[run["policy_case"].astype(str) == c, "eoi_var_max_pre_transition"],
            errors="coerce",
        ).dropna().to_numpy(dtype=float)
        for c in cases
    ]
    bp_b = ax_b.boxplot(var_series, tick_labels=_case_labels(cases, label_map), patch_artist=True, showfliers=False)
    for patch, case in zip(bp_b["boxes"], cases):
        patch.set_facecolor(POLICY_COLORS.get(case, "#90A4AE"))
        patch.set_alpha(0.65)
    ax_b.axhline(var_star, color="#D32F2F", linestyle="--", linewidth=1.4, label=f"VAR* threshold = {var_star:.6f}")
    ax_b.set_title("(b) Renewable variance pre-max\npolicy distributions vs calibrated threshold")
    ax_b.set_ylabel("Pre-max rolling variance")
    ax_b.grid(axis="y", alpha=0.2)
    ax_b.tick_params(axis="x", rotation=15)
    ax_b.legend(loc="best", fontsize=8)

    # Panel C: exceedance shares.
    ax_c = axes[1, 0]
    x = np.arange(len(cases))
    width = 0.24
    ax_c.bar(x - width, grouped["share_re_ac_exceed"], width=width, label="AC* exceedance", color="#42A5F5")
    ax_c.bar(x, grouped["share_re_var_exceed"], width=width, label="VAR* exceedance", color="#66BB6A")
    ax_c.bar(x + width, grouped["share_re_joint_level"], width=width, label="Joint AC* and VAR*", color="#EF6C00")
    ax_c.set_xticks(x, _case_labels(cases, label_map), rotation=15, ha="right")
    ax_c.set_ylim(0, 1)
    ax_c.set_ylabel("Share of runs")
    ax_c.set_title("(c) Renewable level-gate components\nshare of runs exceeding each threshold")
    ax_c.grid(axis="y", alpha=0.2)
    ax_c.legend(loc="best", fontsize=8)

    # Panel D: trend/level/alert continuity.
    ax_d = axes[1, 1]
    ax_d.bar(x - width, grouped["trend_gate_share"], width=width, label="Kendall trend gate", color="#8E24AA")
    ax_d.bar(x, grouped["calibrated_level_gate_share"], width=width, label="Pre-max level gate", color="#1E88E5")
    ax_d.bar(
        x + width,
        grouped["calibrated_early_warning_share"],
        width=width,
        label="Calibrated alert (trend and level)",
        color="#2E7D32",
    )
    ax_d.set_xticks(x, _case_labels(cases, label_map), rotation=15, ha="right")
    ax_d.set_ylim(0, 1)
    ax_d.set_ylabel("Share of runs")
    ax_d.set_title("(d) Trend evidence vs calibrated alert\nwhy trend signals do not become binary alerts")
    ax_d.grid(axis="y", alpha=0.2)
    ax_d.legend(loc="best", fontsize=8)

    fig.suptitle("4.1 Supplement - Policy scenarios vs ETS-off null calibration thresholds", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save_fig(fig, figure_path)

    _save_table(grouped, table_path)
    return grouped


def _build_4_2_primary(
    data: SourceData,
    label_map: dict[str, str],
    figure_path: Path,
    table_path: Path,
) -> pd.DataFrame:
    run_df = data.run_df.copy()
    run_df["tipping_year_plot"] = pd.to_numeric(run_df["tipping_year"], errors="coerce")
    run_df.loc[pd.to_numeric(run_df["success_raw_tipping"], errors="coerce") <= 0, "tipping_year_plot"] = np.nan

    cases = _ordered_cases(run_df)
    case_labels = _case_labels(cases, label_map)
    series = [run_df.loc[run_df["policy_case"].astype(str) == c, "tipping_year_plot"].dropna().to_numpy() for c in cases]

    fig, ax = plt.subplots(figsize=(12, 6))
    bp = ax.boxplot(series, tick_labels=case_labels, patch_artist=True, showfliers=False)
    for patch, case in zip(bp["boxes"], cases):
        patch.set_facecolor(POLICY_COLORS.get(case, "#90A4AE"))
        patch.set_alpha(0.65)
    ax.set_ylabel("Tipping year (success_raw_tipping only)")
    ax.set_title("4.2 Primary - Tipping-Year Distribution (ETS-off null shown first)")
    ax.grid(axis="y", alpha=0.2)
    _save_fig(fig, figure_path)

    summary = (
        run_df.groupby("policy_case", as_index=False)
        .agg(
            n_runs=("sample_id", "count"),
            success_raw_tipping_rate=("success_raw_tipping", "mean"),
            success_probability=("success", "mean"),
            reliability_pass_rate=("reliability_pass", "mean"),
            median_tipping_year=("tipping_year_plot", "median"),
        )
        .sort_values("policy_case")
    )
    summary["policy_label"] = summary["policy_case"].map(label_map)
    _save_table(summary, table_path)
    return summary


def _build_4_2_supplement(
    data: SourceData,
    label_map: dict[str, str],
    figure_path: Path,
    table_path: Path,
) -> pd.DataFrame:
    policy_df = data.policy_df.copy()
    cases = _ordered_cases(policy_df)
    plot_df = policy_df[policy_df["policy_case"].isin(cases)].copy()
    plot_df["policy_label"] = plot_df["policy_case"].map(label_map)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    x = np.arange(len(plot_df))
    axes[0].bar(x, plot_df["median_latest_renewable_share"].astype(float), color="#66BB6A", alpha=0.8)
    axes[0].set_xticks(x, plot_df["policy_label"], rotation=15, ha="right")
    axes[0].set_ylabel("Median latest renewable share")
    axes[0].set_ylim(0, 1)
    axes[0].grid(axis="y", alpha=0.2)
    axes[0].set_title("Terminal renewable share proxy")

    axes[1].bar(x, plot_df["mean_switching_response"].astype(float), color="#42A5F5", alpha=0.8)
    axes[1].set_xticks(x, plot_df["policy_label"], rotation=15, ha="right")
    axes[1].set_ylabel("Mean switching response (RE share/year)")
    axes[1].grid(axis="y", alpha=0.2)
    axes[1].set_title("Renewable momentum proxy")

    fig.suptitle(
        "4.2 Supplement - Renewable Trajectory Proxies vs ETS-off null\n"
        "(No yearly trajectory traces in cumulative no-rerun pack)",
        fontsize=13,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    _save_fig(fig, figure_path)

    out = plot_df[
        [
            "policy_case",
            "policy_label",
            "median_latest_renewable_share",
            "mean_switching_response",
            "median_tipping_year",
            "success_probability",
        ]
    ].copy()
    _save_table(out, table_path)
    return out


def _policy_distribution_stats(
    run_df: pd.DataFrame,
    *,
    value_col: str,
    cases: list[str],
    label_map: dict[str, str],
    horizon_year: int | None = None,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for case in cases:
        s = pd.to_numeric(
            run_df.loc[run_df["policy_case"].astype(str) == case, value_col],
            errors="coerce",
        ).dropna()
        if s.empty:
            continue
        row: dict[str, Any] = {
            "policy_case": case,
            "policy_label": label_map.get(case, case),
            "n_runs": int(s.shape[0]),
            "mean": float(s.mean()),
            "std": float(s.std(ddof=1)) if s.shape[0] > 1 else 0.0,
            "min": float(s.min()),
            "p10": float(s.quantile(0.10)),
            "p25": float(s.quantile(0.25)),
            "median": float(s.median()),
            "p75": float(s.quantile(0.75)),
            "p90": float(s.quantile(0.90)),
            "max": float(s.max()),
            "iqr": float(s.quantile(0.75) - s.quantile(0.25)),
        }
        if horizon_year is not None:
            row["horizon_year"] = int(horizon_year)
        rows.append(row)
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out = out.sort_values(
        by="policy_case",
        key=lambda s: s.map({c: i for i, c in enumerate(cases)}).fillna(999),
    ).reset_index(drop=True)
    return out


def _build_4_2_distribution_supplements(
    data: SourceData,
    label_map: dict[str, str],
    *,
    switching_figure_path: Path,
    switching_table_path: Path,
    re_share_figure_path: Path,
    re_share_table_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    run_df = data.run_df.copy()
    cases = _ordered_cases(run_df)
    run_df = run_df[run_df["policy_case"].astype(str).isin(cases)].copy()

    switching_stats = _policy_distribution_stats(
        run_df,
        value_col="switching_response_re_share_per_year",
        cases=cases,
        label_map=label_map,
    )
    re_stats = _policy_distribution_stats(
        run_df,
        value_col="latest_renewable_share",
        cases=cases,
        label_map=label_map,
        horizon_year=2060,
    )

    switch_series = [
        pd.to_numeric(
            run_df.loc[run_df["policy_case"].astype(str) == c, "switching_response_re_share_per_year"],
            errors="coerce",
        ).dropna().to_numpy(dtype=float)
        for c in cases
    ]
    fig_sw, ax_sw = plt.subplots(figsize=(12, 5.6))
    bp_sw = ax_sw.boxplot(switch_series, tick_labels=_case_labels(cases, label_map), patch_artist=True, showfliers=False)
    for patch, case in zip(bp_sw["boxes"], cases):
        patch.set_facecolor(POLICY_COLORS.get(case, "#90A4AE"))
        patch.set_alpha(0.65)
    ax_sw.set_ylabel("Switching response (RE share/year)")
    ax_sw.set_title("4.2 Supplement - Distribution of Switching Response by Policy (600 runs each)")
    ax_sw.grid(axis="y", alpha=0.2)
    ax_sw.tick_params(axis="x", rotation=15)
    _save_fig(fig_sw, switching_figure_path)

    re_series = [
        pd.to_numeric(
            run_df.loc[run_df["policy_case"].astype(str) == c, "latest_renewable_share"],
            errors="coerce",
        ).dropna().to_numpy(dtype=float)
        for c in cases
    ]
    fig_re, ax_re = plt.subplots(figsize=(12, 5.6))
    bp_re = ax_re.boxplot(re_series, tick_labels=_case_labels(cases, label_map), patch_artist=True, showfliers=False)
    for patch, case in zip(bp_re["boxes"], cases):
        patch.set_facecolor(POLICY_COLORS.get(case, "#90A4AE"))
        patch.set_alpha(0.65)
    ax_re.axhline(0.50, color="#D32F2F", linestyle="--", linewidth=1.2, label="50% tipping threshold")
    ax_re.set_ylim(0, 1)
    ax_re.set_ylabel("Last-horizon renewable share (final model year, 2060)")
    ax_re.set_title("4.2 Supplement - Distribution of Last-Horizon Renewable Share by Policy")
    ax_re.grid(axis="y", alpha=0.2)
    ax_re.tick_params(axis="x", rotation=15)
    ax_re.legend(loc="best", fontsize=8)
    _save_fig(fig_re, re_share_figure_path)

    _save_table(switching_stats, switching_table_path)
    _save_table(re_stats, re_share_table_path)
    return switching_stats, re_stats


def _build_4_3_primary(
    data: SourceData,
    label_map: dict[str, str],
    control_case: str,
    figure_path: Path,
    table_path: Path,
) -> pd.DataFrame:
    policy_df = data.policy_df.copy()
    control = _find_policy_row(policy_df, control_case)
    metrics = [
        ("mean_carbon_price_usd_tco2", "Mean carbon price"),
        ("mean_compliance_burden_usd_mwh", "Compliance burden"),
        ("mean_bsr_demand_to_supply", "Demand/supply pressure"),
        ("mean_compliance_cost_saving_share", "Compliance saving share"),
        ("mean_switching_response", "Switching response"),
        ("mean_final_tipping_monitor_index", "Final monitor index"),
    ]

    delta_rows: list[dict[str, Any]] = []
    cases = [c for c in _ordered_cases(policy_df) if c != control_case]
    for case in cases:
        row = _find_policy_row(policy_df, case)
        for col, label in metrics:
            delta_rows.append(
                {
                    "policy_case": case,
                    "policy_label": label_map.get(case, case),
                    "metric": col,
                    "metric_label": label,
                    "delta_from_ets_off_null": float(row[col]) - float(control[col]),
                }
            )
    delta_df = pd.DataFrame(delta_rows)

    fig, ax = plt.subplots(figsize=(14, 6))
    metric_labels = [m[1] for m in metrics]
    x = np.arange(len(metric_labels))
    width = 0.24
    for idx, case in enumerate(cases):
        case_vals = [
            float(
                delta_df[
                    (delta_df["policy_case"] == case) & (delta_df["metric_label"] == label)
                ]["delta_from_ets_off_null"].iloc[0]
            )
            for label in metric_labels
        ]
        ax.bar(
            x + (idx - (len(cases) - 1) / 2.0) * width,
            case_vals,
            width=width,
            label=label_map.get(case, case),
            color=POLICY_COLORS.get(case, "#90A4AE"),
            alpha=0.85,
        )
    ax.axhline(0, color="#37474F", linewidth=1)
    ax.set_xticks(x, metric_labels, rotation=12, ha="right")
    ax.set_ylabel("Delta vs ETS-off null")
    ax.set_title("4.3 Primary - Policy-minus-ETS-off null performance deltas")
    ax.grid(axis="y", alpha=0.2)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    _save_fig(fig, figure_path)

    _save_table(delta_df, table_path)
    return delta_df


def _build_4_3_supplement(
    data: SourceData,
    label_map: dict[str, str],
    control_case: str,
    preferred_package: str,
    figure_path: Path,
    table_path: Path,
) -> pd.DataFrame:
    policy_df = data.policy_df.copy()
    control = _find_policy_row(policy_df, control_case)
    preferred = _find_policy_row(policy_df, preferred_package)
    case_order = _ordered_cases(policy_df)
    if control_case not in case_order:
        case_order.insert(0, control_case)

    chain_cols = [
        ("mean_component_price_signal", "Price signal"),
        ("mean_component_early_warning", "EOI"),
        ("mean_component_renewable_momentum", "RE momentum"),
        ("mean_component_demand_pressure", "Demand pressure"),
        ("mean_component_compliance_saving", "Compliance saving"),
        ("mean_final_tipping_monitor_index", "Final index"),
    ]
    rows: list[dict[str, Any]] = []
    for col, label in chain_cols:
        out_row: dict[str, Any] = {
            "component": col,
            "component_label": label,
            "ets_off_null_value": float(control.get(col, np.nan)),
            "preferred_value": float(preferred.get(col, np.nan)),
            "delta_preferred_minus_ets_off_null": float(preferred.get(col, np.nan))
            - float(control.get(col, np.nan)),
        }
        for case_name in case_order:
            case_row = _find_policy_row(policy_df, case_name)
            out_row[f"value__{case_name}"] = float(case_row.get(col, np.nan))
            out_row[f"delta_vs_ets_off_null__{case_name}"] = (
                float(case_row.get(col, np.nan)) - float(control.get(col, np.nan))
            )
        rows.append(out_row)
    chain_df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(len(chain_df))
    # Accessibility-first styling: color + line style + marker (not color-only).
    style_cycle = [
        {"linestyle": "-", "marker": "o"},
        {"linestyle": "--", "marker": "s"},
        {"linestyle": "-.", "marker": "^"},
        {"linestyle": ":", "marker": "D"},
    ]
    style_lookup = {case: style_cycle[idx % len(style_cycle)] for idx, case in enumerate(case_order)}

    for case_name in case_order:
        y = chain_df[f"value__{case_name}"].to_numpy(dtype=float)
        st = style_lookup.get(case_name, {"linestyle": "-", "marker": "o"})
        ax.plot(
            x,
            y,
            label=label_map.get(case_name, case_name),
            color=POLICY_COLORS.get(case_name, "#455A64"),
            linestyle=st["linestyle"],
            marker=st["marker"],
            linewidth=2.2,
            markersize=6,
        )
    ax.set_xticks(x, chain_df["component_label"], rotation=12, ha="right")
    ax.set_ylabel("Component value [0..1] or native normalized scale")
    ax.set_title("4.3 Supplement - Transition Signal Chain (All Policy Cases)")
    ax.grid(alpha=0.2)
    ax.legend(loc="best")
    fig.tight_layout()
    _save_fig(fig, figure_path)

    _save_table(chain_df, table_path)
    return chain_df


def _build_4_4_primary(
    data: SourceData,
    label_map: dict[str, str],
    figure_path: Path,
    table_path: Path,
) -> pd.DataFrame:
    policy_df = data.policy_df.copy()
    a = _find_policy_row(policy_df, "no_psam_weak_benchmark")
    b = _find_policy_row(policy_df, "psam_only")
    c = _find_policy_row(policy_df, "strong_benchmark_only")
    d = _find_policy_row(policy_df, "strong_benchmark_psam")

    metrics = [
        ("mean_final_tipping_monitor_index", "Final monitor index"),
        ("success_probability", "Reliability-gated success probability"),
    ]
    rows: list[dict[str, Any]] = []

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, (metric, metric_label) in zip(axes, metrics):
        va = float(a[metric])
        vb = float(b[metric])
        vc = float(c[metric])
        vd = float(d[metric])
        benchmark_main = vc - va
        psam_main = vb - va
        interaction = vd - (va + benchmark_main + psam_main)
        steps = [va, benchmark_main, psam_main, interaction]
        labels = ["ETS-off null", "Benchmark main", "PSAM main", "Interaction"]
        bottoms = [0.0, va, va + benchmark_main, va + benchmark_main + psam_main]
        colors = ["#90A4AE", "#1E88E5", "#8E24AA", "#F57C00"]
        for i in range(4):
            ax.bar(i, steps[i], bottom=bottoms[i], color=colors[i], alpha=0.85)
        ax.bar(4, vd, color="#2E7D32", alpha=0.9)
        ax.set_xticks(range(5), labels + [label_map.get("strong_benchmark_psam", "Combined")], rotation=16, ha="right")
        ax.set_title(metric_label)
        ax.grid(axis="y", alpha=0.2)
        rows.append(
            {
                "metric": metric,
                "metric_label": metric_label,
                "ets_off_null": va,
                "benchmark_main_effect": benchmark_main,
                "psam_main_effect": psam_main,
                "interaction_effect": interaction,
                "combined_total": vd,
            }
        )

    fig.suptitle("4.4 Primary - Stepwise Decomposition from ETS-off null (2x2 factorial form)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    _save_fig(fig, figure_path)

    out = pd.DataFrame(rows)
    _save_table(out, table_path)
    return out


def _build_4_4_supplement(
    data: SourceData,
    figure_path: Path,
    table_path: Path,
) -> pd.DataFrame:
    policy_df = data.policy_df.copy()
    a = _find_policy_row(policy_df, "no_psam_weak_benchmark")
    b = _find_policy_row(policy_df, "psam_only")
    c = _find_policy_row(policy_df, "strong_benchmark_only")
    d = _find_policy_row(policy_df, "strong_benchmark_psam")

    grid = pd.DataFrame(
        [
            {"benchmark": 0, "psam": 0, "success_probability": float(a["success_probability"]), "final_index": float(a["mean_final_tipping_monitor_index"])},
            {"benchmark": 0, "psam": 1, "success_probability": float(b["success_probability"]), "final_index": float(b["mean_final_tipping_monitor_index"])},
            {"benchmark": 1, "psam": 0, "success_probability": float(c["success_probability"]), "final_index": float(c["mean_final_tipping_monitor_index"])},
            {"benchmark": 1, "psam": 1, "success_probability": float(d["success_probability"]), "final_index": float(d["mean_final_tipping_monitor_index"])},
        ]
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, metric, title in [
        (axes[0], "success_probability", "Success probability"),
        (axes[1], "final_index", "Final monitor index"),
    ]:
        for psam_value, color, label in [(0, "#1E88E5", "PSAM off"), (1, "#8E24AA", "PSAM on")]:
            subset = grid[grid["psam"] == psam_value].sort_values("benchmark")
            ax.plot(
                subset["benchmark"].to_numpy(dtype=float),
                subset[metric].to_numpy(dtype=float),
                marker="o",
                linewidth=2.2,
                color=color,
                label=label,
            )
        ax.set_xticks([0, 1], ["Weak benchmark", "Strong benchmark"])
        ax.set_title(title)
        ax.grid(alpha=0.2)
        ax.legend(loc="best")
    fig.suptitle("4.4 Supplement - Benchmark x PSAM Interaction Plot", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    _save_fig(fig, figure_path)

    _save_table(grid, table_path)
    return grid


def _uncertainty_gap_table(
    run_df: pd.DataFrame,
    control_case: str,
    policy_cases: list[str],
) -> pd.DataFrame:
    dims = [
        ("demand_growth_level", "Demand growth"),
        ("fuel_price_level", "Fuel price"),
        ("renewable_return_level", "Renewable return"),
        ("learning_level", "Learning trend"),
    ]
    work = run_df.copy()
    work["tipping_year_plot"] = pd.to_numeric(work["tipping_year"], errors="coerce")
    work.loc[pd.to_numeric(work["success_raw_tipping"], errors="coerce") <= 0, "tipping_year_plot"] = np.nan

    rows: list[dict[str, Any]] = []
    compare_cases = [case for case in policy_cases if str(case) != str(control_case)]
    for col, dim_label in dims:
        levels = sorted(work[col].dropna().unique().tolist(), key=lambda v: str(v))
        for level in levels:
            c_vals = work[
                (work["policy_case"].astype(str) == control_case) & (work[col] == level)
            ]["tipping_year_plot"].dropna()
            for case_name in compare_cases:
                p_vals = work[
                    (work["policy_case"].astype(str) == case_name) & (work[col] == level)
                ]["tipping_year_plot"].dropna()
                rows.append(
                    {
                        "policy_case": case_name,
                        "dimension": dim_label,
                        "dimension_col": col,
                        "level": level,
                        "n_ets_off_null": int(c_vals.shape[0]),
                        "n_policy": int(p_vals.shape[0]),
                        "median_tipping_ets_off_null": float(c_vals.median()) if not c_vals.empty else np.nan,
                        "median_tipping_policy": float(p_vals.median()) if not p_vals.empty else np.nan,
                        "policy_minus_ets_off_null_years": (
                            float(p_vals.median()) - float(c_vals.median())
                            if (not c_vals.empty and not p_vals.empty)
                            else np.nan
                        ),
                    }
                )
    return pd.DataFrame(rows)


def _build_4_5_primary(
    data: SourceData,
    label_map: dict[str, str],
    control_case: str,
    preferred_package: str,
    figure_path: Path,
    table_path: Path,
) -> pd.DataFrame:
    run_df = data.run_df.copy()
    run_df["tipping_year_plot"] = pd.to_numeric(run_df["tipping_year"], errors="coerce")
    run_df.loc[pd.to_numeric(run_df["success_raw_tipping"], errors="coerce") <= 0, "tipping_year_plot"] = np.nan
    available_cases = [c for c in POLICY_ORDER if c in set(run_df["policy_case"].astype(str))]

    dims = [
        ("demand_growth_level", "Demand growth"),
        ("fuel_price_level", "Fuel price"),
        ("renewable_return_level", "Renewable return"),
        ("learning_level", "Learning trend"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(15, 9))
    for ax, (col, dim_label) in zip(axes.flatten(), dims):
        levels = sorted(run_df[col].dropna().unique().tolist(), key=lambda v: str(v))
        positions: list[float] = []
        series: list[np.ndarray] = []
        box_cases: list[str] = []
        tick_labels: list[str] = []
        n_cases = max(1, len(available_cases))
        level_gap = 1.4
        for idx, lvl in enumerate(levels):
            base = idx * (n_cases + level_gap)
            for jdx, case_name in enumerate(available_cases):
                vals = run_df[
                    (run_df["policy_case"].astype(str) == case_name) & (run_df[col] == lvl)
                ]["tipping_year_plot"].dropna().to_numpy(dtype=float)
                positions.append(base + jdx + 1.0)
                series.append(vals)
                box_cases.append(case_name)
            tick_labels.append(str(lvl))
        bp = ax.boxplot(series, positions=positions, widths=0.62, patch_artist=True, showfliers=False)
        for idx, box in enumerate(bp["boxes"]):
            case_name = box_cases[idx]
            box.set_facecolor(POLICY_COLORS.get(case_name, "#90A4AE"))
            box.set_hatch(POLICY_HATCHES.get(case_name, ""))
            box.set_alpha(0.58)
            box.set_edgecolor("#1f1f1f")
            box.set_linewidth(1.0)
        ax.set_xticks(
            [i * (n_cases + level_gap) + (n_cases + 1.0) / 2.0 for i in range(len(levels))],
            tick_labels,
        )
        ax.set_title(dim_label)
        ax.grid(axis="y", alpha=0.2)
        ax.set_ylabel("Tipping year")

    handles = [
        Patch(
            facecolor=POLICY_COLORS.get(case_name, "#90A4AE"),
            edgecolor="#1f1f1f",
            hatch=POLICY_HATCHES.get(case_name, ""),
            label=label_map.get(case_name, case_name),
            alpha=0.58,
        )
        for case_name in available_cases
    ]
    fig.legend(handles=handles, loc="upper center", ncol=2, fontsize=10)
    fig.suptitle("4.5 Primary - Uncertainty Boxplots Across All Policy Designs", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    _save_fig(fig, figure_path)

    gap_df = _uncertainty_gap_table(run_df, control_case, available_cases)
    gap_df["policy_label"] = gap_df["policy_case"].astype(str).map(label_map).fillna(gap_df["policy_case"].astype(str))
    _save_table(gap_df, table_path)
    return gap_df


def _build_4_5_supplement(
    data: SourceData,
    gap_df: pd.DataFrame,
    label_map: dict[str, str],
    control_case: str,
    figure_path: Path,
    robustness_only_figure_path: Path,
    table_path: Path,
) -> pd.DataFrame:
    policy_df = data.policy_df.copy()
    row_map = {str(r["policy_case"]): r for _, r in policy_df.iterrows()}
    heat = np.array(
        [
            [
                float(row_map["no_psam_weak_benchmark"]["success_probability"]),
                float(row_map["psam_only"]["success_probability"]),
            ],
            [
                float(row_map["strong_benchmark_only"]["success_probability"]),
                float(row_map["strong_benchmark_psam"]["success_probability"]),
            ],
        ],
        dtype=float,
    )

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.4))
    ax = axes[0]
    grouped = (
        gap_df.groupby(["policy_case", "dimension"], as_index=False)["policy_minus_ets_off_null_years"]
        .median()
        .sort_values(["dimension", "policy_case"])
    )
    dim_order = ["Demand growth", "Fuel price", "Renewable return", "Learning trend"]
    x = np.arange(len(dim_order), dtype=float)
    marker_map = {
        "no_psam_weak_benchmark": "o",
        "strong_benchmark_only": "x",
        "psam_only": "s",
        "strong_benchmark_psam": "^",
    }
    for case_name in POLICY_ORDER:
        if case_name == control_case:
            continue
        sub = grouped[grouped["policy_case"].astype(str) == case_name].set_index("dimension").reindex(dim_order)
        y = pd.to_numeric(sub["policy_minus_ets_off_null_years"], errors="coerce").to_numpy(dtype=float)
        color = POLICY_COLORS.get(case_name, "#455A64")
        marker = marker_map.get(case_name, "o")
        # Keep requested shape semantics consistent across sections.
        line_style = "-" if case_name != "psam_only" else "--"
        ax.plot(
            x,
            y,
            marker=marker,
            linestyle=line_style,
            linewidth=2.0,
            color=color,
            markersize=7,
            markerfacecolor=("none" if case_name == "psam_only" else color),
            markeredgecolor=color,
            markeredgewidth=1.2,
            label=label_map.get(case_name, case_name),
        )
    ax.axhline(0.0, color="#37474F", linewidth=1)
    ax.set_xticks(x, dim_order, rotation=12, ha="right")
    ax.set_ylabel("Median tipping-year gap (policy - ETS-off null)")
    ax.set_title("Policy advantage over ETS-off null by uncertainty dimension")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8, loc="best")

    ax2 = axes[1]
    im = ax2.imshow(heat, cmap="viridis", vmin=0, vmax=1)
    ax2.set_xticks([0, 1], ["PSAM off", "PSAM on"])
    ax2.set_yticks([0, 1], ["Weak benchmark", "Strong benchmark"])
    ax2.set_title("Cumulative success probability map")
    for i in range(2):
        for j in range(2):
            ax2.text(j, i, f"{heat[i, j]:.2f}", ha="center", va="center", color="black", fontsize=11)
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04, label="Success probability")
    ax2.text(
        0.0,
        -0.35,
        "Note: this panel is cumulative-pack based.\nSingle-series robust maps can differ without contradiction.",
        transform=ax2.transAxes,
        ha="left",
        va="top",
        fontsize=9,
    )
    fig.suptitle("4.5 Supplement - Gap-by-Uncertainty + Robustness Map Context", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    _save_fig(fig, figure_path)

    # Requested separate robustness-only picture, with black value labels.
    fig_r, ax_r = plt.subplots(figsize=(6.2, 5.0))
    im_r = ax_r.imshow(heat, cmap="viridis", vmin=0, vmax=1)
    ax_r.set_xticks([0, 1], ["PSAM off", "PSAM on"])
    ax_r.set_yticks([0, 1], ["Weak benchmark", "Strong benchmark"])
    ax_r.set_title("Cumulative success probability map")
    for i in range(2):
        for j in range(2):
            ax_r.text(j, i, f"{heat[i, j]:.2f}", ha="center", va="center", color="black", fontsize=12)
    fig_r.colorbar(im_r, ax=ax_r, fraction=0.046, pad=0.04, label="Success probability")
    fig_r.tight_layout()
    _save_fig(fig_r, robustness_only_figure_path)

    heat_table = pd.DataFrame(
        {
            "benchmark_level": ["weak", "weak", "strong", "strong"],
            "psam": ["off", "on", "off", "on"],
            "success_probability": [heat[0, 0], heat[0, 1], heat[1, 0], heat[1, 1]],
        }
    )
    out = pd.concat(
        [gap_df.assign(table_type="uncertainty_gap"), heat_table.assign(table_type="robustness_heatmap")],
        ignore_index=True,
        sort=False,
    )
    _save_table(out, table_path)
    return out


def _build_4_6_primary(
    figure_path: Path,
    table_path: Path,
) -> pd.DataFrame:
    matrix = pd.DataFrame(
        [
            ["ETS-off null", "ETS OFF no-policy baseline", "Reference only", "Do not call this weak-policy control."],
            ["Policy entry effect", "Change vs ETS-off null", "Relative to no-ETS baseline", "Not policy-vs-policy by itself."],
            ["Benchmark effect", "Strong vs weak benchmark delta", "Within ETS design", "Requires parity assumptions."],
            ["PSAM effect", "PSAM on/off delta", "Within benchmark regime", "Interpret jointly with benchmark."],
            ["success_raw_tipping", "Sustained RE threshold met", "Raw transition endpoint", "No reliability screening yet."],
            ["reliability_pass", "No RM fail rows", "Reliability qualification", "A strict screening gate."],
            ["success", "Raw tipping x reliability_pass", "Policy success metric", "Can be lower than raw tipping."],
            ["robustness probability", "Per-series policy share", "Series-level robustness", "Not equal to cumulative map."],
            ["cumulative robustness", "Merged-folder robustness", "Cross-series aggregate", "Must report aggregation scope."],
        ],
        columns=["Term", "Definition", "Comparison basis", "Interpretation boundary"],
    )

    fig, ax = plt.subplots(figsize=(16, 5.8))
    ax.axis("off")
    tbl = ax.table(
        cellText=matrix.values,
        colLabels=matrix.columns,
        loc="center",
        cellLoc="left",
        colLoc="left",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1, 1.6)
    ax.set_title("4.6 Primary - Interpretation Boundary Matrix", fontsize=13, pad=12)
    _save_fig(fig, figure_path)
    _save_table(matrix, table_path)
    return matrix


def _build_4_6_supplement(
    data: SourceData,
    figure_path: Path,
    table_path: Path,
) -> pd.DataFrame:
    run_df = data.run_df
    checklist_rows = [
        ("Common LHS matrix across policy cases", bool(run_df.groupby("policy_case")["sample_id"].nunique().nunique() == 1)),
        ("Common seed replicate count across policy cases", bool(run_df.groupby("policy_case")["seed"].nunique().nunique() == 1)),
        ("ETS-off null case verified as ETS OFF", bool(data.control_is_ets_off_null)),
        ("Calibration basis locked to pre_max_ets_off_null_q95", bool(set(data.policy_df["calibration_basis"].astype(str)) == {"pre_max_ets_off_null_q95"})),
        ("Level-gate basis locked to pre_max_scenario", bool(set(data.policy_df["level_gate_basis"].astype(str)) == {"pre_max_scenario"})),
        ("Cumulative vs single-series caveat documented", True),
        ("Preferred package available in cumulative data", bool("strong_benchmark_psam" in set(data.policy_df["policy_case"].astype(str)))),
    ]
    checklist = pd.DataFrame(checklist_rows, columns=["check_item", "pass"])
    checklist["status"] = checklist["pass"].map({True: "PASS", False: "FAIL"})

    fig, ax = plt.subplots(figsize=(12, 4.8))
    ax.axis("off")
    colors = ["#C8E6C9" if p else "#FFCDD2" for p in checklist["pass"].tolist()]
    tbl = ax.table(
        cellText=checklist[["check_item", "status"]].values,
        colLabels=["Design parity check", "Status"],
        loc="center",
        cellLoc="left",
        colLoc="left",
    )
    for i, color in enumerate(colors, start=1):
        tbl[(i, 1)].set_facecolor(color)
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1, 1.5)
    ax.set_title("4.6 Supplement - Design-Parity and Meaning-Lock Checklist", fontsize=13, pad=10)
    _save_fig(fig, figure_path)
    _save_table(checklist, table_path)
    return checklist


def _build_4_7_primary(
    data: SourceData,
    label_map: dict[str, str],
    figure_path: Path,
    table_path: Path,
) -> pd.DataFrame:
    run_df = data.run_df
    hysteresis_cols = [c for c in run_df.columns if "hysteresis" in c.lower() or "persistence" in c.lower()]
    if hysteresis_cols:
        col = hysteresis_cols[0]
        plot_df = (
            run_df.groupby("policy_case", as_index=False)[col]
            .mean()
            .sort_values("policy_case")
        )
        plot_df["policy_label"] = plot_df["policy_case"].map(label_map)
        fig, ax = plt.subplots(figsize=(10, 4.5))
        ax.bar(plot_df["policy_label"], plot_df[col].astype(float), color="#5C6BC0", alpha=0.8)
        ax.set_title("4.7 Primary - Hysteresis/Persistence Comparison")
        ax.set_ylabel(f"Mean {col}")
        ax.grid(axis="y", alpha=0.2)
        fig.tight_layout()
        _save_fig(fig, figure_path)
        out = plot_df.rename(columns={col: "metric_value"})
        _save_table(out, table_path)
        return out

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.axis("off")
    ax.text(
        0.5,
        0.55,
        "4.7 Primary\nHysteresis/persistence traces are not available\nin this cumulative no-rerun pack.",
        ha="center",
        va="center",
        fontsize=13,
        bbox={"facecolor": "#FFF3E0", "edgecolor": "#EF6C00", "boxstyle": "round,pad=0.6"},
        transform=ax.transAxes,
    )
    ax.text(
        0.5,
        0.22,
        "Section retained as explicit not-estimated status\nrather than omitted.",
        ha="center",
        va="center",
        fontsize=10,
        transform=ax.transAxes,
    )
    _save_fig(fig, figure_path)
    out = pd.DataFrame(
        [
            {
                "hysteresis_data_available": False,
                "status": "not_estimated_in_current_pack",
                "note": "No hysteresis/persistence columns found in cumulative run-level file.",
            }
        ]
    )
    _save_table(out, table_path)
    return out


def _build_4_7_supplement(
    data: SourceData,
    figure_path: Path,
    table_path: Path,
) -> pd.DataFrame:
    run_df = data.run_df
    hysteresis_cols = [c for c in run_df.columns if "hysteresis" in c.lower() or "persistence" in c.lower()]
    if hysteresis_cols:
        col = hysteresis_cols[0]
        out = (
            run_df.groupby(["policy_case", "learning_level"], as_index=False)[col]
            .mean()
            .rename(columns={col: "metric_value"})
        )
        fig, ax = plt.subplots(figsize=(10, 4.5))
        for policy_case, sub in out.groupby("policy_case", sort=True):
            ax.plot(
                sub["learning_level"].astype(str),
                sub["metric_value"].astype(float),
                marker="o",
                linewidth=2.0,
                label=policy_case,
            )
        ax.set_title("4.7 Supplement - Persistence Sensitivity by Learning Level")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8, loc="best")
        fig.tight_layout()
        _save_fig(fig, figure_path)
        _save_table(out, table_path)
        return out

    fallback = pd.DataFrame(
        [
            {"required_artifact": "run-level hysteresis metric columns", "available": False},
            {"required_artifact": "policy pause/release schedule logs", "available": False},
            {"required_artifact": "post-pause trajectory summaries", "available": False},
        ]
    )
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.axis("off")
    ax.text(
        0.5,
        0.72,
        "4.7 Supplement\nData availability fallback",
        ha="center",
        va="center",
        fontsize=14,
        transform=ax.transAxes,
    )
    ax.text(
        0.5,
        0.42,
        "Hysteresis runs are absent in the selected cumulative source.\n"
        "Run dedicated pause/release experiments to populate Section 4.7.",
        ha="center",
        va="center",
        fontsize=10,
        transform=ax.transAxes,
        bbox={"facecolor": "#ECEFF1", "edgecolor": "#607D8B", "boxstyle": "round,pad=0.6"},
    )
    _save_fig(fig, figure_path)
    _save_table(fallback, table_path)
    return fallback


def _write_manifest(
    manifest_path: Path,
    *,
    data: SourceData,
    pack_dir: Path,
    control_case: str,
    preferred_package: str,
    generated_figures: list[str],
    generated_tables: list[str],
    notes: list[str],
) -> None:
    payload: dict[str, Any] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "pack_dir": str(pack_dir),
        "source_root": str(data.source_root),
        "control_definition": {
            "policy_case": control_case,
            "semantic": "ets_off_null",
            "verified_ets_off": data.control_is_ets_off_null,
        },
        "preferred_policy_package": preferred_package,
        "source_files": {
            "right_panel_rq_eoi_by_run": str(data.source_root / "right_panel_rq_eoi_by_run.csv"),
            "right_panel_rq_eoi_by_policy": str(data.source_root / "right_panel_rq_eoi_by_policy.csv"),
            "right_panel_eoi_thresholds": str(data.source_root / "right_panel_eoi_thresholds.csv"),
            "right_panel_eoi_ets_off_null_distribution": str(data.source_root / "right_panel_eoi_ets_off_null_distribution.csv"),
            "tipping_run_summary_cumulative": str(data.source_root / "tipping_run_summary_cumulative.csv"),
        },
        "figure_scope": {
            "4.1": ["primary", "supplement_gate_logic", "supplement_policy_vs_thresholds"],
            "4.2": [
                "primary",
                "supplement_proxy",
                "supplement_switching_distribution",
                "supplement_last_horizon_re_share_distribution",
            ],
            "4.3": ["primary", "supplement"],
            "4.4": ["primary", "supplement"],
            "4.5": ["primary", "supplement"],
            "4.6": ["primary", "supplement"],
            "4.7": ["primary", "supplement"],
        },
        "generated_figures": generated_figures,
        "generated_tables": generated_tables,
        "warnings": data.warnings + notes,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _write_pack_readme(pack_dir: Path, manifest_rel: str) -> None:
    readme = pack_dir / "manifest" / "README_CH4_PACK.md"
    text = "\n".join(
        [
            "# Chapter 4 Visual Pack",
            "",
            "This pack is generated from cumulative tipping-study artifacts (no rerun).",
            "",
            "## Structure",
            "- `figures/` thesis-ready PNG figures (4.1 to 4.7, primary + supplement).",
            "- `tables/` companion CSV tables for figure traceability.",
            "- `manifest/chapter4_manifest.json` source contract and generation metadata.",
            "",
            "## Notes",
            "- Canonical comparison uses ETS-off null control (`no_psam_weak_benchmark`, ETS OFF).",
            "- Preferred package for policy-vs-ETS-off-null sections: `strong_benchmark_psam`.",
            "- Section 4.1 includes two supplements: gate-logic schematic and policy-vs-threshold performance panel.",
            "- 4.1 policy-threshold artifact pair:",
            "  - `figures/fig_4_1_supplement_policy_vs_thresholds.png`",
            "  - `tables/tab_4_1_policy_vs_thresholds.csv`",
            "- Section 4.2 includes distribution supplements:",
            "  - `figures/fig_4_2_supplement_switching_response_distribution.png`",
            "  - `figures/fig_4_2_supplement_last_horizon_re_share_distribution.png`",
            "  - `tables/tab_4_2_switching_response_distribution.csv`",
            "  - `tables/tab_4_2_last_horizon_re_share_distribution.csv`",
            f"- Machine-readable manifest: `{manifest_rel}`",
        ]
    )
    readme.write_text(text, encoding="utf-8")


def main() -> int:
    args = _parse_args()
    source_root = args.source_root
    output_root = args.output_root
    control_case = str(args.control_case).strip()
    preferred_package = str(args.preferred_package).strip()

    data = _load_source_data(source_root, control_case)
    policy_cases = set(data.policy_df["policy_case"].astype(str).unique())
    if preferred_package not in policy_cases:
        raise RuntimeError(
            f"Preferred package '{preferred_package}' not found in policy-level CSV. "
            f"Available: {sorted(policy_cases)}"
        )
    if control_case not in policy_cases:
        raise RuntimeError(
            f"ETS-off null case '{control_case}' not found in policy-level CSV. "
            f"Available: {sorted(policy_cases)}"
        )

    pack_dir = output_root / f"ch4_pack_{args.timestamp}"
    fig_dir = pack_dir / "figures"
    table_dir = pack_dir / "tables"
    manifest_dir = pack_dir / "manifest"
    fig_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)

    label_map = _policy_label_map(data.policy_df, data.answers_policy_df)
    generated_figures: list[str] = []
    generated_tables: list[str] = []
    notes: list[str] = []

    fig_41p = fig_dir / "fig_4_1_primary_ets_off_null_calibration.png"
    tab_41p = table_dir / "tab_4_1_primary_ets_off_null_calibration.csv"
    _build_4_1_primary(data, fig_41p, tab_41p)
    generated_figures.append(str(fig_41p.relative_to(pack_dir)))
    generated_tables.append(str(tab_41p.relative_to(pack_dir)))

    fig_41s = fig_dir / "fig_4_1_supplement_eoi_gate_logic.png"
    tab_41s = table_dir / "tab_4_1_supplement_eoi_gate_logic.csv"
    _build_4_1_supplement(fig_41s, tab_41s)
    generated_figures.append(str(fig_41s.relative_to(pack_dir)))
    generated_tables.append(str(tab_41s.relative_to(pack_dir)))

    fig_41x = fig_dir / "fig_4_1_supplement_policy_vs_thresholds.png"
    tab_41x = table_dir / "tab_4_1_policy_vs_thresholds.csv"
    threshold_compare_df = _build_4_1_policy_vs_thresholds(data, label_map, fig_41x, tab_41x)
    generated_figures.append(str(fig_41x.relative_to(pack_dir)))
    generated_tables.append(str(tab_41x.relative_to(pack_dir)))
    max_diff = float(pd.to_numeric(threshold_compare_df["calibrated_level_gate_abs_diff"], errors="coerce").max())
    if max_diff > 1e-9:
        notes.append(
            f"4.1 policy-threshold table level-share differs from policy CSV by up to {max_diff:.6g}; "
            "check source consistency."
        )

    fig_42p = fig_dir / "fig_4_2_primary_tipping_distribution.png"
    tab_42p = table_dir / "tab_4_2_primary_tipping_distribution.csv"
    _build_4_2_primary(data, label_map, fig_42p, tab_42p)
    generated_figures.append(str(fig_42p.relative_to(pack_dir)))
    generated_tables.append(str(tab_42p.relative_to(pack_dir)))

    fig_42s = fig_dir / "fig_4_2_supplement_re_trajectory_proxy.png"
    tab_42s = table_dir / "tab_4_2_supplement_re_trajectory_proxy.csv"
    _build_4_2_supplement(data, label_map, fig_42s, tab_42s)
    generated_figures.append(str(fig_42s.relative_to(pack_dir)))
    generated_tables.append(str(tab_42s.relative_to(pack_dir)))
    notes.append("4.2 supplement uses trajectory proxies because yearly RE traces are unavailable in cumulative no-rerun files.")

    fig_42sw = fig_dir / "fig_4_2_supplement_switching_response_distribution.png"
    tab_42sw = table_dir / "tab_4_2_switching_response_distribution.csv"
    fig_42re = fig_dir / "fig_4_2_supplement_last_horizon_re_share_distribution.png"
    tab_42re = table_dir / "tab_4_2_last_horizon_re_share_distribution.csv"
    _build_4_2_distribution_supplements(
        data,
        label_map,
        switching_figure_path=fig_42sw,
        switching_table_path=tab_42sw,
        re_share_figure_path=fig_42re,
        re_share_table_path=tab_42re,
    )
    generated_figures.append(str(fig_42sw.relative_to(pack_dir)))
    generated_tables.append(str(tab_42sw.relative_to(pack_dir)))
    generated_figures.append(str(fig_42re.relative_to(pack_dir)))
    generated_tables.append(str(tab_42re.relative_to(pack_dir)))

    fig_43p = fig_dir / "fig_4_3_primary_policy_minus_ets_off_null_deltas.png"
    tab_43p = table_dir / "tab_4_3_primary_policy_minus_ets_off_null_deltas.csv"
    _build_4_3_primary(data, label_map, control_case, fig_43p, tab_43p)
    generated_figures.append(str(fig_43p.relative_to(pack_dir)))
    generated_tables.append(str(tab_43p.relative_to(pack_dir)))

    fig_43s = fig_dir / "fig_4_3_supplement_transition_signal_chain.png"
    tab_43s = table_dir / "tab_4_3_supplement_transition_signal_chain.csv"
    _build_4_3_supplement(data, label_map, control_case, preferred_package, fig_43s, tab_43s)
    generated_figures.append(str(fig_43s.relative_to(pack_dir)))
    generated_tables.append(str(tab_43s.relative_to(pack_dir)))

    fig_44p = fig_dir / "fig_4_4_primary_decomposition_waterfall.png"
    tab_44p = table_dir / "tab_4_4_primary_decomposition_waterfall.csv"
    _build_4_4_primary(data, label_map, fig_44p, tab_44p)
    generated_figures.append(str(fig_44p.relative_to(pack_dir)))
    generated_tables.append(str(tab_44p.relative_to(pack_dir)))

    fig_44s = fig_dir / "fig_4_4_supplement_interaction_plot.png"
    tab_44s = table_dir / "tab_4_4_supplement_interaction_plot.csv"
    _build_4_4_supplement(data, fig_44s, tab_44s)
    generated_figures.append(str(fig_44s.relative_to(pack_dir)))
    generated_tables.append(str(tab_44s.relative_to(pack_dir)))

    fig_45p = fig_dir / "fig_4_5_primary_uncertainty_boxplots.png"
    tab_45p = table_dir / "tab_4_5_primary_uncertainty_boxplots.csv"
    gap_df = _build_4_5_primary(data, label_map, control_case, preferred_package, fig_45p, tab_45p)
    generated_figures.append(str(fig_45p.relative_to(pack_dir)))
    generated_tables.append(str(tab_45p.relative_to(pack_dir)))

    fig_45s = fig_dir / "fig_4_5_supplement_gap_and_robustness_map.png"
    fig_45r = fig_dir / "fig_4_5_supplement_robustness_map_only.png"
    tab_45s = table_dir / "tab_4_5_supplement_gap_and_robustness_map.csv"
    _build_4_5_supplement(data, gap_df, label_map, control_case, fig_45s, fig_45r, tab_45s)
    generated_figures.append(str(fig_45s.relative_to(pack_dir)))
    generated_figures.append(str(fig_45r.relative_to(pack_dir)))
    generated_tables.append(str(tab_45s.relative_to(pack_dir)))

    fig_46p = fig_dir / "fig_4_6_primary_interpretation_matrix.png"
    tab_46p = table_dir / "tab_4_6_primary_interpretation_matrix.csv"
    _build_4_6_primary(fig_46p, tab_46p)
    generated_figures.append(str(fig_46p.relative_to(pack_dir)))
    generated_tables.append(str(tab_46p.relative_to(pack_dir)))

    fig_46s = fig_dir / "fig_4_6_supplement_design_parity_checklist.png"
    tab_46s = table_dir / "tab_4_6_supplement_design_parity_checklist.csv"
    _build_4_6_supplement(data, fig_46s, tab_46s)
    generated_figures.append(str(fig_46s.relative_to(pack_dir)))
    generated_tables.append(str(tab_46s.relative_to(pack_dir)))

    fig_47p = fig_dir / "fig_4_7_primary_hysteresis_or_fallback.png"
    tab_47p = table_dir / "tab_4_7_primary_hysteresis_or_fallback.csv"
    hys_primary = _build_4_7_primary(data, label_map, fig_47p, tab_47p)
    generated_figures.append(str(fig_47p.relative_to(pack_dir)))
    generated_tables.append(str(tab_47p.relative_to(pack_dir)))

    fig_47s = fig_dir / "fig_4_7_supplement_hysteresis_availability.png"
    tab_47s = table_dir / "tab_4_7_supplement_hysteresis_availability.csv"
    _build_4_7_supplement(data, fig_47s, tab_47s)
    generated_figures.append(str(fig_47s.relative_to(pack_dir)))
    generated_tables.append(str(tab_47s.relative_to(pack_dir)))
    if "hysteresis_data_available" in hys_primary.columns and not bool(hys_primary["hysteresis_data_available"].iloc[0]):
        notes.append("Section 4.7 used explicit fallback visuals because hysteresis traces are unavailable.")

    manifest_path = manifest_dir / "chapter4_manifest.json"
    _write_manifest(
        manifest_path,
        data=data,
        pack_dir=pack_dir,
        control_case=control_case,
        preferred_package=preferred_package,
        generated_figures=generated_figures,
        generated_tables=generated_tables,
        notes=notes,
    )
    # Convenience copy at pack root for quick discovery.
    (pack_dir / "chapter4_manifest.json").write_text(
        manifest_path.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    _write_pack_readme(pack_dir, "manifest/chapter4_manifest.json")

    print(f"[OK] Chapter 4 pack generated: {pack_dir}")
    print(f"[OK] Figures: {len(generated_figures)}")
    print(f"[OK] Tables: {len(generated_tables)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
