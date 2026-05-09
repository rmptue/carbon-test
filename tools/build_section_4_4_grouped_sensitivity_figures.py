"""Build grouped Section 4.4 sensitivity figures and a compact DOCX.

This is a no-rerun synthesis step. It reads local sensitivity campaign outputs
and creates a smaller, thesis-ready set of grouped figures that focus on the
substantive signals. Paths can be passed explicitly or auto-discovered under
``output/tipping-study/campaigns``.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CAMPAIGN_ROOT = ROOT / "output" / "tipping-study" / "campaigns"
DEFAULT_OUT_DIR = ROOT / "output" / "doc"
DEFAULT_FIG_DIR_NAME = "section_4_4_grouped_effect_figures"
DEFAULT_DOCX_NAME = "Section_4_4_Policy_Lever_Decomposition_Sensitivity_v6_grouped_essential.docx"
DEFAULT_RANKING_NAME = "Section_4_4_Grouped_Sensitivity_Effect_Ranking_v6.csv"
DEFAULT_SUMMARY_NAME = "Section_4_4_Grouped_Sensitivity_Thesis_Summary_v6.csv"


@dataclass(frozen=True)
class CampaignPaths:
    benchmark_sensitivity_dir: Path
    psam_sensitivity_dir: Path
    benchmark_phi_dir: Path
    phi_rho_dir: Path


@dataclass(frozen=True)
class OutputPaths:
    out_dir: Path
    fig_dir: Path
    docx_path: Path
    ranking_csv: Path
    summary_csv: Path


FACTOR_ORDER = [
    "auction_share",
    "bau_issuance_ceiling_share",
    "benchmark_tightening_rate",
    "psam_intake_rate_phi",
    "psam_min_adjustment_mtco2",
    "psam_min_adjustment_share_rho",
]

FACTOR_LABELS = {
    "auction_share": "Auction share",
    "bau_issuance_ceiling_share": "Allowance cap share",
    "benchmark_tightening_rate": "Benchmark tightening",
    "psam_intake_rate_phi": "PSAM phi",
    "psam_min_adjustment_mtco2": "PSAM m_min",
    "psam_min_adjustment_share_rho": "PSAM rho",
}

FACTOR_COLORS = {
    "auction_share": "#0B5CAD",
    "bau_issuance_ceiling_share": "#009E73",
    "benchmark_tightening_rate": "#E69F00",
    "psam_intake_rate_phi": "#CC79A7",
    "psam_min_adjustment_mtco2": "#56B4E9",
    "psam_min_adjustment_share_rho": "#666666",
}

FACTOR_MARKERS = {
    "auction_share": "o",
    "bau_issuance_ceiling_share": "s",
    "benchmark_tightening_rate": "^",
    "psam_intake_rate_phi": "D",
    "psam_min_adjustment_mtco2": "X",
    "psam_min_adjustment_share_rho": "x",
}

FACTOR_HATCHES = {
    "auction_share": "",
    "bau_issuance_ceiling_share": "///",
    "benchmark_tightening_rate": "\\\\\\",
    "psam_intake_rate_phi": "xx",
    "psam_min_adjustment_mtco2": "..",
    "psam_min_adjustment_share_rho": "--",
}

OUTCOMES = {
    "mean_carbon_price_usd_tco2_policy": {
        "label": "Mean carbon price",
        "axis": "Delta from factor baseline (USD/tCO2)",
        "unit": "USD/tCO2",
        "fmt": "{:.4g}",
    },
    "re_gradient_pre_tipping_5y": {
        "label": "Pre-tipping renewable gradient",
        "axis": "Delta from factor baseline (renewable share/year)",
        "unit": "share/year",
        "fmt": "{:.4g}",
    },
    "mean_bsr_demand_to_supply_policy": {
        "label": "BSR demand/supply",
        "axis": "Delta from factor baseline",
        "unit": "ratio",
        "fmt": "{:.4g}",
    },
    "mean_final_tipping_monitor_index": {
        "label": "Final tipping monitor",
        "axis": "Delta from factor baseline",
        "unit": "index",
        "fmt": "{:.4g}",
    },
    "tipping_year": {
        "label": "Tipping year",
        "axis": "Delta from factor baseline (years)",
        "unit": "years",
        "fmt": "{:.3g}",
    },
}

INTERACTION_OUTCOMES = {
    "tipping_year": "Tipping year",
    "re_gradient_pre_tipping_5y": "RE gradient",
    "mean_carbon_price_usd_tco2_policy": "Mean carbon price",
    "carbon_price_at_tipping_year_usd_tco2": "Price at tipping",
    "mean_bsr_demand_to_supply_policy": "BSR",
    "effective_compliance_burden_usd_mwh": "Compliance burden",
    "mean_final_tipping_monitor_index": "Final monitor",
}

INTERACTION_LABELS = {
    "benchmark_phi": "Benchmark tightening x PSAM phi",
    "phi_rho": "PSAM phi x PSAM rho",
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build grouped Section 4.4 sensitivity figures from existing campaign outputs.",
        epilog=(
            "If source paths are not supplied, the script searches --campaign-root for matching "
            "sensitivity_effect_vs_base.csv and interaction_contrast_summary.csv files."
        ),
    )
    parser.add_argument(
        "--campaign-root",
        type=Path,
        default=DEFAULT_CAMPAIGN_ROOT,
        help="Root folder containing tipping-study campaign folders.",
    )
    parser.add_argument(
        "--benchmark-sensitivity-dir",
        type=Path,
        help="Folder containing benchmark/local sensitivity_effect_vs_base.csv.",
    )
    parser.add_argument(
        "--psam-sensitivity-dir",
        type=Path,
        help="Folder containing PSAM/local sensitivity_effect_vs_base.csv.",
    )
    parser.add_argument(
        "--benchmark-phi-dir",
        type=Path,
        help="Folder containing benchmark_phi interaction_contrast_summary.csv.",
    )
    parser.add_argument(
        "--phi-rho-dir",
        type=Path,
        help="Folder containing phi_rho interaction_contrast_summary.csv.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Directory for the DOCX, CSV summaries, and default figure folder.",
    )
    parser.add_argument(
        "--figure-dir",
        type=Path,
        help="Directory for generated figures. Defaults to <output-dir>/section_4_4_grouped_effect_figures.",
    )
    parser.add_argument(
        "--docx-path",
        type=Path,
        help=f"Output DOCX path. Defaults to <output-dir>/{DEFAULT_DOCX_NAME}.",
    )
    parser.add_argument(
        "--ranking-csv",
        type=Path,
        help=f"Effect-ranking CSV path. Defaults to <output-dir>/{DEFAULT_RANKING_NAME}.",
    )
    parser.add_argument(
        "--summary-csv",
        type=Path,
        help=f"Thesis-summary CSV path. Defaults to <output-dir>/{DEFAULT_SUMMARY_NAME}.",
    )
    return parser.parse_args()


def _as_project_path(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def _display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def _candidate_csvs(campaign_root: Path, filename: str) -> list[Path]:
    if not campaign_root.exists():
        return []
    return sorted(
        campaign_root.rglob(filename),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )


def _discover_sensitivity_dir(campaign_root: Path, required_factors: set[str]) -> Path | None:
    for csv_path in _candidate_csvs(campaign_root, "sensitivity_effect_vs_base.csv"):
        try:
            df = pd.read_csv(csv_path, usecols=["factor"])
        except (OSError, ValueError):
            continue
        factors = set(df["factor"].dropna().astype(str))
        if required_factors.issubset(factors):
            return csv_path.parent
    return None


def _discover_interaction_dir(campaign_root: Path, interaction_design: str) -> Path | None:
    for csv_path in _candidate_csvs(campaign_root, "interaction_contrast_summary.csv"):
        try:
            df = pd.read_csv(csv_path, usecols=["interaction_design"])
        except (OSError, ValueError):
            continue
        designs = set(df["interaction_design"].dropna().astype(str))
        if interaction_design in designs:
            return csv_path.parent
    return None


def _require_source_dir(path: Path | None, label: str, filename: str, flag: str) -> Path:
    if path is None:
        raise FileNotFoundError(
            f"Could not find {label}. Pass {flag} with the folder containing {filename}."
        )
    csv_path = path / filename
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Could not find {_display_path(csv_path)}. Pass {flag} with the folder containing {filename}."
        )
    return path


def _resolve_campaign_paths(args: argparse.Namespace) -> CampaignPaths:
    campaign_root = _as_project_path(args.campaign_root)
    benchmark_required = {"auction_share", "bau_issuance_ceiling_share", "benchmark_tightening_rate"}
    psam_required = {
        "psam_intake_rate_phi",
        "psam_min_adjustment_mtco2",
        "psam_min_adjustment_share_rho",
    }
    benchmark_sensitivity_dir = (
        _as_project_path(args.benchmark_sensitivity_dir)
        if args.benchmark_sensitivity_dir
        else _discover_sensitivity_dir(campaign_root, benchmark_required)
    )
    psam_sensitivity_dir = (
        _as_project_path(args.psam_sensitivity_dir)
        if args.psam_sensitivity_dir
        else _discover_sensitivity_dir(campaign_root, psam_required)
    )
    benchmark_phi_dir = (
        _as_project_path(args.benchmark_phi_dir)
        if args.benchmark_phi_dir
        else _discover_interaction_dir(campaign_root, "benchmark_phi")
    )
    phi_rho_dir = (
        _as_project_path(args.phi_rho_dir)
        if args.phi_rho_dir
        else _discover_interaction_dir(campaign_root, "phi_rho")
    )
    return CampaignPaths(
        benchmark_sensitivity_dir=_require_source_dir(
            benchmark_sensitivity_dir,
            "benchmark local sensitivity output",
            "sensitivity_effect_vs_base.csv",
            "--benchmark-sensitivity-dir",
        ),
        psam_sensitivity_dir=_require_source_dir(
            psam_sensitivity_dir,
            "PSAM local sensitivity output",
            "sensitivity_effect_vs_base.csv",
            "--psam-sensitivity-dir",
        ),
        benchmark_phi_dir=_require_source_dir(
            benchmark_phi_dir,
            "benchmark_phi interaction output",
            "interaction_contrast_summary.csv",
            "--benchmark-phi-dir",
        ),
        phi_rho_dir=_require_source_dir(
            phi_rho_dir,
            "phi_rho interaction output",
            "interaction_contrast_summary.csv",
            "--phi-rho-dir",
        ),
    )


def _resolve_output_paths(args: argparse.Namespace) -> OutputPaths:
    out_dir = _as_project_path(args.output_dir)
    fig_dir = _as_project_path(args.figure_dir) if args.figure_dir else out_dir / DEFAULT_FIG_DIR_NAME
    docx_path = _as_project_path(args.docx_path) if args.docx_path else out_dir / DEFAULT_DOCX_NAME
    ranking_csv = _as_project_path(args.ranking_csv) if args.ranking_csv else out_dir / DEFAULT_RANKING_NAME
    summary_csv = _as_project_path(args.summary_csv) if args.summary_csv else out_dir / DEFAULT_SUMMARY_NAME
    return OutputPaths(
        out_dir=out_dir,
        fig_dir=fig_dir,
        docx_path=docx_path,
        ranking_csv=ranking_csv,
        summary_csv=summary_csv,
    )


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def _clean_effect_frame(path: Path) -> pd.DataFrame:
    df = _read_csv(path)
    numeric_cols = [
        "base_level_value",
        "level_index",
        "level_value",
        "base_median",
        "level_median",
        "delta_vs_base",
        "percent_delta_vs_base",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df["factor_label"] = df["factor"].map(FACTOR_LABELS).fillna(df["factor_label"])
    return df


def load_effects(campaign_paths: CampaignPaths) -> pd.DataFrame:
    bench = _clean_effect_frame(campaign_paths.benchmark_sensitivity_dir / "sensitivity_effect_vs_base.csv")
    psam = _clean_effect_frame(campaign_paths.psam_sensitivity_dir / "sensitivity_effect_vs_base.csv")
    df = pd.concat([bench, psam], ignore_index=True)
    df = df[df["factor"].isin(FACTOR_ORDER)].copy()
    df["factor_label"] = df["factor"].map(FACTOR_LABELS)
    return df


def _normalised_level(group: pd.DataFrame) -> pd.Series:
    vals = pd.to_numeric(group["level_value"], errors="coerce")
    lo = vals.min()
    hi = vals.max()
    if not math.isfinite(lo) or not math.isfinite(hi) or hi == lo:
        return pd.Series(np.zeros(len(group)), index=group.index)
    return (vals - lo) / (hi - lo)


def build_rankings(effects: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for outcome, meta in OUTCOMES.items():
        sub = effects[effects["outcome"] == outcome].copy()
        for factor in FACTOR_ORDER:
            g = sub[sub["factor"] == factor].copy()
            if g.empty:
                continue
            g["abs_delta"] = g["delta_vs_base"].abs()
            idx = g["abs_delta"].idxmax()
            max_row = g.loc[idx]
            rows.append(
                {
                    "outcome": outcome,
                    "outcome_label": meta["label"],
                    "factor": factor,
                    "factor_label": FACTOR_LABELS[factor],
                    "base_level_value": float(max_row["base_level_value"]),
                    "level_at_max_abs_effect": float(max_row["level_value"]),
                    "delta_at_max_abs_effect": float(max_row["delta_vs_base"]),
                    "max_abs_delta": float(max_row["abs_delta"]),
                    "percent_delta_at_max_abs_effect": float(max_row["percent_delta_vs_base"])
                    if pd.notna(max_row["percent_delta_vs_base"])
                    else np.nan,
                    "min_delta_vs_base": float(g["delta_vs_base"].min()),
                    "max_delta_vs_base": float(g["delta_vs_base"].max()),
                    "unit": meta["unit"],
                }
            )
    ranking = pd.DataFrame(rows)
    if ranking.empty:
        raise ValueError("No ranking rows created")
    ranking["factor_order"] = ranking["factor"].map({f: i for i, f in enumerate(FACTOR_ORDER)})
    ranking["outcome_order"] = ranking["outcome"].map({o: i for i, o in enumerate(OUTCOMES)})
    ranking = ranking.sort_values(["outcome_order", "max_abs_delta", "factor_order"], ascending=[True, False, True])
    ranking = ranking.drop(columns=["factor_order", "outcome_order"])
    return ranking


def _format_level(value: float) -> str:
    if abs(value) >= 10:
        return f"{value:.0f}"
    if abs(value) >= 1:
        return f"{value:.2g}"
    return f"{value:.3g}"


def _format_delta(value: float, outcome: str) -> str:
    abs_val = abs(value)
    if outcome == "tipping_year":
        return f"{value:.0f}"
    if abs_val == 0 or (outcome == "re_gradient_pre_tipping_5y" and abs_val < 5e-6):
        return "0"
    if outcome == "re_gradient_pre_tipping_5y":
        return f"{value:.5f}"
    if abs_val >= 1:
        return f"{value:.2f}"
    if abs_val >= 0.01:
        return f"{value:.3f}"
    return f"{value:.4f}"


def _add_panel_label(ax: plt.Axes, text: str) -> None:
    ax.text(
        -0.02,
        1.06,
        text,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=10,
        fontweight="bold",
    )


def plot_grouped_outcome(effects: pd.DataFrame, ranking: pd.DataFrame, outcome: str, path: Path) -> None:
    meta = OUTCOMES[outcome]
    sub = effects[effects["outcome"] == outcome].copy()
    sub["norm_level"] = 0.0
    for _, idx in sub.groupby("factor").groups.items():
        sub.loc[idx, "norm_level"] = _normalised_level(sub.loc[idx])
    rank_sub = ranking[ranking["outcome"] == outcome].copy()
    rank_sub = rank_sub.sort_values("max_abs_delta", ascending=True)

    fig, (ax_curve, ax_rank) = plt.subplots(
        1,
        2,
        figsize=(12.0, 5.4),
        gridspec_kw={"width_ratios": [1.25, 1.0]},
        constrained_layout=True,
    )

    for factor in FACTOR_ORDER:
        g = sub[sub["factor"] == factor].sort_values("level_value")
        if g.empty:
            continue
        ax_curve.plot(
            g["norm_level"],
            g["delta_vs_base"],
            marker=FACTOR_MARKERS[factor],
            linewidth=2.0 if factor in {"auction_share", "bau_issuance_ceiling_share"} else 1.5,
            markersize=6.5,
            color=FACTOR_COLORS[factor],
            markeredgecolor="#222222",
            markeredgewidth=0.65,
            label=FACTOR_LABELS[factor],
        )

    ax_curve.axhline(0, color="#333333", linewidth=0.9, linestyle="--", alpha=0.75)
    ax_curve.set_title(f"{meta['label']} response by slider level", fontsize=12, pad=12)
    ax_curve.set_xlabel("Normalised local slider range (low to high)")
    ax_curve.set_ylabel(meta["axis"])
    ax_curve.grid(axis="y", color="#D8DDE6", linewidth=0.8, alpha=0.8)
    ax_curve.grid(axis="x", color="#EEF1F5", linewidth=0.6, alpha=0.65)
    ax_curve.legend(loc="best", fontsize=8, frameon=False)
    _add_panel_label(ax_curve, "A")

    y = np.arange(len(rank_sub))
    colors = [FACTOR_COLORS[f] for f in rank_sub["factor"]]
    bars = ax_rank.barh(
        y,
        rank_sub["max_abs_delta"],
        color=colors,
        alpha=0.9,
        edgecolor="#222222",
        linewidth=0.45,
    )
    for patch, factor in zip(bars, rank_sub["factor"]):
        patch.set_hatch(FACTOR_HATCHES[factor])
    ax_rank.set_yticks(y)
    ax_rank.set_yticklabels(rank_sub["factor_label"], fontsize=9)
    ax_rank.set_title("Ranked maximum absolute local effect", fontsize=12, pad=12)
    ax_rank.set_xlabel(f"Max |delta| ({meta['unit']})")
    ax_rank.grid(axis="x", color="#D8DDE6", linewidth=0.8, alpha=0.8)
    ax_rank.set_axisbelow(True)
    _add_panel_label(ax_rank, "B")

    x_max = float(rank_sub["max_abs_delta"].max())
    if x_max <= 0:
        x_max = 1.0
    ax_rank.set_xlim(0, x_max * 1.22)
    for yi, row in enumerate(rank_sub.itertuples(index=False)):
        sign_delta = float(row.delta_at_max_abs_effect)
        text = f"{_format_delta(sign_delta, outcome)} at {_format_level(float(row.level_at_max_abs_effect))}"
        xpos = max(float(row.max_abs_delta) + x_max * 0.025, x_max * 0.025)
        ax_rank.text(xpos, yi, text, va="center", ha="left", fontsize=8)

    fig.suptitle(
        f"Grouped local sensitivity: {meta['label']}",
        fontsize=15,
        fontweight="bold",
        y=1.03,
    )
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_effect_map(ranking: pd.DataFrame, path: Path) -> None:
    outcome_order = [
        "mean_carbon_price_usd_tco2_policy",
        "re_gradient_pre_tipping_5y",
        "mean_bsr_demand_to_supply_policy",
        "mean_final_tipping_monitor_index",
        "tipping_year",
    ]
    outcome_short_labels = {
        "mean_carbon_price_usd_tco2_policy": "Carbon price",
        "re_gradient_pre_tipping_5y": "RE gradient",
        "mean_bsr_demand_to_supply_policy": "BSR",
        "mean_final_tipping_monitor_index": "Final monitor",
        "tipping_year": "Tipping year",
    }
    sub = ranking[ranking["outcome"].isin(outcome_order)].copy()

    values = np.zeros((len(FACTOR_ORDER), len(outcome_order)))
    labels = [["" for _ in outcome_order] for _ in FACTOR_ORDER]
    for i, factor in enumerate(FACTOR_ORDER):
        for j, outcome in enumerate(outcome_order):
            row = sub[(sub["factor"] == factor) & (sub["outcome"] == outcome)]
            if row.empty:
                continue
            value = float(row.iloc[0]["max_abs_delta"])
            values[i, j] = value
            labels[i][j] = _format_delta(value, outcome)

    norm_values = values.copy()
    for j in range(norm_values.shape[1]):
        col_max = float(np.nanmax(norm_values[:, j]))
        if col_max > 0:
            norm_values[:, j] = norm_values[:, j] / col_max
        else:
            norm_values[:, j] = 0

    fig, ax = plt.subplots(figsize=(10.6, 5.8), constrained_layout=True)
    im = ax.imshow(norm_values, aspect="auto", cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(np.arange(len(outcome_order)))
    ax.set_xticklabels([outcome_short_labels[o] for o in outcome_order], rotation=0, ha="center")
    ax.set_yticks(np.arange(len(FACTOR_ORDER)))
    ax.set_yticklabels([FACTOR_LABELS[f] for f in FACTOR_ORDER])
    ax.set_title("Where the local sensitivity signal is concentrated", fontsize=15, fontweight="bold", pad=18)

    for i in range(len(FACTOR_ORDER)):
        for j in range(len(outcome_order)):
            color = "white" if norm_values[i, j] > 0.55 else "#111111"
            ax.text(j, i, labels[i][j], ha="center", va="center", fontsize=8.5, color=color)

    ax.set_xticks(np.arange(-0.5, len(outcome_order), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(FACTOR_ORDER), 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.2)
    ax.tick_params(which="minor", bottom=False, left=False)
    cbar = fig.colorbar(im, ax=ax, shrink=0.78)
    cbar.set_label("Effect magnitude, normalised within each outcome", rotation=90)
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def load_interactions(campaign_paths: CampaignPaths) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for path in [
        campaign_paths.benchmark_phi_dir / "interaction_contrast_summary.csv",
        campaign_paths.phi_rho_dir / "interaction_contrast_summary.csv",
    ]:
        df = _read_csv(path)
        for col in [
            "median_interaction_contrast",
            "q1_interaction_contrast",
            "q3_interaction_contrast",
            "min_interaction_contrast",
            "max_interaction_contrast",
        ]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def _local_effect_denominators(effects: pd.DataFrame) -> dict[str, float]:
    denominators: dict[str, float] = {}
    for outcome in INTERACTION_OUTCOMES:
        sub = effects[effects["outcome"] == outcome]
        if sub.empty:
            denominators[outcome] = 1.0
            continue
        max_abs = float(pd.to_numeric(sub["delta_vs_base"], errors="coerce").abs().max())
        denominators[outcome] = max_abs if math.isfinite(max_abs) and max_abs > 0 else 1.0
    return denominators


def plot_interaction_contrasts(effects: pd.DataFrame, interactions: pd.DataFrame, path: Path) -> None:
    denominators = _local_effect_denominators(effects)
    rows: list[dict[str, object]] = []
    for design in INTERACTION_LABELS:
        for outcome, label in INTERACTION_OUTCOMES.items():
            row = interactions[
                (interactions["interaction_design"] == design) & (interactions["outcome"] == outcome)
            ]
            if row.empty:
                continue
            r = row.iloc[0]
            denom = denominators[outcome]
            rows.append(
                {
                    "interaction_design": design,
                    "interaction_label": INTERACTION_LABELS[design],
                    "outcome": outcome,
                    "outcome_label": label,
                    "median_scaled": 100.0 * float(r["median_interaction_contrast"]) / denom,
                    "q1_scaled": 100.0 * float(r["q1_interaction_contrast"]) / denom,
                    "q3_scaled": 100.0 * float(r["q3_interaction_contrast"]) / denom,
                    "median_raw": float(r["median_interaction_contrast"]),
                }
            )

    plot_df = pd.DataFrame(rows)
    if plot_df.empty:
        raise ValueError("No interaction rows available for plotting")

    y_labels = list(INTERACTION_OUTCOMES.values())
    y_positions = np.arange(len(y_labels))
    marker_map = {"benchmark_phi": "s", "phi_rho": "D"}
    color_map = {"benchmark_phi": "#8E44AD", "phi_rho": "#117A65"}

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.8), sharey=True, constrained_layout=True)
    for ax, design in zip(axes, INTERACTION_LABELS):
        sub = plot_df[plot_df["interaction_design"] == design].copy()
        sub["y"] = sub["outcome_label"].map({label: idx for idx, label in enumerate(y_labels)})
        x = sub["median_scaled"].to_numpy(dtype=float)
        lower = x - sub["q1_scaled"].to_numpy(dtype=float)
        upper = sub["q3_scaled"].to_numpy(dtype=float) - x
        ax.errorbar(
            x,
            sub["y"],
            xerr=np.vstack([lower, upper]),
            fmt=marker_map[design],
            color=color_map[design],
            markerfacecolor=color_map[design],
            markeredgecolor="#222222",
            markeredgewidth=0.65,
            markersize=7,
            linewidth=1.5,
            capsize=3,
        )
        ax.axvline(0, color="#333333", linestyle="--", linewidth=0.9)
        ax.set_title(INTERACTION_LABELS[design], fontsize=12, pad=12)
        ax.set_xlabel("Interaction contrast (% of largest local effect)")
        ax.grid(axis="x", color="#D8DDE6", linewidth=0.8, alpha=0.85)
        ax.set_axisbelow(True)
        ax.set_yticks(y_positions)
        ax.set_yticklabels(y_labels)
        _add_panel_label(ax, "A" if design == "benchmark_phi" else "B")

        for row in sub.itertuples(index=False):
            raw = float(row.median_raw)
            label = "0" if abs(raw) < 5e-7 else f"{raw:.3g}"
            xpos = float(row.median_scaled)
            ha = "left" if xpos >= 0 else "right"
            offset = 0.08 if xpos >= 0 else -0.08
            ax.text(xpos + offset, int(row.y), label, va="center", ha=ha, fontsize=8)

    max_abs_scaled = float(np.nanmax(np.abs(plot_df[["q1_scaled", "q3_scaled"]].to_numpy(dtype=float))))
    x_lim = max(1.5, min(12.0, max_abs_scaled * 1.35))
    for ax in axes:
        ax.set_xlim(-x_lim, x_lim)
    fig.suptitle(
        "Targeted factorial interaction contrasts",
        fontsize=15,
        fontweight="bold",
        y=1.03,
    )
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def build_thesis_summary(ranking: pd.DataFrame, interactions: pd.DataFrame) -> pd.DataFrame:
    def _max(factor: str, outcome: str) -> float:
        row = ranking[(ranking["factor"] == factor) & (ranking["outcome"] == outcome)]
        return float(row.iloc[0]["delta_at_max_abs_effect"]) if not row.empty else np.nan

    def _interaction(design: str, outcome: str) -> float:
        row = interactions[
            (interactions["interaction_design"] == design) & (interactions["outcome"] == outcome)
        ]
        return float(row.iloc[0]["median_interaction_contrast"]) if not row.empty else np.nan

    rows = [
        {
            "claim": "Tipping timing is invariant in the local slider campaigns.",
            "evidence": "Median tipping year remains 2045 for every tested level of benchmark tightening, auction share, allowance cap share, phi, rho, and m_min.",
        },
        {
            "claim": "Auction share carries the dominant local carbon-price signal.",
            "evidence": (
                "Moving from the 0.20 baseline to zero auctioning changes median mean carbon price by "
                f"{_max('auction_share', 'mean_carbon_price_usd_tco2_policy'):.2f} USD/tCO2."
            ),
        },
        {
            "claim": "Allowance cap share is the secondary scarcity lever for carbon price.",
            "evidence": (
                "Moving from the 1.00 baseline to 0.70 changes median mean carbon price by "
                f"{_max('bau_issuance_ceiling_share', 'mean_carbon_price_usd_tco2_policy'):.3f} USD/tCO2."
            ),
        },
        {
            "claim": "Renewable-gradient movement is concentrated in auction share.",
            "evidence": (
                "The largest median pre-tipping renewable-gradient change is "
                f"{_max('auction_share', 're_gradient_pre_tipping_5y'):.5f} share/year at zero auctioning; "
                "other sliders are near-flat."
            ),
        },
        {
            "claim": "PSAM rho is inactive in this central local design.",
            "evidence": "The maximum recorded local delta for rho is zero across the tracked headline outcomes.",
        },
        {
            "claim": "Targeted interactions do not warrant separate narrative figures.",
            "evidence": (
                "Benchmark x phi has near-zero median contrasts for mean carbon price "
                f"({_interaction('benchmark_phi', 'mean_carbon_price_usd_tco2_policy'):.6f}) "
                "and zero for renewable gradient and tipping year; phi x rho is zero across tracked outcomes."
            ),
        },
    ]
    return pd.DataFrame(rows)


def _set_normal_style(document: Document) -> None:
    style = document.styles["Normal"]
    style.font.name = "Aptos"
    style.font.size = Pt(10.5)
    for style_name in ["Heading 1", "Heading 2", "Heading 3"]:
        if style_name in document.styles:
            document.styles[style_name].font.name = "Aptos"


def _add_caption(document: Document, caption: str) -> None:
    para = document.add_paragraph(caption)
    para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for run in para.runs:
        run.italic = True
        run.font.size = Pt(9)


def _add_source_note(document: Document, text: str) -> None:
    para = document.add_paragraph(text)
    for run in para.runs:
        run.font.size = Pt(8)
        run.font.color.rgb = None


def build_docx(
    fig_paths: dict[str, Path],
    ranking: pd.DataFrame,
    thesis_summary: pd.DataFrame,
    campaign_paths: CampaignPaths,
    docx_path: Path,
) -> None:
    document = Document()
    _set_normal_style(document)
    section = document.sections[0]
    section.top_margin = Inches(0.75)
    section.bottom_margin = Inches(0.75)
    section.left_margin = Inches(0.8)
    section.right_margin = Inches(0.8)

    document.add_heading("Section 4.4 Grouped Sensitivity Figures: Essential Effects", level=1)
    document.add_paragraph(
        "This addendum condenses the Section 4.4 v5 figure inventory into grouped effect figures. "
        "The local slider campaigns are diagnostic rather than full formal significance tests, so the word "
        "\"important\" is used here for substantive and visible movement in the matched median outcomes. "
        "Across all local slider levels, the median tipping year remains 2045; the main interpretation is "
        "therefore about pathway pressure, not a shift in transition timing."
    )

    document.add_heading("Recommended Visual Reduction", level=2)
    document.add_paragraph(
        "Use the effect map first, then retain the carbon-price, renewable-gradient, and targeted-interaction "
        "figures. The individual slider figures from v5 can be moved to an appendix or retained as audit material "
        "because most of their separate panels repeat a no-change result."
    )

    document.add_picture(str(fig_paths["effect_map"]), width=Inches(6.7))
    _add_caption(
        document,
        "Figure 4.4-C. Grouped local sensitivity effect map. Cell labels show the maximum absolute median delta "
        "from each factor baseline, while shading is normalised within each outcome column. Auction share carries "
        "the dominant local signal, allowance cap share is a secondary carbon-price and BSR signal, and tipping "
        "year is unchanged across all tested sliders.",
    )
    _add_source_note(
        document,
        "Source: Section 4.4 local sensitivity campaign files listed in the Source Files section; five matched "
        "seeds per slider level.",
    )

    document.add_picture(str(fig_paths["carbon_price"]), width=Inches(6.7))
    _add_caption(
        document,
        "Figure 4.4-D. Grouped local slider effects on median mean carbon price. Zero auctioning produces the "
        "largest carbon-price movement relative to the auction-share baseline; a tighter allowance cap share is "
        "visible but much smaller. Benchmark tightening, phi, m_min, and rho do not produce thesis-scale carbon "
        "price movement in this central local design.",
    )
    _add_source_note(
        document,
        "Note: Panel A places each slider on its own low-to-high normalised range. Panel B ranks the largest "
        "absolute median delta observed for each slider.",
    )

    document.add_picture(str(fig_paths["re_gradient"]), width=Inches(6.7))
    _add_caption(
        document,
        "Figure 4.4-E. Grouped local slider effects on the five-year pre-tipping renewable-share gradient. The "
        "renewable-gradient response is concentrated at the zero-auction endpoint; allowance cap share is small, "
        "and benchmark tightening, phi, rho, and m_min are effectively flat. These inactive settings can be "
        "grouped in one sentence in the thesis narrative.",
    )
    _add_source_note(
        document,
        "Note: The unchanged median tipping year means this figure should be read as a pathway-shape diagnostic, "
        "not evidence that local slider changes accelerate the detected tipping date.",
    )

    document.add_picture(str(fig_paths["interaction"]), width=Inches(6.7))
    _add_caption(
        document,
        "Figure 4.4-F. Targeted factorial interaction contrasts for benchmark tightening x PSAM phi and PSAM phi "
        "x PSAM rho. The plotted statistic is the median HH - LH - HL + LL contrast, scaled by the largest local "
        "main-effect movement for the same outcome; text labels show the raw median contrast. Tipping-year and "
        "renewable-gradient contrasts are zero, benchmark x phi shows only trace pathway non-additivity, and phi "
        "x rho is zero across the tracked headline outcomes.",
    )
    _add_source_note(
        document,
        "Source: Targeted interaction campaign files listed in the Source Files section; five matched seeds per "
        "factorial cell.",
    )

    document.add_heading("Thesis-Ready Interpretation", level=2)
    document.add_paragraph(
        "The grouped sensitivity results indicate that the local policy design is robust in transition timing but "
        "not entirely inert in market-pressure pathways. The median tipping year stays fixed at 2045 for every "
        "tested setting, so none of the single-slider perturbations should be presented as a timing accelerator. "
        "The visible effects instead sit in carbon-market pressure and renewable-growth diagnostics. Auction share "
        "is the dominant local signal: removing auctioning raises the median mean carbon price by about 1.75 USD/tCO2 "
        "and also gives the largest change in the pre-tipping renewable-share gradient. Allowance cap share is a "
        "secondary scarcity lever, raising the median mean carbon price by about 0.068 USD/tCO2 at the tightest "
        "tested cap. Benchmark tightening, PSAM phi, PSAM rho, and PSAM m_min are substantively flat for the headline "
        "outcomes in this central local design. The targeted interactions can therefore be summarized rather than "
        "plotted separately: benchmark tightening x phi is near zero, and phi x rho is exactly zero across the tracked "
        "headline outcomes."
    )
    document.add_paragraph(
        "The factorial interaction tests strengthen this interpretation. The benchmark tightening x PSAM phi design "
        "does not shift the median tipping year or the renewable-gradient diagnostic, and its pathway contrasts are "
        "very small: median mean-carbon-price interaction is -0.00065 USD/tCO2, BSR interaction is -0.00023, effective "
        "compliance-burden interaction is -0.0052 USD/MWh, and final-monitor interaction is +0.00061. The PSAM phi x "
        "rho design is fully flat for the selected headline outcomes. Section 4.4 should therefore describe these "
        "factorial runs as evidence against a local synergy effect, not as missing evidence of an amplifying policy "
        "interaction."
    )

    document.add_heading("Compact Evidence Table", level=2)
    table_rows = ranking[
        ranking["outcome"].isin(["mean_carbon_price_usd_tco2_policy", "re_gradient_pre_tipping_5y", "tipping_year"])
    ].copy()
    table_rows = table_rows.sort_values(["outcome", "max_abs_delta"], ascending=[True, False])
    table = document.add_table(rows=1, cols=5)
    table.style = "Table Grid"
    headers = ["Outcome", "Factor", "Max abs delta", "Level", "Narrative use"]
    for cell, header in zip(table.rows[0].cells, headers):
        cell.text = header
    for row in table_rows.itertuples(index=False):
        cells = table.add_row().cells
        cells[0].text = str(row.outcome_label)
        cells[1].text = str(row.factor_label)
        cells[2].text = f"{_format_delta(float(row.max_abs_delta), str(row.outcome))} {row.unit}"
        cells[3].text = _format_level(float(row.level_at_max_abs_effect))
        max_abs = float(row.max_abs_delta)
        if str(row.outcome) == "tipping_year":
            use = "Group as no timing effect"
        elif str(row.factor) == "auction_share":
            use = "Keep in main text"
        elif str(row.factor) == "bau_issuance_ceiling_share" and str(row.outcome) == "mean_carbon_price_usd_tco2_policy":
            use = "Mention as secondary"
        elif max_abs == 0 or max_abs < 0.001:
            use = "Group as negligible"
        else:
            use = "Mention briefly if space allows"
        cells[4].text = use

    document.add_heading("Source Files", level=2)
    for path in [
        campaign_paths.benchmark_sensitivity_dir / "sensitivity_effect_vs_base.csv",
        campaign_paths.psam_sensitivity_dir / "sensitivity_effect_vs_base.csv",
        campaign_paths.benchmark_phi_dir / "interaction_contrast_summary.csv",
        campaign_paths.phi_rho_dir / "interaction_contrast_summary.csv",
    ]:
        document.add_paragraph(_display_path(path), style=None)

    document.save(docx_path)


def main() -> None:
    args = _parse_args()
    campaign_paths = _resolve_campaign_paths(args)
    output_paths = _resolve_output_paths(args)

    output_paths.out_dir.mkdir(parents=True, exist_ok=True)
    output_paths.fig_dir.mkdir(parents=True, exist_ok=True)
    output_paths.docx_path.parent.mkdir(parents=True, exist_ok=True)
    output_paths.ranking_csv.parent.mkdir(parents=True, exist_ok=True)
    output_paths.summary_csv.parent.mkdir(parents=True, exist_ok=True)

    effects = load_effects(campaign_paths)
    ranking = build_rankings(effects)
    interactions = load_interactions(campaign_paths)
    thesis_summary = build_thesis_summary(ranking, interactions)

    effect_map = output_paths.fig_dir / "fig_4_4_grouped_effect_map.png"
    carbon_price = output_paths.fig_dir / "fig_4_4_grouped_carbon_price_response.png"
    re_gradient = output_paths.fig_dir / "fig_4_4_grouped_re_gradient_response.png"
    interaction = output_paths.fig_dir / "fig_4_4_grouped_interaction_contrasts.png"

    plot_effect_map(ranking, effect_map)
    plot_grouped_outcome(effects, ranking, "mean_carbon_price_usd_tco2_policy", carbon_price)
    plot_grouped_outcome(effects, ranking, "re_gradient_pre_tipping_5y", re_gradient)
    plot_interaction_contrasts(effects, interactions, interaction)

    ranking.to_csv(output_paths.ranking_csv, index=False)
    thesis_summary.to_csv(output_paths.summary_csv, index=False)
    build_docx(
        {
            "effect_map": effect_map,
            "carbon_price": carbon_price,
            "re_gradient": re_gradient,
            "interaction": interaction,
        },
        ranking,
        thesis_summary,
        campaign_paths,
        output_paths.docx_path,
    )

    print(f"Wrote {_display_path(output_paths.docx_path)}")
    print(f"Wrote {_display_path(output_paths.ranking_csv)}")
    print(f"Wrote {_display_path(output_paths.summary_csv)}")
    print(f"Wrote figures under {_display_path(output_paths.fig_dir)}")


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as exc:
        raise SystemExit(f"ERROR: {exc}") from exc
