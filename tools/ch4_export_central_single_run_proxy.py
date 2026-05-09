"""Export central single-run proxy chart/table for Chapter 4.2 support.

This utility is no-rerun. It pulls one matched central-uncertainty row
(`demand=fuel=renewable=learning=1.0`) per policy case from existing
tipping-study summaries and writes:

- a compact policy comparison figure (terminal RE share + switching response)
- a table with exact selected seed/sample and scenario toggles

It is meant to support thesis narrative when yearly dashboard trajectories for
the exact selected runs were not persisted (e.g., right-panel-only studies).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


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

CASE_COLORS = {
    "no_psam_weak_benchmark": "#607D8B",
    "strong_benchmark_only": "#1E88E5",
    "psam_only": "#8E24AA",
    "strong_benchmark_psam": "#2E7D32",
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export central single-run proxy for Chapter 4.2.")
    parser.add_argument("--source-root", type=Path, default=Path("output/tipping-study"))
    parser.add_argument(
        "--pack-dir",
        type=Path,
        default=Path("output/chapter4/ch4_pack_20260405_143841"),
        help="Target Chapter 4 pack folder (contains figures/ and tables/).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional explicit matched seed. If omitted, auto-pick min common central seed.",
    )
    return parser.parse_args()


def _read_case_summary(source_root: Path, case_name: str) -> pd.DataFrame:
    folder = CASE_FOLDERS[case_name]
    path = source_root / folder / "tipping_run_summary.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing summary for {case_name}: {path}")
    return pd.read_csv(path)


def _read_case_params(source_root: Path, case_name: str) -> pd.Series:
    folder = CASE_FOLDERS[case_name]
    path = source_root / folder / "tipping_parameter_documentation_wide.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing parameter-doc for {case_name}: {path}")
    doc_df = pd.read_csv(path)
    if doc_df.empty:
        raise ValueError(f"Parameter-doc is empty for {case_name}: {path}")
    return doc_df.iloc[0]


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


def _common_central_seed(case_dfs: dict[str, pd.DataFrame]) -> int:
    central_seed_sets: list[set[int]] = []
    for case_name in CASE_ORDER:
        df = case_dfs[case_name]
        central = df[_central_mask(df)].copy()
        if central.empty:
            raise ValueError(f"No central uncertainty rows for case '{case_name}'.")
        seeds = {int(v) for v in pd.to_numeric(central["seed"], errors="coerce").dropna().astype(int).tolist()}
        central_seed_sets.append(seeds)
    common = set.intersection(*central_seed_sets)
    if not common:
        raise ValueError("No common seed found across all four policy cases at central uncertainty.")
    return min(common)


def _extract_toggle(params: pd.Series, key: str) -> Any:
    return params.get(f"model_config__{key}", np.nan)


def _build_rows(
    source_root: Path,
    case_dfs: dict[str, pd.DataFrame],
    seed: int,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for case_name in CASE_ORDER:
        df = case_dfs[case_name]
        central = df[_central_mask(df)].copy()
        row = central[pd.to_numeric(central["seed"], errors="coerce").fillna(-1).astype(int) == seed]
        if row.empty:
            raise ValueError(f"Seed {seed} not found for case '{case_name}' under central uncertainty.")
        rec = row.iloc[0]
        params = _read_case_params(source_root, case_name)
        rows.append(
            {
                "policy_case": case_name,
                "policy_label": CASE_LABELS.get(case_name, case_name),
                "series_folder": CASE_FOLDERS[case_name],
                "sample_id": int(rec.get("sample_id", 0)),
                "seed": int(rec.get("seed", seed)),
                "demand_growth_level": float(rec.get("demand_growth_level", np.nan)),
                "fuel_price_level": float(rec.get("fuel_price_level", np.nan)),
                "renewable_return_level": float(rec.get("renewable_return_level", np.nan)),
                "learning_multiplier": float(rec.get("learning_multiplier", np.nan)),
                "learning_level_label": str(rec.get("learning_level_label", "")),
                "enable_carbon_market": _extract_toggle(params, "enable_carbon_market"),
                "benchmark_tightening_rate": _extract_toggle(params, "benchmark_tightening_rate"),
                "auction_share": _extract_toggle(params, "auction_share"),
                "reserve_absorb_share": _extract_toggle(params, "reserve_absorb_share"),
                "psam_intake_rate_phi": _extract_toggle(params, "psam_intake_rate_phi"),
                "psam_min_adjustment_share_rho": _extract_toggle(params, "psam_min_adjustment_share_rho"),
                "psam_min_adjustment_mtco2": _extract_toggle(params, "psam_min_adjustment_mtco2"),
                "bau_issuance_ceiling_share": _extract_toggle(params, "bau_issuance_ceiling_share"),
                "enable_hysteresis_ets_pause": _extract_toggle(params, "enable_hysteresis_ets_pause"),
                "steady_rise_package_enabled": _extract_toggle(params, "steady_rise_package_enabled"),
                "tipping_year": int(pd.to_numeric(rec.get("tipping_year", 0), errors="coerce")),
                "latest_renewable_share": float(rec.get("latest_renewable_share", np.nan)),
                "switching_response_re_share_per_year": float(
                    rec.get("switching_response_re_share_per_year", np.nan)
                ),
                "success": float(rec.get("success", np.nan)),
                "success_raw_tipping": float(rec.get("success_raw_tipping", np.nan)),
                "reliability_pass": float(rec.get("reliability_pass", np.nan)),
            }
        )
    out = pd.DataFrame(rows)
    return out.sort_values("policy_case", key=lambda s: s.map({c: i for i, c in enumerate(CASE_ORDER)}))


def _build_figure(df: pd.DataFrame, figure_path: Path) -> None:
    labels = df["policy_case"].map(CASE_LABELS).fillna(df["policy_case"]).tolist()
    x = np.arange(len(df), dtype=float)
    colors = [CASE_COLORS.get(str(c), "#546E7A") for c in df["policy_case"].tolist()]

    re_share_pct = pd.to_numeric(df["latest_renewable_share"], errors="coerce").fillna(0.0).to_numpy(dtype=float) * 100.0
    switching_ppy = (
        pd.to_numeric(df["switching_response_re_share_per_year"], errors="coerce").fillna(0.0).to_numpy(dtype=float) * 100.0
    )
    tipping_year = pd.to_numeric(df["tipping_year"], errors="coerce").fillna(0.0).to_numpy(dtype=float)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.3))

    ax1 = axes[0]
    bars = ax1.bar(x, re_share_pct, color=colors, alpha=0.85, edgecolor="#263238")
    ax1.set_ylabel("Terminal renewable share (%)")
    ax1.set_title("Single-Run Terminal Renewable Share (Central uncertainty)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=20, ha="right")
    ax1.set_ylim(0, max(105.0, float(np.nanmax(re_share_pct) + 3.0)))
    ax1.grid(alpha=0.2, axis="y")
    for b in bars:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.6, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=8)

    ax2 = axes[1]
    bars2 = ax2.bar(x, switching_ppy, color=colors, alpha=0.8, edgecolor="#263238", label="Switching response")
    ax2.set_ylabel("Switching response (pp/year)")
    ax2.set_title("Single-Run Switching Response + Tipping Year")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=20, ha="right")
    ax2.grid(alpha=0.2, axis="y")
    for b in bars2:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01, f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=8)

    ax2r = ax2.twinx()
    ax2r.plot(x, tipping_year, color="#455A64", marker="o", linewidth=1.8, label="Tipping year")
    ax2r.set_ylabel("Tipping year")
    ax2r.set_ylim(2028, max(2062.0, float(np.nanmax(tipping_year) + 2.0)))

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8)

    fig.suptitle(
        "Chapter 4.2 Supplement - Matched Central Single-Run Proxy (All 4 policy combinations)",
        fontsize=13,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = _parse_args()
    source_root = args.source_root
    pack_dir = args.pack_dir
    table_dir = pack_dir / "tables"
    figure_dir = pack_dir / "figures"

    case_dfs = {case: _read_case_summary(source_root, case) for case in CASE_ORDER}
    selected_seed = int(args.seed) if args.seed is not None else _common_central_seed(case_dfs)
    out_df = _build_rows(source_root, case_dfs, selected_seed)

    table_path = table_dir / "tab_4_2_central_single_run_selected.csv"
    out_df.to_csv(table_path, index=False)

    # A compact toggles-only view for quick thesis copy/paste.
    toggle_cols = [
        "policy_case",
        "policy_label",
        "seed",
        "sample_id",
        "demand_growth_level",
        "fuel_price_level",
        "renewable_return_level",
        "learning_multiplier",
        "enable_carbon_market",
        "benchmark_tightening_rate",
        "auction_share",
        "reserve_absorb_share",
        "psam_intake_rate_phi",
        "psam_min_adjustment_share_rho",
        "psam_min_adjustment_mtco2",
        "bau_issuance_ceiling_share",
        "enable_hysteresis_ets_pause",
        "steady_rise_package_enabled",
    ]
    out_df[toggle_cols].to_csv(table_dir / "tab_4_2_central_single_run_toggles.csv", index=False)

    figure_path = figure_dir / "fig_4_2_supplement_central_single_run_bottom_proxy.png"
    _build_figure(out_df, figure_path)

    print(f"[ok] seed={selected_seed}")
    print(f"[ok] figure={figure_path}")
    print(f"[ok] table={table_path}")


if __name__ == "__main__":
    main()

