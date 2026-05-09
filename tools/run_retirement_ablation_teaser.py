"""Run a compact retirement-engine ablation teaser campaign.

This script intentionally shells out through the public CLI
(`python -m carbontipping_abm.run`) so the generated folders mirror normal
dashboard/CLI outputs. It then compiles yearly mechanism variables and writes
small thesis-ready diagnostic figures.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


YEARS = list(range(2010, 2061))


@dataclass(frozen=True)
class Condition:
    condition_id: str
    label: str
    lifetime_retirement: bool
    profitability_retirement_proxy_off: bool


CONDITIONS = [
    Condition(
        "retirement_engine_on",
        "Retirement engine ON",
        lifetime_retirement=True,
        profitability_retirement_proxy_off=False,
    ),
    Condition(
        "retirement_engine_off",
        "Retirement engine OFF",
        lifetime_retirement=False,
        profitability_retirement_proxy_off=True,
    ),
]


def _first_sustained_year(years: list[int], values: list[float], threshold: float = 0.5, consecutive: int = 3) -> int | None:
    for idx in range(0, len(values) - consecutive + 1):
        window = values[idx : idx + consecutive]
        if all(np.isfinite(v) and v >= threshold for v in window):
            return int(years[idx])
    return None


def _read_csv_or_empty(path: Path) -> pd.DataFrame:
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


def _resolve_output_dir(output_dir: Path) -> Path | None:
    """Return the folder containing exported yearly files.

    Dashboard runs write ``dashboard_summary_yearly.csv``. CLI exports write the
    model-native ``cek-CompactSummary.csv`` instead, so the ablation extractor
    accepts either form and avoids rerunning completed CLI jobs.
    """

    candidates = [
        output_dir / "dashboard_summary_yearly.csv",
        output_dir / "cek-CompactSummary.csv",
        output_dir / "cek-NationalResults.csv",
    ]
    for path in candidates:
        if path.exists():
            return path.parent
    for pattern in ["dashboard_summary_yearly.csv", "cek-CompactSummary.csv", "cek-NationalResults.csv"]:
        matches = sorted(output_dir.rglob(pattern)) if output_dir.exists() else []
        if matches:
            return matches[0].parent
    return None


def _has_yearly_export(output_dir: Path) -> bool:
    return _resolve_output_dir(output_dir) is not None


def _yearly_from_compact(compact: pd.DataFrame) -> pd.DataFrame:
    """Normalize model-native compact rows to the dashboard-style names."""

    if compact.empty or "year" not in compact.columns:
        return pd.DataFrame()
    df = pd.DataFrame()
    df["year"] = pd.to_numeric(compact["year"], errors="coerce").astype("Int64")
    column_map = {
        "renewable_share_of_generation": "scenario_re_share",
        "carbon_price_usd_tco2": "scenario_carbon_price",
        "ops_emission_intensity_tco2_mwh": "scenario_emission_intensity_tco2_mwh",
        "bsr_demand_to_supply": "scenario_bsr_demand_to_supply",
        "average_cost_usd_mwh": "average_cost_usd_mwh",
        "ops_emission_kg": "ops_emission_kg",
        "total_production_gwh": "total_production_gwh",
        "policy_retired_capacity_mw": "policy_retired_capacity_mw",
        "policy_retired_count": "policy_retired_count",
        "replacement_backlog_mwh": "replacement_backlog_mwh",
        "unfulfilled_share": "unfulfilled_share",
        "new_build_count": "new_build_count",
    }
    for source, target in column_map.items():
        if source in compact.columns:
            df[target] = pd.to_numeric(compact[source], errors="coerce")
    if "scenario_re_share" in df.columns:
        df["scenario_fossil_share"] = 1.0 - pd.to_numeric(df["scenario_re_share"], errors="coerce")
    if "ops_emission_kg" in df.columns:
        df["scenario_emissions_mtco2"] = pd.to_numeric(df["ops_emission_kg"], errors="coerce") / 1.0e9
    if "scenario_emission_intensity_tco2_mwh" not in df.columns and {"ops_emission_kg", "total_production_gwh"}.issubset(df.columns):
        production_mwh = pd.to_numeric(df["total_production_gwh"], errors="coerce") * 1000.0
        df["scenario_emission_intensity_tco2_mwh"] = (
            pd.to_numeric(df["ops_emission_kg"], errors="coerce") / 1000.0 / production_mwh.replace(0.0, np.nan)
        )
    df = df.dropna(subset=["year"]).copy()
    df["year"] = df["year"].astype(int)
    return df


def _build_command(
    *,
    output_dir: Path,
    seed: int,
    condition: Condition,
    python_exe: str,
) -> list[str]:
    cmd = [
        python_exe,
        "-m",
        "carbontipping_abm.run",
        "--run-full-horizon",
        "--export-results",
        "--output-dir",
        str(output_dir),
        "--output-currency",
        "USD",
        "--rng-seed",
        str(seed),
        "--market-rng-seed",
        str(seed + 10000),
        "--enable-carbon-market",
        "--benchmark-tightening-rate",
        "0.02",
        "--auction-share",
        "0.10",
        "--reserve-absorb-share",
        "0.06",
        "--psam-intake-rate-phi",
        "0.30",
        "--psam-min-adjustment-share-rho",
        "0.021",
        "--psam-min-adjustment-mtco2",
        "7.0",
        "--bau-issuance-ceiling-share",
        "1.00",
        "--steady-rise-package-enabled",
        "--enable-carbon-credit-compliance",
        "--no-enable-hysteresis-ets-pause",
        "--enforce-renewable-merit-priority",
        "--enforce-endogenous-build-construction-delay",
        "--demand-growth-multiplier",
        "1.0",
        "--fuel-price-multiplier",
        "1.0",
        "--renewable-return-multiplier",
        "1.0",
        "--technology-learning-multiplier",
        "1.0",
    ]
    if condition.lifetime_retirement:
        cmd.append("--enforce-operating-lifetime-retirement")
    else:
        cmd.append("--no-enforce-operating-lifetime-retirement")
    if condition.profitability_retirement_proxy_off:
        # There is no public CLI boolean for profitability retirement; using a
        # threshold longer than the model horizon makes the channel inactive.
        cmd.extend(["--retirement-negative-margin-years", "999"])
    else:
        cmd.extend(["--retirement-negative-margin-years", "5"])
    cmd.extend(["--retirement-min-age-mode", "lifetime", "--retirement-min-age-years", "15"])
    return cmd


def _run_one(cmd: list[str], cwd: Path, log_path: Path) -> tuple[int, str]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    log_path.write_text(proc.stdout, encoding="utf-8")
    return proc.returncode, proc.stdout[-2000:]


def _extract_run(output_dir: Path, *, condition: Condition, seed: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    resolved_dir = _resolve_output_dir(output_dir)
    if resolved_dir is None:
        return pd.DataFrame(), {
            "condition": condition.condition_id,
            "condition_label": condition.label,
            "seed": seed,
            "status": "missing_yearly_output",
            "output_dir": str(output_dir),
        }

    yearly = _read_csv_or_empty(resolved_dir / "dashboard_summary_yearly.csv")
    compact = _read_csv_or_empty(resolved_dir / "cek-CompactSummary.csv")
    transition = _read_csv_or_empty(resolved_dir / "cek-TransitionSignalChain.csv")
    retirement = _read_csv_or_empty(resolved_dir / "cek-RetirementCases.csv")

    if yearly.empty:
        yearly = _yearly_from_compact(compact)
    if yearly.empty:
        return pd.DataFrame(), {
            "condition": condition.condition_id,
            "condition_label": condition.label,
            "seed": seed,
            "status": "missing_yearly_output",
            "output_dir": str(resolved_dir),
        }

    df = yearly.copy()
    df["condition"] = condition.condition_id
    df["condition_label"] = condition.label
    df["seed"] = seed
    df["output_dir"] = str(resolved_dir)

    if not compact.empty:
        compact_cols = [
            "year",
            "average_cost_usd_mwh",
            "unfulfilled_share",
            "new_build_count",
            "policy_retired_capacity_mw",
            "policy_retired_count",
            "replacement_backlog_mwh",
        ]
        have = [c for c in compact_cols if c in compact.columns]
        if "year" in have:
            df = df.merge(compact[have], on="year", how="left")

    if not transition.empty:
        trans_cols = [
            "year",
            "policy_retired_capacity_mw",
            "policy_retired_count",
            "replacement_backlog_mwh",
            "transition_fund_balance_usd",
            "generator_unrecovered_carbon_loss_midr",
        ]
        have = [c for c in trans_cols if c in transition.columns]
        if "year" in have:
            suffix_cols = [c for c in have if c != "year" and c in df.columns]
            rename = {c: f"{c}_transition" for c in suffix_cols}
            df = df.merge(transition[have].rename(columns=rename), on="year", how="left")

    years = df["year"].astype(int).tolist()
    re_share = pd.to_numeric(df["scenario_re_share"], errors="coerce").tolist()
    tip = _first_sustained_year(years, re_share)
    retired_capacity = 0.0
    retired_count = 0
    if "policy_retired_capacity_mw" in df.columns:
        retired_capacity = float(pd.to_numeric(df["policy_retired_capacity_mw"], errors="coerce").fillna(0).sum())
    elif "policy_retired_capacity_mw_transition" in df.columns:
        retired_capacity = float(pd.to_numeric(df["policy_retired_capacity_mw_transition"], errors="coerce").fillna(0).sum())
    if "policy_retired_count" in df.columns:
        retired_count = int(pd.to_numeric(df["policy_retired_count"], errors="coerce").fillna(0).sum())
    elif "policy_retired_count_transition" in df.columns:
        retired_count = int(pd.to_numeric(df["policy_retired_count_transition"], errors="coerce").fillna(0).sum())

    summary = {
        "condition": condition.condition_id,
        "condition_label": condition.label,
        "seed": seed,
        "status": "ok",
        "tipping_year": tip,
        "latest_re_share": float(pd.to_numeric(df["scenario_re_share"], errors="coerce").iloc[-1]),
        "mean_carbon_price": float(pd.to_numeric(df["scenario_carbon_price"], errors="coerce").mean()),
        "max_carbon_price": float(pd.to_numeric(df["scenario_carbon_price"], errors="coerce").max()),
        "mean_emission_intensity": float(pd.to_numeric(df["scenario_emission_intensity_tco2_mwh"], errors="coerce").mean()),
        "mean_bsr": float(pd.to_numeric(df["scenario_bsr_demand_to_supply"], errors="coerce").mean()),
        "total_policy_retired_capacity_mw": retired_capacity,
        "total_policy_retired_count": retired_count,
        "retirement_case_rows": int(len(retirement)),
        "output_dir": str(resolved_dir),
    }
    return df, summary


def _summary_band(df: pd.DataFrame, column: str) -> pd.DataFrame:
    values = df.copy()
    values[column] = pd.to_numeric(values[column], errors="coerce")
    return (
        values.groupby(["condition", "condition_label", "year"], as_index=False)[column]
        .agg(
            median="median",
            q1=lambda s: s.quantile(0.25),
            q3=lambda s: s.quantile(0.75),
        )
    )


def _plot_band(ax: plt.Axes, summary: pd.DataFrame, column_label: str, *, ylabel: str, colors: dict[str, str]) -> None:
    for condition, group in summary.groupby("condition", sort=False):
        label = str(group["condition_label"].iloc[0])
        x = group["year"].to_numpy(dtype=float)
        y = group["median"].to_numpy(dtype=float)
        q1 = group["q1"].to_numpy(dtype=float)
        q3 = group["q3"].to_numpy(dtype=float)
        color = colors.get(str(condition), "#333333")
        linestyle = "-" if condition == "retirement_engine_on" else "--"
        marker = "o" if condition == "retirement_engine_on" else "s"
        ax.plot(x, y, label=label, color=color, linestyle=linestyle, marker=marker, markevery=5, linewidth=1.4)
        ax.fill_between(x, q1, q3, color=color, alpha=0.14)
    ax.set_title(column_label)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.22)


def _write_figures(annual: pd.DataFrame, out_dir: Path) -> list[str]:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    colors = {
        "retirement_engine_on": "#1565C0",
        "retirement_engine_off": "#C62828",
    }
    figures: list[str] = []

    fig, ax = plt.subplots(figsize=(9.0, 5.0))
    _plot_band(
        ax,
        _summary_band(annual, "scenario_re_share"),
        "Renewable generation share",
        ylabel="Share of generation",
        colors=colors,
    )
    ax.axhline(0.5, color="#555555", linestyle=":", linewidth=1.0, label="50% tipping threshold")
    ax.set_xlabel("Year")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    name = "fig_retirement_ablation_re_share_band.png"
    fig.savefig(fig_dir / name, dpi=220)
    plt.close(fig)
    figures.append(name)

    metrics = [
        ("scenario_carbon_price", "Carbon price", "USD/tCO2"),
        ("scenario_emission_intensity_tco2_mwh", "Emission intensity", "tCO2/MWh"),
        ("scenario_bsr_demand_to_supply", "BSR", "Demand/supply"),
        ("average_cost_usd_mwh", "Generation cost", "USD/MWh"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.2))
    for ax, (col, title, ylabel) in zip(np.asarray(axes).reshape(-1), metrics):
        if col in annual.columns:
            _plot_band(ax, _summary_band(annual, col), title, ylabel=ylabel, colors=colors)
        else:
            ax.axis("off")
    axes[1, 0].set_xlabel("Year")
    axes[1, 1].set_xlabel("Year")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=8)
    fig.suptitle("Retirement ablation mechanism variables", fontsize=13)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    name = "fig_retirement_ablation_mechanism_bands.png"
    fig.savefig(fig_dir / name, dpi=220)
    plt.close(fig)
    figures.append(name)

    retire_col = None
    for col in ["policy_retired_capacity_mw", "policy_retired_capacity_mw_transition"]:
        if col in annual.columns:
            retire_col = col
            break
    if retire_col is not None:
        retire_summary = _summary_band(annual, retire_col)
        fig, ax = plt.subplots(figsize=(9.0, 5.0))
        _plot_band(ax, retire_summary, "Policy/profitability retired capacity", ylabel="MW/year", colors=colors)
        ax.set_xlabel("Year")
        ax.legend(loc="best", fontsize=8)
        fig.tight_layout()
        name = "fig_retirement_ablation_retired_capacity_band.png"
        fig.savefig(fig_dir / name, dpi=220)
        plt.close(fig)
        figures.append(name)

    return figures


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--campaign-id", default=f"retirement_ablation_teaser_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    parser.add_argument("--campaign-root", default="output/tipping-study/campaigns")
    parser.add_argument("--seeds", default="901,902,903,904,905")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--skip-existing", action="store_true", default=True)
    args = parser.parse_args()

    cwd = Path.cwd()
    root = Path(args.campaign_root) / args.campaign_id
    series_root = root / "series"
    analysis_root = root / "retirement_ablation"
    log_root = root / "logs"
    for p in [series_root, analysis_root, log_root]:
        p.mkdir(parents=True, exist_ok=True)

    seeds = [int(x.strip()) for x in str(args.seeds).split(",") if x.strip()]
    commands = []
    for condition in CONDITIONS:
        for seed in seeds:
            out_dir = series_root / f"{condition.condition_id}_s{seed:03d}"
            log_path = log_root / f"{condition.condition_id}_s{seed:03d}.log"
            done = _has_yearly_export(out_dir)
            if args.skip_existing and done:
                continue
            commands.append((condition.condition_id, seed, _build_command(output_dir=out_dir, seed=seed, condition=condition, python_exe=sys.executable), log_path))

    results = []
    if commands:
        with ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as pool:
            futs = {pool.submit(_run_one, cmd, cwd, log): (condition_id, seed, log) for condition_id, seed, cmd, log in commands}
            for fut in as_completed(futs):
                condition_id, seed, log = futs[fut]
                code, tail = fut.result()
                results.append({"condition": condition_id, "seed": seed, "returncode": code, "log": str(log), "tail": tail})
                print(f"[{condition_id} s{seed}] returncode={code}", flush=True)
                if code != 0:
                    print(tail, flush=True)
    else:
        print("[INFO] All requested run outputs already exist; skipping simulation.", flush=True)

    annual_frames: list[pd.DataFrame] = []
    run_summaries: list[dict[str, Any]] = []
    for condition in CONDITIONS:
        for seed in seeds:
            out_dir = series_root / f"{condition.condition_id}_s{seed:03d}"
            annual, summary = _extract_run(out_dir, condition=condition, seed=seed)
            if not annual.empty:
                annual_frames.append(annual)
            run_summaries.append(summary)

    annual_all = pd.concat(annual_frames, ignore_index=True) if annual_frames else pd.DataFrame()
    run_summary = pd.DataFrame(run_summaries)
    annual_all.to_csv(analysis_root / "retirement_ablation_annual_runs.csv", index=False)
    run_summary.to_csv(analysis_root / "retirement_ablation_run_summary.csv", index=False)
    if not annual_all.empty:
        summary_rows = []
        for col in [
            "scenario_re_share",
            "scenario_fossil_share",
            "scenario_carbon_price",
            "scenario_emissions_mtco2",
            "scenario_emission_intensity_tco2_mwh",
            "scenario_bsr_demand_to_supply",
            "average_cost_usd_mwh",
            "policy_retired_capacity_mw",
            "policy_retired_capacity_mw_transition",
        ]:
            if col in annual_all.columns:
                tmp = _summary_band(annual_all, col).rename(
                    columns={"median": f"{col}_median", "q1": f"{col}_q1", "q3": f"{col}_q3"}
                )
                summary_rows.append(tmp)
        if summary_rows:
            annual_summary = summary_rows[0]
            for tmp in summary_rows[1:]:
                annual_summary = annual_summary.merge(tmp, on=["condition", "condition_label", "year"], how="outer")
            annual_summary.to_csv(analysis_root / "retirement_ablation_annual_summary.csv", index=False)
        figures = _write_figures(annual_all, analysis_root)
    else:
        figures = []

    manifest = {
        "campaign_id": args.campaign_id,
        "mode": "retirement_ablation_teaser",
        "created": datetime.now().isoformat(timespec="seconds"),
        "seeds": seeds,
        "policy_case": "strong_benchmark_psam",
        "fixed_policy_parameters": {
            "benchmark_tightening_rate": 0.02,
            "auction_share": 0.10,
            "reserve_absorb_share": 0.06,
            "psam_intake_rate_phi": 0.30,
            "psam_min_adjustment_share_rho": 0.021,
            "psam_min_adjustment_mtco2": 7.0,
            "bau_issuance_ceiling_share": 1.00,
            "steady_rise_package_enabled": True,
            "carbon_credit_compliance_enabled": True,
            "hysteresis_ets_pause_enabled": False,
        },
        "conditions": [condition.__dict__ for condition in CONDITIONS],
        "profitability_retirement_off_method": "retirement_negative_margin_years=999 (longer than model horizon)",
        "figures": figures,
        "outputs": {
            "annual_runs": str(analysis_root / "retirement_ablation_annual_runs.csv"),
            "annual_summary": str(analysis_root / "retirement_ablation_annual_summary.csv"),
            "run_summary": str(analysis_root / "retirement_ablation_run_summary.csv"),
            "analysis_root": str(analysis_root),
            "series_root": str(series_root),
        },
        "subprocess_results": results,
    }
    (analysis_root / "retirement_ablation_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    readme = analysis_root / "README_retirement_ablation_teaser.md"
    readme.write_text(
        "# Retirement Ablation Teaser Campaign\n\n"
        "Two matched central-uncertainty conditions compare the current retirement engine "
        "against a retirement-off counterfactual for the strong benchmark + PSAM policy package.\n\n"
        "- Retirement engine ON: operating-lifetime retirement ON and profitability retirement threshold = 5 negative-margin years.\n"
        "- Retirement engine OFF: operating-lifetime retirement OFF and profitability retirement effectively disabled using 999 negative-margin years.\n\n"
        "This is a compact future-research teaser, not a replacement for the 600-run tipping study.\n",
        encoding="utf-8",
    )
    print(f"[DONE] {analysis_root}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
