"""Build benchmark-cap comparison figures by carbon-trade category.

Outputs:
- output/analysis/fig_cap_intensity_by_category_and_tightening.png
- output/analysis/fig_relative_intensity_vs_cap_gap.png
- output/analysis/emission_cap_trajectory_by_category.csv
- output/analysis/relative_intensity_gap_by_category.csv
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from math import ceil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Allow running as a standalone script from repo root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from carbontipping_abm.model import ModelConfig


@dataclass(frozen=True)
class CategoryMeta:
    category: int
    label: str
    start_year: int
    base_cap_tco2_mwh: float
    median_pop_intensity_tco2_mwh: float


def _safe_float(value: object) -> float:
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return 0.0


def _load_cap_table(path: Path) -> pd.DataFrame:
    cap_df = pd.read_csv(path, low_memory=False)
    cap_df["category"] = pd.to_numeric(cap_df.get("Category"), errors="coerce").astype("Int64")
    cap_df["base_cap_tco2_mwh"] = pd.to_numeric(
        cap_df.get("Intensity Cap (tCO2e/MWh)"), errors="coerce"
    )
    cap_df["label"] = cap_df.get("Power Plant Category", "").astype(str).str.strip()
    cap_df = cap_df.dropna(subset=["category", "base_cap_tco2_mwh"])
    cap_df = cap_df[cap_df["base_cap_tco2_mwh"] > 0.0]
    return cap_df[["category", "label", "base_cap_tco2_mwh"]].copy()


def _load_tech_medians(path: Path) -> pd.Series:
    tech_df = pd.read_csv(path, encoding="cp1252", low_memory=False)
    tech_df["category"] = pd.to_numeric(tech_df.get("Carbon Trade Category"), errors="coerce").astype("Int64")
    tech_df["ops_intensity_tco2_mwh"] = pd.to_numeric(
        tech_df.get("O-CO2eq  (kg/MWh)"), errors="coerce"
    ) / 1000.0
    tech_df = tech_df.dropna(subset=["category"])
    med = tech_df.groupby("category")["ops_intensity_tco2_mwh"].median()
    return med


def _load_coal_median_intensity(path: Path, coal_categories: tuple[int, ...] = (1, 2, 3, 4)) -> float:
    tech_df = pd.read_csv(path, encoding="cp1252", low_memory=False)
    tech_df["category"] = pd.to_numeric(tech_df.get("Carbon Trade Category"), errors="coerce").astype("Int64")
    tech_df["ops_intensity_tco2_mwh"] = pd.to_numeric(
        tech_df.get("O-CO2eq  (kg/MWh)"), errors="coerce"
    ) / 1000.0
    mask = tech_df["category"].isin(list(coal_categories))
    vals = tech_df.loc[mask, "ops_intensity_tco2_mwh"].dropna()
    if vals.empty:
        return float("nan")
    return float(vals.median())


def _stringency_multiplier_for_year(roadmap: dict[int, float], year: int) -> float:
    active = 1.0
    for y in sorted(int(k) for k in roadmap.keys()):
        if year >= y:
            active = max(0.0, float(roadmap[y]))
        else:
            break
    return active


def _build_category_meta(data_dir: Path) -> list[CategoryMeta]:
    cfg = ModelConfig(data_dir=data_dir)
    cap_df = _load_cap_table(data_dir / "data cap emission intensity per type.csv")
    med = _load_tech_medians(data_dir / "data technology.csv")

    rows: list[CategoryMeta] = []
    for _, row in cap_df.sort_values("category").iterrows():
        category = int(row["category"])
        rows.append(
            CategoryMeta(
                category=category,
                label=f"C{category} {str(row['label'])}",
                start_year=int(cfg.category_phase_start_year.get(category, cfg.policy_start_year)),
                base_cap_tco2_mwh=float(row["base_cap_tco2_mwh"]),
                median_pop_intensity_tco2_mwh=float(med.get(category, np.nan)),
            )
        )
    return rows


def _trajectory_records(
    categories: list[CategoryMeta],
    years: list[int],
    rates: list[float],
    policy_start_year: int,
    stringency_roadmap: dict[int, float],
) -> pd.DataFrame:
    recs: list[dict[str, object]] = []
    for rate in rates:
        for m in categories:
            for year in years:
                in_phase = year >= m.start_year
                if not in_phase:
                    cap_val = np.nan
                    ratio = np.nan
                    gap = np.nan
                else:
                    years_since_policy = max(0, year - policy_start_year)
                    tighten = (1.0 - rate) ** years_since_policy
                    stringency = _stringency_multiplier_for_year(stringency_roadmap, year)
                    cap_val = max(0.0, m.base_cap_tco2_mwh * tighten * stringency)
                    med_val = m.median_pop_intensity_tco2_mwh
                    ratio = med_val / cap_val if cap_val > 0.0 and np.isfinite(med_val) else np.nan
                    gap = med_val - cap_val if np.isfinite(med_val) else np.nan
                recs.append(
                    {
                        "tightening_rate": rate,
                        "year": year,
                        "category": m.category,
                        "category_label": m.label,
                        "category_start_year": m.start_year,
                        "base_cap_tco2_mwh": m.base_cap_tco2_mwh,
                        "median_pop_intensity_tco2_mwh": m.median_pop_intensity_tco2_mwh,
                        "cap_intensity_tco2_mwh": cap_val,
                        "relative_intensity_ratio_median_over_cap": ratio,
                        "intensity_gap_median_minus_cap_tco2_mwh": gap,
                    }
                )
    return pd.DataFrame.from_records(recs)


def _plot_cap_panels(
    df: pd.DataFrame,
    categories: list[CategoryMeta],
    rates: list[float],
    out_path: Path,
    phase_markers: list[int],
    *,
    context_rate: float,
    coal_median_intensity_tco2_mwh: float,
) -> None:
    n = len(rates)
    ncols = 2
    nrows = ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 4.2 * nrows), sharex=True, sharey=True)
    if not isinstance(axes, np.ndarray):
        axes = np.array([axes])
    axes = axes.flatten()

    cmap = plt.get_cmap("tab10")
    color_by_cat = {m.category: cmap(i % 10) for i, m in enumerate(categories)}

    for idx, rate in enumerate(rates):
        ax = axes[idx]
        sub = df[df["tightening_rate"] == rate]
        for m in categories:
            s = sub[sub["category"] == m.category].sort_values("year")
            ax.plot(
                s["year"],
                s["cap_intensity_tco2_mwh"],
                lw=2.0,
                color=color_by_cat[m.category],
                label=f"C{m.category} (start {m.start_year})",
            )
            first = s[s["year"] == m.start_year]
            if len(first) > 0 and np.isfinite(float(first["cap_intensity_tco2_mwh"].iloc[0])):
                ax.scatter(
                    [m.start_year],
                    [float(first["cap_intensity_tco2_mwh"].iloc[0])],
                    color=color_by_cat[m.category],
                    marker="o",
                    s=18,
                    zorder=3,
                )
        for y in phase_markers:
            ax.axvline(y, color="gray", alpha=0.25, ls="--", lw=1.0)
        ax.set_title(f"Tightening rate = {rate * 100:.1f}%/year", fontsize=11, weight="bold")
        ax.grid(alpha=0.25)
        ax.set_xlabel("Year")
        ax.set_ylabel("Cap intensity (tCO2/MWh)")

    # Optional 6th panel: merge tightening=5% scenario with coal median intensity area.
    next_axis_idx = n
    if next_axis_idx < len(axes):
        ax_ctx = axes[next_axis_idx]
        ctx_rate = float(context_rate)
        if not np.any(np.isclose(df["tightening_rate"], ctx_rate)):
            ctx_rate = float(max(rates))
        sub_ctx = df[np.isclose(df["tightening_rate"], ctx_rate)].copy()
        sub_ctx = sub_ctx.sort_values(["category", "year"])
        years = sorted(sub_ctx["year"].dropna().astype(int).unique().tolist())

        if years:
            # Area band for median coal intensity (population median).
            if np.isfinite(coal_median_intensity_tco2_mwh):
                ax_ctx.fill_between(
                    years,
                    [0.0] * len(years),
                    [coal_median_intensity_tco2_mwh] * len(years),
                    color="#7f7f7f",
                    alpha=0.20,
                    label="Median coal intensity area",
                )
                ax_ctx.plot(
                    years,
                    [coal_median_intensity_tco2_mwh] * len(years),
                    color="#4d4d4d",
                    lw=1.8,
                    ls="--",
                    label=f"Median coal intensity ({coal_median_intensity_tco2_mwh:.3f})",
                )

            # Plot all categories in light style, highlight coal categories (1..4).
            for m in categories:
                s = sub_ctx[sub_ctx["category"] == m.category]
                if s.empty:
                    continue
                x = s["year"]
                y = s["cap_intensity_tco2_mwh"]
                is_coal = m.category in {1, 2, 3, 4}
                ax_ctx.plot(
                    x,
                    y,
                    color=color_by_cat[m.category],
                    lw=2.2 if is_coal else 1.4,
                    alpha=0.95 if is_coal else 0.35,
                    ls="-" if is_coal else "--",
                    label=f"C{m.category}" if is_coal else None,
                )

            for y in phase_markers:
                ax_ctx.axvline(y, color="gray", alpha=0.25, ls="--", lw=1.0)

            ax_ctx.set_title(
                f"Context panel: {ctx_rate*100:.1f}%/year + median coal intensity area",
                fontsize=11,
                weight="bold",
            )
            ax_ctx.grid(alpha=0.25)
            ax_ctx.set_xlabel("Year")
            ax_ctx.set_ylabel("Cap intensity (tCO2/MWh)")
            ax_ctx.legend(loc="upper right", fontsize=8, frameon=True)
        else:
            ax_ctx.axis("off")

        next_axis_idx += 1

    for j in range(next_axis_idx, len(axes)):
        axes[j].axis("off")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=min(4, len(labels)),
        frameon=True,
        fontsize=9,
        bbox_to_anchor=(0.5, -0.01),
    )
    fig.suptitle(
        "Technology Category Emission-Intensity Cap Trajectories\n"
        "(with category policy-start phases and benchmark tightening scenarios)",
        fontsize=14,
        weight="bold",
    )
    fig.tight_layout(rect=[0.02, 0.06, 1.0, 0.94])
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_relative_gap(
    df: pd.DataFrame,
    categories: list[CategoryMeta],
    default_rate: float,
    out_path: Path,
    phase_markers: list[int],
) -> None:
    sub = df[np.isclose(df["tightening_rate"], default_rate)].copy()
    sub = sub.sort_values(["category", "year"])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 9), sharex=True)
    cmap = plt.get_cmap("tab10")
    color_by_cat = {m.category: cmap(i % 10) for i, m in enumerate(categories)}

    for m in categories:
        s = sub[sub["category"] == m.category]
        if s.empty:
            continue
        c = color_by_cat[m.category]
        ax1.plot(
            s["year"],
            s["cap_intensity_tco2_mwh"],
            color=c,
            lw=2.1,
            label=f"C{m.category} cap (start {m.start_year})",
        )
        if np.isfinite(m.median_pop_intensity_tco2_mwh):
            ax1.plot(
                s["year"],
                np.full(len(s), m.median_pop_intensity_tco2_mwh),
                color=c,
                lw=1.6,
                ls="--",
                alpha=0.9,
                label=f"C{m.category} median tech intensity",
            )
        ax2.plot(
            s["year"],
            s["relative_intensity_ratio_median_over_cap"],
            color=c,
            lw=2.0,
            label=f"C{m.category}",
        )

    for y in phase_markers:
        ax1.axvline(y, color="gray", alpha=0.25, ls="--", lw=1.0)
        ax2.axvline(y, color="gray", alpha=0.25, ls="--", lw=1.0)

    ax1.set_title(
        f"Cap vs Median Technology Intensity by Category (tightening = {default_rate*100:.1f}%/year)",
        fontsize=12,
        weight="bold",
    )
    ax1.set_ylabel("Intensity (tCO2/MWh)")
    ax1.grid(alpha=0.25)

    ax2.set_title("Relative Emission Intensity (Median population / Cap)", fontsize=12, weight="bold")
    ax2.axhline(1.0, color="black", lw=1.1, ls="--")
    ax2.set_ylabel("Relative ratio")
    ax2.set_xlabel("Year")
    ax2.grid(alpha=0.25)

    handles, labels = ax2.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=min(4, len(labels)),
        frameon=True,
        fontsize=9,
        bbox_to_anchor=(0.5, -0.01),
    )
    fig.tight_layout(rect=[0.02, 0.06, 1.0, 0.98])
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("output") / "analysis")
    parser.add_argument("--start-year", type=int, default=2023)
    parser.add_argument("--end-year", type=int, default=2060)
    parser.add_argument("--rates", type=str, default="0.00,0.01,0.02,0.03")
    parser.add_argument("--default-rate", type=float, default=0.02)
    parser.add_argument("--context-rate", type=float, default=0.05)
    args = parser.parse_args()

    data_dir = args.data_dir
    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = ModelConfig(data_dir=data_dir)
    categories = _build_category_meta(data_dir)
    coal_median_intensity = _load_coal_median_intensity(data_dir / "data technology.csv")
    years = list(range(args.start_year, args.end_year + 1))
    rates = [max(0.0, min(0.25, _safe_float(x))) for x in args.rates.split(",") if str(x).strip() != ""]
    if not rates:
        rates = [0.0, 0.01, 0.02, 0.03]
    context_rate = max(0.0, min(0.25, float(args.context_rate)))
    if context_rate not in rates:
        rates.append(context_rate)
        rates = sorted(set(rates))
    if args.default_rate not in rates:
        rates.append(args.default_rate)
        rates = sorted(set(rates))

    traj = _trajectory_records(
        categories=categories,
        years=years,
        rates=rates,
        policy_start_year=int(cfg.policy_start_year),
        stringency_roadmap={int(k): float(v) for k, v in cfg.stringency_roadmap.items()},
    )
    traj.to_csv(out_dir / "emission_cap_trajectory_by_category.csv", index=False)
    traj[
        [
            "tightening_rate",
            "year",
            "category",
            "category_label",
            "category_start_year",
            "median_pop_intensity_tco2_mwh",
            "cap_intensity_tco2_mwh",
            "relative_intensity_ratio_median_over_cap",
            "intensity_gap_median_minus_cap_tco2_mwh",
        ]
    ].to_csv(out_dir / "relative_intensity_gap_by_category.csv", index=False)

    phase_markers = sorted(set(int(v) for v in cfg.category_phase_start_year.values()))
    _plot_cap_panels(
        df=traj,
        categories=categories,
        rates=rates,
        out_path=out_dir / "fig_cap_intensity_by_category_and_tightening.png",
        phase_markers=phase_markers,
        context_rate=context_rate,
        coal_median_intensity_tco2_mwh=coal_median_intensity,
    )
    _plot_relative_gap(
        df=traj,
        categories=categories,
        default_rate=float(args.default_rate),
        out_path=out_dir / "fig_relative_intensity_vs_cap_gap.png",
        phase_markers=phase_markers,
    )

    print("Saved:")
    print(out_dir / "fig_cap_intensity_by_category_and_tightening.png")
    print(out_dir / "fig_relative_intensity_vs_cap_gap.png")
    print(out_dir / "emission_cap_trajectory_by_category.csv")
    print(out_dir / "relative_intensity_gap_by_category.csv")
    print(f"Median coal power-plant intensity used in context panel: {coal_median_intensity:.6f} tCO2/MWh")


if __name__ == "__main__":
    main()
