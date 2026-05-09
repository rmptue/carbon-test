"""Build a standalone DOCX addendum for retirement-feedback diagnostics.

The script is intentionally no-rerun. It reads the dashboard-live outputs for
the matched strong_benchmark_psam retirement ON/OFF comparison, writes two
figures, a compact validation CSV, and a thesis-ready Word document.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
ON_DIR = ROOT / "output" / "dashboard-live" / "strong_benchmark_psam" / "retire1_mech1"
OFF_DIR = ROOT / "output" / "dashboard-live" / "strong_benchmark_psam" / "retire0_mech1"
ON_MECH = ON_DIR / "selected_full_mechanism"
OFF_MECH = OFF_DIR / "selected_mechanism_output"
OUT_DIR = ROOT / "output" / "doc"
FIG_DIR = OUT_DIR / "retirement_feedback_addendum_figures"
DOCX_PATH = OUT_DIR / "Section_4_5_5_3_Retirement_Feedback_and_Methods_Addendum.docx"
VALIDATION_PATH = OUT_DIR / "Section_4_5_5_3_Retirement_Feedback_validation.csv"


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def _first_sustained_year(
    years: pd.Series, values: pd.Series, threshold: float = 0.5, consecutive: int = 3
) -> int | None:
    year_arr = pd.to_numeric(years, errors="coerce").astype("Int64").to_numpy()
    value_arr = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    for idx in range(0, len(value_arr) - consecutive + 1):
        window = value_arr[idx : idx + consecutive]
        if np.all(np.isfinite(window)) and np.all(window >= threshold):
            return int(year_arr[idx])
    return None


def _fmt(value: float | int | None, digits: int = 2) -> str:
    if value is None:
        return "not detected"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if not math.isfinite(float(value)):
        return "n/a"
    return f"{float(value):,.{digits}f}"


def _percent(value: float | None, digits: int = 1) -> str:
    if value is None or not math.isfinite(float(value)):
        return "n/a"
    return f"{100.0 * float(value):.{digits}f}%"


def _summarize_plant_profitability(path: Path) -> tuple[pd.DataFrame, dict[str, int]]:
    pp = _read_csv(path)
    pp["generation_mwh_year"] = pd.to_numeric(pp.get("generation_mwh_year"), errors="coerce")
    pp["is_fossil_num"] = pd.to_numeric(pp.get("is_fossil"), errors="coerce").fillna(0).astype(int)
    pp["fossil_generating"] = ((pp["is_fossil_num"] == 1) & (pp["generation_mwh_year"] > 0)).astype(int)
    pp["stress_pass"] = (
        pd.to_numeric(pp.get("consecutive_negative_margin_years"), errors="coerce").fillna(0) >= 5
    )
    pp["age_pass"] = (
        pd.to_numeric(pp.get("age_years"), errors="coerce").fillna(-1)
        >= pd.to_numeric(pp.get("retirement_min_age_required_years"), errors="coerce").fillna(math.inf)
    )
    pp["stress_and_age"] = pp["stress_pass"] & pp["age_pass"]
    pp["policy_eligible"] = (
        pd.to_numeric(pp.get("policy_retirement_eligible"), errors="coerce").fillna(0) > 0
    )
    yearly = (
        pp.groupby("year", as_index=False)
        .agg(
            plant_rows=("year", "size"),
            fossil_rows=("is_fossil_num", "sum"),
            fossil_generating_rows=("fossil_generating", "sum"),
            stress_rows=("stress_pass", "sum"),
            age_pass_rows=("age_pass", "sum"),
            stress_and_age_rows=("stress_and_age", "sum"),
            policy_eligible_rows=("policy_eligible", "sum"),
        )
        .sort_values("year")
    )
    totals = {
        "plant_year_rows": int(len(pp)),
        "stress_rows": int(pp["stress_pass"].sum()),
        "age_pass_rows": int(pp["age_pass"].sum()),
        "stress_and_age_rows": int(pp["stress_and_age"].sum()),
        "policy_eligible_rows": int(pp["policy_eligible"].sum()),
        "final_fossil_generating_rows": int(
            yearly.loc[yearly["year"] == yearly["year"].max(), "fossil_generating_rows"].iloc[0]
        ),
        "final_fossil_rows": int(yearly.loc[yearly["year"] == yearly["year"].max(), "fossil_rows"].iloc[0]),
    }
    return yearly, totals


def _load_inputs() -> dict[str, Any]:
    on_yearly = _read_csv(ON_DIR / "dashboard_summary_yearly.csv")
    off_yearly = _read_csv(OFF_DIR / "dashboard_summary_yearly.csv")
    on_snapshot = _read_csv(ON_DIR / "dashboard_summary_snapshot.csv")
    off_snapshot = _read_csv(OFF_DIR / "dashboard_summary_snapshot.csv")
    on_compact = _read_csv(ON_MECH / "cek-CompactSummary.csv")
    off_compact = _read_csv(OFF_MECH / "cek-CompactSummary.csv")
    on_transition = _read_csv(ON_MECH / "cek-TransitionSignalChain.csv")
    off_transition = _read_csv(OFF_MECH / "cek-TransitionSignalChain.csv")
    on_cfg = _read_json(ON_MECH / "run-config.json")
    off_cfg = _read_json(OFF_MECH / "run-config.json")
    on_pp_yearly, on_pp_totals = _summarize_plant_profitability(ON_MECH / "cek-PlantProfitability.csv")
    off_pp_yearly, off_pp_totals = _summarize_plant_profitability(OFF_MECH / "cek-PlantProfitability.csv")
    return {
        "on_yearly": on_yearly,
        "off_yearly": off_yearly,
        "on_snapshot": on_snapshot,
        "off_snapshot": off_snapshot,
        "on_compact": on_compact,
        "off_compact": off_compact,
        "on_transition": on_transition,
        "off_transition": off_transition,
        "on_cfg": on_cfg,
        "off_cfg": off_cfg,
        "on_pp_yearly": on_pp_yearly,
        "off_pp_yearly": off_pp_yearly,
        "on_pp_totals": on_pp_totals,
        "off_pp_totals": off_pp_totals,
    }


def _plot_trajectory(data: dict[str, Any]) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    on = data["on_yearly"]
    off = data["off_yearly"]
    colors = {"on": "#1565C0", "off": "#C62828"}
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.2), sharex=True)
    panels = [
        ("scenario_re_share", "Renewable generation share", "Share"),
        ("scenario_fossil_share", "Fossil generation share", "Share"),
        ("scenario_emission_intensity_tco2_mwh", "Operational emission intensity", "tCO2/MWh"),
        ("scenario_carbon_price", "Carbon price path", "USD/tCO2"),
    ]
    for ax, (col, title, ylabel) in zip(axes.ravel(), panels):
        ax.plot(on["year"], on[col], color=colors["on"], linewidth=2.0, label="Retirement feedback ON")
        ax.plot(
            off["year"],
            off[col],
            color=colors["off"],
            linewidth=2.0,
            linestyle="--",
            label="Retirement feedback OFF",
        )
        if col in {"scenario_re_share", "scenario_fossil_share"}:
            ax.axhline(0.5, color="#555555", linestyle=":", linewidth=1.0)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25, linestyle="--")
    axes[1, 0].set_xlabel("Year")
    axes[1, 1].set_xlabel("Year")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False)
    fig.suptitle("Matched central run: retirement feedback ON versus OFF", fontsize=13)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    out = FIG_DIR / "fig_retirement_feedback_trajectory_overlay.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def _plot_mechanism(data: dict[str, Any]) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    on_pp = data["on_pp_yearly"]
    off_pp = data["off_pp_yearly"]
    on_totals = data["on_pp_totals"]
    off_totals = data["off_pp_totals"]
    colors = {"on": "#1565C0", "off": "#C62828"}

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.9))
    ax = axes[0]
    ax.plot(
        on_pp["year"],
        on_pp["fossil_generating_rows"],
        color=colors["on"],
        linewidth=2.0,
        label="Retirement feedback ON",
    )
    ax.plot(
        off_pp["year"],
        off_pp["fossil_generating_rows"],
        color=colors["off"],
        linestyle="--",
        linewidth=2.0,
        label="Retirement feedback OFF",
    )
    ax.set_title("Fossil units still generating")
    ax.set_xlabel("Year")
    ax.set_ylabel("Plant-year rows with fossil generation")
    ax.grid(alpha=0.25, linestyle="--")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1]
    labels = ["Stress >=5 yrs", "Age gate", "Stress + age", "Policy eligible"]
    x = np.arange(len(labels))
    width = 0.36
    on_vals = [
        on_totals["stress_rows"],
        on_totals["age_pass_rows"],
        on_totals["stress_and_age_rows"],
        on_totals["policy_eligible_rows"],
    ]
    off_vals = [
        off_totals["stress_rows"],
        off_totals["age_pass_rows"],
        off_totals["stress_and_age_rows"],
        off_totals["policy_eligible_rows"],
    ]
    ax.bar(x - width / 2, on_vals, width=width, color=colors["on"], label="ON")
    ax.bar(x + width / 2, off_vals, width=width, color=colors["off"], label="OFF")
    ax.set_title("Profitability-retirement diagnostic gates")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=12, ha="right")
    ax.set_ylabel("Plant-year rows")
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(frameon=False, fontsize=8)
    for xi, val in zip(x - width / 2, on_vals):
        ax.text(xi, val, f"{val:,}", ha="center", va="bottom", fontsize=7)
    for xi, val in zip(x + width / 2, off_vals):
        ax.text(xi, val, f"{val:,}", ha="center", va="bottom", fontsize=7)

    fig.suptitle("Retirement mechanism diagnostics", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = FIG_DIR / "fig_retirement_feedback_mechanism_diagnostic.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    return out


def _validation_rows(data: dict[str, Any]) -> pd.DataFrame:
    on = data["on_yearly"]
    off = data["off_yearly"]
    on_compact = data["on_compact"]
    off_compact = data["off_compact"]
    on_cfg = data["on_cfg"]
    off_cfg = data["off_cfg"]
    on_tip = _first_sustained_year(on["year"], on["scenario_re_share"])
    off_tip = _first_sustained_year(off["year"], off["scenario_re_share"])
    common_cfg = [
        "rng_seed",
        "market_rng_seed",
        "benchmark_tightening_rate",
        "auction_share",
        "reserve_absorb_share",
        "psam_intake_rate_phi",
        "psam_min_adjustment_share_rho",
        "psam_min_adjustment_mtco2",
        "demand_growth_multiplier",
        "fuel_price_multiplier",
        "renewable_return_multiplier",
        "technology_learning_multiplier",
        "enable_carbon_market",
        "steady_rise_package_enabled",
        "enable_carbon_credit_compliance",
        "enable_hysteresis_ets_pause",
    ]
    diff_cfg = [
        "enable_profitability_retirement",
        "enforce_operating_lifetime_retirement",
        "retirement_negative_margin_years",
    ]
    rows: list[dict[str, Any]] = []
    for key in common_cfg + diff_cfg:
        rows.append(
            {
                "category": "config",
                "metric": key,
                "retire1_on": on_cfg.get(key),
                "retire0_off": off_cfg.get(key),
                "difference": on_cfg.get(key) != off_cfg.get(key),
            }
        )
    metric_map = {
        "first_sustained_50pct_re_year": (on_tip, off_tip),
        "final_re_share": (on["scenario_re_share"].iloc[-1], off["scenario_re_share"].iloc[-1]),
        "final_fossil_share": (on["scenario_fossil_share"].iloc[-1], off["scenario_fossil_share"].iloc[-1]),
        "final_emissions_mtco2": (on["scenario_emissions_mtco2"].iloc[-1], off["scenario_emissions_mtco2"].iloc[-1]),
        "final_emission_intensity_tco2_mwh": (
            on["scenario_emission_intensity_tco2_mwh"].iloc[-1],
            off["scenario_emission_intensity_tco2_mwh"].iloc[-1],
        ),
        "final_re_capacity_share": (
            on["scenario_re_capacity_share"].iloc[-1],
            off["scenario_re_capacity_share"].iloc[-1],
        ),
        "final_bsr_demand_to_supply": (
            on["scenario_bsr_demand_to_supply"].iloc[-1],
            off["scenario_bsr_demand_to_supply"].iloc[-1],
        ),
        "final_carbon_price_usd_tco2": (
            on["scenario_carbon_price"].iloc[-1],
            off["scenario_carbon_price"].iloc[-1],
        ),
        "sum_policy_retired_capacity_mw": (
            on_compact["policy_retired_capacity_mw"].sum(),
            off_compact["policy_retired_capacity_mw"].sum(),
        ),
        "sum_policy_retired_count": (
            on_compact["policy_retired_count"].sum(),
            off_compact["policy_retired_count"].sum(),
        ),
        "final_fossil_generating_rows": (
            data["on_pp_totals"]["final_fossil_generating_rows"],
            data["off_pp_totals"]["final_fossil_generating_rows"],
        ),
        "profitability_policy_eligible_rows": (
            data["on_pp_totals"]["policy_eligible_rows"],
            data["off_pp_totals"]["policy_eligible_rows"],
        ),
    }
    for key, (on_val, off_val) in metric_map.items():
        if on_val is None or off_val is None:
            delta: float | str = ""
            on_out: Any = "not_detected" if on_val is None else on_val
            off_out: Any = "not_detected" if off_val is None else off_val
        else:
            on_out = on_val
            off_out = off_val
            try:
                delta = float(on_val) - float(off_val)
            except (TypeError, ValueError):
                delta = ""
        rows.append(
            {
                "category": "result",
                "metric": key,
                "retire1_on": on_out,
                "retire0_off": off_out,
                "difference": delta,
            }
        )
    return pd.DataFrame(rows)


def _configure_doc(doc: Document) -> None:
    section = doc.sections[0]
    section.top_margin = Inches(0.75)
    section.bottom_margin = Inches(0.75)
    section.left_margin = Inches(0.85)
    section.right_margin = Inches(0.85)
    styles = doc.styles
    styles["Normal"].font.name = "Times New Roman"
    styles["Normal"].font.size = Pt(11)
    for style_name in ["Heading 1", "Heading 2", "Heading 3"]:
        styles[style_name].font.name = "Times New Roman"
        styles[style_name].font.bold = True


def _add_caption(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(text)
    run.italic = True
    run.font.size = Pt(9)


def _add_bullets(doc: Document, items: list[str]) -> None:
    for item in items:
        doc.add_paragraph(item, style="List Bullet")


def _add_key_table(doc: Document, data: dict[str, Any]) -> None:
    on = data["on_yearly"]
    off = data["off_yearly"]
    on_tip = _first_sustained_year(on["year"], on["scenario_re_share"])
    off_tip = _first_sustained_year(off["year"], off["scenario_re_share"])
    rows = [
        ("First sustained RE >=50% year", _fmt(on_tip), _fmt(off_tip)),
        ("Final renewable generation share", _percent(on["scenario_re_share"].iloc[-1]), _percent(off["scenario_re_share"].iloc[-1])),
        ("Final fossil generation share", _percent(on["scenario_fossil_share"].iloc[-1]), _percent(off["scenario_fossil_share"].iloc[-1])),
        ("Final operational emissions", f"{_fmt(on['scenario_emissions_mtco2'].iloc[-1])} MtCO2", f"{_fmt(off['scenario_emissions_mtco2'].iloc[-1])} MtCO2"),
        ("Final emission intensity", f"{_fmt(on['scenario_emission_intensity_tco2_mwh'].iloc[-1], 4)} tCO2/MWh", f"{_fmt(off['scenario_emission_intensity_tco2_mwh'].iloc[-1], 4)} tCO2/MWh"),
        ("Final renewable capacity share", _percent(on["scenario_re_capacity_share"].iloc[-1]), _percent(off["scenario_re_capacity_share"].iloc[-1])),
        ("Final carbon price", f"USD {_fmt(on['scenario_carbon_price'].iloc[-1])}/tCO2", f"USD {_fmt(off['scenario_carbon_price'].iloc[-1])}/tCO2"),
        ("Profitability retirement eligible rows", str(data["on_pp_totals"]["policy_eligible_rows"]), str(data["off_pp_totals"]["policy_eligible_rows"])),
    ]
    table = doc.add_table(rows=1, cols=3)
    table.style = "Table Grid"
    hdr = table.rows[0].cells
    hdr[0].text = "Metric"
    hdr[1].text = "Retirement feedback ON"
    hdr[2].text = "Retirement feedback OFF"
    for metric, on_val, off_val in rows:
        cells = table.add_row().cells
        cells[0].text = metric
        cells[1].text = on_val
        cells[2].text = off_val


def _build_docx(data: dict[str, Any], trajectory_fig: Path, mechanism_fig: Path) -> None:
    doc = Document()
    _configure_doc(doc)
    title = doc.add_heading("Retirement Feedback Addendum for Sections 4.5, 5.3, and Chapter 2", level=1)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run(
        "Standalone thesis-ready text based on dashboard-live/strong_benchmark_psam/retire1_mech1 "
        "and dashboard-live/strong_benchmark_psam/retire0_mech1."
    ).italic = True

    doc.add_heading("4.5 Retirement feedback as a policy-effect condition", level=2)
    doc.add_paragraph(
        "This diagnostic comparison uses two matched dashboard-live runs for the strong benchmark plus PSAM package. "
        "Both runs use the same central uncertainty multipliers, the same seed pair, the same carbon-market package, "
        "and the same carbon-price trajectory. The only substantive retirement switches differ: the ON case enables "
        "operating-lifetime retirement and profitability retirement with a five-year negative-margin persistence rule, "
        "whereas the OFF case disables operating-lifetime retirement and makes profitability retirement inactive by "
        "setting the negative-margin requirement beyond the model horizon."
    )
    doc.add_paragraph(
        "The result is not a small perturbation. With retirement feedback ON, renewable generation crosses the "
        "three-year sustained 50% threshold in 2048 and reaches 100.0% of generation by 2060. With retirement feedback "
        "OFF, the same carbon-price path does not reach the sustained tipping criterion and ends at 44.8% renewable "
        "generation in 2060. Operational emissions are also much lower in the ON case at the end of the horizon "
        "(3.19 MtCO2 versus 97.79 MtCO2), while final emission intensity falls to 0.0038 tCO2/MWh rather than "
        "0.0955 tCO2/MWh."
    )
    _add_key_table(doc, data)
    doc.add_picture(str(trajectory_fig), width=Inches(6.5))
    _add_caption(
        doc,
        "Figure 4.5A. Matched central retirement-feedback comparison. The carbon-price path is nearly identical, "
        "but the retirement feedback ON run moves past majority renewable generation and eliminates fossil generation "
        "by the end of the horizon; the OFF run remains fossil-dominated."
    )
    doc.add_paragraph(
        "The important nuance is that the dashboard's explicit policy-retirement counters remain zero in both runs. "
        "Therefore, this comparison should not be described as a logged profitability-retirement event. The operative "
        "difference is the broader retirement architecture, especially the operating-lifetime filter and its interaction "
        "with replacement expansion. In the OFF case, fossil units are allowed to keep operating even under rising carbon "
        "prices. In the ON case, the model removes the long-lived fossil stock from the feasible operating fleet over time, "
        "which opens the path for renewable replacement and a lower-emission endpoint."
    )
    doc.add_picture(str(mechanism_fig), width=Inches(6.5))
    _add_caption(
        doc,
        "Figure 4.5B. Mechanism diagnostics from plant-profitability records. Negative-margin stress exists, but "
        "profitability-retirement eligibility remains zero; the decisive observed channel is the decline in fossil "
        "units still generating when the retirement feedback architecture is switched on."
    )
    doc.add_paragraph(
        "This finding refines the Chapter 4 policy interpretation. Carbon pricing and PSAM create pressure, but pressure "
        "does not automatically become structural transition. The model only tips under this central comparison when a "
        "retirement and replacement architecture is present. The policy effect is therefore conditional: carbon pricing "
        "is a necessary pressure signal inside this experiment, but it is not sufficient as a stand-alone intervention "
        "when fossil assets can continue operating beyond the modeled retirement framework."
    )

    doc.add_heading("5.3 Retirement feedback and global power-sector literature", level=2)
    doc.add_paragraph(
        "The retirement-feedback result is consistent with the wider power-sector literature. Ex-post evidence generally "
        "finds that carbon pricing can reduce emissions, but the strongest evidence is for operational and short-to-medium "
        "term emission reductions rather than automatic deep structural change. Green (2021) reviews ex-post carbon-pricing "
        "studies and finds emissions effects, but also notes that evidence for technology scaling, investment, and longer-run "
        "transformation is thinner. Similarly, Lilliestam, Patt and Bersalli (2021) argue that observed carbon-pricing schemes "
        "have not, by themselves, reliably produced the zero-carbon investment needed for full decarbonisation. More recent "
        "meta-analysis by Doebbeling-Hildebrandt et al. (2024) supports the view that carbon pricing often reduces emissions, "
        "while still leaving design, coverage, and complementary-policy questions open."
    )
    doc.add_paragraph(
        "Coal retirement studies make the same point from the asset side. Tong et al. (2019) show that existing fossil-energy "
        "infrastructure carries large committed emissions unless plants retire early, are operated differently, or are retrofitted "
        "with carbon capture. Cui et al. (2019) estimate that coal-plant operating lifetimes compatible with Paris goals are "
        "substantially shorter than historical lifetimes, especially for 1.5 degrees C pathways. Grubert (2020) further frames "
        "retirement deadlines as a planning problem because infrastructure closure affects workers, regions, and reliability, "
        "not only carbon accounts."
    )
    doc.add_paragraph(
        "Policy institutions therefore matter. IEA coal-transition work stresses that coal phase-out requires both stopping new "
        "unabated coal development and managing the decline of the existing fleet. The World Bank's Scaling Up to Phase Down "
        "framework similarly treats coal phase-down in developing countries as a financing and system-planning problem: renewable "
        "deployment, grid readiness, utility capability, refinancing, and just-transition support must move together. For Indonesia, "
        "early-retirement finance studies such as Celikkol Erbas et al. (2025) reinforce this point because coal-retirement packages "
        "must deal with replacement capacity, contracts, and financing constraints rather than only with a price signal."
    )
    doc.add_paragraph(
        "Disclaimer for thesis interpretation: a single carbon-pricing policy should not be claimed to tip a fossil-heavy power "
        "system by itself. It can supply a powerful pressure signal and revenue channel, but tipping requires a pipeline that turns "
        "that signal into actual asset turnover: enforceable retirement rules, credible replacement capacity, grid and reliability "
        "planning, finance for new renewables, and institutional arrangements that prevent fossil units from simply extending their "
        "lifetime through retrofit, contract renewal, or delayed replacement. The dashboard-live retirement comparison makes this "
        "condition visible: when retirement feedback is switched off, the same policy package does not reach the sustained renewable "
        "majority threshold."
    )

    doc.add_heading("Chapter 2 methods paragraph: statistical-method support", level=2)
    doc.add_paragraph(
        "The thesis uses a matched simulation design, so statistical inference is based on paired and non-parametric methods rather "
        "than independent-sample comparisons. Latin Hypercube Sampling is used to cover the uncertainty space efficiently across "
        "demand, fuel-price, renewable-return, and learning dimensions (McKay, Beckman and Conover, 1979). For continuous outcomes "
        "such as tipping year, the omnibus comparison uses the Friedman repeated-measures chi-square test (Friedman, 1937), followed "
        "by paired Wilcoxon signed-rank tests for policy-versus-ETS-off-null contrasts (Wilcoxon, 1945). Holm correction controls family-wise "
        "error across multiple post-hoc tests (Holm, 1979), while paired rank-biserial effects and BCa bootstrap intervals report "
        "substantive magnitude rather than relying only on p-values (Efron and Tibshirani, 1993). For binary outcomes such as alert "
        "or reliability-gate flags, Cochran's Q provides a matched multi-condition chi-square test (Cochran, 1950), with exact "
        "McNemar tests for paired binary contrasts (McNemar, 1947). Pearson's correlation and chi-square foundations are therefore "
        "part of the broader statistical lineage, but the actual uncertainty and early-opportunity analyses use Spearman and Kendall "
        "rank statistics because they are robust for monotonic, noisy, and non-normal simulation outputs (Spearman, 1904; Kendall, "
        "1938)."
    )

    doc.add_heading("Short reference list", level=2)
    refs = [
        "Celikkol Erbas, B., et al. (2025). Energy Policy, 114810. https://doi.org/10.1016/j.enpol.2025.114810",
        "Cochran, W. G. (1950). The comparison of percentages in matched samples. Biometrika, 37, 256-266.",
        "Cui, R. Y., Hultman, N., Edwards, M. R., et al. (2019). Quantifying operational lifetimes for coal power plants under the Paris goals. Nature Communications, 10, 4759. https://doi.org/10.1038/s41467-019-12618-3",
        "Doebbeling-Hildebrandt, N., et al. (2024). Systematic review and meta-analysis of ex-post evaluations on the effectiveness of carbon pricing. Nature Communications, 15, 4147. https://doi.org/10.1038/s41467-024-48512-w",
        "Efron, B., and Tibshirani, R. J. (1993). An Introduction to the Bootstrap. Chapman and Hall.",
        "Friedman, M. (1937). The use of ranks to avoid the assumption of normality implicit in the analysis of variance. Journal of the American Statistical Association, 32, 675-701.",
        "Green, J. F. (2021). Does carbon pricing reduce emissions? A review of ex-post analyses. Environmental Research Letters, 16, 043004. https://doi.org/10.1088/1748-9326/abdae9",
        "Grubert, E. (2020). Fossil electricity retirement deadlines for a just transition. Science, 370, 1171-1173. https://doi.org/10.1126/science.abe0375",
        "Holm, S. (1979). A simple sequentially rejective multiple test procedure. Scandinavian Journal of Statistics, 6, 65-70.",
        "IEA. (2021). Phasing Out Unabated Coal: Current Status and Three Case Studies. https://www.iea.org/reports/phasing-out-unabated-coal-current-status-and-three-case-studies",
        "IEA. (2022). Coal in Net Zero Transitions. https://www.iea.org/reports/coal-in-net-zero-transitions",
        "Kendall, M. G. (1938). A new measure of rank correlation. Biometrika, 30, 81-93.",
        "Lilliestam, J., Patt, A., and Bersalli, G. (2021). The effect of carbon pricing on technological change for full energy decarbonization: A review of empirical ex-post evidence. WIREs Climate Change, 12, e681. https://doi.org/10.1002/wcc.681",
        "McKay, M. D., Beckman, R. J., and Conover, W. J. (1979). A comparison of three methods for selecting values of input variables in the analysis of output from a computer code. Technometrics, 21, 239-245.",
        "McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions or percentages. Psychometrika, 12, 153-157.",
        "Spearman, C. (1904). The proof and measurement of association between two things. American Journal of Psychology, 15, 72-101.",
        "Tong, D., Zhang, Q., Zheng, Y., et al. (2019). Committed emissions from existing energy infrastructure jeopardize 1.5 degrees C climate target. Nature, 572, 373-377. https://doi.org/10.1038/s41586-019-1364-3",
        "Wilcoxon, F. (1945). Individual comparisons by ranking methods. Biometrics Bulletin, 1, 80-83.",
        "World Bank. (2023). Scaling Up to Phase Down: Financing Energy Transitions in the Power Sector. https://www.worldbank.org/en/topic/energy/publication/scaling-up-to-phase-down",
    ]
    for ref in refs:
        doc.add_paragraph(ref, style="List Bullet")
    doc.add_heading("Audit trail", level=2)
    _add_bullets(
        doc,
        [
            f"Retirement feedback ON folder: {ON_DIR.relative_to(ROOT)}",
            f"Retirement feedback OFF folder: {OFF_DIR.relative_to(ROOT)}",
            f"Validation table: {VALIDATION_PATH.relative_to(ROOT)}",
        ],
    )
    doc.save(DOCX_PATH)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = _load_inputs()
    trajectory_fig = _plot_trajectory(data)
    mechanism_fig = _plot_mechanism(data)
    validation = _validation_rows(data)
    validation.to_csv(VALIDATION_PATH, index=False)
    _build_docx(data, trajectory_fig, mechanism_fig)
    print(f"[OK] DOCX: {DOCX_PATH}")
    print(f"[OK] Validation: {VALIDATION_PATH}")
    print(f"[OK] Figures: {trajectory_fig}; {mechanism_fig}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
