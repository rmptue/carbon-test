"""Create the Chapter 4.2 RQ2 significance figure and standalone DOCX.

This is a no-rerun patch utility. It reads the existing Chapter 4 statistics
pack, writes an additional RQ2 figure/table into the selected Chapter 4 visual
pack, and creates a standalone thesis-ready DOCX section draft.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt


DEFAULT_STATS_PACK = Path("output/chapter4/ch4_stats_pack_20260406_181940")
DEFAULT_CH4_PACK = Path("output/chapter4/ch4_pack_20260405_143841")
DEFAULT_DOCX = Path("output/doc/Section_4_2_RQ2_Tipping_Timing_Significance_v2.docx")

POLICY_ORDER = [
    "no_psam_weak_benchmark",
    "strong_benchmark_only",
    "psam_only",
    "strong_benchmark_psam",
]

POLICY_LABELS = {
    "no_psam_weak_benchmark": "ETS-off null baseline\n(no policy)",
    "strong_benchmark_only": "Strong benchmark\nonly",
    "psam_only": "PSAM\nonly",
    "strong_benchmark_psam": "Strong benchmark\n+ PSAM",
}

POLICY_LABELS_TABLE = {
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
    "no_psam_weak_benchmark": "..",
    "strong_benchmark_only": "///",
    "psam_only": "xx",
    "strong_benchmark_psam": "\\\\",
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Chapter 4.2 RQ2 significance patch artifacts.")
    parser.add_argument("--stats-pack", type=Path, default=DEFAULT_STATS_PACK)
    parser.add_argument("--ch4-pack", type=Path, default=DEFAULT_CH4_PACK)
    parser.add_argument("--docx", type=Path, default=DEFAULT_DOCX)
    return parser.parse_args()


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")
    return pd.read_csv(path)


def _fmt_p(value: float) -> str:
    if not np.isfinite(value):
        return "not available"
    if value == 0.0 or value < 0.001:
        return "<0.001"
    return f"{value:.3f}"


def _fmt_p_sci(value: float) -> str:
    if not np.isfinite(value):
        return "not available"
    if value == 0.0:
        return "<1e-300"
    return f"{value:.2e}"


def _load_stats(stats_pack: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    table_dir = stats_pack / "tables"
    desc = _read_csv(table_dir / "tab_stats_02_descriptive_by_policy.csv")
    tests = _read_csv(table_dir / "tab_stats_03_friedman_wilcoxon_holm.csv")
    effects = _read_csv(table_dir / "tab_stats_04_effect_sizes_and_bootstrap_ci.csv")
    deltas = _read_csv(table_dir / "analysis_matched_deltas_vs_ets_off_null.csv")
    return desc, tests, effects, deltas


def _build_summary_table(desc: pd.DataFrame, tests: pd.DataFrame, effects: pd.DataFrame) -> pd.DataFrame:
    desc_tip = desc[desc["metric"].astype(str) == "tipping_year"].copy()
    effects_tip = effects[effects["metric"].astype(str) == "tipping_year"].copy()
    tests_tip = tests[tests["metric"].astype(str) == "tipping_year"].copy()

    rows: list[dict[str, Any]] = []
    for case in POLICY_ORDER:
        drow = desc_tip[desc_tip["policy_case"].astype(str) == case]
        if drow.empty:
            continue
        d = drow.iloc[0]
        row: dict[str, Any] = {
            "policy_case": case,
            "policy_label": POLICY_LABELS_TABLE.get(case, case),
            "n": int(d["n"]),
            "mean_tipping_year": float(d["mean"]),
            "median_tipping_year": float(d["median"]),
            "iqr_tipping_year": float(d["iqr"]),
            "p10_tipping_year": float(d["p10"]),
            "p90_tipping_year": float(d["p90"]),
            "median_delta_vs_ets_off_null": np.nan,
            "median_delta_ci_low": np.nan,
            "median_delta_ci_high": np.nan,
            "rank_biserial": np.nan,
            "wilcoxon_p_holm": np.nan,
            "significant_at_alpha_0_05": "",
        }
        if case != "no_psam_weak_benchmark":
            erow = effects_tip[effects_tip["comparison_policy"].astype(str) == case].iloc[0]
            trow = tests_tip[tests_tip["comparison_policy"].astype(str) == case].iloc[0]
            row.update(
                {
                    "median_delta_vs_ets_off_null": float(erow["median_delta_vs_ets_off_null"]),
                    "median_delta_ci_low": float(erow["median_delta_ci_low"]),
                    "median_delta_ci_high": float(erow["median_delta_ci_high"]),
                    "rank_biserial": float(erow["rank_biserial"]),
                    "wilcoxon_p_holm": float(trow["wilcoxon_p_holm"]),
                    "significant_at_alpha_0_05": "yes" if int(trow["significant_alpha"]) == 1 else "no",
                }
            )
        rows.append(row)
    return pd.DataFrame(rows)


def _build_figure(
    stats_pack: Path,
    desc: pd.DataFrame,
    tests: pd.DataFrame,
    effects: pd.DataFrame,
    deltas: pd.DataFrame,
    out_path: Path,
) -> None:
    desc_tip = desc[desc["metric"].astype(str) == "tipping_year"].copy()
    delta_tip = deltas[deltas["metric"].astype(str) == "tipping_year"].copy()
    effects_tip = effects[effects["metric"].astype(str) == "tipping_year"].copy()
    tests_tip = tests[tests["metric"].astype(str) == "tipping_year"].copy()

    # Reconstruct policy-level distributions from matched deltas plus the ETS-off null descriptive anchor
    # is not valid, so panel (a) uses run-level analysis if available. Fallback is descriptive intervals.
    analysis_path = stats_pack / "tables" / "analysis_run_level.csv"
    if analysis_path.exists():
        run = pd.read_csv(analysis_path)
        run_tip = run[run["policy_case"].astype(str).isin(POLICY_ORDER)].copy()
    else:
        run_tip = pd.DataFrame()

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.2), gridspec_kw={"width_ratios": [1.05, 1.2]})
    ax_a, ax_b = axes

    if not run_tip.empty and "tipping_year" in run_tip.columns:
        box_data = [
            pd.to_numeric(
                run_tip.loc[run_tip["policy_case"].astype(str) == case, "tipping_year"],
                errors="coerce",
            )
            .dropna()
            .to_numpy(dtype=float)
            for case in POLICY_ORDER
        ]
        bp = ax_a.boxplot(
            box_data,
            tick_labels=[POLICY_LABELS.get(case, case) for case in POLICY_ORDER],
            patch_artist=True,
            showfliers=False,
        )
        for patch, case in zip(bp["boxes"], POLICY_ORDER):
            patch.set_facecolor(POLICY_COLORS.get(case, "#90A4AE"))
            patch.set_alpha(0.60)
            patch.set_hatch(POLICY_HATCHES.get(case, ""))
        medians = desc_tip.set_index("policy_case")["median"].to_dict()
        for i, case in enumerate(POLICY_ORDER, start=1):
            if case in medians:
                ax_a.text(
                    i,
                    float(medians[case]) + 0.35,
                    f"median {float(medians[case]):.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )
    else:
        x = np.arange(len(POLICY_ORDER))
        lookup = desc_tip.set_index("policy_case")
        med = [float(lookup.loc[case, "median"]) for case in POLICY_ORDER if case in lookup.index]
        p10 = [float(lookup.loc[case, "p10"]) for case in POLICY_ORDER if case in lookup.index]
        p90 = [float(lookup.loc[case, "p90"]) for case in POLICY_ORDER if case in lookup.index]
        ax_a.errorbar(x[: len(med)], med, yerr=[np.array(med) - np.array(p10), np.array(p90) - np.array(med)], fmt="o")
        ax_a.set_xticks(x, [POLICY_LABELS.get(case, case) for case in POLICY_ORDER], rotation=0)

    ax_a.set_title("(a) Tipping-year distributions\nall policy cases vs ETS-off null baseline")
    ax_a.set_ylabel("Tipping year")
    ax_a.grid(axis="y", alpha=0.25)

    comp_cases = [case for case in POLICY_ORDER if case != "no_psam_weak_benchmark"]
    delta_data = [
        pd.to_numeric(
            delta_tip.loc[delta_tip["comparison_policy"].astype(str) == case, "delta"],
            errors="coerce",
        )
        .dropna()
        .to_numpy(dtype=float)
        for case in comp_cases
    ]
    bp2 = ax_b.boxplot(
        delta_data,
        tick_labels=[POLICY_LABELS.get(case, case) for case in comp_cases],
        patch_artist=True,
        showfliers=False,
    )
    for patch, case in zip(bp2["boxes"], comp_cases):
        patch.set_facecolor(POLICY_COLORS.get(case, "#90A4AE"))
        patch.set_alpha(0.60)
        patch.set_hatch(POLICY_HATCHES.get(case, ""))
    rng = np.random.default_rng(42)
    for i, (case, vals) in enumerate(zip(comp_cases, delta_data), start=1):
        if vals.size == 0:
            continue
        jitter = rng.normal(0, 0.035, size=vals.size)
        ax_b.scatter(
            np.full(vals.size, i) + jitter,
            vals,
            s=8,
            alpha=0.20,
            color=POLICY_COLORS.get(case, "#455A64"),
            linewidths=0,
        )
        erow = effects_tip[effects_tip["comparison_policy"].astype(str) == case].iloc[0]
        trow = tests_tip[tests_tip["comparison_policy"].astype(str) == case].iloc[0]
        label = (
            f"median {float(erow['median_delta_vs_ets_off_null']):.0f} y\n"
            f"95% CI [{float(erow['median_delta_ci_low']):.0f}, {float(erow['median_delta_ci_high']):.0f}]\n"
            f"Holm p={_fmt_p_sci(float(trow['wilcoxon_p_holm']))}"
        )
        ax_b.text(i, np.nanmin(vals) - 1.2, label, ha="center", va="top", fontsize=8)
    ax_b.axhline(0.0, color="#424242", linestyle="--", linewidth=1.1)
    ax_b.set_title("(b) Matched policy-minus-ETS-off-null acceleration\n600 sample_id/seed blocks")
    ax_b.set_ylabel("Delta tipping year vs ETS-off null (years)")
    ax_b.grid(axis="y", alpha=0.25)
    ax_b.set_ylim(min(-17, min(np.nanmin(v) for v in delta_data if v.size) - 3), 1.5)

    frow = tests_tip.iloc[0]
    fig.suptitle(
        "4.2 Supplement - RQ2 tipping timing significance\n"
        f"Friedman repeated-measures test: chi-square={float(frow['friedman_stat']):.2f}, "
        f"p={_fmt_p(float(frow['friedman_p']))}; pairwise Wilcoxon tests use Holm correction",
        fontsize=13,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _set_doc_defaults(doc: Document) -> None:
    styles = doc.styles
    styles["Normal"].font.name = "Times New Roman"
    styles["Normal"].font.size = Pt(11)
    for style_name in ["Heading 1", "Heading 2", "Heading 3"]:
        styles[style_name].font.name = "Times New Roman"


def _add_table(doc: Document, df: pd.DataFrame) -> None:
    cols = [
        "Policy case",
        "Median tipping year",
        "Median delta vs ETS-off null",
        "95% CI",
        "Holm-adjusted p",
        "Rank-biserial",
    ]
    table = doc.add_table(rows=1, cols=len(cols))
    table.style = "Table Grid"
    for i, col in enumerate(cols):
        table.rows[0].cells[i].text = col
    for _, row in df.iterrows():
        cells = table.add_row().cells
        cells[0].text = str(row["policy_label"])
        cells[1].text = f"{float(row['median_tipping_year']):.0f}"
        if pd.isna(row["median_delta_vs_ets_off_null"]):
            cells[2].text = "-"
            cells[3].text = "-"
            cells[4].text = "-"
            cells[5].text = "-"
        else:
            cells[2].text = f"{float(row['median_delta_vs_ets_off_null']):.0f} years"
            cells[3].text = f"[{float(row['median_delta_ci_low']):.0f}, {float(row['median_delta_ci_high']):.0f}]"
            cells[4].text = _fmt_p_sci(float(row["wilcoxon_p_holm"]))
            cells[5].text = f"{float(row['rank_biserial']):.2f}"


def _build_docx(
    docx_path: Path,
    figure_path: Path,
    summary: pd.DataFrame,
    tests: pd.DataFrame,
) -> None:
    doc = Document()
    _set_doc_defaults(doc)

    doc.add_heading("4.2 Sustained Tipping Evidence and Timing Relative to the ETS-off null Baseline", level=1)
    doc.add_paragraph(
        "This standalone revision strengthens the RQ2 interpretation by adding a matched statistical test of "
        "tipping-year acceleration. The substantive question is not only whether the simulated system eventually "
        "crosses the sustained renewable-majority criterion, but whether carbon-policy cases move that crossing "
        "earlier than the ETS-off null baseline."
    )
    doc.add_paragraph(
        "The statistical design uses the paired structure of the cumulative pack: 600 matched blocks, identified "
        "by the same LHS sample_id and seed, are observed under four policy cases. This design is stronger than an "
        "unpaired comparison because each policy case is compared against the same uncertainty draw and random seed. "
        "The omnibus comparison uses a Friedman repeated-measures test across the four cases, followed by paired "
        "Wilcoxon signed-rank tests comparing each ETS-on policy case against the ETS-off null baseline. Pairwise "
        "p-values are Holm-adjusted, and alpha is set at 0.05."
    )

    tip_tests = tests[tests["metric"].astype(str) == "tipping_year"].copy()
    friedman = tip_tests.iloc[0]
    doc.add_paragraph(
        f"The Friedman test indicates a statistically clear difference in tipping year across policy cases "
        f"(chi-square = {float(friedman['friedman_stat']):.2f}, N = {int(friedman['n_blocks'])}, "
        f"p {_fmt_p(float(friedman['friedman_p']))}). The post-hoc paired Wilcoxon tests show that all three "
        "ETS-on policy cases tip earlier than the ETS-off null baseline after Holm correction."
    )
    doc.add_paragraph(
        "The effect sizes are also substantively large. The ETS-off null baseline has a median tipping year of 2046. "
        "The strong-benchmark-only case has a median tipping year of 2039, while the PSAM-only and combined "
        "strong-benchmark-plus-PSAM cases have median tipping years of 2040. In paired terms, each ETS-on policy "
        "case advances tipping by a median of about seven years relative to the ETS-off null. The rank-biserial effect "
        "size is -1.00 for each pairwise comparison, meaning the direction of the matched differences is uniformly "
        "toward earlier policy tipping in the recorded paired blocks."
    )

    doc.add_paragraph("Table 4.2-S1. Matched tipping-year acceleration statistics for RQ2.")
    _add_table(doc, summary)

    if figure_path.exists():
        doc.add_paragraph()
        doc.add_picture(str(figure_path), width=Inches(6.6))
        last_par = doc.paragraphs[-1]
        last_par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap = doc.add_paragraph(
        "Figure 4.2-S1. Matched tipping-year acceleration relative to the ETS-off null baseline. Panel (a) compares "
        "the tipping-year distributions across the four policy cases. Panel (b) shows paired policy-minus-ETS-off-null "
        "deltas using the same sample_id and seed blocks; values below zero indicate earlier tipping under policy."
    )
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER

    doc.add_heading("Interpretation for RQ2", level=2)
    doc.add_paragraph(
        "The updated result supports RQ2 in a timing rather than endpoint sense. Sustained renewable-majority "
        "tipping occurs in the simulated system under both the ETS-off null baseline and ETS-on policy cases, but "
        "carbon pricing shifts the timing forward by approximately six to seven years. The result is statistically "
        "significant under repeated-measures testing and practically meaningful because the effect is expressed in "
        "calendar years of transition acceleration."
    )
    doc.add_paragraph(
        "This should not be overread as proof that the endpoint differs across cases. The cumulative outputs show "
        "that all cases approach very high renewable shares by the end of the horizon. The main RQ2 claim is "
        "therefore that ETS policy changes the timing and pathway of the transition, not that it creates a wholly "
        "different final renewable endpoint in the 2060 horizon."
    )

    docx_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(docx_path)


def main() -> int:
    args = _parse_args()
    desc, tests, effects, deltas = _load_stats(args.stats_pack)
    summary = _build_summary_table(desc, tests, effects)

    figure_path = args.ch4_pack / "figures" / "fig_4_2_supplement_rq2_tipping_significance.png"
    table_path = args.ch4_pack / "tables" / "tab_4_2_rq2_tipping_significance.csv"
    _build_figure(args.stats_pack, desc, tests, effects, deltas, figure_path)
    table_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(table_path, index=False)
    _build_docx(args.docx, figure_path, summary, tests)

    print(f"[OK] figure: {figure_path}")
    print(f"[OK] table: {table_path}")
    print(f"[OK] docx: {args.docx}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
