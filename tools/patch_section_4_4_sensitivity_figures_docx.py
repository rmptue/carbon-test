"""Append missing Section 4.4 sensitivity and interaction figures to a DOCX.

This is a no-rerun document patch. It uses existing figure artifacts from the
local slider campaigns and targeted interaction campaigns, then writes a new
Word document with embedded figures and thesis-ready captions.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DOCX = ROOT / "output" / "doc" / "Section_4_4_Policy_Lever_Decomposition_Sensitivity_v3.docx"
OUTPUT_DOCX = ROOT / "output" / "doc" / "Section_4_4_Policy_Lever_Decomposition_Sensitivity_v5_with_figures.docx"
INVENTORY_CSV = ROOT / "output" / "doc" / "Section_4_4_Sensitivity_Figure_Inventory_v5.csv"

BENCH_LOCAL = ROOT / "output" / "tipping-study" / "campaigns" / "campaign_20260501_002746" / "sensitivity"
PSAM_LOCAL = ROOT / "output" / "tipping-study" / "campaigns" / "campaign_20260501_212758" / "sensitivity"
BENCH_PHI = (
    ROOT
    / "output"
    / "tipping-study"
    / "campaigns"
    / "campaign_20260502_103710"
    / "sensitivity"
    / "interaction_benchmark_phi"
)
PHI_RHO = (
    ROOT
    / "output"
    / "tipping-study"
    / "campaigns"
    / "campaign_20260502_165902"
    / "sensitivity"
    / "interaction_phi_rho"
)


FIGURES: list[tuple[str, Path, str]] = [
    (
        "Figure 4.4-C",
        BENCH_LOCAL / "fig_sensitivity_tipping_year_vs_slider.png",
        "Local slider sensitivity for benchmark-only levers: tipping year. "
        "Across benchmark-tightening and auction-share levels under central uncertainty, the median tipping year remains fixed at 2045, so these sliders change pathway diagnostics more than tipping timing.",
    ),
    (
        "Figure 4.4-D",
        BENCH_LOCAL / "fig_sensitivity_re_gradient_pretip_vs_slider.png",
        "Local slider sensitivity for benchmark-only levers: pre-tipping renewable-share gradient. "
        "The pre-tipping renewable gradient is stable across benchmark-tightening levels, while the no-auction endpoint shows a distinct local response; this supports reading auction share as a market-allocation diagnostic, not as a simple transition-timing lever.",
    ),
    (
        "Figure 4.4-E",
        BENCH_LOCAL / "fig_sensitivity_carbon_price_trajectory_vs_slider.png",
        "Local slider sensitivity for benchmark-only levers: carbon-price trajectory. "
        "Benchmark tightening produces only small median carbon-price changes over the tested range, whereas auction-share settings alter the price path more visibly at the zero-auction endpoint.",
    ),
    (
        "Figure 4.4-F",
        BENCH_LOCAL / "fig_sensitivity_emission_cost_bsr_vs_slider.png",
        "Local slider sensitivity for benchmark-only levers: emissions, cost, and BSR diagnostics. "
        "The figure shows that benchmark tightening mainly shifts market-pressure variables slightly, while auction-share changes affect BSR and compliance-cost pathways without moving the tipping year.",
    ),
    (
        "Figure 4.4-G",
        BENCH_LOCAL / "fig_sensitivity_elasticity_heatmap.png",
        "Elasticity heatmap for benchmark-only local sliders. "
        "Near-zero elasticities for tipping year confirm timing stability; larger local elasticities appear in market-pressure and cost indicators, especially around auction-share changes.",
    ),
    (
        "Figure 4.4-H",
        PSAM_LOCAL / "fig_sensitivity_tipping_year_vs_slider.png",
        "Local slider sensitivity for PSAM-only levers: tipping year. "
        "Allowance cap share, phi, rho, and m_min all retain a median tipping year of 2045, indicating that the PSAM slider tests are best interpreted as mechanism diagnostics rather than timing accelerators.",
    ),
    (
        "Figure 4.4-I",
        PSAM_LOCAL / "fig_sensitivity_re_gradient_pretip_vs_slider.png",
        "Local slider sensitivity for PSAM-only levers: pre-tipping renewable-share gradient. "
        "The renewable-gradient response is small across phi, rho, and m_min, with cap-share variation carrying the more visible local signal.",
    ),
    (
        "Figure 4.4-J",
        PSAM_LOCAL / "fig_sensitivity_carbon_price_trajectory_vs_slider.png",
        "Local slider sensitivity for PSAM-only levers: carbon-price trajectory. "
        "Tighter allowance cap share raises the median carbon-price path, while phi, rho, and m_min remain comparatively flat in this central campaign state.",
    ),
    (
        "Figure 4.4-K",
        PSAM_LOCAL / "fig_sensitivity_emission_cost_bsr_vs_slider.png",
        "Local slider sensitivity for PSAM-only levers: emissions, cost, and BSR diagnostics. "
        "The cap-share slider is the clearest PSAM-side scarcity lever; rho is effectively inactive here, and phi or m_min only weakly shift market-pressure indicators.",
    ),
    (
        "Figure 4.4-L",
        PSAM_LOCAL / "fig_sensitivity_elasticity_heatmap.png",
        "Elasticity heatmap for PSAM-only local sliders. "
        "The heatmap summarizes the bounded local nature of the PSAM response: cap share has the largest visible elasticity, while rho has near-zero response across the tracked outcomes.",
    ),
    (
        "Figure 4.4-M",
        BENCH_PHI / "fig_interaction_factorial_response.png",
        "Targeted interaction response: benchmark tightening x PSAM phi. "
        "Low, high, and center combinations all retain the same median tipping year, while market-pressure indicators vary slightly; this points to weak local timing synergy in the combined policy package.",
    ),
    (
        "Figure 4.4-N",
        BENCH_PHI / "fig_interaction_outcome_heatmaps.png",
        "Targeted interaction surfaces: benchmark tightening x PSAM phi. "
        "The heatmaps show a nearly flat tipping-timing surface and modest variation in market-pressure outcomes, so the interaction is pathway-level rather than a strong transition-timing effect.",
    ),
    (
        "Figure 4.4-O",
        BENCH_PHI / "fig_interaction_contrast_summary.png",
        "Interaction contrast summary: benchmark tightening x PSAM phi. "
        "The HH - LH - HL + LL contrasts are centered close to zero for tipping year and most transition outcomes, confirming limited non-additivity in this central targeted design.",
    ),
    (
        "Figure 4.4-P",
        PHI_RHO / "fig_interaction_factorial_response.png",
        "Targeted interaction response: PSAM phi x PSAM rho. "
        "The response lines overlap almost completely across rho levels, and median tipping year remains fixed at 2045; phi can move small market-pressure diagnostics, but rho does not separate the trajectories.",
    ),
    (
        "Figure 4.4-Q",
        PHI_RHO / "fig_interaction_outcome_heatmaps.png",
        "Targeted interaction surfaces: PSAM phi x PSAM rho. "
        "The heatmaps show that low-rho and high-rho cells are effectively identical in the central state, implying that the minimum-adjustment-share rule is not binding in this local campaign.",
    ),
    (
        "Figure 4.4-R",
        PHI_RHO / "fig_interaction_contrast_summary.png",
        "Interaction contrast summary: PSAM phi x PSAM rho. "
        "All tracked interaction contrasts are zero, so the two PSAM settings do not jointly amplify or offset each other here; corridor design matters only when the relevant PSAM rule binds.",
    ),
]


def _add_caption(doc: Document, label: str, caption: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(f"{label}. {caption}")
    run.italic = True
    run.font.size = Pt(9)


def _add_source_note(doc: Document, path: Path) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(f"Source file: {path.relative_to(ROOT)}")
    run.font.size = Pt(8)
    run.italic = True


def _configure(doc: Document) -> None:
    for style_name in ["Normal", "Heading 1", "Heading 2", "Heading 3"]:
        if style_name in doc.styles:
            doc.styles[style_name].font.name = "Times New Roman"
            if style_name == "Normal":
                doc.styles[style_name].font.size = Pt(11)


def main() -> int:
    if not SOURCE_DOCX.exists():
        raise FileNotFoundError(SOURCE_DOCX)
    missing = [path for _, path, _ in FIGURES if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing figures:\n" + "\n".join(str(p) for p in missing))

    doc = Document(SOURCE_DOCX)
    _configure(doc)

    doc.add_page_break()
    doc.add_heading("Embedded figures for local slider and targeted interaction diagnostics", level=2)
    doc.add_paragraph(
        "The following figures were found in the tipping-study campaign outputs and are inserted here as the visual companion to the Section 4.4 sensitivity text. "
        "The local slider figures are one-factor-at-a-time central-uncertainty diagnostics; the targeted interaction figures are compact factorial checks for benchmark x phi and phi x rho."
    )

    inventory_rows = []
    for label, path, caption in FIGURES:
        doc.add_picture(str(path), width=Inches(6.35))
        last = doc.paragraphs[-1]
        last.alignment = WD_ALIGN_PARAGRAPH.CENTER
        _add_caption(doc, label, caption)
        _add_source_note(doc, path)
        inventory_rows.append(
            {
                "figure_label": label,
                "source_path": str(path.relative_to(ROOT)),
                "caption": caption,
            }
        )

    doc.save(OUTPUT_DOCX)
    pd.DataFrame(inventory_rows).to_csv(INVENTORY_CSV, index=False)
    print(f"[OK] Wrote {OUTPUT_DOCX}")
    print(f"[OK] Wrote {INVENTORY_CSV}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
