"""Build the annual process-flow schematic for CarbonTippingABM.

This diagram is a formalized version of the thesis prose describing the
within-year sequence: demand and dispatch, physical emissions, carbon-market
compliance, economic feedbacks, and system/tipping indicators.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


OUT_DIR = Path("output/doc")
PNG_OUT = OUT_DIR / "fig_annual_process_flow_schematic.png"
SVG_OUT = OUT_DIR / "fig_annual_process_flow_schematic.svg"
NOTES_OUT = OUT_DIR / "fig_annual_process_flow_schematic_notes.md"


COLORS = {
    "ink": "#14213D",
    "muted": "#4E5D6C",
    "grey": "#8A99A8",
    "flow": "#222222",
    "feedback": "#7B3FA1",
    "input": "#6C757D",
    "physical": "#DCEEFF",
    "physical_edge": "#2B6CB0",
    "emissions": "#E8F6EE",
    "emissions_edge": "#2E7D32",
    "carbon": "#FFF1D6",
    "carbon_edge": "#B7791F",
    "economic": "#F1E9FF",
    "economic_edge": "#7B3FA1",
    "indicator": "#EAF7EA",
    "indicator_edge": "#2F855A",
}


def add_step_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: list[str],
    face: str,
    edge: str,
) -> None:
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        linewidth=1.35,
        facecolor=face,
        edgecolor=edge,
        zorder=1,
    )
    ax.add_patch(box)
    ax.text(
        x + 0.018,
        y + h - 0.027,
        title,
        ha="left",
        va="top",
        fontsize=6.9,
        fontweight="bold",
        color=COLORS["ink"],
        zorder=3,
    )
    yy = y + h - 0.057
    for line in body:
        ax.text(
            x + 0.020,
            yy,
            line,
            ha="left",
            va="top",
            fontsize=5.05,
            color=COLORS["ink"],
            linespacing=1.08,
            zorder=3,
        )
        yy -= 0.022


def arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str = "#222222",
    lw: float = 1.6,
    linestyle: str = "-",
    rad: float = 0.0,
    label: str | None = None,
    label_xy: tuple[float, float] | None = None,
    mutation_scale: float = 10,
) -> None:
    patch = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=mutation_scale,
        linewidth=lw,
        linestyle=linestyle,
        color=color,
        connectionstyle=f"arc3,rad={rad}",
        zorder=2,
    )
    ax.add_patch(patch)
    if label and label_xy:
        ax.text(
            label_xy[0],
            label_xy[1],
            label,
            ha="center",
            va="center",
            fontsize=5.4,
            color=color,
            bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.84),
            zorder=4,
        )


def side_label(ax: plt.Axes, x: float, y: float, text: str, align: str, color: str) -> None:
    ax.text(
        x,
        y,
        text,
        ha=align,
        va="center",
        fontsize=5.65,
        color=color,
        linespacing=1.08,
        zorder=3,
    )


def add_legend(ax: plt.Axes) -> None:
    x0, y0 = 0.085, 0.033
    ax.text(x0, y0 + 0.052, "Legend", ha="left", va="center", fontsize=7.0, fontweight="bold", color=COLORS["ink"])
    entries = [
        ("Annual process flow", COLORS["flow"], "-", 2.0),
        ("Closed-loop feedback", COLORS["feedback"], "--", 1.8),
        ("Exogenous / stage input", COLORS["input"], "-", 1.2),
        ("Stage output", COLORS["muted"], "-", 1.2),
    ]
    for idx, (label, color, style, lw) in enumerate(entries):
        xx = x0 + (idx % 2) * 0.390
        yy = y0 + 0.026 - (idx // 2) * 0.031
        ax.plot([xx, xx + 0.050], [yy, yy], color=color, linestyle=style, lw=lw, solid_capstyle="round")
        ax.text(xx + 0.058, yy, label, ha="left", va="center", fontsize=5.75, color=COLORS["ink"])


def build_figure() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mpl.rcParams["svg.fonttype"] = "none"
    mpl.rcParams["font.family"] = "DejaVu Sans"

    fig, ax = plt.subplots(figsize=(6.6, 7.4), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.add_patch(
        FancyBboxPatch(
            (0.020, 0.020),
            0.960,
            0.960,
            boxstyle="round,pad=0.010,rounding_size=0.018",
            linewidth=0.8,
            edgecolor="#D4DCE5",
            facecolor="white",
            zorder=0,
        )
    )
    ax.text(
        0.500,
        0.958,
        "Within-Year Process Flow in CarbonTippingABM",
        ha="center",
        va="center",
        fontsize=12.0,
        fontweight="bold",
        color=COLORS["ink"],
    )
    ax.text(
        0.500,
        0.932,
        "How physical dispatch, emissions, carbon-market compliance, economic feedback, and tipping indicators interact",
        ha="center",
        va="center",
        fontsize=6.15,
        color=COLORS["muted"],
    )

    x, w, h = 0.265, 0.500, 0.118
    ys = [0.778, 0.628, 0.478, 0.328, 0.178]
    steps = [
        (
            "STEP 1 - Demand and Dispatch",
            [
                "Regional demand -> base/cycle/peak sessions",
                "Dispatch LP constrained by availability, fuel cost,",
                "technical limits, soft ToP, and adequacy",
            ],
            COLORS["physical"],
            COLORS["physical_edge"],
        ),
        (
            "STEP 2 - Physical Emissions",
            [
                "Operational emissions = dispatched generation",
                "x plant-specific emission intensity",
                "Physical result before compliance",
            ],
            COLORS["emissions"],
            COLORS["emissions_edge"],
        ),
        (
            "STEP 3 - Carbon Market Mechanism",
            [
                "Issue allowances from benchmark and policy settings",
                "Compare verified emissions with allowances/bank",
                "Trading, abatement, offsets, penalties, PSAM",
            ],
            COLORS["carbon"],
            COLORS["carbon_edge"],
        ),
        (
            "STEP 4 - Economic Feedback Signals",
            [
                "Compute profitability, compliance cost, revenues",
                "and carbon-related savings",
                "Update expectations from price/scarcity",
            ],
            COLORS["economic"],
            COLORS["economic_edge"],
        ),
        (
            "STEP 5 - System Indicators and Tipping",
            [
                "Record RE share, coal share, price, emissions",
                "BSR, reserve margin, EOI/Kendall tau, tipping year",
                "success = success_raw_tipping x reliability_pass",
            ],
            COLORS["indicator"],
            COLORS["indicator_edge"],
        ),
    ]

    for y, (title, body, face, edge) in zip(ys, steps):
        add_step_box(ax, x, y, w, h, title, body, face, edge)

    # Annual sequence arrows.
    for y1, y2 in zip(ys[:-1], ys[1:]):
        arrow(ax, (0.500, y1), (0.500, y2 + h), color=COLORS["flow"], lw=1.9, linestyle="-", mutation_scale=10)

    # Left inputs.
    side_label(ax, 0.090, 0.838, "Exogenous growth\ntrajectories", "left", COLORS["input"])
    side_label(ax, 0.090, 0.795, "Efficiency and\nstructural change", "left", COLORS["input"])
    arrow(ax, (0.235, 0.838), (x, 0.838), color=COLORS["input"], lw=1.15, linestyle="-", mutation_scale=8)
    arrow(ax, (0.235, 0.795), (x, 0.795), color=COLORS["input"], lw=1.15, linestyle="-", mutation_scale=8)

    side_label(ax, 0.090, 0.540, "Issued allowances\nBenchmark rules\nAllocation shares", "left", COLORS["input"])
    side_label(ax, 0.090, 0.493, "Verified emissions\nBanked permits", "left", COLORS["input"])
    arrow(ax, (0.235, 0.540), (x, 0.540), color=COLORS["input"], lw=1.15, linestyle="-", mutation_scale=8)
    arrow(ax, (0.235, 0.493), (x, 0.493), color=COLORS["input"], lw=1.15, linestyle="-", mutation_scale=8)

    side_label(ax, 0.090, 0.383, "Profitability\nCompliance costs\nCarbon revenues", "left", COLORS["input"])
    arrow(ax, (0.235, 0.383), (x, 0.383), color=COLORS["input"], lw=1.15, linestyle="-", mutation_scale=8)

    # Right outputs.
    side_label(ax, 0.795, 0.835, "Operational composition\nBaseline for emissions\nand economic outcomes", "left", COLORS["muted"])
    arrow(ax, (x + w, 0.835), (0.785, 0.835), color=COLORS["muted"], lw=1.15, linestyle="-", mutation_scale=8)

    side_label(ax, 0.795, 0.688, "Actual physical\nemissions", "left", COLORS["muted"])
    arrow(ax, (x + w, 0.688), (0.785, 0.688), color=COLORS["muted"], lw=1.15, linestyle="-", mutation_scale=8)

    side_label(ax, 0.795, 0.535, "Realized carbon\ncost or revenue", "left", COLORS["muted"])
    arrow(ax, (x + w, 0.535), (0.785, 0.535), color=COLORS["muted"], lw=1.15, linestyle="-", mutation_scale=8)

    side_label(ax, 0.795, 0.382, "Signals for future\noperations, abatement,\ninvestment, retirement", "left", COLORS["muted"])
    arrow(ax, (x + w, 0.382), (0.785, 0.382), color=COLORS["muted"], lw=1.15, linestyle="-", mutation_scale=8)

    side_label(ax, 0.795, 0.235, "Transition indicators\nReliability gate\nTipping evaluation", "left", COLORS["muted"])
    arrow(ax, (x + w, 0.235), (0.785, 0.235), color=COLORS["muted"], lw=1.15, linestyle="-", mutation_scale=8)

    # Closed-loop feedback path.
    # Closed-loop feedback path routed outside text-heavy boxes.
    arrow(ax, (x, ys[-1] + h * 0.50), (0.055, ys[-1] + h * 0.50), color=COLORS["feedback"], lw=1.4, linestyle="--", mutation_scale=8)
    arrow(ax, (0.055, ys[-1] + h * 0.50), (0.055, ys[0] + h * 0.80), color=COLORS["feedback"], lw=1.8, linestyle="--", mutation_scale=10)
    arrow(ax, (0.055, ys[0] + h * 0.80), (x, ys[0] + h * 0.80), color=COLORS["feedback"], lw=1.4, linestyle="--", mutation_scale=8)
    ax.text(
        0.034,
        0.535,
        "closed-loop\nfeedback path",
        ha="center",
        va="center",
        rotation=90,
        fontsize=6.2,
        fontweight="bold",
        color=COLORS["feedback"],
    )

    add_legend(ax)

    fig.savefig(PNG_OUT, dpi=300, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(SVG_OUT, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def write_notes() -> None:
    NOTES_OUT.write_text(
        """# Annual Process Flow Diagram Notes

Suggested caption:

> Within-year process flow of CarbonTippingABM. Each annual step begins with regional electricity demand and dispatch, then computes physical emissions, executes the carbon-market compliance mechanism, translates costs and revenues into economic feedback signals, and records system indicators used for tipping and reliability evaluation. Solid arrows show the annual sequence, grey arrows show stage inputs and outputs, and the dashed purple line shows closed-loop feedback into later decisions.

Thesis mapping:

- Step 1 corresponds to regional demand realization, session demand decomposition, and constrained dispatch.
- Step 2 separates physical emissions from policy compliance.
- Step 3 represents allocation, banking, trading, abatement, offsets, penalties, PSAM, and market clearing.
- Step 4 translates carbon-market and operational outcomes into profitability and bounded-expectation feedback.
- Step 5 records renewable share, carbon price dynamics, reserve margin, EOI/Kendall tau, tipping year, reliability_pass, and success.
""",
        encoding="utf-8",
    )


if __name__ == "__main__":
    build_figure()
    write_notes()
    print(f"Wrote {PNG_OUT}")
    print(f"Wrote {SVG_OUT}")
    print(f"Wrote {NOTES_OUT}")
