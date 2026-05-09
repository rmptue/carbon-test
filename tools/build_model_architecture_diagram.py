"""Build a formal flowchart architecture schematic for CarbonTippingABM.

This version uses conventional flowchart shapes:
- parallelograms for external evidence/control inputs,
- rounded rectangles for model processes/modules,
- database cylinders for stored outputs,
- thin orthogonal connectors for readable flow.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle


OUT_DIR = Path("output/doc")
PNG_OUT = OUT_DIR / "fig_model_architecture_abm_schematic.png"
SVG_OUT = OUT_DIR / "fig_model_architecture_abm_schematic.svg"
NOTES_OUT = OUT_DIR / "fig_model_architecture_abm_schematic_notes.md"

COLORS = {
    "ink": "#14213D",
    "muted": "#536171",
    "border": "#CDD6E0",
    "input_fill": "#F7F9FB",
    "input_edge": "#6F7D89",
    "dashboard_fill": "#FFF7E8",
    "dashboard_edge": "#B7791F",
    "agent_fill": "#EAF3FF",
    "agent_edge": "#2B6CB0",
    "physical_fill": "#EAF7EF",
    "physical_edge": "#2F855A",
    "policy_fill": "#FFF2CC",
    "policy_edge": "#B7791F",
    "output_fill": "#F2EAFE",
    "output_edge": "#7B3FA1",
    "db_fill": "#EEF4FF",
    "db_edge": "#4A6FA5",
    "black": "#222222",
    "blue": "#1F77B4",
    "gold": "#B7791F",
    "green": "#2F855A",
    "purple": "#7B3FA1",
    "grey": "#697783",
}


def draw_text_lines(
    ax: plt.Axes,
    x: float,
    y: float,
    lines: Sequence[str],
    *,
    size: float,
    color: str,
    weight: str = "normal",
    style: str = "normal",
    line_gap: float = 0.013,
    ha: str = "center",
) -> None:
    n = len(lines)
    y0 = y + (n - 1) * line_gap / 2
    for i, line in enumerate(lines):
        ax.text(
            x,
            y0 - i * line_gap,
            line,
            ha=ha,
            va="center",
            fontsize=size,
            color=color,
            fontweight=weight,
            fontstyle=style,
            zorder=10,
        )


def process_node(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: Sequence[str],
    *,
    fc: str,
    ec: str,
    title_size: float = 4.7,
    sub_size: float = 3.85,
    italic: bool = False,
) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.006,rounding_size=0.009",
            facecolor=fc,
            edgecolor=ec,
            linewidth=0.85,
            zorder=5,
        )
    )
    ax.text(
        x + w / 2,
        y + h * 0.66,
        title,
        ha="center",
        va="center",
        fontsize=title_size,
        color=COLORS["ink"],
        fontweight="bold",
        fontstyle="italic" if italic else "normal",
        zorder=10,
    )
    draw_text_lines(
        ax,
        x + w / 2,
        y + h * 0.33,
        subtitle,
        size=sub_size,
        color=COLORS["muted"],
        line_gap=0.011,
    )


def input_node(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: Sequence[str],
    *,
    fc: str = COLORS["input_fill"],
    ec: str = COLORS["input_edge"],
    skew: float = 0.014,
) -> None:
    pts = [(x + skew, y), (x + w, y), (x + w - skew, y + h), (x, y + h)]
    ax.add_patch(Polygon(pts, closed=True, facecolor=fc, edgecolor=ec, linewidth=0.85, zorder=5))
    ax.text(
        x + w / 2,
        y + h * 0.64,
        title,
        ha="center",
        va="center",
        fontsize=4.55,
        color=COLORS["ink"],
        fontweight="bold",
        zorder=10,
    )
    draw_text_lines(ax, x + w / 2, y + h * 0.33, subtitle, size=3.75, color=COLORS["muted"], line_gap=0.010)


def database_node(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: Sequence[str],
) -> None:
    ell_h = h * 0.23
    ax.add_patch(Rectangle((x, y + ell_h / 2), w, h - ell_h, facecolor=COLORS["db_fill"], edgecolor=COLORS["db_edge"], linewidth=0.85, zorder=5))
    ax.add_patch(Ellipse((x + w / 2, y + h - ell_h / 2), w, ell_h, facecolor=COLORS["db_fill"], edgecolor=COLORS["db_edge"], linewidth=0.85, zorder=6))
    ax.add_patch(Ellipse((x + w / 2, y + ell_h / 2), w, ell_h, facecolor=COLORS["db_fill"], edgecolor=COLORS["db_edge"], linewidth=0.85, zorder=4))
    ax.text(x + w / 2, y + h * 0.62, title, ha="center", va="center", fontsize=4.55, fontweight="bold", color=COLORS["ink"], zorder=10)
    draw_text_lines(ax, x + w / 2, y + h * 0.33, subtitle, size=3.65, color=COLORS["muted"], line_gap=0.010)


def group_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    *,
    fc: str,
    ec: str,
    hatch: str | None = None,
) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.008,rounding_size=0.012",
            facecolor=fc,
            edgecolor=ec,
            linewidth=0.85,
            hatch=hatch,
            alpha=0.13,
            zorder=0,
        )
    )
    ax.text(
        x + 0.012,
        y + h - 0.014,
        title,
        ha="left",
        va="top",
        fontsize=5.5,
        fontweight="bold",
        color=ec,
        bbox=dict(boxstyle="round,pad=0.08", facecolor="white", edgecolor="none", alpha=0.92),
        zorder=12,
    )


def orth_arrow(
    ax: plt.Axes,
    points: Iterable[tuple[float, float]],
    *,
    color: str,
    lw: float = 0.75,
    style: str = "-",
    ms: float = 6.8,
    z: int = 3,
) -> None:
    pts = list(points)
    if len(pts) < 2:
        return
    # Guarantee a true elbow connector: avoid diagonal final segments.
    prev = pts[-2]
    end = pts[-1]
    if prev[0] != end[0] and prev[1] != end[1]:
        pts.insert(-1, (end[0], prev[1]))
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, linestyle=style, zorder=z)
    ax.add_patch(
        FancyArrowPatch(
            pts[-2],
            pts[-1],
            arrowstyle="-|>",
            mutation_scale=ms,
            linewidth=lw,
            linestyle=style,
            color=color,
            connectionstyle="arc3,rad=0",
            zorder=z,
        )
    )


def legend(ax: plt.Axes) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (0.055, 0.032),
            0.890,
            0.066,
            boxstyle="round,pad=0.006,rounding_size=0.006",
            facecolor="white",
            edgecolor=COLORS["border"],
            linewidth=0.65,
            zorder=5,
        )
    )
    ax.text(0.070, 0.081, "Legend", ha="left", va="center", fontsize=5.35, fontweight="bold", color=COLORS["ink"], zorder=10)
    entries = [
        ("operational sequence", COLORS["black"], "-"),
        ("measured data", COLORS["blue"], "--"),
        ("policy / price signal", COLORS["gold"], ":"),
        ("endogenous feedback", COLORS["green"], "-."),
        ("tipping evaluation", COLORS["purple"], "--"),
        ("evidence or control input", COLORS["grey"], "-"),
    ]
    for i, (txt, color, style) in enumerate(entries):
        col = i % 3
        row = i // 3
        x = 0.070 + col * 0.295
        y = 0.061 - row * 0.021
        ax.plot([x, x + 0.036], [y, y], color=color, lw=0.8, linestyle=style, zorder=10)
        ax.text(x + 0.043, y, txt, ha="left", va="center", fontsize=4.45, color=COLORS["ink"], zorder=10)


def build_figure() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mpl.rcParams["svg.fonttype"] = "none"
    mpl.rcParams["font.family"] = "DejaVu Sans"

    fig, ax = plt.subplots(figsize=(7.8, 5.4), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.add_patch(
        FancyBboxPatch(
            (0.020, 0.020),
            0.960,
            0.960,
            boxstyle="round,pad=0.008,rounding_size=0.012",
            facecolor="white",
            edgecolor=COLORS["border"],
            linewidth=0.7,
            zorder=-1,
        )
    )
    ax.text(0.500, 0.958, "Formal Architecture of CarbonTippingABM", ha="center", va="center", fontsize=10.3, fontweight="bold", color=COLORS["ink"])
    ax.text(0.500, 0.932, "Evidence, dashboard controls, agents, modules, stored outputs, and feedbacks in the annual ABM workflow", ha="center", va="center", fontsize=5.4, color=COLORS["muted"])

    # Formal zones.
    group_box(ax, 0.050, 0.160, 0.175, 0.705, "External evidence", fc=COLORS["input_fill"], ec=COLORS["input_edge"])
    group_box(ax, 0.255, 0.765, 0.690, 0.110, "Experiment control layer", fc=COLORS["dashboard_fill"], ec=COLORS["dashboard_edge"], hatch="..")
    group_box(ax, 0.255, 0.555, 0.310, 0.180, "Agent state layer", fc=COLORS["agent_fill"], ec=COLORS["agent_edge"], hatch="///")
    group_box(ax, 0.600, 0.555, 0.345, 0.180, "Policy and carbon module", fc=COLORS["policy_fill"], ec=COLORS["policy_edge"], hatch="..")
    group_box(ax, 0.255, 0.320, 0.690, 0.185, "Physical power-system module", fc=COLORS["physical_fill"], ec=COLORS["physical_edge"], hatch="\\\\")
    group_box(ax, 0.255, 0.125, 0.690, 0.150, "Outputs and evaluation", fc=COLORS["output_fill"], ec=COLORS["output_edge"], hatch="xx")

    # External evidence.
    input_node(ax, 0.070, 0.785, 0.135, 0.056, "Planning & demand", ["RUPTL; regional", "load drivers"])
    input_node(ax, 0.070, 0.692, 0.135, 0.056, "Fleet & technology", ["plants; costs; CF", "emission factors"])
    input_node(ax, 0.070, 0.599, 0.135, 0.056, "ETS rules", ["benchmark;", "allocation; PSAM"])
    input_node(ax, 0.070, 0.506, 0.135, 0.056, "Interviews", ["operator heuristics", "bounded rationality"])
    input_node(ax, 0.070, 0.413, 0.135, 0.056, "Experiment design", ["LHS; seeds", "ETS ON/OFF"])
    input_node(ax, 0.070, 0.320, 0.135, 0.056, "Validation anchors", ["stylized facts", "reliability checks"])

    # Dashboard/control layer.
    input_node(ax, 0.285, 0.805, 0.175, 0.050, "Live dashboard", ["scenario, tipping", "slider campaigns"], fc="white", ec=COLORS["dashboard_edge"])
    process_node(ax, 0.505, 0.805, 0.170, 0.050, "Run configuration", ["policy case; ETS mode", "uncertainty; seeds"], fc="white", ec=COLORS["dashboard_edge"], title_size=4.55, sub_size=3.6)
    process_node(ax, 0.715, 0.805, 0.170, 0.050, "Batch runner", ["normal run; tipping", "sensitivity campaign"], fc="white", ec=COLORS["dashboard_edge"], title_size=4.55, sub_size=3.6)

    # Agents.
    process_node(ax, 0.285, 0.660, 0.115, 0.050, "RegionAgent", ["demand; peak"], fc="white", ec=COLORS["agent_edge"], italic=True, title_size=4.35)
    process_node(ax, 0.420, 0.660, 0.115, 0.050, "TechnologyAgent", ["cost; CF; lifetime"], fc="white", ec=COLORS["agent_edge"], italic=True, title_size=4.15)
    process_node(ax, 0.285, 0.590, 0.250, 0.050, "PowerPlantAgent", ["owner; region; dispatch; compliance; age"], fc="white", ec=COLORS["agent_edge"], italic=True, title_size=4.45)

    # Policy/carbon.
    process_node(ax, 0.625, 0.660, 0.135, 0.050, "CarbonPolicyConfig", ["ETS mode", "benchmark; PSAM"], fc="white", ec=COLORS["policy_edge"], italic=True, title_size=4.15)
    process_node(ax, 0.790, 0.660, 0.135, 0.050, "CarbonMarketEngine", ["allocation; trade", "bank; penalty"], fc="white", ec=COLORS["policy_edge"], italic=True, title_size=4.05)
    process_node(ax, 0.635, 0.590, 0.125, 0.050, "Policy levers", ["tightening; auction", "corridor handles"], fc="white", ec=COLORS["policy_edge"], title_size=4.35)
    process_node(ax, 0.790, 0.590, 0.125, 0.050, "Compliance signals", ["price; cost", "saving; fund"], fc="white", ec=COLORS["policy_edge"], title_size=4.35)

    # Physical modules.
    px, py, pw, ph, gap = 0.285, 0.380, 0.112, 0.056, 0.019
    phys = [
        ("Demand/load", ["base; cycle", "peak"]),
        ("Dispatch LP", ["availability", "fuel; ToP"]),
        ("Emissions", ["generation x", "intensity"]),
        ("Build/retire", ["queue", "lifetime gate"]),
        ("Reliability", ["reserve margin", "N-1 proxy"]),
    ]
    phys_xy: list[tuple[float, float]] = []
    for i, (title, sub) in enumerate(phys):
        x = px + i * (pw + gap)
        phys_xy.append((x, py))
        process_node(ax, x, py, pw, ph, title, sub, fc="white", ec=COLORS["physical_edge"], title_size=4.05, sub_size=3.45)

    # Outputs and evaluation.
    database_node(ax, 0.290, 0.175, 0.120, 0.058, "Annual rows", ["generation; price", "emissions; RM"])
    database_node(ax, 0.445, 0.175, 0.120, 0.058, "Run summary", ["sample; seed", "policy outcome"])
    process_node(ax, 0.600, 0.175, 0.130, 0.058, "EOI metrics", ["AC/VAR; tau", "pre-max gate"], fc="white", ec=COLORS["output_edge"], title_size=4.15, sub_size=3.45)
    process_node(ax, 0.765, 0.175, 0.130, 0.058, "Tipping success", ["raw tipping x", "reliability_pass"], fc="white", ec=COLORS["output_edge"], title_size=4.15, sub_size=3.45)

    # Control layer flows.
    orth_arrow(ax, [(0.460, 0.830), (0.505, 0.830)], color=COLORS["grey"], lw=0.7)
    orth_arrow(ax, [(0.675, 0.830), (0.715, 0.830)], color=COLORS["grey"], lw=0.7)
    orth_arrow(ax, [(0.800, 0.805), (0.800, 0.735), (0.694, 0.710)], color=COLORS["grey"], lw=0.65)
    orth_arrow(ax, [(0.800, 0.805), (0.800, 0.540), (0.341, 0.436)], color=COLORS["grey"], lw=0.65)

    # Evidence inputs to their actual destinations.
    orth_arrow(ax, [(0.205, 0.813), (0.245, 0.813), (0.245, 0.685), (0.285, 0.685)], color=COLORS["grey"], lw=0.65)
    orth_arrow(ax, [(0.205, 0.720), (0.245, 0.720), (0.245, 0.685), (0.420, 0.685)], color=COLORS["grey"], lw=0.65)
    orth_arrow(ax, [(0.205, 0.627), (0.245, 0.627), (0.245, 0.830), (0.505, 0.830)], color=COLORS["grey"], lw=0.65)
    orth_arrow(ax, [(0.205, 0.534), (0.245, 0.534), (0.245, 0.615), (0.285, 0.615)], color=COLORS["grey"], lw=0.65)
    orth_arrow(ax, [(0.205, 0.441), (0.245, 0.441), (0.245, 0.830), (0.285, 0.830)], color=COLORS["grey"], lw=0.65)
    orth_arrow(ax, [(0.205, 0.348), (0.245, 0.348), (0.245, 0.204), (0.290, 0.204)], color=COLORS["grey"], lw=0.65)

    # Agent and policy internal links.
    orth_arrow(ax, [(0.343, 0.660), (0.343, 0.640)], color=COLORS["blue"], lw=0.7)
    orth_arrow(ax, [(0.478, 0.660), (0.478, 0.640)], color=COLORS["blue"], lw=0.7)
    orth_arrow(ax, [(0.693, 0.660), (0.693, 0.640)], color=COLORS["gold"], lw=0.7)
    orth_arrow(ax, [(0.760, 0.685), (0.790, 0.685)], color=COLORS["gold"], lw=0.7)
    orth_arrow(ax, [(0.760, 0.615), (0.790, 0.615)], color=COLORS["gold"], lw=0.7)

    # Core physical operational sequence.
    for (x1, y1), (x2, y2) in zip(phys_xy[:-1], phys_xy[1:]):
        orth_arrow(ax, [(x1 + pw, y1 + ph / 2), (x2, y2 + ph / 2)], color=COLORS["black"], lw=0.75)

    # Agent decisions into physical system.
    orth_arrow(ax, [(0.343, 0.590), (0.343, 0.436)], color=COLORS["blue"], lw=0.7)
    orth_arrow(ax, [(0.410, 0.590), (0.410, 0.465), (phys_xy[1][0] + pw / 2, 0.436)], color=COLORS["blue"], lw=0.7)
    orth_arrow(ax, [(0.535, 0.615), (0.555, 0.615), (0.555, 0.430), (phys_xy[3][0] + pw / 2, 0.436)], color=COLORS["blue"], lw=0.7)

    # Policy signals and measured emissions.
    orth_arrow(ax, [(0.853, 0.590), (0.853, 0.535), (phys_xy[1][0] + pw / 2, 0.436)], color=COLORS["gold"], lw=0.7, style=":")
    orth_arrow(ax, [(phys_xy[2][0] + pw / 2, 0.436), (phys_xy[2][0] + pw / 2, 0.530), (0.858, 0.530), (0.858, 0.660)], color=COLORS["blue"], lw=0.7, style="--")

    # Transition-fund/economic feedback to build-retire module.
    orth_arrow(ax, [(0.853, 0.590), (0.853, 0.505), (phys_xy[3][0] + pw / 2, 0.436)], color=COLORS["green"], lw=0.7, style="-.")

    # Physical outputs to databases/evaluation.
    orth_arrow(ax, [(phys_xy[2][0] + pw / 2, py), (phys_xy[2][0] + pw / 2, 0.265), (0.350, 0.233)], color=COLORS["black"], lw=0.7)
    orth_arrow(ax, [(phys_xy[4][0] + pw / 2, py), (phys_xy[4][0] + pw / 2, 0.265), (0.830, 0.233)], color=COLORS["purple"], lw=0.7, style="--")
    orth_arrow(ax, [(0.410, 0.204), (0.445, 0.204)], color=COLORS["blue"], lw=0.7, style="--")
    orth_arrow(ax, [(0.565, 0.204), (0.600, 0.204)], color=COLORS["purple"], lw=0.7, style="--")
    orth_arrow(ax, [(0.730, 0.204), (0.765, 0.204)], color=COLORS["purple"], lw=0.7, style="--")

    # Endogenous feedback routed under physical module and back to agents/build-retire.
    orth_arrow(ax, [(0.830, 0.175), (0.830, 0.120), (0.235, 0.120), (0.235, 0.615), (0.285, 0.615)], color=COLORS["green"], lw=0.7, style="-.")
    orth_arrow(ax, [(0.830, 0.175), (0.915, 0.175), (0.915, 0.408), (phys_xy[3][0] + pw, 0.408)], color=COLORS["green"], lw=0.7, style="-.")

    # Concise interpretive notes.
    ax.text(
        0.600,
        0.300,
        "ETS OFF disables carbon feedback, not the physical dispatch/expansion/reliability engine.",
        ha="center",
        va="center",
        fontsize=4.25,
        color=COLORS["ink"],
        bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor=COLORS["border"], linewidth=0.5),
        zorder=10,
    )
    ax.text(
        0.670,
        0.145,
        "EOI: Kendall-tau trend evidence + pre-max level gate against ETS-off null q95.",
        ha="center",
        va="center",
        fontsize=4.2,
        color=COLORS["ink"],
        zorder=10,
    )

    legend(ax)

    fig.savefig(PNG_OUT, dpi=300, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(SVG_OUT, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def write_notes() -> None:
    NOTES_OUT.write_text(
        """# Formal ABM Architecture Diagram Notes

Suggested caption:

> Formal architecture of CarbonTippingABM. External evidence and dashboard controls configure the annual ABM engine. Agent states, carbon-market rules, physical dispatch modules, and evaluation outputs exchange data through thin orthogonal connectors. Solid lines show operational sequence, dashed blue lines show measured data, dotted gold lines show policy or price signals, dash-dot green lines show endogenous feedback, and dashed purple lines show tipping evaluation.

Design choices:

- Parallelograms represent external documents, controls, and experiment inputs.
- Rounded rectangles represent active model processes and stateful agents.
- Database cylinders represent stored annual and run-level outputs.
- Text is intentionally short; the ODD documentation contains the full formulas and variable definitions.

Code/ODD mapping:

- Control layer: live dashboard, run configuration, and batch/tipping/sensitivity runner.
- Agents: RegionAgent, TechnologyAgent, PowerPlantAgent.
- Carbon module: CarbonPolicyConfig and CarbonMarketEngine.
- Physical module: demand/load, dispatch LP, emissions, build/retire, reliability.
- Outputs: annual rows, run summaries, EOI metrics, and reliability-gated tipping success.
""",
        encoding="utf-8",
    )


if __name__ == "__main__":
    build_figure()
    write_notes()
    print(f"Wrote {PNG_OUT}")
    print(f"Wrote {SVG_OUT}")
    print(f"Wrote {NOTES_OUT}")
