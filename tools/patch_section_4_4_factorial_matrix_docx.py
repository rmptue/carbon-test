"""Add targeted factorial designs to the Section 4.4 sensitivity matrix.

This patch updates the compact policy slider design table in the v5 Section
4.4 DOCX. It keeps the original file untouched and writes a new document with
two added rows for the benchmark x phi and phi x rho factorial tests.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DOCX = ROOT / "output" / "doc" / "Section_4_4_Policy_Lever_Decomposition_Sensitivity_v5_with_figures.docx"
OUTPUT_DOCX = (
    ROOT
    / "output"
    / "doc"
    / "Section_4_4_Policy_Lever_Decomposition_Sensitivity_v5_with_figures_factorial_matrix.docx"
)
MATRIX_CSV = ROOT / "output" / "doc" / "Section_4_4_Compact_Sensitivity_Design_With_Factorial_Matrix.csv"

BENCH_PHI_MATRIX = (
    ROOT
    / "output"
    / "tipping-study"
    / "campaigns"
    / "campaign_20260502_103710"
    / "sensitivity"
    / "interaction_benchmark_phi"
    / "interaction_design_matrix.csv"
)
PHI_RHO_MATRIX = (
    ROOT
    / "output"
    / "tipping-study"
    / "campaigns"
    / "campaign_20260502_165902"
    / "sensitivity"
    / "interaction_phi_rho"
    / "interaction_design_matrix.csv"
)


def _read_matrix(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def _fmt_pct(value: float) -> str:
    return f"{100.0 * float(value):.0f}%"


def _fmt_decimal(value: float) -> str:
    text = f"{float(value):.3f}"
    return text.rstrip("0").rstrip(".")


def _factorial_levels(df: pd.DataFrame) -> str:
    rows: list[str] = []
    for combo_id in ["LL", "LH", "HL", "HH", "C"]:
        row = df[df["combo_id"] == combo_id].iloc[0]
        factor_a = str(row["factor_a"])
        factor_b = str(row["factor_b"])
        a_value = float(row["factor_a_value"])
        b_value = float(row["factor_b_value"])
        if "benchmark" in factor_a:
            a_text = _fmt_pct(a_value)
        else:
            a_text = _fmt_decimal(a_value)
        if "benchmark" in factor_b:
            b_text = _fmt_pct(b_value)
        else:
            b_text = _fmt_decimal(b_value)
        rows.append(f"{combo_id}: {a_text} x {b_text}")
    return "; ".join(rows)


def _build_rows() -> list[list[str]]:
    bench_phi = _read_matrix(BENCH_PHI_MATRIX)
    phi_rho = _read_matrix(PHI_RHO_MATRIX)

    return [
        [
            "Strong benchmark + PSAM factorial",
            "Benchmark tightening x PSAM intake rate phi",
            _factorial_levels(bench_phi),
            "Center: 3% x 0.30",
            "5 seeds per combo",
            (
                "2 x 2 factorial plus center; interaction contrast HH - LH - HL + LL. "
                "Auction share fixed at 10%; rho fixed at 0.021; m_min fixed at 7.3 MtCO2; "
                "cap share fixed at 1.00; central uncertainty; ETS ON."
            ),
        ],
        [
            "Strong benchmark + PSAM factorial",
            "PSAM intake rate phi x minimum adjustment share rho",
            _factorial_levels(phi_rho),
            "Center: 0.30 x 0.021",
            "5 seeds per combo",
            (
                "2 x 2 factorial plus center; interaction contrast HH - LH - HL + LL. "
                "Benchmark tightening fixed at 2%; auction share fixed at 10%; "
                "m_min fixed at 7.3 MtCO2; cap share fixed at 1.00; central uncertainty; ETS ON."
            ),
        ],
    ]


def _copy_cell_format(source_cell, target_cell) -> None:
    target_props = target_cell._tc.get_or_add_tcPr()
    for child in list(target_props):
        target_props.remove(child)
    for child in source_cell._tc.get_or_add_tcPr():
        target_props.append(deepcopy(child))
    for paragraph in target_cell.paragraphs:
        paragraph.alignment = source_cell.paragraphs[0].alignment
        for run in paragraph.runs:
            run.font.name = source_cell.paragraphs[0].runs[0].font.name if source_cell.paragraphs[0].runs else None
            run.font.size = source_cell.paragraphs[0].runs[0].font.size if source_cell.paragraphs[0].runs else Pt(8)


def _set_cell_text(cell, text: str, font_size: int = 7) -> None:
    cell.text = ""
    paragraph = cell.paragraphs[0]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
    run = paragraph.add_run(text)
    run.font.size = Pt(font_size)


def _append_rows(table, rows: list[list[str]]) -> None:
    template_row = table.rows[-1]
    for row_values in rows:
        new_row = table.add_row()
        for col_idx, value in enumerate(row_values):
            _copy_cell_format(template_row.cells[col_idx], new_row.cells[col_idx])
            _set_cell_text(new_row.cells[col_idx], value, font_size=7)


def _export_matrix_csv(table, rows: list[list[str]]) -> None:
    existing_rows = []
    headers = [cell.text for cell in table.rows[0].cells]
    for row in table.rows[1:]:
        existing_rows.append([cell.text for cell in row.cells])
    all_rows = existing_rows + rows
    pd.DataFrame(all_rows, columns=headers).to_csv(MATRIX_CSV, index=False)


def main() -> None:
    if not SOURCE_DOCX.exists():
        raise FileNotFoundError(SOURCE_DOCX)
    doc = Document(SOURCE_DOCX)
    if not doc.tables:
        raise ValueError("No tables found in source DOCX")
    for paragraph in doc.paragraphs:
        if paragraph.text == (
            "The second layer of evidence comes from compact slider-sensitivity campaigns. These campaigns are "
            "deliberately narrower than the cumulative 600-run experiment. They hold the uncertainty inputs at "
            "their central values, vary one design parameter at a time, and repeat each factor level across five "
            "seeds. The purpose is diagnostic: to test whether the policy-lever interpretation changes when "
            "individual ETS settings move around their reference values. These campaigns should therefore be read "
            "as local design response tests, not as full statistical identification, full factorial interaction "
            "analysis, or replacement for the main uncertainty experiment."
        ):
            paragraph.text = (
                "The second layer of evidence comes from compact sensitivity campaigns. These campaigns are "
                "deliberately narrower than the cumulative 600-run experiment. They hold the uncertainty inputs at "
                "their central values, vary one local design parameter at a time, and repeat each factor level "
                "across five seeds. Two targeted factorial checks are then added for benchmark tightening x PSAM "
                "phi and PSAM phi x PSAM rho. The purpose is diagnostic: to test whether the policy-lever "
                "interpretation changes when individual ETS settings move around their reference values or when "
                "selected pairs are combined. These campaigns should therefore be read as local design response "
                "tests, not as full statistical identification or replacement for the main uncertainty experiment."
            )
        elif paragraph.text == (
            "Table 4.4-A. Compact slider-sensitivity design. Reference means the local design value used for "
            "interpretation; it is not the ETS-off null baseline."
        ):
            paragraph.text = (
                "Table 4.4-A. Compact policy-sensitivity design, including local one-factor slider sweeps and "
                "targeted factorial interaction checks. Reference means the local design value or center "
                "factorial cell used for interpretation; it is not the ETS-off null baseline."
            )
        elif paragraph.text == (
            "- The slider sensitivity campaigns are one-factor-at-a-time diagnostics under central uncertainty. "
            "They are not full factorial interaction tests and should not be used to replace the cumulative "
            "600-run policy comparison."
        ):
            paragraph.text = (
                "- The one-factor slider campaigns are central-uncertainty diagnostics, and the two factorial "
                "runs are targeted local interaction diagnostics. Neither should be used to replace the cumulative "
                "600-run policy comparison."
            )
    table = doc.tables[0]
    rows = _build_rows()
    _export_matrix_csv(table, rows)
    _append_rows(table, rows)

    # Add a compact note immediately after the design matrix by inserting a
    # paragraph after the first table XML element.
    note = doc.add_paragraph()
    note.add_run(
        "Note: The two factorial designs are targeted interaction diagnostics. "
        "They use low/high cells plus a center run, with the interaction contrast "
        "computed as HH - LH - HL + LL."
    ).font.size = Pt(8)
    table._tbl.addnext(note._p)

    doc.save(OUTPUT_DOCX)
    print(f"Wrote {OUTPUT_DOCX}")
    print(f"Wrote {MATRIX_CSV}")


if __name__ == "__main__":
    main()
