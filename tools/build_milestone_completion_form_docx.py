"""Recreate the ANU milestone completion PDF as an editable DOCX form."""

from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION_START
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
SOURCE_PDF = Path(r"E:\Anjar\Downloads\Milestone Completion Form Mid-Year 2025.pdf")
OUT_DIR = ROOT / "output" / "doc"
DOCX_PATH = OUT_DIR / "Milestone_Completion_Form_Mid-Year_2025_editable.docx"


def _set_cell_border(cell, **kwargs: dict[str, str]) -> None:
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_borders = tc_pr.first_child_found_in("w:tcBorders")
    if tc_borders is None:
        tc_borders = OxmlElement("w:tcBorders")
        tc_pr.append(tc_borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        if edge not in kwargs:
            continue
        tag = "w:{}".format(edge)
        element = tc_borders.find(qn(tag))
        if element is None:
            element = OxmlElement(tag)
            tc_borders.append(element)
        for key, value in kwargs[edge].items():
            element.set(qn(f"w:{key}"), str(value))


def _hide_cell_borders(table) -> None:
    for row in table.rows:
        for cell in row.cells:
            _set_cell_border(
                cell,
                top={"val": "nil"},
                left={"val": "nil"},
                bottom={"val": "nil"},
                right={"val": "nil"},
            )


def _bottom_line(cell) -> None:
    _set_cell_border(
        cell,
        top={"val": "nil"},
        left={"val": "nil"},
        right={"val": "nil"},
        bottom={"val": "single", "sz": "8", "space": "0", "color": "000000"},
    )


def _set_width(cell, width_inches: float) -> None:
    cell.width = Inches(width_inches)
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_w = tc_pr.first_child_found_in("w:tcW")
    if tc_w is None:
        tc_w = OxmlElement("w:tcW")
        tc_pr.append(tc_w)
    tc_w.set(qn("w:w"), str(int(width_inches * 1440)))
    tc_w.set(qn("w:type"), "dxa")


def _set_paragraph_spacing(paragraph, before: int = 0, after: int = 0, line: float | None = None) -> None:
    paragraph.paragraph_format.space_before = Pt(before)
    paragraph.paragraph_format.space_after = Pt(after)
    if line is not None:
        paragraph.paragraph_format.line_spacing = line


def _normal_run(paragraph, text: str, bold: bool = False, italic: bool = False, size: int = 10):
    run = paragraph.add_run(text)
    run.bold = bold
    run.italic = italic
    run.font.name = "Arial"
    run.font.size = Pt(size)
    return run


def _add_editable_line_table(document: Document, rows: list[str]) -> None:
    table = document.add_table(rows=len(rows), cols=2)
    table.alignment = WD_TABLE_ALIGNMENT.LEFT
    _hide_cell_borders(table)
    for idx, label in enumerate(rows):
        label_cell = table.cell(idx, 0)
        line_cell = table.cell(idx, 1)
        _set_width(label_cell, 1.65)
        _set_width(line_cell, 4.7)
        label_cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.BOTTOM
        line_cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.BOTTOM
        paragraph = label_cell.paragraphs[0]
        _set_paragraph_spacing(paragraph, after=2)
        _normal_run(paragraph, label, size=10)
        line_paragraph = line_cell.paragraphs[0]
        _set_paragraph_spacing(line_paragraph, after=2)
        _normal_run(line_paragraph, " ", size=10)
        _bottom_line(line_cell)


def _add_signature_block(document: Document) -> None:
    table = document.add_table(rows=2, cols=4)
    table.alignment = WD_TABLE_ALIGNMENT.LEFT
    _hide_cell_borders(table)
    widths = [2.25, 2.15, 0.55, 1.15]
    labels = [
        ("Student's Signature:", "Date:"),
        ("Convener's or Supervisor's Signature:", "Date:"),
    ]
    for row_idx, (sig_label, date_label) in enumerate(labels):
        for col_idx, width in enumerate(widths):
            _set_width(table.cell(row_idx, col_idx), width)
            table.cell(row_idx, col_idx).vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.BOTTOM

        sig_label_para = table.cell(row_idx, 0).paragraphs[0]
        _set_paragraph_spacing(sig_label_para, after=3)
        _normal_run(sig_label_para, sig_label, size=9)

        sig_line_para = table.cell(row_idx, 1).paragraphs[0]
        _set_paragraph_spacing(sig_line_para, after=3)
        _normal_run(sig_line_para, " ", size=9)
        _bottom_line(table.cell(row_idx, 1))

        date_label_para = table.cell(row_idx, 2).paragraphs[0]
        _set_paragraph_spacing(date_label_para, after=3)
        _normal_run(date_label_para, date_label, size=9)

        date_line_para = table.cell(row_idx, 3).paragraphs[0]
        _set_paragraph_spacing(date_line_para, after=3)
        _normal_run(date_line_para, " ", size=9)
        _bottom_line(table.cell(row_idx, 3))


def _add_milestone(document: Document, number: int, text: str) -> None:
    paragraph = document.add_paragraph()
    _set_paragraph_spacing(paragraph, before=7, after=4, line=1.05)
    _normal_run(paragraph, f"{number}. ", bold=False, size=10)
    _normal_run(paragraph, text, size=10)
    _add_signature_block(document)


def build_docx() -> None:
    if not SOURCE_PDF.exists():
        raise FileNotFoundError(SOURCE_PDF)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    document = Document()
    section = document.sections[0]
    section.start_type = WD_SECTION_START.NEW_PAGE
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(0.65)
    section.bottom_margin = Inches(0.6)
    section.left_margin = Inches(0.85)
    section.right_margin = Inches(0.85)

    style = document.styles["Normal"]
    style.font.name = "Arial"
    style.font.size = Pt(10)

    header = section.header
    header_para = header.paragraphs[0]
    header_para.alignment = WD_ALIGN_PARAGRAPH.LEFT
    _set_paragraph_spacing(header_para, after=0)
    _normal_run(header_para, "ANU COLLEGE OF HEALTH AND MEDICINE\nANU COLLEGE OF SCIENCE", size=8)

    title = document.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _set_paragraph_spacing(title, before=52, after=2)
    _normal_run(title, "Milestone Completion Form", bold=True, size=12)

    subtitle = document.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _set_paragraph_spacing(subtitle, after=10)
    _normal_run(subtitle, "(Honours Mid-Year Commencement)", bold=True, size=10)

    intro = document.add_paragraph()
    _set_paragraph_spacing(intro, after=8, line=1.08)
    _normal_run(
        intro,
        "*To be completed by students undertaking Honours in CHM & COS prior to submission of the thesis. "
        "The form serves as an important checklist for the student, supervisor and Honours Convener to ensure "
        "that satisfactory progress is being made towards submission of the thesis. All four milestones should "
        "be signed off by the student and the supervisor and the completed form returned to the relevant Honours "
        "Convener by ",
        size=10,
    )
    _normal_run(intro, "5pm on Monday 11 May, 2026.", bold=True, size=10)
    _normal_run(
        intro,
        " Please note that no application for an extension will be considered unless the completed form is "
        "submitted by this time.",
        size=10,
    )

    _add_editable_line_table(
        document,
        ["Student Name:", "Uni ID:", "Honours Program:", "Honours Convener:", "Supervisor:"],
    )

    _add_milestone(document, 1, "Proposal seminar and/or research plan has been done.")
    _add_milestone(document, 2, "Mid course seminar and/or progress report has been done.")
    _add_milestone(
        document,
        3,
        "The scope of all major data collection/field work/experiments/calculations/background reading that "
        "are required for submission has been done. It is recommended that this should be signed off on or "
        "before Friday 24 April, 2026.",
    )
    _add_milestone(
        document,
        4,
        "A first draft of the thesis has been submitted to the supervisor and has been returned by the "
        "supervisor with comments. It is recommended that this should be signed off on or before Friday "
        "8 May, 2026.",
    )

    footnote = document.add_paragraph()
    _set_paragraph_spacing(footnote, before=8, after=0, line=1.0)
    _normal_run(
        footnote,
        "*Please note that the actual Milestone Completion Form used in each of the Honours programs may vary "
        "from that shown above. Please check with your respective Honours Convener.",
        italic=True,
        size=8,
    )

    document.save(DOCX_PATH)
    print(f"Wrote {DOCX_PATH}")


if __name__ == "__main__":
    build_docx()
