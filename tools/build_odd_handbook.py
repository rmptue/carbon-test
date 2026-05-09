"""Build the CarbonTippingABM integrated ODD handbook from section Markdown.

The source ODD sections are kept detailed, but publication wrapper text is
removed during the merge so the handbook reads as a single Version 1.0 thesis
appendix rather than a stack of working notes.

Usage:
    python tools/build_odd_handbook.py
    python tools/build_odd_handbook.py --clean-sources
"""

from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path


ODD_SOURCES: list[tuple[str, str]] = [
    ("ODD_FINAL_INCORPORATED_REPORT.md", "Part I - Integrated Executive ODD"),
    ("ODD_FULL_MODEL.md", "Part II - Full Model ODD"),
    ("ODD_CARBON_POLICY_POWER_MARKET_AND_FLOW.md", "Part III - Carbon Policy, Power Market, and Flow Logic"),
    ("ODD_GENERATION_EXPANSION_AND_RETIREMENT_LOGIC.md", "Part IV - Generation Expansion and Retirement Logic"),
    ("ODD_BEHAVIORAL_LEARNING_AND_METRICS.md", "Part V - Behavioral Learning and Metrics"),
    ("ODD_STATISTICAL_TIPPING_STUDY_AND_THESIS_GOALS.md", "Part VI - Statistical Tipping Study and Thesis Goals"),
    ("README_DASHBOARD.md", "Part VII - Dashboard Operations Guide"),
    ("LIBRARY_USAGE_AND_CREDITS.md", "Part VIII - Library Usage and Credits"),
]

OLD_FRAGMENT_NAMES = [
    "ODD_FULL_MODEL.md",
    "ODD_CARBON_POLICY_POWER_MARKET_AND_FLOW.md",
    "ODD_GENERATION_EXPANSION_AND_RETIREMENT_LOGIC.md",
    "ODD_BEHAVIORAL_LEARNING_AND_METRICS.md",
    "ODD_STATISTICAL_TIPPING_STUDY_AND_THESIS_GOALS.md",
    "ODD_FINAL_INCORPORATED_REPORT.md",
    "README_DASHBOARD.md",
    "LIBRARY_USAGE_AND_CREDITS.md",
]

OLD_FRAGMENT_STEMS = [
    name.removesuffix(".md") for name in OLD_FRAGMENT_NAMES
]

REMOVE_BOLD_BLOCKS = {
    "use this doc when",
    "related odd docs",
    "what changed in this revision",
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the integrated ODD Markdown and DOCX.")
    parser.add_argument(
        "--clean-sources",
        action="store_true",
        help="Also rewrite source section Markdown with the same publication cleanup.",
    )
    parser.add_argument(
        "--skip-docx",
        action="store_true",
        help="Write Markdown only and skip Pandoc DOCX generation.",
    )
    return parser.parse_args()


def _normalise_text(text: str) -> str:
    text = text.lstrip("\ufeff").replace("ï»¿", "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("Current Model Version", "Model Release")
    text = text.replace("Latest Build", "Model Release")
    text = text.replace("latest build", "thesis-release build")
    text = text.replace("current workspace code", "thesis-release code")
    text = text.replace("Current workspace code", "Thesis-release code")
    text = text.replace("current implementation", "thesis-release implementation")
    text = text.replace("Current implementation", "Thesis-release implementation")
    text = text.replace("Inventory basis for this revision:", "Inventory basis:")
    for name in OLD_FRAGMENT_NAMES:
        text = text.replace(f"`docs/{name}`", "this integrated ODD handbook")
        text = text.replace(f"`{name}`", "this integrated ODD handbook")
        text = text.replace(name, "this integrated ODD handbook")
    for stem in OLD_FRAGMENT_STEMS:
        text = text.replace(f"`{stem}`", "the integrated ODD handbook")
        text = text.replace(stem, "the integrated ODD handbook")
    text = text.replace("same definitions as this integrated ODD handbook", "the definitions in the terminology section")
    text = text.replace("defined in this integrated ODD handbook", "defined in the terminology section")
    return text


def _bold_label(line: str) -> str | None:
    match = re.match(r"^\s*\*\*([^*]+?)\*\*\s*:?\s*$", line)
    if not match:
        match = re.match(r"^\s*\*\*([^*]+?)\*\*\s*:.*$", line)
    if not match:
        return None
    return match.group(1).strip().rstrip(".").lower()


def _heading_level(line: str) -> int | None:
    match = re.match(r"^(#{1,6})\s+", line)
    return len(match.group(1)) if match else None


def _skip_bold_block(lines: list[str], start: int) -> int:
    i = start + 1
    while i < len(lines):
        line = lines[i]
        if _heading_level(line) is not None:
            break
        label = _bold_label(line)
        if label and label not in REMOVE_BOLD_BLOCKS:
            break
        i += 1
    while i < len(lines) and not lines[i].strip():
        i += 1
    return i


def _skip_heading_block(lines: list[str], start: int) -> int:
    level = _heading_level(lines[start])
    if level is None:
        return start + 1
    i = start + 1
    while i < len(lines):
        next_level = _heading_level(lines[i])
        if next_level is not None and next_level <= level:
            break
        i += 1
    while i < len(lines) and not lines[i].strip():
        i += 1
    return i


def _strip_leading_h1(md_text: str) -> str:
    lines = md_text.splitlines()
    while lines and not lines[0].strip():
        lines.pop(0)
    if lines and re.match(r"^#\s+", lines[0]):
        lines.pop(0)
    while lines and not lines[0].strip():
        lines.pop(0)
    return "\n".join(lines)


def _demote_headings(md_text: str) -> str:
    out_lines: list[str] = []
    for line in md_text.splitlines():
        match = re.match(r"^(#{1,6})(\s+.*)$", line)
        if match:
            level = min(6, len(match.group(1)) + 1)
            out_lines.append("#" * level + match.group(2))
        else:
            out_lines.append(line)
    return "\n".join(out_lines).strip()


def _clean_markdown(md_text: str, *, remove_lineage: bool = False, remove_terminology: bool = False) -> str:
    lines = _normalise_text(md_text).splitlines()
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        label = _bold_label(line)
        lower_label = label or ""
        heading = re.sub(r"\s+", " ", stripped.lower()).strip("# ")

        if lower_label in REMOVE_BOLD_BLOCKS:
            i = _skip_bold_block(lines, i)
            continue
        if remove_lineage and lower_label == "baseline lineage credit":
            i = _skip_bold_block(lines, i)
            continue
        if remove_lineage and "baseline lineage credit" in heading:
            i = _skip_heading_block(lines, i)
            continue
        if remove_terminology and "terminology lock" in heading:
            i = _skip_heading_block(lines, i)
            continue
        if re.match(r"^\s*\*\*(last updated|version coverage)\s*:", line, flags=re.IGNORECASE):
            i += 1
            continue
        if re.match(r"^\s*Last updated\s*:", line, flags=re.IGNORECASE):
            i += 1
            continue
        if re.match(r"^\s*_Source:\s*", line, flags=re.IGNORECASE):
            i += 1
            continue
        if "where variables are sourced in code" in line.lower():
            line = line.replace(" and where variables are sourced in code", "")
        out.append(line.rstrip())
        i += 1

    cleaned = "\n".join(out)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned


def _read_source(path: Path) -> str:
    return path.read_text(encoding="utf-8-sig")


def _write_if_changed(path: Path, text: str) -> None:
    old = path.read_text(encoding="utf-8-sig") if path.exists() else ""
    if old != text:
        path.write_text(text.rstrip() + "\n", encoding="utf-8")


def _extract_lineage_credit(docs_dir: Path) -> str:
    source = docs_dir / "ODD_FINAL_INCORPORATED_REPORT.md"
    if not source.exists():
        return ""
    lines = _normalise_text(_read_source(source)).splitlines()
    for index, line in enumerate(lines):
        heading = re.sub(r"\s+", " ", line.strip().lower()).strip("# ")
        label = _bold_label(line)
        if "baseline lineage credit" in heading or label == "baseline lineage credit":
            start = index + 1
            collected: list[str] = []
            while start < len(lines):
                next_line = lines[start]
                if _heading_level(next_line) is not None or _bold_label(next_line):
                    break
                if next_line.strip():
                    collected.append(next_line.rstrip())
                start += 1
            return "\n".join(collected).strip()
    return ""


def _integrated_preamble(docs_dir: Path) -> list[str]:
    lineage_credit = _extract_lineage_credit(docs_dir)
    return [
        "# Integrated ODD Handbook - CarbonTippingABM",
        "",
        "- **Author:** Anjar Adhiyoso",
        "- **Version:** 1.0",
        "- **Date:** 7 May 2026",
        "",
        "## Thesis Linkage",
        "",
        "This document is the separate technical ODD appendix referenced by Appendix C of the thesis dissertation by Anjar Adhiyoso. It documents the CarbonTippingABM model specification that supports the thesis methods and results chapters. The thesis presents the research questions, policy experiment design, interpretation, and dissertation argument; this ODD document provides the technical model description, assumptions, input and output traceability, validation artifacts, and reproducibility information.",
        "",
        "The public thesis-release repository is `https://github.com/anjarANU/CarbonTippingABM`, where this ODD, the reproducibility guide, and the model code are maintained together as the examination and publication record.",
        "",
        "CarbonTippingABM is documented using the ODD protocol tradition for agent-based and individual-based models. The document follows the core sequence of Overview, Design concepts, and Details, with additional thesis-specific material on validation, experiment interpretation, and software credits.",
        "",
        "## Version Statement",
        "",
        "This is the thesis-release Version 1.0 ODD documentation for CarbonTippingABM. The document is written as a first released model description rather than as a revision log. It is intended to be read as the technical model appendix accompanying the dissertation.",
        "",
        "## Baseline Lineage Credit",
        "",
        lineage_credit,
        "",
        "## Shared Terminology",
        "",
        "- `ETS ON`: carbon feedback channels active (`enable_carbon_market=True`).",
        "- `ETS OFF`: carbon feedback channels inactive (`enable_carbon_market=False`), while dispatch, expansion, and reliability still run.",
        "- Thesis ETS-off null convention: `no_psam_weak_benchmark` in `ETS OFF` (`ets0`) is the no-policy baseline.",
        "- `success_raw_tipping`: sustained renewable-threshold event before reliability screening.",
        "- `reliability_pass`: no reliability-matrix failure row after reserve-margin screening.",
        "- `success`: sustained tipping that also passes the reliability gate.",
        "- `calibration_basis = pre_max_ets_off_null_q95`: calibrated EOI threshold basis from the ETS-off null pre-transition maximum distribution.",
        "- `level_gate_basis = pre_max_scenario`: scenario-level gate evaluated on the same pre-transition maximum basis.",
        "",
    ]


def _build_integrated_markdown(docs_dir: Path) -> str:
    merged: list[str] = _integrated_preamble(docs_dir)
    for filename, part_title in ODD_SOURCES:
        source = docs_dir / filename
        if not source.exists():
            raise FileNotFoundError(f"Missing source file: {source}")
        raw = _read_source(source)
        content = _strip_leading_h1(raw)
        content = _clean_markdown(content, remove_lineage=True, remove_terminology=True)
        content = _demote_headings(content)
        merged.extend(
            [
                "\\newpage",
                "",
                f"# {part_title}",
                "",
                content,
                "",
            ]
        )
    return "\n".join(merged).rstrip() + "\n"


def _clean_source_files(docs_dir: Path) -> None:
    for filename, _part_title in ODD_SOURCES:
        source = docs_dir / filename
        if not source.exists():
            raise FileNotFoundError(f"Missing source file: {source}")
        raw = _read_source(source)
        cleaned = _clean_markdown(raw, remove_lineage=False, remove_terminology=False)
        _write_if_changed(source, cleaned)


def _write_docx(root: Path, md_path: Path, docx_path: Path) -> None:
    cmd = [
        "pandoc",
        str(md_path),
        "-o",
        str(docx_path),
        "--toc",
        "--toc-depth=3",
        "--from=markdown+tex_math_dollars+fenced_divs+pipe_tables",
    ]
    subprocess.run(cmd, check=True, cwd=str(root))


def main() -> None:
    args = _parse_args()
    root = Path(__file__).resolve().parents[1]
    docs_dir = root / "docs"
    md_path = docs_dir / "ODD_Integrated_Handbook.md"
    docx_path = docs_dir / "ODD_Integrated_Handbook.docx"

    if args.clean_sources:
        _clean_source_files(docs_dir)

    merged = _build_integrated_markdown(docs_dir)
    _write_if_changed(md_path, merged)

    if not args.skip_docx:
        _write_docx(root, md_path, docx_path)

    print(f"Wrote: {md_path}")
    if not args.skip_docx:
        print(f"Wrote: {docx_path}")


if __name__ == "__main__":
    main()
