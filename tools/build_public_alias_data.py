"""Build public-safe aliases for plant and L3 machine identities.

This script rewrites the public data files in place and writes the private
reverse map under data_private/. Keep data_private/ out of GitHub.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import secrets
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import pandas as pd


READ_ENCODINGS = ("utf-8-sig", "utf-8", "cp1252", "latin-1")
ALIAS_COLUMNS = {
    "plant": ("Power Plant", "PPPowerPlantName"),
    "unit": ("L3 #Machine", "L3 Machine", "PPL3Machine"),
}
ALIAS_PREFIX = {"plant": "PLANT", "unit": "UNIT"}
ALIAS_RE = {
    "plant": re.compile(r"^PLANT-[0-9A-F]{10,20}$"),
    "unit": re.compile(r"^UNIT-[0-9A-F]{10,20}$"),
}


@dataclass(frozen=True)
class TargetFile:
    path: Path
    columns: dict[str, str]


TARGETS = (
    TargetFile(
        Path("data/data technology.csv"),
        {"Power Plant": "plant", "L3 #Machine": "unit", "L3 Machine": "unit"},
    ),
    TargetFile(
        Path("data/machine_outage_seed_base.csv"),
        {"PPPowerPlantName": "plant", "PPL3Machine": "unit"},
    ),
    TargetFile(
        Path("data/availability_variance_schedule.csv"),
        {"PPPowerPlantName": "plant", "PPL3Machine": "unit"},
    ),
)


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def read_csv_tolerant(path: Path) -> tuple[pd.DataFrame, str]:
    last_error: Exception | None = None
    for encoding in READ_ENCODINGS:
        try:
            return (
                pd.read_csv(
                    path,
                    dtype=str,
                    keep_default_na=False,
                    encoding=encoding,
                    low_memory=False,
                ),
                encoding,
            )
        except UnicodeDecodeError as exc:
            last_error = exc
    raise UnicodeDecodeError(
        "unknown",
        b"",
        0,
        1,
        f"Could not decode {path} with {READ_ENCODINGS}: {last_error}",
    )


def load_manifest(path: Path) -> dict[str, str]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    salt = secrets.token_hex(32)
    manifest = {
        "created_at": utc_now(),
        "salt": salt,
        "alias_policy": "salted_sha256_10_hex_public_aliases",
        "warning": "Private file. Do not publish.",
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def load_alias_map(path: Path) -> dict[tuple[str, str], str]:
    if not path.exists():
        return {}
    result: dict[tuple[str, str], str] = {}
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            alias_type = (row.get("alias_type") or "").strip()
            original = (row.get("original_value") or "").strip()
            alias = (row.get("alias_value") or "").strip()
            if alias_type and original and alias:
                result[(alias_type, original)] = alias
    return result


def write_alias_map(path: Path, aliases: dict[tuple[str, str], str]) -> None:
    rows = [
        {
            "alias_type": alias_type,
            "original_value": original,
            "alias_value": alias,
        }
        for (alias_type, original), alias in sorted(
            aliases.items(), key=lambda item: (item[0][0], item[1])
        )
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["alias_type", "original_value", "alias_value"]
        )
        writer.writeheader()
        writer.writerows(rows)


def make_alias(
    alias_type: str,
    original: str,
    salt: str,
    aliases: dict[tuple[str, str], str],
    used_aliases: set[str],
) -> str:
    key = (alias_type, original)
    if key in aliases:
        return aliases[key]
    digest = hashlib.sha256(
        f"{salt}\0{alias_type}\0{original}".encode("utf-8")
    ).hexdigest().upper()
    prefix = ALIAS_PREFIX[alias_type]
    for width in (10, 12, 14, 16, 20):
        candidate = f"{prefix}-{digest[:width]}"
        if candidate not in used_aliases:
            aliases[key] = candidate
            used_aliases.add(candidate)
            return candidate
    raise RuntimeError(f"Alias collision for {alias_type}: {original!r}")


def iter_originals(root: Path) -> Iterable[tuple[str, str]]:
    for target in TARGETS:
        path = root / target.path
        if not path.exists():
            continue
        df, _encoding = read_csv_tolerant(path)
        for column, alias_type in target.columns.items():
            if column not in df.columns:
                continue
            values = df[column].fillna("").astype(str).str.strip()
            for value in values[values != ""].drop_duplicates().tolist():
                if ALIAS_RE[alias_type].match(value):
                    continue
                yield alias_type, value


def rewrite_files(root: Path, aliases: dict[tuple[str, str], str]) -> list[dict[str, object]]:
    summaries: list[dict[str, object]] = []
    for target in TARGETS:
        path = root / target.path
        if not path.exists():
            summaries.append({"file": str(target.path), "status": "missing"})
            continue
        df, encoding = read_csv_tolerant(path)
        changed_cells = 0
        for column, alias_type in target.columns.items():
            if column not in df.columns:
                continue

            def replace(value: object) -> str:
                nonlocal changed_cells
                text = str(value or "").strip()
                if not text or ALIAS_RE[alias_type].match(text):
                    return text
                alias = aliases.get((alias_type, text))
                if not alias:
                    raise KeyError(f"Missing alias for {alias_type}: {text!r}")
                changed_cells += 1
                return alias

            df[column] = df[column].map(replace)
        df.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")
        summaries.append(
            {
                "file": str(target.path),
                "status": "rewritten",
                "input_encoding": encoding,
                "rows": int(len(df)),
                "changed_cells": int(changed_cells),
            }
        )
    return summaries


def verify_public_files(root: Path) -> list[str]:
    problems: list[str] = []
    for target in TARGETS:
        path = root / target.path
        if not path.exists():
            continue
        df, _encoding = read_csv_tolerant(path)
        for column, alias_type in target.columns.items():
            if column not in df.columns:
                continue
            values = df[column].fillna("").astype(str).str.strip()
            bad = sorted(
                {
                    value
                    for value in values.tolist()
                    if value and not ALIAS_RE[alias_type].match(value)
                }
            )
            if bad:
                problems.append(
                    f"{target.path}:{column} has non-aliased values: {bad[:5]}"
                )
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Pseudonymize public plant and L3 machine identities."
    )
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--private-dir", type=Path, default=Path("data_private"))
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    root = args.root.resolve()
    private_dir = (root / args.private_dir).resolve()
    alias_map_path = private_dir / "identity_alias_map.csv"
    manifest_path = private_dir / "identity_alias_manifest.json"

    if args.verify_only:
        problems = verify_public_files(root)
        if problems:
            for problem in problems:
                print(problem)
            return 1
        print("Public identity alias verification passed.")
        return 0

    manifest = load_manifest(manifest_path)
    salt = str(manifest["salt"])
    aliases = load_alias_map(alias_map_path)
    used_aliases = set(aliases.values())
    originals = list(iter_originals(root))
    for alias_type, original in originals:
        make_alias(alias_type, original, salt, aliases, used_aliases)
    write_alias_map(alias_map_path, aliases)
    summaries = rewrite_files(root, aliases)
    problems = verify_public_files(root)
    summary = {
        "generated_at": utc_now(),
        "alias_map": str(alias_map_path),
        "plant_aliases": sum(1 for key in aliases if key[0] == "plant"),
        "unit_aliases": sum(1 for key in aliases if key[0] == "unit"),
        "files": summaries,
        "verification": "passed" if not problems else "failed",
    }
    (private_dir / "identity_alias_run_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    if problems:
        for problem in problems:
            print(problem)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
