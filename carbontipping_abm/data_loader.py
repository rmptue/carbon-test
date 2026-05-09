"""Data loading helpers for CarbonTippingABM (Mesa scaffold).

Notes:
- This module normalizes CSV inputs into structured records used by the model.
- Region inputs are merged across multiple CSVs into one record per region.
- Power plants are expanded into per-year records to match the model's annual stock behavior.
"""

from __future__ import annotations

import ast
import csv
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Protocol, cast

from .tech_mapping import TECH_COLUMN_MAP

try:
    import pandas as pd  # type: ignore
except Exception:  # pragma: no cover
    pd = None


class _PandasModule(Protocol):
    def read_excel(self, path: Path) -> Any:
        ...

    def read_csv(self, path: Path, *, encoding: str, low_memory: bool) -> Any:
        ...


class _GeoPandasModule(Protocol):
    def read_file(self, path: Path) -> Any:
        ...


@dataclass(frozen=True)
class DataPaths:
    base_dir: Path

    @property
    def energy_prices(self) -> Path:
        return self.base_dir / "data energy prices.csv"

    @property
    def om_costs(self) -> Path:
        return self.base_dir / "data OM costs and growth.csv"

    @property
    def cap_emission_intensity(self) -> Path:
        return self.base_dir / "data cap emission intensity per type.csv"

    @property
    def mac_table(self) -> Path:
        return self.base_dir / "data MAC table.csv"

    @property
    def foreign_exchange_usd(self) -> Path:
        return self.base_dir / "data foreign exchange usd.csv"

    @property
    def power_plant_capacity(self) -> Path:
        csv_path = self.base_dir / "data power plant capacity.csv"
        if csv_path.exists():
            return csv_path
        xlsx_path = self.base_dir / "data power plant capacity.xlsx"
        if xlsx_path.exists():
            return xlsx_path
        return csv_path

    @property
    def regional_commercial_demand(self) -> Path:
        return self.base_dir / "data regional commercial demand.csv"

    @property
    def regional_residential_demand(self) -> Path:
        return self.base_dir / "data regional residential demand.csv"

    @property
    def regional_industrial_demand(self) -> Path:
        return self.base_dir / "data regional industrial demand.csv"

    @property
    def regional_public_demand(self) -> Path:
        return self.base_dir / "data regional public demand.csv"

    @property
    def regional_peak_load(self) -> Path:
        return self.base_dir / "data regional peak load.csv"

    @property
    def regional_emission(self) -> Path:
        return self.base_dir / "data regional emission.csv"

    @property
    def sectoral_demand_share(self) -> Path:
        return self.base_dir / "data sectoral demand share in 2010.csv"

    @property
    def technology(self) -> Path:
        return self.base_dir / "data technology.csv"

    @property
    def io_matrix(self) -> Path:
        return self.base_dir / "m input output 6.txt"

    @property
    def shapefile(self) -> Path:
        return self.base_dir / "map.shp"

    @property
    def carbon_credits(self) -> Path | None:
        candidates = [
            "data credits carbon .csv",
            "data carbon credits.csv",
            "data carbon credit.csv",
            "data carbon-credits.csv",
        ]
        for name in candidates:
            path = self.base_dir / name
            if path.exists():
                return path
        return None


def _read_csv(path: Path) -> Any:
    """Read tabular file as pandas DataFrame if available, else list of dicts."""
    if pd is not None:
        pd_mod = cast(_PandasModule, pd)
        if path.suffix.lower() in {".xlsx", ".xls"}:
            return pd_mod.read_excel(path)
        encodings = ("utf-8", "cp1252", "latin-1")
        last_error: Exception | None = None
        for enc in encodings:
            try:
                return pd_mod.read_csv(path, encoding=enc, low_memory=False)
            except Exception as exc:  # pragma: no cover
                last_error = exc
        if last_error is not None:
            raise last_error

    # Fallback: return list of dict rows
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_energy_prices(paths: DataPaths) -> Any:
    return _read_csv(paths.energy_prices)


def load_om_costs(paths: DataPaths) -> Any:
    return _read_csv(paths.om_costs)


def load_cap_emission_intensity(paths: DataPaths) -> Any:
    return _read_csv(paths.cap_emission_intensity)


def load_mac_table(paths: DataPaths) -> Any | None:
    path = paths.mac_table
    if not path.exists():
        return None
    return _read_csv(path)


def load_foreign_exchange_usd(paths: DataPaths) -> Any | None:
    path = paths.foreign_exchange_usd
    if not path.exists():
        return None
    return _read_csv(path)


def load_carbon_credits(paths: DataPaths) -> Any | None:
    path = paths.carbon_credits
    if path is None:
        return None
    return _read_csv(path)


def load_power_plants(paths: DataPaths) -> Any:
    return _read_csv(paths.power_plant_capacity)


def _resolve_technology_path(
    paths: DataPaths,
    *,
    tech_dataset: str,
    technology_csv_name: str | None,
) -> Path:
    if technology_csv_name:
        chosen = paths.base_dir / technology_csv_name
        if not chosen.exists():
            raise FileNotFoundError(
                f"Explicit technology CSV not found: {chosen}"
            )
        return chosen

    dataset = tech_dataset.strip().lower()
    default_2016 = paths.technology
    candidates_2020 = [
        paths.base_dir / "data technology 2020.csv",
        paths.base_dir / "data technology_2020.csv",
        paths.base_dir / "data technology-2020.csv",
        paths.base_dir / "data technology (2020).csv",
    ]

    if dataset == "2016":
        if not default_2016.exists():
            raise FileNotFoundError(f"2016 technology CSV not found: {default_2016}")
        return default_2016

    if dataset == "2020":
        for path in candidates_2020:
            if path.exists():
                return path
        raise FileNotFoundError(
            "tech_dataset='2020' selected but no 2020 technology CSV was found. "
            "Expected one of: data technology 2020.csv, data technology_2020.csv, "
            "data technology-2020.csv, data technology (2020).csv"
        )

    # auto: prefer 2020 if available, else fallback to 2016.
    for path in candidates_2020:
        if path.exists():
            return path
    if default_2016.exists():
        return default_2016
    raise FileNotFoundError("No technology CSV found in data directory")


def _table_columns(data: Any) -> List[str]:
    if hasattr(data, "columns"):
        return [str(c) for c in data.columns.tolist()]  # type: ignore[reportUnknownMemberType]
    rows = _iter_rows(data)
    first = next(iter(rows), None)
    if not isinstance(first, dict):
        return []
    return [str(k) for k in first.keys()]


def _validate_technology_table(data: Any, source_path: Path) -> Dict[str, Any]:
    required_any = [
        ("Code",),
        ("Owner code", "Owner Code"),
        ("Year", "Year Operating Date"),
        (" Capacity (Mwe) ",),
        ("Capacity factor (%)", "Capacity Factor (%)"),
        ("Overnight cost (USD/kW)", "Overnight cost (Rupiah/kW)"),
        ("OM cost (USD/MWh)", "OM cost (Rupiah/MWh)"),
        ("Minimum load (% capacity)",),
        ("Ramp time (%full load/min)",),
    ]
    cols = _table_columns(data)
    colset = set(cols)
    missing = [
        "/".join(group)
        for group in required_any
        if not any(candidate in colset for candidate in group)
    ]

    def _first_present(row: Dict[str, Any], keys: tuple[str, ...]) -> Any:
        for k in keys:
            if k in row:
                return row.get(k)
        return None

    rows = list(_iter_rows(data))
    years: List[int] = sorted(
        {
            _coerce_int(_first_present(r, ("Year", "Year Operating Date")))
            for r in rows
            if _coerce_int(_first_present(r, ("Year", "Year Operating Date"))) > 0
        }
    )
    codes: List[int] = sorted(
        {
            _coerce_int(r.get("Code"))
            for r in rows
            if _coerce_int(r.get("Code")) > 0
        }
    )
    owners: List[int] = sorted(
        {
            _coerce_int(r.get("Owner code") if "Owner code" in r else r.get("Owner Code"))
            for r in rows
            if _coerce_int(r.get("Owner code") if "Owner code" in r else r.get("Owner Code")) >= 0
        }
    )
    if missing:
        raise ValueError(
            f"Technology CSV validation failed for {source_path}: missing required columns {missing}"
        )
    if not rows:
        raise ValueError(f"Technology CSV validation failed for {source_path}: file has no rows")

    return {
        "source_file": str(source_path),
        "row_count": len(rows),
        "column_count": len(cols),
        "min_year": min(years) if years else None,
        "max_year": max(years) if years else None,
        "codes_present": codes,
        "owners_present": owners,
        "mapping_columns_covered": sum(1 for k in TECH_COLUMN_MAP if k in colset),
        "mapping_columns_total": len(TECH_COLUMN_MAP),
    }


def load_technology(
    paths: DataPaths,
    *,
    tech_dataset: str = "2016",
    technology_csv_name: str | None = None,
    strict_validation: bool = True,
) -> Dict[str, Any]:
    """Load selected technology table and attach validation/source metadata."""
    source = _resolve_technology_path(
        paths,
        tech_dataset=tech_dataset,
        technology_csv_name=technology_csv_name,
    )
    table = _read_csv(source)
    validation = _validate_technology_table(table, source)
    if strict_validation and validation.get("row_count", 0) <= 0:
        raise ValueError("Technology CSV validation failed: no usable rows")
    return {
        "table": table,
        "source_file": str(source),
        "validation": validation,
    }


def load_region_demands(paths: DataPaths) -> Dict[str, Any]:
    """Load demand-related CSVs as raw tables for later merging."""
    return {
        "commercial": _read_csv(paths.regional_commercial_demand),
        "residential": _read_csv(paths.regional_residential_demand),
        "industrial": _read_csv(paths.regional_industrial_demand),
        "public": _read_csv(paths.regional_public_demand),
        "peak": _read_csv(paths.regional_peak_load),
        "share": _read_csv(paths.sectoral_demand_share),
    }


def load_region_emission(paths: DataPaths) -> Any:
    return _read_csv(paths.regional_emission)


def load_industry_services_monetary(paths: DataPaths) -> Any | None:
    """Load optional monetary industry/services table if available."""
    candidates = [
        "data regional industry services monetary.csv",
        "data industry services monetary.csv",
        "data industry services value.csv",
    ]
    for name in candidates:
        path = paths.base_dir / name
        if path.exists():
            return _read_csv(path)
    return None


def load_io_matrix(paths: DataPaths) -> List[List[float]]:
    """Load IO matrix list literal (NetLogo matrix:from-row-list equivalent)."""
    text = paths.io_matrix.read_text(encoding="utf-8").strip()
    # NetLogo used matrix:from-row-list with a file-read result; assume a Python-literal list
    try:
        data = ast.literal_eval(text)
        return data
    except Exception:
        rows: List[List[float]] = []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            # Strip potential brackets and split on whitespace or tabs
            line = line.strip("[]")
            parts = [p for p in line.replace("\t", " ").split(" ") if p]
            try:
                rows.append([float(p) for p in parts])
            except ValueError as exc:
                raise ValueError("IO matrix file format not recognized") from exc
        if not rows:
            raise ValueError("IO matrix file format not recognized")
        return rows


def load_gis(paths: DataPaths) -> Any:
    """Load GIS shapefile (optional, requires geopandas)."""
    try:
        import geopandas as gpd  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise ImportError("geopandas is required for GIS loading") from exc

    gpd_mod = cast(_GeoPandasModule, gpd)
    return gpd_mod.read_file(paths.shapefile)


# ---- Region merge helpers ----

def _iter_rows(data: Any) -> Iterable[Dict[str, Any]]:
    if hasattr(data, "to_dict"):
        rows_any = data.to_dict(orient="records")  # type: ignore
        return cast(list[Dict[str, Any]], rows_any)
    if isinstance(data, list):
        return cast(list[Dict[str, Any]], data)
    raise TypeError("Unsupported data type for rows")


def _is_year_key(key: str) -> bool:
    return key.isdigit() and len(key) == 4


def _coerce_float(value: Any) -> float:
    if value is None:
        return 0.0
    if isinstance(value, (int, float)):
        if isinstance(value, float) and math.isnan(value):
            return 0.0
        return float(value)
    text = str(value).strip()
    if text == "":
        return 0.0
    text = text.replace(",", "")
    if text in {"-", "nan", "NaN", "None"}:
        return 0.0
    return float(text)


def _coerce_int(value: Any) -> int:
    if value is None:
        return 0
    if isinstance(value, (int, float)):
        if isinstance(value, float) and math.isnan(value):
            return 0
        return int(value)
    text = str(value).strip()
    if text == "":
        return 0
    text = text.replace(",", "")
    if text in {"-", "nan", "NaN", "None"}:
        return 0
    return int(float(text))


def _extract_year_series(row: Dict[str, Any]) -> Dict[int, float]:
    series: Dict[int, float] = {}
    for key, value in row.items():
        if _is_year_key(str(key)):
            series[int(key)] = _coerce_float(value)
    return series


def _norm_key(text: str) -> str:
    return "".join(ch.lower() for ch in str(text) if ch.isalnum())


def _row_get(row: Dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in row:
            return row.get(key)
    normalized = {_norm_key(k): v for k, v in row.items()}
    for key in keys:
        nkey = _norm_key(key)
        if nkey in normalized:
            return normalized[nkey]
    return None


def build_region_records(
    region_demands: Dict[str, Any],
    region_emission: Any,
    industry_services_monetary: Any | None = None,
) -> List[Dict[str, Any]]:
    """Merge regional demand/emission tables into one record per region."""
    region_map: Dict[int, Dict[str, Any]] = {}

    def ensure_region(code: int, name: str | None = None) -> Dict[str, Any]:
        if code not in region_map:
            region_map[code] = {
                "region_code": code,
                "region_name": name or "",
            }
        elif name and not region_map[code].get("region_name"):
            region_map[code]["region_name"] = name
        return region_map[code]

    def add_series(rows: Any, field: str) -> None:
        for row in _iter_rows(rows):
            code = _coerce_int(_row_get(row, "Region code", "Region Code", "region_code"))
            name = _row_get(row, "Region", "region")
            region = ensure_region(code, name)
            region[field] = _extract_year_series(row)

    def add_share(rows: Any) -> None:
        for row in _iter_rows(rows):
            code = _coerce_int(_row_get(row, "Region code", "Region Code", "region_code"))
            name = _row_get(row, "Region", "region")
            region = ensure_region(code, name)
            region["demand_share"] = {
                "households": _coerce_float(_row_get(row, "Households", "households")),
                "industry": _coerce_float(_row_get(row, "Industry", "industry")),
                "business": _coerce_float(_row_get(row, "Business", "business")),
                "public": _coerce_float(_row_get(row, "Public", "public")),
            }

    def add_industry_services(rows: Any) -> None:
        for row in _iter_rows(rows):
            code = _coerce_int(_row_get(row, "Region code", "Region Code", "region_code"))
            if code == 0:
                continue
            name = _row_get(row, "Region", "region")
            region = ensure_region(code, name)
            demand_label = str(_row_get(row, "Demand", "demand") or "").strip().lower()
            series = _extract_year_series(row)
            if not series:
                continue
            if "industry" in demand_label:
                region["industry_value"] = series
            elif (
                "service" in demand_label
                or "business" in demand_label
                or "commercial" in demand_label
            ):
                region["services_value"] = series

    add_series(region_demands["commercial"], "commercial_demand")
    add_series(region_demands["residential"], "residential_demand")
    add_series(region_demands["industrial"], "industrial_demand")
    add_series(region_demands["public"], "public_demand")
    add_series(region_demands["peak"], "peak_load")
    add_share(region_demands["share"])
    add_series(region_emission, "emission")
    if industry_services_monetary is not None:
        add_industry_services(industry_services_monetary)

    return [region_map[key] for key in sorted(region_map.keys())]


def load_all(
    paths: DataPaths,
    *,
    tech_dataset: str = "2016",
    technology_csv_name: str | None = None,
    strict_tech_validation: bool = True,
) -> Dict[str, Any]:
    """Read and normalize all model inputs into one payload consumed by model initialization."""
    region_demands = load_region_demands(paths)
    region_emission = load_region_emission(paths)
    industry_services_monetary = load_industry_services_monetary(paths)
    power_plants = build_power_plant_records(load_power_plants(paths))
    tech_payload = load_technology(
        paths,
        tech_dataset=tech_dataset,
        technology_csv_name=technology_csv_name,
        strict_validation=strict_tech_validation,
    )

    return {
        "energy_prices": load_energy_prices(paths),
        "om_costs": load_om_costs(paths),
        "cap_emission_intensity": load_cap_emission_intensity(paths),
        "mac_table": load_mac_table(paths),
        "carbon_credits": load_carbon_credits(paths),
        "foreign_exchange_usd": load_foreign_exchange_usd(paths),
        "technology": tech_payload["table"],
        "technology_source_file": tech_payload["source_file"],
        "technology_validation": tech_payload["validation"],
        "power_plants": expand_power_plants_by_year(power_plants),
        "region_demands": region_demands,
        "region_emission": region_emission,
        "regions": build_region_records(
            region_demands,
            region_emission,
            industry_services_monetary=industry_services_monetary,
        ),
        "industry_services_monetary": industry_services_monetary,
        "io_matrix": load_io_matrix(paths),
    }


def build_power_plant_records(rows: Any) -> List[Dict[str, Any]]:
    """Normalize power plant capacity CSV into per-row records with capacity series."""
    records: List[Dict[str, Any]] = []
    for row in _iter_rows(rows):
        capacity_series = _extract_year_series(row)
        tech_code_raw = _coerce_int(_row_get(row, "Tech code", "Tech Code", "tech_code"))
        # Keep compatibility with the 11-technology NetLogo indexing:
        # PLTMG is represented as gas dispatch bucket.
        tech_code = 3 if tech_code_raw == 12 else tech_code_raw
        records.append(
            {
                "region_code": _coerce_int(_row_get(row, "Region code", "Region Code", "region_code")),
                "region_name": _row_get(row, "Region", "region"),
                "tech_code": tech_code,
                "technology": _row_get(row, "Technology", "technology"),
                "owner_code": _coerce_int(_row_get(row, "Owner code", "Owner Code", "owner_code")),
                "owner_name": _row_get(row, "Owner", "owner"),
                "capacity_series": capacity_series,
            }
        )
    return records


def expand_power_plants_by_year(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Expand power plant records into per-year agents (skip zero capacity)."""
    expanded: List[Dict[str, Any]] = []
    for rec in records:
        for year, capacity in rec["capacity_series"].items():
            if capacity == 0:
                continue
            expanded.append(
                {
                    "region_code": rec["region_code"],
                    "region_name": rec.get("region_name"),
                    "tech_code": rec["tech_code"],
                    "technology": rec.get("technology"),
                    "owner_code": rec["owner_code"],
                    "owner_name": rec.get("owner_name"),
                    "PPYear": year,
                    "PPCapacity": capacity,
                }
            )
    return expanded
