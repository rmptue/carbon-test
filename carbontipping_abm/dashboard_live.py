"""Live local dashboard for policy levers, interaction map, and tipping monitor."""

from __future__ import annotations

import csv
import gc
import json
import math
import os
import queue
import re
import subprocess
import sys
import threading
import time
from datetime import datetime
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any, Sequence, TextIO, cast
from urllib.request import Request, urlopen

import numpy as np
from matplotlib import colors as mcolors  # type: ignore[reportMissingModuleSource]
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg  # type: ignore[reportMissingModuleSource]
from matplotlib.figure import Figure  # type: ignore[reportMissingModuleSource]
from matplotlib.lines import Line2D  # type: ignore[reportMissingModuleSource]
from matplotlib.patches import FancyArrowPatch, Rectangle  # type: ignore[reportMissingModuleSource]

from carbontipping_abm.model import ModelConfig, CarbonTippingABMModel

_OFFICIAL_IDN_GEOJSON_URL = (
    "https://github.com/wmgeolab/geoBoundaries/raw/9469f09/releaseData/"
    "gbHumanitarian/IDN/ADM1/geoBoundaries-IDN-ADM1_simplified.geojson"
)
_OFFICIAL_IDN_GEOJSON_SOURCE = "OCHA ROAP / HDX via geoBoundaries (ADM1 simplified)"
_FIXED_START_YEAR = 2010
_FIXED_FINAL_YEAR = 2060
_TIPPING_START_YEAR = 2022
_SESSION_ORDER = ("base", "cycle", "peak")
_MAP_XLIM = (94.0, 142.5)
_MAP_YLIM = (-11.2, 7.8)
_BAU_LEGEND_NAME = "Business As Usual (Coal expansion)"
_SENSITIVITY_COMPACT5_LEVELS: dict[str, tuple[float, ...]] = {
    # Strong-benchmark sensitivity starts at the active thesis design (2%/yr)
    # because lower requested values are floored by the policy-case switchboard.
    "benchmark_tightening_rate": (0.02, 0.03, 0.04, 0.05, 0.07),
    "auction_share": (0.00, 0.10, 0.20, 0.30),
    "psam_intake_rate_phi": (0.15, 0.20, 0.25, 0.30, 0.35),
    "psam_min_adjustment_share_rho": (0.008, 0.015, 0.021, 0.028, 0.035),
    "psam_min_adjustment_mtco2": (3.0, 7.0, 10.0, 14.0, 18.0),
    "bau_issuance_ceiling_share": (0.70, 0.80, 0.90, 0.95, 1.00),
}
_SENSITIVITY_FACTOR_LABELS: dict[str, str] = {
    "benchmark_tightening_rate": "Benchmark tightening",
    "auction_share": "Auction share",
    "psam_intake_rate_phi": "PSAM phi",
    "psam_min_adjustment_share_rho": "PSAM rho",
    "psam_min_adjustment_mtco2": "PSAM m_min",
    "bau_issuance_ceiling_share": "Allowance cap share",
}
_SENSITIVITY_FACTORS_REQUIRING_PSAM: set[str] = {
    "psam_intake_rate_phi",
    "psam_min_adjustment_share_rho",
    "psam_min_adjustment_mtco2",
    "bau_issuance_ceiling_share",
}
_SENSITIVITY_FACTORS_REQUIRING_STRONG_BENCHMARK: set[str] = {
    "benchmark_tightening_rate",
    "auction_share",
}
_SENSITIVITY_FIXED_AUCTION_SHARE = 0.10
_SENSITIVITY_FIXED_RESERVE_ABSORB_SHARE = _SENSITIVITY_FIXED_AUCTION_SHARE * 0.60
_PSAM_CAP_REFERENCE_YEAR = 2030
_PSAM_CAP_ARED_ANCHOR_MTCO2: dict[int, float] = {
    2025: 299.0,
    2026: 308.0,
    2027: 321.0,
    2028: 329.0,
    2029: 335.0,
    2030: 348.0,
    2031: 346.0,
    2032: 360.0,
    2033: 363.0,
    2034: 362.0,
}
_MERIT_PHASE_SPECS: tuple[tuple[str, str, str], ...] = (
    ("Base", "PPBase_Production_MWh_day", "PPBase_Cost"),
    ("Cycle", "PPCycle_Production_MWh_day", "PPCycle_Cost"),
    ("Peak", "PPPeak_Production_MWh_day", "PPPeak_Cost"),
)
_MERIT_TECH_LABEL_BY_CODE: dict[int, str] = {
    1: "Coal steam",
    2: "Gas CCGT",
    3: "Gas OCGT",
    4: "Geothermal",
    5: "Hydro",
    6: "Mini hydro",
    7: "Wind",
    8: "Waste-to-energy",
    9: "Biomass",
    10: "Solar PV",
    11: "Oil diesel",
    12: "Oil diesel",
}
_MERIT_TECH_COLOR: dict[str, str] = {
    "Coal steam": "#616161",
    "Gas CCGT": "#1E88E5",
    "Gas OCGT": "#64B5F6",
    "Geothermal": "#FB8C00",
    "Hydro": "#1565C0",
    "Mini hydro": "#42A5F5",
    "Wind": "#26A69A",
    "Waste-to-energy": "#8E24AA",
    "Biomass": "#558B2F",
    "Solar PV": "#FDD835",
    "Oil diesel": "#8D6E63",
}


def _to_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _case_has_psam(policy_case: str) -> bool:
    return str(policy_case) in {"psam_only", "strong_benchmark_psam"}


def _case_has_strong_benchmark(policy_case: str) -> bool:
    return str(policy_case) in {"strong_benchmark_only", "strong_benchmark_psam"}


def _applicable_sensitivity_factors(policy_case: str) -> tuple[list[str], list[tuple[str, str]]]:
    applicable: list[str] = []
    skipped: list[tuple[str, str]] = []
    for factor_name in _SENSITIVITY_COMPACT5_LEVELS:
        if factor_name in _SENSITIVITY_FACTORS_REQUIRING_PSAM and not _case_has_psam(policy_case):
            skipped.append((factor_name, "requires PSAM-on case"))
            continue
        if (
            factor_name in _SENSITIVITY_FACTORS_REQUIRING_STRONG_BENCHMARK
            and not _case_has_strong_benchmark(policy_case)
        ):
            skipped.append((factor_name, "requires strong-benchmark case"))
            continue
        applicable.append(factor_name)
    return applicable, skipped


def _format_sensitivity_level_values(factor_name: str) -> str:
    values = _SENSITIVITY_COMPACT5_LEVELS.get(factor_name, ())
    if factor_name == "benchmark_tightening_rate":
        return ", ".join(f"{value * 100:.0f}%" for value in values)
    if factor_name in {"auction_share", "bau_issuance_ceiling_share"}:
        return ", ".join(f"{value * 100:.0f}%" for value in values)
    if factor_name == "psam_min_adjustment_mtco2":
        return ", ".join(f"{value:g}" for value in values) + " MtCO2"
    return ", ".join(f"{value:g}" for value in values)


def _series_value_bidirectional(series: dict[int, float], year: int) -> float:
    """Linear interpolation + two-sided extrapolation for sparse annual anchors."""
    if not series:
        return 0.0
    points = sorted((int(y), float(v)) for y, v in series.items())
    values_by_year = {y: v for y, v in points}
    if year in values_by_year:
        return max(values_by_year[year], 0.0)

    first_year, first_val = points[0]
    last_year, last_val = points[-1]
    if first_year < year < last_year:
        left: tuple[int, float] | None = None
        right: tuple[int, float] | None = None
        for y, v in points:
            if y < year:
                left = (y, v)
                continue
            if y > year:
                right = (y, v)
                break
        if left is not None and right is not None and right[0] != left[0]:
            frac = (year - left[0]) / (right[0] - left[0])
            return max(left[1] + frac * (right[1] - left[1]), 0.0)
        return max(first_val, 0.0)

    def fit_value(window: list[tuple[int, float]], target_year: int, anchor_year: int, anchor_value: float, *, backward: bool) -> float:
        if len(window) < 2:
            return anchor_value
        x = np.asarray([float(y) for y, _ in window], dtype=float)
        yv = np.asarray([float(v) for _, v in window], dtype=float)
        slope = float(np.polyfit(x, yv, 1)[0]) if np.std(x) > 0 else 0.0
        delta = float(anchor_year - target_year) if backward else float(target_year - anchor_year)
        return anchor_value - slope * delta if backward else anchor_value + slope * delta

    edge_n = min(5, len(points))
    if year < first_year:
        return max(fit_value(points[:edge_n], year, first_year, first_val, backward=True), 0.0)
    return max(fit_value(points[-edge_n:], year, last_year, last_val, backward=False), 0.0)


def _quantize(value: float, step: float) -> float:
    if step <= 0:
        return value
    return round(round(value / step) * step, 10)


class Tooltip:
    def __init__(self, widget: tk.Widget, text: str) -> None:
        self.widget = widget
        self.text = text
        self.tip: tk.Toplevel | None = None
        self.widget.bind("<Enter>", self._show)
        self.widget.bind("<Leave>", self._hide)

    def _show(self, _event: tk.Event[Any]) -> None:
        if self.tip is not None:
            return
        x = self.widget.winfo_rootx() + 12
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 6
        self.tip = tk.Toplevel(self.widget)
        self.tip.wm_overrideredirect(True)
        label = tk.Label(
            self.tip,
            text=self.text,
            justify=tk.LEFT,
            background="#fffce8",
            relief=tk.SOLID,
            borderwidth=1,
            padx=6,
            pady=4,
            wraplength=320,
        )
        label.pack()
        self.tip.update_idletasks()
        tip_w = max(1, self.tip.winfo_reqwidth())
        tip_h = max(1, self.tip.winfo_reqheight())
        scr_w = max(1, self.widget.winfo_screenwidth())
        x = max(4, min(x, scr_w - tip_w - 4))
        y_above = self.widget.winfo_rooty() - tip_h - 8
        y_below = self.widget.winfo_rooty() + self.widget.winfo_height() + 8
        y = y_above if y_above >= 4 else y_below
        self.tip.wm_geometry(f"+{x}+{y}")

    def _hide(self, _event: tk.Event[Any]) -> None:
        if self.tip is not None:
            self.tip.destroy()
            self.tip = None


def _renewable_share(row: dict[str, Any]) -> float:
    renewable = (
        _to_float(row.get("Wind PP's production (GWh)"))
        + _to_float(row.get("Solar PP' production (GWh)"))
        + _to_float(row.get("Hydro PP's production (GWh)"))
        + _to_float(row.get("Geo PP's production (GWh)"))
        + _to_float(row.get("MHP's production (GWh)"))
        + _to_float(row.get("Biomass PP's production (GWh)"))
        + _to_float(row.get("WTE's production (GWh)"))
    )
    total = _to_float(row.get("Electricity production (GWh)"))
    return (renewable / total) if total > 0 else 0.0


def _rolling_signal(values: list[float], window: int = 5) -> tuple[float, float]:
    if len(values) < max(window, 4):
        return 0.0, 0.0
    y = np.asarray(values, dtype=float)
    x = np.arange(len(y), dtype=float)
    slope, intercept = np.polyfit(x, y, 1)
    resid = y - (slope * x + intercept)
    ac1: list[float] = []
    var: list[float] = []
    for i in range(window - 1, len(resid)):
        seg = resid[i - window + 1: i + 1]
        var.append(float(np.var(seg, ddof=1)))
        if np.std(seg[:-1]) > 0 and np.std(seg[1:]) > 0:
            ac1.append(float(np.corrcoef(seg[:-1], seg[1:])[0, 1]))
        else:
            ac1.append(0.0)
    if not ac1 or not var:
        return 0.0, 0.0
    return float(np.mean(ac1)), float(np.mean(var))


def _first_sustained_threshold_year(
    years: list[int], values: list[float], *, threshold: float = 0.5, run_length: int = 3
) -> int | None:
    if len(years) != len(values) or run_length <= 0:
        return None
    for i in range(0, len(values) - run_length + 1):
        if all(v >= threshold for v in values[i: i + run_length]):
            return years[i]
    return None


def _apply_policy_case(base: dict[str, Any], case_name: str) -> dict[str, Any]:
    cfg = dict(base)
    strong = case_name in {"strong_benchmark_only", "strong_benchmark_psam"}
    psam = case_name in {"psam_only", "strong_benchmark_psam"}
    cfg["enable_carbon_market"] = True
    cfg["benchmark_tightening_rate"] = cfg["benchmark_tightening_rate"] if strong else 0.0
    cfg["stringency_roadmap"] = {int(cfg["policy_start_year"]): 1.0}
    # Auctioning is an ETS allocation lever and can be tested without PSAM.
    cfg["auction_share"] = cfg["auction_share"] if (strong or psam) and cfg["enable_carbon_market"] else 0.0
    cfg["reserve_absorb_share"] = cfg["reserve_absorb_share"] if psam else 0.0
    cfg["psam_min_adjustment_share_rho"] = cfg["psam_min_adjustment_share_rho"] if psam else 0.0
    cfg["psam_intake_rate_phi"] = cfg["psam_intake_rate_phi"] if psam else 0.01
    return cfg


def _download_geojson(url: str, cache_path: Path) -> dict[str, Any]:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    req = Request(url, headers={"User-Agent": "CarbonTippingABM-Dashboard/1.0"})
    with urlopen(req, timeout=8) as resp:  # noqa: S310
        payload = resp.read().decode("utf-8")
    cache_path.write_text(payload, encoding="utf-8")
    return json.loads(payload)


def _ring_area(ring: list[tuple[float, float]]) -> float:
    if len(ring) < 3:
        return 0.0
    area = 0.0
    for i in range(len(ring) - 1):
        x1, y1 = ring[i]
        x2, y2 = ring[i + 1]
        area += (x1 * y2) - (x2 * y1)
    return abs(area) * 0.5


def _thin_ring(ring: list[tuple[float, float]], stride: int = 4) -> list[tuple[float, float]]:
    if len(ring) <= 40 or stride <= 1:
        return ring
    out = ring[::stride]
    if out[-1] != ring[-1]:
        out.append(ring[-1])
    if out[0] != out[-1]:
        out.append(out[0])
    return out


def _parse_shape_rings(geometry: dict[str, Any]) -> list[list[tuple[float, float]]]:
    """Extract and thin outer rings from Polygon/MultiPolygon GeoJSON geometry."""
    def _point_xy(raw_point: Any) -> tuple[float, float] | None:
        if not isinstance(raw_point, (list, tuple)):
            return None
        point = cast(Sequence[Any], raw_point)
        try:
            return _to_float(point[0]), _to_float(point[1])
        except (IndexError, TypeError, ValueError):
            return None

    rings: list[list[tuple[float, float]]] = []
    gtype = str(geometry.get("type", ""))
    coords = geometry.get("coordinates")
    if gtype == "Polygon" and isinstance(coords, list):
        if coords and isinstance(coords[0], list):
            raw_ring = cast(list[Any], coords[0])
            ring: list[tuple[float, float]] = []
            for raw_point in raw_ring:
                xy = _point_xy(raw_point)
                if xy is not None:
                    ring.append(xy)
            if len(ring) >= 4:
                rings.append(_thin_ring(ring))
    elif gtype == "MultiPolygon" and isinstance(coords, list):
        for raw_poly in cast(list[Any], coords):
            poly = cast(list[Any], raw_poly) if isinstance(
                raw_poly, list) else None
            if isinstance(poly, list) and poly and isinstance(poly[0], list):
                raw_ring = cast(list[Any], poly[0])
                ring: list[tuple[float, float]] = []
                for raw_point in raw_ring:
                    xy = _point_xy(raw_point)
                    if xy is not None:
                        ring.append(xy)
                if len(ring) >= 4:
                    rings.append(_thin_ring(ring))
    return rings


def _load_official_idn_shapes(cache_path: Path) -> list[dict[str, Any]]:
    """Load cached official Indonesia admin shapes, downloading once when cache is missing."""
    geo: dict[str, Any]
    if cache_path.exists():
        geo = json.loads(cache_path.read_text(encoding="utf-8"))
    else:
        try:
            geo = _download_geojson(_OFFICIAL_IDN_GEOJSON_URL, cache_path)
        except Exception:
            return []
    features = geo.get("features")
    if not isinstance(features, list):
        return []
    out: list[dict[str, Any]] = []
    feature_items: list[dict[str, Any]] = [
        cast(dict[str, Any], item) for item in cast(list[Any], features) if isinstance(item, dict)
    ]
    for f in feature_items:
        geom_any = f.get("geometry")
        props_any = f.get("properties", {})
        if not isinstance(geom_any, dict) or not isinstance(props_any, dict):
            continue
        geom = cast(dict[str, Any], geom_any)
        props = cast(dict[str, Any], props_any)
        rings = _parse_shape_rings(geom)
        if not rings:
            continue
        main = max(rings, key=_ring_area)
        cx = sum(x for x, _ in main) / len(main)
        cy = sum(y for _, y in main) / len(main)
        name = str(props.get("shapeName") or props.get("NAME_1") or "Unknown")
        out.append({"name": name, "rings": rings, "centroid": (cx, cy)})
    return out


def _short_label(name: str, max_len: int = 16) -> str:
    txt = " ".join(name.replace("PT.", "").replace("PT ", "").split())
    if len(txt) <= max_len:
        return txt
    return f"{txt[:max_len-3]}..."


def _renewable_share_region_row(row: dict[str, Any]) -> float:
    renewable = (
        _to_float(row.get("Wind PP's production (GWh)"))
        + _to_float(row.get("Solar PP' production (GWh)"))
        + _to_float(row.get("Hydro PP's production (GWh)"))
        + _to_float(row.get("Geo PP's production (GWh)"))
        + _to_float(row.get("MHP's production (GWh)"))
        + _to_float(row.get("Biomass PP's production (GWh)"))
        + _to_float(row.get("WTE's production (GWh)"))
    )
    total = _to_float(row.get("Electricity production (GWh)"))
    return (renewable / total) if total > 0 else 0.0


def _mix_color_gray_to_green(value: float) -> str:
    v = max(0.0, min(1.0, float(value)))
    # Fossil-heavy -> renewable-heavy gradient: red -> amber -> green.
    if v <= 0.5:
        p = v / 0.5
        r0, g0, b0 = (0.80, 0.16, 0.16)
        r1, g1, b1 = (0.96, 0.73, 0.14)
    else:
        p = (v - 0.5) / 0.5
        r0, g0, b0 = (0.96, 0.73, 0.14)
        r1, g1, b1 = (0.18, 0.49, 0.20)
    r = r0 + (r1 - r0) * p
    g = g0 + (g1 - g0) * p
    b = b0 + (b1 - b0) * p
    return "#{:02X}{:02X}{:02X}".format(
        int(r * 255.0),
        int(g * 255.0),
        int(b * 255.0),
    )


def _shape_centroid(poly: Sequence[tuple[float, float]]) -> tuple[float, float]:
    if not poly:
        return (0.0, 0.0)
    return (
        sum(p[0] for p in poly) / float(len(poly)),
        sum(p[1] for p in poly) / float(len(poly)),
    )


def _dispatch_region_meta() -> dict[int, dict[str, str]]:
    return {
        1: {"name": "Sumatera", "color": "#43A047"},
        2: {"name": "Riau Archipelago", "color": "#EC407A"},
        3: {"name": "Bangka Belitung", "color": "#FF7043"},
        4: {"name": "Java-Bali", "color": "#FDD835"},
        5: {"name": "West Kalimantan", "color": "#00897B"},
        6: {"name": "Central/South/East Kalimantan", "color": "#355C7D"},
        7: {"name": "North Sulawesi-Gorontalo", "color": "#4FC3F7"},
        8: {"name": "South/Central/West Sulawesi", "color": "#7E57C2"},
        9: {"name": "Southeast Sulawesi", "color": "#AB47BC"},
        10: {"name": "West Nusa Tenggara", "color": "#F57C00"},
        11: {"name": "East Nusa Tenggara", "color": "#F4511E"},
        12: {"name": "Maluku", "color": "#D81B60"},
        13: {"name": "North Maluku", "color": "#C2185B"},
        14: {"name": "Papua", "color": "#8E0000"},
        15: {"name": "Papua Barat", "color": "#E65100"},
    }


def _dispatch_label_offsets() -> dict[int, tuple[float, float]]:
    return {
        1: (-0.3, 0.4),
        2: (0.0, 0.35),
        3: (0.2, -0.25),
        4: (0.2, -0.35),
        5: (-0.25, 0.35),
        6: (0.0, 0.35),
        7: (0.3, 0.35),
        8: (0.35, -0.2),
        9: (0.25, -0.35),
        10: (0.2, 0.28),
        11: (0.35, -0.28),
        12: (0.25, -0.1),
        13: (0.2, 0.3),
        14: (0.35, -0.25),
        15: (0.15, 0.2),
    }


def _norm_geo_name(text: str) -> str:
    norm = "".join(ch.lower() if ch.isalnum() else " " for ch in str(text))
    return " ".join(norm.split())


def _dispatch_region_from_shape_name(name: str) -> int | None:
    norm = _norm_geo_name(name)
    mapping: dict[str, int] = {
        "aceh": 1,
        "sumatera utara": 1,
        "sumatera barat": 1,
        "riau": 1,
        "jambi": 1,
        "sumatera selatan": 1,
        "bengkulu": 1,
        "lampung": 1,
        "kepulauan riau": 2,
        "kepulauan bangka belitung": 3,
        "banten": 4,
        "dki jakarta": 4,
        "jawa barat": 4,
        "jawa tengah": 4,
        "daerah istimewa yogyakarta": 4,
        "jawa timur": 4,
        "bali": 4,
        "kalimantan barat": 5,
        "kalimantan tengah": 6,
        "kalimantan selatan": 6,
        "kalimantan timur": 6,
        "kalimantan utara": 6,
        "gorontalo": 7,
        "sulawesi utara": 7,
        "sulawesi barat": 8,
        "sulawesi tengah": 8,
        "sulawesi selatan": 8,
        "sulawesi tenggara": 9,
        "nusa tenggara barat": 10,
        "nusa tenggara timur": 11,
        "maluku": 12,
        "maluku utara": 13,
        "papua": 14,
        "papua barat": 15,
    }
    return mapping.get(norm)


def _point_in_polygon(point_x: float, point_y: float, polygon: Sequence[tuple[float, float]]) -> bool:
    """Ray-casting point-in-polygon helper used for pixelizing map regions."""
    if len(polygon) < 3:
        return False
    inside = False
    j = len(polygon) - 1
    for i in range(len(polygon)):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        cross = ((yi > point_y) != (yj > point_y)) and (
            point_x < (xj - xi) * (point_y - yi) / ((yj - yi) if abs(yj - yi) > 1e-12 else 1e-12) + xi
        )
        if cross:
            inside = not inside
        j = i
    return inside


def _build_pixel_regions_from_shapes(
    shapes: Sequence[dict[str, Any]],
    *,
    cell_deg: float = 0.62,
    origin: tuple[float, float] = (94.0, -12.0),
) -> tuple[dict[int, list[tuple[float, float]]], dict[int, tuple[float, float]]]:
    """Convert irregular region polygons to sparse square-cell anchors for fast animation."""
    ox, oy = origin
    cell_ix: dict[int, set[tuple[int, int]]] = {rid: set() for rid in _dispatch_region_meta()}
    for shp in shapes:
        rid = _dispatch_region_from_shape_name(str(shp.get("name", "")))
        if rid is None:
            continue
        rings_any = shp.get("rings")
        if not isinstance(rings_any, list):
            continue
        rings: list[list[tuple[float, float]]] = [
            cast(list[tuple[float, float]], item)
            for item in cast(list[Any], rings_any)
            if isinstance(item, list)
        ]
        for ring in rings:
            if len(ring) < 4:
                continue
            xs = [p[0] for p in ring]
            ys = [p[1] for p in ring]
            min_x, max_x = min(xs), max(xs)
            min_y, max_y = min(ys), max(ys)
            ix_min = int(math.floor((min_x - ox) / cell_deg)) - 1
            ix_max = int(math.ceil((max_x - ox) / cell_deg)) + 1
            iy_min = int(math.floor((min_y - oy) / cell_deg)) - 1
            iy_max = int(math.ceil((max_y - oy) / cell_deg)) + 1
            for ix in range(ix_min, ix_max + 1):
                cx = ox + (float(ix) + 0.5) * cell_deg
                if cx < min_x - cell_deg or cx > max_x + cell_deg:
                    continue
                for iy in range(iy_min, iy_max + 1):
                    cy = oy + (float(iy) + 0.5) * cell_deg
                    if cy < min_y - cell_deg or cy > max_y + cell_deg:
                        continue
                    if _point_in_polygon(cx, cy, ring):
                        cell_ix[rid].add((ix, iy))
    pixels: dict[int, list[tuple[float, float]]] = {}
    centroids: dict[int, tuple[float, float]] = {}
    for rid in _dispatch_region_meta():
        ix_set = cell_ix.get(rid, set())
        cells = [
            (ox + (float(ix) + 0.5) * cell_deg, oy + (float(iy) + 0.5) * cell_deg)
            for ix, iy in sorted(ix_set, key=lambda p: (p[1], p[0]))
        ]
        pixels[rid] = cells
        if cells:
            centroids[rid] = (
                sum(x for x, _ in cells) / float(len(cells)),
                sum(y for _, y in cells) / float(len(cells)),
            )
    return pixels, centroids


def _macro_region_for_code(
    region_code: int,
    centroids: dict[int, tuple[float, float]] | None = None,
) -> int:
    """Resolve a dispatch region to nearest macro-region shown in the interaction map."""
    shapes = _macro_region_shapes()
    if region_code in shapes:
        return region_code
    point = _region_coords().get(region_code)
    if point is None:
        return 4
    px, py = point
    if centroids:
        base_centroids = centroids
    else:
        base_centroids = {
            rid: _shape_centroid(cast(Sequence[tuple[float, float]], shape["poly"]))
            for rid, shape in shapes.items()
        }
    best_id = 4
    best_dist = float("inf")
    for rid, (sx, sy) in base_centroids.items():
        d = (px - sx) ** 2 + (py - sy) ** 2
        if d < best_dist:
            best_dist = d
            best_id = rid
    return best_id


def _set_year_ticks(ax: Any, start_year: int, final_year: int) -> None:
    """Apply readable five-year ticks for long-horizon dashboard charts."""
    left = max(2010, min(int(start_year), int(final_year)))
    right = min(_FIXED_FINAL_YEAR, max(int(start_year), int(final_year)))
    if right <= left:
        right = left + 1
    ticks = list(range(left, right + 1, 5))
    ax.set_xlim(left, right)
    ax.set_xticks(ticks)
    ax.tick_params(axis="x", labelsize=8, rotation=0)


class LiveDashboard:
    """Tkinter-based live dashboard for scenario runs, tipping studies, and animated diagnostics."""
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        root.title("Indonesia Power-Carbon Sandbox: Tipping Point Monitor")
        root.geometry("1760x1120")
        root.minsize(1360, 980)

        self.selected_model: CarbonTippingABMModel | None = None
        self.baseline_model: CarbonTippingABMModel | None = None
        self._official_shapes: list[dict[str, Any]] | None = None
        self._dispatch_pixels: dict[int, list[tuple[float, float]]] | None = None
        self._dispatch_centroids: dict[int, tuple[float, float]] | None = None
        self._dispatch_cell_deg: float = 0.52
        self._dispatch_gap_deg: float = 0.06
        self._run_lock = threading.Lock()
        self._run_active = False
        self._slider_value_vars: dict[str, tk.StringVar] = {}
        self._slider_widgets: dict[str, tk.Scale] = {}
        self._non_multiplier_slider_names = {
            "Annual benchmark tightening",
            "Auction share",
            "PSAM reserve intake rate (phi)",
            "PSAM minimum adjustment share (rho)",
            "PSAM minimum adjustment floor (m_min)",
            "Maximum allowance ceiling share",
        }
        self._multiplier_slider_names = {
            "Demand growth multiplier",
            "Fuel price multiplier",
            "Renewable return requirement multiplier",
            "Technology learning multiplier",
        }
        self._psam_slider_names = {
            "Auction share",
            "PSAM reserve intake rate (phi)",
            "PSAM minimum adjustment share (rho)",
            "PSAM minimum adjustment floor (m_min)",
            "Maximum allowance ceiling share",
        }
        self._benchmark_slider_name = "Annual benchmark tightening"
        self.data_dir = tk.StringVar(value="data")
        self.output_dir = tk.StringVar(value="output")
        self.start_year = tk.IntVar(value=_FIXED_START_YEAR)
        self.final_year = tk.IntVar(value=_FIXED_FINAL_YEAR)
        self.policy_start_year = tk.IntVar(value=2023)
        self.validation_start_year = tk.IntVar(value=2017)
        self.calibration_start_year = tk.IntVar(value=2010)
        self.output_currency = tk.StringVar(value="USD")

        self.case_name = tk.StringVar(value="strong_benchmark_psam")
        self.steady_rise_package = tk.BooleanVar(value=False)
        self.benchmark_tightening_rate = tk.DoubleVar(value=0.02)
        self.auction_share = tk.DoubleVar(value=0.30)
        # Standard design defaults (moderate corridor around annual cap reference).
        self.psam_intake_rate_phi = tk.DoubleVar(value=0.20)
        self.psam_min_adjustment_share_rho = tk.DoubleVar(value=0.028)
        self.psam_min_adjustment_mtco2 = tk.DoubleVar(value=9.7)
        self.scarcity_trigger = tk.DoubleVar(value=1.05)
        self.priority_trade_overrules = tk.BooleanVar(value=True)
        self.allow_carbon_credit_compliance = tk.BooleanVar(value=True)
        self.price_floor = tk.DoubleVar(value=5.0)
        self.price_ceiling = tk.DoubleVar(value=80.0)
        self.bau_issuance_ceiling_share = tk.DoubleVar(value=1.00)
        self.expected_price_lambda = tk.DoubleVar(value=0.70)
        self.expected_price_rho = tk.DoubleVar(value=0.20)

        self.scope_gas_year = tk.IntVar(value=2025)
        self.scope_diesel_year = tk.IntVar(value=2028)
        self.demand_growth_multiplier = tk.DoubleVar(value=1.0)
        self.fuel_price_multiplier = tk.DoubleVar(value=1.0)
        self.renewable_return_multiplier = tk.DoubleVar(value=1.0)
        self.technology_learning_multiplier = tk.DoubleVar(value=1.0)
        self.rng_seed = tk.IntVar(value=1)

        self.exp_samples = tk.IntVar(value=60)
        self.exp_replicates = tk.IntVar(value=10)
        # Keep conservative default to avoid memory pressure on long tipping studies.
        default_workers = max(1, min(2, (os.cpu_count() or 2) - 1))
        self.exp_parallel_workers = tk.IntVar(value=default_workers)
        self.exp_fast_mode = tk.BooleanVar(value=False)
        self.exp_hysteresis_pause = tk.BooleanVar(value=False)
        self.exp_disable_carbon_pricing = tk.BooleanVar(value=False)
        self.tipping_campaign_id = tk.StringVar(value="")
        self.uq_demand = tk.BooleanVar(value=True)
        self.uq_fuel = tk.BooleanVar(value=True)
        self.uq_return = tk.BooleanVar(value=True)
        self.uq_learning = tk.BooleanVar(value=True)
        self.export_scenario_csv = tk.BooleanVar(value=True)
        self.export_tipping_csv = tk.BooleanVar(value=False)
        self.retirement_engine_enabled = tk.BooleanVar(value=True)
        self.scenario_full_mechanism_export = tk.BooleanVar(value=False)

        self.score_var = tk.StringVar(value="--")
        self.price_signal_var = tk.StringVar(value="Carbon price direction: --")
        self.eoi_signal_var = tk.StringVar(
            value="Early warning signal (autocorrelation and variance): --")
        self.invest_signal_var = tk.StringVar(
            value="Renewable generation momentum: --")
        self.bsr_signal_var = tk.StringVar(value="Demand-to-supply pressure ratio: --")
        self.compliance_saving_var = tk.StringVar(value="Compliance cost saving: --")
        self.rq1_var = tk.StringVar(value="Research question 1: Run scenario.")
        self.rq2_var = tk.StringVar(value="Research question 2: Run scenario.")
        self.rq3_var = tk.StringVar(value="Research question 3: Run scenario.")
        self.decision_trace = tk.StringVar(
            value="Run a scenario to populate decision trace.")
        self.run_button: tk.Button | None = None
        self.study_button: tk.Button | None = None
        self.sensitivity_button: tk.Button | None = None
        self.interaction_benchmark_phi_button: tk.Button | None = None
        self.interaction_phi_rho_button: tk.Button | None = None
        self.cumulative_button: tk.Button | None = None
        self.status_var = tk.StringVar(value="Ready.")
        self.compute_status_var = tk.StringVar(value="Idle.")
        self.compute_pct_var = tk.StringVar(value="0%")
        self.compute_eta_var = tk.StringVar(value="ETA --")
        self.compute_progress_bar: ttk.Progressbar | None = None
        self._study_process: subprocess.Popen[str] | None = None
        self._study_log_file: TextIO | None = None
        self._study_output_dir: Path | None = None
        self._study_log_cursor: int = 0
        self._study_last_progress: int = 0
        self._study_total_runs_est: int = 1
        self._cumulative_job_active = False
        self._scenario_started_at: float | None = None
        self._tipping_started_at: float | None = None
        self._baseline_cache_key: tuple[Any, ...] | None = None
        self._selected_cache_key: tuple[Any, ...] | None = None
        self._view_index_selected: dict[str, Any] | None = None
        self._view_index_baseline: dict[str, Any] | None = None
        self._view_index_selected_id: int | None = None
        self._view_index_baseline_id: int | None = None
        self._dashboard_bau_overlay: dict[str, Any] | None = None
        self._right_wrap_labels: list[ttk.Label] = []
        self.trade_listbox: tk.Listbox | None = None
        self.participant_listbox: tk.Listbox | None = None
        self.psam_fig: Any | None = None
        self.psam_ax_flow: Any | None = None
        self.psam_ax_cap: Any | None = None
        self.psam_canvas: Any | None = None
        self._psam_drag_target: str | None = None
        self._psam_handle_coords: dict[str, tuple[float, float]] = {}
        self._psam_trace_bound = False
        self._psam_controls_enabled = True
        self.psam_info_var = tk.StringVar(value="")
        self.timeline_year = tk.IntVar(value=2010)
        self.timeline_label_var = tk.StringVar(value="Year: --")
        self.timeline_play_text = tk.StringVar(value="Play")
        self.timeline_scale: tk.Scale | None = None
        self._timeline_running = False
        self._timeline_job: str | None = None
        self._timeline_session_idx = 0
        self._map_colorbar: Any | None = None
        self._map_cbar_ax: Any | None = None
        self._selected_macro_region: int = 4
        self.merit_fig: Any | None = None
        self.merit_axes: list[Any] = []
        self.merit_canvas: Any | None = None
        self._merit_legend_artist: Any | None = None
        self.merit_title_var = tk.StringVar(value="Merit Order (all technologies) - Region 4 Java-Bali")
        self._build()

    def _build(self) -> None:
        top = ttk.Frame(self.root, padding=8)
        top.pack(fill=tk.X)
        ttk.Label(
            top,
            text="Indonesia Power-Carbon Sandbox: Tipping Point Monitor",
            font=("Segoe UI", 14, "bold"),
        ).pack(side=tk.LEFT)
        ttk.Label(
            top,
            text=(
                f"{_BAU_LEGEND_NAME} always shown: no PSAM + weak benchmark "
                "(thesis ETS-off null when ETS OFF)"
            ),
        ).pack(side=tk.RIGHT)

        content = ttk.Frame(self.root, padding=(8, 0, 8, 8))
        content.pack(fill=tk.BOTH, expand=True)
        bottom_host = ttk.Frame(content, height=480)
        bottom_host.pack(side=tk.BOTTOM, fill=tk.BOTH, expand=False)
        bottom_host.pack_propagate(False)

        body: Any = ttk.Panedwindow(content, orient=tk.HORIZONTAL)
        body.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        left_host = ttk.Frame(body)
        center = ttk.Frame(body, padding=8)
        right = ttk.Frame(body, padding=8)
        body.add(left_host, weight=2)
        body.add(center, weight=4)
        body.add(right, weight=4)

        left_canvas = tk.Canvas(left_host, highlightthickness=0, borderwidth=0)

        left_canvas_any: Any = left_canvas

        def _left_canvas_yview(*args: Any) -> None:
            left_canvas_any.yview(*args)

        left_scroll = ttk.Scrollbar(left_host, orient=tk.VERTICAL, command=_left_canvas_yview)
        left_canvas.configure(yscrollcommand=left_scroll.set)
        left_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        left_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        left = ttk.Frame(left_canvas, padding=8)
        left_window = left_canvas.create_window((0, 0), window=left, anchor="nw")

        def _sync_left_scrollregion(_event: tk.Event[Any]) -> None:
            left_canvas.configure(scrollregion=left_canvas.bbox("all"))

        def _sync_left_width(_event: tk.Event[Any]) -> None:
            left_canvas.itemconfigure(left_window, width=left_canvas.winfo_width())

        left.bind("<Configure>", _sync_left_scrollregion)
        left_canvas.bind("<Configure>", _sync_left_width)

        # Keep references on self so widgets stay alive and introspectable.
        self._left_canvas = left_canvas
        self._left_scroll = left_scroll
        self._left_window = left_window

        self._build_policy_controls(left)
        self._build_center_views(center)
        self._build_tipping_panel(right)

        bottom = ttk.Notebook(bottom_host)
        bottom.pack(fill=tk.BOTH, expand=True)
        self.tab_transition = ttk.Frame(bottom)
        self.tab_carbon = ttk.Frame(bottom)
        self.tab_system = ttk.Frame(bottom)
        bottom.add(self.tab_transition, text="Transition Path")
        bottom.add(self.tab_carbon, text="Carbon Market")
        bottom.add(self.tab_system, text="System Indicators")
        self._init_bottom_figures()

    def _add_slider(
        self,
        parent: ttk.Frame,
        *,
        var: tk.DoubleVar,
        text: str,
        frm: float,
        to: float,
        step: float,
        fmt: str,
        suffix: str = "",
        tooltip: str | None = None,
    ) -> None:
        label = ttk.Label(parent, text=text)
        label.pack(anchor="w", pady=(6, 1))
        scale = tk.Scale(
            parent,
            from_=frm,
            to=to,
            orient=tk.HORIZONTAL,
            resolution=step,
            showvalue=False,
            variable=var,
            length=280,
        )
        scale.pack(fill=tk.X)
        self._slider_widgets[text] = scale
        value_var = tk.StringVar(value="")
        self._slider_value_vars[text] = value_var
        value_label = ttk.Label(parent, textvariable=value_var)
        value_label.pack(anchor="w")

        def update_label(*_args: object) -> None:
            v = _quantize(_to_float(var.get()), step)
            v = min(max(v, frm), to)
            var.set(v)
            value_var.set(f"Value: {format(v, fmt)}{suffix}")

        var.trace_add("write", update_label)
        update_label()
        if tooltip:
            Tooltip(label, tooltip)
            Tooltip(scale, tooltip)
            Tooltip(value_label, tooltip)

    def _build_policy_controls(self, parent: ttk.Frame) -> None:
        ttk.Label(parent, text="Policy Levers", font=(
            "Segoe UI", 11, "bold")).pack(anchor="w")
        ttk.Label(parent, text="Scenario combination").pack(
            anchor="w", pady=(8, 2))
        for label, value in [
            ("No PSAM + weak benchmark (ETS OFF => ETS-off null)", "no_psam_weak_benchmark"),
            ("Strong benchmark only", "strong_benchmark_only"),
            ("PSAM only", "psam_only"),
            ("Strong benchmark + PSAM", "strong_benchmark_psam"),
        ]:
            ttk.Radiobutton(
                parent, text=label, variable=self.case_name, value=value).pack(anchor="w")

        horizon_row = ttk.Frame(parent)
        horizon_row.pack(fill=tk.X, pady=(8, 2))
        ttk.Label(
            horizon_row,
            text=f"Horizon fixed: {_FIXED_START_YEAR}-{_FIXED_FINAL_YEAR}",
        ).pack(side=tk.LEFT)

        self._add_slider(
            parent,
            var=self.benchmark_tightening_rate,
            text="Annual benchmark tightening",
            frm=0.0,
            to=0.07,
            step=0.002,
            fmt=".3f",
            suffix=" (0.2% step)",
            tooltip=(
                "Annual benchmark cap decline rate. "
                "Quick intuition: 0.911 -> 0.891 tCO2/MWh when tightening is 0.020. "
                "Model equation is multiplicative: cap_next = cap_now x (1 - tightening)."
            ),
        )
        steady_cb = ttk.Checkbutton(
            parent,
            text="Set steady carbon price rise PSAM parameter",
            variable=self.steady_rise_package,
            command=self._on_steady_rise_toggle,
        )
        steady_cb.pack(anchor="w", pady=(6, 2))
        Tooltip(
            steady_cb,
            (
                "Quick policy preset for communication:\n"
                "- applies Indonesia tight-design PSAM defaults "
                "(phi=0.30, rho=0.021, m_min≈7.3 Mt at 2030 cap).\n"
                "- keeps annual cap ceiling at 1.00x of Maximum-Allowance trajectory (ARED-based)."
            ),
        )
        self._add_slider(parent, var=self.auction_share,
                         text="Auction share", frm=0.0, to=1.0, step=0.01, fmt=".2f",
                         tooltip=(
                             "Share of allowances auctioned instead of free allocation. "
                             "At 0.30, about 30% goes to auction and 70% remains free allocation."
                         ))
        self._build_psam_explainer(parent)
        priority_cb = ttk.Checkbutton(
            parent,
            text="Priority partner search (PLN family first at market price)",
            variable=self.priority_trade_overrules,
        )
        priority_cb.pack(anchor="w", pady=(6, 2))
        Tooltip(
            priority_cb,
            (
                "Keep market-price matching first, then prefer PLN/PLN IP/PLN NP counterparties "
                "only when multiple sellers quote the same best ask. Falls back to external IPP "
                "if no PLN-family supply is available at that market price."
            ),
        )
        credit_cb = ttk.Checkbutton(
            parent,
            text="Allow carbon credits for ETS compliance",
            variable=self.allow_carbon_credit_compliance,
        )
        credit_cb.pack(anchor="w", pady=(2, 2))
        Tooltip(
            credit_cb,
            "Allow eligible carbon credits (vintage <= compliance year) to close allowance gaps in early policy phases.",
        )
        self._add_slider(parent, var=self.demand_growth_multiplier,
                         text="Demand growth multiplier", frm=0.75, to=1.25, step=0.25, fmt=".2f", suffix="x",
                         tooltip="Three-point setting only: 0.75x, 1.00x (central), 1.25x.")
        self._add_slider(parent, var=self.fuel_price_multiplier,
                         text="Fuel price multiplier", frm=0.75, to=1.25, step=0.25, fmt=".2f", suffix="x",
                         tooltip="Three-point setting only: 0.75x, 1.00x (central), 1.25x.")
        self._add_slider(parent, var=self.renewable_return_multiplier,
                         text="Renewable return requirement multiplier", frm=0.75, to=1.25, step=0.25, fmt=".2f", suffix="x",
                         tooltip="Three-point setting only: 0.75x, 1.00x (central), 1.25x.")
        self._add_slider(parent, var=self.technology_learning_multiplier,
                         text="Technology learning multiplier", frm=0.75, to=1.25, step=0.25, fmt=".2f", suffix="x",
                         tooltip=(
                             "Learning multiplier range: 0.75x to 1.25x.\n"
                             "Tipping-study learning levels are quantified as:\n"
                             "slow=1.25x, central=1.00x, fast=0.75x."
                         ))

        row = ttk.Frame(parent)
        row.pack(fill=tk.X, pady=(8, 0))
        seed_label = ttk.Label(row, text="Base RNG seed")
        seed_label.pack(side=tk.LEFT)
        seed_spin = ttk.Spinbox(
            row,
            from_=1,
            to=10,
            textvariable=self.rng_seed,
            width=5,
        )
        seed_spin.pack(side=tk.LEFT, padx=4)
        ttk.Label(row, text="Output").pack(side=tk.LEFT, padx=(8, 2))
        ttk.Combobox(row, textvariable=self.output_currency, values=[
                     "USD", "IDR"], width=6, state="readonly").pack(side=tk.LEFT)
        seed_tip = (
            "Random seed for reproducibility of stochastic draws, market matching friction, "
            "and outage/forecast noise."
        )
        Tooltip(seed_label, seed_tip)
        Tooltip(seed_spin, seed_tip)

        self.run_button = tk.Button(
            parent,
            text="Run Scenario",
            command=self.run_scenario,
            bg="#2E7D32",
            fg="white",
            activebackground="#1B5E20",
            activeforeground="white",
            relief=tk.FLAT,
            padx=8,
            pady=6,
            width=28,
            cursor="hand2",
            font=("Segoe UI", 9, "bold"),
        )
        self.run_button.pack(fill=tk.X, pady=(10, 4))
        export_scenario_cb = ttk.Checkbutton(
            parent,
            text="Export scenario summary CSV",
            variable=self.export_scenario_csv,
        )
        export_scenario_cb.pack(anchor="w")
        Tooltip(
            export_scenario_cb,
            "When enabled, saves only compact dashboard summary CSV (no full raw export).",
        )
        retirement_cb = ttk.Checkbutton(
            parent,
            text="Enable fossil retirement engine",
            variable=self.retirement_engine_enabled,
        )
        retirement_cb.pack(anchor="w", pady=(2, 0))
        Tooltip(
            retirement_cb,
            (
                "ON: use the current thesis retirement engine: technical lifetime gate plus "
                "carbon/profitability retirement pressure after 5 negative-margin years.\n"
                "OFF: disable both technical lifetime retirement and profitability-retirement "
                "pressure. This is useful for retirement-ablation diagnostics, but can be slow "
                "because fossil units remain in the dispatch/expansion state longer. The "
                "dashboard automatically trims export-only buffers before rendering to avoid "
                "Tk memory pressure."
            ),
        )
        full_mechanism_cb = ttk.Checkbutton(
            parent,
            text="Export mechanism output for selected scenario (safe core)",
            variable=self.scenario_full_mechanism_export,
        )
        full_mechanism_cb.pack(anchor="w", pady=(2, 0))
        Tooltip(
            full_mechanism_cb,
            (
                "When enabled, the selected scenario exports dashboard-safe mechanism tables "
                "(compact summary, national/regional results, reliability, transition chain, "
                "retirement cases, build timeline, and run-config.json). Raw machine-mapping "
                "and full market ledger dumps are intentionally omitted here because they can "
                "exhaust Tk graphics memory during retirement-ablation diagnostics."
            ),
        )

        ttk.Separator(parent).pack(fill=tk.X, pady=8)
        ttk.Label(parent, text="Tipping Study Setup", font=(
            "Segoe UI", 10, "bold")).pack(anchor="w")
        row2 = ttk.Frame(parent)
        row2.pack(fill=tk.X, pady=2)
        lhs_label = ttk.Label(row2, text="LHS samples")
        lhs_label.pack(side=tk.LEFT)
        lhs_spin = ttk.Spinbox(
            row2, from_=1, to=200, textvariable=self.exp_samples, width=6
        )
        lhs_spin.pack(side=tk.LEFT, padx=4)
        ttk.Label(row2, text="Replicates per sample").pack(
            side=tk.LEFT, padx=(8, 2))
        ttk.Spinbox(row2, from_=1, to=20, textvariable=self.exp_replicates, width=5).pack(
            side=tk.LEFT, padx=4)
        lhs_tip = "Number of Latin Hypercube points. Higher values improve uncertainty coverage but increase runtime."
        Tooltip(lhs_label, lhs_tip)
        Tooltip(lhs_spin, lhs_tip)

        row3 = ttk.Frame(parent)
        row3.pack(fill=tk.X, pady=2)
        workers_label = ttk.Label(row3, text="Parallel workers")
        workers_label.pack(side=tk.LEFT)
        workers_spin = ttk.Spinbox(row3, from_=1, to=4, textvariable=self.exp_parallel_workers, width=5)
        workers_spin.pack(side=tk.LEFT, padx=4)
        row3_options = ttk.Frame(parent)
        row3_options.pack(fill=tk.X, pady=(1, 2))
        fast_cb = ttk.Checkbutton(
            row3_options,
            text="Study fast mode (skip reliability + logs)",
            variable=self.exp_fast_mode,
        )
        fast_cb.pack(anchor="w")
        hyst_cb = ttk.Checkbutton(
            row3_options,
            text="Hysteresis ETS pause",
            variable=self.exp_hysteresis_pause,
        )
        hyst_cb.pack(anchor="w")
        ets_off_cb = ttk.Checkbutton(
            row3_options,
            text="Disable carbon pricing entirely (ETS OFF)",
            variable=self.exp_disable_carbon_pricing,
        )
        ets_off_cb.pack(anchor="w")
        Tooltip(
            workers_label,
            "Number of worker processes for tipping-study batches. Higher is faster but uses more RAM/CPU.",
        )
        Tooltip(
            workers_spin,
            "Set to 1 for single-process deterministic execution, or >1 for multiprocessing.",
        )
        Tooltip(
            fast_cb,
            "Skip reliability matrix and detailed market row logs during tipping-study runs. Market sessions are still simulated.",
        )
        Tooltip(
            hyst_cb,
            "If RE share stays above 50% for 3 consecutive years, pause ETS from the next year to test fossil rebound.",
        )
        Tooltip(
            ets_off_cb,
            "Tipping-study mode only: turn off ETS and carbon-price/compliance feedback. "
            "Dispatch and expansion pathways still run. "
            "With case 'no_psam_weak_benchmark', this is the thesis ETS-off null control.",
        )

        campaign_row = ttk.Frame(parent)
        campaign_row.pack(fill=tk.X, pady=(2, 4))
        campaign_label = ttk.Label(campaign_row, text="Campaign ID")
        campaign_label.pack(side=tk.LEFT)
        campaign_entry = ttk.Entry(campaign_row, textvariable=self.tipping_campaign_id, width=24)
        campaign_entry.pack(side=tk.LEFT, padx=4)
        campaign_hint = ttk.Label(campaign_row, text="(optional)")
        campaign_hint.pack(side=tk.LEFT, padx=(2, 0))
        Tooltip(
            campaign_label,
            "Optional campaign folder key. "
            "When set, tipping-study and sensitivity outputs are grouped under "
            "output/tipping-study/campaigns/<campaign_id>/.",
        )
        Tooltip(
            campaign_entry,
            "Use a stable campaign ID to keep all related series/cumulative/sensitivity outputs together.",
        )

        ttk.Label(parent, text="Active uncertainties").pack(
            anchor="w", pady=(6, 2))
        cb_demand = ttk.Checkbutton(
            parent, text="Demand growth", variable=self.uq_demand)
        cb_fuel = ttk.Checkbutton(
            parent, text="Fuel price index", variable=self.uq_fuel)
        cb_return = ttk.Checkbutton(
            parent, text="Renewable return requirement", variable=self.uq_return)
        cb_learning = ttk.Checkbutton(
            parent, text="Technology learning trend", variable=self.uq_learning)
        cb_demand.pack(anchor="w")
        cb_fuel.pack(anchor="w")
        cb_return.pack(anchor="w")
        cb_learning.pack(anchor="w")
        Tooltip(cb_demand, "Scale annual demand growth trajectory across all years.")
        Tooltip(cb_fuel, "Scale fuel prices that shape dispatch merit order and costs.")
        Tooltip(cb_return, "Scale required return for renewable investment decisions.")
        Tooltip(cb_learning,
                "Scale technology cost learning trend: slow=1.25x, central=1.00x, fast=0.75x.")

        self.study_button = tk.Button(
            parent,
            text="Run Tipping Study",
            command=self.run_tipping_experiment,
            bg="#F57C00",
            fg="white",
            activebackground="#E65100",
            activeforeground="white",
            relief=tk.FLAT,
            padx=8,
            pady=6,
            width=28,
            cursor="hand2",
            font=("Segoe UI", 9, "bold"),
        )
        self.study_button.pack(fill=tk.X, pady=(8, 0))
        self.sensitivity_button = tk.Button(
            parent,
            text="Run Slider Sensitivity Campaign",
            command=self.run_slider_sensitivity_campaign,
            bg="#6A1B9A",
            fg="white",
            activebackground="#4A148C",
            activeforeground="white",
            relief=tk.FLAT,
            padx=8,
            pady=6,
            width=28,
            cursor="hand2",
            font=("Segoe UI", 9, "bold"),
        )
        self.sensitivity_button.pack(fill=tk.X, pady=(6, 0))
        Tooltip(
            self.sensitivity_button,
            "Runs compact one-factor slider sweeps into a campaign folder and builds sensitivity tables/figures.",
        )
        self.interaction_benchmark_phi_button = tk.Button(
            parent,
            text="Run Interaction: Benchmark x Phi",
            command=lambda: self.run_targeted_interaction_campaign("benchmark_phi"),
            bg="#455A64",
            fg="white",
            activebackground="#263238",
            activeforeground="white",
            relief=tk.FLAT,
            padx=8,
            pady=5,
            width=28,
            cursor="hand2",
            font=("Segoe UI", 9, "bold"),
        )
        self.interaction_benchmark_phi_button.pack(fill=tk.X, pady=(6, 0))
        Tooltip(
            self.interaction_benchmark_phi_button,
            "Runs a 2x2+center targeted interaction: benchmark tightening x PSAM phi, 3+ paired seeds.",
        )
        self.interaction_phi_rho_button = tk.Button(
            parent,
            text="Run Interaction: Phi x Rho",
            command=lambda: self.run_targeted_interaction_campaign("phi_rho"),
            bg="#455A64",
            fg="white",
            activebackground="#263238",
            activeforeground="white",
            relief=tk.FLAT,
            padx=8,
            pady=5,
            width=28,
            cursor="hand2",
            font=("Segoe UI", 9, "bold"),
        )
        self.interaction_phi_rho_button.pack(fill=tk.X, pady=(6, 0))
        Tooltip(
            self.interaction_phi_rho_button,
            "Runs a 2x2+center targeted PSAM corridor interaction: phi x rho with benchmark fixed at 2%.",
        )
        export_tipping_cb = ttk.Checkbutton(
            parent,
            text="Export tipping-study CSV/figures",
            variable=self.export_tipping_csv,
        )
        export_tipping_cb.pack(anchor="w")
        Tooltip(
            export_tipping_cb,
            "Optional full tipping-study CSV/figure export. Right-panel RQ/EOI summary files are always exported.",
        )
        self.cumulative_button = tk.Button(
            parent,
            text="Build Cumulative Package (Select Folders)",
            command=self.run_cumulative_report_package,
            bg="#1565C0",
            fg="white",
            activebackground="#0D47A1",
            activeforeground="white",
            relief=tk.FLAT,
            padx=8,
            pady=6,
            width=28,
            cursor="hand2",
            font=("Segoe UI", 9, "bold"),
        )
        self.cumulative_button.pack(fill=tk.X, pady=(6, 0))
        Tooltip(
            self.cumulative_button,
            "Build cumulative tipping report from selected study folders "
            "(popup selector + progress monitor).",
        )
        ttk.Label(parent, textvariable=self.status_var, wraplength=300,
                  justify=tk.LEFT).pack(anchor="w", pady=(8, 0))
        self.case_name.trace_add("write", self._on_case_change)
        self._apply_case_ui_state()

    def _build_psam_explainer(self, parent: ttk.Frame) -> None:
        box = ttk.LabelFrame(parent, text="PSAM Logic Explorer (Drag Handles)")
        box.pack(fill=tk.X, pady=(8, 6))
        ttk.Label(
            box,
            text=(
                "Drag PHI, RHO, m_min, CAP handles directly. "
                "Top graph shows reserve rule, bottom graph shows maximum-allowance issuance cap."
            ),
            wraplength=300,
            justify=tk.LEFT,
        ).pack(anchor="w", padx=6, pady=(2, 2))
        ttk.Label(box, textvariable=self.psam_info_var, justify=tk.LEFT, wraplength=312).pack(
            anchor="w", padx=6, pady=(0, 2)
        )
        self.psam_fig = Figure(figsize=(4.9, 3.9), dpi=100, constrained_layout=True)
        gs = self.psam_fig.add_gridspec(2, 1, height_ratios=[2.3, 1.0])
        self.psam_ax_flow = self.psam_fig.add_subplot(gs[0, 0])
        self.psam_ax_cap = self.psam_fig.add_subplot(gs[1, 0])
        self.psam_canvas = FigureCanvasTkAgg(self.psam_fig, master=box)
        widget = self.psam_canvas.get_tk_widget()
        widget.pack(fill=tk.X, expand=True)
        Tooltip(
            widget,
            "Interactive explainer of the MSR/PSAM corridor. Drag markers to tune slider values visually.",
        )
        if not self._psam_trace_bound:
            for var in (
                self.psam_intake_rate_phi,
                self.psam_min_adjustment_share_rho,
                self.psam_min_adjustment_mtco2,
                self.bau_issuance_ceiling_share,
            ):
                var.trace_add("write", self._on_psam_var_change)
            self._psam_trace_bound = True
        self.psam_canvas.mpl_connect("button_press_event", self._on_psam_press)
        self.psam_canvas.mpl_connect("motion_notify_event", self._on_psam_move)
        self.psam_canvas.mpl_connect("button_release_event", self._on_psam_release)
        self._refresh_psam_explainer()

    def _on_psam_var_change(self, _var_name: str, _index: str, _mode: str) -> None:
        self._refresh_psam_explainer()

    def _refresh_psam_explainer(self) -> None:
        if self.psam_fig is None or self.psam_ax_flow is None or self.psam_ax_cap is None or self.psam_canvas is None:
            return
        cap_ref_mtco2 = self._psam_cap_reference_mtco2()
        phi = max(0.15, min(0.35, _to_float(self.psam_intake_rate_phi.get())))
        rho = max(0.008, min(0.050, _to_float(self.psam_min_adjustment_share_rho.get())))
        m_min_mtco2 = max(1.0, min(35.0, _to_float(self.psam_min_adjustment_mtco2.get())))
        m_min_share = m_min_mtco2 / cap_ref_mtco2
        m_share = max(m_min_share, rho)
        kappa = 0.50
        u_t = m_share / max(phi, 1e-9)
        l_t = kappa * u_t
        c_t = u_t / max(1.0 - phi, 1e-9)
        cap_share = max(0.70, min(1.00, _to_float(self.bau_issuance_ceiling_share.get())))

        # Keep PSAM explainer readable while still covering loose and tight corridor ranges.
        x_max = min(0.60, max(0.16, c_t * 1.85, u_t * 2.10))
        x = np.linspace(0.0, x_max, 300)
        y = np.zeros_like(x)
        for idx, bank_share in enumerate(x):
            if bank_share > c_t:
                y[idx] = phi * bank_share
            elif bank_share > u_t:
                y[idx] = bank_share - u_t
            elif bank_share < l_t:
                y[idx] = -m_share
            else:
                y[idx] = 0.0

        ax_flow = self.psam_ax_flow
        ax_cap = self.psam_ax_cap
        ax_flow.clear()
        ax_cap.clear()
        l_disp = max(0.0, min(l_t, x_max * 0.94))
        u_disp = max(l_disp, min(u_t, x_max * 0.96))
        c_disp = max(u_disp, min(c_t, x_max * 0.98))
        ax_flow.axvspan(0.0, l_disp, color="#FDECEA", alpha=0.50)
        ax_flow.axvspan(l_disp, u_disp, color="#F5F5F5", alpha=0.65)
        ax_flow.axvspan(u_disp, c_disp, color="#E8F2FF", alpha=0.55)
        ax_flow.axvspan(c_disp, x_max, color="#E7F7EA", alpha=0.45)
        ax_flow.plot(x, y, color="#4E79A7", linewidth=2.0)
        ax_flow.axvline(l_disp, color="#59A14F", linestyle="--", linewidth=1.0)
        ax_flow.axvline(u_disp, color="#F28E2B", linestyle="--", linewidth=1.0)
        ax_flow.axvline(c_disp, color="#E15759", linestyle="--", linewidth=1.0)
        ax_flow.axhline(-m_share, color="#B07AA1", linestyle=":", linewidth=1.2)
        ax_flow.axhline(-rho, color="#76B7B2", linestyle=":", linewidth=1.0)
        ax_flow.axhline(-m_min_share, color="#9C755F", linestyle=":", linewidth=1.0)
        phi_x = min(max(0.55, u_t * 1.05), x_max * 0.90)
        phi_y = phi * phi_x
        rho_x = x_max * 0.08
        rho_y = -rho
        mmin_x = x_max * 0.16
        mmin_y = -m_min_share
        ax_flow.scatter([phi_x], [phi_y], color="#E15759", s=40, zorder=5)
        ax_flow.scatter([rho_x], [rho_y], color="#76B7B2", s=40, zorder=5)
        ax_flow.scatter([mmin_x], [mmin_y], color="#9C755F", s=40, zorder=5)
        ax_flow.text(phi_x, phi_y, " PHI", fontsize=8, va="center")
        ax_flow.text(rho_x, rho_y, " RHO", fontsize=8, va="center")
        ax_flow.text(mmin_x, mmin_y, " m_min", fontsize=8, va="center")
        ax_flow.set_title("Reserve Flow Rule", fontsize=9)
        ax_flow.set_xlabel("Bank / Annual-cap ref.")
        ax_flow.set_ylabel("Flow / Annual-cap ref.")
        ax_flow.grid(True, alpha=0.25)
        ax_flow.set_xlim(0.0, x_max)
        y_min = -max(0.06, m_share * 1.55, rho * 1.30, m_min_share * 1.30)
        y_max = max(0.03, phi * max(x_max, c_t) * 1.15)
        ax_flow.set_ylim(y_min, y_max)
        ax_flow.set_xticks(np.linspace(0.0, x_max, 6))

        ax_cap.fill_between([0.0, 1.0], [0.0, 0.0], [cap_share, cap_share], color="#FFE0B2", alpha=0.8)
        ax_cap.axhline(1.0, color="#B0BEC5", linewidth=1.0, linestyle=":")
        ax_cap.axhline(cap_share, color="#EF6C00", linewidth=2.2)
        ax_cap.scatter([0.92], [cap_share], color="#EF6C00", s=42, zorder=5)
        ax_cap.text(0.94, cap_share, " CAP", fontsize=8, va="center")
        ax_cap.set_title("Annual Issuance Ceiling Relative to Annual-cap Ref.", fontsize=9)
        ax_cap.set_xlim(0.0, 1.0)
        ax_cap.set_ylim(0.60, 1.00)
        ax_cap.set_xticks([])
        ax_cap.set_ylabel("Allowed / Annual-cap Ref.")
        ax_cap.grid(True, axis="y", alpha=0.25)

        l_mtco2 = l_t * cap_ref_mtco2
        u_mtco2 = u_t * cap_ref_mtco2
        c_mtco2 = c_t * cap_ref_mtco2
        rho_mtco2 = rho * cap_ref_mtco2
        m_release_mtco2 = max(m_min_mtco2, rho_mtco2)
        lock_msg = "" if self._psam_controls_enabled else " | Controls locked by current scenario."
        self.psam_info_var.set(
            (
                f"Reference annual cap ({_PSAM_CAP_REFERENCE_YEAR}) {cap_ref_mtco2:.1f} MtCO2/yr | Thresholds: L={l_mtco2:.1f}, U={u_mtco2:.1f}, C={c_mtco2:.1f} Mt bank.\n"
                f"Rule: bank<L => release floor {m_release_mtco2:.1f} Mt; L-U => no action; bank>U => absorb (slope phi), >C => stronger absorb.\n"
                f"phi={phi:.2f}, rho={rho:.3f} ({rho_mtco2:.1f} Mt), m_min={m_min_mtco2:.1f} Mt, CAP={cap_share:.2f}*Ref "
                f"| U/Ref={u_t:.3f}, L/Ref={l_t:.3f}, C/Ref={c_t:.3f}.{lock_msg}"
            )
        )

        self._psam_handle_coords = {
            "phi": (phi_x, phi_y),
            "rho": (rho_x, rho_y),
            "mmin": (mmin_x, mmin_y),
            "cap": (0.92, cap_share),
        }
        self.psam_canvas.draw_idle()

    def _psam_cap_reference_mtco2(self) -> float:
        return _series_value_bidirectional(_PSAM_CAP_ARED_ANCHOR_MTCO2, _PSAM_CAP_REFERENCE_YEAR)

    def _on_steady_rise_toggle(self) -> None:
        if bool(self.steady_rise_package.get()):
            # Keep package values explicit so runs remain reproducible even when sliders were changed before.
            # Tight design calibration (MSR/PSAM logic):
            # U ~= 7% cap, m ~= phi*U ~= 2.1% cap, with conservative release.
            self.bau_issuance_ceiling_share.set(1.00)
            self.psam_intake_rate_phi.set(0.30)
            self.psam_min_adjustment_share_rho.set(0.021)
            self.psam_min_adjustment_mtco2.set(7.3)
            self.status_var.set("Steady rise package enabled (tight-design PSAM over ARED-based annual cap).")
        else:
            self.status_var.set("Steady rise package disabled.")
        self._refresh_psam_explainer()

    def _on_psam_press(self, event: Any) -> None:
        if not self._psam_controls_enabled:
            self._psam_drag_target = None
            return
        if event.inaxes is None or event.xdata is None or event.ydata is None:
            self._psam_drag_target = None
            return
        if self.psam_ax_flow is not None and event.inaxes is self.psam_ax_flow:
            x_max = max(_to_float(self.psam_ax_flow.get_xlim()[1]), 1.0)
            tol_x = max(0.03, 0.06 * x_max)
            tol_y = 0.04
            for name in ("phi", "rho", "mmin"):
                hx, hy = self._psam_handle_coords.get(name, (float("inf"), float("inf")))
                if abs(_to_float(event.xdata) - hx) <= tol_x and abs(_to_float(event.ydata) - hy) <= tol_y:
                    self._psam_drag_target = name
                    return
        if self.psam_ax_cap is not None and event.inaxes is self.psam_ax_cap:
            hx, hy = self._psam_handle_coords.get("cap", (0.92, 0.5))
            if abs(_to_float(event.xdata) - hx) <= 0.12 and abs(_to_float(event.ydata) - hy) <= 0.06:
                self._psam_drag_target = "cap"
                return
        self._psam_drag_target = None

    def _on_psam_move(self, event: Any) -> None:
        if self._psam_drag_target is None or event.xdata is None or event.ydata is None:
            return
        target = self._psam_drag_target
        if target == "phi":
            x = max(0.05, _to_float(event.xdata))
            y = max(0.0, _to_float(event.ydata))
            phi = _quantize(max(0.15, min(0.35, y / max(x, 1e-9))), 0.01)
            self.psam_intake_rate_phi.set(phi)
        elif target == "rho":
            rho = _quantize(max(0.008, min(0.050, -_to_float(event.ydata))), 0.001)
            self.psam_min_adjustment_share_rho.set(rho)
        elif target == "mmin":
            m_share = max(0.004, min(0.12, -_to_float(event.ydata)))
            cap_ref_mtco2 = self._psam_cap_reference_mtco2()
            m_min = max(1.0, min(35.0, round(m_share * cap_ref_mtco2, 1)))
            self.psam_min_adjustment_mtco2.set(m_min)
        elif target == "cap":
            cap = _quantize(max(0.70, min(1.00, _to_float(event.ydata))), 0.01)
            self.bau_issuance_ceiling_share.set(cap)

    def _on_psam_release(self, _event: Any) -> None:
        self._psam_drag_target = None

    def _build_center_views(self, parent: ttk.Frame) -> None:
        head = ttk.Frame(parent)
        head.pack(fill=tk.X)
        ttk.Label(head, text="Interaction Map", font=(
            "Segoe UI", 11, "bold")).pack(side=tk.LEFT, anchor="w")
        ttk.Label(head, textvariable=self.timeline_label_var).pack(
            side=tk.LEFT, padx=(12, 6))
        ttk.Button(
            head,
            text="<<",
            width=3,
            command=lambda: self._step_timeline_year(-1),
        ).pack(side=tk.LEFT, padx=(0, 2))
        ttk.Button(
            head,
            text="<",
            width=3,
            command=lambda: self._step_timeline_session(-1),
        ).pack(side=tk.LEFT, padx=(0, 2))
        ttk.Button(
            head,
            text=">",
            width=3,
            command=lambda: self._step_timeline_session(1),
        ).pack(side=tk.LEFT, padx=(0, 2))
        ttk.Button(
            head,
            text=">>",
            width=3,
            command=lambda: self._step_timeline_year(1),
        ).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(head, textvariable=self.timeline_play_text,
                   command=self._toggle_timeline).pack(side=tk.LEFT)
        self.timeline_scale = tk.Scale(
            head,
            from_=_FIXED_START_YEAR,
            to=_FIXED_FINAL_YEAR,
            orient=tk.HORIZONTAL,
            resolution=1,
            showvalue=False,
            variable=self.timeline_year,
            command=self._on_timeline_scale,
            length=260,
        )
        self.timeline_scale.pack(side=tk.RIGHT, fill=tk.X, expand=False)
        split = ttk.Panedwindow(parent, orient=tk.VERTICAL)
        split.pack(fill=tk.BOTH, expand=True)
        map_host = ttk.Frame(split)
        merit_host = ttk.Frame(split)
        split_any: Any = split
        split_any.add(map_host, weight=4)
        split_any.add(merit_host, weight=2)

        self.map_fig = Figure(figsize=(10.6, 4.2), dpi=100)
        self.map_ax = self.map_fig.add_subplot(111)
        self.map_fig.subplots_adjust(left=0.06, right=0.88, bottom=0.11, top=0.90)
        self.map_canvas = FigureCanvasTkAgg(self.map_fig, master=map_host)
        self.map_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.map_canvas.mpl_connect("button_press_event", self._on_map_click)
        self._draw_interaction_placeholder("Run Scenario to render map.")

        merit_head = ttk.Frame(merit_host)
        merit_head.pack(fill=tk.X, pady=(2, 0))
        ttk.Label(
            merit_head,
            textvariable=self.merit_title_var,
            font=("Segoe UI", 10, "bold"),
        ).pack(side=tk.LEFT, anchor="w")
        self.merit_fig = Figure(figsize=(10.6, 2.6), dpi=100)
        self.merit_axes = [self.merit_fig.add_subplot(111)]
        self.merit_canvas = FigureCanvasTkAgg(self.merit_fig, master=merit_host)
        self.merit_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self._draw_merit_placeholder("Run Scenario to render merit-order view.")

        trace_box = ttk.LabelFrame(parent, text="Decision Trace")
        trace_box.pack(fill=tk.X, pady=(6, 0))
        ttk.Label(trace_box, textvariable=self.decision_trace,
                  wraplength=980, justify=tk.LEFT).pack(anchor="w", padx=6, pady=6)

    def _build_tipping_panel(self, parent: ttk.Frame) -> None:
        ttk.Label(parent, text="Tipping Monitor", font=(
            "Segoe UI", 11, "bold")).pack(anchor="w")
        progress_row = ttk.Frame(parent)
        progress_row.pack(fill=tk.X, pady=(6, 2))
        ttk.Label(progress_row, textvariable=self.compute_status_var, justify=tk.LEFT).pack(
            side=tk.LEFT, anchor="w"
        )
        ttk.Label(progress_row, textvariable=self.compute_eta_var).pack(side=tk.RIGHT, anchor="e", padx=(8, 0))
        ttk.Label(progress_row, textvariable=self.compute_pct_var).pack(side=tk.RIGHT, anchor="e")
        self.compute_progress_bar = ttk.Progressbar(
            parent,
            orient=tk.HORIZONTAL,
            mode="determinate",
            maximum=100.0,
            value=0.0,
        )
        self.compute_progress_bar.pack(fill=tk.X, pady=(0, 8))
        score_label = ttk.Label(parent, textvariable=self.score_var, font=(
            "Segoe UI", 28, "bold"))
        score_label.pack(anchor="center", pady=(8, 4))
        score_tip = (
            "Tipping proximity index (0-100). Higher means closer to a sustained transition. "
            "Computed from RE share, reliability pass ratio, and carbon-price direction."
        )
        Tooltip(score_label, score_tip)
        self.score_bar = ttk.Progressbar(
            parent, orient=tk.HORIZONTAL, mode="determinate", maximum=100, value=0)
        self.score_bar.pack(fill=tk.X, pady=(0, 10))
        Tooltip(self.score_bar, score_tip)
        def _add_indicator_row(host: tk.Misc, text_var: tk.StringVar, tip_text: str) -> ttk.Label:
            row = ttk.Frame(host)
            row.pack(anchor="w", pady=2, fill=tk.X)
            tip_anchor = ttk.Label(row, text="[?]", width=3, justify=tk.LEFT)
            tip_anchor.pack(side=tk.LEFT, anchor="w")
            Tooltip(
                tip_anchor,
                tip_text,
            )
            value_label = ttk.Label(row, textvariable=text_var, justify=tk.LEFT)
            value_label.pack(side=tk.LEFT, anchor="w", fill=tk.X, expand=True)
            return value_label

        signal_price = _add_indicator_row(
            parent,
            self.price_signal_var,
            "Shows whether carbon price is rising over time, which indicates tightening pressure."
        )
        signal_eoi = _add_indicator_row(
            parent,
            self.eoi_signal_var,
            "Early warning from detrended autocorrelation and variance: higher values can indicate approach to transition."
        )
        signal_invest = _add_indicator_row(
            parent,
            self.invest_signal_var,
            "Tracks renewable generation share momentum as practical evidence of transition acceleration."
        )
        signal_bsr = _add_indicator_row(
            parent,
            self.bsr_signal_var,
            "Demand-to-supply pressure in the allowance market; values above 1 indicate scarcity pressure."
        )
        signal_saving = _add_indicator_row(
            parent,
            self.compliance_saving_var,
            "Compares actual compliance cost against no-trade penalty baseline to show policy cost effectiveness."
        )
        rq = ttk.LabelFrame(parent, text="Research Question Monitor")
        rq.pack(fill=tk.BOTH, expand=True, pady=(8, 0))
        rq1 = _add_indicator_row(
            rq,
            self.rq1_var,
            "Early-opportunity interpretation: are warning indicators signaling approach to a tipping boundary?"
        )
        rq2 = _add_indicator_row(
            rq,
            self.rq2_var,
            "Transition evidence and timing: identifies whether sustained renewable-share tipping is reached and when."
        )
        rq3 = _add_indicator_row(
            rq,
            self.rq3_var,
            "Design attribution: summarizes the selected policy package impact relative to baseline."
        )
        participant_box = ttk.LabelFrame(parent, text="Active Plant List (Selected Year)")
        participant_box.pack(fill=tk.BOTH, expand=False, pady=(8, 0))
        participant_scroll = ttk.Scrollbar(participant_box, orient=tk.VERTICAL)
        self.participant_listbox = tk.Listbox(
            participant_box,
            height=7,
            yscrollcommand=participant_scroll.set,
            font=("Consolas", 9),
        )
        participant_listbox_any: Any = self.participant_listbox

        def _participant_listbox_yview(*args: Any) -> Any:
            return participant_listbox_any.yview(*args)

        participant_scroll.configure(command=_participant_listbox_yview)
        participant_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.participant_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        trade_box = ttk.LabelFrame(parent, text="Successful Trades (Selected Year)")
        trade_box.pack(fill=tk.BOTH, expand=True, pady=(8, 0))
        trade_scroll = ttk.Scrollbar(trade_box, orient=tk.VERTICAL)
        trade_scroll_x = ttk.Scrollbar(trade_box, orient=tk.HORIZONTAL)
        self.trade_listbox = tk.Listbox(
            trade_box,
            height=14,
            yscrollcommand=trade_scroll.set,
            xscrollcommand=trade_scroll_x.set,
            font=("Consolas", 9),
        )
        trade_listbox_any: Any = self.trade_listbox

        def _trade_listbox_yview(*args: Any) -> Any:
            return trade_listbox_any.yview(*args)

        def _trade_listbox_xview(*args: Any) -> Any:
            return trade_listbox_any.xview(*args)

        trade_scroll.configure(command=_trade_listbox_yview)
        trade_scroll_x.configure(command=_trade_listbox_xview)
        trade_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        trade_scroll_x.pack(side=tk.BOTTOM, fill=tk.X)
        self.trade_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self._right_wrap_labels.extend(
            [signal_price, signal_eoi, signal_invest, signal_bsr, signal_saving, rq1, rq2, rq3]
        )
        parent.bind("<Configure>", self._on_right_panel_resize)

    def _init_bottom_figures(self) -> None:
        self.fig_transition: Any = Figure(figsize=(8.8, 3.6), dpi=100)
        self.ax_transition: Any = self.fig_transition.add_subplot(111)
        self.canvas_transition: Any = FigureCanvasTkAgg(
            self.fig_transition, master=self.tab_transition)
        self.canvas_transition.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self.fig_carbon: Any = Figure(figsize=(8.8, 3.8), dpi=100)
        self.ax_carbon: Any = self.fig_carbon.add_subplot(121)
        self.ax_carbon_volume: Any = self.ax_carbon.twinx()
        self.ax_carbon_intensity: Any = self.fig_carbon.add_subplot(122)
        self.canvas_carbon: Any = FigureCanvasTkAgg(
            self.fig_carbon, master=self.tab_carbon)
        self.canvas_carbon.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self.fig_system: Any = Figure(figsize=(10.6, 6.2), dpi=100)
        self.ax_sys_prod: Any = self.fig_system.add_subplot(221)
        self.ax_sys_em: Any = self.fig_system.add_subplot(222)
        self.ax_sys_cap: Any = self.fig_system.add_subplot(223)
        self.ax_sys_trade: Any = self.fig_system.add_subplot(224)
        self.canvas_system: Any = FigureCanvasTkAgg(
            self.fig_system, master=self.tab_system)
        self.canvas_system.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def _base_config_kwargs(self) -> dict[str, Any]:
        start_year = _FIXED_START_YEAR
        final_year = _FIXED_FINAL_YEAR
        if final_year < start_year:
            raise ValueError("Final year must be greater than or equal to start year.")
        steady_pkg = bool(self.steady_rise_package.get())
        retirement_engine_on = bool(self.retirement_engine_enabled.get())
        return {
            "data_dir": Path(self.data_dir.get()),
            "start_year": start_year,
            "final_year": final_year,
            "calibration_start_year": int(self.calibration_start_year.get()),
            "validation_start_year": int(self.validation_start_year.get()),
            "policy_start_year": int(self.policy_start_year.get()),
            "output_currency": self.output_currency.get(),
            "enable_carbon_market": True,
            "benchmark_tightening_rate": _quantize(_to_float(self.benchmark_tightening_rate.get()), 0.002),
            "auction_share": _to_float(self.auction_share.get()),
            "psam_intake_rate_phi": _to_float(self.psam_intake_rate_phi.get()),
            "psam_min_adjustment_share_rho": _to_float(self.psam_min_adjustment_share_rho.get()),
            "psam_min_adjustment_mtco2": _to_float(self.psam_min_adjustment_mtco2.get()),
            "scarcity_trigger": _to_float(self.scarcity_trigger.get()),
            "priority_trade_overrules": bool(self.priority_trade_overrules.get()),
            "enable_carbon_credit_compliance": bool(self.allow_carbon_credit_compliance.get()),
            "carbon_credit_max_phase": 2,
            "enable_hysteresis_ets_pause": bool(self.exp_hysteresis_pause.get()),
            "hysteresis_re_share_threshold": 0.50,
            "hysteresis_consecutive_years": 3,
            "reserve_absorb_share": _to_float(self.auction_share.get()) * 0.6,
            "price_floor": _to_float(self.price_floor.get()),
            "price_ceiling": _to_float(self.price_ceiling.get()),
            "bau_issuance_ceiling_share": _to_float(self.bau_issuance_ceiling_share.get()),
            "steady_rise_package_enabled": steady_pkg,
            "enable_allowance_vintage_expiry": True,
            "allowance_vintage_expiry_years": 2,
            "enable_intra_year_expected_price_update": True,
            "enforce_renewable_merit_priority": True,
            "enforce_operating_lifetime_retirement": retirement_engine_on,
            "enable_profitability_retirement": retirement_engine_on,
            "retirement_negative_margin_years": 5 if retirement_engine_on else 999,
            "retirement_min_age_mode": "lifetime",
            "retirement_min_age_years": 15,
            # Dashboard runs keep raw market ledgers off by default. The
            # mechanism-export checkbox writes a dashboard-safe core export
            # after the run instead of retaining every plant/session ledger in
            # Tk memory; this prevents retirement-ablation runs from exhausting
            # the GUI pixmap allocator.
            "skip_detailed_market_records": True,
            "enable_explicit_sell_store_rule": True,
            "sell_store_tightening_weight": 0.60,
            "sell_store_price_weight": 0.20,
            "sell_store_max_reserve_share": 0.70,
            "expected_price_lambda": _to_float(self.expected_price_lambda.get()),
            "expected_price_rho": _to_float(self.expected_price_rho.get()),
            "enable_behavioral_learning": True,
            "behavioral_learning_rate": 0.30,
            "demand_growth_multiplier": _to_float(self.demand_growth_multiplier.get()),
            "fuel_price_multiplier": _to_float(self.fuel_price_multiplier.get()),
            "renewable_return_multiplier": _to_float(self.renewable_return_multiplier.get()),
            "technology_learning_multiplier": _to_float(self.technology_learning_multiplier.get()),
            "rng_seed": int(self.rng_seed.get()),
            "market_rng_seed": int(self.rng_seed.get()),
            "carbon_scope_schedule": {
                int(self.policy_start_year.get()): ["coal"],
                int(self.scope_gas_year.get()): ["coal", "gas"],
                int(self.scope_diesel_year.get()): ["coal", "gas", "diesel"],
            },
            "carbon_phase_schedule": {
                int(self.policy_start_year.get()): 1,
                int(self.scope_gas_year.get()): 2,
                int(self.scope_diesel_year.get()): 3,
            },
        }

    def _baseline_key(self, base_cfg: dict[str, Any]) -> tuple[Any, ...]:
        schedule = cast(dict[int, list[str]], base_cfg.get("carbon_scope_schedule", {}))
        schedule_items = tuple(
            (int(year), tuple(str(f) for f in fuels))
            for year, fuels in sorted(schedule.items(), key=lambda kv: kv[0])
        )
        phase_schedule = cast(dict[int, int], base_cfg.get("carbon_phase_schedule", {}))
        phase_items = tuple(
            (int(year), int(phase))
            for year, phase in sorted(phase_schedule.items(), key=lambda kv: kv[0])
        )
        return (
            int(base_cfg["start_year"]),
            int(base_cfg["final_year"]),
            int(base_cfg["calibration_start_year"]),
            int(base_cfg["validation_start_year"]),
            int(base_cfg["policy_start_year"]),
            str(base_cfg["output_currency"]),
            float(base_cfg["demand_growth_multiplier"]),
            float(base_cfg["fuel_price_multiplier"]),
            float(base_cfg["renewable_return_multiplier"]),
            float(base_cfg["technology_learning_multiplier"]),
            float(base_cfg["expected_price_lambda"]),
            float(base_cfg["expected_price_rho"]),
            bool(base_cfg["enable_behavioral_learning"]),
            float(base_cfg["behavioral_learning_rate"]),
            int(base_cfg["rng_seed"]),
            float(base_cfg["benchmark_tightening_rate"]),
            float(base_cfg["auction_share"]),
            float(base_cfg["psam_intake_rate_phi"]),
            float(base_cfg["psam_min_adjustment_share_rho"]),
            float(base_cfg["psam_min_adjustment_mtco2"]),
            bool(base_cfg["priority_trade_overrules"]),
            bool(base_cfg["enable_carbon_credit_compliance"]),
            int(base_cfg["carbon_credit_max_phase"]),
            bool(base_cfg["enable_hysteresis_ets_pause"]),
            float(base_cfg["bau_issuance_ceiling_share"]),
            bool(base_cfg["steady_rise_package_enabled"]),
            bool(base_cfg["enable_allowance_vintage_expiry"]),
            int(base_cfg["allowance_vintage_expiry_years"]),
            bool(base_cfg["enable_intra_year_expected_price_update"]),
            bool(base_cfg["enforce_renewable_merit_priority"]),
            bool(base_cfg["enforce_operating_lifetime_retirement"]),
            bool(base_cfg["enable_profitability_retirement"]),
            int(base_cfg["retirement_negative_margin_years"]),
            str(base_cfg["retirement_min_age_mode"]),
            int(base_cfg["retirement_min_age_years"]),
            bool(base_cfg["skip_detailed_market_records"]),
            bool(base_cfg["enable_explicit_sell_store_rule"]),
            float(base_cfg["sell_store_tightening_weight"]),
            float(base_cfg["sell_store_price_weight"]),
            float(base_cfg["sell_store_max_reserve_share"]),
            schedule_items,
            phase_items,
        )

    def _slugify(self, text: str) -> str:
        cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", text.strip().lower())
        cleaned = re.sub(r"-{2,}", "-", cleaned).strip("-")
        return cleaned or "run"

    def _next_tipping_series_dir(self, root_dir: Path, case_name: str) -> Path:
        prefix = self._slugify(
            "_".join(
                [
                    case_name,
                    f"bench{_quantize(_to_float(self.benchmark_tightening_rate.get()), 0.002):.3f}",
                    f"auc{_quantize(_to_float(self.auction_share.get()), 0.01):.2f}",
                    f"phi{_quantize(_to_float(self.psam_intake_rate_phi.get()), 0.01):.2f}",
                    f"rho{_quantize(_to_float(self.psam_min_adjustment_share_rho.get()), 0.001):.3f}",
                    f"mmin{int(round(_to_float(self.psam_min_adjustment_mtco2.get())))}",
                    f"cap{_quantize(_to_float(self.bau_issuance_ceiling_share.get()), 0.01):.2f}",
                    f"credit{int(bool(self.allow_carbon_credit_compliance.get()))}",
                    f"hys{int(bool(self.exp_hysteresis_pause.get()))}",
                    f"ets{int(not bool(self.exp_disable_carbon_pricing.get()))}",
                    f"retire{int(bool(self.retirement_engine_enabled.get()))}",
                    f"steady{int(bool(self.steady_rise_package.get()))}",
                ]
            )
        )
        max_series = 0
        if root_dir.exists():
            for child in root_dir.iterdir():
                if not child.is_dir() or not child.name.startswith(prefix):
                    continue
                match = re.search(r"_s(\d+)$", child.name)
                if match is None:
                    continue
                max_series = max(max_series, int(match.group(1)))
        return root_dir / f"{prefix}_s{max_series + 1:03d}"

    def _draw_interaction_placeholder(self, message: str) -> None:
        ax: Any = self.map_ax
        if self._map_colorbar is not None:
            try:
                self._map_colorbar.remove()
            except Exception:  # noqa: BLE001
                pass
            self._map_colorbar = None
        if self._map_cbar_ax is not None:
            try:
                self._map_cbar_ax.cla()
                self._map_cbar_ax.set_axis_off()
            except Exception:  # noqa: BLE001
                pass
        ax.clear()
        pixels, centroids = self._get_dispatch_pixels()
        half = 0.5 * self._dispatch_cell_deg
        gap = min(self._dispatch_gap_deg, half * 0.8)
        for rid, cells in pixels.items():
            for cx, cy in cells:
                ax.add_patch(
                    Rectangle(
                        (cx - half + gap, cy - half + gap),
                        max(0.05, self._dispatch_cell_deg - 2.0 * gap),
                        max(0.05, self._dispatch_cell_deg - 2.0 * gap),
                        facecolor="#CFD8DC",
                        alpha=0.60,
                        edgecolor="#ECEFF1",
                        linewidth=0.4,
                        zorder=0,
                    )
                )
            if cells and rid in centroids:
                label_x, label_y = centroids[rid]
                ax.text(
                    label_x,
                    label_y,
                    _dispatch_region_meta()[rid]["name"],
                    fontsize=7,
                    ha="center",
                    va="center",
                    color="#455A64",
                    bbox={
                        "boxstyle": "round,pad=0.18",
                        "facecolor": "#FFF8E1",
                        "edgecolor": "#D7CCC8",
                        "alpha": 0.66,
                        "linewidth": 0.5,
                    },
                    zorder=1,
                )
        ax.text(120.0, -2.0, message, ha="center", va="center", color="#455A64", fontsize=9)
        ax.set_title("Physical layer + market layer")
        ax.set_xlabel("Longitude (proxy)")
        ax.set_ylabel("Latitude (proxy)")
        ax.set_xlim(*_MAP_XLIM)
        ax.set_ylim(*_MAP_YLIM)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.08, linewidth=0.55)
        self.map_canvas.draw_idle()

    def _draw_map_gradient_legend(self) -> None:
        """Render a stable red->green RE-share legend without matplotlib Colorbar state issues."""
        if self._map_cbar_ax is None:
            return
        cax: Any = self._map_cbar_ax
        cax.clear()
        cmap = mcolors.LinearSegmentedColormap.from_list(
            "fossil_to_renewable",
            ["#C62828", "#F9A825", "#2E7D32"],
        )
        grad = np.linspace(0.0, 1.0, 256, dtype=float).reshape(-1, 1)
        cax.imshow(
            grad,
            cmap=cmap,
            origin="lower",
            aspect="auto",
            extent=(0.0, 1.0, 0.0, 100.0),
            interpolation="nearest",
        )
        cax.set_xticks([])
        cax.set_yticks([0.0, 25.0, 50.0, 75.0, 100.0])
        cax.set_yticklabels(["0", "25", "50", "75", "100"], fontsize=7)
        cax.set_ylabel("Renewable Share of Generation (%)", fontsize=8)
        cax.set_title("Red=fossil\nGreen=renewables", fontsize=7, pad=4)
        cax.tick_params(axis="y", labelsize=7, length=2.5)
        for spine in cax.spines.values():
            spine.set_linewidth(0.5)
            spine.set_color("#90A4AE")

    def _draw_merit_placeholder(self, message: str) -> None:
        if self.merit_fig is None or not self.merit_axes or self.merit_canvas is None:
            return
        if self._merit_legend_artist is not None:
            try:
                self._merit_legend_artist.remove()
            except Exception:  # noqa: BLE001
                pass
            self._merit_legend_artist = None
        for ax in self.merit_axes:
            ax.clear()
            ax.text(
                0.5,
                0.5,
                message,
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=8,
                color="#546E7A",
            )
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_frame_on(True)
        self.merit_fig.tight_layout(pad=0.9, w_pad=0.8)
        self.merit_canvas.draw_idle()

    def _macro_region_from_click(self, x: float, y: float) -> int | None:
        shapes = _macro_region_shapes()
        for rid, shape in shapes.items():
            ring = cast(Sequence[tuple[float, float]], shape["poly"])
            if _point_in_polygon(float(x), float(y), ring):
                return int(rid)
        _, centroids = self._get_dispatch_pixels()
        if not centroids:
            return None
        nearest = min(
            centroids.items(),
            key=lambda item: (float(x) - item[1][0]) ** 2 + (float(y) - item[1][1]) ** 2,
        )
        rid, (cx, cy) = nearest
        dist_sq = (float(x) - cx) ** 2 + (float(y) - cy) ** 2
        if dist_sq <= 20.0:
            return int(rid)
        return None

    def _on_map_click(self, event: Any) -> None:
        if event.inaxes is not self.map_ax or event.xdata is None or event.ydata is None:
            return
        rid = self._macro_region_from_click(_to_float(event.xdata), _to_float(event.ydata))
        if rid is None:
            return
        self._selected_macro_region = int(rid)
        meta = _dispatch_region_meta().get(int(rid), {"name": f"Region {rid}"})
        self.status_var.set(f"Selected merit-order region: R{int(rid)} {meta['name']}")
        try:
            self._draw_interaction_map()
            self._draw_merit_order_chart()
        except Exception as exc:  # noqa: BLE001
            self._draw_interaction_placeholder("Map render failed.")
            self._draw_merit_placeholder("Merit-order render failed.")
            self.status_var.set(f"Map interaction render failed: {exc}")

    def _group_rows_by_year(self, rows: Sequence[dict[str, Any]]) -> dict[int, list[dict[str, Any]]]:
        grouped: dict[int, list[dict[str, Any]]] = {}
        for row in rows:
            year = int(_to_float(row.get("year")))
            grouped.setdefault(year, []).append(row)
        return grouped

    def _trim_model_for_dashboard_render(self, model: CarbonTippingABMModel) -> None:
        """Drop export-only row buffers before Tk/Matplotlib view indexing.

        Retirement-ablation runs keep many fossil units active for longer. The
        ABM can solve, but the GUI may then fail while allocating Tk pixmaps for
        large rendered views if every raw plant/session/debug table remains in
        memory. Keep the annual dashboard series and reliability summaries, and
        release raw ledgers that are not needed for the main system charts.
        """
        heavy_attrs = (
            "_powerplant_output_rows",
            "_carbon_ledger_rows",
            "_compliance_rows",
            "_carbon_participation_rows",
            "_free_allocation_rows",
            "_pp_machine_mapping_debug_rows",
            "_availability_calibration_rows",
            "_dispatch_contract_shortfall_rows",
            "_dispatch_constraint_rows",
            "_dispatch_with_carbon_rows",
            "_plant_profitability_rows",
            "_reopt_parity_rows",
            "_emission_parity_rows",
            "_infeasibility_rows",
        )
        for attr in heavy_attrs:
            if not hasattr(model, attr):
                continue
            value = getattr(model, attr)
            if isinstance(value, list):
                value.clear()
            else:
                setattr(model, attr, [])
        self._view_index_selected = None
        self._view_index_selected_id = None
        self._view_index_baseline = None
        self._view_index_baseline_id = None
        gc.collect()

    def _index_model_rows(self, model: CarbonTippingABMModel) -> dict[str, Any]:
        compact_sorted = sorted(model.compact_summary_rows, key=lambda r: int(_to_float(r.get("year"))))
        compact_by_year = {int(_to_float(r.get("year"))): r for r in compact_sorted}
        trades_by_key: dict[tuple[int, str], list[dict[str, Any]]] = {}
        pp_rows = cast(list[dict[str, Any]], getattr(model, "_powerplant_output_rows", []))
        for row in model.carbon_ledger_rows:
            if str(row.get("row_type")) != "trade":
                continue
            key = (
                int(_to_float(row.get("year"))),
                str(row.get("session", "base")).strip().lower(),
            )
            trades_by_key.setdefault(key, []).append(row)
        return {
            "national_sorted": sorted(model.national_output_rows, key=lambda r: int(_to_float(r.get("year")))),
            "regional_by_year": self._group_rows_by_year(model.regional_output_rows),
            "reliability_by_year": self._group_rows_by_year(model.reliability_rows),
            "compliance_by_year": self._group_rows_by_year(model.compliance_rows),
            "compact_by_year": compact_by_year,
            "trades_by_year_session": trades_by_key,
            "powerplant_by_year": self._group_rows_by_year(pp_rows),
        }

    def _ensure_view_indexes(self) -> None:
        if self.selected_model is not None:
            sid = id(self.selected_model)
            if self._view_index_selected is None or self._view_index_selected_id != sid:
                self._view_index_selected = self._index_model_rows(self.selected_model)
                self._view_index_selected_id = sid
        else:
            self._view_index_selected = None
            self._view_index_selected_id = None

        if self.baseline_model is not None:
            bid = id(self.baseline_model)
            if self._view_index_baseline is None or self._view_index_baseline_id != bid:
                self._view_index_baseline = self._index_model_rows(self.baseline_model)
                self._view_index_baseline_id = bid
        else:
            self._view_index_baseline = None
            self._view_index_baseline_id = None

    def _set_slider_enabled(self, name: str, enabled: bool) -> None:
        slider = self._slider_widgets.get(name)
        if slider is None:
            return
        slider.configure(state=tk.NORMAL if enabled else tk.DISABLED)

    def _on_case_change(self, _var_name: str, _index: str, _op: str) -> None:
        self._apply_case_ui_state()

    def _on_right_panel_resize(self, event: tk.Event[Any]) -> None:
        wrap = max(240, int(event.width) - 24)
        for label in self._right_wrap_labels:
            label.configure(wraplength=wrap)

    def _active_year(self) -> int:
        model = self.selected_model
        if model is None:
            return int(self.timeline_year.get())
        year = int(self.timeline_year.get())
        if year <= 0:
            year = int(model.final_year)
        return max(int(model.start_year), min(int(model.final_year), year))

    def _active_session(self) -> str:
        idx = max(0, min(int(self._timeline_session_idx), len(_SESSION_ORDER) - 1))
        return str(_SESSION_ORDER[idx])

    def _update_timeline_label(self) -> None:
        self.timeline_label_var.set(
            f"Year: {int(self.timeline_year.get())} | Session: {self._active_session().upper()}"
        )

    def _set_timeline_year(self, year: int, *, refresh: bool = True) -> None:
        model = self.selected_model
        if model is not None:
            year = max(int(model.start_year), min(int(model.final_year), int(year)))
        self.timeline_year.set(int(year))
        self._timeline_session_idx = 0
        self._update_timeline_label()
        if refresh:
            self._refresh_all_views()

    def _set_timeline_range(self) -> None:
        if self.selected_model is None:
            return
        start = int(self.selected_model.start_year)
        end = int(self.selected_model.final_year)
        if self.timeline_scale is not None:
            self.timeline_scale.configure(from_=start, to=end)
        if int(self.timeline_year.get()) < start or int(self.timeline_year.get()) > end:
            self.timeline_year.set(start)
        self._timeline_session_idx = 0
        self._update_timeline_label()

    def _on_timeline_scale(self, _value: str) -> None:
        if self.selected_model is None:
            return
        self._set_timeline_year(int(self.timeline_year.get()), refresh=True)

    def _build_dashboard_bau_overlay(self) -> None:
        """Build dashboard-only BAU baseline lines (coal-backfill style) for run-scenario visuals."""
        if self.selected_model is None or self.baseline_model is None:
            self._dashboard_bau_overlay = None
            return
        sel_sys = _system_indicator_series(self.selected_model, self.output_currency.get())
        base_sys = _system_indicator_series(self.baseline_model, self.output_currency.get())
        years_sel = [int(y) for y in sel_sys.get("years", [])]
        years_base = [int(y) for y in base_sys.get("years", [])]
        if not years_sel or not years_base:
            self._dashboard_bau_overlay = None
            return

        def by_year(series: dict[str, list[float]], key: str) -> dict[int, float]:
            yrs = [int(y) for y in series.get("years", [])]
            vals = series.get(key, [])
            return {int(y): _to_float(v) for y, v in zip(yrs, vals)}

        sel_total = by_year(sel_sys, "total_prod_gwh")
        base_total = by_year(base_sys, "total_prod_gwh")
        base_re = by_year(base_sys, "re_prod_gwh")
        base_em = by_year(base_sys, "emissions_mtco2")
        base_cap_share = by_year(base_sys, "re_cap_share")

        years = sorted(set(years_sel) | set(years_base))
        anchor_year = max(2025, int(self.policy_start_year.get()))
        anchor_candidates = [y for y in years if y >= anchor_year]
        anchor = anchor_candidates[0] if anchor_candidates else years[-1]

        anchor_total = _to_float(base_total.get(anchor, sel_total.get(anchor, 0.0)))
        anchor_re = _to_float(base_re.get(anchor, 0.0))
        if anchor_re <= 0.0:
            anchor_re = 0.15 * anchor_total
        anchor_re = max(0.0, min(anchor_re, anchor_total))
        anchor_fossil = max(anchor_total - anchor_re, 1e-9)
        anchor_em = _to_float(base_em.get(anchor, 0.0))
        if anchor_em <= 0.0:
            anchor_em = (anchor_fossil * 0.90) / 1000.0
        anchor_ef_tco2_mwh = (anchor_em * 1000.0) / max(anchor_fossil, 1e-9)
        ef_bau_tco2_mwh = max(anchor_ef_tco2_mwh * 1.15, anchor_ef_tco2_mwh + 0.08)
        anchor_cap = _to_float(base_cap_share.get(anchor, 0.0))

        out_total: list[float] = []
        out_re: list[float] = []
        out_em: list[float] = []
        out_cap: list[float] = []
        out_int: list[float] = []
        out_re_share: list[float] = []
        out_fossil_share: list[float] = []
        for y in years:
            if y < anchor_year:
                total = _to_float(base_total.get(y, sel_total.get(y, 0.0)))
                re = _to_float(base_re.get(y, 0.0))
                em = _to_float(base_em.get(y, 0.0))
                cap = _to_float(base_cap_share.get(y, anchor_cap))
            else:
                total = _to_float(sel_total.get(y, base_total.get(y, 0.0)))
                re = min(anchor_re, total * 0.25)
                fossil = max(total - re, 0.0)
                em = (fossil * ef_bau_tco2_mwh) / 1000.0
                cap = min(anchor_cap, 0.25) if anchor_cap > 0 else 0.10
            total = max(0.0, total)
            re = max(0.0, min(re, total))
            em = max(0.0, em)
            re_share = (re / total) if total > 0 else 0.0
            fossil_share = (1.0 - re_share) if total > 0 else 0.0
            intensity = (em * 1000.0 / total) if total > 0 else 0.0
            out_total.append(total)
            out_re.append(re)
            out_em.append(em)
            out_cap.append(max(0.0, min(cap, 1.0)))
            out_int.append(intensity)
            out_re_share.append(max(0.0, min(re_share, 1.0)))
            out_fossil_share.append(max(0.0, min(fossil_share, 1.0)))

        self._dashboard_bau_overlay = {
            "years": years,
            "total_prod_gwh": out_total,
            "re_prod_gwh": out_re,
            "emissions_mtco2": out_em,
            "re_cap_share": out_cap,
            "emission_intensity_tco2_mwh": out_int,
            "re_share_generation": out_re_share,
            "fossil_share_generation": out_fossil_share,
        }

    def _overlay_series(self, key: str, *, up_to_year: int | None = None) -> tuple[list[int], list[float]] | None:
        overlay = self._dashboard_bau_overlay
        if overlay is None:
            return None
        years = cast(list[int], overlay.get("years", []))
        vals = cast(list[float], overlay.get(key, []))
        if not years or not vals:
            return None
        pairs = list(zip(years, vals))
        if up_to_year is not None:
            pairs = [(y, v) for y, v in pairs if int(y) <= int(up_to_year)]
        if not pairs:
            return None
        return [int(y) for y, _ in pairs], [_to_float(v) for _, v in pairs]

    def _toggle_timeline(self) -> None:
        if self.selected_model is None:
            return
        if self._timeline_running:
            self._timeline_running = False
            self.timeline_play_text.set("Play")
            if self._timeline_job is not None:
                self.root.after_cancel(self._timeline_job)
                self._timeline_job = None
            return
        if self._active_year() >= int(self.selected_model.final_year):
            self._set_timeline_year(int(self.selected_model.start_year), refresh=False)
        self._timeline_running = True
        self.timeline_play_text.set("Pause")
        self._schedule_timeline_tick()

    def _stop_timeline(self) -> None:
        if not self._timeline_running and self._timeline_job is None:
            return
        self._timeline_running = False
        self.timeline_play_text.set("Play")
        if self._timeline_job is not None:
            self.root.after_cancel(self._timeline_job)
            self._timeline_job = None

    def _step_timeline_session(self, delta: int) -> None:
        if self.selected_model is None:
            return
        if delta == 0:
            return
        self._stop_timeline()
        start_year = int(self.selected_model.start_year)
        end_year = int(self.selected_model.final_year)
        cur_year = self._active_year()
        cur_idx = max(0, min(int(self._timeline_session_idx), len(_SESSION_ORDER) - 1))
        session_count = len(_SESSION_ORDER)
        abs_slot = (cur_year - start_year) * session_count + cur_idx + int(delta)
        min_slot = 0
        max_slot = max(0, (end_year - start_year + 1) * session_count - 1)
        abs_slot = max(min_slot, min(max_slot, abs_slot))
        next_year = start_year + (abs_slot // session_count)
        next_idx = abs_slot % session_count
        self.timeline_year.set(int(next_year))
        self._timeline_session_idx = int(next_idx)
        self._update_timeline_label()
        self._refresh_all_views()

    def _step_timeline_year(self, delta_year: int) -> None:
        if self.selected_model is None:
            return
        if delta_year == 0:
            return
        self._stop_timeline()
        start_year = int(self.selected_model.start_year)
        end_year = int(self.selected_model.final_year)
        next_year = max(start_year, min(end_year, self._active_year() + int(delta_year)))
        self.timeline_year.set(int(next_year))
        self._update_timeline_label()
        self._refresh_all_views()

    def _schedule_timeline_tick(self, *, delay_ms: int = 260) -> None:
        if not self._timeline_running:
            return
        self._timeline_job = self.root.after(delay_ms, self._advance_timeline)

    def _advance_timeline(self) -> None:
        self._timeline_job = None
        if not self._timeline_running or self.selected_model is None:
            return
        cur = self._active_year()
        if self._timeline_session_idx < (len(_SESSION_ORDER) - 1):
            self._timeline_session_idx += 1
            self._update_timeline_label()
            try:
                self._draw_interaction_map()
                self._draw_merit_order_chart()
                self._refresh_tipping_monitor()
            except Exception as exc:  # noqa: BLE001
                self.status_var.set(f"Map refresh failed: {exc}")
            self._schedule_timeline_tick(delay_ms=180)
            return
        if cur >= int(self.selected_model.final_year):
            self._timeline_running = False
            self.timeline_play_text.set("Play")
            return
        self.timeline_year.set(cur + 1)
        self._timeline_session_idx = 0
        self._update_timeline_label()
        self._refresh_all_views()
        self._schedule_timeline_tick(delay_ms=260)

    def _apply_case_ui_state(self) -> None:
        case = str(self.case_name.get())
        self._psam_controls_enabled = case in {"psam_only", "strong_benchmark_psam"}
        for name in self._multiplier_slider_names:
            self._set_slider_enabled(name, True)
        if case == "no_psam_weak_benchmark":
            self.benchmark_tightening_rate.set(0.0)
            for name in self._non_multiplier_slider_names:
                self._set_slider_enabled(name, False)
            self.status_var.set(
                "Scenario mode: no PSAM + weak benchmark. "
                "This is thesis ETS-off null only when ETS OFF; non-multiplier policy sliders locked."
            )
            self._refresh_psam_explainer()
            return
        if case == "strong_benchmark_only":
            self._set_slider_enabled(self._benchmark_slider_name, True)
            for name in self._psam_slider_names:
                self._set_slider_enabled(name, False)
            self.status_var.set(
                "Scenario mode: strong benchmark only. PSAM sliders locked."
            )
            self._refresh_psam_explainer()
            return
        if case == "psam_only":
            self.benchmark_tightening_rate.set(0.0)
            self._set_slider_enabled(self._benchmark_slider_name, False)
            for name in self._psam_slider_names:
                self._set_slider_enabled(name, True)
            self.status_var.set(
                "Scenario mode: PSAM only. Benchmark tightening locked at 0.0%."
            )
            self._refresh_psam_explainer()
            return
        for name in self._non_multiplier_slider_names:
            self._set_slider_enabled(name, True)
        self.status_var.set("Scenario mode: strong benchmark + PSAM. All sliders active.")
        self._refresh_psam_explainer()

    def _set_busy(self, is_busy: bool) -> None:
        self._run_active = is_busy
        state = tk.DISABLED if is_busy else tk.NORMAL
        if self.run_button is not None:
            self.run_button.configure(state=state)
        if self.study_button is not None:
            self.study_button.configure(state=state)
        if self.sensitivity_button is not None:
            self.sensitivity_button.configure(state=state)
        if self.interaction_benchmark_phi_button is not None:
            self.interaction_benchmark_phi_button.configure(state=state)
        if self.interaction_phi_rho_button is not None:
            self.interaction_phi_rho_button.configure(state=state)
        if self.cumulative_button is not None:
            self.cumulative_button.configure(state=state)
        self.root.configure(cursor="watch" if is_busy else "")
        self.root.update_idletasks()

    def _format_eta(self, seconds: float | None) -> str:
        if seconds is None or not math.isfinite(seconds) or seconds <= 0.0:
            return "ETA --"
        total = int(round(seconds))
        minutes, sec = divmod(total, 60)
        if minutes >= 60:
            hours, minutes = divmod(minutes, 60)
            return f"ETA {hours:02d}:{minutes:02d}:{sec:02d}"
        return f"ETA {minutes:02d}:{sec:02d}"

    def _set_compute_progress(self, pct: float, status: str, *, eta_seconds: float | None = None) -> None:
        bounded = max(0.0, min(100.0, float(pct)))
        self.compute_status_var.set(status)
        self.compute_pct_var.set(f"{bounded:.0f}%")
        if bounded >= 100.0:
            self.compute_eta_var.set("ETA 00:00")
        else:
            self.compute_eta_var.set(self._format_eta(eta_seconds))
        if self.compute_progress_bar is not None:
            self.compute_progress_bar["value"] = bounded

    def _reset_compute_progress(self) -> None:
        self._set_compute_progress(0.0, "Idle.", eta_seconds=None)

    def run_scenario(self) -> None:
        if self._timeline_job is not None:
            self.root.after_cancel(self._timeline_job)
            self._timeline_job = None
        self._timeline_running = False
        self.timeline_play_text.set("Play")
        if self._run_active:
            return
        self._set_busy(True)
        self._scenario_started_at = time.monotonic()
        self._set_compute_progress(0.0, "Preparing scenario run...", eta_seconds=None)
        self.status_var.set("Running scenario...")
        result_queue: queue.Queue[tuple[str, Any]] = queue.Queue()

        def work() -> None:
            try:
                base_kwargs = self._base_config_kwargs()
                case_name = str(self.case_name.get())
                baseline_kwargs = dict(base_kwargs)
                if case_name != "no_psam_weak_benchmark":
                    # Full mechanism ledgers are needed for the selected run,
                    # not the cached dashboard comparison baseline.
                    baseline_kwargs["skip_detailed_market_records"] = True
                baseline_cfg = _apply_policy_case(dict(baseline_kwargs), "no_psam_weak_benchmark")
                base_key = self._baseline_key(baseline_cfg)
                run_baseline = not (
                    self.baseline_model is not None and self._baseline_cache_key == base_key
                )
                selected_key = base_key
                run_selected = False
                if case_name != "no_psam_weak_benchmark":
                    selected_cfg = _apply_policy_case(dict(base_kwargs), case_name)
                    selected_key = self._baseline_key(selected_cfg)
                    # Always rerun selected scenario to avoid stale comparisons and to
                    # ensure policy/behavior updates are reflected each click.
                    run_selected = True
                baseline_steps = max(0, _FIXED_FINAL_YEAR - _FIXED_START_YEAR + 1) if run_baseline else 0
                selected_steps = max(0, _FIXED_FINAL_YEAR - _FIXED_START_YEAR + 1) if run_selected else 0
                total_steps = max(1, baseline_steps + selected_steps)
                done_steps = 0

                def emit(done: int, msg: str) -> None:
                    pct = 100.0 * (float(done) / float(total_steps))
                    result_queue.put(("progress", (pct, msg, done, total_steps)))

                if run_baseline:
                    baseline = CarbonTippingABMModel(ModelConfig(**baseline_cfg))
                    while baseline.year <= baseline.final_year:
                        baseline.step()
                        done_steps += 1
                        if (done_steps % 2 == 0) or baseline.year > baseline.final_year:
                            emit(done_steps, f"{_BAU_LEGEND_NAME} solve: year {baseline.year - 1}/{baseline.final_year}")
                else:
                    baseline = cast(CarbonTippingABMModel, self.baseline_model)
                    emit(done_steps, "Using cached baseline run.")

                if case_name == "no_psam_weak_benchmark":
                    selected = baseline
                elif run_selected:
                    selected_cfg = _apply_policy_case(dict(base_kwargs), case_name)
                    selected = CarbonTippingABMModel(ModelConfig(**selected_cfg))
                    while selected.year <= selected.final_year:
                        selected.step()
                        done_steps += 1
                        if (done_steps % 2 == 0) or selected.year > selected.final_year:
                            emit(done_steps, f"Scenario solve: year {selected.year - 1}/{selected.final_year}")
                else:
                    selected = cast(CarbonTippingABMModel, self.selected_model)
                    emit(done_steps, "Using cached selected run.")

                retire_token = f"retire{int(bool(self.retirement_engine_enabled.get()))}"
                mechanism_token = f"mech{int(bool(self.scenario_full_mechanism_export.get()))}"
                out = Path(self.output_dir.get()) / "dashboard-live" / case_name / f"{retire_token}_{mechanism_token}"
                out.mkdir(parents=True, exist_ok=True)
                if bool(self.export_scenario_csv.get()):
                    emit(done_steps, "Writing compact dashboard summary CSV...")
                    _write_dashboard_summary_csv(
                        baseline_model=baseline,
                        selected_model=selected,
                        output_currency=str(self.output_currency.get()),
                        out_dir=out,
                    )
                if bool(self.scenario_full_mechanism_export.get()):
                    emit(done_steps, "Writing dashboard-safe selected-scenario mechanism output...")
                    _write_dashboard_mechanism_export(
                        model=selected,
                        out_dir=out / "selected_mechanism_output",
                    )
                if bool(self.scenario_full_mechanism_export.get()) or not bool(self.retirement_engine_enabled.get()):
                    emit(done_steps, "Releasing export-only buffers before dashboard render...")
                    self._trim_model_for_dashboard_render(selected)
                    if id(baseline) != id(selected):
                        self._trim_model_for_dashboard_render(baseline)
                result_queue.put(("done", (baseline, selected, out, base_key, selected_key)))
            except Exception as exc:  # noqa: BLE001
                result_queue.put(("error", exc))

        def poll_result() -> None:
            finished = False
            while True:
                try:
                    tag, payload = result_queue.get_nowait()
                except queue.Empty:
                    break
                if tag == "progress":
                    pct, msg, done_steps, total_steps = cast(tuple[float, str, int, int], payload)
                    eta_seconds: float | None = None
                    if self._scenario_started_at is not None and pct > 0.0:
                        elapsed = max(0.0, time.monotonic() - self._scenario_started_at)
                        remaining_steps = max(0.0, float(total_steps - done_steps))
                        eta_seconds = (elapsed / max(float(done_steps), 1.0)) * remaining_steps
                    self._set_compute_progress(pct, msg, eta_seconds=eta_seconds)
                    self.status_var.set(msg)
                    continue
                if tag == "done":
                    baseline, selected, out_dir, base_key, selected_key = cast(
                        tuple[CarbonTippingABMModel, CarbonTippingABMModel, Path, tuple[Any, ...], tuple[Any, ...]],
                        payload,
                    )
                    self.baseline_model = baseline
                    self.selected_model = selected
                    self._baseline_cache_key = base_key
                    self._selected_cache_key = selected_key
                    self._view_index_baseline = None
                    self._view_index_selected = None
                    self._build_dashboard_bau_overlay()
                    self._selected_macro_region = 4
                    self._set_timeline_range()
                    self._set_timeline_year(int(selected.start_year), refresh=False)
                    self._timeline_running = True
                    self.timeline_play_text.set("Pause")
                    if self._timeline_job is not None:
                        self.root.after_cancel(self._timeline_job)
                        self._timeline_job = None
                    self._refresh_all_views()
                    self._schedule_timeline_tick()
                    self._set_compute_progress(100.0, "Scenario run complete.", eta_seconds=0.0)
                    if bool(self.export_scenario_csv.get()):
                        self.status_var.set(f"Scenario run finished. Summary CSV: {out_dir}")
                    else:
                        self.status_var.set("Scenario run finished. CSV export skipped.")
                    finished = True
                    break
                if tag == "error":
                    self._set_compute_progress(0.0, "Run failed.", eta_seconds=None)
                    self.status_var.set("Run failed.")
                    messagebox.showerror("Run failed", str(payload))
                    finished = True
                    break
            if finished:
                self._scenario_started_at = None
                self._set_busy(False)
                return
            self.root.after(80, poll_result)

        thread = threading.Thread(target=work, daemon=True)
        thread.start()
        self.root.after(80, poll_result)

    def _prompt_cumulative_series_dirs(self, root_dir: Path) -> list[Path] | None:
        try:
            candidates = sorted(
                [
                    child
                    for child in root_dir.iterdir()
                    if child.is_dir() and (child / "tipping_run_summary.csv").exists()
                ],
                key=lambda p: p.name.lower(),
            )
        except OSError:
            candidates = []
        selected_paths: list[Path] | None = None
        dialog = tk.Toplevel(self.root)
        dialog.title("Select Tipping Study Folders")
        dialog.transient(self.root)
        dialog.grab_set()
        dialog.geometry("740x430")

        ttk.Label(
            dialog,
            text=(
                "Choose one or more tipping-study folders to combine into a cumulative package.\n"
                "Each selected folder must contain tipping_run_summary.csv."
            ),
            justify=tk.LEFT,
            wraplength=700,
        ).pack(anchor="w", padx=10, pady=(10, 6))
        ttk.Label(
            dialog,
            text=f"Root: {root_dir}",
            justify=tk.LEFT,
            foreground="#455A64",
            wraplength=700,
        ).pack(anchor="w", padx=10, pady=(0, 8))

        list_host = ttk.Frame(dialog)
        list_host.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 8))
        listbox = tk.Listbox(
            list_host,
            selectmode=tk.MULTIPLE,
            activestyle="dotbox",
            exportselection=False,
        )
        listbox_any: Any = listbox

        def _listbox_yview(*args: Any) -> None:
            listbox_any.yview(*args)

        list_scroll = ttk.Scrollbar(list_host, orient=tk.VERTICAL, command=_listbox_yview)
        listbox.configure(yscrollcommand=list_scroll.set)
        listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        list_scroll.pack(side=tk.RIGHT, fill=tk.Y)

        available: list[Path] = list(candidates)

        def refresh_listbox() -> None:
            listbox.delete(0, tk.END)
            for idx, path in enumerate(available):
                item = f"{path.name}    [{path}]"
                listbox.insert(tk.END, item)
                if idx < len(candidates):
                    listbox.selection_set(idx)

        def add_folder() -> None:
            chosen = filedialog.askdirectory(
                parent=dialog,
                title="Add tipping-study folder",
                initialdir=str(root_dir),
                mustexist=True,
            )
            if not chosen:
                return
            path = Path(chosen)
            if not (path / "tipping_run_summary.csv").exists():
                messagebox.showwarning(
                    "Invalid folder",
                    f"Folder does not contain tipping_run_summary.csv:\n{path}",
                    parent=dialog,
                )
                return
            if path in available:
                return
            available.append(path)
            available.sort(key=lambda p: p.name.lower())
            refresh_listbox()

        def select_all() -> None:
            if listbox.size() <= 0:
                return
            listbox.selection_set(0, tk.END)

        def clear_selection() -> None:
            listbox.selection_clear(0, tk.END)

        def accept() -> None:
            nonlocal selected_paths
            raw_selection = cast(Sequence[Any], listbox_any.curselection())
            picks: list[int] = []
            for raw_idx in raw_selection:
                try:
                    picks.append(int(raw_idx))
                except (TypeError, ValueError):
                    continue
            if not picks:
                messagebox.showwarning(
                    "No folders selected",
                    "Select at least one tipping-study folder.",
                    parent=dialog,
                )
                return
            selected_paths = [available[i] for i in picks if 0 <= i < len(available)]
            if not selected_paths:
                messagebox.showwarning(
                    "No valid folders selected",
                    "Please re-select one or more valid folders.",
                    parent=dialog,
                )
                return
            dialog.destroy()

        def cancel() -> None:
            nonlocal selected_paths
            selected_paths = None
            dialog.destroy()

        refresh_listbox()

        btn_row = ttk.Frame(dialog)
        btn_row.pack(fill=tk.X, padx=10, pady=(0, 10))
        ttk.Button(btn_row, text="Select all", command=select_all).pack(side=tk.LEFT)
        ttk.Button(btn_row, text="Clear", command=clear_selection).pack(side=tk.LEFT, padx=(6, 0))
        ttk.Button(btn_row, text="Add folder...", command=add_folder).pack(side=tk.LEFT, padx=(6, 0))
        ttk.Button(btn_row, text="Cancel", command=cancel).pack(side=tk.RIGHT)
        ttk.Button(btn_row, text="Build package", command=accept).pack(side=tk.RIGHT, padx=(0, 6))

        dialog.protocol("WM_DELETE_WINDOW", cancel)
        self.root.wait_window(dialog)
        return selected_paths

    def run_cumulative_report_package(self) -> None:
        if self._run_active or self._study_process is not None or self._cumulative_job_active:
            return
        default_root = Path(self.output_dir.get()) / "tipping-study"
        initial_dir = default_root if default_root.exists() else Path(self.output_dir.get())
        chosen_root = filedialog.askdirectory(
            parent=self.root,
            title="Select tipping-study root folder",
            initialdir=str(initial_dir),
            mustexist=True,
        )
        if not chosen_root:
            self.status_var.set("Cumulative package canceled.")
            return
        root_dir = Path(chosen_root)
        if not root_dir.exists():
            messagebox.showerror("Folder not found", f"Path does not exist:\n{root_dir}")
            return
        selected = self._prompt_cumulative_series_dirs(root_dir)
        if not selected:
            self.status_var.set("Cumulative package canceled.")
            return
        selected = sorted(selected, key=lambda p: p.name.lower())
        if not messagebox.askokcancel(
            "Build cumulative package",
            "Build cumulative package now?\n\n"
            f"- Root: {root_dir}\n"
            f"- Selected folders: {len(selected)}\n\n"
            "This will refresh cumulative CSV/figures and right-panel summaries.",
            icon="question",
        ):
            self.status_var.set("Cumulative package canceled by user.")
            return

        self._cumulative_job_active = True
        self._set_busy(True)
        self._set_compute_progress(0.0, "Launching cumulative package build...", eta_seconds=None)
        if self.compute_progress_bar is not None:
            self.compute_progress_bar.configure(mode="indeterminate")
            self.compute_progress_bar.start(8)
        self.status_var.set("Building cumulative tipping package...")
        result_queue: queue.Queue[tuple[str, Any]] = queue.Queue()

        def report_progress(pct: float, msg: str) -> None:
            result_queue.put(("progress", (float(pct), str(msg))))

        def work() -> None:
            try:
                from carbontipping_abm.tipping_analysis import build_tipping_cumulative_report

                report_progress(3.0, "Importing cumulative-report module...")
                build_tipping_cumulative_report(
                    aggregate_root=root_dir,
                    series_dirs=selected,
                    include_right_panel=True,
                    progress_callback=report_progress,
                )
                result_queue.put(("done", None))
            except Exception as exc:  # noqa: BLE001
                result_queue.put(("error", str(exc)))

        def finish_ui(*, ok: bool, message: str) -> None:
            if self.compute_progress_bar is not None:
                self.compute_progress_bar.stop()
                self.compute_progress_bar.configure(mode="determinate")
            self._cumulative_job_active = False
            self._set_busy(False)
            if ok:
                self._set_compute_progress(100.0, message, eta_seconds=0.0)
                self.status_var.set(message)
                messagebox.showinfo(
                    "Cumulative package complete",
                    f"{message}\n\nRoot: {root_dir}",
                )
                return
            self._set_compute_progress(0.0, "Cumulative package failed.", eta_seconds=None)
            self.status_var.set("Cumulative package failed.")
            messagebox.showerror("Cumulative package failed", message)

        def poll_result() -> None:
            while True:
                try:
                    tag, payload = result_queue.get_nowait()
                except queue.Empty:
                    break
                if tag == "progress":
                    pct, msg = cast(tuple[float, str], payload)
                    self._set_compute_progress(float(pct), str(msg), eta_seconds=None)
                    self.status_var.set(str(msg))
                    continue
                if tag == "done":
                    finish_ui(
                        ok=True,
                        message=(
                            f"Cumulative package complete for {len(selected)} selected folders."
                        ),
                    )
                    return
                if tag == "error":
                    finish_ui(ok=False, message=str(payload))
                    return
            self.root.after(120, poll_result)

        thread = threading.Thread(target=work, daemon=True)
        thread.start()
        self.root.after(120, poll_result)

    def run_tipping_experiment(self) -> None:
        if self._study_process is not None:
            return
        active: list[str] = []
        if self.uq_demand.get():
            active.append("demand_growth")
        if self.uq_fuel.get():
            active.append("fuel_price")
        if self.uq_return.get():
            active.append("renewable_return")
        if self.uq_learning.get():
            active.append("learning")

        total_runs = max(1, int(self.exp_samples.get()) * int(self.exp_replicates.get()))
        requested_workers = max(1, int(self.exp_parallel_workers.get()))
        worker_count = requested_workers
        recycle_tasks_per_child = 4
        ets_enabled = not bool(self.exp_disable_carbon_pricing.get())
        if os.name == "nt":
            # Windows stability mode for long multiprocessing sweeps.
            worker_count = min(worker_count, 4)
            recycle_tasks_per_child = 0
        sec_per_run = 8.0 if bool(self.exp_fast_mode.get()) else 14.0
        eta_seconds = (float(total_runs) * sec_per_run) / float(worker_count)
        confirm_msg = (
            "Run tipping study now?\n\n"
            f"- Estimated runs: {total_runs}\n"
            f"- Parallel workers: {worker_count}"
            + (" (auto-capped for Windows stability)" if worker_count != requested_workers else "")
            + "\n"
            f"- ETS mode: {'ON (carbon pricing enabled)' if ets_enabled else 'OFF (no carbon pricing feedback)'}\n"
            f"- Approx runtime: {self._format_eta(eta_seconds)}\n\n"
            "Warning: this process can run for a long time and consume high memory.\n"
            "Recommendation: close other heavy apps and keep this window open."
        )
        if not messagebox.askokcancel("Confirm Tipping Study", confirm_msg, icon="warning"):
            self.status_var.set("Tipping study canceled by user.")
            return

        selected_case = str(self.case_name.get()).strip()
        study_root = Path(self.output_dir.get()) / "tipping-study"
        study_root.mkdir(parents=True, exist_ok=True)
        campaign_id = str(self.tipping_campaign_id.get()).strip()
        if campaign_id:
            campaign_base = study_root / "campaigns"
            campaign_root = campaign_base / campaign_id
            series_root = campaign_root / "series"
            aggregate_root = campaign_root / "cumulative"
            series_root.mkdir(parents=True, exist_ok=True)
            aggregate_root.mkdir(parents=True, exist_ok=True)
            out = self._next_tipping_series_dir(series_root, selected_case)
        else:
            aggregate_root = study_root
            out = self._next_tipping_series_dir(study_root, selected_case)
        out.mkdir(parents=True, exist_ok=True)
        self._study_total_runs_est = max(
            1,
            int(self.exp_samples.get()) * int(self.exp_replicates.get()),
        )
        self._study_log_cursor = 0
        self._study_last_progress = 0
        self._tipping_started_at = time.monotonic()
        project_root = Path(__file__).resolve().parents[1]
        active_tokens = ",".join(active)
        cmd = [
            sys.executable,
            "-m",
            "carbontipping_abm.run",
            "--run-tipping-study",
            "--data-dir",
            str(self.data_dir.get()),
            "--output-dir",
            str(self.output_dir.get()),
            "--tipping-output-dir",
            str(out),
            "--tipping-aggregate-root",
            str(aggregate_root),
            "--start-year",
            str(_TIPPING_START_YEAR),
            "--final-year",
            str(_FIXED_FINAL_YEAR),
            "--calibration-start-year",
            str(int(self.calibration_start_year.get())),
            "--validation-start-year",
            str(int(self.validation_start_year.get())),
            "--policy-start-year",
            str(int(self.policy_start_year.get())),
            "--output-currency",
            str(self.output_currency.get()),
            "--enable-carbon-market" if ets_enabled else "--no-enable-carbon-market",
            "--benchmark-tightening-rate",
            str(_to_float(self.benchmark_tightening_rate.get())),
            "--auction-share",
            str(_to_float(self.auction_share.get())),
            "--reserve-absorb-share",
            str(_to_float(self.auction_share.get()) * 0.6),
            "--priority-trade-overrules" if bool(self.priority_trade_overrules.get()) else "--no-priority-trade-overrules",
            "--enable-carbon-credit-compliance"
            if bool(self.allow_carbon_credit_compliance.get())
            else "--no-enable-carbon-credit-compliance",
            "--carbon-credit-max-phase",
            "2",
            "--enable-hysteresis-ets-pause"
            if bool(self.exp_hysteresis_pause.get())
            else "--no-enable-hysteresis-ets-pause",
            "--hysteresis-re-share-threshold",
            "0.50",
            "--hysteresis-consecutive-years",
            "3",
            "--psam-intake-rate-phi",
            str(_to_float(self.psam_intake_rate_phi.get())),
            "--psam-min-adjustment-share-rho",
            str(_to_float(self.psam_min_adjustment_share_rho.get())),
            "--psam-min-adjustment-mtco2",
            str(_to_float(self.psam_min_adjustment_mtco2.get())),
            "--bau-issuance-ceiling-share",
            str(_to_float(self.bau_issuance_ceiling_share.get())),
            "--steady-rise-package-enabled"
            if bool(self.steady_rise_package.get())
            else "--no-steady-rise-package-enabled",
            "--enable-allowance-vintage-expiry",
            "--allowance-vintage-expiry-years",
            "2",
            "--enable-intra-year-expected-price-update",
            "--enforce-renewable-merit-priority",
            "--enforce-operating-lifetime-retirement"
            if bool(self.retirement_engine_enabled.get())
            else "--no-enforce-operating-lifetime-retirement",
            "--enable-profitability-retirement"
            if bool(self.retirement_engine_enabled.get())
            else "--no-enable-profitability-retirement",
            "--retirement-negative-margin-years",
            "5" if bool(self.retirement_engine_enabled.get()) else "999",
            "--retirement-min-age-mode",
            "lifetime",
            "--retirement-min-age-years",
            "15",
            "--enable-explicit-sell-store-rule",
            "--sell-store-tightening-weight",
            "0.60",
            "--sell-store-price-weight",
            "0.20",
            "--sell-store-max-reserve-share",
            "0.70",
            "--demand-growth-multiplier",
            str(_to_float(self.demand_growth_multiplier.get())),
            "--fuel-price-multiplier",
            str(_to_float(self.fuel_price_multiplier.get())),
            "--renewable-return-multiplier",
            str(_to_float(self.renewable_return_multiplier.get())),
            "--technology-learning-multiplier",
            str(_to_float(self.technology_learning_multiplier.get())),
            "--no-use-prebuilt-availability-schedule",
            "--no-enable-stochastic-outage-overlay",
            "--enable-annual-availability-variance",
            "--enable-behavioral-learning",
            "--behavioral-learning-rate",
            "0.30",
            "--lhs-samples",
            str(max(1, int(self.exp_samples.get()))),
            "--seeds-per-sample",
            str(max(1, int(self.exp_replicates.get()))),
            "--parallel-workers",
            str(worker_count),
            "--worker-max-tasks-per-child",
            str(recycle_tasks_per_child),
            "--max-queued-futures-per-worker",
            "1",
            "--tipping-right-panel-only",
            "--active-uncertainties",
            active_tokens,
            "--policy-cases",
            selected_case,
        ]
        if campaign_id:
            cmd.extend(
                [
                    "--tipping-campaign-id",
                    campaign_id,
                    "--tipping-campaign-root",
                    str(study_root / "campaigns"),
                ]
            )
        cmd.append("--skip-reliability-recording" if bool(self.exp_fast_mode.get()) else "--no-skip-reliability-recording")
        cmd.append(
            "--skip-detailed-market-records"
            if bool(self.exp_fast_mode.get())
            else "--no-skip-detailed-market-records"
        )
        cmd.append("--export-results" if bool(self.export_tipping_csv.get()) else "--no-export-results")
        log_path = out / "dashboard_tipping_study.log"
        try:
            self._study_log_file = open(log_path, "w", encoding="utf-8")
            creationflags = (
                subprocess.BELOW_NORMAL_PRIORITY_CLASS if sys.platform.startswith("win") else 0
            )
            study_env = {
                **os.environ,
                "PYTHONUNBUFFERED": "1",
                # Thread caps reduce native BLAS/OpenMP oversubscription
                # across multiprocessing workers on 16 GB machines.
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
            }
            self._study_process = subprocess.Popen(
                cmd,
                cwd=project_root,
                stdout=self._study_log_file,
                stderr=subprocess.STDOUT,
                text=True,
                creationflags=creationflags,
                env=study_env,
            )
            self._study_output_dir = out
            self._set_compute_progress(0.0, "Launching tipping-study process...", eta_seconds=None)
            self.status_var.set(
                "Tipping study running in background "
                + ("(ETS ON)" if ets_enabled else "(ETS OFF)")
                + (f" | campaign={campaign_id}" if campaign_id else "")
                + f"... log: {log_path}"
            )
            self._set_busy(True)
            self.root.after(250, self._poll_tipping_process)
        except Exception as exc:  # noqa: BLE001
            if self._study_log_file is not None:
                self._study_log_file.close()
                self._study_log_file = None
            self._study_process = None
            self._set_busy(False)
            self._tipping_started_at = None
            self._set_compute_progress(0.0, "Tipping study launch failed.", eta_seconds=None)
            messagebox.showerror("Tipping study failed", str(exc))

    def run_slider_sensitivity_campaign(self) -> None:
        if self._study_process is not None:
            return

        selected_case = str(self.case_name.get()).strip() or "strong_benchmark_psam"
        campaign_id = str(self.tipping_campaign_id.get()).strip()
        if not campaign_id:
            campaign_id = datetime.now().strftime("campaign_%Y%m%d_%H%M%S")
            self.tipping_campaign_id.set(campaign_id)

        requested_workers = max(1, int(self.exp_parallel_workers.get()))
        worker_count = requested_workers
        recycle_tasks_per_child = 4
        if os.name == "nt":
            worker_count = min(worker_count, 4)
            recycle_tasks_per_child = 0

        applicable_factors, skipped_factors = _applicable_sensitivity_factors(selected_case)
        if not applicable_factors:
            skipped_text = "\n".join(
                f"- {_SENSITIVITY_FACTOR_LABELS.get(name, name)}: {reason}"
                for name, reason in skipped_factors
            )
            messagebox.showerror(
                "No Applicable Sensitivity Factors",
                "The selected case has no active slider factors to sweep.\n\n"
                f"Selected case: {selected_case}\n\n"
                "Skipped factors:\n"
                f"{skipped_text}\n\n"
                "Choose `strong_benchmark_only` for benchmark-tightening sensitivity, "
                "or `strong_benchmark_psam` for benchmark + PSAM corridor sensitivity.",
            )
            return

        factor_count = len(applicable_factors)
        level_count_by_factor = {
            factor_name: len(_SENSITIVITY_COMPACT5_LEVELS.get(factor_name, ()))
            for factor_name in applicable_factors
        }
        total_level_count = sum(level_count_by_factor.values())
        estimated_runs = max(1, total_level_count * int(self.exp_replicates.get()))
        sec_per_run = 8.0 if bool(self.exp_fast_mode.get()) else 14.0
        eta_seconds = (float(estimated_runs) * sec_per_run) / float(worker_count)
        ets_enabled = not bool(self.exp_disable_carbon_pricing.get())
        factor_lines = "\n".join(
            "  - "
            + _SENSITIVITY_FACTOR_LABELS.get(factor_name, factor_name)
            + ": "
            + _format_sensitivity_level_values(factor_name)
            for factor_name in applicable_factors
        )
        skipped_lines = "\n".join(
            "  - "
            + _SENSITIVITY_FACTOR_LABELS.get(factor_name, factor_name)
            + f" ({reason})"
            for factor_name, reason in skipped_factors
        )
        skipped_block = f"\n\nSkipped for this case:\n{skipped_lines}" if skipped_lines else ""
        confirm_msg = (
            "Run slider sensitivity campaign now?\n\n"
            f"- Campaign ID: {campaign_id}\n"
            f"- Selected case: {selected_case}\n"
            "- Design: one-factor-at-a-time; other policy sliders stay frozen at "
            "their current dashboard values.\n"
            "- Fixed auction assumption for sensitivity: auction share 10% unless "
            "Auction share is the active sweep factor; reserve absorption 6% when PSAM is active.\n"
            f"- Active factors ({factor_count} factors, {total_level_count} total levels):\n"
            f"{factor_lines}"
            f"{skipped_block}\n"
            f"- Approx run units ({total_level_count} factor-levels x seeds): {estimated_runs}\n"
            f"- Parallel workers: {worker_count}"
            + (" (auto-capped for Windows stability)" if worker_count != requested_workers else "")
            + "\n"
            f"- ETS mode: {'ON (carbon pricing enabled)' if ets_enabled else 'OFF (no carbon pricing feedback)'}\n"
            f"- Approx runtime: {self._format_eta(eta_seconds)}\n\n"
            "Outputs will be grouped under output/tipping-study/campaigns/<campaign_id>/."
        )
        if not messagebox.askokcancel("Confirm Sensitivity Campaign", confirm_msg, icon="warning"):
            self.status_var.set("Slider sensitivity campaign canceled by user.")
            return

        study_root = Path(self.output_dir.get()) / "tipping-study"
        campaign_root = study_root / "campaigns" / campaign_id
        campaign_root.mkdir(parents=True, exist_ok=True)
        self._study_total_runs_est = estimated_runs
        self._study_log_cursor = 0
        self._study_last_progress = 0
        self._tipping_started_at = time.monotonic()

        project_root = Path(__file__).resolve().parents[1]
        cmd = [
            sys.executable,
            "-m",
            "carbontipping_abm.run",
            "--run-tipping-slider-sensitivity",
            "--data-dir",
            str(self.data_dir.get()),
            "--output-dir",
            str(self.output_dir.get()),
            "--tipping-campaign-id",
            campaign_id,
            "--tipping-campaign-root",
            str(study_root / "campaigns"),
            "--sensitivity-case",
            selected_case,
            "--sensitivity-factors",
            ",".join(applicable_factors),
            "--sensitivity-level-set",
            "compact5",
            "--start-year",
            str(_TIPPING_START_YEAR),
            "--final-year",
            str(_FIXED_FINAL_YEAR),
            "--calibration-start-year",
            str(int(self.calibration_start_year.get())),
            "--validation-start-year",
            str(int(self.validation_start_year.get())),
            "--policy-start-year",
            str(int(self.policy_start_year.get())),
            "--output-currency",
            str(self.output_currency.get()),
            "--enable-carbon-market" if ets_enabled else "--no-enable-carbon-market",
            "--benchmark-tightening-rate",
            str(_to_float(self.benchmark_tightening_rate.get())),
            "--auction-share",
            str(_SENSITIVITY_FIXED_AUCTION_SHARE),
            "--reserve-absorb-share",
            str(_SENSITIVITY_FIXED_RESERVE_ABSORB_SHARE),
            "--psam-intake-rate-phi",
            str(_to_float(self.psam_intake_rate_phi.get())),
            "--psam-min-adjustment-share-rho",
            str(_to_float(self.psam_min_adjustment_share_rho.get())),
            "--psam-min-adjustment-mtco2",
            str(_to_float(self.psam_min_adjustment_mtco2.get())),
            "--bau-issuance-ceiling-share",
            str(_to_float(self.bau_issuance_ceiling_share.get())),
            "--priority-trade-overrules" if bool(self.priority_trade_overrules.get()) else "--no-priority-trade-overrules",
            "--enable-carbon-credit-compliance"
            if bool(self.allow_carbon_credit_compliance.get())
            else "--no-enable-carbon-credit-compliance",
            "--carbon-credit-max-phase",
            "2",
            "--steady-rise-package-enabled"
            if bool(self.steady_rise_package.get())
            else "--no-steady-rise-package-enabled",
            "--enable-allowance-vintage-expiry",
            "--allowance-vintage-expiry-years",
            "2",
            "--enable-intra-year-expected-price-update",
            "--enforce-renewable-merit-priority",
            "--enforce-operating-lifetime-retirement"
            if bool(self.retirement_engine_enabled.get())
            else "--no-enforce-operating-lifetime-retirement",
            "--enable-profitability-retirement"
            if bool(self.retirement_engine_enabled.get())
            else "--no-enable-profitability-retirement",
            "--retirement-negative-margin-years",
            "5" if bool(self.retirement_engine_enabled.get()) else "999",
            "--retirement-min-age-mode",
            "lifetime",
            "--retirement-min-age-years",
            "15",
            "--enable-explicit-sell-store-rule",
            "--sell-store-tightening-weight",
            "0.60",
            "--sell-store-price-weight",
            "0.20",
            "--sell-store-max-reserve-share",
            "0.70",
            "--no-use-prebuilt-availability-schedule",
            "--no-enable-stochastic-outage-overlay",
            "--enable-annual-availability-variance",
            "--enable-behavioral-learning",
            "--behavioral-learning-rate",
            "0.30",
            "--enable-hysteresis-ets-pause"
            if bool(self.exp_hysteresis_pause.get())
            else "--no-enable-hysteresis-ets-pause",
            "--hysteresis-re-share-threshold",
            "0.50",
            "--hysteresis-consecutive-years",
            "3",
            "--parallel-workers",
            str(worker_count),
            "--worker-max-tasks-per-child",
            str(recycle_tasks_per_child),
            "--max-queued-futures-per-worker",
            "1",
            "--seeds-per-sample",
            str(max(1, int(self.exp_replicates.get()))),
            "--eoi-window",
            "5",
        ]
        cmd.append("--skip-reliability-recording" if bool(self.exp_fast_mode.get()) else "--no-skip-reliability-recording")
        cmd.append(
            "--skip-detailed-market-records"
            if bool(self.exp_fast_mode.get())
            else "--no-skip-detailed-market-records"
        )
        cmd.append("--export-results" if bool(self.export_tipping_csv.get()) else "--no-export-results")

        log_path = campaign_root / "dashboard_slider_sensitivity.log"
        try:
            self._study_log_file = open(log_path, "w", encoding="utf-8")
            creationflags = (
                subprocess.BELOW_NORMAL_PRIORITY_CLASS if sys.platform.startswith("win") else 0
            )
            study_env = {
                **os.environ,
                "PYTHONUNBUFFERED": "1",
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
            }
            self._study_process = subprocess.Popen(
                cmd,
                cwd=project_root,
                stdout=self._study_log_file,
                stderr=subprocess.STDOUT,
                text=True,
                creationflags=creationflags,
                env=study_env,
            )
            self._study_output_dir = campaign_root
            self._set_compute_progress(0.0, "Launching slider-sensitivity campaign...", eta_seconds=None)
            self.status_var.set(
                f"Slider sensitivity running... campaign={campaign_id} "
                + ("(ETS ON)" if ets_enabled else "(ETS OFF)")
                + f" | log: {log_path}"
            )
            self._set_busy(True)
            self.root.after(250, self._poll_tipping_process)
        except Exception as exc:  # noqa: BLE001
            if self._study_log_file is not None:
                self._study_log_file.close()
                self._study_log_file = None
            self._study_process = None
            self._set_busy(False)
            self._tipping_started_at = None
            self._set_compute_progress(0.0, "Slider sensitivity launch failed.", eta_seconds=None)
            messagebox.showerror("Slider sensitivity failed", str(exc))

    def run_targeted_interaction_campaign(self, interaction_design: str) -> None:
        if self._study_process is not None:
            return

        design_key = str(interaction_design).strip().lower()
        design_label = {
            "benchmark_phi": "Benchmark tightening x PSAM phi",
            "phi_rho": "PSAM phi x PSAM rho",
        }.get(design_key, design_key)
        if design_key not in {"benchmark_phi", "phi_rho"}:
            messagebox.showerror(
                "Unknown interaction design",
                f"Unsupported interaction design: {interaction_design}",
            )
            return

        campaign_id = str(self.tipping_campaign_id.get()).strip()
        if not campaign_id:
            campaign_id = datetime.now().strftime("campaign_%Y%m%d_%H%M%S")
            self.tipping_campaign_id.set(campaign_id)

        requested_workers = max(1, int(self.exp_parallel_workers.get()))
        worker_count = requested_workers
        recycle_tasks_per_child = 4
        if os.name == "nt":
            worker_count = min(worker_count, 4)
            recycle_tasks_per_child = 0

        seeds = max(1, int(self.exp_replicates.get()))
        combo_count = 5
        estimated_runs = combo_count * seeds
        sec_per_run = 8.0 if bool(self.exp_fast_mode.get()) else 14.0
        eta_seconds = (float(estimated_runs) * sec_per_run) / float(worker_count)
        if design_key == "benchmark_phi":
            matrix_lines = (
                "  - LL: benchmark 2%, phi 0.20\n"
                "  - LH: benchmark 2%, phi 0.35\n"
                "  - HL: benchmark 5%, phi 0.20\n"
                "  - HH: benchmark 5%, phi 0.35\n"
                "  - C:  benchmark 3%, phi 0.30\n"
                "  Fixed: rho 0.021, m_min 7.3 MtCO2, cap share 1.00"
            )
        else:
            matrix_lines = (
                "  - LL: phi 0.20, rho 0.015\n"
                "  - LH: phi 0.20, rho 0.035\n"
                "  - HL: phi 0.35, rho 0.015\n"
                "  - HH: phi 0.35, rho 0.035\n"
                "  - C:  phi 0.30, rho 0.021\n"
                "  Fixed: benchmark tightening 2%, m_min 7.3 MtCO2, cap share 1.00"
            )
        confirm_msg = (
            "Run targeted interaction campaign now?\n\n"
            f"- Campaign ID: {campaign_id}\n"
            f"- Design: {design_label}\n"
            "- Case: strong benchmark + PSAM\n"
            "- Design type: 2x2 corners + center point; same seeds reused across combinations.\n"
            "- ETS mode: ON (carbon pricing enabled for interaction testing)\n"
            "- Fixed auction assumption: auction share 10%; reserve absorption 6%.\n"
            "- Central uncertainties: demand, fuel, renewable return, and learning all fixed at 1.0.\n"
            f"- Matrix:\n{matrix_lines}\n"
            f"- Approx run units ({combo_count} combos x {seeds} seeds): {estimated_runs}\n"
            f"- Parallel workers: {worker_count}"
            + (" (auto-capped for Windows stability)" if worker_count != requested_workers else "")
            + "\n"
            f"- Approx runtime: {self._format_eta(eta_seconds)}\n\n"
            "Outputs will be grouped under output/tipping-study/campaigns/<campaign_id>/sensitivity/."
        )
        if not messagebox.askokcancel("Confirm Targeted Interaction", confirm_msg, icon="warning"):
            self.status_var.set("Targeted interaction campaign canceled by user.")
            return

        study_root = Path(self.output_dir.get()) / "tipping-study"
        campaign_root = study_root / "campaigns" / campaign_id
        campaign_root.mkdir(parents=True, exist_ok=True)
        self._study_total_runs_est = estimated_runs
        self._study_log_cursor = 0
        self._study_last_progress = 0
        self._tipping_started_at = time.monotonic()

        project_root = Path(__file__).resolve().parents[1]
        cmd = [
            sys.executable,
            "-m",
            "carbontipping_abm.run",
            "--run-tipping-targeted-interaction",
            "--interaction-design",
            design_key,
            "--data-dir",
            str(self.data_dir.get()),
            "--output-dir",
            str(self.output_dir.get()),
            "--tipping-campaign-id",
            campaign_id,
            "--tipping-campaign-root",
            str(study_root / "campaigns"),
            "--start-year",
            str(_TIPPING_START_YEAR),
            "--final-year",
            str(_FIXED_FINAL_YEAR),
            "--calibration-start-year",
            str(int(self.calibration_start_year.get())),
            "--validation-start-year",
            str(int(self.validation_start_year.get())),
            "--policy-start-year",
            str(int(self.policy_start_year.get())),
            "--output-currency",
            str(self.output_currency.get()),
            "--enable-carbon-market",
            "--benchmark-tightening-rate",
            str(_to_float(self.benchmark_tightening_rate.get())),
            "--auction-share",
            str(_SENSITIVITY_FIXED_AUCTION_SHARE),
            "--reserve-absorb-share",
            str(_SENSITIVITY_FIXED_RESERVE_ABSORB_SHARE),
            "--psam-intake-rate-phi",
            str(_to_float(self.psam_intake_rate_phi.get())),
            "--psam-min-adjustment-share-rho",
            str(_to_float(self.psam_min_adjustment_share_rho.get())),
            "--psam-min-adjustment-mtco2",
            str(_to_float(self.psam_min_adjustment_mtco2.get())),
            "--bau-issuance-ceiling-share",
            str(_to_float(self.bau_issuance_ceiling_share.get())),
            "--priority-trade-overrules" if bool(self.priority_trade_overrules.get()) else "--no-priority-trade-overrules",
            "--enable-carbon-credit-compliance"
            if bool(self.allow_carbon_credit_compliance.get())
            else "--no-enable-carbon-credit-compliance",
            "--carbon-credit-max-phase",
            "2",
            "--steady-rise-package-enabled"
            if bool(self.steady_rise_package.get())
            else "--no-steady-rise-package-enabled",
            "--enable-allowance-vintage-expiry",
            "--allowance-vintage-expiry-years",
            "2",
            "--enable-intra-year-expected-price-update",
            "--enforce-renewable-merit-priority",
            "--enforce-operating-lifetime-retirement"
            if bool(self.retirement_engine_enabled.get())
            else "--no-enforce-operating-lifetime-retirement",
            "--enable-profitability-retirement"
            if bool(self.retirement_engine_enabled.get())
            else "--no-enable-profitability-retirement",
            "--retirement-negative-margin-years",
            "5" if bool(self.retirement_engine_enabled.get()) else "999",
            "--retirement-min-age-mode",
            "lifetime",
            "--retirement-min-age-years",
            "15",
            "--enable-explicit-sell-store-rule",
            "--sell-store-tightening-weight",
            "0.60",
            "--sell-store-price-weight",
            "0.20",
            "--sell-store-max-reserve-share",
            "0.70",
            "--no-use-prebuilt-availability-schedule",
            "--no-enable-stochastic-outage-overlay",
            "--enable-annual-availability-variance",
            "--enable-behavioral-learning",
            "--behavioral-learning-rate",
            "0.30",
            "--enable-hysteresis-ets-pause"
            if bool(self.exp_hysteresis_pause.get())
            else "--no-enable-hysteresis-ets-pause",
            "--hysteresis-re-share-threshold",
            "0.50",
            "--hysteresis-consecutive-years",
            "3",
            "--parallel-workers",
            str(worker_count),
            "--worker-max-tasks-per-child",
            str(recycle_tasks_per_child),
            "--max-queued-futures-per-worker",
            "1",
            "--seeds-per-sample",
            str(seeds),
            "--eoi-window",
            "5",
        ]
        cmd.append("--skip-reliability-recording" if bool(self.exp_fast_mode.get()) else "--no-skip-reliability-recording")
        cmd.append(
            "--skip-detailed-market-records"
            if bool(self.exp_fast_mode.get())
            else "--no-skip-detailed-market-records"
        )
        cmd.append("--export-results" if bool(self.export_tipping_csv.get()) else "--no-export-results")

        log_path = campaign_root / f"dashboard_interaction_{design_key}.log"
        try:
            self._study_log_file = open(log_path, "w", encoding="utf-8")
            creationflags = (
                subprocess.BELOW_NORMAL_PRIORITY_CLASS if sys.platform.startswith("win") else 0
            )
            study_env = {
                **os.environ,
                "PYTHONUNBUFFERED": "1",
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
            }
            self._study_process = subprocess.Popen(
                cmd,
                cwd=project_root,
                stdout=self._study_log_file,
                stderr=subprocess.STDOUT,
                text=True,
                creationflags=creationflags,
                env=study_env,
            )
            self._study_output_dir = campaign_root
            self._set_compute_progress(0.0, "Launching targeted interaction campaign...", eta_seconds=None)
            self.status_var.set(
                f"Targeted interaction running... campaign={campaign_id} | {design_label} | log: {log_path}"
            )
            self._set_busy(True)
            self.root.after(250, self._poll_tipping_process)
        except Exception as exc:  # noqa: BLE001
            if self._study_log_file is not None:
                self._study_log_file.close()
                self._study_log_file = None
            self._study_process = None
            self._set_busy(False)
            self._tipping_started_at = None
            self._set_compute_progress(0.0, "Targeted interaction launch failed.", eta_seconds=None)
            messagebox.showerror("Targeted interaction failed", str(exc))

    def _poll_tipping_process(self) -> None:
        proc = self._study_process
        if proc is None:
            return
        self._update_tipping_progress_from_log()
        rc = proc.poll()
        if rc is None:
            self.root.after(400, self._poll_tipping_process)
            return
        out = self._study_output_dir
        log_path = None
        if self._study_log_file is not None:
            log_path = Path(self._study_log_file.name)
            self._study_log_file.close()
            self._study_log_file = None
        self._study_process = None
        self._study_output_dir = None
        self._tipping_started_at = None
        self._set_busy(False)
        if rc == 0:
            self._set_compute_progress(100.0, "Tipping study complete.", eta_seconds=0.0)
            self.status_var.set("Tipping study complete.")
            if out is None:
                out = Path(self.output_dir.get()) / "tipping-study"
            cumulative_candidates = [
                out / "cumulative" / "fig_robust_region_map_cumulative.png",
                out.parent / "fig_robust_region_map_cumulative.png",
                out.parent / "cumulative" / "fig_robust_region_map_cumulative.png",
                out.parent.parent / "cumulative" / "fig_robust_region_map_cumulative.png",
            ]
            cumulative_map = next((p for p in cumulative_candidates if p.exists()), cumulative_candidates[0])
            extra = (
                f"\nCumulative robust map: {cumulative_map}"
                if cumulative_map.exists()
                else ""
            )
            messagebox.showinfo(
                "Tipping study complete",
                f"Outputs saved to {out}{extra}",
            )
            return
        self._set_compute_progress(0.0, "Tipping study failed.", eta_seconds=None)
        self.status_var.set("Tipping study failed.")
        if log_path is not None and log_path.exists():
            tail = "\n".join(log_path.read_text(encoding="utf-8", errors="ignore").splitlines()[-20:])
            messagebox.showerror(
                "Tipping study failed",
                f"Exit code: {rc}\nLog tail:\n{tail}",
            )
            return
        messagebox.showerror("Tipping study failed", f"Exit code: {rc}")

    def _update_tipping_progress_from_log(self) -> None:
        if self._study_log_file is None:
            return
        log_path = Path(self._study_log_file.name)
        if not log_path.exists():
            return
        with log_path.open("r", encoding="utf-8", errors="ignore") as fh:
            fh.seek(self._study_log_cursor)
            chunk = fh.read()
            self._study_log_cursor = fh.tell()
        if not chunk:
            return
        progress_re = re.compile(r"\[PROGRESS\]\s*(\d+)\s*/\s*(\d+)\s*(.*)")
        running_re = re.compile(r"\[RUNNING\]\s*(\d+)\s*/\s*(\d+)\s*(.*)")
        for line in chunk.splitlines():
            m = progress_re.search(line)
            if m is not None:
                current = max(0, int(m.group(1)))
                total = max(1, int(m.group(2)))
                suffix = str(m.group(3)).strip()
                self._study_last_progress = current
                pct = min(99.0, 100.0 * (float(current) / float(total)))
                eta_seconds: float | None = None
                if self._tipping_started_at is not None and current > 0:
                    elapsed = max(0.0, time.monotonic() - self._tipping_started_at)
                    remaining = max(0.0, float(total - current))
                    eta_seconds = (elapsed / float(current)) * remaining
                if suffix:
                    self._set_compute_progress(pct, f"Tipping study: {suffix}", eta_seconds=eta_seconds)
                    self.status_var.set(f"Tipping study running... {current}/{total} ({pct:.0f}%)")
                else:
                    self._set_compute_progress(pct, "Tipping study running...", eta_seconds=eta_seconds)
                    self.status_var.set(f"Tipping study running... {current}/{total} ({pct:.0f}%)")
                continue
            rm = running_re.search(line)
            if rm is None:
                continue
            started = max(0, int(rm.group(1)))
            total = max(1, int(rm.group(2)))
            suffix = str(rm.group(3)).strip()
            done = max(0, int(self._study_last_progress))
            pct = min(99.0, 100.0 * (float(done) / float(total)))
            if done <= 0 and started > 0:
                pct = max(pct, 1.0)
            status_text = f"Tipping study: {suffix}" if suffix else "Tipping study running..."
            self._set_compute_progress(pct, status_text, eta_seconds=None)
            if suffix:
                self.status_var.set(
                    f"Tipping study running... started {started}/{total}, completed {done}/{total} ({pct:.0f}%)"
                )
            else:
                self.status_var.set(
                    f"Tipping study running... started {started}/{total}, completed {done}/{total} ({pct:.0f}%)"
                )

    def _refresh_all_views(self) -> None:
        if self.selected_model is None or self.baseline_model is None:
            self._draw_interaction_placeholder("Run Scenario to render map.")
            self._draw_merit_placeholder("Run Scenario to render merit-order view.")
            return
        self._ensure_view_indexes()
        if self._dashboard_bau_overlay is None:
            self._build_dashboard_bau_overlay()
        try:
            self._draw_interaction_map()
        except Exception as exc:  # noqa: BLE001
            self._draw_interaction_placeholder("Map render failed.")
            self.status_var.set(f"Map render failed: {exc}")
        try:
            self._draw_merit_order_chart()
        except Exception as exc:  # noqa: BLE001
            self._draw_merit_placeholder("Merit-order render failed.")
            self.status_var.set(f"Merit-order render failed: {exc}")
        try:
            self._draw_transition_chart()
            self._draw_carbon_chart()
            self._draw_system_chart()
            self._refresh_tipping_monitor()
        except Exception as exc:  # noqa: BLE001
            self.status_var.set(f"View refresh failed: {exc}")

    def _draw_transition_chart(self) -> None:
        if self.selected_model is None or self.baseline_model is None:
            return
        ax: Any = self.ax_transition
        ax.clear()
        active_year = self._active_year()
        overlay_re = self._overlay_series("re_share_generation", up_to_year=active_year)
        overlay_fossil = self._overlay_series("fossil_share_generation", up_to_year=active_year)
        if overlay_re is not None and overlay_fossil is not None:
            years, base_re = overlay_re
            _, base_fossil = overlay_fossil
        else:
            years, base_re, base_fossil = _series_mix(self.baseline_model, up_to_year=active_year)
        years_s, sel_re, sel_fossil = _series_mix(self.selected_model, up_to_year=active_year)
        ax.plot(
            years_s,
            sel_re,
            color="#2E7D32",
            linewidth=1.9,
            alpha=0.95,
            zorder=2,
            marker="o",
            markersize=2.2,
            markevery=max(1, len(years_s) // 8),
            label="Scenario RE share",
        )
        ax.plot(
            years_s,
            sel_fossil,
            color="#616161",
            linewidth=1.9,
            alpha=0.95,
            zorder=2,
            marker="o",
            markersize=2.2,
            markevery=max(1, len(years_s) // 8),
            label="Scenario fossil share",
        )
        # Draw baseline on top so dashed lines remain visible even if series overlap.
        ax.plot(
            years,
            base_re,
            linestyle=(0, (6, 3)),
            color="#1E88E5",
            linewidth=2.2,
            alpha=0.95,
            zorder=4,
            marker="s",
            markersize=2.6,
            markevery=max(1, len(years) // 8),
            label=f"{_BAU_LEGEND_NAME} RE share",
        )
        ax.plot(
            years,
            base_fossil,
            linestyle=(0, (6, 3)),
            color="#455A64",
            linewidth=2.2,
            alpha=0.95,
            zorder=4,
            marker="s",
            markersize=2.6,
            markevery=max(1, len(years) // 8),
            label=f"{_BAU_LEGEND_NAME} fossil share",
        )
        ax.axhline(0.5, color="#000", linewidth=1.0, linestyle=":", label="50% threshold")
        if (
            len(years) == len(years_s)
            and len(base_re) == len(sel_re)
            and len(base_fossil) == len(sel_fossil)
            and np.allclose(np.asarray(base_re, dtype=float), np.asarray(sel_re, dtype=float), atol=1e-9)
            and np.allclose(np.asarray(base_fossil, dtype=float), np.asarray(sel_fossil, dtype=float), atol=1e-9)
        ):
            ax.text(
                0.995,
                0.03,
                f"{_BAU_LEGEND_NAME} overlaps scenario for visible years.",
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=8,
                color="#546E7A",
                bbox={
                    "boxstyle": "round,pad=0.2",
                    "facecolor": "#FAFAFA",
                    "edgecolor": "#CFD8DC",
                    "alpha": 0.80,
                    "linewidth": 0.6,
                },
            )
        ax.set_ylim(0.0, 1.0)
        ax.set_ylabel("Share")
        ax.set_title("Generation Mix Transition (Fossil vs Renewables)")
        _set_year_ticks(ax, _FIXED_START_YEAR, _FIXED_FINAL_YEAR)
        ax.grid(alpha=0.22)
        ax.legend(loc="upper left", ncols=2, fontsize=8)
        self.fig_transition.tight_layout(pad=1.0)
        self.canvas_transition.draw_idle()

    def _draw_carbon_chart(self) -> None:
        if self.selected_model is None or self.baseline_model is None:
            return
        ax: Any = self.ax_carbon
        ax_int: Any = self.ax_carbon_intensity
        ax.clear()
        ax_int.clear()
        ax2: Any = self.ax_carbon_volume
        ax2.clear()
        active_year = self._active_year()
        years_b, price_b, vol_b = _carbon_series(
            self.baseline_model, self.output_currency.get(), up_to_year=active_year)
        years_s, price_s, vol_s = _carbon_series(
            self.selected_model, self.output_currency.get(), up_to_year=active_year)
        price_base_color = "#546E7A"
        price_scenario_color = "#7B1FA2"
        volume_base_color = "#B0BEC5"
        volume_scenario_color = "#9575CD"

        ax.yaxis.set_label_position("left")
        ax.yaxis.tick_left()
        ax2.yaxis.set_label_position("right")
        ax2.yaxis.tick_right()
        ax2.spines["left"].set_visible(False)
        ax2.spines["right"].set_position(("axes", 1.0))

        ax.plot(
            years_b,
            price_b,
            "--",
            color=price_base_color,
            linewidth=1.8,
            label=f"{_BAU_LEGEND_NAME} carbon price",
        )
        ax.plot(years_s, price_s, color=price_scenario_color, linewidth=1.9, label="Scenario carbon price")
        ax.set_ylabel(f"{self.output_currency.get()}/tCO2", color=price_scenario_color)
        ax.tick_params(axis="y", colors=price_scenario_color)

        years_b_arr = np.asarray(years_b, dtype=float)
        years_s_arr = np.asarray(years_s, dtype=float)
        vol_b_mt = np.asarray(vol_b, dtype=float) / 1_000_000.0
        vol_s_mt = np.asarray(vol_s, dtype=float) / 1_000_000.0
        if years_b_arr.size > 0:
            ax2.bar(
                years_b_arr - 0.20,
                vol_b_mt,
                width=0.36,
                color=volume_base_color,
                alpha=0.45,
                edgecolor="none",
                label=f"{_BAU_LEGEND_NAME} traded volume",
                zorder=1,
            )
        if years_s_arr.size > 0:
            ax2.bar(
                years_s_arr + 0.20,
                vol_s_mt,
                width=0.36,
                color=volume_scenario_color,
                alpha=0.38,
                edgecolor="#5E35B1",
                linewidth=0.4,
                label="Scenario traded volume",
                zorder=1,
            )
        ax2.set_ylabel("MtCO2 traded", color="#5E35B1")
        ax2.tick_params(axis="y", colors="#5E35B1")
        ax.set_title("Carbon Price and Trading Volume")
        _set_year_ticks(ax, _FIXED_START_YEAR, _FIXED_FINAL_YEAR)
        price_handles, price_labels = ax.get_legend_handles_labels()
        volume_handles, volume_labels = ax2.get_legend_handles_labels()
        if price_handles:
            ax.legend(price_handles, price_labels, loc="upper left", fontsize=8)
        if volume_handles:
            ax2.legend(volume_handles, volume_labels, loc="upper right", fontsize=8)
        overlay_int = self._overlay_series("emission_intensity_tco2_mwh", up_to_year=active_year)
        if overlay_int is not None:
            years_i_b, intensity_b = overlay_int
        else:
            years_i_b, intensity_b = _emission_intensity_series(self.baseline_model, up_to_year=active_year)
        years_i_s, intensity_s = _emission_intensity_series(self.selected_model, up_to_year=active_year)
        ax_int.plot(years_i_s, intensity_s, color="#1B5E20", linewidth=1.8, label="Scenario intensity", zorder=2)
        ax_int.plot(
            years_i_b,
            intensity_b,
            linestyle=(0, (6, 3)),
            color="#455A64",
            linewidth=2.0,
            marker="s",
            markersize=2.4,
            markevery=max(1, len(years_i_b) // 8),
            label=f"{_BAU_LEGEND_NAME} intensity",
            zorder=4,
        )
        ax_int.set_ylabel("tCO2/MWh")
        ax_int.set_title("National Emission Intensity (tCO2/MWh)")
        _set_year_ticks(ax_int, _FIXED_START_YEAR, _FIXED_FINAL_YEAR)
        ax_int.grid(alpha=0.22)
        ax_int.legend(loc="upper right", fontsize=8)
        self.fig_carbon.tight_layout()
        self.canvas_carbon.draw_idle()

    def _get_official_shapes(self) -> list[dict[str, Any]]:
        if self._official_shapes is None:
            cache_path = Path(self.data_dir.get()) / "geo" / \
                "geoBoundaries-IDN-ADM1_simplified.geojson"
            self._official_shapes = _load_official_idn_shapes(cache_path)
        return self._official_shapes

    def _get_dispatch_pixels(self) -> tuple[dict[int, list[tuple[float, float]]], dict[int, tuple[float, float]]]:
        if self._dispatch_pixels is not None and self._dispatch_centroids is not None:
            return self._dispatch_pixels, self._dispatch_centroids
        shapes = self._get_official_shapes()
        if shapes:
            pixels, centroids = _build_pixel_regions_from_shapes(
                shapes,
                cell_deg=self._dispatch_cell_deg,
            )
        else:
            pixels = {}
            centroids = {}
            for rid, shape in _macro_region_shapes().items():
                ring = cast(list[tuple[float, float]], shape["poly"])
                if len(ring) < 4:
                    continue
                xs = [p[0] for p in ring]
                ys = [p[1] for p in ring]
                min_x, max_x = min(xs), max(xs)
                min_y, max_y = min(ys), max(ys)
                cells: list[tuple[float, float]] = []
                ix_min = int(math.floor((min_x - 94.0) / self._dispatch_cell_deg)) - 1
                ix_max = int(math.ceil((max_x - 94.0) / self._dispatch_cell_deg)) + 1
                iy_min = int(math.floor((min_y + 12.0) / self._dispatch_cell_deg)) - 1
                iy_max = int(math.ceil((max_y + 12.0) / self._dispatch_cell_deg)) + 1
                for ix in range(ix_min, ix_max + 1):
                    cx = 94.0 + (float(ix) + 0.5) * self._dispatch_cell_deg
                    for iy in range(iy_min, iy_max + 1):
                        cy = -12.0 + (float(iy) + 0.5) * self._dispatch_cell_deg
                        if _point_in_polygon(cx, cy, ring):
                            cells.append((cx, cy))
                if not cells:
                    cx, cy = _shape_centroid(ring)
                    cells = [(cx, cy)]
                pixels[rid] = cells
                centroids[rid] = (
                    sum(x for x, _ in cells) / float(len(cells)),
                    sum(y for _, y in cells) / float(len(cells)),
                )
        self._dispatch_pixels = pixels
        self._dispatch_centroids = centroids
        return pixels, centroids

    def _draw_interaction_map(self) -> None:
        if self.selected_model is None:
            return
        ax: Any = self.map_ax
        # Keep map viewport fixed each redraw; prevent cumulative shrinking from dynamic artists.
        ax.set_position([0.06, 0.11, 0.82, 0.79])
        if self._map_colorbar is not None:
            try:
                self._map_colorbar.remove()
            except Exception:  # noqa: BLE001
                pass
            self._map_colorbar = None
        if self._map_cbar_ax is None:
            fig_any: Any = self.map_fig
            self._map_cbar_ax = fig_any.add_axes([0.895, 0.17, 0.016, 0.68])
        else:
            try:
                self._map_cbar_ax.cla()
            except Exception:  # noqa: BLE001
                pass
        ax.clear()
        coords = _region_coords()
        active_year = self._active_year()
        dispatch_meta = _dispatch_region_meta()
        label_offsets = _dispatch_label_offsets()
        dispatch_pixels, dispatch_centroids = self._get_dispatch_pixels()
        selected_index = self._view_index_selected or {}
        compact_by_year = cast(
            dict[int, dict[str, Any]],
            selected_index.get("compact_by_year", {}),
        )
        active_compact = compact_by_year.get(active_year, {})
        if not active_compact and compact_by_year:
            compact_years = sorted(int(y) for y in compact_by_year.keys())
            compact_past = [y for y in compact_years if y <= active_year]
            use_year = max(compact_past) if compact_past else max(compact_years)
            active_compact = compact_by_year.get(use_year, {})

        reg_rows = cast(
            list[dict[str, Any]],
            selected_index.get("regional_by_year", {}).get(active_year, []),
        )
        macro_mix: dict[int, tuple[float, float]] = {}
        for row in reg_rows:
            region_code = int(_to_float(row.get("Region")))
            macro_id = _macro_region_for_code(region_code, dispatch_centroids)
            total_gwh = _to_float(row.get("Electricity production (GWh)"))
            re_ratio = _renewable_share_region_row(row)
            prev_re, prev_total = macro_mix.get(macro_id, (0.0, 0.0))
            macro_mix[macro_id] = (
                prev_re + (re_ratio * total_gwh),
                prev_total + total_gwh,
            )

        half = 0.5 * self._dispatch_cell_deg
        gap = min(self._dispatch_gap_deg, half * 0.8)
        for rid, meta in dispatch_meta.items():
            re_weighted, tot = macro_mix.get(rid, (0.0, 0.0))
            re_share = (re_weighted / tot) if tot > 0 else 0.0
            fill_color = _mix_color_gray_to_green(re_share)
            cells = dispatch_pixels.get(rid, [])
            for cx, cy in cells:
                ax.add_patch(
                    Rectangle(
                        (cx - half + gap, cy - half + gap),
                        max(0.05, self._dispatch_cell_deg - 2.0 * gap),
                        max(0.05, self._dispatch_cell_deg - 2.0 * gap),
                        facecolor=fill_color,
                        alpha=0.90,
                        edgecolor="#ECEFF1",
                        linewidth=0.35,
                        zorder=0,
                    )
                )
            label_pos = dispatch_centroids.get(rid)
            if label_pos is None:
                fallback = _macro_region_shapes().get(rid)
                if fallback is not None:
                    label_pos = _shape_centroid(cast(Sequence[tuple[float, float]], fallback["poly"]))
            if label_pos is not None:
                lx, ly = label_pos
                dx, dy = label_offsets.get(rid, (0.0, 0.0))
                is_selected = int(rid) == int(self._selected_macro_region)
                ax.text(
                    lx + dx,
                    ly + dy,
                    f"R{rid} {meta['name']}\nRE {re_share*100:.0f}%",
                    fontsize=7.2,
                    ha="center",
                    va="center",
                    color="#263238",
                    bbox={
                        "boxstyle": "round,pad=0.22",
                        "facecolor": "#FFF8E1" if not is_selected else "#FFF3CD",
                        "edgecolor": "#D7CCC8" if not is_selected else "#EF6C00",
                        "alpha": 0.72 if not is_selected else 0.88,
                        "linewidth": 0.55 if not is_selected else 1.15,
                    },
                    zorder=1,
                )

        # Draw custom gradient legend (red=fossil -> green=renewables).
        self._draw_map_gradient_legend()

        comp = cast(
            list[dict[str, Any]],
            selected_index.get("compliance_by_year", {}).get(active_year, []),
        )
        uid_to_region = {int(_to_float(r.get("plant_uid"))): int(
            _to_float(r.get("region_code"))) for r in comp}
        government_region = 4
        government_name = "Government"
        government_coord = dispatch_centroids.get(
            government_region, coords.get(government_region, (106.8, -6.2))
        )
        active_session = self._active_session()
        trades = cast(
            list[dict[str, Any]],
            selected_index.get("trades_by_year_session", {}).get((active_year, active_session), []),
        )
        ax.scatter(government_coord[0], government_coord[1], s=56,
                   color="#EF6C00", alpha=0.9, zorder=5)
        ax.text(government_coord[0] + 0.5, government_coord[1] + 0.2,
                government_name, fontsize=8, color="#BF360C", zorder=6,
                bbox={
                    "boxstyle": "round,pad=0.15",
                    "facecolor": "#FFF8E1",
                    "edgecolor": "#E0C9A6",
                    "alpha": 0.72,
                    "linewidth": 0.5,
                })
        max_vol = max((_to_float(t.get("quantity_tco2")) for t in trades), default=0.0)

        def entity_point(uid: int, region: int) -> tuple[float, float]:
            if uid <= 0:
                return government_coord
            cells = dispatch_pixels.get(region, [])
            if not cells:
                return dispatch_centroids.get(region, coords.get(region, government_coord))
            idx = abs(int(uid)) % len(cells)
            return cells[idx]

        top_trades = sorted(trades, key=lambda r: -_to_float(r.get("quantity_tco2")))[:12]
        for tr in top_trades:
            qty = _to_float(tr.get("quantity_tco2"))
            buyer_uid = int(_to_float(tr.get("buyer_uid")))
            seller_uid = int(_to_float(tr.get("seller_uid")))
            buyer_region = uid_to_region.get(buyer_uid, government_region if buyer_uid <= 0 else 0)
            seller_region = uid_to_region.get(seller_uid, government_region if seller_uid <= 0 else 0)
            if buyer_region <= 0 or seller_region <= 0:
                continue
            x1, y1 = entity_point(seller_uid, seller_region)
            x2, y2 = entity_point(buyer_uid, buyer_region)
            if abs(x1 - x2) < 1e-9 and abs(y1 - y2) < 1e-9:
                continue
            ratio = qty / max(max_vol, 1.0)
            width = 0.30 + (2.0 * ratio)
            alpha = 0.10 + (0.26 * ratio)
            ax.add_patch(
                FancyArrowPatch(
                    (x1, y1),
                    (x2, y2),
                    connectionstyle="arc3,rad=0.20",
                    arrowstyle="-",
                    linewidth=width,
                    color="#8E24AA",
                    alpha=alpha,
                    zorder=3,
                )
            )

        labeled: set[int] = set()
        for tr in top_trades:
            for role in ("seller_uid", "buyer_uid"):
                uid = int(_to_float(tr.get(role)))
                if uid <= 0 or uid in labeled:
                    continue
                reg = uid_to_region.get(uid, 0)
                if reg <= 0:
                    continue
                px, py = entity_point(uid, reg)
                ax.scatter(px, py, s=14, color="#6A1B9A", alpha=0.72, zorder=5)
                labeled.add(uid)

        if not trades:
            ax.text(120.0, -2.0, f"No trade activity in {active_session.upper()} session",
                    ha="center", fontsize=8, color="#555")

        merit_region_meta = _dispatch_region_meta().get(
            int(self._selected_macro_region), {"name": f"R{int(self._selected_macro_region)}"}
        )
        ax.set_title(
            f"Interaction Map | Year {active_year} | Session {active_session.upper()} | "
            f"Merit focus: R{int(self._selected_macro_region)} {merit_region_meta['name']}"
        )
        ax.set_xlabel("Longitude (proxy)")
        ax.set_ylabel("Latitude (proxy)")
        ax.set_xlim(*_MAP_XLIM)
        ax.set_ylim(*_MAP_YLIM)
        ax.set_aspect("equal", adjustable="box", anchor="C")
        ax.grid(alpha=0.08, linewidth=0.55)
        average_cost_display = _to_float(active_compact.get("average_cost_display_mwh"))
        display_currency = str(
            active_compact.get("display_currency", self.output_currency.get())
        ).strip().upper()
        if average_cost_display > 0.0:
            if display_currency == "USD":
                avg_cost_label = (
                    f"National avg generation cost: {average_cost_display:.2f} USD/MWh "
                    f"({average_cost_display * 0.1:.2f} cent/kWh)"
                )
            else:
                avg_cost_label = (
                    f"National avg generation cost: {average_cost_display:.0f} IDR/MWh "
                    f"({average_cost_display / 1000.0:.2f} IDR/kWh)"
                )
        else:
            avg_cost_label = "National avg generation cost: n/a"
        ax.text(
            0.015,
            0.02,
            avg_cost_label,
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=7.6,
            color="#263238",
            bbox={
                "boxstyle": "round,pad=0.20",
                "facecolor": "#FFF8E1",
                "edgecolor": "#D7CCC8",
                "alpha": 0.85,
                "linewidth": 0.55,
            },
            zorder=8,
        )
        self.map_canvas.draw_idle()

    def _draw_merit_order_chart(self) -> None:
        if (
            self.selected_model is None
            or self.merit_fig is None
            or not self.merit_axes
            or self.merit_canvas is None
        ):
            self._draw_merit_placeholder("Run Scenario to render merit-order view.")
            return
        selected_index = self._view_index_selected or {}
        active_year = self._active_year()
        active_session = self._active_session().strip().lower()
        rid = int(self._selected_macro_region)
        region_meta = _dispatch_region_meta().get(rid, {"name": f"Region {rid}"})
        self.merit_title_var.set(
            f"Merit Order (all technologies) - R{rid} {region_meta['name']} | Year {active_year} | Session: {active_session.upper()}"
        )

        pp_rows_by_year = cast(dict[int, list[dict[str, Any]]], selected_index.get("powerplant_by_year", {}))
        regional_rows_by_year = cast(
            dict[int, list[dict[str, Any]]],
            selected_index.get("regional_by_year", {}),
        )
        data_year = int(active_year)
        pp_rows = pp_rows_by_year.get(data_year, [])
        if not pp_rows and pp_rows_by_year:
            years_with_rows = sorted(int(y) for y in pp_rows_by_year.keys())
            past = [y for y in years_with_rows if y <= active_year]
            data_year = max(past) if past else max(years_with_rows)
            pp_rows = pp_rows_by_year.get(data_year, [])
        if self._merit_legend_artist is not None:
            try:
                self._merit_legend_artist.remove()
            except Exception:  # noqa: BLE001
                pass
            self._merit_legend_artist = None
        if not pp_rows:
            self._draw_merit_placeholder("No power-plant dispatch rows for selected year.")
            return

        dispatch_centroids = self._dispatch_centroids
        display_ccy = str(self.output_currency.get()).upper()
        phase_lookup = {
            phase_name.strip().lower(): (phase_name, production_key, cost_prefix)
            for phase_name, production_key, cost_prefix in _MERIT_PHASE_SPECS
        }
        phase_name, production_key, cost_prefix = phase_lookup.get(active_session, _MERIT_PHASE_SPECS[0])
        all_phase_keys = [phase_spec[1] for phase_spec in _MERIT_PHASE_SPECS]
        ax = self.merit_axes[0]
        ax.clear()
        ax.set_facecolor("#FFF8E1")

        def collect_segments_for_region(
            region_id: int,
        ) -> tuple[list[tuple[float, float, str]], float, float]:
            segments: list[tuple[float, float, str]] = []
            phase_dispatched = 0.0
            total_dispatched = 0.0
            for row in pp_rows:
                region_code = int(_to_float(row.get("PPRegion")))
                if _macro_region_for_code(region_code, dispatch_centroids) != region_id:
                    continue
                production_mwh_day = max(0.0, _to_float(row.get(production_key)))
                phase_dispatched += production_mwh_day
                total_dispatched += sum(max(0.0, _to_float(row.get(key))) for key in all_phase_keys)
                available_day = max(
                    0.0,
                    _to_float(row.get("PPAvailableProduction_MWh_day")),
                    sum(max(0.0, _to_float(row.get(key))) for key in all_phase_keys),
                )
                if available_day <= 0.0:
                    continue
                unit_total_dispatch = sum(max(0.0, _to_float(row.get(key))) for key in all_phase_keys)
                phase_share = (
                    production_mwh_day / unit_total_dispatch
                    if unit_total_dispatch > 1e-9
                    else {"base": 0.55, "cycle": 0.30, "peak": 0.15}.get(active_session, 1.0 / 3.0)
                )
                qty_mwh_day = available_day * max(0.0, min(1.0, phase_share))
                if qty_mwh_day <= 0.0:
                    continue
                pp_code = int(_to_float(row.get("PPCode")))
                tech_label = _MERIT_TECH_LABEL_BY_CODE.get(pp_code, f"Tech {pp_code}")
                cost_key_disp = f"{cost_prefix}_{display_ccy}_MWh"
                cost_mwh = _to_float(row.get(cost_key_disp))
                if cost_mwh <= 0.0:
                    cost_mwh = _to_float(row.get(f"{cost_prefix}_USD_MWh"))
                if cost_mwh <= 0.0:
                    cost_mwh = _to_float(row.get(f"{cost_prefix}_IDR_MWh"))
                if display_ccy == "USD":
                    # 1 USD/MWh = 0.1 cent USD/kWh
                    cost_display = cost_mwh * 0.1
                else:
                    # 1 IDR/MWh = 0.001 IDR/kWh
                    cost_display = cost_mwh / 1000.0
                segments.append((cost_display, qty_mwh_day, tech_label))
            return segments, phase_dispatched, total_dispatched

        def estimated_phase_demand(
            region_id: int,
            *,
            phase_dispatch_mwh_day: float,
            total_dispatch_mwh_day: float,
        ) -> float:
            # The dashboard stores annual unmet demand by region; split that unmet volume
            # into phase demand using current phase dispatch shares for a practical proxy.
            region_rows = regional_rows_by_year.get(data_year, [])
            unfulfilled_gwh = 0.0
            for row in region_rows:
                region_code = int(_to_float(row.get("Region")))
                if _macro_region_for_code(region_code, dispatch_centroids) != region_id:
                    continue
                unfulfilled_gwh += max(0.0, _to_float(row.get("Unfulfilled demand (GWh)")))
            unfulfilled_mwh_day = (unfulfilled_gwh * 1000.0) / 365.0
            if total_dispatch_mwh_day > 1e-9:
                phase_share = max(0.0, min(1.0, phase_dispatch_mwh_day / total_dispatch_mwh_day))
            else:
                phase_share = {"base": 0.55, "cycle": 0.30, "peak": 0.15}.get(active_session, 1.0 / 3.0)
            return max(0.0, phase_dispatch_mwh_day + (unfulfilled_mwh_day * phase_share))

        source_region = int(rid)
        merit_segments, phase_dispatched_mwh_day, total_dispatched_mwh_day = collect_segments_for_region(
            source_region,
        )
        merit_note = " (full available stack: dispatched + non-dispatched supply)"
        if not merit_segments and source_region != 4:
            fallback_region = 4
            merit_segments, phase_dispatched_mwh_day, total_dispatched_mwh_day = collect_segments_for_region(
                fallback_region,
            )
            if merit_segments:
                source_region = fallback_region
                fallback_meta = _dispatch_region_meta().get(source_region, {"name": f"Region {source_region}"})
                merit_note = (
                    f" (full available stack, fallback to R{source_region} {fallback_meta['name']})"
                )
        if not merit_segments:
            self._draw_merit_placeholder("No merit-order data for selected region/year.")
            return
        merit_segments.sort(key=lambda item: item[0])
        phase_demand_mwh_day = estimated_phase_demand(
            source_region,
            phase_dispatch_mwh_day=phase_dispatched_mwh_day,
            total_dispatch_mwh_day=total_dispatched_mwh_day,
        )
        cumulative = 0.0
        x_end = 0.0
        max_cost = max(cost for cost, _, _ in merit_segments)
        min_cost = min(cost for cost, _, _ in merit_segments)
        visible_zero_bar = max((max_cost if max_cost > 0 else 1.0) * 0.015, 0.02)
        clearing_cost: float | None = None
        tech_seen: set[str] = set()
        tech_order: list[str] = []
        for cost, qty, tech_label in merit_segments:
            if tech_label not in tech_seen:
                tech_seen.add(tech_label)
                tech_order.append(tech_label)
            draw_height = cost if abs(cost) > 1e-9 else visible_zero_bar
            ax.bar(
                cumulative,
                draw_height,
                width=qty,
                align="edge",
                color=_MERIT_TECH_COLOR.get(tech_label, "#90A4AE"),
                alpha=0.88,
                edgecolor="#ECEFF1",
                linewidth=0.35,
                zorder=2,
            )
            cumulative += qty
            x_end = cumulative
            if clearing_cost is None and phase_demand_mwh_day <= cumulative + 1e-9:
                clearing_cost = cost

        demand_line = max(0.0, phase_demand_mwh_day)
        ax.axvline(
            demand_line,
            color="#D84315",
            linestyle="--",
            linewidth=1.2,
            alpha=0.9,
                zorder=3,
            )
        if clearing_cost is None and merit_segments:
            clearing_cost = merit_segments[-1][0]
        if clearing_cost is not None:
            ax.axhline(
                clearing_cost,
                color="#6A1B9A",
                linestyle=":",
                linewidth=1.0,
                alpha=0.85,
                zorder=3,
            )

        xlim_right = max(x_end, demand_line, 1.0) * 1.08
        ax.set_xlim(0.0, xlim_right)
        y_min = min((min_cost * 1.1) if min_cost < 0 else 0.0, -visible_zero_bar * 2.0)
        y_max = max(max_cost * 1.15, visible_zero_bar * 6.0)
        if y_max <= y_min + 1e-6:
            y_max = y_min + 1.0
        ax.set_ylim(y_min, y_max)
        ax.axhline(0.0, color="#607D8B", linewidth=0.8, alpha=0.55, zorder=1)
        region_used_meta = _dispatch_region_meta().get(source_region, {"name": f"Region {source_region}"})
        ax.set_title(
            f"{phase_name} dispatch | R{source_region} {region_used_meta['name']} | data year {data_year}{merit_note}",
            fontsize=9,
        )
        ax.set_xlabel("Cumulative supply (MWh/day)")
        if display_ccy == "USD":
            ax.set_ylabel("Cost (cent USD/kWh)")
        else:
            ax.set_ylabel("Cost (IDR/kWh)")
        ax.grid(alpha=0.20, axis="y")
        ax.tick_params(axis="both", labelsize=8)
        legend_handles: list[Any] = [
            Rectangle((0.0, 0.0), 1.0, 1.0, facecolor=_MERIT_TECH_COLOR.get(name, "#90A4AE"), edgecolor="#ECEFF1", linewidth=0.35, label=name)
            for name in tech_order
        ]
        legend_handles.append(
            Line2D(
                [0.0, 1.0],
                [0.0, 0.0],
                color="#D84315",
                linestyle="--",
                linewidth=1.2,
                label="Phase demand (MWh/day)",
            )
        )
        legend_handles.append(
            Line2D(
                [0.0, 1.0],
                [0.0, 0.0],
                color="#6A1B9A",
                linestyle=":",
                linewidth=1.0,
                label="Implied clearing cost",
            )
        )
        ax.legend(
            handles=legend_handles,
            loc="center left",
            bbox_to_anchor=(1.01, 0.5),
            fontsize=7,
            title="Legend",
            title_fontsize=8,
            frameon=True,
            borderaxespad=0.4,
        )
        self.merit_title_var.set(
            f"Merit Order (all technologies) - R{rid} {region_meta['name']} | Year {active_year} | "
            f"Session: {active_session.upper()} | data year {data_year}"
        )
        self._merit_legend_artist = None
        self.merit_fig.tight_layout(pad=0.9, rect=(0.0, 0.0, 0.82, 1.0))
        self.merit_canvas.draw_idle()

    def _draw_system_chart(self) -> None:
        if self.selected_model is None or self.baseline_model is None:
            return
        active_year = self._active_year()
        axes: list[Any] = [self.ax_sys_prod, self.ax_sys_em,
                           self.ax_sys_cap, self.ax_sys_trade]
        for ax in axes:
            ax.clear()
        sel = _system_indicator_series(
            self.selected_model, self.output_currency.get())
        base = _system_indicator_series(
            self.baseline_model, self.output_currency.get())
        y_full = np.asarray(sel["years"], dtype=float)
        yb_full = np.asarray(base["years"], dtype=float)
        mask = y_full <= float(active_year)
        mask_b = yb_full <= float(active_year)
        y = y_full[mask]
        yb = yb_full[mask_b]
        total_prod = np.asarray(sel["total_prod_gwh"], dtype=float)
        re_prod = np.asarray(sel["re_prod_gwh"], dtype=float)
        emissions = np.asarray(sel["emissions_mtco2"], dtype=float)
        base_emissions = np.asarray(base["emissions_mtco2"], dtype=float)
        cap_share = np.asarray(sel["re_cap_share"], dtype=float)
        base_cap_share = np.asarray(base["re_cap_share"], dtype=float)
        traded_value = np.asarray(sel["traded_value"], dtype=float)
        fund_inflow = np.asarray(sel["fund_inflow_m"], dtype=float)
        fund_spend = np.asarray(sel["fund_spend_m"], dtype=float)
        fund_balance = np.asarray(sel["fund_balance_m"], dtype=float)
        base_fund_balance = np.asarray(base["fund_balance_m"], dtype=float)
        base_re_prod = np.asarray(base["re_prod_gwh"], dtype=float)
        base_total_prod = np.asarray(base["total_prod_gwh"], dtype=float)
        overlay_total = self._overlay_series("total_prod_gwh", up_to_year=active_year)
        overlay_re = self._overlay_series("re_prod_gwh", up_to_year=active_year)
        overlay_em = self._overlay_series("emissions_mtco2", up_to_year=active_year)
        overlay_cap = self._overlay_series("re_cap_share", up_to_year=active_year)
        if overlay_total is not None:
            yb = np.asarray(overlay_total[0], dtype=float)
            base_total_prod = np.asarray(overlay_total[1], dtype=float)
            fund_map = {
                int(y): _to_float(v)
                for y, v in zip(base["years"], base["fund_balance_m"])
            }
            base_fund_balance = np.asarray([fund_map.get(int(y), 0.0) for y in yb], dtype=float)
        if overlay_re is not None:
            base_re_prod = np.asarray(overlay_re[1], dtype=float)
        if overlay_em is not None:
            base_emissions = np.asarray(overlay_em[1], dtype=float)
        if overlay_cap is not None:
            base_cap_share = np.asarray(overlay_cap[1], dtype=float)
        # Align baseline vectors after overlay injection.
        min_len = min(len(yb), len(base_total_prod), len(base_re_prod), len(base_emissions), len(base_cap_share), len(base_fund_balance))
        if min_len <= 0:
            return
        yb = yb[:min_len]
        base_total_prod = base_total_prod[:min_len]
        base_re_prod = base_re_prod[:min_len]
        base_emissions = base_emissions[:min_len]
        base_cap_share = base_cap_share[:min_len]
        base_fund_balance = base_fund_balance[:min_len]
        total_prod = total_prod[mask]
        re_prod = re_prod[mask]
        emissions = emissions[mask]
        cap_share = cap_share[mask]
        traded_value = traded_value[mask]
        fund_inflow = fund_inflow[mask]
        fund_spend = fund_spend[mask]
        fund_balance = fund_balance[mask]
        if overlay_total is None:
            base_total_prod = base_total_prod[mask_b]
            base_emissions = base_emissions[mask_b]
            base_cap_share = base_cap_share[mask_b]
            base_re_prod = base_re_prod[mask_b]
            base_fund_balance = base_fund_balance[mask_b]

        self.ax_sys_prod.fill_between(
            y, total_prod, color="#90CAF9", alpha=0.45, label="Total prod")
        self.ax_sys_prod.fill_between(
            y, re_prod, color="#66BB6A", alpha=0.55, label="RE prod")
        self.ax_sys_prod.plot(
            yb,
            base_total_prod,
            linestyle=(0, (6, 3)),
            color="#1E3A8A",
            linewidth=1.8,
            marker="s",
            markersize=2.3,
            markevery=max(1, len(yb) // 8),
            zorder=4,
            label=f"{_BAU_LEGEND_NAME} total",
        )
        self.ax_sys_prod.plot(
            yb,
            base_re_prod,
            linestyle=(0, (6, 3)),
            color="#2E7D32",
            linewidth=1.8,
            marker="s",
            markersize=2.3,
            markevery=max(1, len(yb) // 8),
            zorder=4,
            label=f"{_BAU_LEGEND_NAME} RE",
        )
        self.ax_sys_prod.set_title("Production (GWh)")
        self.ax_sys_prod.legend(fontsize=7, loc="upper left")

        self.ax_sys_em.fill_between(y, emissions, color="#FFAB91", alpha=0.45)
        self.ax_sys_em.plot(
            y,
            emissions,
            color="#D84315",
            linewidth=1.2,
            label="Scenario",
            zorder=2,
        )
        self.ax_sys_em.plot(
            yb,
            base_emissions,
            linestyle=(0, (6, 3)),
            color="#5D4037",
            linewidth=2.0,
            marker="s",
            markersize=2.2,
            markevery=max(1, len(yb) // 8),
            zorder=4,
            label=_BAU_LEGEND_NAME,
        )
        self.ax_sys_em.set_title("Operational Emissions (MtCO2)")
        self.ax_sys_em.legend(fontsize=7, loc="upper right")

        self.ax_sys_cap.fill_between(y, cap_share, color="#A5D6A7", alpha=0.45)
        self.ax_sys_cap.plot(y, cap_share, color="#2E7D32", linewidth=1.2)
        self.ax_sys_cap.plot(yb, base_cap_share, "--",
                             color="#607D8B", linewidth=1.0)
        self.ax_sys_cap.set_ylim(0, 1)
        self.ax_sys_cap.set_title("Installed Capacity RE Share")

        self.ax_sys_trade.fill_between(
            y, traded_value, color="#CE93D8", alpha=0.45)
        self.ax_sys_trade.plot(y, traded_value, color="#8E24AA", linewidth=1.2, label="Traded value")
        self.ax_sys_trade.plot(y, fund_inflow, color="#FF8F00", linewidth=1.0, alpha=0.85, label="Fund inflow")
        self.ax_sys_trade.plot(y, fund_spend, color="#E65100", linewidth=1.0, alpha=0.85, label="Fund spend")
        self.ax_sys_trade.plot(y, fund_balance, color="#1B5E20", linewidth=1.3, label="Fund balance")
        self.ax_sys_trade.plot(
            yb,
            base_fund_balance,
            "--",
            color="#546E7A",
            linewidth=1.0,
            label=f"{_BAU_LEGEND_NAME} fund bal.",
        )
        self.ax_sys_trade.set_title(
            f"Carbon Value & Transition Fund (million {self.output_currency.get()})")
        self.ax_sys_trade.legend(fontsize=7, loc="upper left")

        for ax in axes:
            ax.grid(alpha=0.2)
            ax.set_xlabel("Year")
            _set_year_ticks(ax, _FIXED_START_YEAR, _FIXED_FINAL_YEAR)
        self.fig_system.tight_layout()
        self.canvas_system.draw_idle()

    def _refresh_tipping_monitor(self) -> None:
        if self.selected_model is None:
            return
        active_year = self._active_year()
        selected_index = self._view_index_selected or {}
        rows = cast(
            list[dict[str, Any]],
            selected_index.get("national_sorted", self.selected_model.national_output_rows),
        )
        rows = [r for r in rows if int(_to_float(r.get("year"))) <= active_year]
        compact_by_year = cast(
            dict[int, dict[str, Any]],
            selected_index.get("compact_by_year", {}),
        )
        if not rows:
            return
        years = [int(_to_float(r.get("year"))) for r in rows]
        re_series = [_renewable_share(r) for r in rows]
        carbon_prices = [_to_float(r.get(
            "Carbon market price (USD/tCO2)", r.get("carbon_price_usd_tco2", 0.0))) for r in rows]
        price_slope = float(np.polyfit(np.arange(len(carbon_prices), dtype=float), np.asarray(
            carbon_prices), 1)[0]) if len(carbon_prices) > 1 else 0.0
        ac_signal, var_signal = _rolling_signal(re_series, window=5)
        rel_rows = cast(
            list[dict[str, Any]],
            selected_index.get("reliability_by_year", {}).get(active_year, []),
        )
        rel_pass = 0.0
        if rel_rows:
            rel_pass = sum(
                1.0 for r in rel_rows
                if int(_to_float(r.get("lolp_proxy_post_pass"))) == 1 and not str(r.get("reserve_margin_post_status", "")).startswith("below")
            ) / float(len(rel_rows))
        last_re = re_series[-1]
        score = 100.0 * min(1.0, max(0.0, 0.5 * last_re + 0.3 *
                            rel_pass + 0.2 * (1.0 if price_slope > 0 else 0.0)))
        self.score_var.set(f"{score:.1f}")
        self.score_bar["value"] = score
        self.price_signal_var.set(
            f"Carbon price direction: {'rising' if price_slope > 0 else 'flat or falling'}")
        self.eoi_signal_var.set(
            f"Early warning signal (autocorrelation and variance): AC={ac_signal:.2f}, VAR={var_signal:.4f}")
        self.invest_signal_var.set(
            f"Renewable generation momentum: renewable share={last_re*100:.1f}%")
        active_compact = compact_by_year.get(active_year, {})
        bsr_value = _to_float(active_compact.get("bsr_demand_to_supply"))
        if bsr_value <= 0.0:
            bsr_label = "n/a"
        else:
            bsr_label = f"{bsr_value:.2f}"
        saving_share = _to_float(active_compact.get("compliance_cost_saving_share"))
        saving_value = _to_float(active_compact.get("compliance_cost_saving_usd"))
        saving_currency = self.output_currency.get().strip().upper()
        saving_value_display = _to_float(active_compact.get("compliance_cost_saving_display", saving_value))
        self.bsr_signal_var.set(f"Demand-to-supply pressure ratio: {bsr_label}")
        self.compliance_saving_var.set(
            f"Compliance cost saving: {saving_share*100:.1f}% | {saving_value_display/1_000_000:.2f} M{saving_currency}"
        )

        tipping_year = _first_sustained_threshold_year(
            years, re_series, threshold=0.50, run_length=3)
        approaching = (ac_signal >= 0.35) and (var_signal >= 0.0004)
        self.rq1_var.set("Research question 1 (early opportunities): " +
                         ("Approaching tipping boundary." if approaching else "No strong early-warning signal yet.") +
                         f" Detrended AC={ac_signal:.2f}, VAR={var_signal:.4f}.")
        if tipping_year is None:
            self.rq2_var.set(
                "Research question 2 (evidence and timeline): No sustained tipping event detected yet (renewable share >=50% for 3 years).")
        else:
            self.rq2_var.set(
                f"Research question 2 (evidence and timeline): Tipping event detected from {tipping_year} (renewable share >=50% for 3 years).")
        if self.baseline_model is not None and self.baseline_model.national_output_rows:
            b_last = self.baseline_model.national_output_rows[-1]
            delta_re_pp = (last_re - _renewable_share(b_last)) * 100.0
            s_em = _to_float(
                rows[-1].get("Emissions from power plant operations (kg CO2e)")) / 1_000_000_000.0
            b_em = _to_float(b_last.get(
                "Emissions from power plant operations (kg CO2e)")) / 1_000_000_000.0
            self.rq3_var.set("Research question 3 (design drivers): " +
                             f"{self.case_name.get()} delivers d renewable share={delta_re_pp:+.1f} percentage points and d emissions={s_em-b_em:+.2f} GtCO2e vs baseline.")

        self.decision_trace.set(
            f"Year {active_year} | Scenario: {self.case_name.get()} | Carbon price: {carbon_prices[-1]:.2f} USD/tCO2 | "
            f"RE share: {last_re*100:.1f}% | Reliability pass ratio: {rel_pass*100:.1f}% | "
            f"Demand-to-supply ratio: {bsr_label}"
        )
        self._refresh_trade_tape(active_year)

    def _refresh_trade_tape(self, active_year: int) -> None:
        lb = self.trade_listbox
        pb = self.participant_listbox
        if lb is None or self.selected_model is None:
            return
        lb.delete(0, tk.END)
        if pb is not None:
            pb.delete(0, tk.END)
        active_session = self._active_session()
        selected_index = self._view_index_selected or {}
        trades = cast(
            list[dict[str, Any]],
            selected_index.get("trades_by_year_session", {}).get((int(active_year), active_session), []),
        )
        trades = sorted(
            trades,
            key=lambda r: (
                str(r.get("session", "")),
                -_to_float(r.get("quantity_tco2")),
            ),
        )
        if not trades:
            lb.insert(tk.END, f"{active_year} {active_session.upper()} | no successful trades")
            if pb is not None:
                pb.insert(tk.END, "No active plant in selected session.")
            return

        def _party_uid(tr: dict[str, Any], side: str) -> int:
            return int(_to_float(tr.get(f"{side}_uid")))

        def _party_name(tr: dict[str, Any], side: str) -> str:
            uid = _party_uid(tr, side)
            if uid <= 0:
                return "Government reserve/auction"
            raw_name = tr.get(f"{side}_machine") or tr.get(f"{side}_uid") or "?"
            return str(raw_name)

        # Annual reference for plausibility check (buy volume vs annual surrendered amount).
        annual_rows = cast(
            list[dict[str, Any]],
            selected_index.get("compliance_by_year", {}).get(int(active_year), []),
        )
        annual_surrendered_by_uid: dict[int, float] = {}
        for row in annual_rows:
            if str(row.get("row_type", "")).strip().lower() != "annual":
                continue
            uid = int(_to_float(row.get("plant_uid")))
            if uid <= 0:
                continue
            annual_surrendered_by_uid[uid] = annual_surrendered_by_uid.get(uid, 0.0) + _to_float(
                row.get("surrendered_tco2")
            )

        participant_flow: dict[int, dict[str, Any]] = {}
        for tr in trades:
            qty = _to_float(tr.get("quantity_tco2"))
            buyer_uid = _party_uid(tr, "buyer")
            seller_uid = _party_uid(tr, "seller")
            buyer_state = participant_flow.setdefault(
                buyer_uid,
                {
                    "name": _party_name(tr, "buyer"),
                    "bought": 0.0,
                    "sold": 0.0,
                },
            )
            seller_state = participant_flow.setdefault(
                seller_uid,
                {
                    "name": _party_name(tr, "seller"),
                    "bought": 0.0,
                    "sold": 0.0,
                },
            )
            buyer_state["bought"] = _to_float(buyer_state.get("bought")) + qty
            seller_state["sold"] = _to_float(seller_state.get("sold")) + qty

        if pb is not None:
            ranked = sorted(
                participant_flow.items(),
                key=lambda item: (
                    -max(_to_float(item[1].get("bought")), _to_float(item[1].get("sold"))),
                    _to_float(item[0]),
                ),
            )
            for uid, flow in ranked[:24]:
                name = _short_label(str(flow.get("name", "?")), max_len=34)
                bought = _to_float(flow.get("bought"))
                sold = _to_float(flow.get("sold"))
                net = bought - sold
                if uid > 0:
                    annual_ref = annual_surrendered_by_uid.get(uid, 0.0)
                    if annual_ref > 0.0:
                        ratio = bought / annual_ref
                        ratio_txt = f" | buy/annual={ratio:.2f}x"
                    else:
                        ratio_txt = ""
                    pb.insert(
                        tk.END,
                        f"[{uid:>4}] {name:<34} buy {bought:>10,.0f} | sell {sold:>10,.0f} | net {net:>10,.0f} tCO2{ratio_txt}",
                    )
                else:
                    pb.insert(
                        tk.END,
                        f"[ GOV] {name:<34} buy {bought:>10,.0f} | sell {sold:>10,.0f} | net {net:>10,.0f} tCO2",
                    )

        for tr in trades:
            session = str(tr.get("session", "annual")).upper()
            region = int(_to_float(tr.get("region_code")))
            buyer_uid = _party_uid(tr, "buyer")
            seller_uid = _party_uid(tr, "seller")
            buyer = f"{_short_label(_party_name(tr, 'buyer'), max_len=34)} [uid:{buyer_uid}]"
            seller = f"{_short_label(_party_name(tr, 'seller'), max_len=34)} [uid:{seller_uid}]"
            qty = _to_float(tr.get("quantity_tco2"))
            px = _to_float(tr.get("price_usd_tco2"))
            lb.insert(
                tk.END,
                f"{active_year} {session} R{region:02d} | {seller} -> {buyer} | {qty:,.0f} tCO2 @ {px:.2f} USD",
            )


def _series_mix(
    model: CarbonTippingABMModel,
    *,
    up_to_year: int | None = None,
) -> tuple[list[int], list[float], list[float]]:
    """Return renewable/fossil generation share series from national annual outputs."""
    rows = sorted(model.national_output_rows,
                  key=lambda r: int(_to_float(r.get("year"))))
    if up_to_year is not None:
        rows = [r for r in rows if int(_to_float(r.get("year"))) <= int(up_to_year)]
    years = [int(_to_float(r.get("year"))) for r in rows]
    re = [_renewable_share(r) for r in rows]
    fossil = [max(0.0, min(1.0, 1.0 - x)) for x in re]
    return years, re, fossil


def _carbon_series(
    model: CarbonTippingABMModel,
    output_currency: str,
    *,
    up_to_year: int | None = None,
) -> tuple[list[int], list[float], list[float]]:
    """Return annual carbon price and traded-volume series in selected output currency."""
    compact = sorted(model.compact_summary_rows,
                     key=lambda r: int(_to_float(r.get("year"))))
    if up_to_year is not None:
        compact = [r for r in compact if int(_to_float(r.get("year"))) <= int(up_to_year)]
    years = [int(_to_float(r.get("year"))) for r in compact]
    if str(output_currency).strip().upper() == "IDR":
        price = [_to_float(r.get("carbon_price_idr_tco2", r.get(
            "carbon_price_display_tco2", 0.0))) for r in compact]
    else:
        price = [_to_float(r.get("carbon_price_usd_tco2", r.get(
            "carbon_price_display_tco2", 0.0))) for r in compact]
    volume = [_to_float(r.get("carbon_traded_volume_tco2")) for r in compact]
    return years, price, volume


def _emission_intensity_series(
    model: CarbonTippingABMModel,
    *,
    up_to_year: int | None = None,
) -> tuple[list[int], list[float]]:
    """Return annual operational emissions-intensity series (tCO2 per MWh)."""
    compact = sorted(model.compact_summary_rows, key=lambda r: int(_to_float(r.get("year"))))
    if up_to_year is not None:
        compact = [r for r in compact if int(_to_float(r.get("year"))) <= int(up_to_year)]
    years = [int(_to_float(r.get("year"))) for r in compact]
    intensity = [
        _to_float(
            r.get(
                "ops_emission_intensity_tco2_mwh",
                _to_float(r.get("Operational emission intensity (tCO2/MWh)")),
            )
        )
        for r in compact
    ]
    return years, intensity


def _system_indicator_series(model: CarbonTippingABMModel, output_currency: str) -> dict[str, list[float]]:
    """Collect bottom-panel system indicators from national and compact yearly outputs."""
    rows = sorted(model.national_output_rows,
                  key=lambda r: int(_to_float(r.get("year"))))
    compact = sorted(model.compact_summary_rows,
                     key=lambda r: int(_to_float(r.get("year"))))
    compact_by_year = {int(_to_float(r.get("year"))): r for r in compact}
    years = [int(_to_float(r.get("year"))) for r in rows]

    re_prod: list[float] = []
    total_prod: list[float] = []
    emissions_mt: list[float] = []
    re_cap_share: list[float] = []
    traded_value: list[float] = []
    emission_intensity_tco2_mwh: list[float] = []
    fund_inflow_m: list[float] = []
    fund_spend_m: list[float] = []
    fund_balance_m: list[float] = []
    bsr_values: list[float] = []
    compliance_saving_share: list[float] = []
    compliance_saving_m: list[float] = []
    for r in rows:
        year = int(_to_float(r.get("year")))
        total = _to_float(r.get("Electricity production (GWh)"))
        re_gwh = _renewable_share(r) * total
        total_prod.append(total)
        re_prod.append(re_gwh)
        emissions_mt.append(_to_float(
            r.get("Emissions from power plant operations (kg CO2e)")) / 1_000_000_000.0)
        emission_intensity_tco2_mwh.append(
            _to_float(
                r.get(
                    "Operational emission intensity (tCO2/MWh)",
                    (_to_float(r.get("Emissions from power plant operations (kg CO2e)")) / max(total * 1_000_000.0, 1e-9))
                    if total > 0
                    else 0.0,
                )
            )
        )
        re_cap = (
            _to_float(r.get("Geo PP capacity (MW)"))
            + _to_float(r.get("Hydro PP capacity (MW)"))
            + _to_float(r.get("MHP capacity (MW)"))
            + _to_float(r.get("Wind PP capacity (MW)"))
            + _to_float(r.get("WTE PP capacity (MW)"))
            + _to_float(r.get("Biomass PP capacity (MW)"))
            + _to_float(r.get("Solar PP capacity (MW)"))
        )
        total_cap = (
            _to_float(r.get("Steam PP capacity (MW)"))
            + _to_float(r.get("CCGT capacity (MW)"))
            + _to_float(r.get("OCGT capacity (MW)"))
            + _to_float(r.get("PLTGU capacity (MW)"))
            + _to_float(r.get("PLTG capacity (MW)"))
            + _to_float(r.get("Oil PP capacity (MW)"))
            + re_cap
        )
        re_cap_share.append((re_cap / total_cap) if total_cap > 0 else 0.0)
        c = compact_by_year.get(year, {})
        vol = _to_float(c.get("carbon_traded_volume_tco2"))
        price = _to_float(c.get("carbon_price_idr_tco2")) if str(output_currency).strip(
        ).upper() == "IDR" else _to_float(c.get("carbon_price_usd_tco2"))
        traded_value.append((vol * price) / 1_000_000.0)
        fund_inflow_m.append(_to_float(c.get("transition_fund_inflow_display")) / 1_000_000.0)
        fund_spend_m.append(_to_float(c.get("transition_fund_spend_display")) / 1_000_000.0)
        fund_balance_m.append(_to_float(c.get("transition_fund_balance_display")) / 1_000_000.0)
        bsr_values.append(_to_float(c.get("bsr_demand_to_supply")))
        compliance_saving_share.append(_to_float(c.get("compliance_cost_saving_share")))
        compliance_saving_m.append(_to_float(c.get("compliance_cost_saving_display")) / 1_000_000.0)
    return {
        "years": [float(y) for y in years],
        "total_prod_gwh": total_prod,
        "re_prod_gwh": re_prod,
        "emissions_mtco2": emissions_mt,
        "emission_intensity_tco2_mwh": emission_intensity_tco2_mwh,
        "re_cap_share": re_cap_share,
        "traded_value": traded_value,
        "fund_inflow_m": fund_inflow_m,
        "fund_spend_m": fund_spend_m,
        "fund_balance_m": fund_balance_m,
        "bsr_demand_to_supply": bsr_values,
        "compliance_cost_saving_share": compliance_saving_share,
        "compliance_cost_saving_m": compliance_saving_m,
    }


def _write_rows_csv_stream(rows: Sequence[dict[str, Any]], path: Path) -> int:
    """Write list-of-dict rows without building a pandas DataFrame copy."""
    if not rows:
        return 0
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            key_text = str(key)
            if key_text not in seen:
                seen.add(key_text)
                fieldnames.append(key_text)
    if not fieldnames:
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return len(rows)


def _write_dashboard_mechanism_export(
    *,
    model: CarbonTippingABMModel,
    out_dir: Path,
) -> None:
    """Write a dashboard-safe mechanism export for single-run diagnostics.

    This intentionally avoids the raw machine-mapping and complete market-ledger
    dumps produced by ``model.export_csv``. Those files are useful for deep
    debugging, but on retirement-ablation runs they can leave Tk without enough
    graphics memory to render the dashboard after the model has solved.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    table_specs: tuple[tuple[str, Sequence[dict[str, Any]]], ...] = (
        ("cek-CompactSummary.csv", getattr(model, "compact_summary_rows", [])),
        ("cek-NationalResultsRaw.csv", getattr(model, "national_output_rows", [])),
        ("cek-RegionalResultsRaw.csv", getattr(model, "regional_output_rows", [])),
        ("cek-ReliabilityMatrix.csv", getattr(model, "reliability_rows", [])),
        ("cek-TransitionSignalChain.csv", getattr(model, "_transition_chain_rows", [])),
        ("cek-RetirementCases.csv", getattr(model, "_retirement_case_rows", [])),
        ("cek-EndogenousBuildTimeline.csv", getattr(model, "_endogenous_build_timeline_rows", [])),
        ("cek-DispatchConstraintStatus.csv", getattr(model, "_dispatch_constraint_rows", [])),
        ("cek-PlantProfitability.csv", getattr(model, "_plant_profitability_rows", [])),
        ("cek-InfeasibilityDebug.csv", getattr(model, "_infeasibility_rows", [])),
        ("cek-CarbonCreditLedger.csv", getattr(model, "_carbon_credit_rows", [])),
    )
    manifest_rows: list[dict[str, Any]] = []
    for filename, rows in table_specs:
        row_count = _write_rows_csv_stream(rows, out_dir / filename)
        manifest_rows.append(
            {
                "file": filename,
                "rows_written": row_count,
                "status": "written" if row_count else "empty_or_not_recorded",
            }
        )

    skipped_tables = [
        "cek-AllPowerPlant.csv",
        "cek-CarbonMarketLedger.csv",
        "cek-ComplianceStatus.csv",
        "cek-FreeAllocationAudit.csv",
        "cek-PPMachineMappingDebug.csv",
        "cek-AvailabilityCalibrationMachine.csv",
        "cek-MachineOutageSeedBase.csv",
        "cek-DispatchWithCarbon.csv",
    ]
    for filename in skipped_tables:
        manifest_rows.append(
            {
                "file": filename,
                "rows_written": 0,
                "status": "omitted_dashboard_memory_guard",
            }
        )

    _write_rows_csv_stream(manifest_rows, out_dir / "dashboard_mechanism_manifest.csv")
    try:
        run_config = model.build_run_config()
    except Exception as exc:  # noqa: BLE001
        run_config = {"run_config_error": str(exc)}
    (out_dir / "run-config.json").write_text(
        json.dumps(run_config, indent=2, default=str),
        encoding="utf-8",
    )
    (out_dir / "README_dashboard_safe_mechanism_export.txt").write_text(
        "\n".join(
            [
                "Dashboard-safe mechanism export",
                "",
                "This folder contains annual and mechanism-level tables useful for retirement-ablation diagnostics.",
                "Very large raw ledgers are intentionally omitted so the Tk/Matplotlib dashboard can render after long runs.",
                "For full raw machine/session ledgers, use the CLI model export path outside the live dashboard.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


def _write_dashboard_summary_csv(
    *,
    baseline_model: CarbonTippingABMModel,
    selected_model: CarbonTippingABMModel,
    output_currency: str,
    out_dir: Path,
) -> None:
    """Export dashboard graph values into a compact annual CSV package for reporting reuse."""
    out_dir.mkdir(parents=True, exist_ok=True)
    years, sel_re, sel_fossil = _series_mix(selected_model)
    years_b, base_re, base_fossil = _series_mix(baseline_model)
    years_cp, sel_price, sel_vol = _carbon_series(selected_model, output_currency)
    years_cp_b, base_price, base_vol = _carbon_series(baseline_model, output_currency)
    sel_sys = _system_indicator_series(selected_model, output_currency)
    base_sys = _system_indicator_series(baseline_model, output_currency)

    def to_year_map(years_list: Sequence[int], values: Sequence[float]) -> dict[int, float]:
        return {int(y): float(v) for y, v in zip(years_list, values)}

    base_re_map = to_year_map(years_b, base_re)
    base_fossil_map = to_year_map(years_b, base_fossil)
    sel_price_map = to_year_map(years_cp, sel_price)
    sel_vol_map = to_year_map(years_cp, sel_vol)
    base_price_map = to_year_map(years_cp_b, base_price)
    base_vol_map = to_year_map(years_cp_b, base_vol)
    sel_years = [int(y) for y in sel_sys["years"]]
    base_years = [int(y) for y in base_sys["years"]]
    sel_total_prod_map = to_year_map(sel_years, sel_sys["total_prod_gwh"])
    sel_re_prod_map = to_year_map(sel_years, sel_sys["re_prod_gwh"])
    sel_em_map = to_year_map(sel_years, sel_sys["emissions_mtco2"])
    sel_intensity_map = to_year_map(sel_years, sel_sys["emission_intensity_tco2_mwh"])
    sel_cap_map = to_year_map(sel_years, sel_sys["re_cap_share"])
    sel_trade_val_map = to_year_map(sel_years, sel_sys["traded_value"])
    sel_fund_inflow_map = to_year_map(sel_years, sel_sys["fund_inflow_m"])
    sel_fund_spend_map = to_year_map(sel_years, sel_sys["fund_spend_m"])
    sel_fund_balance_map = to_year_map(sel_years, sel_sys["fund_balance_m"])
    sel_bsr_map = to_year_map(sel_years, sel_sys["bsr_demand_to_supply"])
    sel_compliance_saving_share_map = to_year_map(sel_years, sel_sys["compliance_cost_saving_share"])
    sel_compliance_saving_m_map = to_year_map(sel_years, sel_sys["compliance_cost_saving_m"])
    base_total_prod_map = to_year_map(base_years, base_sys["total_prod_gwh"])
    base_re_prod_map = to_year_map(base_years, base_sys["re_prod_gwh"])
    base_em_map = to_year_map(base_years, base_sys["emissions_mtco2"])
    base_intensity_map = to_year_map(base_years, base_sys["emission_intensity_tco2_mwh"])
    base_cap_map = to_year_map(base_years, base_sys["re_cap_share"])
    base_trade_val_map = to_year_map(base_years, base_sys["traded_value"])
    base_fund_balance_map = to_year_map(base_years, base_sys["fund_balance_m"])
    base_bsr_map = to_year_map(base_years, base_sys["bsr_demand_to_supply"])
    base_compliance_saving_share_map = to_year_map(base_years, base_sys["compliance_cost_saving_share"])
    base_compliance_saving_m_map = to_year_map(base_years, base_sys["compliance_cost_saving_m"])

    yearly_path = out_dir / "dashboard_summary_yearly.csv"
    with yearly_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "year",
                "scenario_re_share",
                "scenario_fossil_share",
                "baseline_re_share",
                "baseline_fossil_share",
                "delta_re_share_pp",
                "scenario_carbon_price",
                "baseline_carbon_price",
                "scenario_carbon_volume_tco2",
                "baseline_carbon_volume_tco2",
                "scenario_total_production_gwh",
                "baseline_total_production_gwh",
                "scenario_re_production_gwh",
                "baseline_re_production_gwh",
                "scenario_emissions_mtco2",
                "baseline_emissions_mtco2",
                "delta_emissions_mtco2",
                "scenario_emission_intensity_tco2_mwh",
                "baseline_emission_intensity_tco2_mwh",
                "scenario_re_capacity_share",
                "baseline_re_capacity_share",
                f"scenario_traded_value_million_{output_currency.upper()}",
                f"baseline_traded_value_million_{output_currency.upper()}",
                f"scenario_transition_fund_inflow_million_{output_currency.upper()}",
                f"scenario_transition_fund_spend_million_{output_currency.upper()}",
                f"scenario_transition_fund_balance_million_{output_currency.upper()}",
                f"baseline_transition_fund_balance_million_{output_currency.upper()}",
                "scenario_bsr_demand_to_supply",
                "baseline_bsr_demand_to_supply",
                "scenario_compliance_cost_saving_share",
                "baseline_compliance_cost_saving_share",
                f"scenario_compliance_cost_saving_million_{output_currency.upper()}",
                f"baseline_compliance_cost_saving_million_{output_currency.upper()}",
            ]
        )
        for year, re_share, fossil_share in zip(years, sel_re, sel_fossil):
            base_re_val = base_re_map.get(year, 0.0)
            base_fossil_val = base_fossil_map.get(year, 0.0)
            writer.writerow(
                [
                    year,
                    re_share,
                    fossil_share,
                    base_re_val,
                    base_fossil_val,
                    (re_share - base_re_val) * 100.0,
                    sel_price_map.get(year, 0.0),
                    base_price_map.get(year, 0.0),
                    sel_vol_map.get(year, 0.0),
                    base_vol_map.get(year, 0.0),
                    sel_total_prod_map.get(year, 0.0),
                    base_total_prod_map.get(year, 0.0),
                    sel_re_prod_map.get(year, 0.0),
                    base_re_prod_map.get(year, 0.0),
                    sel_em_map.get(year, 0.0),
                    base_em_map.get(year, 0.0),
                    sel_em_map.get(year, 0.0) - base_em_map.get(year, 0.0),
                    sel_intensity_map.get(year, 0.0),
                    base_intensity_map.get(year, 0.0),
                    sel_cap_map.get(year, 0.0),
                    base_cap_map.get(year, 0.0),
                    sel_trade_val_map.get(year, 0.0),
                    base_trade_val_map.get(year, 0.0),
                    sel_fund_inflow_map.get(year, 0.0),
                    sel_fund_spend_map.get(year, 0.0),
                    sel_fund_balance_map.get(year, 0.0),
                    base_fund_balance_map.get(year, 0.0),
                    sel_bsr_map.get(year, 0.0),
                    base_bsr_map.get(year, 0.0),
                    sel_compliance_saving_share_map.get(year, 0.0),
                    base_compliance_saving_share_map.get(year, 0.0),
                    sel_compliance_saving_m_map.get(year, 0.0),
                    base_compliance_saving_m_map.get(year, 0.0),
                ]
            )

    final_year = years[-1] if years else _FIXED_FINAL_YEAR
    snapshot_path = out_dir / "dashboard_summary_snapshot.csv"
    with snapshot_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        writer.writerow(["final_year", final_year])
        writer.writerow(["scenario_re_share_final", sel_re[-1] if sel_re else 0.0])
        writer.writerow(["baseline_re_share_final", base_re_map.get(final_year, 0.0)])
        scenario_re_final = sel_re[-1] if sel_re else 0.0
        baseline_re_final = base_re_map.get(final_year, 0.0)
        writer.writerow(["delta_re_share_pp_final", (scenario_re_final - baseline_re_final) * 100.0])
        writer.writerow(["scenario_emissions_mtco2_final", sel_em_map.get(final_year, 0.0)])
        writer.writerow(["baseline_emissions_mtco2_final", base_em_map.get(final_year, 0.0)])
        writer.writerow(["scenario_emission_intensity_tco2_mwh_final", sel_intensity_map.get(final_year, 0.0)])
        writer.writerow(["baseline_emission_intensity_tco2_mwh_final", base_intensity_map.get(final_year, 0.0)])
        writer.writerow(["scenario_bsr_demand_to_supply_final", sel_bsr_map.get(final_year, 0.0)])
        writer.writerow(["baseline_bsr_demand_to_supply_final", base_bsr_map.get(final_year, 0.0)])
        writer.writerow(["scenario_compliance_cost_saving_share_final", sel_compliance_saving_share_map.get(final_year, 0.0)])
        writer.writerow(["baseline_compliance_cost_saving_share_final", base_compliance_saving_share_map.get(final_year, 0.0)])
        writer.writerow(
            ["delta_emissions_mtco2_final", sel_em_map.get(final_year, 0.0) - base_em_map.get(final_year, 0.0)]
        )
        writer.writerow([f"scenario_transition_fund_balance_million_{output_currency.upper()}_final", sel_fund_balance_map.get(final_year, 0.0)])
        writer.writerow([f"baseline_transition_fund_balance_million_{output_currency.upper()}_final", base_fund_balance_map.get(final_year, 0.0)])
        writer.writerow([f"scenario_compliance_cost_saving_million_{output_currency.upper()}_final", sel_compliance_saving_m_map.get(final_year, 0.0)])
        writer.writerow([f"baseline_compliance_cost_saving_million_{output_currency.upper()}_final", base_compliance_saving_m_map.get(final_year, 0.0)])


def _region_coords() -> dict[int, tuple[float, float]]:
    return {
        1: (99.0, 0.5), 2: (104.0, 1.0), 3: (106.5, -2.2), 4: (111.0, -7.0), 5: (109.5, 0.0),
        6: (114.0, -3.0), 7: (117.5, 0.4), 8: (124.0, 1.0), 9: (120.0, -4.2), 10: (136.0, -4.0),
        11: (128.0, -3.5), 12: (118.0, -8.5), 13: (131.0, -2.0), 14: (133.0, -1.2), 15: (135.5, -3.2),
        16: (102.0, -0.2), 17: (103.5, 0.2), 18: (105.0, -1.0), 19: (112.0, -1.5), 20: (116.0, -1.5),
        21: (119.0, -1.5), 22: (121.5, 0.2), 23: (123.0, -2.0), 24: (126.0, -2.5), 25: (129.0, -5.0), 26: (132.0, -4.5),
    }


def _macro_region_shapes() -> dict[int, dict[str, Any]]:
    """Fallback macro-region rectangles/colors used when official shape mapping is unavailable."""
    return {
        1: {"name": "Sumatera", "color": "#43A047", "poly": [(95.5, 4.8), (106.8, 4.8), (106.8, -6.2), (95.5, -6.2)]},
        2: {"name": "Riau Archipelago", "color": "#EC407A", "poly": [(103.0, 1.9), (105.6, 1.9), (105.6, -0.4), (103.0, -0.4)]},
        3: {"name": "Bangka Belitung", "color": "#FF7043", "poly": [(104.8, -0.8), (107.6, -0.8), (107.6, -3.2), (104.8, -3.2)]},
        4: {"name": "Java-Bali", "color": "#FDD835", "poly": [(105.0, -6.0), (116.0, -6.0), (116.0, -9.5), (105.0, -9.5)]},
        5: {"name": "West Kalimantan", "color": "#00897B", "poly": [(108.0, 2.0), (114.3, 2.0), (114.3, -2.5), (108.0, -2.5)]},
        6: {"name": "Central/South/East Kalimantan", "color": "#355C7D", "poly": [(113.4, 2.8), (120.8, 2.8), (120.8, -4.6), (113.4, -4.6)]},
        7: {"name": "North Sulawesi-Gorontalo", "color": "#4FC3F7", "poly": [(120.8, 1.9), (124.8, 1.9), (124.8, -1.1), (120.8, -1.1)]},
        8: {"name": "South/Central/West Sulawesi", "color": "#7E57C2", "poly": [(119.5, -1.4), (124.5, -1.4), (124.5, -6.4), (119.5, -6.4)]},
        9: {"name": "Southeast Sulawesi", "color": "#AB47BC", "poly": [(122.5, -2.8), (126.4, -2.8), (126.4, -6.6), (122.5, -6.6)]},
        10: {"name": "West Nusa Tenggara", "color": "#F57C00", "poly": [(115.8, -8.0), (119.4, -8.0), (119.4, -9.8), (115.8, -9.8)]},
        11: {"name": "East Nusa Tenggara", "color": "#F4511E", "poly": [(119.4, -8.6), (126.6, -8.6), (126.6, -10.6), (119.4, -10.6)]},
        12: {"name": "Maluku", "color": "#D81B60", "poly": [(126.4, -4.2), (133.6, -4.2), (133.6, -1.2), (126.4, -1.2)]},
        13: {"name": "North Maluku", "color": "#C2185B", "poly": [(126.0, 0.8), (130.8, 0.8), (130.8, -1.4), (126.0, -1.4)]},
        14: {"name": "Papua", "color": "#8E0000", "poly": [(133.5, -10.2), (142.0, -10.2), (142.0, -2.0), (133.5, -2.0)]},
        15: {"name": "Papua Barat", "color": "#E65100", "poly": [(129.8, -5.6), (136.6, -5.6), (136.6, -1.6), (129.8, -1.6)]},
    }


def main() -> None:
    """CLI entry point for launching the live dashboard window."""
    root = tk.Tk()
    LiveDashboard(root)
    root.mainloop()


if __name__ == "__main__":
    main()
