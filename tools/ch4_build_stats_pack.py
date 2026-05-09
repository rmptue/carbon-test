#!/usr/bin/env python3
"""
Build a no-rerun Chapter 4 statistical analysis pack from existing cumulative outputs.

This script is analysis-only. It reads existing CSV artifacts under `output/tipping-study`
and writes a timestamped pack under `output/chapter4/ch4_stats_pack_<timestamp>/`.
"""

from __future__ import annotations

import argparse
import json
import math
import warnings
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats


POLICY_ORDER = [
    "no_psam_weak_benchmark",
    "strong_benchmark_only",
    "psam_only",
    "strong_benchmark_psam",
]
ETS_OFF_NULL_POLICY = "no_psam_weak_benchmark"
POLICY_LABEL_FALLBACK = {
    "no_psam_weak_benchmark": "ETS-off null",
    "strong_benchmark_only": "Strong benchmark only",
    "psam_only": "PSAM only",
    "strong_benchmark_psam": "Strong benchmark + PSAM",
}

CONTINUOUS_METRICS = [
    "tipping_year",
    "switching_response_re_share_per_year",
    "mean_carbon_price_usd_tco2",
    "effective_compliance_burden_usd_mwh",
    "mean_bsr_demand_to_supply",
    "mean_compliance_cost_saving_share",
    "latest_renewable_share",
    "latest_emission_intensity_tco2_mwh",
]

BINARY_METRICS = [
    "eoi_trend_gate",
    "eoi_level_gate_calibrated",
    "early_warning_flag",
    "coal_eoi_trend_gate",
    "coal_eoi_level_gate_calibrated",
    "coal_resilience_loss_flag",
]

UNCERTAINTY_COLUMNS = [
    "demand_growth_level",
    "fuel_price_level",
    "renewable_return_level",
    "learning_level",
]

LEARNING_LEVEL_TO_MULTIPLIER = {
    "fast": 0.75,
    "central": 1.0,
    "slow": 1.25,
}

SENSITIVITY_OUTCOMES = [
    "tipping_year",
    "switching_response_re_share_per_year",
    "mean_carbon_price_usd_tco2",
    "effective_compliance_burden_usd_mwh",
    "mean_bsr_demand_to_supply",
]

METRIC_LABELS = {
    "tipping_year": "Tipping year",
    "switching_response_re_share_per_year": "Switching response (RE share/year)",
    "mean_carbon_price_usd_tco2": "Mean carbon price (USD/tCO2)",
    "effective_compliance_burden_usd_mwh": "Effective compliance burden (USD/MWh)",
    "mean_bsr_demand_to_supply": "Mean BSR (demand/supply)",
    "mean_compliance_cost_saving_share": "Compliance saving share",
    "latest_renewable_share": "Latest renewable share",
    "latest_emission_intensity_tco2_mwh": "Latest emission intensity (tCO2/MWh)",
    "eoi_trend_gate": "RE trend gate",
    "eoi_level_gate_calibrated": "RE level gate",
    "early_warning_flag": "Calibrated early warning",
    "coal_eoi_trend_gate": "Coal trend gate",
    "coal_eoi_level_gate_calibrated": "Coal level gate",
    "coal_resilience_loss_flag": "Coal resilience-loss gate",
}


@dataclass(frozen=True)
class PackPaths:
    pack_dir: Path
    figures_dir: Path
    tables_dir: Path
    manifest_dir: Path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build Chapter 4 statistical pack (no ABM rerun)."
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        default=Path("output/tipping-study"),
        help="Directory containing cumulative tipping-study CSV outputs.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("output/chapter4"),
        help="Directory where ch4_stats_pack_<timestamp> will be created.",
    )
    parser.add_argument(
        "--expected-runs",
        type=int,
        default=2400,
        help="Expected run count in run-level table.",
    )
    parser.add_argument(
        "--expected-blocks",
        type=int,
        default=600,
        help="Expected complete matched block count (sample_id, seed).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help="Significance threshold used for flags.",
    )
    parser.add_argument(
        "--bootstrap-resamples",
        type=int,
        default=10000,
        help="Bootstrap resamples for CI calculations.",
    )
    parser.add_argument(
        "--bootstrap-seed",
        type=int,
        default=20260406,
        help="Bootstrap RNG seed for reproducibility.",
    )
    parser.add_argument(
        "--timestamp",
        type=str,
        default=None,
        help="Optional timestamp token for deterministic output folder naming.",
    )
    return parser.parse_args()


def _read_csv(path: Path, label: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing {label}: {path}")
    return pd.read_csv(path)


def _require_columns(df: pd.DataFrame, required: list[str], label: str) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{label} missing required columns: {missing}")


def _to_numeric_series(df: pd.DataFrame, column: str, default: float = math.nan) -> pd.Series:
    if column not in df.columns:
        return pd.Series([default] * len(df), index=df.index, dtype=float)
    return pd.to_numeric(df[column], errors="coerce")


def _learning_level_analysis_series(df: pd.DataFrame) -> pd.Series:
    """Return the numeric learning uncertainty used in sensitivity tests."""
    if "learning_level" in df.columns:
        raw_level = df["learning_level"]
        numeric = pd.to_numeric(raw_level, errors="coerce")
        mapped = (
            raw_level.astype("string")
            .str.strip()
            .str.lower()
            .map(LEARNING_LEVEL_TO_MULTIPLIER)
        )
        numeric = numeric.fillna(mapped)
    else:
        numeric = pd.Series([math.nan] * len(df), index=df.index, dtype=float)

    if "learning_multiplier" in df.columns:
        numeric = numeric.fillna(pd.to_numeric(df["learning_multiplier"], errors="coerce"))

    if "learning_level_label" in df.columns:
        parsed_label = (
            df["learning_level_label"]
            .astype("string")
            .str.extract(r"\(([0-9.]+)x\)", expand=False)
        )
        numeric = numeric.fillna(pd.to_numeric(parsed_label, errors="coerce"))

    return numeric


def _policy_labels(policy_df: pd.DataFrame, run_df: pd.DataFrame) -> dict[str, str]:
    labels = dict(POLICY_LABEL_FALLBACK)
    if "policy_label" in policy_df.columns:
        for _, row in policy_df.iterrows():
            case = str(row.get("policy_case", "")).strip()
            plabel = str(row.get("policy_label", "")).strip()
            if case and plabel:
                labels[case] = plabel
    elif "policy_label" in run_df.columns:
        rows = run_df[["policy_case", "policy_label"]].dropna().drop_duplicates()
        for _, row in rows.iterrows():
            case = str(row["policy_case"]).strip()
            plabel = str(row["policy_label"]).strip()
            if case and plabel:
                labels[case] = plabel
    return labels


def _canonicalize_run_df(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    _require_columns(
        df,
        ["sample_id", "seed", "policy_case", "calibration_basis", "level_gate_basis"],
        "run-level table",
    )
    for metric in CONTINUOUS_METRICS:
        df[metric] = _to_numeric_series(df, metric)
    for metric in BINARY_METRICS:
        df[metric] = _to_numeric_series(df, metric, default=0.0).fillna(0.0).astype(int)
    for col in UNCERTAINTY_COLUMNS:
        if col == "learning_level":
            continue
        df[col] = _to_numeric_series(df, col)
    df["learning_level"] = _learning_level_analysis_series(df)
    df["sample_id"] = pd.to_numeric(df["sample_id"], errors="coerce").astype("Int64")
    df["seed"] = pd.to_numeric(df["seed"], errors="coerce").astype("Int64")
    df["policy_case"] = df["policy_case"].astype(str).str.strip()
    return df


def _validate_data_contract(
    run_df: pd.DataFrame,
    expected_runs: int,
    expected_blocks: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    policies_present = sorted(run_df["policy_case"].dropna().unique().tolist())
    required_policies = sorted(POLICY_ORDER)
    if policies_present != required_policies:
        raise ValueError(
            "Policy case mismatch. "
            f"Expected={required_policies}; found={policies_present}"
        )

    if len(run_df) != expected_runs:
        raise ValueError(f"Expected {expected_runs} rows, found {len(run_df)}.")

    dup_mask = run_df.duplicated(subset=["sample_id", "seed", "policy_case"], keep=False)
    if dup_mask.any():
        dup_n = int(dup_mask.sum())
        raise ValueError(f"Duplicate (sample_id, seed, policy_case) rows detected: {dup_n}")

    block_counts = (
        run_df.groupby(["sample_id", "seed"], dropna=False)["policy_case"]
        .nunique(dropna=True)
        .rename("n_policies")
        .reset_index()
    )
    complete_blocks = block_counts.loc[block_counts["n_policies"] == len(POLICY_ORDER), [
        "sample_id",
        "seed",
    ]]
    if len(complete_blocks) != expected_blocks:
        raise ValueError(
            f"Expected {expected_blocks} complete matched blocks, found {len(complete_blocks)}."
        )
    filtered = run_df.merge(complete_blocks, on=["sample_id", "seed"], how="inner")

    calibration_basis = sorted(filtered["calibration_basis"].dropna().astype(str).unique().tolist())
    level_gate_basis = sorted(filtered["level_gate_basis"].dropna().astype(str).unique().tolist())
    if calibration_basis != ["pre_max_ets_off_null_q95"]:
        raise ValueError(
            f"Unexpected calibration_basis values: {calibration_basis}. "
            "Expected ['pre_max_ets_off_null_q95']."
        )
    if level_gate_basis != ["pre_max_scenario"]:
        raise ValueError(
            f"Unexpected level_gate_basis values: {level_gate_basis}. "
            "Expected ['pre_max_scenario']."
        )

    per_policy_counts = (
        filtered["policy_case"].value_counts().reindex(POLICY_ORDER).fillna(0).astype(int).to_dict()
    )
    contract = {
        "n_runs": int(len(filtered)),
        "n_blocks_complete": int(len(complete_blocks)),
        "n_policies": int(len(policies_present)),
        "policies": policies_present,
        "counts_by_policy": per_policy_counts,
        "calibration_basis": calibration_basis,
        "level_gate_basis": level_gate_basis,
    }
    return filtered, contract


def _make_pack_dirs(output_root: Path, timestamp: str | None = None) -> PackPaths:
    stamp = timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")
    pack_dir = output_root / f"ch4_stats_pack_{stamp}"
    figures_dir = pack_dir / "figures"
    tables_dir = pack_dir / "tables"
    manifest_dir = pack_dir / "manifest"
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)
    return PackPaths(pack_dir=pack_dir, figures_dir=figures_dir, tables_dir=tables_dir, manifest_dir=manifest_dir)


def _pair_wide(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    wide = (
        df.pivot(index=["sample_id", "seed"], columns="policy_case", values=metric)
        .reindex(columns=POLICY_ORDER)
        .dropna()
    )
    return wide


def _holm_adjust(pvalues: list[float]) -> list[float]:
    m = len(pvalues)
    indexed = sorted(enumerate(pvalues), key=lambda x: x[1])
    adjusted_sorted: list[float] = [0.0] * m
    running = 0.0
    for rank, (idx, pval) in enumerate(indexed, start=1):
        adj = (m - rank + 1) * pval
        running = max(running, adj)
        adjusted_sorted[rank - 1] = min(1.0, running)
    adjusted = [0.0] * m
    for rank, (idx, _) in enumerate(indexed):
        adjusted[idx] = adjusted_sorted[rank]
    return adjusted


def _rank_biserial_from_diff(diff: pd.Series) -> float:
    nonzero = diff[diff != 0].astype(float)
    if nonzero.empty:
        return 0.0
    ranks = stats.rankdata(np.abs(nonzero.to_numpy()), method="average")
    signs = np.sign(nonzero.to_numpy())
    w_pos = float(np.sum(ranks[signs > 0]))
    w_neg = float(np.sum(ranks[signs < 0]))
    denom = w_pos + w_neg
    if denom <= 0:
        return 0.0
    return (w_pos - w_neg) / denom


def _bootstrap_ci(
    values: np.ndarray,
    statistic_fn: Callable[[np.ndarray], float],
    rng_seed: int,
    n_resamples: int,
    confidence_level: float = 0.95,
) -> tuple[float, float]:
    if values.size == 0:
        return (math.nan, math.nan)
    if np.allclose(values, values[0], equal_nan=False):
        val = float(values[0])
        return (val, val)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = stats.bootstrap(
                (values,),
                statistic=statistic_fn,
                confidence_level=confidence_level,
                n_resamples=n_resamples,
                method="BCa",
                random_state=rng_seed,
                vectorized=False,
            )
        low = float(res.confidence_interval.low)
        high = float(res.confidence_interval.high)
        if math.isfinite(low) and math.isfinite(high):
            return (low, high)
    except Exception:
        pass

    # Fallback for degenerate BCa cases.
    rng = np.random.default_rng(rng_seed)
    n = int(values.size)
    if n <= 1:
        val = float(values[0])
        return (val, val)
    boots = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        boots[i] = statistic_fn(values[idx])
    alpha = 1.0 - confidence_level
    low = float(np.quantile(boots, alpha / 2))
    high = float(np.quantile(boots, 1 - alpha / 2))
    return (low, high)


def _safe_friedman(wide: pd.DataFrame) -> tuple[float, float]:
    values = [wide[c].to_numpy(dtype=float) for c in POLICY_ORDER]
    if all(np.allclose(v, values[0]) for v in values[1:]):
        return (0.0, 1.0)
    stat, pval = stats.friedmanchisquare(*values)
    return (float(stat), float(pval))

def _continuous_descriptive(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for policy in POLICY_ORDER:
        chunk = df[df["policy_case"] == policy]
        for metric in CONTINUOUS_METRICS:
            s = chunk[metric].dropna().astype(float)
            if s.empty:
                rows.append(
                    {
                        "policy_case": policy,
                        "metric": metric,
                        "n": 0,
                        "mean": math.nan,
                        "median": math.nan,
                        "std": math.nan,
                        "iqr": math.nan,
                        "p10": math.nan,
                        "p90": math.nan,
                        "min": math.nan,
                        "max": math.nan,
                    }
                )
                continue
            rows.append(
                {
                    "policy_case": policy,
                    "metric": metric,
                    "n": int(s.size),
                    "mean": float(s.mean()),
                    "median": float(s.median()),
                    "std": float(s.std(ddof=1)) if s.size > 1 else 0.0,
                    "iqr": float(s.quantile(0.75) - s.quantile(0.25)),
                    "p10": float(s.quantile(0.10)),
                    "p90": float(s.quantile(0.90)),
                    "min": float(s.min()),
                    "max": float(s.max()),
                }
            )
    return pd.DataFrame(rows)


def _continuous_paired_tests(
    df: pd.DataFrame, alpha: float, bootstrap_seed: int, n_resamples: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    inferential_rows: list[dict[str, Any]] = []
    effect_rows: list[dict[str, Any]] = []

    for metric in CONTINUOUS_METRICS:
        wide = _pair_wide(df, metric)
        if wide.empty:
            continue
        friedman_stat, friedman_p = _safe_friedman(wide)

        pair_rows: list[dict[str, Any]] = []
        raw_ps: list[float] = []
        for policy in POLICY_ORDER:
            if policy == ETS_OFF_NULL_POLICY:
                continue
            diff = (wide[policy] - wide[ETS_OFF_NULL_POLICY]).dropna().astype(float)
            if diff.empty:
                continue
            nonzero = diff[diff != 0]
            if nonzero.empty:
                w_stat = 0.0
                w_p = 1.0
            else:
                w = stats.wilcoxon(
                    diff,
                    zero_method="wilcox",
                    alternative="two-sided",
                    mode="auto",
                )
                w_stat = float(w.statistic)
                w_p = float(w.pvalue)
            raw_ps.append(w_p)
            pair_rows.append(
                {
                    "metric": metric,
                    "n_blocks": int(len(diff)),
                    "friedman_stat": friedman_stat,
                    "friedman_p": friedman_p,
                    "comparison_policy": policy,
                    "wilcoxon_stat": w_stat,
                    "wilcoxon_p_raw": w_p,
                }
            )

            ci_low, ci_high = _bootstrap_ci(
                diff.to_numpy(dtype=float),
                statistic_fn=lambda x: float(np.median(x)),
                rng_seed=bootstrap_seed,
                n_resamples=n_resamples,
            )
            effect_rows.append(
                {
                    "metric": metric,
                    "comparison_policy": policy,
                    "n_blocks": int(len(diff)),
                    "mean_delta_vs_ets_off_null": float(diff.mean()),
                    "median_delta_vs_ets_off_null": float(diff.median()),
                    "delta_sd": float(diff.std(ddof=1)) if len(diff) > 1 else 0.0,
                    "rank_biserial": float(_rank_biserial_from_diff(diff)),
                    "median_delta_ci_low": ci_low,
                    "median_delta_ci_high": ci_high,
                }
            )

        if pair_rows:
            holm = _holm_adjust(raw_ps)
            for row, p_adj in zip(pair_rows, holm):
                row["wilcoxon_p_holm"] = p_adj
                row["significant_alpha"] = int(p_adj < alpha)
                inferential_rows.append(row)

    return pd.DataFrame(inferential_rows), pd.DataFrame(effect_rows)


def _cochran_q(wide_binary: pd.DataFrame) -> tuple[float, float]:
    x = wide_binary.to_numpy(dtype=float)
    n, k = x.shape
    if n == 0 or k < 3:
        return (math.nan, math.nan)
    col_sums = x.sum(axis=0)
    row_sums = x.sum(axis=1)
    total = col_sums.sum()
    numerator = (k - 1.0) * (k * np.sum(col_sums**2) - total**2)
    denominator = k * total - np.sum(row_sums**2)
    if denominator <= 0:
        return (0.0, 1.0)
    q = float(numerator / denominator)
    p = float(stats.chi2.sf(q, df=k - 1))
    return (q, p)


def _mcnemar_exact_p(n01: int, n10: int) -> float:
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    return float(stats.binomtest(k, n=n, p=0.5, alternative="two-sided").pvalue)


def _binary_tests(
    df: pd.DataFrame,
    alpha: float,
    bootstrap_seed: int,
    n_resamples: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    test_rows: list[dict[str, Any]] = []
    rate_rows: list[dict[str, Any]] = []

    for metric in BINARY_METRICS:
        wide = _pair_wide(df, metric).astype(int)
        if wide.empty:
            continue

        q_stat, q_p = _cochran_q(wide)
        test_rows.append(
            {
                "metric": metric,
                "test_type": "cochran_q",
                "comparison_policy": "ALL",
                "n_blocks": int(len(wide)),
                "statistic": q_stat,
                "p_raw": q_p,
                "p_holm": q_p,
                "risk_diff_vs_ets_off_null": math.nan,
                "risk_diff_ci_low": math.nan,
                "risk_diff_ci_high": math.nan,
                "n01_policy1_null0": math.nan,
                "n10_policy0_null1": math.nan,
                "significant_alpha": int(bool(q_p < alpha)) if not math.isnan(q_p) else 0,
            }
        )

        pair_rows: list[dict[str, Any]] = []
        raw_ps: list[float] = []
        for policy in POLICY_ORDER:
            series = wide[policy].astype(int)
            n = int(len(series))
            k = int(series.sum())
            p_hat = k / n if n > 0 else math.nan
            ci_low, ci_high = _wilson_ci(k, n)
            rate_rows.append(
                {
                    "metric": metric,
                    "policy_case": policy,
                    "n": n,
                    "rate": p_hat,
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                }
            )

            if policy == ETS_OFF_NULL_POLICY:
                continue
            null_series = wide[ETS_OFF_NULL_POLICY].astype(int)
            n01 = int(((null_series == 0) & (series == 1)).sum())
            n10 = int(((null_series == 1) & (series == 0)).sum())
            p_mcnemar = _mcnemar_exact_p(n01=n01, n10=n10)
            raw_ps.append(p_mcnemar)

            delta = (series - null_series).astype(float).to_numpy()
            ci_d_low, ci_d_high = _bootstrap_ci(
                delta,
                statistic_fn=lambda x: float(np.mean(x)),
                rng_seed=bootstrap_seed,
                n_resamples=n_resamples,
            )
            risk_diff = float(np.mean(delta))
            chi2_cc = (
                ((abs(n01 - n10) - 1) ** 2 / (n01 + n10))
                if (n01 + n10) > 0
                else 0.0
            )

            pair_rows.append(
                {
                    "metric": metric,
                    "test_type": "mcnemar_exact",
                    "comparison_policy": policy,
                    "n_blocks": int(len(series)),
                    "statistic": float(chi2_cc),
                    "p_raw": p_mcnemar,
                    "risk_diff_vs_ets_off_null": risk_diff,
                    "risk_diff_ci_low": ci_d_low,
                    "risk_diff_ci_high": ci_d_high,
                    "n01_policy1_null0": n01,
                    "n10_policy0_null1": n10,
                }
            )

        if pair_rows:
            holm = _holm_adjust(raw_ps)
            for row, p_adj in zip(pair_rows, holm):
                row["p_holm"] = p_adj
                row["significant_alpha"] = int(p_adj < alpha)
                test_rows.append(row)

    return pd.DataFrame(test_rows), pd.DataFrame(rate_rows)


def _wilson_ci(k: int, n: int, confidence_level: float = 0.95) -> tuple[float, float]:
    if n <= 0:
        return (math.nan, math.nan)
    z = float(stats.norm.ppf(1 - (1 - confidence_level) / 2))
    p = k / n
    denom = 1.0 + (z**2 / n)
    center = (p + z**2 / (2 * n)) / denom
    radius = z * math.sqrt((p * (1 - p) / n) + (z**2 / (4 * n**2))) / denom
    return (max(0.0, center - radius), min(1.0, center + radius))


def _delta_summary(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary_rows: list[dict[str, Any]] = []
    delta_frames: list[pd.DataFrame] = []

    for metric in CONTINUOUS_METRICS:
        wide = _pair_wide(df, metric)
        if wide.empty:
            continue
        base = wide[ETS_OFF_NULL_POLICY].astype(float)
        for policy in POLICY_ORDER:
            if policy == ETS_OFF_NULL_POLICY:
                continue
            delta = (wide[policy].astype(float) - base).rename("delta")
            ddf = delta.reset_index()
            ddf["metric"] = metric
            ddf["comparison_policy"] = policy
            delta_frames.append(ddf)

            s = delta.dropna()
            summary_rows.append(
                {
                    "metric": metric,
                    "comparison_policy": policy,
                    "n_blocks": int(len(s)),
                    "mean_delta": float(s.mean()),
                    "median_delta": float(s.median()),
                    "std_delta": float(s.std(ddof=1)) if len(s) > 1 else 0.0,
                    "iqr_delta": float(s.quantile(0.75) - s.quantile(0.25)),
                    "p10_delta": float(s.quantile(0.10)),
                    "p90_delta": float(s.quantile(0.90)),
                    "min_delta": float(s.min()),
                    "max_delta": float(s.max()),
                }
            )

    delta_detail = pd.concat(delta_frames, ignore_index=True) if delta_frames else pd.DataFrame()
    return pd.DataFrame(summary_rows), delta_detail


def _uncertainty_sensitivity(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for policy in POLICY_ORDER:
        chunk = df[df["policy_case"] == policy]
        for outcome in SENSITIVITY_OUTCOMES:
            y = chunk[outcome]
            for uncertainty in UNCERTAINTY_COLUMNS:
                x = chunk[uncertainty]
                valid = (~x.isna()) & (~y.isna())
                n = int(valid.sum())
                if n < 3:
                    rho = math.nan
                    pval = math.nan
                else:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        sp = stats.spearmanr(x[valid], y[valid], nan_policy="omit")
                    rho = float(sp.statistic) if hasattr(sp, "statistic") else float(sp[0])
                    pval = float(sp.pvalue) if hasattr(sp, "pvalue") else float(sp[1])
                rows.append(
                    {
                        "policy_case": policy,
                        "outcome": outcome,
                        "uncertainty": uncertainty,
                        "n": n,
                        "spearman_rho": rho,
                        "p_value": pval,
                    }
                )
    return pd.DataFrame(rows)

def _plot_policy_distributions(df: pd.DataFrame, labels: dict[str, str], out_path: Path) -> None:
    plot_metrics = ["tipping_year", "switching_response_re_share_per_year"]
    plot_df = df[["policy_case"] + plot_metrics].copy()
    plot_df["policy_label"] = plot_df["policy_case"].map(labels)
    long_df = plot_df.melt(id_vars=["policy_case", "policy_label"], var_name="metric", value_name="value")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    for ax, metric in zip(axes, plot_metrics):
        sub = long_df[long_df["metric"] == metric].copy()
        sns.violinplot(
            data=sub,
            x="policy_label",
            y="value",
            order=[labels[p] for p in POLICY_ORDER],
            inner=None,
            color="#d7e7f5",
            ax=ax,
        )
        sns.boxplot(
            data=sub,
            x="policy_label",
            y="value",
            order=[labels[p] for p in POLICY_ORDER],
            width=0.25,
            showfliers=False,
            boxprops={"facecolor": "white", "edgecolor": "#333"},
            medianprops={"color": "#111", "linewidth": 1.6},
            whiskerprops={"color": "#333"},
            capprops={"color": "#333"},
            ax=ax,
        )
        ax.set_title(METRIC_LABELS.get(metric, metric))
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=12)
        ax.grid(alpha=0.25, linestyle="--", axis="y")
    fig.suptitle("Policy Distributions (2,400 runs; matched blocks)", fontsize=13)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def _plot_paired_delta_beeswarm(
    delta_detail: pd.DataFrame, labels: dict[str, str], out_path: Path
) -> None:
    focus = delta_detail[
        delta_detail["metric"].isin(["tipping_year", "switching_response_re_share_per_year"])
    ].copy()
    if focus.empty:
        return
    focus["comparison_label"] = focus["comparison_policy"].map(labels)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    for ax, metric in zip(axes, ["tipping_year", "switching_response_re_share_per_year"]):
        sub = focus[focus["metric"] == metric]
        sns.stripplot(
            data=sub,
            x="comparison_label",
            y="delta",
            order=[labels[p] for p in POLICY_ORDER if p != ETS_OFF_NULL_POLICY],
            jitter=0.22,
            size=2.2,
            alpha=0.45,
            color="#33658a",
            ax=ax,
        )
        sns.boxplot(
            data=sub,
            x="comparison_label",
            y="delta",
            order=[labels[p] for p in POLICY_ORDER if p != ETS_OFF_NULL_POLICY],
            width=0.3,
            showfliers=False,
            boxprops={"facecolor": "white", "edgecolor": "#222"},
            medianprops={"color": "#111", "linewidth": 1.7},
            whiskerprops={"color": "#333"},
            capprops={"color": "#333"},
            ax=ax,
        )
        ax.axhline(0.0, color="#555", linewidth=1.0, linestyle="--")
        ax.set_title(f"Delta vs ETS-off null: {METRIC_LABELS.get(metric, metric)}")
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=12)
        ax.grid(alpha=0.25, linestyle="--", axis="y")
    fig.suptitle("Paired Block Deltas vs ETS-off null (sample_id, seed matched)", fontsize=13)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def _plot_effect_forest(effect_df: pd.DataFrame, labels: dict[str, str], out_path: Path) -> None:
    if effect_df.empty:
        return
    focus_metrics = [
        "tipping_year",
        "switching_response_re_share_per_year",
        "mean_carbon_price_usd_tco2",
        "effective_compliance_burden_usd_mwh",
        "mean_bsr_demand_to_supply",
        "mean_compliance_cost_saving_share",
    ]
    sub = effect_df[effect_df["metric"].isin(focus_metrics)].copy()
    if sub.empty:
        return
    sub["label"] = sub.apply(
        lambda r: f"{labels.get(str(r['comparison_policy']), str(r['comparison_policy']))} | "
        f"{METRIC_LABELS.get(str(r['metric']), str(r['metric']))}",
        axis=1,
    )
    sub = sub.sort_values(["metric", "comparison_policy"], ascending=[True, True]).reset_index(drop=True)
    y = np.arange(len(sub))
    x = sub["median_delta_vs_ets_off_null"].to_numpy(dtype=float)
    xerr_low = x - sub["median_delta_ci_low"].to_numpy(dtype=float)
    xerr_high = sub["median_delta_ci_high"].to_numpy(dtype=float) - x

    fig, ax = plt.subplots(figsize=(12, max(5, len(sub) * 0.33)))
    ax.errorbar(
        x,
        y,
        xerr=[xerr_low, xerr_high],
        fmt="o",
        color="#1f5f8b",
        ecolor="#1f5f8b",
        elinewidth=1.2,
        capsize=3,
    )
    ax.axvline(0.0, color="#555", linestyle="--", linewidth=1.0)
    ax.set_yticks(y)
    ax.set_yticklabels(sub["label"])
    ax.set_xlabel("Median paired delta vs ETS-off null (95% BCa CI)")
    ax.set_title("Effect-Size Forest (Effect-size + CI first)")
    ax.grid(alpha=0.25, linestyle="--", axis="x")

    xmax = float(np.nanmax(sub["median_delta_ci_high"].to_numpy(dtype=float)))
    xmin = float(np.nanmin(sub["median_delta_ci_low"].to_numpy(dtype=float)))
    xspan = xmax - xmin if xmax > xmin else 1.0
    text_x = xmax + 0.03 * xspan
    for yi, rbc in zip(y, sub["rank_biserial"].to_numpy(dtype=float)):
        ax.text(
            text_x,
            yi,
            f"r_rb={rbc:.3f}",
            va="center",
            ha="left",
            fontsize=8.8,
            color="#333",
        )
    ax.set_xlim(xmin - 0.06 * xspan, xmax + 0.22 * xspan)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _plot_binary_rates(rate_df: pd.DataFrame, labels: dict[str, str], out_path: Path) -> None:
    focus_metrics = [
        "eoi_trend_gate",
        "eoi_level_gate_calibrated",
        "early_warning_flag",
        "coal_resilience_loss_flag",
    ]
    sub = rate_df[rate_df["metric"].isin(focus_metrics)].copy()
    if sub.empty:
        return
    sub["xerr_low"] = sub["rate"] - sub["ci_low"]
    sub["xerr_high"] = sub["ci_high"] - sub["rate"]

    fig, ax = plt.subplots(figsize=(13, 6))
    width = 0.18
    x = np.arange(len(focus_metrics))
    for idx, policy in enumerate(POLICY_ORDER):
        psub = sub[sub["policy_case"] == policy]
        ys = [float(psub.loc[psub["metric"] == m, "rate"].iloc[0]) for m in focus_metrics]
        yerr_low = [float(psub.loc[psub["metric"] == m, "xerr_low"].iloc[0]) for m in focus_metrics]
        yerr_high = [float(psub.loc[psub["metric"] == m, "xerr_high"].iloc[0]) for m in focus_metrics]
        yerr_low = [max(0.0, 0.0 if not math.isfinite(v) else v) for v in yerr_low]
        yerr_high = [max(0.0, 0.0 if not math.isfinite(v) else v) for v in yerr_high]
        ax.bar(
            x + (idx - 1.5) * width,
            ys,
            width=width,
            label=labels.get(policy, policy),
            yerr=np.array([yerr_low, yerr_high]),
            capsize=2.5,
            alpha=0.9,
        )
    ax.set_xticks(x)
    ax.set_xticklabels([METRIC_LABELS[m] for m in focus_metrics], rotation=10)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Rate (95% Wilson CI)")
    ax.set_title("Binary Gate Rates by Policy")
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def _plot_uncertainty_heatmap(
    sensitivity_df: pd.DataFrame, labels: dict[str, str], out_path: Path
) -> None:
    focus = sensitivity_df[sensitivity_df["outcome"] == "tipping_year"].copy()
    if focus.empty:
        return
    heat = (
        focus.pivot(index="policy_case", columns="uncertainty", values="spearman_rho")
        .reindex(index=POLICY_ORDER, columns=UNCERTAINTY_COLUMNS)
    )
    heat.index = [labels.get(i, i) for i in heat.index]
    heat.columns = [c.replace("_", " ").title() for c in heat.columns]

    fig, ax = plt.subplots(figsize=(10, 4.8))
    sns.heatmap(
        heat,
        cmap="coolwarm",
        center=0.0,
        annot=True,
        fmt=".2f",
        linewidths=0.5,
        cbar_kws={"label": "Spearman rho"},
        ax=ax,
    )
    ax.set_title("Uncertainty Sensitivity Heatmap (Outcome: Tipping year)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def _plot_uncertainty_response_lines(df: pd.DataFrame, labels: dict[str, str], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), constrained_layout=True)
    axes_flat = axes.ravel()
    styles = ["-", "--", "-.", ":"]
    markers = ["o", "s", "^", "D"]

    for ax, uncertainty in zip(axes_flat, UNCERTAINTY_COLUMNS):
        g = (
            df.groupby(["policy_case", uncertainty], as_index=False)["tipping_year"]
            .median()
            .sort_values([uncertainty, "policy_case"])
        )
        for idx, policy in enumerate(POLICY_ORDER):
            sub = g[g["policy_case"] == policy]
            ax.plot(
                sub[uncertainty],
                sub["tipping_year"],
                label=labels.get(policy, policy),
                linestyle=styles[idx % len(styles)],
                marker=markers[idx % len(markers)],
                linewidth=1.8,
                markersize=4.8,
            )
        ax.set_title(f"Median tipping year vs {uncertainty.replace('_', ' ')}")
        ax.set_xlabel(uncertainty)
        ax.set_ylabel("Median tipping year")
        ax.grid(alpha=0.25, linestyle="--")
    axes_flat[0].legend(loc="best", fontsize=8.8)
    fig.suptitle("Uncertainty Response Lines (Policy-stratified)", fontsize=13)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)

def _write_summary_markdown(
    out_path: Path,
    contract: dict[str, Any],
    labels: dict[str, str],
    desc_df: pd.DataFrame,
    effect_df: pd.DataFrame,
    binary_tests_df: pd.DataFrame,
) -> None:
    t_desc = desc_df[desc_df["metric"] == "tipping_year"].copy()
    tip_lines = []
    for policy in POLICY_ORDER:
        row = t_desc[t_desc["policy_case"] == policy]
        if row.empty:
            continue
        r = row.iloc[0]
        tip_lines.append(
            f"- `{labels.get(policy, policy)}`: median `{r['median']:.2f}`, "
            f"mean `{r['mean']:.2f}`, p10-p90 `{r['p10']:.2f}`-`{r['p90']:.2f}`."
        )

    sw_effect = effect_df[effect_df["metric"] == "switching_response_re_share_per_year"].copy()
    sw_lines = []
    for _, r in sw_effect.sort_values("comparison_policy").iterrows():
        policy = str(r["comparison_policy"])
        sw_lines.append(
            f"- `{labels.get(policy, policy)}` vs ETS-off null: median delta "
            f"`{r['median_delta_vs_ets_off_null']:.5f}` "
            f"(95% BCa CI `{r['median_delta_ci_low']:.5f}` to `{r['median_delta_ci_high']:.5f}`), "
            f"rank-biserial `{r['rank_biserial']:.3f}`."
        )

    ew_rows = binary_tests_df[
        (binary_tests_df["metric"] == "early_warning_flag")
        & (binary_tests_df["test_type"] == "mcnemar_exact")
    ].copy()
    ew_lines = []
    for _, r in ew_rows.sort_values("comparison_policy").iterrows():
        policy = str(r["comparison_policy"])
        ew_lines.append(
            f"- `{labels.get(policy, policy)}` vs ETS-off null: risk difference "
            f"`{r['risk_diff_vs_ets_off_null']:.4f}` "
            f"(95% CI `{r['risk_diff_ci_low']:.4f}` to `{r['risk_diff_ci_high']:.4f}`), "
            f"Holm-adjusted p `{r['p_holm']:.4g}`."
        )

    text = [
        "# Chapter 4 Stats Summary (No Rerun)",
        "",
        "## Data Contract",
        f"- Runs analyzed: `{contract['n_runs']}`.",
        f"- Complete matched blocks (`sample_id`,`seed`): `{contract['n_blocks_complete']}`.",
        f"- Policy cases: `{', '.join(contract['policies'])}`.",
        f"- Calibration basis: `{', '.join(contract['calibration_basis'])}`.",
        f"- Level-gate basis: `{', '.join(contract['level_gate_basis'])}`.",
        "",
        "## Tipping-Year Distribution Snapshot",
        *tip_lines,
        "",
        "## Effect-size-first Snapshot (Switching Response)",
        *(sw_lines if sw_lines else ["- No switching-response effect rows available."]),
        "",
        "## Binary Outcome Snapshot (Calibrated Early Warning)",
        *(ew_lines if ew_lines else ["- No binary test rows available for early warning."]),
        "",
        "## Methods",
        "- Continuous outcomes: Friedman omnibus + paired Wilcoxon vs ETS-off null (Holm-adjusted).",
        "- Effect sizes: paired rank-biserial + BCa bootstrap CI for median deltas.",
        "- Binary outcomes: Cochran's Q + pairwise exact McNemar vs ETS-off null (Holm-adjusted), with risk-difference CIs.",
        "- Uncertainty sensitivity: Spearman rho by policy.",
    ]
    out_path.write_text("\n".join(text) + "\n", encoding="utf-8")


def _to_contract_table(contract: dict[str, Any]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = [
        {"item": "n_runs", "value": contract["n_runs"]},
        {"item": "n_blocks_complete", "value": contract["n_blocks_complete"]},
        {"item": "n_policies", "value": contract["n_policies"]},
        {"item": "policies", "value": "|".join(contract["policies"])},
        {"item": "calibration_basis", "value": "|".join(contract["calibration_basis"])},
        {"item": "level_gate_basis", "value": "|".join(contract["level_gate_basis"])},
    ]
    for policy, count in contract["counts_by_policy"].items():
        rows.append({"item": f"count_policy::{policy}", "value": int(count)})
    return pd.DataFrame(rows)


def _save_manifest(
    pack: PackPaths,
    source_root: Path,
    args: argparse.Namespace,
    contract: dict[str, Any],
    figure_files: list[str],
    table_files: list[str],
) -> None:
    manifest = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "source_root": str(source_root),
        "sources": {
            "tipping_run_summary_cumulative": str(source_root / "tipping_run_summary_cumulative.csv"),
            "right_panel_rq_eoi_by_run": str(source_root / "right_panel_rq_eoi_by_run.csv"),
            "right_panel_rq_eoi_by_policy": str(source_root / "right_panel_rq_eoi_by_policy.csv"),
        },
        "ets_off_null_policy_case": ETS_OFF_NULL_POLICY,
        "policy_order": POLICY_ORDER,
        "alpha": float(args.alpha),
        "multiplicity_correction": "Holm",
        "bootstrap": {
            "method": "BCa",
            "n_resamples": int(args.bootstrap_resamples),
            "seed": int(args.bootstrap_seed),
        },
        "contract": contract,
        "figures": figure_files,
        "tables": table_files,
    }
    manifest_path = pack.manifest_dir / "chapter4_stats_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (pack.pack_dir / "chapter4_stats_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )


def main() -> None:
    args = _parse_args()
    source_root = args.source_root
    pack = _make_pack_dirs(args.output_root, args.timestamp)

    run_df_raw = _read_csv(source_root / "right_panel_rq_eoi_by_run.csv", "right_panel_rq_eoi_by_run.csv")
    policy_df = _read_csv(source_root / "right_panel_rq_eoi_by_policy.csv", "right_panel_rq_eoi_by_policy.csv")
    _ = _read_csv(source_root / "tipping_run_summary_cumulative.csv", "tipping_run_summary_cumulative.csv")

    run_df = _canonicalize_run_df(run_df_raw)
    run_df, contract = _validate_data_contract(
        run_df=run_df,
        expected_runs=args.expected_runs,
        expected_blocks=args.expected_blocks,
    )
    labels = _policy_labels(policy_df=policy_df, run_df=run_df)

    desc_df = _continuous_descriptive(run_df)
    inferential_df, effect_df = _continuous_paired_tests(
        run_df,
        alpha=args.alpha,
        bootstrap_seed=args.bootstrap_seed,
        n_resamples=args.bootstrap_resamples,
    )
    binary_tests_df, binary_rates_df = _binary_tests(
        run_df,
        alpha=args.alpha,
        bootstrap_seed=args.bootstrap_seed,
        n_resamples=args.bootstrap_resamples,
    )
    sensitivity_df = _uncertainty_sensitivity(run_df)
    delta_summary_df, delta_detail_df = _delta_summary(run_df)
    contract_df = _to_contract_table(contract)

    table_files: list[str] = []
    table_map = {
        "tab_stats_01_data_contract_and_pairing.csv": contract_df,
        "tab_stats_02_descriptive_by_policy.csv": desc_df,
        "tab_stats_03_friedman_wilcoxon_holm.csv": inferential_df,
        "tab_stats_04_effect_sizes_and_bootstrap_ci.csv": effect_df,
        "tab_stats_05_binary_matched_tests.csv": binary_tests_df,
        "tab_stats_06_uncertainty_sensitivity_coefficients.csv": sensitivity_df,
        "tab_stats_07_policy_minus_ets_off_null_delta_summary.csv": delta_summary_df,
        "analysis_run_level.csv": run_df,
        "analysis_matched_deltas_vs_ets_off_null.csv": delta_detail_df,
        "analysis_binary_rates_by_policy.csv": binary_rates_df,
    }
    for name, table in table_map.items():
        path = pack.tables_dir / name
        table.to_csv(path, index=False)
        table_files.append(f"tables/{name}")

    figure_files: list[str] = []
    fig_map = [
        ("fig_stats_01_policy_distributions.png", lambda p: _plot_policy_distributions(run_df, labels, p)),
        (
            "fig_stats_02_paired_delta_beeswarm_vs_ets_off_null.png",
            lambda p: _plot_paired_delta_beeswarm(delta_detail_df, labels, p),
        ),
        ("fig_stats_03_effect_size_forest.png", lambda p: _plot_effect_forest(effect_df, labels, p)),
        ("fig_stats_04_binary_gate_rates.png", lambda p: _plot_binary_rates(binary_rates_df, labels, p)),
        (
            "fig_stats_05_uncertainty_sensitivity_heatmap.png",
            lambda p: _plot_uncertainty_heatmap(sensitivity_df, labels, p),
        ),
        (
            "fig_stats_06_uncertainty_response_lines.png",
            lambda p: _plot_uncertainty_response_lines(run_df, labels, p),
        ),
    ]
    for fig_name, fig_fn in fig_map:
        fig_path = pack.figures_dir / fig_name
        fig_fn(fig_path)
        if fig_path.exists():
            figure_files.append(f"figures/{fig_name}")

    summary_path = pack.pack_dir / "summary_stats_ch4.md"
    _write_summary_markdown(
        out_path=summary_path,
        contract=contract,
        labels=labels,
        desc_df=desc_df,
        effect_df=effect_df,
        binary_tests_df=binary_tests_df,
    )

    _save_manifest(
        pack=pack,
        source_root=source_root,
        args=args,
        contract=contract,
        figure_files=figure_files,
        table_files=table_files + ["summary_stats_ch4.md"],
    )

    print(f"[OK] Chapter 4 stats pack generated: {pack.pack_dir}")
    print(f"[OK] Figures: {len(figure_files)} | Tables: {len(table_files)}")


if __name__ == "__main__":
    main()
