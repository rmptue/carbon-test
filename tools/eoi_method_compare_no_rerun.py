"""Compare EOI level-gate methods from an existing tipping-study output folder.

This script does not rerun the model. It reuses `right_panel_rq_eoi_by_run.csv`
and computes method-comparison shares:
1) current: pre-calibrated thresholds vs latest gate
2) matched latest-latest
3) matched pre-pre
4) hybrid latest-calibration vs pre gate
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="EOI method comparison (no rerun).")
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Tipping-study output directory containing right_panel_rq_eoi_by_run.csv",
    )
    parser.add_argument(
        "--control-case",
        type=str,
        default="no_psam_weak_benchmark",
        help="Policy case used as null-control for threshold calibration.",
    )
    parser.add_argument(
        "--quantile",
        type=float,
        default=0.95,
        help="Calibration quantile for threshold extraction from control runs.",
    )
    return parser


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()

    output_dir = args.output_dir
    run_csv = output_dir / "right_panel_rq_eoi_by_run.csv"
    if not run_csv.exists():
        raise FileNotFoundError(f"Missing file: {run_csv}")

    df = pd.read_csv(run_csv)
    control = df[df["policy_case"].astype(str) == str(args.control_case)].copy()
    if control.empty:
        raise ValueError(f"Control case '{args.control_case}' not found in {run_csv}")

    q = float(args.quantile)
    ac_pre = float(np.quantile(control["eoi_ac_max_pre_transition"].to_numpy(dtype=float), q))
    var_pre = float(np.quantile(control["eoi_var_max_pre_transition"].to_numpy(dtype=float), q))
    ac_latest = float(np.quantile(control["eoi_ac_latest"].to_numpy(dtype=float), q))
    var_latest = float(np.quantile(control["eoi_var_latest"].to_numpy(dtype=float), q))

    rows: list[dict[str, float | int | str]] = []
    for policy_case, grp in df.groupby("policy_case", sort=True):
        trend = grp["eoi_trend_gate"].astype(float) >= 1.0
        ac_l = grp["eoi_ac_latest"].astype(float)
        var_l = grp["eoi_var_latest"].astype(float)
        ac_p = grp["eoi_ac_max_pre_transition"].astype(float)
        var_p = grp["eoi_var_max_pre_transition"].astype(float)

        level_current = (ac_l >= ac_pre) & (var_l >= var_pre)
        level_latest_latest = (ac_l >= ac_latest) & (var_l >= var_latest)
        level_pre_pre = (ac_p >= ac_pre) & (var_p >= var_pre)
        level_latest_pre = (ac_p >= ac_latest) & (var_p >= var_latest)

        rows.append(
            {
                "policy_case": str(policy_case),
                "n_runs": int(len(grp)),
                "trend_gate_share": float(trend.mean()),
                "current_preCal_latestGate_level_share": float(level_current.mean()),
                "current_preCal_latestGate_early_share": float((trend & level_current).mean()),
                "matched_latestCal_latestGate_level_share": float(level_latest_latest.mean()),
                "matched_latestCal_latestGate_early_share": float((trend & level_latest_latest).mean()),
                "matched_preCal_preGate_level_share": float(level_pre_pre.mean()),
                "matched_preCal_preGate_early_share": float((trend & level_pre_pre).mean()),
                "hybrid_latestCal_preGate_level_share": float(level_latest_pre.mean()),
                "hybrid_latestCal_preGate_early_share": float((trend & level_latest_pre).mean()),
            }
        )

    out_df = pd.DataFrame(rows).sort_values("policy_case").reset_index(drop=True)

    out_csv = output_dir / "right_panel_level_gate_method_comparison_no_rerun.csv"
    out_md = output_dir / "right_panel_level_gate_method_comparison_no_rerun.md"
    out_df.to_csv(out_csv, index=False)

    md_lines = [
        "# Level Gate Method Comparison (No Rerun)",
        "",
        f"- Source: `{run_csv.as_posix()}`",
        f"- Control case: `{args.control_case}`",
        f"- Quantile: `{q:.2f}`",
        "",
        "## Thresholds",
        f"- pre-max thresholds: `AC*={ac_pre:.6f}`, `VAR*={var_pre:.6f}`",
        f"- latest thresholds: `AC*={ac_latest:.6f}`, `VAR*={var_latest:.6f}`",
        "",
        "## Quick Summary",
    ]
    for _, row in out_df.iterrows():
        md_lines.append(
            f"- `{row['policy_case']}`: "
            f"current={row['current_preCal_latestGate_level_share']:.3f}, "
            f"latest-latest={row['matched_latestCal_latestGate_level_share']:.3f}, "
            f"pre-pre={row['matched_preCal_preGate_level_share']:.3f}, "
            f"latest-pre={row['hybrid_latestCal_preGate_level_share']:.3f}."
        )
    out_md.write_text("\n".join(md_lines), encoding="utf-8")

    print(f"[OK] Wrote: {out_csv}")
    print(f"[OK] Wrote: {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

