"""Streamlit dashboard for CarbonTippingABM (single-scenario mode).

Public web equivalent of the Tk live dashboard's "Run Scenario" panel:
the user picks a policy case + uncertainty multipliers, the model runs
one full-horizon simulation, and the resulting CSVs are charted.
Tipping-study batch runs are intentionally excluded — they exceed
free-tier compute budgets.
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st


REPO_ROOT = Path(__file__).resolve().parent
DATA_DIR = REPO_ROOT / "data"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


@contextlib.contextmanager
def _argv(argv: list[str]):
    saved = sys.argv
    sys.argv = argv
    try:
        yield
    finally:
        sys.argv = saved


def _apply_policy_case(base: dict[str, Any], case_name: str) -> dict[str, Any]:
    """Tk-free copy of carbontipping_abm.dashboard_live._apply_policy_case.

    Inlined so Streamlit Cloud (headless Linux, no libtk) can run without
    importing the Tk dashboard module.
    """
    cfg = dict(base)
    strong = case_name in {"strong_benchmark_only", "strong_benchmark_psam"}
    psam = case_name in {"psam_only", "strong_benchmark_psam"}
    cfg["enable_carbon_market"] = True
    cfg["benchmark_tightening_rate"] = cfg["benchmark_tightening_rate"] if strong else 0.0
    cfg["stringency_roadmap"] = {int(cfg["policy_start_year"]): 1.0}
    cfg["auction_share"] = (
        cfg["auction_share"] if (strong or psam) and cfg["enable_carbon_market"] else 0.0
    )
    cfg["reserve_absorb_share"] = cfg["reserve_absorb_share"] if psam else 0.0
    cfg["psam_min_adjustment_share_rho"] = cfg["psam_min_adjustment_share_rho"] if psam else 0.0
    cfg["psam_intake_rate_phi"] = cfg["psam_intake_rate_phi"] if psam else 0.01
    return cfg


@st.cache_resource
def _import_model():
    """Lazy import — keeps cold start cheap and surfaces import errors in UI."""
    from carbontipping_abm.run import _build_config, _run_single, parse_args
    from carbontipping_abm.model import CarbonTippingABMModel, ModelConfig

    return {
        "parse_args": parse_args,
        "build_config": _build_config,
        "run_single": _run_single,
        "apply_policy_case": _apply_policy_case,
        "Model": CarbonTippingABMModel,
        "ModelConfig": ModelConfig,
    }


POLICY_CASES = {
    "no_psam_weak_benchmark": "ETS-off null (no PSAM, weak benchmark)",
    "strong_benchmark_only": "Strong benchmark only",
    "psam_only": "PSAM only",
    "strong_benchmark_psam": "Strong benchmark + PSAM",
}


def build_args(overrides: dict[str, Any]):
    """Get default argparse Namespace, then apply slider overrides."""
    mod = _import_model()
    with _argv(["streamlit_app"]):
        args = mod["parse_args"]()
    for key, value in overrides.items():
        setattr(args, key, value)
    args.data_dir = DATA_DIR
    return args


def run_scenario(
    *,
    case_name: str,
    enable_ets: bool,
    final_year: int,
    benchmark_tightening_rate: float,
    auction_share: float,
    psam_intake_rate_phi: float,
    psam_min_adjustment_share_rho: float,
    psam_min_adjustment_mtco2: float,
    demand_growth_multiplier: float,
    fuel_price_multiplier: float,
    renewable_return_multiplier: float,
    technology_learning_multiplier: float,
    rng_seed: int,
    output_currency: str,
    output_dir: Path,
) -> dict[str, pd.DataFrame]:
    mod = _import_model()
    overrides: dict[str, Any] = {
        "final_year": final_year,
        "enable_carbon_market": enable_ets,
        "benchmark_tightening_rate": benchmark_tightening_rate,
        "auction_share": auction_share,
        "psam_intake_rate_phi": psam_intake_rate_phi,
        "psam_min_adjustment_share_rho": psam_min_adjustment_share_rho,
        "psam_min_adjustment_mtco2": psam_min_adjustment_mtco2,
        "demand_growth_multiplier": demand_growth_multiplier,
        "fuel_price_multiplier": fuel_price_multiplier,
        "renewable_return_multiplier": renewable_return_multiplier,
        "technology_learning_multiplier": technology_learning_multiplier,
        "rng_seed": int(rng_seed),
        "output_currency": output_currency,
        "output_dir": output_dir,
    }
    args = build_args(overrides)
    config = mod["build_config"](args)

    base_kwargs = config.__dict__ if hasattr(config, "__dict__") else dict(config)
    if enable_ets:
        patched = mod["apply_policy_case"](dict(base_kwargs), case_name)
        for k, v in patched.items():
            if hasattr(config, k):
                setattr(config, k, v)
    else:
        if hasattr(config, "enable_carbon_market"):
            setattr(config, "enable_carbon_market", False)

    output_dir.mkdir(parents=True, exist_ok=True)
    mod["run_single"](
        config,
        output_dir=output_dir,
        print_from_year=2020,
        print_to_year=final_year,
        run_full_horizon=True,
        label="streamlit",
        export_results=True,
    )

    out: dict[str, pd.DataFrame] = {}
    for csv_name in [
        "cek-NationalResults.csv",
        "cek-RegionalResults.csv",
        "cek-CompactSummary.csv",
        "cek-CarbonMarketLedger.csv",
        "cek-ComplianceStatus.csv",
        "cek-ReliabilityMatrix.csv",
    ]:
        path = output_dir / csv_name
        if path.exists():
            try:
                out[csv_name] = pd.read_csv(path)
            except Exception as exc:  # noqa: BLE001
                st.warning(f"Could not parse {csv_name}: {exc}")
    cfg_path = output_dir / "run-config.json"
    if cfg_path.exists():
        out["run-config.json"] = pd.DataFrame(
            list(json.loads(cfg_path.read_text()).items()),
            columns=["key", "value"],
        )
    return out


def section_header(title: str, subtitle: str = "") -> None:
    st.markdown(f"### {title}")
    if subtitle:
        st.caption(subtitle)


TECH_PROD_COLS = [
    "Steam PP's production (GWh)",
    "CCGT's production (GWh)",
    "OCGT's production (GWh)",
    "Oil PP's production (GWh)",
    "Geo PP's production (GWh)",
    "Hydro PP's production (GWh)",
    "MHP's production (GWh)",
    "Wind PP's production (GWh)",
    "WTE's production (GWh)",
    "Biomass PP's production (GWh)",
    "Solar PP' production (GWh)",
]


def chart_transition(compact: pd.DataFrame, national: pd.DataFrame) -> None:
    if "year" not in compact.columns:
        st.info("CompactSummary missing year column.")
        return
    if "renewable_share_of_generation" in compact.columns:
        st.markdown("**Renewable share of generation** — primary tipping indicator")
        st.line_chart(compact.set_index("year")[["renewable_share_of_generation"]])
    cols_present = [c for c in TECH_PROD_COLS if c in national.columns]
    if cols_present and "year" in national.columns:
        st.markdown("**Generation by technology (GWh)**")
        st.area_chart(national.set_index("year")[cols_present])
    demand_cols = [c for c in ["total_demand_gwh", "total_production_gwh"] if c in compact.columns]
    if demand_cols:
        st.markdown("**System demand vs production (GWh)**")
        st.line_chart(compact.set_index("year")[demand_cols])


def chart_emissions(compact: pd.DataFrame) -> None:
    if "year" not in compact.columns:
        st.info("CompactSummary missing year column.")
        return
    abs_cols = [c for c in ["ops_emission_kg", "construction_emission_kg"] if c in compact.columns]
    if abs_cols:
        st.markdown("**Annual emissions (kg CO₂)**")
        st.line_chart(compact.set_index("year")[abs_cols])
    if "ops_emission_intensity_tco2_mwh" in compact.columns:
        st.markdown("**Emission intensity (tCO₂ / MWh)**")
        st.line_chart(compact.set_index("year")[["ops_emission_intensity_tco2_mwh"]])


def chart_carbon_market(compact: pd.DataFrame) -> None:
    if "year" not in compact.columns:
        st.info("CompactSummary missing year column.")
        return
    if "carbon_price_usd_tco2" in compact.columns:
        st.markdown("**Carbon price (USD/tCO₂)**")
        st.line_chart(compact.set_index("year")[["carbon_price_usd_tco2"]])

    qty_cols = [
        c for c in [
            "allowance_issuance_total_tco2",
            "carbon_covered_emissions_tco2",
            "carbon_traded_volume_tco2",
            "government_auction_volume_tco2",
        ] if c in compact.columns
    ]
    if qty_cols:
        st.markdown("**Allowance flows (tCO₂)**")
        st.line_chart(compact.set_index("year")[qty_cols])

    if "bsr_demand_to_supply" in compact.columns:
        st.markdown("**BSR (demand-to-supply ratio)** — >1 = scarcity, <1 = surplus")
        st.line_chart(compact.set_index("year")[["bsr_demand_to_supply"]])

    cost_cols = [
        c for c in [
            "compliance_cost_actual_usd",
            "compliance_cost_no_trade_usd",
            "compliance_cost_saving_usd",
        ] if c in compact.columns
    ]
    if cost_cols:
        st.markdown("**Compliance costs (USD)** — actual vs no-trade counterfactual")
        st.line_chart(compact.set_index("year")[cost_cols])

    fund_cols = [
        c for c in [
            "transition_fund_balance_usd",
            "transition_fund_inflow_usd",
            "transition_fund_spend_usd",
        ] if c in compact.columns
    ]
    if fund_cols:
        st.markdown("**Transition fund (USD)**")
        st.line_chart(compact.set_index("year")[fund_cols])

    retire_cols = [c for c in ["policy_retired_capacity_mw", "policy_retired_count"] if c in compact.columns]
    if retire_cols:
        st.markdown("**Policy-driven retirements**")
        st.line_chart(compact.set_index("year")[retire_cols])


def render_sidebar() -> dict[str, Any]:
    st.sidebar.title("Scenario controls")
    st.sidebar.caption(
        "Mirrors the single-scenario panel of the Tk dashboard. "
        "Tipping-study batch runs are not exposed here."
    )

    case_label_to_key = {label: key for key, label in POLICY_CASES.items()}
    case_label = st.sidebar.selectbox(
        "Policy case",
        list(POLICY_CASES.values()),
        index=3,
        help="Sets PSAM and benchmark stringency to match the named case.",
    )
    case_name = case_label_to_key[case_label]

    enable_ets = st.sidebar.checkbox(
        "Carbon market active (ETS ON)",
        value=(case_name != "no_psam_weak_benchmark"),
        help="Unchecking this disables carbon-price/compliance feedback; dispatch and expansion still run.",
    )

    final_year = st.sidebar.slider(
        "Final simulation year",
        min_value=2025, max_value=2050, value=2040, step=1,
        help="Earlier final year = faster run. 2040 ≈ ~30–60s on a free Streamlit Cloud worker.",
    )

    st.sidebar.subheader("Policy levers")
    benchmark_tightening_rate = st.sidebar.slider(
        "Benchmark tightening rate (annual)",
        0.000, 0.050, 0.020, step=0.005, format="%.3f",
    )
    auction_share = st.sidebar.slider("Auction share", 0.00, 0.50, 0.10, step=0.05)
    psam_intake_rate_phi = st.sidebar.slider("PSAM intake rate (φ)", 0.00, 0.50, 0.10, step=0.01)
    psam_min_adjustment_share_rho = st.sidebar.slider("PSAM min adjustment share (ρ)", 0.00, 0.50, 0.10, step=0.01)
    psam_min_adjustment_mtco2 = st.sidebar.slider(
        "PSAM min adjustment floor (MtCO₂)", 0.0, 50.0, 5.0, step=1.0,
    )

    st.sidebar.subheader("Uncertainty multipliers")
    demand_growth_multiplier = st.sidebar.select_slider(
        "Demand growth", options=[0.75, 1.00, 1.25], value=1.00,
    )
    fuel_price_multiplier = st.sidebar.select_slider(
        "Fuel price", options=[0.75, 1.00, 1.25], value=1.00,
    )
    renewable_return_multiplier = st.sidebar.select_slider(
        "RE return", options=[0.75, 1.00, 1.25], value=1.00,
    )
    technology_learning_multiplier = st.sidebar.select_slider(
        "Tech learning (lower = faster)", options=[0.75, 1.00, 1.25], value=1.00,
    )

    st.sidebar.subheader("Misc")
    rng_seed = st.sidebar.number_input("RNG seed", min_value=1, max_value=2_147_483_647, value=42, step=1)
    output_currency = st.sidebar.selectbox("Output currency", ["USD", "IDR"], index=0)

    return dict(
        case_name=case_name,
        enable_ets=enable_ets,
        final_year=int(final_year),
        benchmark_tightening_rate=float(benchmark_tightening_rate),
        auction_share=float(auction_share),
        psam_intake_rate_phi=float(psam_intake_rate_phi),
        psam_min_adjustment_share_rho=float(psam_min_adjustment_share_rho),
        psam_min_adjustment_mtco2=float(psam_min_adjustment_mtco2),
        demand_growth_multiplier=float(demand_growth_multiplier),
        fuel_price_multiplier=float(fuel_price_multiplier),
        renewable_return_multiplier=float(renewable_return_multiplier),
        technology_learning_multiplier=float(technology_learning_multiplier),
        rng_seed=int(rng_seed),
        output_currency=output_currency,
    )


def main() -> None:
    st.set_page_config(
        page_title="CarbonTippingABM Sandbox",
        page_icon="⚡",
        layout="wide",
    )
    st.title("CarbonTippingABM — Indonesia Power-Carbon Sandbox")
    st.caption(
        "Streamlit port of the single-scenario panel. "
        "The full tipping study (LHS × seeds, multi-hour) is not exposed here — "
        "run that locally via `python -m carbontipping_abm.run --run-tipping-study`."
    )

    inputs = render_sidebar()

    col_a, col_b = st.columns([1, 3])
    with col_a:
        run_clicked = st.button("Run scenario", type="primary", use_container_width=True)
    with col_b:
        st.markdown(
            f"**Selected:** {POLICY_CASES[inputs['case_name']]} "
            f"| ETS {'ON' if inputs['enable_ets'] else 'OFF'} "
            f"| 2010 → {inputs['final_year']}"
        )

    if not run_clicked:
        st.info("Configure controls in the sidebar and click **Run scenario**.")
        with st.expander("About this model"):
            st.markdown(
                """
                **CarbonTippingABM** is a yearly agent-based model with linear-programming
                dispatch and carbon-market feedback. Built by Anjar Adhiyoso (ANU thesis,
                May 2026). The Indonesian power-sector dataset ships with the repo; the
                experimental harness compares whether ETS policy packages can accelerate
                a sustained renewable-energy transition while passing reliability screening.

                - `success_raw_tipping`: sustained RE-share threshold reached.
                - `reliability_pass`: no reserve-margin failure.
                - `success`: both above true (reliability-gated tipping).

                See `docs/ODD_Integrated_Handbook.md` for the full ODD description.
                """
            )
        return

    log_buf = io.StringIO()
    progress_msg = st.empty()
    progress_msg.info("Running model — this typically takes 30–90 seconds depending on horizon length.")

    with tempfile.TemporaryDirectory(prefix="ctabm-streamlit-") as tmp:
        out_dir = Path(tmp)
        try:
            with contextlib.redirect_stdout(log_buf):
                results = run_scenario(output_dir=out_dir, **inputs)
        except Exception as exc:  # noqa: BLE001
            progress_msg.empty()
            st.error(f"Model run failed: {exc}")
            with st.expander("Run log"):
                st.code(log_buf.getvalue() or "<no stdout>", language="text")
            raise

    progress_msg.success(f"Run complete. {len(results)} output tables loaded.")

    national = results.get("cek-NationalResults.csv", pd.DataFrame())
    regional = results.get("cek-RegionalResults.csv", pd.DataFrame())
    compact = results.get("cek-CompactSummary.csv", pd.DataFrame())

    headline_cols = st.columns(4)
    if not compact.empty and "year" in compact.columns:
        last = compact.iloc[-1]
        if "renewable_share_of_generation" in compact.columns:
            headline_cols[0].metric("Final RE share", f"{last['renewable_share_of_generation']:.1%}")
        if "ops_emission_kg" in compact.columns:
            headline_cols[1].metric("Final emissions (MtCO₂)", f"{last['ops_emission_kg']/1e9:.2f}")
        if "carbon_price_usd_tco2" in compact.columns:
            headline_cols[2].metric("Final carbon price (USD/tCO₂)", f"{last['carbon_price_usd_tco2']:.2f}")
        if "unfulfilled_share" in compact.columns:
            headline_cols[3].metric("Unfulfilled demand", f"{last['unfulfilled_share']:.2%}")

    tabs = st.tabs(["Transition", "Emissions", "Carbon market", "Regional", "Raw data", "Run log"])

    with tabs[0]:
        section_header("Transition trajectory", "Source: cek-CompactSummary.csv + cek-NationalResults.csv")
        if not compact.empty or not national.empty:
            chart_transition(compact, national)
        else:
            st.warning("No transition data returned.")

    with tabs[1]:
        section_header("Emissions trajectory", "Source: cek-CompactSummary.csv")
        if not compact.empty:
            chart_emissions(compact)
        else:
            st.warning("No emissions data returned.")

    with tabs[2]:
        if inputs["enable_ets"] and not compact.empty:
            section_header("Carbon market", "Source: cek-CompactSummary.csv")
            chart_carbon_market(compact)
        elif not inputs["enable_ets"]:
            st.info("ETS is OFF — no carbon-market activity to chart.")
        else:
            st.warning("CompactSummary not produced for this run.")

    with tabs[3]:
        section_header("Regional results", "From cek-RegionalResults.csv")
        if not regional.empty:
            st.dataframe(regional, use_container_width=True, height=420)
        else:
            st.warning("No regional results returned.")

    with tabs[4]:
        section_header("All output tables")
        for name, df in results.items():
            with st.expander(f"{name} — {len(df):,} rows × {len(df.columns)} cols"):
                st.dataframe(df, use_container_width=True, height=320)
                csv_bytes = df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    f"Download {name}",
                    data=csv_bytes,
                    file_name=name,
                    mime="text/csv",
                )

    with tabs[5]:
        section_header("Model stdout")
        st.code(log_buf.getvalue() or "<no stdout>", language="text")


if __name__ == "__main__":
    main()
