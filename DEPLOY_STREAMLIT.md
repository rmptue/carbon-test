# Streamlit Cloud Deployment

This repo can be hosted as a free public web sandbox for the single-scenario flow of CarbonTippingABM. The full tipping study (LHS × seeds, multi-hour) is intentionally **not** exposed in the web app — those runs exceed free-tier compute budgets and should stay on a local workstation.

## Files added for deployment

| File | Purpose |
|---|---|
| `streamlit_app.py` | The Streamlit UI. Streamlit Cloud auto-discovers a file with this name. |
| `.streamlit/config.toml` | Server defaults (headless, theme, no telemetry). |
| `requirements-streamlit.txt` | Same as `requirements.txt` plus `streamlit>=1.40`. Streamlit Cloud installs this if pointed at it; otherwise it uses `requirements.txt`. |

## Run locally

```powershell
# from repo root, with the .venv already created
.\.venv\Scripts\python.exe -m pip install -r requirements-streamlit.txt
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

Open http://localhost:8501.

## Deploy to Streamlit Community Cloud (free)

1. **Push the repo to GitHub.** Streamlit Cloud requires a public (or accessible) GitHub repo — it cannot deploy from a local folder.
   ```bash
   cd "CarbonTippingABM-main"
   git init
   git add .
   git commit -m "Add Streamlit dashboard"
   git remote add origin https://github.com/<your-user>/CarbonTippingABM-streamlit.git
   git push -u origin main
   ```
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Click **Create app** → **Deploy a public app from GitHub**.
4. Fill the form:
   - Repository: `<your-user>/CarbonTippingABM-streamlit`
   - Branch: `main`
   - Main file path: `streamlit_app.py`
   - Python version: `3.13` (the model is tested on 3.13).
   - Advanced → Requirements file: `requirements-streamlit.txt` (or rename it to `requirements.txt` if Cloud insists on the default name).
5. Click **Deploy**. First boot takes 3–5 minutes (Mesa + scipy + matplotlib are heavy). Subsequent reboots are <30 s.
6. The app is reachable at `https://<your-app>.streamlit.app`. Share that URL with CCC colleagues.

## Free-tier resource notes

Streamlit Community Cloud caps each app at roughly **1 GB RAM, ~1 vCPU**. With the default 2010–2040 horizon, a single-scenario run takes ~30–60 seconds and stays comfortably inside that envelope. Tighter envelopes:

- If memory is tight, reduce **Final simulation year** to 2030 in the sidebar — that runs ~3× faster.
- The `data/` folder is ~10 MB and ships in the repo. No external S3 is required.

## What this app does NOT do (and why)

- **No tipping study.** A 50-sample × 5-replicate LHS run takes hours and ~16 GB RAM at peak — it will OOM on free Streamlit Cloud. Run it locally and publish the resulting `tipping_run_summary.csv` separately.
- **No multi-user state.** Each visitor gets a fresh session; runs are not cached across users. To share a specific scenario, screenshot the charts or download CSVs.
- **No write-back to the repo.** All outputs go to a per-session `tempfile.TemporaryDirectory` and disappear when the user closes the tab. Use the **Raw data → Download CSV** buttons to save anything important.

## Mapping back to your CCC use case

The slider names in `streamlit_app.py` are deliberately Indonesia-specific (PSAM φ/ρ, RUPTL scenario name) because that is the dataset shipped with the model. To repurpose this as a **Philippine carbon-pricing sandbox**, swap the contents of `data/` (see the table in the project's README discussion) and edit the labels — the UI logic is geography-agnostic.
