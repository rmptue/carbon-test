# Reproducibility Guide

This repository is intended to publish the reproducible model, sanitized input
data, and analysis scripts. Generated outputs under `output/` are intentionally
not versioned in Git.

## Environment

Create and install a local environment from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Check that the model imports and sees the sanitized data:

```powershell
.\.venv\Scripts\python.exe -c "from pathlib import Path; from carbontipping_abm.model import ModelConfig, CarbonTippingABMModel; m=CarbonTippingABMModel(ModelConfig(data_dir=Path('data'))); print('ok', len(m.technologies), len(m.power_plants))"
```

## Quick Smoke Runs

Show the command-line interface:

```powershell
.\.venv\Scripts\python.exe -m carbontipping_abm.run --help
```

Launch the local dashboard:

```powershell
.\.venv\Scripts\python.exe -m carbontipping_abm.run --live-dashboard
```

Run a small EOI-window check:

```powershell
powershell -ExecutionPolicy Bypass -File tools\run_small_eoi_window10.ps1
```

## Full Tipping Study

The thesis-scale cumulative pack uses four policy cases across matched LHS
uncertainty blocks. With `--lhs-samples 60` and `--seeds-per-sample 10`, the
right-panel pack has 2400 run rows.

```powershell
.\.venv\Scripts\python.exe -m carbontipping_abm.run `
  --run-tipping-study `
  --lhs-samples 60 `
  --seeds-per-sample 10 `
  --parallel-workers 4 `
  --tipping-right-panel-only `
  --tipping-output-dir output\tipping-study
```

The full run writes generated artifacts under `output/tipping-study/`. This
folder is ignored by Git. For publication, archive a reviewed results pack as a
separate release asset or dataset deposit rather than committing it to the repo.

## No-Rerun Analysis And Figure Packs

After `output/tipping-study/` exists, rebuild EOI comparisons and Chapter 4
analysis packs:

```powershell
.\.venv\Scripts\python.exe tools\eoi_method_compare_no_rerun.py `
  --output-dir output\tipping-study `
  --control-case no_psam_weak_benchmark `
  --quantile 0.95

.\.venv\Scripts\python.exe tools\ch4_build_visual_pack.py `
  --source-root output\tipping-study `
  --output-root output\chapter4

.\.venv\Scripts\python.exe tools\ch4_build_stats_pack.py `
  --source-root output\tipping-study `
  --output-root output\chapter4 `
  --expected-runs 2400 `
  --expected-blocks 600
```

These scripts write generated figures, tables, manifests, and summary files
under `output/chapter4/`.

## Section 4.4 Sensitivity Addendum

`tools/build_section_4_4_grouped_sensitivity_figures.py` is a no-rerun
synthesis script for local sensitivity campaigns. It can auto-discover suitable
campaign folders under `output/tipping-study/campaigns/` when those campaign
outputs are present:

```powershell
.\.venv\Scripts\python.exe tools\build_section_4_4_grouped_sensitivity_figures.py
```

For archived or manually restored campaign folders, pass the source folders
explicitly:

```powershell
$BenchmarkCampaign = "campaign_benchmark_sensitivity"
$PsamCampaign = "campaign_psam_sensitivity"
$BenchmarkPhiCampaign = "campaign_benchmark_phi_interaction"
$PhiRhoCampaign = "campaign_phi_rho_interaction"

.\.venv\Scripts\python.exe tools\build_section_4_4_grouped_sensitivity_figures.py `
  --benchmark-sensitivity-dir "output\tipping-study\campaigns\$BenchmarkCampaign\sensitivity" `
  --psam-sensitivity-dir "output\tipping-study\campaigns\$PsamCampaign\sensitivity" `
  --benchmark-phi-dir "output\tipping-study\campaigns\$BenchmarkPhiCampaign\sensitivity\interaction_benchmark_phi" `
  --phi-rho-dir "output\tipping-study\campaigns\$PhiRhoCampaign\sensitivity\interaction_phi_rho" `
  --output-dir output\doc
```

The script expects:

- `sensitivity_effect_vs_base.csv` in each local sensitivity folder
- `interaction_contrast_summary.csv` in each interaction folder

## Public Data And Privacy

Plant and L3 machine identities in public input files are pseudonymized. The
private reverse map lives under `data_private/`, which is ignored by Git and
must not be uploaded.

To verify public aliases:

```powershell
.\.venv\Scripts\python.exe tools\build_public_alias_data.py --verify-only
```

Do not publish `data_private/`, raw private folders, or unreviewed `output/`
archives.

## Suggested Publication Layout

Use GitHub for:

- source code
- sanitized input data
- ODD documentation
- reproducibility scripts
- citation metadata

Use a release asset, Zenodo, or an institutional repository for:

- reviewed thesis result packs
- large cumulative outputs
- static supplementary figures and tables

Record the release tag and dataset DOI in the thesis so readers can connect the
code snapshot to the exact archived results.
