param(
    [string]$OutputDir = "output/_small_eoi_w10",
    [int]$LhsSamples = 2,
    [int]$SeedsPerSample = 2,
    [string]$PolicyCases = "no_psam_weak_benchmark,strong_benchmark_only,psam_only,strong_benchmark_psam"
)

$ErrorActionPreference = "Stop"

Write-Host "[INFO] Running small tipping-study pack (EOI window = 10)..." -ForegroundColor Cyan
Write-Host "[INFO] OutputDir = $OutputDir"
Write-Host "[INFO] LHS = $LhsSamples, Seeds/sample = $SeedsPerSample"
Write-Host "[INFO] PolicyCases = $PolicyCases"

python -u -m carbontipping_abm.run `
  --run-tipping-study `
  --enable-carbon-market `
  --lhs-samples $LhsSamples `
  --seeds-per-sample $SeedsPerSample `
  --policy-cases $PolicyCases `
  --parallel-workers 1 `
  --max-queued-futures-per-worker 1 `
  --worker-max-tasks-per-child 1 `
  --skip-reliability-recording `
  --skip-detailed-market-records `
  --tipping-right-panel-only `
  --eoi-window 10 `
  --tipping-output-dir $OutputDir

Write-Host "[INFO] Computing matched-method comparison (no rerun)..." -ForegroundColor Cyan
python -u tools/eoi_method_compare_no_rerun.py --output-dir $OutputDir --control-case no_psam_weak_benchmark --quantile 0.95

Write-Host "[DONE] Small EOI window-10 pack complete." -ForegroundColor Green
Write-Host "[DONE] Check: $OutputDir/right_panel_level_gate_method_comparison_no_rerun.csv"

