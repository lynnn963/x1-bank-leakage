# Demo of the X1 inference service. Works in Windows PowerShell 5.1 (Invoke-RestMethod).
# Start the stack first:  docker compose up -d --build
# Run from the repo root:
#   powershell -ExecutionPolicy Bypass -File scripts\demo.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\demo.ps1 -BaseUrl http://localhost:8000
param([string]$BaseUrl = "http://localhost:8000")

$ErrorActionPreference = "Stop"
$examples = Join-Path (Split-Path -Parent $PSScriptRoot) "examples"

function Show-Title($text) { Write-Host ""; Write-Host "== $text" -ForegroundColor Cyan }

Show-Title "GET /health"
$health = Invoke-RestMethod -Uri "$BaseUrl/health"
Write-Host ("  status: {0}   MLflow: {1}" -f $health.status, $health.mlflow_tracking_uri)
foreach ($p in $health.models.PSObject.Properties) {
    Write-Host ("  {0,-9} version {1}" -f $p.Name, $p.Value.version)
}

Show-Title "GET /model-info"
$info = Invoke-RestMethod -Uri "$BaseUrl/model-info"
foreach ($p in $info.PSObject.Properties) {
    $m = $p.Value
    $top = ($m.permutation_importance_top10 | Select-Object -First 3 |
            ForEach-Object { "{0} ({1:N3})" -f $_.feature, $_.importance_mean }) -join ", "
    Write-Host ("  {0,-9} v{1}: test AUC {2:N3} [{3:N3}, {4:N3}], {5} features, duration: {6}" -f `
        $p.Name, $m.version, $m.test_auc, $m.test_auc_ci[0], $m.test_auc_ci[1], $m.features.Count, $m.includes_duration)
    Write-Host ("            top-3 permutation importance: {0}" -f $top)
}

foreach ($name in @("short_call_no", "long_call_yes")) {
    $example = Get-Content -Raw -Path (Join-Path $examples "$name.json") | ConvertFrom-Json
    $body = $example.client | ConvertTo-Json -Compress
    Show-Title ("POST /explain  example '{0}': {1} (row_id {2}, actual y = {3}, duration = {4} s)" -f `
        $name, $example.description, $example.row_id, $example.y_true, $example.client.duration)

    foreach ($model in @("champion", "leaky")) {
        $r = Invoke-RestMethod -Method Post -Uri "$BaseUrl/explain?model=$model" `
                               -ContentType "application/json" -Body $body
        Write-Host ("  [{0} v{1}]  P(subscribe) = {2:N3}   computation_time_ms = {3:N1}   total_time_ms = {4:N1}" -f `
            $model, $r.model.version, $r.probability, $r.computation_time_ms, $r.total_time_ms) -ForegroundColor Yellow
        # ICE curves ranked by how far THIS client's probability can move along the feature
        $curves = $r.ice | ForEach-Object {
            $stats = $_.probability | Measure-Object -Minimum -Maximum
            [pscustomobject]@{
                feature = $_.feature; client_value = $_.client_value
                p_client = $_.client_probability; p_min = $stats.Minimum; p_max = $stats.Maximum
                range = $stats.Maximum - $stats.Minimum
            }
        } | Sort-Object range -Descending
        foreach ($c in $curves) {
            Write-Host ("     {0,-12} client value {1,-10} P here {2:N3}   ICE range {3:N3} .. {4:N3}" -f `
                $c.feature, $c.client_value, $c.p_client, $c.p_min, $c.p_max)
        }
        $global = ($r.global_importance_top5 | ForEach-Object { $_.feature }) -join ", "
        Write-Host ("     global top-5 (permutation importance): {0}" -f $global)
    }
}
Write-Host ""
Write-Host "Swagger UI: $BaseUrl/docs"
