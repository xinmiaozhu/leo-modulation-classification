# Start/resume the complete seven-curve run; plotting is automatic on success.
param([switch]$ExpandedTest, [switch]$PilotFir, [switch]$RunPipeline)
$ErrorActionPreference = 'Stop'
$experimentRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$experimentOutput = Join-Path $experimentRoot 'outputs\channel_boundary_flat_multipath'
$experimentArguments = @('-u', 'scripts/21_run_channel_boundary_figure.py')
if ($ExpandedTest) {
    $experimentOutput = Join-Path $experimentRoot 'outputs\channel_boundary_flat_multipath_test1000'
    $experimentArguments += @('--config', 'configs/experiment/channel_boundary_figure_test1000.json',
        '--output-dir', 'outputs/channel_boundary_flat_multipath_test1000',
        '--checkpoint-source', 'outputs/channel_boundary_flat_multipath')
}
$experimentPython = (Resolve-Path -LiteralPath (Join-Path $experimentRoot '.venv-cuda\Scripts\python.exe')).Path
if ($PilotFir) {
    $training = 'outputs/results/channel_boundary_pilot_fir_training'
    $testing = 'outputs/results/channel_boundary_pilot_fir'
    $experimentOutput = Join-Path $experimentRoot $testing
    $trainArguments = @('-u', 'scripts/21_run_channel_boundary_figure.py', '--receiver', 'pilot_fir',
        '--train-only', '--output-dir', $training)
    $testArguments = @('-u', 'scripts/21_run_channel_boundary_figure.py', '--receiver', 'pilot_fir',
        '--config', 'configs/experiment/channel_boundary_figure_test1000.json',
        '--output-dir', $testing, '--checkpoint-source', $training)
    if ($RunPipeline) {
        Push-Location -LiteralPath $experimentRoot
        try {
            & $experimentPython @trainArguments
            if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
            & $experimentPython @testArguments
            exit $LASTEXITCODE
        } finally { Pop-Location }
    }
    $experimentPython = (Get-Process -Id $PID).Path
    $experimentArguments = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File',
        'scripts/22_start_channel_boundary_figure.ps1', '-PilotFir', '-RunPipeline')
}
New-Item -ItemType Directory -Path $experimentOutput -Force | Out-Null
$launcherRecord = Join-Path $experimentOutput 'launcher.json'
if (Test-Path -LiteralPath $launcherRecord) {
    $previousRun = Get-Content -LiteralPath $launcherRecord -Raw | ConvertFrom-Json
    $existingProcess = Get-Process -Id $previousRun.pid -ErrorAction SilentlyContinue
    if ($existingProcess -and $existingProcess.StartTime.ToUniversalTime().ToString('o') -eq $previousRun.process_started_utc) {
        throw "Figure experiment is already running as PID $($previousRun.pid)."
    }
}
$experimentProcess = Start-Process -FilePath $experimentPython `
    -ArgumentList $experimentArguments `
    -WorkingDirectory $experimentRoot -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput (Join-Path $experimentOutput 'runner.stdout.log') `
    -RedirectStandardError (Join-Path $experimentOutput 'runner.stderr.log')
@{
    pid = $experimentProcess.Id
    process_started_utc = $experimentProcess.StartTime.ToUniversalTime().ToString('o')
    output = $experimentOutput
} | ConvertTo-Json | Set-Content -LiteralPath $launcherRecord -Encoding UTF8
Write-Output "Started figure experiment: PID $($experimentProcess.Id)"
