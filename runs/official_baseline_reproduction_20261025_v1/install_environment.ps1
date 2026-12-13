$ErrorActionPreference = 'Stop'
$taskRoot = $PSScriptRoot
$taskPython = 'D:\PVBase26_20261025_v1\.venv\Scripts\python.exe'
$taskApp = 'D:\PVBase26_20261025_v1\app'
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:PIP_DISABLE_PIP_VERSION_CHECK = '1'
try {
    Write-Output 'START exact official torch CUDA 12.8 environment installation.'
    & $taskPython -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128 --progress-bar off --report "$taskRoot\torch_install_report.json" *> "$taskRoot\torch_install.log"
    if ($LASTEXITCODE -ne 0) { throw 'Official torch installation failed; see torch_install.log' }
    Write-Output 'TORCH_COMPLETE; installing exact official requirements.'
    & $taskPython -m pip install -r "$taskApp\requirements.txt" --progress-bar off --report "$taskRoot\requirements_install_report.json" *> "$taskRoot\requirements_install.log"
    if ($LASTEXITCODE -ne 0) { throw 'Official requirements installation failed; see requirements_install.log' }
    & $taskPython -m pip check *> "$taskRoot\pip_check.log"
    if ($LASTEXITCODE -ne 0) { throw 'pip check failed' }
    & $taskPython -m pip freeze *> "$taskRoot\pip_freeze.txt"
    @{ state='complete'; at_utc=[DateTime]::UtcNow.ToString('o') } | ConvertTo-Json | Set-Content -LiteralPath "$taskRoot\environment_status.json" -Encoding utf8
    Write-Output 'COMPLETE exact official environment installed; pip check passed.'
} catch {
    @{ state='failed'; at_utc=[DateTime]::UtcNow.ToString('o'); error=$_.Exception.Message } | ConvertTo-Json | Set-Content -LiteralPath "$taskRoot\environment_status.json" -Encoding utf8
    Write-Error $_
    exit 1
}
