param([int]$Port = 8503)
$projectPython = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $projectPython -PathType Leaf)) {
    throw '请按照 README.md 在本工程创建 .venv 并安装依赖。'
}
& $projectPython -B -m streamlit run (Join-Path $PSScriptRoot 'app.py') --server.address 127.0.0.1 --server.port $Port --browser.gatherUsageStats false
