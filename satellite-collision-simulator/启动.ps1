param([int]$Port = 8502)

$projectPython = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $projectPython -PathType Leaf)) {
    $projectPython = Join-Path $PSScriptRoot '../../GitHub仓库/satellite-collision-optimization-main/.venv/Scripts/python.exe'
}
if (-not (Test-Path -LiteralPath $projectPython -PathType Leaf)) {
    throw '找不到仿真所需的虚拟环境，请按 README.md 创建并安装依赖。'
}

& $projectPython -B -m streamlit run (Join-Path $PSScriptRoot 'app.py') --server.address 127.0.0.1 --server.port $Port
