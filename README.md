# 打开卫星碰撞可视化界面

本仓库包含运行可视化网页所需的代码。建议使用 **Python 3.13（64 位）**，以下命令适用于 Windows PowerShell。

## 首次运行

下载并解压仓库，或克隆仓库。在包含本文件和 `requirements.txt` 的文件夹中打开终端，依次执行：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
cd Satellite_Collision_Package_Python
..\.venv\Scripts\python.exe -m streamlit run app.py
```

浏览器打开 [http://localhost:8501](http://localhost:8501)。首次安装需要联网，运行期间保持终端开启。

## 以后打开

在仓库根目录打开终端，执行：

```powershell
cd Satellite_Collision_Package_Python
..\.venv\Scripts\python.exe -m streamlit run app.py
```

在网页左侧设置输入并点击“开始仿真”，即可查看动画、同步曲线和评价结果。“历史结果”可以查看本机保存的工况。

仿真数据自动保存在 `Satellite_Collision_Package_Python/results/`，评分设置保存在同目录的 `ui_scoring_settings.json`；二者均不上传 GitHub。首次下载没有历史数据，需要先运行一次仿真。

按 `Ctrl+C` 停止服务。如果 8501 端口被占用，在启动命令末尾添加 `--server.port 8502`，再打开 [http://localhost:8502](http://localhost:8502)。
