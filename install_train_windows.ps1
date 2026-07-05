# ============================================================
# star-cover · 训练功能安装（可选，装完才能训练自己的音色）
# 不要直接运行本文件，双击「第3步-安装训练.bat」即可。
# 做的事：装 git → clone 训练内核 Applio 到 training\Applio →
#         用 Applio 自带安装器建**独立环境**（不碰翻唱的 .venv）→ 下预训练权重
# 可重复运行：中途失败再双击一次会接着装。
# 设计：训练环境与翻唱环境完全隔离，训练装坏也不影响已能用的翻唱。
# ============================================================

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

function Refresh-Path {
    $env:Path = [Environment]::GetEnvironmentVariable("Path", "Machine") + ";" +
                [Environment]::GetEnvironmentVariable("Path", "User")
}
function Step($n, $msg) { Write-Host "`n=== [$n/4] $msg ===" -ForegroundColor Cyan }

$AppDir = "training\Applio"

# ---------- 1. git ----------
Step 1 "检查 git（用于下载训练内核）"
if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    if (-not (Get-Command winget -ErrorAction SilentlyContinue)) {
        throw "没有 git 也没有 winget。请先手动装 Git（https://git-scm.com），再双击「第3步-安装训练.bat」。"
    }
    Write-Host "未找到 git，正在用 winget 自动安装..." -ForegroundColor Yellow
    winget install -e --id Git.Git --silent --accept-source-agreements --accept-package-agreements
    Refresh-Path
    if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
        throw "git 装完但本窗口还看不到它。请关掉窗口重新双击「第3步-安装训练.bat」。"
    }
}
Write-Host "git 就绪" -ForegroundColor Green

# 联网探测：huggingface 连不上就让 Applio 走国内镜像
try { Invoke-WebRequest -Uri "https://huggingface.co" -Method Head -TimeoutSec 8 -UseBasicParsing | Out-Null }
catch {
    Write-Host "huggingface.co 连不上，训练内核下模型改走 hf-mirror.com" -ForegroundColor Yellow
    $env:HF_ENDPOINT = "https://hf-mirror.com"
}

# ---------- 2. clone Applio ----------
Step 2 "下载训练内核 Applio（到 $AppDir）"
New-Item -ItemType Directory -Force -Path "training" | Out-Null
if (-not (Test-Path "$AppDir\core.py")) {
    git clone --depth 1 https://github.com/IAHispano/Applio "$AppDir"
} else {
    Write-Host "已存在，跳过 clone" -ForegroundColor Green
}
if (-not (Test-Path "$AppDir\core.py")) {
    throw "clone 失败，没看到 $AppDir\core.py。检查网络后重双击「第3步-安装训练.bat」。"
}

# ---------- 3. Applio 独立环境 ----------
Step 3 "安装 Applio 独立环境（约 3-5GB，最久的一步，耐心等）"
# Applio 自带 run-install.bat，会在 training\Applio\env 里建它自己的 Python 与依赖，
# 与我们翻唱用的 .venv 互不干扰。core/train.py 会自动找 env\python.exe。
Push-Location $AppDir
try {
    if (Test-Path "env\python.exe") {
        Write-Host "Applio 环境已存在，跳过" -ForegroundColor Green
    } elseif (Test-Path "run-install.bat") {
        cmd /c "run-install.bat"
    } else {
        throw "没找到 Applio 的 run-install.bat，Applio 结构可能有变。把本步报错发我处理。"
    }
} finally { Pop-Location }

if (-not (Test-Path "$AppDir\env\python.exe")) {
    throw "Applio 环境没建成功（缺 env\python.exe）。把上面的报错发我。"
}
Write-Host "Applio 环境就绪" -ForegroundColor Green

# ---------- 4. 预训练权重 ----------
Step 4 "下载预训练权重与嵌入器（RMVPE / HuBERT / 预训练底模）"
Push-Location $AppDir
try {
    # Applio 用 prerequisites 模式一次性拉齐训练所需权重；失败也不致命（首次训练会补下）
    try { & "env\python.exe" core.py prerequisites }
    catch { Write-Host "预下载没全部成功，没关系，首次训练时会自动补下缺的。" -ForegroundColor Yellow }
} finally { Pop-Location }

Write-Host ""
Write-Host "================================================" -ForegroundColor Green
Write-Host " 训练功能安装完成！" -ForegroundColor Green
Write-Host " 回到「第2步-开始翻唱.bat」打开的网页，切到第 3 个标签「训练音色」，" -ForegroundColor Green
Write-Host " 填音色名、上传演唱会/清唱素材，点『准备数据』→『开始训练』即可。" -ForegroundColor Green
Write-Host "================================================" -ForegroundColor Green
