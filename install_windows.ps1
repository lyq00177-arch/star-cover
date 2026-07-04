# ============================================================
# star-cover · Windows 全自动环境安装
# 不要直接运行本文件，双击「第1步-安装.bat」即可。
# 自动完成：Python 3.10 → ffmpeg → 虚拟环境 → CUDA torch
#          → fairseq 预编译包 → 其余依赖 → 周杰伦模型 → 自检
# 可重复运行：中途断网/失败后再双击一次，会接着装。
# ============================================================

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

function Refresh-Path {
    $env:Path = [Environment]::GetEnvironmentVariable("Path", "Machine") + ";" +
                [Environment]::GetEnvironmentVariable("Path", "User")
}

function Step($n, $msg) { Write-Host "`n=== [$n/7] $msg ===" -ForegroundColor Cyan }

function Need-Winget {
    if (-not (Get-Command winget -ErrorAction SilentlyContinue)) {
        throw "这台电脑没有 winget（一般是 Windows 10 版本太老）。请先去微软商店装 '应用安装程序'，或手动装 Python 3.10.11（python.org，勾选 Add to PATH）和 ffmpeg，再重新双击「第1步-安装.bat」。"
    }
}

function Find-Py310 {
    foreach ($cand in @("py -3.10", "python")) {
        try {
            $v = Invoke-Expression "$cand --version" 2>$null
            if ($v -match "3\.10\.") { return $cand }
        } catch {}
    }
    return $null
}

# ---------- 1. Python 3.10 ----------
Step 1 "检查 Python 3.10"
$py310 = Find-Py310
if (-not $py310) {
    Need-Winget
    Write-Host "未找到 Python 3.10，正在用 winget 自动安装（约 30MB）..." -ForegroundColor Yellow
    winget install -e --id Python.Python.3.10 --silent --accept-source-agreements --accept-package-agreements
    Refresh-Path
    $py310 = Find-Py310
    if (-not $py310) {
        throw "Python 3.10 自动安装失败。请去 python.org 手动下载 3.10.11 版安装（勾选 Add to PATH），装完重新双击「第1步-安装.bat」。"
    }
}
Write-Host "Python 3.10 就绪：$py310" -ForegroundColor Green

# ---------- 2. ffmpeg ----------
Step 2 "检查 ffmpeg"
if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
    Need-Winget
    Write-Host "未找到 ffmpeg，正在用 winget 自动安装..." -ForegroundColor Yellow
    winget install -e --id Gyan.FFmpeg --silent --accept-source-agreements --accept-package-agreements
    Refresh-Path
}
if (Get-Command ffmpeg -ErrorAction SilentlyContinue) {
    Write-Host "ffmpeg 就绪" -ForegroundColor Green
} else {
    Write-Host "⚠️ ffmpeg 刚装完但本窗口还看不到它，请等本安装跑完后，重新双击「第1步-安装.bat」一次。" -ForegroundColor Yellow
}

# ---------- 3. 虚拟环境 ----------
Step 3 "创建虚拟环境 (.venv)"
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Invoke-Expression "$py310 -m venv .venv"
}
$VPY = ".\.venv\Scripts\python.exe"
& $VPY -m pip install --upgrade pip --quiet
Write-Host "虚拟环境就绪" -ForegroundColor Green

# ---------- 4. CUDA 版 PyTorch ----------
Step 4 "安装 CUDA 版 PyTorch（约 2.5GB，最久的一步，耐心等）"
& $VPY -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121

# ---------- 5. fairseq 预编译包 ----------
# fairseq 官方没有 Windows 安装包，直接 pip 装会现场编译然后报错。
# 这里用社区预编译好的 wheel（RVC 圈通用做法）。
Step 5 "安装 fairseq（预编译包，绕过编译坑）"
$installed = & $VPY -m pip show fairseq 2>$null
if (-not $installed) {
    $hfOk = $true
    try { Invoke-WebRequest -Uri "https://huggingface.co" -Method Head -TimeoutSec 8 -UseBasicParsing | Out-Null }
    catch { $hfOk = $false }
    $base = "https://huggingface.co"
    if (-not $hfOk) {
        Write-Host "huggingface.co 连不上，改用国内镜像 hf-mirror.com" -ForegroundColor Yellow
        $env:HF_ENDPOINT = "https://hf-mirror.com"   # 让第 7 步下模型也走镜像
        $base = "https://hf-mirror.com"
    }
    $whl = "$base/Jmica/rvc/resolve/01b388e059df1218a5a7b48b91305b2e06fed030/fairseq-0.12.2-cp310-cp310-win_amd64.whl"
    & $VPY -m pip install $whl
}
Write-Host "fairseq 就绪" -ForegroundColor Green

# ---------- 6. 其余依赖 ----------
Step 6 "安装其余依赖（分离/转换/分句等，约 1-2GB）"
& $VPY -m pip install -r requirements.txt

# ---------- 7. 下载歌手模型 + 自检 ----------
Step 7 "下载周杰伦模型 + 环境自检"
& $VPY download_models.py
& $VPY check_env.py

Write-Host ""
Write-Host "================================================" -ForegroundColor Green
Write-Host " 安装完成！上面若显示 'CUDA 可用: True' 就全部就绪。" -ForegroundColor Green
Write-Host " 下一步：把歌曲文件放进 input 文件夹，" -ForegroundColor Green
Write-Host " 然后双击「第2步-开始翻唱.bat」。" -ForegroundColor Green
Write-Host "================================================" -ForegroundColor Green
