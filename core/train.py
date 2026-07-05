"""训练自己的歌手音色 —— 数据准备 + RVC 训练内核封装。

设计要点（和翻唱链路一致的哲学：能复用绝不重写，重依赖彻底隔离）：

- 数据准备（抽音轨 + 人声分离 + 切片汇总）在**主环境**做，复用 core/separate.py。
- 真正的模型训练交给成熟内核 **Applio**（`python core.py preprocess/extract/train/index`
  四步管线），它 clone 在 `training/Applio/`，且跑在**自己独立的 venv** 里——
  训练依赖再重也碰不到已跑通的翻唱环境。core/train.py 只负责按真实命令编排、
  把进度转成中文、并把训练产物 .pth/.index 自动搬进 models/ 让翻唱页直接可选。

只有"训练"这步需要 CUDA；数据准备是轻量 CPU 活，Mac 也能做（用于界面联调）。
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ROOT / "datasets"          # 每个音色一个子目录：datasets/<名>/（切好的人声 wav）
MODELS = ROOT / "models"              # 训练产物落这里，和下载的社区模型并列
TRAINING_DIR = ROOT / "training"      # 训练内核与其独立环境
APPLIO_DIR = TRAINING_DIR / "Applio"  # clone 下来的 Applio（含 core.py）

# 抽音轨支持的容器（视频也行，ffmpeg 负责解码取音频）
MEDIA_EXTS = {".mp3", ".wav", ".flac", ".m4a", ".ogg", ".aac", ".wma",
              ".mp4", ".mkv", ".mov", ".avi", ".webm", ".flv", ".ts"}


def log(msg):
    """统一带前缀打印，flush 保证被上层 job 日志实时捕获。"""
    print(f"[训练] {msg}", flush=True)


# --------------------------------------------------------------------------
# 训练内核定位（Applio + 它的独立 python）
# --------------------------------------------------------------------------
def _training_python():
    """找训练专用 venv 的 python；找不到返回 None（说明还没装训练功能）。

    优先级：环境变量覆盖 > Applio 自带 env/.venv。允许用户用 STARCOVER_TRAIN_PYTHON
    指定任意解释器（比如复用某个已有的 RVC 环境）。
    """
    override = os.environ.get("STARCOVER_TRAIN_PYTHON")
    if override and Path(override).exists():
        return Path(override)
    candidates = [
        APPLIO_DIR / "env" / "python.exe",                 # Applio Windows 便携环境
        APPLIO_DIR / ".venv" / "Scripts" / "python.exe",   # 我们建的 venv(Windows)
        APPLIO_DIR / ".venv" / "bin" / "python",           # 我们建的 venv(POSIX)
        APPLIO_DIR / "env" / "bin" / "python",
    ]
    return next((p for p in candidates if p.exists()), None)


def training_available():
    """训练功能是否就绪：Applio 的 core.py 和它的 python 都在。"""
    return (APPLIO_DIR / "core.py").exists() and _training_python() is not None


def _require_kernel():
    if not (APPLIO_DIR / "core.py").exists():
        raise RuntimeError(
            "还没安装训练内核。请先双击「第3步-安装训练.bat」（会 clone Applio 并建独立环境）。"
        )
    py = _training_python()
    if py is None:
        raise RuntimeError(
            "训练内核在，但没找到它的 python 环境。重跑「第3步-安装训练.bat」，"
            "或用环境变量 STARCOVER_TRAIN_PYTHON 指定一个 RVC 环境的 python。"
        )
    return py


def _run_applio(py, subcmd, args):
    """跑一步 Applio 命令。cwd 设为 APPLIO_DIR（它内部用相对路径找 logs / 预训练权重）。
    不捕获 stdout —— 让 Applio 的实时进度直接流进我们的 job 日志。"""
    cmd = [str(py), "core.py", subcmd, *[str(a) for a in args]]
    log(f"→ 执行 {subcmd}：{' '.join(cmd)}")
    r = subprocess.run(cmd, cwd=str(APPLIO_DIR))
    if r.returncode != 0:
        raise RuntimeError(f"Applio {subcmd} 失败（退出码 {r.returncode}）")


# --------------------------------------------------------------------------
# 第一步：数据准备（复用翻唱链路的人声分离）
# --------------------------------------------------------------------------
def prepare_dataset(sources, dataset_name, extract_vocals=True):
    """把上传的音/视频整理成干净人声数据集：抽音轨 →（可选）分离人声 → 汇总到 datasets/<名>/。

    sources        : 音视频文件路径列表（演唱会视频、清唱录音等）。
    extract_vocals : True=用 BS-Roformer 分离出纯人声（演唱会/带伴奏素材必须开）；
                     False=素材本身已是干净清唱，直接重采样收编。
    返回数据集目录 Path。
    """
    import librosa
    import soundfile as sf

    dataset_dir = DATASETS / _safe_name(dataset_name)
    dataset_dir.mkdir(parents=True, exist_ok=True)
    work = dataset_dir / "_stems"
    work.mkdir(exist_ok=True)

    sources = [Path(s) for s in sources]
    if not sources:
        raise RuntimeError("没有任何素材文件")

    kept = 0
    for i, src in enumerate(sources, 1):
        if not src.exists():
            log(f"跳过不存在的文件：{src}")
            continue
        log(f"处理素材 {i}/{len(sources)}：{src.name}")
        if extract_vocals:
            # 复用翻唱链路的分离；separate 内部会用 ffmpeg 解码，视频也能直接吃
            from core.separate import separate
            vocals, _ = separate(src, work)
            audio_path = vocals
        else:
            audio_path = src
        # 统一转单声道 44.1k wav（Applio preprocess 会再重采样到目标 sr，这里只做归一格式）
        y, _ = librosa.load(str(audio_path), sr=44100, mono=True)
        out = dataset_dir / f"{src.stem}.wav"
        sf.write(str(out), y, 44100)
        kept += 1
        log(f"  ✓ 已收编人声：{out.name}")

    # 清掉中间 stems，只留干净人声
    shutil.rmtree(work, ignore_errors=True)
    if kept == 0:
        raise RuntimeError("没能从素材里得到任何人声，检查素材是否可解码。")

    total_sec = _dataset_seconds(dataset_dir)
    log(f"数据集就绪：{dataset_dir}（{kept} 个片段，约 {total_sec/60:.1f} 分钟人声）")
    if total_sec < 10 * 60:
        log(f"⚠️ 素材偏少（建议 20-40 分钟干净人声）。现在也能训，但音色相似度可能打折。")
    return dataset_dir


# --------------------------------------------------------------------------
# 第二步：训练（Applio 四步管线）
# --------------------------------------------------------------------------
def train_model(dataset_name, epochs=300, sample_rate=40000, f0_method="rmvpe",
                embedder_model="chinese-hubert-base", batch_size=8,
                save_every_epoch=50, gpu="0", cut_preprocess="Automatic"):
    """对 datasets/<名>/ 训练一个 RVC v2 音色模型，产物自动进 models/。

    默认值按"华语歌手、40k、RMVPE"调好；embedder 用 chinese-hubert-base 咬字更准。
    训完把最终 .pth/.index 复制成 models/<名>.pth / models/<名>.index，翻唱页即刻可选。
    """
    py = _require_kernel()
    name = _safe_name(dataset_name)
    dataset_dir = DATASETS / name
    if not dataset_dir.exists() or not any(dataset_dir.glob("*.wav")):
        raise RuntimeError(f"数据集为空：{dataset_dir}。先在训练页上传素材做数据准备。")

    log(f"开始训练「{name}」：{epochs} 轮 / {sample_rate//1000}k / {f0_method} / {embedder_model}")

    # ① 预处理：切片、去静音、重采样到目标采样率
    _run_applio(py, "preprocess", [
        "--model_name", name,
        "--dataset_path", str(dataset_dir.resolve()),
        "--sample_rate", sample_rate,
        "--cpu_cores", os.cpu_count() or 4,
        "--cut_preprocess", cut_preprocess,
    ])

    # ② 特征提取：内容特征(embedder) + 音高(f0)
    _run_applio(py, "extract", [
        "--model_name", name,
        "--sample_rate", sample_rate,
        "--f0_method", f0_method,
        "--embedder_model", embedder_model,
        "--include_mutes", 2,
        "--gpu", gpu,
    ])

    # ③ 训练：GAN 主循环（最吃 GPU 的一步）
    _run_applio(py, "train", [
        "--model_name", name,
        "--sample_rate", sample_rate,
        "--total_epoch", epochs,
        "--batch_size", batch_size,
        "--save_every_epoch", save_every_epoch,
        "--gpu", gpu,
        "--pretrained", "True",
        "--overtraining_detector", "True",
    ])

    # ④ 建检索索引：显著提升音色相似度
    _run_applio(py, "index", ["--model_name", name])

    # 产物搬进 models/，接上翻唱流程
    pth, index = _collect_outputs(name)
    log(f"✅ 训练完成！音色「{name}」已加入歌手列表：")
    log(f"   {pth.name}" + (f" + {index.name}" if index else "（无 index，相似度略低）"))
    log(f"   去「单歌手翻唱」页选它试唱一首吧。")
    return pth, index


def _collect_outputs(name):
    """从 Applio logs/<name>/ 里挑出可用于推理的 .pth 与 .index，复制进 models/。"""
    logs = APPLIO_DIR / "logs" / name
    if not logs.exists():
        raise RuntimeError(f"没找到训练输出目录：{logs}")

    # 排除训练中间态 G_/D_ 检查点，只要 save_every_weights 导出的推理权重，取 epoch 最大的
    weights = [p for p in logs.glob("*.pth")
               if not p.name.startswith(("G_", "D_"))]
    if not weights:
        raise RuntimeError(f"{logs} 里没有可用的推理权重（.pth）。训练可能未正常完成。")
    weights.sort(key=lambda p: (_epoch_of(p), p.stat().st_mtime))
    best = weights[-1]

    indexes = [p for p in logs.glob("*.index")]
    indexes.sort(key=lambda p: p.stat().st_size)  # 取最大的 added_*.index
    best_index = indexes[-1] if indexes else None

    MODELS.mkdir(parents=True, exist_ok=True)
    dst_pth = MODELS / f"{name}.pth"
    shutil.copy(best, dst_pth)
    dst_index = None
    if best_index:
        dst_index = MODELS / f"{name}.index"
        shutil.copy(best_index, dst_index)
    return dst_pth, dst_index


# --------------------------------------------------------------------------
# 小工具
# --------------------------------------------------------------------------
def _safe_name(name):
    """把音色名清成安全的文件/目录名（去路径分隔与空白）。"""
    stem = Path(str(name)).stem.strip()
    stem = "".join(c for c in stem if c not in '\\/:*?"<>|').strip()
    return stem or "myvoice"


def _epoch_of(path):
    """从 Applio 权重名里抠出 epoch 数（形如 name_300e_12345s.pth）；抠不到给 0。"""
    import re
    m = re.search(r"_(\d+)e_", path.name)
    return int(m.group(1)) if m else 0


def _dataset_seconds(dataset_dir):
    import soundfile as sf
    total = 0.0
    for wav in dataset_dir.glob("*.wav"):
        try:
            info = sf.info(str(wav))
            total += info.frames / info.samplerate
        except Exception:
            pass
    return total
