"""Custom local web UI for star-cover."""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
import uuid
from copy import deepcopy
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel


ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "input"
MODELS = ROOT / "models"
OUTPUT = ROOT / "output"
TMP = ROOT / "tmp"
DATASETS = ROOT / "datasets"          # 训练素材：datasets/<音色名>/（raw/ 放原始素材，*.wav 为切好的人声）
PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
AUDIO_EXTS = {".mp3", ".wav", ".flac", ".m4a", ".ogg", ".aac", ".wma"}
MEDIA_EXTS = AUDIO_EXTS | {".mp4", ".mkv", ".mov", ".avi", ".webm", ".flv", ".ts"}
JOBS: dict[str, dict] = {}
JOBS_LOCK = threading.Lock()


def ensure_dirs():
    for path in (INPUT, MODELS, OUTPUT, TMP, DATASETS):
        path.mkdir(parents=True, exist_ok=True)


def safe_filename(name):
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", str(name)).strip(" .")
    return cleaned or "star-cover"


def command_env():
    env = os.environ.copy()
    ffmpeg_bin = ROOT / "tools" / "ffmpeg" / "bin"
    if (ffmpeg_bin / "ffmpeg.exe").exists():
        env["PATH"] = str(ffmpeg_bin) + os.pathsep + env.get("PATH", "")
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    return env


def audio_names():
    ensure_dirs()
    return sorted(p.name for p in INPUT.iterdir() if p.suffix.lower() in AUDIO_EXTS)


def model_names():
    ensure_dirs()
    return sorted(p.name for p in MODELS.glob("*.pth"))


def plan_names():
    ensure_dirs()
    return sorted(p.name for p in OUTPUT.glob("*_plan.json"))


def output_names():
    ensure_dirs()
    return sorted(p.name for p in OUTPUT.iterdir() if p.is_file())


def dataset_raw_dir(name):
    """某音色的原始素材目录 datasets/<名>/raw/（上传的音视频落这里）。"""
    d = DATASETS / safe_filename(name) / "raw"
    d.mkdir(parents=True, exist_ok=True)
    return d


def dataset_infos():
    """列出所有训练素材集及其状态，供前端展示与选择。

    raw = 已上传但还没准备的素材数；clips = 已切好的人声 wav 数（>0 才能训练）。
    """
    ensure_dirs()
    infos = []
    for d in sorted(p for p in DATASETS.iterdir() if p.is_dir()):
        raw = d / "raw"
        raw_count = len([p for p in raw.iterdir() if p.suffix.lower() in MEDIA_EXTS]) if raw.exists() else 0
        clips = list(d.glob("*.wav"))
        infos.append({"name": d.name, "raw": raw_count, "clips": len(clips), "ready": bool(clips)})
    return infos


def train_ready():
    """训练内核（Applio + 独立环境）是否已装好。未装时前端引导跑第3步。"""
    try:
        from core.train import training_available
        return bool(training_available())
    except Exception:
        return False


def model_path(name):
    path = MODELS / Path(str(name)).name
    if not path.exists():
        raise ValueError(f"找不到模型：{name}")
    return path


def index_for(path):
    path = Path(path)
    exact = path.with_suffix(".index")
    if exact.exists():
        return exact
    loose = sorted(p for p in MODELS.glob("*.index") if path.stem.lower() in p.name.lower())
    return loose[0] if loose else None


def model_label(name):
    stem = Path(str(name)).stem
    return stem.replace("_", " ").replace("-", " ").strip()


def model_initial(name):
    label = model_label(name)
    return (label[:1] or "声").upper()


def model_color(name):
    palette = ["#5f8cff", "#ff4d86", "#64d88e", "#b56bff", "#ffd061", "#ff8b55", "#54d7d9", "#9477ff"]
    return palette[sum(ord(ch) for ch in str(name)) % len(palette)]


def song_path(name):
    path = INPUT / Path(str(name)).name
    if not path.exists():
        raise ValueError(f"找不到歌曲：{name}")
    return path


def detect_device_label():
    try:
        import torch

        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            if "3080" in name:
                return "RTX 3080 Ti"
            return name
    except Exception:
        pass
    return "local"


def start_job(kind, args, result=None):
    job_id = uuid.uuid4().hex[:12]
    job = {
        "id": job_id,
        "kind": kind,
        "status": "running",
        "logs": [],
        "result": result or {},
        "error": None,
        "started_at": time.time(),
    }
    with JOBS_LOCK:
        JOBS[job_id] = job
    thread = threading.Thread(target=_run_job, args=(job_id, args), daemon=True)
    thread.start()
    return job_id


def _append_job_log(job_id, text):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return
        for line in str(text).splitlines():
            job["logs"].append(line)
        if len(job["logs"]) > 800:
            del job["logs"][:-800]


def _run_job(job_id, args):
    try:
        process = subprocess.Popen(
            [str(PYTHON), "-u", *args],
            cwd=str(ROOT),
            env=command_env(),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            _append_job_log(job_id, line.rstrip())
        code = process.wait()
        with JOBS_LOCK:
            job = JOBS[job_id]
            if code == 0:
                job["status"] = "done"
            else:
                job["status"] = "error"
                job["error"] = f"程序退出码：{code}"
    except Exception as exc:
        with JOBS_LOCK:
            job = JOBS[job_id]
            job["status"] = "error"
            job["error"] = str(exc)


def plan_to_rows(plan):
    rows = []
    default_model = Path(str(plan.get("default_model") or "")).name
    for pos, seg in enumerate(plan.get("segments", []), 1):
        current_model = Path(str(seg.get("model") or default_model)).name
        rows.append(
            {
                "no": pos,
                "start": float(seg.get("start") or 0),
                "end": float(seg.get("end") or 0),
                "text": str(seg.get("text") or ""),
                "model": current_model,
                "transpose": int(float(seg.get("transpose") or 0)),
                "enabled": True,
            }
        )
    return rows


def rows_to_plan(plan, rows):
    new_plan = deepcopy(plan)
    segments = []
    for row in rows:
        if not row.get("enabled", True):
            continue
        mp = model_path(row.get("model"))
        idx = index_for(mp)
        segments.append(
            {
                "index": int(row.get("no") or len(segments) + 1) - 1,
                "start": round(float(row.get("start") or 0), 2),
                "end": round(float(row.get("end") or 0), 2),
                "text": str(row.get("text") or ""),
                "model": str(mp),
                "index_file": str(idx) if idx else "",
                "transpose": int(float(row.get("transpose") or 0)),
            }
        )
    if not segments:
        raise ValueError("没有启用任何句子")
    new_plan["segments"] = segments
    first_model = model_path(rows[0].get("model")) if rows else None
    if first_model:
        new_plan["default_model"] = str(first_model)
        idx = index_for(first_model)
        new_plan["default_index"] = str(idx) if idx else ""
    return new_plan


def load_plan_by_name(name):
    path = OUTPUT / Path(str(name)).name
    if not path.exists():
        raise ValueError(f"找不到方案：{name}")
    plan = json.loads(path.read_text(encoding="utf-8"))
    return {"name": path.name, "plan": plan, "rows": plan_to_rows(plan)}


class SingleRequest(BaseModel):
    song: str
    model: str
    transpose: int = 0
    f0method: str = "rmvpe"
    vocalGain: float = 1.5
    instGain: float = -1.0


class GeneratePlanRequest(BaseModel):
    song: str
    model: str
    whisper: str = "medium"
    language: str = ""


class RenderPlanRequest(BaseModel):
    plan: dict
    rows: list[dict]
    f0method: str = "rmvpe"
    vocalGain: float = 1.5
    instGain: float = -1.0


class PrepareRequest(BaseModel):
    name: str
    cleanVocals: bool = False   # 素材已是干净清唱时置 True，跳过 BS-Roformer 分离


class TrainRequest(BaseModel):
    name: str
    epochs: int = 300
    sampleRate: int = 40000
    f0method: str = "rmvpe"
    embedder: str = "chinese-hubert-base"
    batchSize: int = 8
    cleanVocals: bool = False   # 高级项：素材已是干净清唱时置 True，跳过人声分离


ensure_dirs()
app = FastAPI(title="star-cover")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/output", StaticFiles(directory=str(OUTPUT)), name="output")


# 浏览器上传训练素材需要 python-multipart。缺它时**不注册**上传路由（否则 FastAPI
# 会在启动时报错，连累已跑通的翻唱界面）；前端据 uploadReady 改用"放进文件夹"兜底。
try:
    from fastapi import File, Form, UploadFile

    @app.post("/api/train/upload")
    async def train_upload(name: str = Form(...), files: list[UploadFile] = File(...)):
        if not (name or "").strip():
            raise HTTPException(status_code=400, detail="请先填音色名")
        raw = dataset_raw_dir(safe_filename(name).strip())
        saved = []
        for up in files:
            dest = raw / safe_filename(Path(up.filename).name)
            with open(dest, "wb") as f:
                while chunk := await up.read(1 << 20):  # 1MB 一块，流式写盘，大视频也不吃内存
                    f.write(chunk)
            saved.append(dest.name)
        return {"saved": saved, "dataset": raw.parent.name}

    UPLOAD_READY = True
except Exception:
    UPLOAD_READY = False


@app.get("/", response_class=HTMLResponse)
def index():
    return HTML


@app.get("/api/state")
def state():
    models = [
        {"name": name, "label": model_label(name), "initial": model_initial(name), "color": model_color(name)}
        for name in model_names()
    ]
    return {
        "songs": audio_names(),
        "models": models,
        "plans": plan_names(),
        "outputs": output_names(),
        "device": detect_device_label(),
        "datasets": dataset_infos(),
        "trainReady": train_ready(),
        "uploadReady": UPLOAD_READY,
    }


@app.post("/api/single")
def single(req: SingleRequest):
    song = song_path(req.song)
    mp = model_path(req.model)
    idx = index_for(mp)
    out = OUTPUT / f"{safe_filename(song.stem)}_{safe_filename(mp.stem)}_{datetime.now():%Y%m%d_%H%M%S}_cover.wav"
    args = [
        "cli_phase1.py",
        "--song",
        str(song),
        "--model",
        str(mp),
        "--transpose",
        str(req.transpose),
        "--f0method",
        req.f0method,
        "--out",
        str(out),
        "--vocal-gain-db",
        str(req.vocalGain),
        "--inst-gain-db",
        str(req.instGain),
    ]
    if idx:
        args += ["--index", str(idx)]
    job_id = start_job("single", args, {"output": out.name})
    return {"job": job_id}


@app.post("/api/models/download-extra")
def download_extra_models():
    job_id = start_job("models", ["download_extra_models.py"])
    return {"job": job_id}


@app.post("/api/group/generate")
def generate_plan(req: GeneratePlanRequest):
    song = song_path(req.song)
    mp = model_path(req.model)
    idx = index_for(mp)
    out = OUTPUT / f"{safe_filename(song.stem)}_{datetime.now():%Y%m%d_%H%M%S}_plan.json"
    args = [
        "cli_phase2.py",
        "transcribe",
        "--song",
        str(song),
        "--model",
        str(mp),
        "--whisper",
        req.whisper,
        "--out",
        str(out),
    ]
    if idx:
        args += ["--index", str(idx)]
    if req.language:
        args += ["--lang", req.language]
    job_id = start_job("plan", args, {"plan": out.name})
    return {"job": job_id}


@app.get("/api/plan")
def get_plan(name: str):
    try:
        return load_plan_by_name(name)
    except Exception as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/group/render")
def render_plan(req: RenderPlanRequest):
    try:
        plan = rows_to_plan(req.plan, req.rows)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    stem = safe_filename(Path(str(plan.get("song", "song"))).stem)
    edited = OUTPUT / f"{stem}_{datetime.now():%Y%m%d_%H%M%S}_edited_plan.json"
    out = OUTPUT / f"{stem}_{datetime.now():%Y%m%d_%H%M%S}_群星版.wav"
    edited.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    args = [
        "cli_phase2.py",
        "render",
        "--plan",
        str(edited),
        "--f0method",
        req.f0method,
        "--out",
        str(out),
        "--vocal-gain-db",
        str(req.vocalGain),
        "--inst-gain-db",
        str(req.instGain),
    ]
    job_id = start_job("render", args, {"output": out.name, "plan": edited.name})
    return {"job": job_id, "plan": edited.name}


@app.post("/api/train/prepare")
def train_prepare(req: PrepareRequest):
    if not (req.name or "").strip():
        raise HTTPException(status_code=400, detail="请先填音色名")
    name = safe_filename(req.name).strip()
    raw = dataset_raw_dir(name)
    if not any(p.suffix.lower() in MEDIA_EXTS for p in raw.iterdir()):
        raise HTTPException(status_code=400, detail=f"datasets/{name}/raw 里还没有素材，先上传或放入音视频文件")
    args = ["cli_train.py", "prepare", "--name", name, "--src-dir", str(raw)]
    if req.cleanVocals:
        args.append("--clean-vocals")
    job_id = start_job("dataset", args, {"dataset": name})
    return {"job": job_id}


@app.post("/api/train/start")
def train_start(req: TrainRequest):
    if not train_ready():
        raise HTTPException(status_code=400, detail="训练内核未安装，请先双击「第3步-安装训练.bat」")
    if not (req.name or "").strip():
        raise HTTPException(status_code=400, detail="请先填音色名")
    name = safe_filename(req.name).strip()
    ds = DATASETS / name
    if not ds.exists() or not any(ds.glob("*.wav")):
        raise HTTPException(status_code=400, detail=f"数据集 {name} 还没准备好（没有切好的人声），先点『准备数据』")
    args = [
        "cli_train.py", "train",
        "--name", name,
        "--epochs", str(req.epochs),
        "--sample-rate", str(req.sampleRate),
        "--f0method", req.f0method,
        "--embedder", req.embedder,
        "--batch-size", str(req.batchSize),
    ]
    job_id = start_job("train", args, {"dataset": name})
    return {"job": job_id}


@app.post("/api/train/run")
def train_run(req: TrainRequest):
    """一条龙：准备数据 + 训练，一个任务连着做完（网页「开始训练」大按钮走这条）。"""
    if not train_ready():
        raise HTTPException(status_code=400, detail="训练内核未安装，请先双击「第3步-安装训练.bat」")
    if not (req.name or "").strip():
        raise HTTPException(status_code=400, detail="请先给这个声音起个名字")
    name = safe_filename(req.name).strip()
    raw = dataset_raw_dir(name)
    if not any(p.suffix.lower() in MEDIA_EXTS for p in raw.iterdir()):
        raise HTTPException(status_code=400, detail="还没有素材：先把演唱会视频/录音拖进上传框")
    args = [
        "cli_train.py", "auto",
        "--name", name,
        "--src-dir", str(raw),
        "--epochs", str(req.epochs),
        "--sample-rate", str(req.sampleRate),
        "--f0method", req.f0method,
        "--embedder", req.embedder,
        "--batch-size", str(req.batchSize),
    ]
    if req.cleanVocals:
        args.append("--clean-vocals")
    job_id = start_job("train", args, {"dataset": name})
    return {"job": job_id}


@app.post("/api/train/open-folder")
def train_open_folder(req: PrepareRequest):
    """在用户机器上弹出该音色的 raw 素材文件夹（本地工具专属便利）。"""
    if not (req.name or "").strip():
        raise HTTPException(status_code=400, detail="请先填音色名")
    raw = dataset_raw_dir(safe_filename(req.name).strip())
    try:
        if os.name == "nt":
            os.startfile(str(raw))  # noqa: S606 - 本地打开文件夹
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(raw)])
        else:
            subprocess.Popen(["xdg-open", str(raw)])
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    return {"path": str(raw)}


@app.get("/api/job/{job_id}")
def job_status(job_id: str):
    with JOBS_LOCK:
        job = deepcopy(JOBS.get(job_id))
    if not job:
        raise HTTPException(status_code=404, detail="job not found")
    if job["kind"] == "plan" and job["status"] == "done":
        try:
            job["planData"] = load_plan_by_name(job["result"]["plan"])
        except Exception as exc:
            job["status"] = "error"
            job["error"] = str(exc)
    return job


HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>star-cover</title>
  <style>
    :root {
      --bg: #08070c;
      --panel: rgba(24, 22, 31, .78);
      --panel-2: rgba(18, 17, 24, .88);
      --line: rgba(255, 255, 255, .12);
      --line-strong: rgba(255, 89, 143, .62);
      --text: #f8f1f7;
      --muted: #9c93a4;
      --hot: #ff4f92;
      --hot-2: #ff7bad;
      --ok: #62e396;
      --shadow: 0 28px 80px rgba(0,0,0,.45), inset 0 1px 0 rgba(255,255,255,.05);
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      min-height: 100vh;
      background:
        radial-gradient(circle at 86% 7%, rgba(106, 27, 56, .38), transparent 32%),
        radial-gradient(circle at 8% 90%, rgba(255, 79, 146, .08), transparent 38%),
        linear-gradient(180deg, #09080d, #100b13 54%, #09070b);
      color: var(--text);
      font-family: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", "Microsoft YaHei", sans-serif;
      letter-spacing: 0;
    }
    body::before {
      content: "";
      position: fixed;
      inset: 0;
      pointer-events: none;
      background-image:
        radial-gradient(ellipse at center, rgba(255, 104, 151, .65) 0 35%, transparent 36%),
        radial-gradient(ellipse at center, rgba(255, 104, 151, .48) 0 35%, transparent 36%),
        radial-gradient(ellipse at center, rgba(255, 104, 151, .58) 0 35%, transparent 36%),
        radial-gradient(ellipse at center, rgba(255, 104, 151, .50) 0 35%, transparent 36%);
      background-size: 14px 7px, 12px 6px, 10px 5px, 13px 6px;
      background-position: 66% 23%, 82% 18%, 49% 29%, 18% 4%;
      background-repeat: no-repeat;
      filter: blur(.2px);
      opacity: .75;
    }
    button, input, select, textarea { font: inherit; }
    .shell { width: min(1180px, calc(100vw - 56px)); margin: 0 auto; padding: 20px 0 48px; position: relative; }
    .topbar { display: flex; align-items: center; justify-content: space-between; gap: 20px; }
    .brand { display: flex; align-items: baseline; gap: 14px; }
    .spark { color: var(--hot); font-size: 19px; transform: translateY(-2px); }
    .logo { font-size: 29px; font-weight: 760; letter-spacing: .5px; }
    .sub { color: #8d8297; font-size: 15px; }
    .status {
      display: flex; align-items: center; gap: 9px;
      padding: 9px 16px; border: 1px solid var(--line); border-radius: 999px;
      background: rgba(255,255,255,.035); color: #aaa1ae; font-size: 13px;
    }
    .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--ok); box-shadow: 0 0 18px var(--ok); }
    .hero { padding: 40px 0 28px; }
    h1 { font-family: Georgia, "Times New Roman", "Microsoft YaHei", serif; font-size: clamp(38px, 6vw, 72px); line-height: 1.06; margin: 0; font-weight: 500; }
    h1 span { color: var(--hot-2); text-shadow: 0 0 28px rgba(255, 79, 146, .2); }
    .lead { margin: 20px 0 0; max-width: 720px; color: #a8a0ad; font-size: 16px; line-height: 1.8; }
    .lead b { color: #fff; }
    .tabs { display: flex; gap: 28px; border-bottom: 1px solid rgba(255,255,255,.10); margin-top: 28px; }
    .tab {
      border: 0; color: #a99dab; background: transparent; padding: 0 4px 16px;
      cursor: pointer; position: relative; display: flex; align-items: center; gap: 10px;
    }
    .tab .num { border: 1px solid rgba(255,255,255,.18); border-radius: 6px; min-width: 22px; height: 18px; display: grid; place-items: center; font-size: 12px; }
    .tab.active { color: #fff; }
    .tab.active::after { content: ""; position: absolute; left: 0; right: 0; bottom: -1px; height: 2px; background: linear-gradient(90deg, var(--hot), transparent); }
    .tab.active .num { border-color: var(--hot); color: var(--hot); }
    .mode { display: none; padding-top: 24px; }
    .mode.active { display: block; }
    .grid-single { display: grid; grid-template-columns: minmax(0, 1fr) 340px; gap: 24px; align-items: start; }
    .panel {
      border: 1px solid var(--line);
      border-radius: 18px;
      background: linear-gradient(180deg, rgba(255,255,255,.045), rgba(255,255,255,.018)), var(--panel);
      box-shadow: var(--shadow);
      backdrop-filter: blur(18px);
    }
    .panel-pad { padding: 24px; }
    .eyebrow { color: #85808b; font-size: 12px; text-transform: uppercase; letter-spacing: 1.2px; display: flex; align-items: center; gap: 10px; margin-bottom: 18px; }
    .eyebrow::before { content: ""; width: 6px; height: 6px; border-radius: 50%; background: var(--hot); }
    .artist-grid { display: grid; grid-template-columns: repeat(3, minmax(130px, 1fr)); gap: 12px; }
    .artist-card {
      min-height: 118px; border: 1px solid rgba(255,255,255,.11); border-radius: 12px;
      background: rgba(255,255,255,.025); color: var(--text); cursor: pointer;
      display: flex; flex-direction: column; align-items: center; justify-content: center; gap: 9px;
      transition: border-color .15s ease, background .15s ease, transform .15s ease;
    }
    .artist-card:hover { border-color: rgba(255,79,146,.45); transform: translateY(-1px); }
    .artist-card.active { border-color: var(--hot); background: rgba(255,79,146,.09); box-shadow: 0 0 0 1px rgba(255,79,146,.18), 0 20px 55px rgba(255,79,146,.11); }
    .avatar { width: 42px; height: 42px; display: grid; place-items: center; border-radius: 12px; color: #fff; font-weight: 800; }
    .artist-name { font-size: 14px; }
    .artist-kind { color: #77717d; font-size: 11px; }
    .task-card { position: sticky; top: 18px; }
    .field { display: grid; gap: 7px; margin-bottom: 16px; }
    .label { color: #8d8490; font-size: 12px; }
    select, input[type="number"] {
      width: 100%; color: var(--text); border: 1px solid rgba(255,255,255,.12);
      background: rgba(0,0,0,.22); border-radius: 10px; padding: 11px 12px;
      outline: none;
    }
    select:focus, input:focus { border-color: rgba(255,79,146,.65); }
    .split { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
    .primary {
      width: 100%; border: 0; border-radius: 12px; color: white; cursor: pointer;
      padding: 14px 18px; background: linear-gradient(135deg, #ff4f92, #db2e72);
      box-shadow: 0 12px 38px rgba(255,79,146,.25); font-weight: 700;
    }
    .primary:disabled { opacity: .55; cursor: wait; }
    .ghost {
      border: 1px solid rgba(255,255,255,.13); border-radius: 10px; background: rgba(255,255,255,.035);
      color: #e8dde7; padding: 10px 13px; cursor: pointer;
    }
    .source-card { display: flex; justify-content: space-between; gap: 24px; align-items: center; }
    .song-id { display:flex; align-items:center; gap:18px; min-width: 0; }
    .song-badge { width:82px; height:82px; border-radius:16px; display:grid; place-items:center; background:linear-gradient(135deg,#ff4f92,#db2e72); font-size:34px; font-family: Georgia, serif; }
    .song-title { font-size:22px; font-weight:740; margin-bottom:5px; }
    .song-meta { color:#9c93a4; font-size:13px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
    .wave { margin-top:14px; display:flex; gap:3px; align-items:center; height:25px; }
    .wave i { display:block; width:3px; border-radius:4px; background:linear-gradient(#ff79ad,#81304f); height: calc(9px + var(--h) * 1px); }
    .group-actions { display:flex; gap:10px; flex-wrap:wrap; align-items:end; }
    .assign-bar { display:grid; grid-template-columns: 1.2fr .7fr .7fr .8fr auto auto auto; gap:10px; margin: 16px 0; align-items:end; }
    .segments { display:grid; gap:8px; max-height: 680px; overflow:auto; padding-right: 4px; }
    .segments::-webkit-scrollbar { width: 10px; }
    .segments::-webkit-scrollbar-thumb { background: rgba(255,255,255,.12); border-radius: 20px; }
    .seg {
      display:grid; grid-template-columns: 110px 42px minmax(180px,1fr) 220px 138px 52px;
      align-items:center; gap:12px; padding:12px 14px;
      border:1px solid rgba(255,255,255,.10); border-radius:12px; background:rgba(9,8,13,.44);
    }
    .seg.off { opacity: .48; }
    .time { color:#ffb0ce; font-family: ui-monospace, Consolas, monospace; font-size:12px; }
    .idx { color:#77717d; font-family: ui-monospace, Consolas, monospace; font-size:12px; }
    .lyric { font-size:15px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
    .stepper { display:flex; align-items:center; justify-content:flex-end; gap:10px; font-family: ui-monospace, Consolas, monospace; }
    .mini { width:28px; height:28px; border-radius:8px; border:1px solid rgba(255,255,255,.14); background:rgba(255,255,255,.035); color:#d9ccd8; cursor:pointer; }
    .pitch.pos { color:#7aeba7; }
    .pitch.neg { color:#ff8ab8; }
    .toggle { justify-self:end; width:20px; height:20px; accent-color: var(--hot); }
    .color-strip { display:flex; height:7px; overflow:hidden; border-radius:999px; margin: 4px 0 16px; background:rgba(255,255,255,.08); }
    .color-strip span { flex:1; }
    .render-row { display:grid; grid-template-columns: 1fr 1fr 1fr 190px; gap:10px; margin-top:18px; }
    .log {
      margin-top: 16px; min-height: 130px; max-height: 220px; overflow:auto; white-space:pre-wrap;
      color:#b9b0bc; background:rgba(0,0,0,.24); border:1px solid rgba(255,255,255,.09);
      border-radius:12px; padding:14px; font-family: ui-monospace, Consolas, monospace; font-size:12px;
    }
    audio { width:100%; margin-top:12px; }
    .result-link { color:#ff8dbc; display:inline-block; margin-top:12px; text-decoration:none; }
    .hint { color:#847b88; font-size:12px; line-height:1.65; margin-top:14px; }
    .hint b { color:#d8cdd6; }
    .dropzone { border:1.5px dashed rgba(255,255,255,.22); border-radius:14px; padding:30px 18px; text-align:center; cursor:pointer; transition:border-color .15s ease, background .15s ease; }
    .dropzone:hover { border-color:rgba(255,79,146,.5); }
    .dropzone.drag { border-color:var(--hot); background:rgba(255,79,146,.07); }
    .dz-big { font-size:16px; margin-bottom:7px; }
    .dz-sub { color:#847b88; font-size:12px; line-height:1.6; }
    .train-card { max-width: 640px; margin: 0 auto; }
    .train-step { display:grid; grid-template-columns: 40px 1fr; gap:16px; align-items:start; padding:18px 0; border-bottom:1px solid rgba(255,255,255,.07); }
    .train-step:last-of-type { border-bottom:0; }
    .step-no { width:34px; height:34px; border-radius:50%; display:grid; place-items:center; font-weight:800; color:#fff; background:linear-gradient(135deg,#ff4f92,#db2e72); box-shadow:0 8px 22px rgba(255,79,146,.28); }
    .step-body { min-width:0; }
    .step-title { font-size:16px; font-weight:680; margin-bottom:10px; }
    .train-input { width:100%; color:var(--text); border:1px solid rgba(255,255,255,.12); background:rgba(0,0,0,.22); border-radius:10px; padding:12px; outline:none; }
    .train-input:focus { border-color:rgba(255,79,146,.65); }
    #trainBtn { width:100%; }
    .advanced { margin:16px 0 4px; border-top:1px solid rgba(255,255,255,.07); padding-top:14px; }
    .advanced summary { cursor:pointer; color:#9c93a4; font-size:13px; list-style:none; user-select:none; }
    .advanced summary::-webkit-details-marker { display:none; }
    .advanced summary::before { content:"▸ "; }
    .advanced[open] summary::before { content:"▾ "; }
    @media (max-width: 980px) {
      .shell { width: min(100vw - 28px, 760px); }
      .grid-single { grid-template-columns: 1fr; }
      .artist-grid { grid-template-columns: repeat(2, minmax(120px, 1fr)); }
      .task-card { position: static; }
      .source-card { align-items: stretch; flex-direction: column; }
      .assign-bar, .render-row { grid-template-columns: 1fr 1fr; }
      .seg { grid-template-columns: 82px 34px 1fr; }
      .seg select, .seg .stepper, .seg .toggle { grid-column: span 1; }
    }
  </style>
</head>
<body>
  <main class="shell">
    <header class="topbar">
      <div class="brand"><span class="spark">✦</span><span class="logo">star-cover</span><span class="sub">群星翻唱工作站</span></div>
      <div class="status"><span class="dot"></span><span id="statusText">本地运行 · 离线</span></div>
    </header>

    <section class="hero">
      <h1>把任意一首歌，<br>换成<span>你想要的歌手</span>来唱</h1>
      <p class="lead">人声分离 → 音色转换 → 重新混音，全程在你自己的显卡上跑。还能让一首歌<b>每一句换一个歌手</b>，做出独一无二的群星合唱。</p>
      <div class="tabs">
        <button class="tab active" data-mode="single"><span class="num">1</span>单歌手翻唱</button>
        <button class="tab" data-mode="group"><span class="num">2</span>群星分句</button>
        <button class="tab" data-mode="train"><span class="num">3</span>训练音色</button>
      </div>
    </section>

    <section id="single" class="mode active">
      <div class="grid-single">
        <div class="panel panel-pad">
          <div class="eyebrow">选一位歌手 · 整首翻唱</div>
          <div id="artistGrid" class="artist-grid"></div>
        </div>
        <aside class="panel panel-pad task-card">
          <div class="eyebrow">本次任务</div>
          <div class="field"><span class="label">原曲</span><select id="singleSong"></select></div>
          <div class="split">
            <div class="field"><span class="label">变调</span><input id="singleTranspose" type="number" value="0" step="1"></div>
            <div class="field"><span class="label">F0</span><select id="singleF0"><option>rmvpe</option><option>crepe</option><option>pm</option></select></div>
          </div>
          <div class="split">
            <div class="field"><span class="label">人声 dB</span><input id="singleVocalGain" type="number" value="1.5" step=".5"></div>
            <div class="field"><span class="label">伴奏 dB</span><input id="singleInstGain" type="number" value="-1" step=".5"></div>
          </div>
          <button id="singleRun" class="primary">开始转换</button>
          <button id="downloadModels" class="ghost" style="width:100%; margin-top:10px">下载示例歌手包</button>
          <div id="singleResult"></div>
          <div id="singleLog" class="log"></div>
          <p class="hint">单歌手是最小闭环：先用它确认音质 OK，再去群星分句。</p>
        </aside>
      </div>
    </section>

    <section id="group" class="mode">
      <div class="panel panel-pad source-card">
        <div class="song-id">
          <div class="song-badge" id="songBadge">歌</div>
          <div>
            <div class="eyebrow">原曲 · Source</div>
            <div class="song-title" id="groupSongTitle">请选择歌曲</div>
            <div class="song-meta" id="groupSongMeta">input</div>
            <div class="wave" id="wave"></div>
          </div>
        </div>
        <div class="group-actions">
          <div class="field"><span class="label">原曲</span><select id="groupSong"></select></div>
          <div class="field"><span class="label">默认歌手</span><select id="groupDefaultModel"></select></div>
          <div class="field"><span class="label">Whisper</span><select id="whisper"><option>medium</option><option>small</option><option>large-v3</option></select></div>
          <button id="generatePlan" class="primary">重新分句</button>
        </div>
      </div>

      <div class="panel panel-pad" style="margin-top:18px">
        <div class="eyebrow"><span id="planTitle">逐句歌手编排 · Plan</span></div>
        <div class="group-actions" style="margin-bottom:12px">
          <div class="field"><span class="label">已有方案</span><select id="planSelect"></select></div>
          <button id="loadPlan" class="ghost">载入方案</button>
        </div>
        <div id="colorStrip" class="color-strip"></div>
        <div class="assign-bar">
          <div class="field"><span class="label">分配歌手</span><select id="assignModel"></select></div>
          <div class="field"><span class="label">从第几句</span><input id="rangeStart" type="number" value="1" step="1"></div>
          <div class="field"><span class="label">到第几句</span><input id="rangeEnd" type="number" value="1" step="1"></div>
          <div class="field"><span class="label">变调</span><input id="assignTranspose" type="number" value="0" step="1"></div>
          <button id="assignRange" class="ghost">应用范围</button>
          <button id="assignAll" class="ghost">应用全部</button>
          <button id="muteRange" class="ghost">静音范围</button>
        </div>
        <div id="segments" class="segments"></div>
        <div class="render-row">
          <div class="field"><span class="label">F0</span><select id="groupF0"><option>rmvpe</option><option>crepe</option><option>pm</option></select></div>
          <div class="field"><span class="label">人声 dB</span><input id="groupVocalGain" type="number" value="1.5" step=".5"></div>
          <div class="field"><span class="label">伴奏 dB</span><input id="groupInstGain" type="number" value="-1" step=".5"></div>
          <button id="renderPlan" class="primary">渲染群星版</button>
        </div>
        <div id="groupResult"></div>
        <div id="groupLog" class="log"></div>
      </div>
    </section>

    <section id="train" class="mode">
      <div id="trainNotReady" class="panel panel-pad" style="display:none; border-color: var(--line-strong); margin-bottom:18px">
        <div class="eyebrow">训练功能未安装</div>
        <p class="lead" style="margin:0 0 6px; font-size:15px">训练要用到专门的内核（Applio）和一套独立环境，还没装好。它<b>装在单独的文件夹、不会影响你已经能用的翻唱功能</b>。</p>
        <p class="hint" style="margin:0">请双击项目里的 <b>「第3步-安装训练.bat」</b>，装完刷新本页即可。首次约需下载 2-3GB（内核+预训练权重）。</p>
      </div>

      <div class="panel panel-pad train-card">
        <div class="train-step">
          <span class="step-no">1</span>
          <div class="step-body">
            <div class="step-title">给这个声音起个名字</div>
            <input id="trainName" type="text" placeholder="例如：周杰伦巅峰 / 我自己" class="train-input">
          </div>
        </div>

        <div class="train-step">
          <span class="step-no">2</span>
          <div class="step-body">
            <div class="step-title">把视频 / 录音拖进来</div>
            <div id="dropzone" class="dropzone">
              <div class="dz-big">把演唱会视频 / 清唱录音拖到这里</div>
              <div class="dz-sub">mp3 / wav / mp4 / mkv 等都行，可一次多选，也可点这里选文件</div>
              <input id="fileInput" type="file" multiple style="display:none">
            </div>
            <div id="uploadList" class="hint" style="margin-top:10px"></div>
            <button id="openFolder" class="ghost" style="width:100%; margin-top:10px; display:none">打开素材文件夹（放大文件更快）</button>
            <p class="hint" style="margin-top:10px">最好 20-40 分钟<b>干净的独唱</b>：现场独唱、清唱最佳；别用有观众欢呼、多人合唱、说话的段落。宁缺毋滥。</p>
          </div>
        </div>

        <div class="train-step">
          <span class="step-no">3</span>
          <div class="step-body">
            <button id="trainBtn" class="primary" style="font-size:16px; padding:16px">🚀 开始训练</button>
            <p class="hint">点一下就行——它会自动分离人声、切片、训练，你只看一个进度条。有英伟达显卡才跑得动，3080 Ti 约一小时。<b>训完自动出现在「单歌手翻唱」的歌手列表</b>。</p>
          </div>
        </div>

        <details class="advanced">
          <summary>高级设置（不用管，默认就挺好）</summary>
          <div class="split" style="margin-top:14px">
            <div class="field"><span class="label">训练轮数</span><input id="trainEpochs" type="number" value="300" step="10"></div>
            <div class="field"><span class="label">批大小</span><input id="trainBatch" type="number" value="8" step="1"></div>
          </div>
          <div class="split">
            <div class="field"><span class="label">采样率</span><select id="trainSR"><option value="40000">40k</option><option value="48000">48k</option><option value="32000">32k</option></select></div>
            <div class="field"><span class="label">音高算法</span><select id="trainF0"><option>rmvpe</option><option>crepe</option><option>fcpe</option></select></div>
          </div>
          <div class="field">
            <span class="label">嵌入器（华语歌手保持 chinese-hubert-base）</span>
            <select id="trainEmbedder"><option>chinese-hubert-base</option><option>contentvec</option><option>japanese-hubert-base</option><option>korean-hubert-base</option></select>
          </div>
          <label class="hint" style="display:flex; align-items:center; gap:8px; margin:0">
            <input id="cleanVocals" type="checkbox" style="width:16px; height:16px; accent-color:var(--hot)">
            素材本身已是干净清唱（跳过人声分离，更快）
          </label>
        </details>

        <div id="trainResult"></div>
        <div id="trainLog" class="log"></div>
      </div>
    </section>
  </main>

  <script>
    const $ = (id) => document.getElementById(id);
    const state = { songs: [], models: [], plans: [], selectedModel: null, currentPlan: null, rows: [] };
    const waves = [15,22,12,27,19,25,13,30,17,24,20,28,16,21,26,14,24,18,31,13,25,19,28,15,22,30,16,24,19,27,15,21,30,17,26,13,22,18,28,16];

    function escapeHtml(text) {
      return String(text ?? '').replace(/[&<>"']/g, (m) => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m]));
    }
    function outputUrl(name) { return '/output/' + encodeURIComponent(name); }
    function modelInfo(name) { return state.models.find(m => m.name === name) || state.models[0] || {name:'', label:'', initial:'声', color:'#ff4f92'}; }
    function formatTime(sec) {
      sec = Number(sec || 0);
      const m = Math.floor(sec / 60), s = Math.floor(sec % 60);
      return `${String(m).padStart(2,'0')}:${String(s).padStart(2,'0')}`;
    }
    function setLog(target, lines) { target.textContent = Array.isArray(lines) ? lines.join('\n') : String(lines || ''); target.scrollTop = target.scrollHeight; }
    async function api(path, options = {}) {
      const res = await fetch(path, { headers: {'Content-Type':'application/json'}, ...options });
      if (!res.ok) {
        let detail = await res.text();
        try { detail = (JSON.parse(detail).detail || detail); } catch {}
        throw new Error(detail);
      }
      return res.json();
    }

    async function loadState() {
      const data = await api('/api/state');
      Object.assign(state, data);
      $('statusText').textContent = `本地运行 · 离线 · ${data.device}`;
      fillSelect($('singleSong'), data.songs);
      fillSelect($('groupSong'), data.songs);
      fillSelect($('planSelect'), data.plans);
      fillSelect($('groupDefaultModel'), data.models.map(m => m.name), true);
      fillSelect($('assignModel'), data.models.map(m => m.name), true);
      renderArtistGrid();
      renderWave();
      updateSongHeader();
      renderTrain();
    }
    function renderTrain() {
      // 训练内核没装好时，顶部显示安装引导并禁用大按钮
      $('trainNotReady').style.display = state.trainReady ? 'none' : 'block';
      $('trainBtn').disabled = !state.trainReady;
      // 浏览器上传不可用时，露出"打开文件夹"兜底
      $('openFolder').style.display = state.uploadReady ? 'none' : 'block';
    }
    function fillSelect(select, values, modelLabels = false) {
      select.innerHTML = '';
      values.forEach(value => {
        const opt = document.createElement('option');
        opt.value = value;
        opt.textContent = modelLabels ? modelInfo(value).label : value;
        select.appendChild(opt);
      });
    }
    function renderArtistGrid() {
      const grid = $('artistGrid');
      grid.innerHTML = '';
      state.models.forEach((m, idx) => {
        if (!state.selectedModel && idx === 0) state.selectedModel = m.name;
        const btn = document.createElement('button');
        btn.className = 'artist-card' + (state.selectedModel === m.name ? ' active' : '');
        btn.innerHTML = `<span class="avatar" style="background:${m.color}">${escapeHtml(m.initial)}</span><span class="artist-name">${escapeHtml(m.label)}</span><span class="artist-kind">RVC v2</span>`;
        btn.onclick = () => { state.selectedModel = m.name; renderArtistGrid(); };
        grid.appendChild(btn);
      });
    }
    function renderWave() {
      $('wave').innerHTML = waves.map(h => `<i style="--h:${h}"></i>`).join('');
    }
    function updateSongHeader() {
      const song = $('groupSong').value || state.songs[0] || '';
      const stem = song.replace(/\.[^.]+$/, '');
      $('groupSongTitle').textContent = stem || '请选择歌曲';
      $('groupSongMeta').textContent = song ? `input/${song}` : 'input';
      $('songBadge').textContent = stem.slice(0, 1) || '歌';
    }
    function switchMode(mode) {
      document.querySelectorAll('.tab').forEach(t => t.classList.toggle('active', t.dataset.mode === mode));
      document.querySelectorAll('.mode').forEach(m => m.classList.toggle('active', m.id === mode));
    }
    document.querySelectorAll('.tab').forEach(tab => tab.onclick = () => switchMode(tab.dataset.mode));
    $('groupSong').addEventListener('change', updateSongHeader);

    function resultMarkup(name) {
      if (!name) return '';
      return `<audio controls src="${outputUrl(name)}"></audio><a class="result-link" href="${outputUrl(name)}" download>下载 ${escapeHtml(name)}</a>`;
    }
    async function pollJob(jobId, logEl, onDone) {
      while (true) {
        const job = await api(`/api/job/${jobId}`);
        setLog(logEl, job.logs || []);
        if (job.status === 'done') { onDone(job); return; }
        if (job.status === 'error') { setLog(logEl, [...(job.logs || []), job.error || '出错了']); throw new Error(job.error || 'job failed'); }
        await new Promise(r => setTimeout(r, 1200));
      }
    }

    $('singleRun').onclick = async () => {
      const btn = $('singleRun');
      btn.disabled = true;
      $('singleResult').innerHTML = '';
      setLog($('singleLog'), '开始排队。');
      try {
        const res = await api('/api/single', { method:'POST', body: JSON.stringify({
          song: $('singleSong').value,
          model: state.selectedModel,
          transpose: Number($('singleTranspose').value || 0),
          f0method: $('singleF0').value,
          vocalGain: Number($('singleVocalGain').value || 0),
          instGain: Number($('singleInstGain').value || 0)
        })});
        await pollJob(res.job, $('singleLog'), (job) => { $('singleResult').innerHTML = resultMarkup(job.result.output); });
      } catch (err) {
        setLog($('singleLog'), `出错：${err.message}`);
      } finally {
        btn.disabled = false;
      }
    };

    $('downloadModels').onclick = async () => {
      const btn = $('downloadModels');
      btn.disabled = true;
      $('singleResult').innerHTML = '';
      setLog($('singleLog'), '开始下载示例歌手包。');
      try {
        const res = await api('/api/models/download-extra', { method:'POST', body: '{}' });
        await pollJob(res.job, $('singleLog'), async () => {
          await loadState();
          setLog($('singleLog'), '示例歌手包下载完成。');
        });
      } catch (err) {
        setLog($('singleLog'), `出错：${err.message}`);
      } finally {
        btn.disabled = false;
      }
    };

    function setPlan(planData) {
      state.currentPlan = planData.plan;
      state.rows = planData.rows || [];
      $('rangeStart').value = state.rows.length ? 1 : 0;
      $('rangeEnd').value = state.rows.length || 0;
      const songName = (state.currentPlan.song || '').split(/[\\/]/).pop();
      if (songName) {
        $('groupSongTitle').textContent = songName.replace(/\.[^.]+$/, '');
        $('groupSongMeta').textContent = `${planData.name || '方案'} · ${state.rows.length} 句`;
        $('songBadge').textContent = $('groupSongTitle').textContent.slice(0, 1) || '歌';
      }
      renderSegments();
    }
    function renderStrip() {
      const strip = $('colorStrip');
      if (!state.rows.length) { strip.innerHTML = ''; return; }
      strip.innerHTML = state.rows.map(row => {
        const m = modelInfo(row.model);
        return `<span title="${escapeHtml(m.label)}" style="background:${m.color}; opacity:${row.enabled ? 1 : .18}"></span>`;
      }).join('');
    }
    function renderSegments() {
      $('planTitle').textContent = `逐句歌手编排 · PLAN.JSON · ${state.rows.length} 句`;
      renderStrip();
      const box = $('segments');
      if (!state.rows.length) {
        box.innerHTML = `<div class="hint">先生成或载入一个分句方案。</div>`;
        return;
      }
      box.innerHTML = state.rows.map((row, idx) => {
        const info = modelInfo(row.model);
        const options = state.models.map(m => `<option value="${escapeHtml(m.name)}" ${m.name === row.model ? 'selected' : ''}>${escapeHtml(m.label)}</option>`).join('');
        const pitchClass = row.transpose > 0 ? 'pos' : row.transpose < 0 ? 'neg' : '';
        const pitchText = row.transpose > 0 ? `+${row.transpose}` : String(row.transpose || 0);
        return `<div class="seg ${row.enabled ? '' : 'off'}" data-i="${idx}">
          <div class="time">${formatTime(row.start)} → ${formatTime(row.end)}</div>
          <div class="idx">${String(row.no).padStart(2, '0')}</div>
          <div class="lyric" title="${escapeHtml(row.text)}">${escapeHtml(row.text || '（空白）')}</div>
          <select class="seg-model" style="border-color:${info.color}55">${options}</select>
          <div class="stepper"><button class="mini pitch-minus">−</button><span class="pitch ${pitchClass}">${pitchText}</span><button class="mini pitch-plus">＋</button></div>
          <input class="toggle" type="checkbox" ${row.enabled ? 'checked' : ''}>
        </div>`;
      }).join('');
      box.querySelectorAll('.seg').forEach(el => {
        const i = Number(el.dataset.i);
        el.querySelector('.seg-model').onchange = (e) => { state.rows[i].model = e.target.value; renderSegments(); };
        el.querySelector('.pitch-minus').onclick = () => { state.rows[i].transpose -= 1; renderSegments(); };
        el.querySelector('.pitch-plus').onclick = () => { state.rows[i].transpose += 1; renderSegments(); };
        el.querySelector('.toggle').onchange = (e) => { state.rows[i].enabled = e.target.checked; renderSegments(); };
      });
    }
    function eachRange(fn) {
      const start = Math.max(1, Number($('rangeStart').value || 1));
      const end = Math.min(state.rows.length, Number($('rangeEnd').value || start));
      const a = Math.min(start, end), b = Math.max(start, end);
      state.rows.forEach(row => { if (row.no >= a && row.no <= b) fn(row); });
      renderSegments();
    }
    $('assignRange').onclick = () => eachRange(row => { row.model = $('assignModel').value; row.transpose = Number($('assignTranspose').value || 0); row.enabled = true; });
    $('assignAll').onclick = () => { $('rangeStart').value = 1; $('rangeEnd').value = state.rows.length; eachRange(row => { row.model = $('assignModel').value; row.transpose = Number($('assignTranspose').value || 0); row.enabled = true; }); };
    $('muteRange').onclick = () => eachRange(row => { row.enabled = !row.enabled; });

    $('generatePlan').onclick = async () => {
      const btn = $('generatePlan');
      btn.disabled = true;
      setLog($('groupLog'), '开始生成分句方案。');
      try {
        const res = await api('/api/group/generate', { method:'POST', body: JSON.stringify({
          song: $('groupSong').value,
          model: $('groupDefaultModel').value,
          whisper: $('whisper').value,
          language: ''
        })});
        await pollJob(res.job, $('groupLog'), (job) => { setPlan(job.planData); loadState(); });
      } catch (err) {
        setLog($('groupLog'), `出错：${err.message}`);
      } finally {
        btn.disabled = false;
      }
    };
    $('loadPlan').onclick = async () => {
      try {
        const name = $('planSelect').value;
        if (!name) return;
        const plan = await api('/api/plan?name=' + encodeURIComponent(name));
        setPlan(plan);
        setLog($('groupLog'), `已载入：${name}`);
      } catch (err) {
        setLog($('groupLog'), `出错：${err.message}`);
      }
    };
    $('renderPlan').onclick = async () => {
      const btn = $('renderPlan');
      btn.disabled = true;
      $('groupResult').innerHTML = '';
      setLog($('groupLog'), '开始渲染群星版。');
      try {
        if (!state.currentPlan || !state.rows.length) throw new Error('请先生成或载入方案');
        const res = await api('/api/group/render', { method:'POST', body: JSON.stringify({
          plan: state.currentPlan,
          rows: state.rows,
          f0method: $('groupF0').value,
          vocalGain: Number($('groupVocalGain').value || 0),
          instGain: Number($('groupInstGain').value || 0)
        })});
        await pollJob(res.job, $('groupLog'), (job) => { $('groupResult').innerHTML = resultMarkup(job.result.output); loadState(); });
      } catch (err) {
        setLog($('groupLog'), `出错：${err.message}`);
      } finally {
        btn.disabled = false;
      }
    };

    // ---------- 训练音色 ----------
    function trainingName() { return ($('trainName').value || '').trim(); }

    async function uploadFiles(fileList) {
      const name = trainingName();
      if (!name) { setLog($('trainLog'), '请先在第 1 步填一个名字，再拖素材进来。'); return; }
      if (!fileList || !fileList.length) return;
      if (!state.uploadReady) {
        setLog($('trainLog'), '浏览器上传未启用。请点「打开素材文件夹」把文件放进去，再点『开始训练』。');
        return;
      }
      const form = new FormData();
      form.append('name', name);
      [...fileList].forEach(f => form.append('files', f));
      $('uploadList').textContent = `上传中… ${fileList.length} 个文件`;
      try {
        const res = await fetch('/api/train/upload', { method:'POST', body: form });
        if (!res.ok) throw new Error(await res.text());
        const data = await res.json();
        $('uploadList').innerHTML = `已添加：${data.saved.map(escapeHtml).join('、')}`;
        await loadState();
      } catch (err) {
        $('uploadList').textContent = '';
        setLog($('trainLog'), `上传失败：${err.message}`);
      }
    }

    const dz = $('dropzone');
    dz.onclick = () => $('fileInput').click();
    $('fileInput').onchange = (e) => uploadFiles(e.target.files);
    dz.addEventListener('dragover', (e) => { e.preventDefault(); dz.classList.add('drag'); });
    dz.addEventListener('dragleave', () => dz.classList.remove('drag'));
    dz.addEventListener('drop', (e) => { e.preventDefault(); dz.classList.remove('drag'); uploadFiles(e.dataTransfer.files); });

    $('openFolder').onclick = async () => {
      const name = trainingName();
      if (!name) { setLog($('trainLog'), '请先在第 1 步填名字。'); return; }
      try { await api('/api/train/open-folder', { method:'POST', body: JSON.stringify({ name }) }); }
      catch (err) { setLog($('trainLog'), `打不开文件夹：${err.message}`); }
    };

    // 一个大按钮：准备数据 + 训练一条龙（后端 /api/train/run 连着做完）
    $('trainBtn').onclick = async () => {
      const btn = $('trainBtn'); btn.disabled = true;
      $('trainResult').innerHTML = '';
      setLog($('trainLog'), '开始了——它会先分离人声、切片，再训练。这一步较久，下面日志会一直刷新，放着别关。');
      try {
        const name = trainingName();
        if (!name) throw new Error('请先在第 1 步给这个声音起个名字');
        const res = await api('/api/train/run', { method:'POST', body: JSON.stringify({
          name,
          epochs: Number($('trainEpochs').value || 300),
          sampleRate: Number($('trainSR').value || 40000),
          f0method: $('trainF0').value,
          embedder: $('trainEmbedder').value,
          batchSize: Number($('trainBatch').value || 8),
          cleanVocals: $('cleanVocals').checked
        })});
        await pollJob(res.job, $('trainLog'), async () => {
          await loadState();
          $('trainResult').innerHTML = `<div class="hint" style="color:var(--ok)">✅ 训练完成！音色「${escapeHtml(name)}」已加入「单歌手翻唱」的歌手列表，去试唱吧。</div>`;
        });
      } catch (err) {
        setLog($('trainLog'), `出错：${err.message}`);
      } finally { btn.disabled = false; }
    };

    loadState().catch(err => {
      setLog($('singleLog'), `初始化失败：${err.message}`);
      setLog($('groupLog'), `初始化失败：${err.message}`);
    });
  </script>
</body>
</html>"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    import uvicorn

    if not args.no_browser:
        import webbrowser

        threading.Timer(1.2, lambda: webbrowser.open(f"http://127.0.0.1:{args.port}")).start()
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="info")


if __name__ == "__main__":
    main()
