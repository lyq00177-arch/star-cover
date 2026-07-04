"""star-cover local Gradio GUI."""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import gradio as gr

from core.separate import separate


ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "input"
MODELS = ROOT / "models"
OUTPUT = ROOT / "output"
TMP = ROOT / "tmp"
DATASETS = ROOT / "datasets"
PYTHON = ROOT / ".venv" / "Scripts" / "python.exe"
AUDIO_EXTS = {".mp3", ".wav", ".flac", ".m4a", ".ogg", ".aac", ".wma"}
SEGMENT_HEADERS = ["句号", "开始", "结束", "歌词", "模型", "变调", "启用"]


def ensure_dirs():
    for path in (INPUT, MODELS, OUTPUT, TMP, DATASETS):
        path.mkdir(parents=True, exist_ok=True)


def command_env():
    env = os.environ.copy()
    ffmpeg_bin = ROOT / "tools" / "ffmpeg" / "bin"
    if (ffmpeg_bin / "ffmpeg.exe").exists():
        env["PATH"] = str(ffmpeg_bin) + os.pathsep + env.get("PATH", "")
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    return env


def append_log(lines, text):
    for line in str(text).splitlines():
        lines.append(line)
    if len(lines) > 500:
        del lines[:-500]
    return "\n".join(lines)


def audio_names():
    ensure_dirs()
    return sorted(p.name for p in INPUT.iterdir() if p.suffix.lower() in AUDIO_EXTS)


def model_names():
    ensure_dirs()
    return sorted(p.name for p in MODELS.glob("*.pth"))


def plan_names():
    ensure_dirs()
    return sorted(p.name for p in OUTPUT.glob("*_plan.json"))


def first(items):
    return items[0] if items else None


def file_value_path(value):
    if value is None:
        return None
    if isinstance(value, (str, os.PathLike)):
        return Path(value)
    if isinstance(value, dict):
        return Path(value.get("path") or value.get("name"))
    if hasattr(value, "path"):
        return Path(value.path)
    if hasattr(value, "name"):
        return Path(value.name)
    return None


def upload_paths(value):
    if value is None:
        return []
    if isinstance(value, list):
        return [p for item in value if (p := file_value_path(item))]
    path = file_value_path(value)
    return [path] if path else []


def safe_filename(name):
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", name).strip(" .")
    return cleaned or "audio"


def import_upload(upload):
    src = file_value_path(upload)
    if not src:
        return None
    INPUT.mkdir(parents=True, exist_ok=True)
    dst = INPUT / safe_filename(src.name)
    if src.resolve() != dst.resolve():
        if dst.exists():
            stem, suffix = dst.stem, dst.suffix
            dst = INPUT / f"{stem}_{datetime.now():%H%M%S}{suffix}"
        shutil.copy2(src, dst)
    return dst


def resolve_song(selected_name, upload):
    uploaded = import_upload(upload)
    if uploaded:
        return uploaded
    if selected_name:
        path = INPUT / selected_name
        if path.exists():
            return path
    raise ValueError("请选择 input 里的歌曲，或上传一个音频文件。")


def resolve_model(model_name):
    if not model_name:
        raise ValueError("请选择一个歌手模型。")
    path = MODELS / model_name
    if not path.exists():
        raise ValueError(f"找不到模型：{path}")
    return path


def index_for(model_path):
    exact = model_path.with_suffix(".index")
    if exact.exists():
        return exact
    loose = sorted(p for p in MODELS.glob("*.index") if model_path.stem.lower() in p.name.lower())
    return loose[0] if loose else None


def model_name_from_value(value):
    text = str(value or "").strip()
    if not text:
        return first(model_names()) or ""
    return Path(text).name


def model_path_from_name(value):
    name = model_name_from_value(value)
    direct = MODELS / name
    if direct.exists():
        return direct
    maybe_path = Path(str(value or ""))
    if maybe_path.exists():
        return maybe_path
    raise ValueError(f"找不到模型：{name}")


def normalize_table_rows(table):
    if table is None:
        return []
    if hasattr(table, "values"):
        table = table.values.tolist()
    elif isinstance(table, dict) and "data" in table:
        table = table["data"]
    rows = []
    for row in table:
        values = list(row)
        while len(values) < len(SEGMENT_HEADERS):
            values.append("")
        rows.append(values[: len(SEGMENT_HEADERS)])
    return rows


def boolish(value):
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() not in {"0", "false", "no", "n", "off", "否", "关", ""}


def floatish(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def intish(value, default=0):
    try:
        return int(round(float(value)))
    except (TypeError, ValueError):
        return default


def plan_to_table(plan_data):
    default_model = model_name_from_value(plan_data.get("default_model"))
    rows = []
    for pos, seg in enumerate(plan_data.get("segments", []), 1):
        model_name = model_name_from_value(seg.get("model") or default_model)
        rows.append([
            pos,
            round(floatish(seg.get("start")), 2),
            round(floatish(seg.get("end")), 2),
            str(seg.get("text", "")),
            model_name,
            intish(seg.get("transpose")),
            True,
        ])
    return rows


def table_to_plan(plan_state, table):
    if not plan_state:
        raise ValueError("请先生成或载入一个分句方案。")
    plan_data = json.loads(json.dumps(plan_state, ensure_ascii=False))
    rows = normalize_table_rows(table)
    segments = []
    for row_pos, row in enumerate(rows, 1):
        if not boolish(row[6]):
            continue
        model_path = model_path_from_name(row[4])
        idx = index_for(model_path)
        source = {}
        original = plan_state.get("segments", [])
        if row_pos - 1 < len(original):
            source = dict(original[row_pos - 1])
        source.update({
            "index": row_pos - 1,
            "start": round(floatish(row[1]), 2),
            "end": round(floatish(row[2]), 2),
            "text": str(row[3] or ""),
            "model": str(model_path),
            "index_file": str(idx) if idx else "",
            "transpose": intish(row[5]),
        })
        segments.append(source)
    if not segments:
        raise ValueError("没有启用任何句子。")
    plan_data["segments"] = segments
    first_model = model_path_from_name(rows[0][4]) if rows else None
    if first_model:
        plan_data["default_model"] = str(first_model)
        idx = index_for(first_model)
        plan_data["default_index"] = str(idx) if idx else ""
    return plan_data


def table_summary(table):
    rows = normalize_table_rows(table)
    total = len(rows)
    enabled = [r for r in rows if boolish(r[6])]
    counts = {}
    for row in enabled:
        name = model_name_from_value(row[4])
        counts[name] = counts.get(name, 0) + 1
    parts = [f"共 {total} 句，启用 {len(enabled)} 句"]
    if counts:
        parts.append(" / ".join(f"{name}: {count}" for name, count in sorted(counts.items())))
    return "\n".join(parts)


def default_range_for_table(table):
    rows = normalize_table_rows(table)
    end = max(1, len(rows))
    return gr.update(value=1), gr.update(value=end)


def stream_process(args, lines):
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
        yield append_log(lines, line.rstrip())
    code = process.wait()
    if code != 0:
        yield append_log(lines, f"程序退出码：{code}")
        raise RuntimeError(f"命令执行失败，退出码 {code}")


def run_single(song_name, upload, model_name, transpose, f0method, vocal_gain, inst_gain):
    lines = []
    try:
        song = resolve_song(song_name, upload)
        model = resolve_model(model_name)
        index = index_for(model)
        out = OUTPUT / f"{song.stem}_{model.stem}_{datetime.now():%Y%m%d_%H%M%S}_cover.wav"
        args = [
            "cli_phase1.py",
            "--song",
            str(song),
            "--model",
            str(model),
            "--transpose",
            str(int(transpose)),
            "--f0method",
            str(f0method),
            "--out",
            str(out),
            "--vocal-gain-db",
            str(float(vocal_gain)),
            "--inst-gain-db",
            str(float(inst_gain)),
        ]
        if index:
            args += ["--index", str(index)]
        yield None, None, append_log(lines, f"开始整首翻唱：{song.name} -> {model.stem}")
        for log in stream_process(args, lines):
            yield None, None, log
        yield str(out), str(out), append_log(lines, f"完成：{out}")
    except Exception as exc:
        yield None, None, append_log(lines, f"出错：{exc}")


def generate_plan(song_name, upload, model_name, whisper_size, language):
    lines = []
    try:
        song = resolve_song(song_name, upload)
        model = resolve_model(model_name)
        index = index_for(model)
        out = OUTPUT / f"{song.stem}_{datetime.now():%Y%m%d_%H%M%S}_plan.json"
        args = [
            "cli_phase2.py",
            "transcribe",
            "--song",
            str(song),
            "--model",
            str(model),
            "--whisper",
            str(whisper_size),
            "--out",
            str(out),
        ]
        if index:
            args += ["--index", str(index)]
        if language:
            args += ["--lang", str(language)]
        yield None, [], {}, "正在分离和分句。", append_log(lines, f"开始分离和分句：{song.name}")
        for log in stream_process(args, lines):
            yield None, [], {}, "正在分离和分句。", log
        plan_data = json.loads(out.read_text(encoding="utf-8"))
        rows = plan_to_table(plan_data)
        yield str(out), rows, plan_data, table_summary(rows), append_log(lines, f"方案已生成：{out}")
    except Exception as exc:
        yield None, [], {}, "生成失败。", append_log(lines, f"出错：{exc}")


def load_plan_table(plan_name, plan_upload):
    path = file_value_path(plan_upload)
    if not path and plan_name:
        path = OUTPUT / plan_name
    if not path or not path.exists():
        return None, [], {}, "请选择一个方案。", "请选择一个方案文件。"
    try:
        plan_data = json.loads(path.read_text(encoding="utf-8"))
        rows = plan_to_table(plan_data)
        return str(path), rows, plan_data, table_summary(rows), f"已载入：{path}"
    except Exception as exc:
        return None, [], {}, "载入失败。", f"出错：{exc}"


def assign_range(table, model_name, start_no, end_no, transpose, change_transpose):
    rows = normalize_table_rows(table)
    if not rows:
        return rows, "请先生成或载入分句。"
    if not model_name:
        return rows, "请先选择模型。"
    start = max(1, intish(start_no, 1))
    end = max(1, intish(end_no, start))
    if end < start:
        start, end = end, start
    end = min(end, len(rows))
    for row in rows:
        number = intish(row[0], 0)
        if start <= number <= end:
            row[4] = model_name
            if change_transpose:
                row[5] = intish(transpose)
            row[6] = True
    return rows, f"已把第 {start}-{end} 句分配给 {model_name}。"


def assign_all(table, model_name, transpose, change_transpose):
    rows = normalize_table_rows(table)
    if not rows:
        return rows, "请先生成或载入分句。"
    return assign_range(table, model_name, 1, len(rows), transpose, change_transpose)


def toggle_range(table, start_no, end_no, enabled):
    rows = normalize_table_rows(table)
    if not rows:
        return rows, "请先生成或载入分句。"
    start = max(1, intish(start_no, 1))
    end = max(1, intish(end_no, start))
    if end < start:
        start, end = end, start
    end = min(end, len(rows))
    for row in rows:
        number = intish(row[0], 0)
        if start <= number <= end:
            row[6] = bool(enabled)
    action = "启用" if enabled else "静音"
    return rows, f"已{action}第 {start}-{end} 句。"


def save_table_plan(plan_state, table):
    try:
        plan_data = table_to_plan(plan_state, table)
        song_stem = safe_filename(Path(plan_data.get("song", "song")).stem)
        out = OUTPUT / f"{song_stem}_{datetime.now():%Y%m%d_%H%M%S}_edited_plan.json"
        out.write_text(json.dumps(plan_data, ensure_ascii=False, indent=2), encoding="utf-8")
        return str(out), table_summary(table), f"已保存编辑后的方案：{out}"
    except Exception as exc:
        return None, "保存失败。", f"出错：{exc}"


def render_plan(plan_state, table, f0method, vocal_gain, inst_gain):
    lines = []
    try:
        plan_data = table_to_plan(plan_state, table)
        song_stem = safe_filename(Path(plan_data.get("song", "song")).stem)
        plan_path = OUTPUT / f"{song_stem}_{datetime.now():%Y%m%d_%H%M%S}_edited_plan.json"
        plan_path.write_text(json.dumps(plan_data, ensure_ascii=False, indent=2), encoding="utf-8")
        out = OUTPUT / f"{song_stem}_{datetime.now():%Y%m%d_%H%M%S}_群星版.wav"
        args = [
            "cli_phase2.py",
            "render",
            "--plan",
            str(plan_path),
            "--f0method",
            str(f0method),
            "--out",
            str(out),
            "--vocal-gain-db",
            str(float(vocal_gain)),
            "--inst-gain-db",
            str(float(inst_gain)),
        ]
        yield None, str(plan_path), table_summary(table), append_log(lines, f"已保存方案：{plan_path}\n开始渲染群星版。")
        for log in stream_process(args, lines):
            yield None, str(plan_path), table_summary(table), log
        yield str(out), str(out), table_summary(table), append_log(lines, f"完成：{out}")
    except Exception as exc:
        yield None, None, table_summary(table), append_log(lines, f"出错：{exc}")


def project_listing():
    songs = audio_names()
    models = model_names()
    outs = sorted(p.name for p in OUTPUT.glob("*") if p.is_file())
    text = ["模型："]
    text += [f"  {name}" for name in models] or ["  暂无"]
    text += ["", "输入歌曲："]
    text += [f"  {name}" for name in songs] or ["  暂无"]
    text += ["", "输出："]
    text += [f"  {name}" for name in outs[-30:]] or ["  暂无"]
    return "\n".join(text)


def refresh_song_dropdown():
    choices = audio_names()
    return gr.update(choices=choices, value=first(choices))


def refresh_model_dropdown():
    choices = model_names()
    return gr.update(choices=choices, value=first(choices))


def refresh_plan_dropdown():
    choices = plan_names()
    return gr.update(choices=choices, value=first(choices))


def refresh_group_inputs():
    songs = audio_names()
    models = model_names()
    return (
        gr.update(choices=songs, value=first(songs)),
        gr.update(choices=models, value=first(models)),
        gr.update(choices=models, value=first(models)),
    )


def dataset_readme(dataset_dir):
    text = """# RVC training dataset

This folder is for a private voice model dataset.

Recommended target for a 2004-2007 live metal voice:
- 20-40 minutes of clean isolated vocals is a practical starting point.
- Prefer live vocal stems with minimal audience noise, backing vocals, reverb tails, and talking.
- Keep the dataset stylistically consistent. Do not mix studio-era soft vocals with the live raspy target.
- RVC learns timbre better than performance technique. A source vocal with similar intensity will work better.

Suggested next training tool:
- Applio or RVC-WebUI, RVC v2, 40k sample rate, RMVPE pitch extraction.

Use only audio you have the right to use. Keep experimental voice models private unless you have permission.
"""
    (dataset_dir / "README.md").write_text(text, encoding="utf-8")


def prepare_dataset(dataset_name, files, extract_vocals):
    lines = []
    try:
        name = safe_filename(dataset_name or "jay_live_2004_2007")
        dataset = DATASETS / name
        raw_dir = dataset / "raw"
        vocal_dir = dataset / "vocals"
        raw_dir.mkdir(parents=True, exist_ok=True)
        vocal_dir.mkdir(parents=True, exist_ok=True)
        dataset_readme(dataset)
        yield str(dataset), append_log(lines, f"数据集目录：{dataset}")

        paths = upload_paths(files)
        if not paths:
            yield str(dataset), append_log(lines, "已创建目录。把训练音频放进 raw，或在这里上传。")
            return

        for src in paths:
            dst = raw_dir / safe_filename(src.name)
            if src.resolve() != dst.resolve():
                if dst.exists():
                    dst = raw_dir / f"{dst.stem}_{datetime.now():%H%M%S}{dst.suffix}"
                shutil.copy2(src, dst)
            yield str(dataset), append_log(lines, f"已导入：{dst.name}")

            if extract_vocals and dst.suffix.lower() in AUDIO_EXTS:
                yield str(dataset), append_log(lines, f"分离人声：{dst.name}")
                vocals, _inst = separate(dst, dataset / "stems" / dst.stem)
                vocal_out = vocal_dir / f"{dst.stem}_vocals.wav"
                shutil.copy2(vocals, vocal_out)
                yield str(dataset), append_log(lines, f"人声素材：{vocal_out.name}")

        yield str(dataset), append_log(lines, "训练素材整理完成。")
    except Exception as exc:
        yield "", append_log(lines, f"出错：{exc}")


def open_folder(path_text):
    path = Path(path_text or ROOT)
    if path.exists():
        os.startfile(str(path))
    return str(path)


def build_app():
    ensure_dirs()
    songs = audio_names()
    models = model_names()
    plans = plan_names()

    with gr.Blocks(title="star-cover") as demo:
        gr.Markdown("# star-cover")

        with gr.Tabs():
            with gr.Tab("整首翻唱"):
                with gr.Row():
                    song = gr.Dropdown(choices=songs, value=first(songs), label="input 歌曲")
                    model = gr.Dropdown(choices=models, value=first(models), label="歌手模型")
                upload = gr.File(label="上传歌曲", file_count="single", type="filepath")
                with gr.Row():
                    transpose = gr.Slider(-24, 24, value=0, step=1, label="变调")
                    f0method = gr.Radio(["rmvpe", "crepe", "pm"], value="rmvpe", label="F0")
                with gr.Row():
                    vocal_gain = gr.Slider(-12, 12, value=1.5, step=0.5, label="人声 dB")
                    inst_gain = gr.Slider(-12, 6, value=-1.0, step=0.5, label="伴奏 dB")
                with gr.Row():
                    refresh_songs = gr.Button("刷新歌曲")
                    refresh_models = gr.Button("刷新模型")
                    run_btn = gr.Button("开始", variant="primary")
                audio = gr.Audio(label="试听", type="filepath")
                out_file = gr.File(label="成品文件")
                log = gr.Textbox(label="日志", lines=16)

                refresh_songs.click(refresh_song_dropdown, outputs=song)
                refresh_models.click(refresh_model_dropdown, outputs=model)
                run_btn.click(
                    run_single,
                    inputs=[song, upload, model, transpose, f0method, vocal_gain, inst_gain],
                    outputs=[audio, out_file, log],
                )

            with gr.Tab("群星分句"):
                plan_state = gr.State({})
                with gr.Row():
                    g_song = gr.Dropdown(choices=songs, value=first(songs), label="input 歌曲")
                    g_model = gr.Dropdown(choices=models, value=first(models), label="默认模型")
                    refresh_group = gr.Button("刷新")
                g_upload = gr.File(label="上传歌曲", file_count="single", type="filepath", height=90)
                with gr.Row():
                    whisper = gr.Dropdown(["small", "medium", "large-v3"], value="medium", label="Whisper")
                    lang = gr.Dropdown([("自动", ""), ("中文", "zh"), ("英文", "en"), ("日文", "ja"), ("韩文", "ko")],
                                       value="", label="语言")
                    gen_plan = gr.Button("生成方案", variant="primary")
                with gr.Row():
                    plan_pick = gr.Dropdown(choices=plans, value=first(plans), label="已有方案")
                    load_plan = gr.Button("载入方案")
                    refresh_plans = gr.Button("刷新方案")
                plan_upload = gr.File(label="上传方案", file_count="single", type="filepath", height=90)
                plan_file = gr.File(label="当前方案")
                summary = gr.Textbox(label="分配统计", lines=2, interactive=False)
                segment_table = gr.Dataframe(
                    headers=SEGMENT_HEADERS,
                    datatype=["number", "number", "number", "str", "str", "number", "bool"],
                    type="array",
                    interactive=True,
                    wrap=True,
                    show_search="filter",
                    pinned_columns=1,
                    max_height=520,
                    column_widths=[70, 80, 80, 360, 180, 70, 70],
                    label="分句表",
                )
                with gr.Row():
                    batch_model = gr.Dropdown(choices=models, value=first(models), label="分配模型")
                    range_start = gr.Number(value=1, precision=0, label="从第几句")
                    range_end = gr.Number(value=1, precision=0, label="到第几句")
                    batch_transpose = gr.Slider(-24, 24, value=0, step=1, label="变调")
                    batch_pitch = gr.Checkbox(value=True, label="同时改变调")
                with gr.Row():
                    assign_btn = gr.Button("应用到范围", variant="primary")
                    assign_all_btn = gr.Button("应用到全部")
                    enable_btn = gr.Button("启用范围")
                    mute_btn = gr.Button("静音范围")
                    save_plan_btn = gr.Button("保存方案")
                assign_status = gr.Textbox(label="操作结果", lines=1, interactive=False)
                with gr.Row():
                    g_f0 = gr.Radio(["rmvpe", "crepe", "pm"], value="rmvpe", label="F0")
                    g_vocal_gain = gr.Slider(-12, 12, value=1.5, step=0.5, label="人声 dB")
                    g_inst_gain = gr.Slider(-12, 6, value=-1.0, step=0.5, label="伴奏 dB")
                    render_btn = gr.Button("渲染群星版", variant="primary")
                g_audio = gr.Audio(label="试听", type="filepath")
                g_out_file = gr.File(label="成品文件")
                g_log = gr.Textbox(label="日志", lines=16)

                refresh_group.click(refresh_group_inputs, outputs=[g_song, g_model, batch_model])
                gen_event = gen_plan.click(
                    generate_plan,
                    inputs=[g_song, g_upload, g_model, whisper, lang],
                    outputs=[plan_file, segment_table, plan_state, summary, g_log],
                )
                gen_event.then(default_range_for_table, inputs=segment_table, outputs=[range_start, range_end])
                load_event = load_plan.click(
                    load_plan_table,
                    inputs=[plan_pick, plan_upload],
                    outputs=[plan_file, segment_table, plan_state, summary, g_log],
                )
                load_event.then(default_range_for_table, inputs=segment_table, outputs=[range_start, range_end])
                refresh_plans.click(refresh_plan_dropdown, outputs=plan_pick)
                assign_btn.click(
                    assign_range,
                    inputs=[segment_table, batch_model, range_start, range_end, batch_transpose, batch_pitch],
                    outputs=[segment_table, assign_status],
                ).then(table_summary, inputs=segment_table, outputs=summary)
                assign_all_btn.click(
                    assign_all,
                    inputs=[segment_table, batch_model, batch_transpose, batch_pitch],
                    outputs=[segment_table, assign_status],
                ).then(table_summary, inputs=segment_table, outputs=summary)
                enable_btn.click(
                    lambda table, start, end: toggle_range(table, start, end, True),
                    inputs=[segment_table, range_start, range_end],
                    outputs=[segment_table, assign_status],
                ).then(table_summary, inputs=segment_table, outputs=summary)
                mute_btn.click(
                    lambda table, start, end: toggle_range(table, start, end, False),
                    inputs=[segment_table, range_start, range_end],
                    outputs=[segment_table, assign_status],
                ).then(table_summary, inputs=segment_table, outputs=summary)
                segment_table.change(table_summary, inputs=segment_table, outputs=summary)
                save_plan_btn.click(
                    save_table_plan,
                    inputs=[plan_state, segment_table],
                    outputs=[plan_file, summary, assign_status],
                )
                render_btn.click(
                    render_plan,
                    inputs=[plan_state, segment_table, g_f0, g_vocal_gain, g_inst_gain],
                    outputs=[g_audio, g_out_file, summary, g_log],
                )

            with gr.Tab("模型与输出"):
                listing = gr.Textbox(label="项目文件", lines=24, value=project_listing())
                with gr.Row():
                    refresh_listing = gr.Button("刷新")
                    open_root = gr.Button("打开项目目录")
                    open_output = gr.Button("打开 output")
                folder_state = gr.Textbox(label="已打开", visible=False)
                refresh_listing.click(project_listing, outputs=listing)
                open_root.click(lambda: open_folder(str(ROOT)), outputs=folder_state)
                open_output.click(lambda: open_folder(str(OUTPUT)), outputs=folder_state)

            with gr.Tab("训练准备"):
                gr.Markdown(
                    "可以训练私用音色模型。先整理干净的人声素材；完整 RVC 训练建议用 Applio 或 RVC-WebUI。"
                )
                dataset_name = gr.Textbox(value="jay_live_2004_2007", label="数据集名")
                train_files = gr.File(label="训练音频", file_count="multiple", type="filepath")
                extract = gr.Checkbox(value=True, label="先分离人声")
                prep_btn = gr.Button("整理训练素材", variant="primary")
                dataset_path = gr.Textbox(label="数据集目录")
                train_log = gr.Textbox(label="日志", lines=16)
                open_dataset = gr.Button("打开数据集目录")
                prep_btn.click(
                    prepare_dataset,
                    inputs=[dataset_name, train_files, extract],
                    outputs=[dataset_path, train_log],
                )
                open_dataset.click(open_folder, inputs=dataset_path, outputs=dataset_path)

    return demo


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    demo = build_app()
    demo.queue(default_concurrency_limit=1).launch(
        server_name="127.0.0.1",
        server_port=args.port,
        inbrowser=not args.no_browser,
    )


if __name__ == "__main__":
    main()
