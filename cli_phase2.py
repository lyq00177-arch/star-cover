"""Phase 2：群星分句——一首歌每句换一个歌手。

两步走：

  ① 转录分句，生成可编辑的方案文件：
       python cli_phase2.py transcribe --song input/xxx.flac
     → 生成 output/xxx_plan.json，每句含 start/end/text/model/index_file/transpose

  ② 编辑方案：把每句的 "model"/"index_file" 改成你想要的歌手（"transpose" 按需变调）

  ③ 渲染群星翻唱：
       python cli_phase2.py render --plan output/xxx_plan.json
     → 逐句用各自歌手转换、按时间拼接、混回伴奏 → 群星成品

设计要点：相同歌手的句子会分组、模型只加载一次；每句转换后重采样到伴奏采样率再拼接。
"""
import argparse
import json
from collections import OrderedDict
from pathlib import Path

import numpy as np
import soundfile as sf

from core.separate import separate
from core.transcribe import transcribe
from core.segment import read_audio, assemble
from core.convert import get_converter
from core.mix import mix


def cmd_transcribe(args):
    song = Path(args.song)
    if not song.exists():
        raise SystemExit(f"找不到原曲：{song}")
    tmp = Path(args.tmp)

    print("① 分离人声 / 伴奏 ...")
    vocals, inst = separate(song, tmp / "stems")
    print(f"   人声 -> {vocals}")
    print(f"   伴奏 -> {inst}")

    print("② Whisper 转录分句（首次会下载 whisper 模型）...")
    segs = transcribe(str(vocals), model_size=args.whisper, language=args.lang)
    print(f"   共 {len(segs)} 句")

    plan = OrderedDict()
    plan["song"] = str(song)
    plan["vocals"] = str(vocals)
    plan["instrumental"] = str(inst)
    plan["default_model"] = args.model
    plan["default_index"] = args.index
    plan["segments"] = [
        {
            "index": s["index"],
            "start": s["start"],
            "end": s["end"],
            "text": s["text"],
            "model": args.model,        # 默认全用这个歌手，按需逐句改成别人
            "index_file": args.index,
            "transpose": 0,
        }
        for s in segs
    ]

    out_plan = Path(args.out) if args.out else Path("output") / f"{song.stem}_plan.json"
    out_plan.parent.mkdir(parents=True, exist_ok=True)
    out_plan.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n✅ 方案已生成：{out_plan}")
    print('   编辑它：把每句的 "model"/"index_file" 改成想要的歌手，"transpose" 按需变调；')
    print(f"   然后跑：python cli_phase2.py render --plan {out_plan}")


def cmd_render(args):
    plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    vocals = plan["vocals"]
    inst = plan["instrumental"]
    segments = plan["segments"]
    if not segments:
        raise SystemExit("方案里没有句子")

    tmp = Path(args.tmp)
    (tmp / "seg_src").mkdir(parents=True, exist_ok=True)
    (tmp / "seg_out").mkdir(parents=True, exist_ok=True)

    import librosa

    voc_audio, voc_sr = read_audio(vocals)
    inst_audio, inst_sr = read_audio(inst)
    total_len = len(inst_audio)

    # 按 (model, index) 分组，避免反复加载同一模型
    groups = OrderedDict()
    for seg in segments:
        key = (seg.get("model") or plan["default_model"],
               seg.get("index_file") or plan.get("default_index"))
        groups.setdefault(key, []).append(seg)

    converter = get_converter(args.backend, device=args.device)

    placements = []  # (start_sec, audio@inst_sr)
    for (model, index_file), segs in groups.items():
        print(f"加载歌手模型：{model}")
        converter.load(model, index_path=index_file)
        for seg in segs:
            i = seg["index"]
            start, end = float(seg["start"]), float(seg["end"])
            transpose = int(seg.get("transpose", 0))

            s, e = int(start * voc_sr), int(end * voc_sr)
            piece = voc_audio[s:e]
            if len(piece) == 0:
                continue
            src_wav = tmp / "seg_src" / f"seg_{i:04d}.wav"
            sf.write(str(src_wav), piece, voc_sr)

            converter.set_params(transpose=transpose, f0method=args.f0method)
            out_wav = tmp / "seg_out" / f"seg_{i:04d}.wav"
            converter.convert(src_wav, out_wav)

            conv, _ = librosa.load(str(out_wav), sr=inst_sr, mono=True)
            placements.append((start, conv.astype(np.float32)))
            print(f"   句 {i:>3} [{start:6.1f}-{end:6.1f}s] {seg.get('text', '')[:24]} ✓")

    print("拼接群星人声 + 混回伴奏 ...")
    star_vocal = assemble(placements, inst_sr, total_len)
    star_wav = tmp / "star_vocals.wav"
    sf.write(str(star_wav), star_vocal, inst_sr, subtype="PCM_16")

    out = Path(args.out) if args.out else Path("output") / f"{Path(plan['song']).stem}_群星版.wav"
    mix(
        str(star_wav),
        inst,
        out,
        vocal_gain_db=args.vocal_gain_db,
        inst_gain_db=args.inst_gain_db,
    )
    print(f"\n✅ 群星成品 -> {out}")


def main():
    ap = argparse.ArgumentParser(description="Phase 2 群星分句")
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("transcribe", help="分离+转录，生成可编辑的分句方案 json")
    t.add_argument("--song", required=True)
    t.add_argument("--whisper", default="medium", help="whisper 模型：small/medium/large-v3")
    t.add_argument("--lang", default=None, help="语言，如 zh；留空自动检测")
    t.add_argument("--model", default="models/jaychou.pth", help="默认歌手 .pth（写入每句，可后改）")
    t.add_argument("--index", default="models/jaychou.index", help="默认 .index")
    t.add_argument("--out", default=None, help="方案 json 输出路径")
    t.add_argument("--tmp", default="tmp")
    t.set_defaults(func=cmd_transcribe)

    r = sub.add_parser("render", help="按方案 json 渲染群星翻唱")
    r.add_argument("--plan", required=True)
    r.add_argument("--backend", default="local", choices=["local", "replicate"])
    r.add_argument("--device", default=None)
    r.add_argument("--f0method", default="rmvpe")
    r.add_argument("--out", default=None)
    r.add_argument("--tmp", default="tmp")
    r.add_argument("--vocal-gain-db", type=float, default=0.0)
    r.add_argument("--inst-gain-db", type=float, default=0.0)
    r.set_defaults(func=cmd_render)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
