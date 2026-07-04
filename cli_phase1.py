"""Phase 1 最小闭环：整首歌、单个歌手音色转换。

这一步的目的不是出大作品，而是**证明你这台机器的整条链路能跑通、出声、音质能接受**。
跑通它，再去做 Phase 2 的"群星分句"才不会在环境问题里打转。

用法：
    python cli_phase1.py --song input/某首歌.mp3 --model models/jay.pth \
        --index models/jay.index --transpose 0

产物默认写到 output/<歌名>_cover.wav
"""
import argparse
from pathlib import Path

from core.separate import separate
from core.convert import get_converter, pick_device
from core.mix import mix


def main():
    ap = argparse.ArgumentParser(description="整首歌单歌手 AI 翻唱（Phase 1 最小闭环）")
    ap.add_argument("--song", required=True, help="原曲文件（mp3/wav/flac...）")
    ap.add_argument("--backend", default="local", choices=["local", "replicate"],
                    help="算力后端：local=本机(自动cuda/mps/cpu)；replicate=云GPU")
    ap.add_argument("--model", required=True,
                    help="local 后端：歌手 .pth 路径；replicate 后端：模型 zip 的下载 URL")
    ap.add_argument("--index", default=None, help="对应 .index 文件（local 后端用，建议带上）")
    ap.add_argument("--transpose", type=int, default=0,
                    help="变调半音数；男声模型唱女歌常用 +12，反之 -12")
    ap.add_argument("--f0method", default="rmvpe", help="音高算法：rmvpe/crepe/pm")
    ap.add_argument("--device", default=None,
                    help="local 后端设备，留空自动选 cuda/mps/cpu")
    ap.add_argument("--out", default=None, help="输出路径，默认 output/<歌名>_cover.wav")
    ap.add_argument("--tmp", default="tmp", help="中间文件目录")
    ap.add_argument("--vocal-gain-db", type=float, default=0.0,
                    help="混音时人声音量增益，单位 dB")
    ap.add_argument("--inst-gain-db", type=float, default=0.0,
                    help="混音时伴奏音量增益，单位 dB")
    args = ap.parse_args()

    song = Path(args.song)
    if not song.exists():
        raise SystemExit(f"找不到原曲：{song}")
    out = Path(args.out) if args.out else Path("output") / f"{song.stem}_cover.wav"
    tmp = Path(args.tmp)

    print("① 分离人声 / 伴奏（首次会下载 BS-Roformer 权重，稍等）...")
    vocals, inst = separate(song, tmp / "stems")
    print(f"   人声 -> {vocals}")
    print(f"   伴奏 -> {inst}")

    dev = args.device or (pick_device() if args.backend == "local" else "replicate云")
    print(f"② RVC 转换人声音色（后端：{args.backend}，设备：{dev}）...")
    vc = get_converter(args.backend, device=args.device)
    vc.load(args.model, index_path=args.index)
    vc.set_params(transpose=args.transpose, f0method=args.f0method)
    converted = tmp / "converted_vocals.wav"
    vc.convert(vocals, converted)
    print(f"   转换后人声 -> {converted}")

    print("③ 混回伴奏 ...")
    result = mix(
        converted,
        inst,
        out,
        vocal_gain_db=args.vocal_gain_db,
        inst_gain_db=args.inst_gain_db,
    )
    print(f"\n✅ 完成：{result}")
    print("   去试听吧。若人声偏小，重跑时混音那步可调 vocal_gain_db。")


if __name__ == "__main__":
    main()
