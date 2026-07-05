"""训练自己的歌手音色 —— 命令行入口。

一条龙（网页那个大按钮走这条）：
    python cli_train.py auto --name 周杰伦巅峰 --src-dir datasets/周杰伦巅峰/raw

也可拆成两步（想中途试听抠出来的人声、或分开排错时用）：
    python cli_train.py prepare --name 周杰伦巅峰 --src input/live1.mp4 input/live2.mp4
    python cli_train.py train   --name 周杰伦巅峰 --epochs 300

数据准备是轻量 CPU 活（Mac 也能跑）；训练最吃 GPU，需先装训练内核（双击「第3步-安装训练.bat」）。
"""
import argparse
from pathlib import Path

from core import train as trainer


def _collect_sources(args):
    sources = list(getattr(args, "src", None) or [])
    if getattr(args, "src_dir", None):  # web 上传落到一个 raw 文件夹，这里展开成文件列表
        d = Path(args.src_dir)
        if d.exists():
            sources += sorted(str(p) for p in d.iterdir()
                              if p.is_file() and p.suffix.lower() in trainer.MEDIA_EXTS)
    return sources


def do_prepare(args):
    sources = _collect_sources(args)
    if not sources:
        raise SystemExit("没有素材：用 --src 指定文件，或 --src-dir 指定一个文件夹。")
    trainer.prepare_dataset(
        sources=sources,
        dataset_name=args.name,
        extract_vocals=not args.clean_vocals,  # 素材已是清唱时加 --clean-vocals 跳过分离
    )


def do_train(args):
    trainer.train_model(
        dataset_name=args.name,
        epochs=args.epochs,
        sample_rate=args.sample_rate,
        f0_method=args.f0method,
        embedder_model=args.embedder,
        batch_size=args.batch_size,
        save_every_epoch=args.save_every,
        gpu=args.gpu,
    )


def do_auto(args):
    """一条龙：先准备数据、再训练，一个进程连着做完（网页大按钮走这条）。"""
    print("========== 第 1 步 / 共 2 步：准备数据 ==========", flush=True)
    do_prepare(args)
    print("\n========== 第 2 步 / 共 2 步：训练音色 ==========", flush=True)
    do_train(args)


def _add_train_args(p):
    """训练相关参数——train 和 auto 共用，避免重复定义。"""
    p.add_argument("--epochs", type=int, default=300, help="训练轮数，默认 300")
    p.add_argument("--sample-rate", type=int, default=40000,
                   choices=[32000, 40000, 48000], help="采样率，默认 40000")
    p.add_argument("--f0method", default="rmvpe",
                   choices=["rmvpe", "crepe", "crepe-tiny", "fcpe"], help="音高算法，默认 rmvpe")
    p.add_argument("--embedder", default="chinese-hubert-base",
                   help="内容特征嵌入器；华语歌手用 chinese-hubert-base，其它可用 contentvec")
    p.add_argument("--batch-size", type=int, default=8, help="批大小，显存不足调小（默认 8）")
    p.add_argument("--save-every", type=int, default=50, help="每多少轮存一次权重，默认 50")
    p.add_argument("--gpu", default="0", help="用哪块 GPU，默认 0")


def _add_source_args(p):
    """素材来源——prepare 和 auto 共用。"""
    p.add_argument("--src", nargs="+",
                   help="一个或多个素材文件（演唱会视频、清唱录音，mp4/mp3/wav...）")
    p.add_argument("--src-dir",
                   help="一个装满素材的文件夹（web 上传后用这个；会自动扫描里面所有音视频）")
    p.add_argument("--clean-vocals", action="store_true",
                   help="素材本身已是干净清唱、无需分离时加此项（跳过 BS-Roformer）")


def main():
    ap = argparse.ArgumentParser(description="训练自己的歌手音色（RVC v2）")
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("auto", help="一条龙：准备数据 + 训练，一步到位（网页大按钮走这条）")
    a.add_argument("--name", required=True, help="音色名（决定 datasets/<名>/ 与最终模型名）")
    _add_source_args(a)
    _add_train_args(a)
    a.set_defaults(func=do_auto)

    p = sub.add_parser("prepare", help="只把音视频素材做成干净人声数据集")
    p.add_argument("--name", required=True, help="音色名（决定 datasets/<名>/ 与最终模型名）")
    _add_source_args(p)
    p.set_defaults(func=do_prepare)

    t = sub.add_parser("train", help="只对已准备好的数据集训练音色模型")
    t.add_argument("--name", required=True, help="音色名（对应 datasets/<名>/）")
    _add_train_args(t)
    t.set_defaults(func=do_train)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
