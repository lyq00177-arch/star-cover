"""小白友好的交互入口：双击「第2步-开始翻唱.bat」会运行本文件。

不用记任何命令行参数——按菜单选歌、选歌手、回车开唱。
（熟悉命令行的话，直接用 cli_phase1.py / cli_phase2.py 更灵活。）
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
AUDIO_EXTS = {".mp3", ".wav", ".flac", ".m4a", ".ogg", ".aac", ".wma"}

try:  # Windows 老控制台默认 GBK，统一成 UTF-8 防中文乱码
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stdin.reconfigure(encoding="utf-8")
except Exception:
    pass


def pick(title, items, labels=None):
    """列出 items 让用户输编号选择，回车默认第 1 个；返回所选项或 None。"""
    if not items:
        return None
    print(f"\n{title}")
    for i, it in enumerate(items, 1):
        print(f"  [{i}] {labels[i-1] if labels else it}")
    while True:
        raw = input(f"输入编号(1-{len(items)}，回车={1}): ").strip()
        if not raw:
            return items[0]
        if raw.isdigit() and 1 <= int(raw) <= len(items):
            return items[int(raw) - 1]
        print("  没看懂，再输一次～")


def ask_transpose():
    print("\n变调（不懂就直接回车）：男歌手模型唱女声歌填 12，女模型唱男声歌填 -12")
    raw = input("变调半音数(回车=0): ").strip()
    try:
        return int(raw) if raw else 0
    except ValueError:
        print("  没看懂，按 0 处理")
        return 0


def list_songs():
    songs = sorted(p for p in (ROOT / "input").iterdir()
                   if p.suffix.lower() in AUDIO_EXTS) if (ROOT / "input").exists() else []
    if not songs:
        print("\n⚠️ input 文件夹里还没有歌曲。把 mp3/flac/wav 放进去再来。")
        print(f"   文件夹位置：{ROOT / 'input'}")
    return songs


def list_models():
    models = sorted((ROOT / "models").glob("*.pth")) if (ROOT / "models").exists() else []
    if not models:
        print("\n⚠️ models 文件夹里还没有歌手模型(.pth)。")
        print("   双击「第1步-安装.bat」会自动下载周杰伦模型；")
        print("   想要别的歌手，去 weights.gg 下载 .pth+.index 放进 models 文件夹。")
    return models


def index_for(model: Path):
    """同名 .index 优先；找不到就在 models 里找文件名包含模型名的 .index。"""
    exact = model.with_suffix(".index")
    if exact.exists():
        return exact
    loose = [p for p in model.parent.glob("*.index") if model.stem.lower() in p.name.lower()]
    return loose[0] if loose else None


def run(args):
    print("\n" + "=" * 50)
    r = subprocess.run([sys.executable, *args], cwd=ROOT)
    print("=" * 50)
    if r.returncode == 0:
        print("✅ 这一步完成了！")
    else:
        print("❌ 出错了。把上面红色/最后几行报错截图发给 Claude，他会修。")
    return r.returncode


def do_phase1():
    songs = list_songs()
    if not songs:
        return
    song = pick("选一首歌：", songs, [p.name for p in songs])
    models = list_models()
    if not models:
        return
    model = pick("选一个歌手模型：", models, [p.name for p in models])
    transpose = ask_transpose()
    idx = index_for(model)
    if idx is None:
        print(f"⚠️ 没找到 {model.stem} 对应的 .index 文件，音色相似度会差一些，继续。")
    args = ["cli_phase1.py", "--song", str(song), "--model", str(model),
            "--transpose", str(transpose)]
    if idx:
        args += ["--index", str(idx)]
    if run(args) == 0:
        print(f"🎧 成品在 output\\{song.stem}_cover.wav，去试听！")


def do_phase2_transcribe():
    songs = list_songs()
    if not songs:
        return
    song = pick("选一首歌：", songs, [p.name for p in songs])
    print("\n开始分离 + 分句（首次会下载 whisper 模型，耐心等）...")
    if run(["cli_phase2.py", "transcribe", "--song", str(song)]) == 0:
        plan = ROOT / "output" / f"{song.stem}_plan.json"
        print(f"📝 分句方案：{plan}")
        print("   用记事本打开它，把每句的 \"model\"/\"index_file\" 改成想要的歌手")
        print("   （歌手模型先放进 models 文件夹），改完回来选菜单 3 渲染。")


def do_phase2_render():
    plans = sorted((ROOT / "output").glob("*_plan.json")) if (ROOT / "output").exists() else []
    if not plans:
        print("\n⚠️ 还没有分句方案。先选菜单 2 生成，编辑后再来渲染。")
        return
    plan = pick("选一个分句方案：", plans, [p.name for p in plans])
    if run(["cli_phase2.py", "render", "--plan", str(plan)]) == 0:
        print("🎧 群星成品在 output 文件夹，文件名带「群星版」，去试听！")


def main():
    for d in ("input", "models", "output", "tmp"):
        (ROOT / d).mkdir(exist_ok=True)
    print("=" * 50)
    print(" star-cover · AI 群星翻唱工作站")
    print("=" * 50)
    while True:
        print("""
想做什么？
  [1] 整首翻唱：一首歌换成一个歌手的音色（先用这个验证效果）
  [2] 群星翻唱·第一步：把歌分句，生成可编辑的分配方案
  [3] 群星翻唱·第二步：按方案渲染群星版
  [4] 环境自检（出问题时跑这个）
  [0] 退出""")
        choice = input("输入编号: ").strip()
        if choice == "1":
            do_phase1()
        elif choice == "2":
            do_phase2_transcribe()
        elif choice == "3":
            do_phase2_render()
        elif choice == "4":
            run(["check_env.py"])
        elif choice == "0":
            break
        else:
            print("没看懂，再输一次～")


if __name__ == "__main__":
    main()
