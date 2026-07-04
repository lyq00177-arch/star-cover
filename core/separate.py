"""人声 / 伴奏分离封装。

底层用 audio-separator（封装了 UVR 的模型生态）。默认选 BS-Roformer，
这是目前公认分离最干净的模型——人声越干净，后面换音色的杂音越少。
"""
from pathlib import Path
import os

# 公认最干净的人声分离模型。首次使用时 audio-separator 会自动下载权重。
BS_ROFORMER = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"


def _ensure_project_ffmpeg_on_path():
    """Prefer the ffmpeg bundled under tools/ when Windows has not refreshed PATH."""
    ffmpeg_bin = Path(__file__).resolve().parents[1] / "tools" / "ffmpeg" / "bin"
    ffmpeg_exe = ffmpeg_bin / "ffmpeg.exe"
    if ffmpeg_exe.exists():
        os.environ["PATH"] = str(ffmpeg_bin) + os.pathsep + os.environ.get("PATH", "")


def separate(input_path, output_dir, model_filename=BS_ROFORMER):
    """把一首歌拆成 (人声, 伴奏) 两个文件路径。

    返回 (vocals_path, instrumental_path)。
    """
    _ensure_project_ffmpeg_on_path()
    from audio_separator.separator import Separator

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model_dir = Path(__file__).resolve().parents[1] / "tools" / "audio-separator-models"
    model_dir.mkdir(parents=True, exist_ok=True)

    sep = Separator(output_dir=str(output_dir), model_file_dir=str(model_dir))
    sep.load_model(model_filename=model_filename)
    out_files = sep.separate(str(input_path))

    # audio-separator 返回的是相对 output_dir 的文件名，
    # 文件名里带有 "(Vocals)" / "(Instrumental)" 标记。
    paths = [output_dir / f for f in out_files]
    vocals = next((p for p in paths if "vocal" in p.name.lower()), None)
    instrumental = next((p for p in paths if "instrum" in p.name.lower()), None)

    if vocals is None or instrumental is None:
        raise RuntimeError(
            f"没能从输出里识别出人声/伴奏，实际产物：{[p.name for p in paths]}"
        )
    return vocals, instrumental


if __name__ == "__main__":
    import sys
    v, i = separate(sys.argv[1], "tmp/stems")
    print("人声:", v)
    print("伴奏:", i)
