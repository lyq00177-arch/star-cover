"""环境自检：跑这个之前别急着跑转换。
确认 CUDA 能被 PyTorch 看到、显存够用、关键库都装好了。

    python check_env.py
"""
import sys


def main():
    print("=" * 50)
    print("star-cover 环境自检")
    print("=" * 50)
    print("Python:", sys.version.split()[0])

    # --- PyTorch / CUDA：这是 3080 Ti 能否加速的关键 ---
    try:
        import torch
        print("torch :", torch.__version__)
        cuda_ok = torch.cuda.is_available()
        print("CUDA 可用:", cuda_ok)
        if cuda_ok:
            props = torch.cuda.get_device_properties(0)
            print("  GPU :", torch.cuda.get_device_name(0))
            print("  显存:", round(props.total_memory / 1e9, 1), "GB")
        else:
            print("  ⚠️ CUDA 不可用！八成是装成了 CPU 版 torch。")
            print("     重装：pip uninstall torch torchaudio -y")
            print("     再装：pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121")
    except Exception as e:
        print("torch 导入失败:", e)

    # --- 关键库是否就位 ---
    print("-" * 50)
    mods = {
        "audio_separator": "人声分离",
        "rvc_python": "RVC 转换",
        "pydub": "混音",
        "soundfile": "音频读写",
        "faster_whisper": "分句(Phase2)",
        "gradio": "GUI(Phase3)",
    }
    for mod, desc in mods.items():
        try:
            __import__(mod)
            print(f"  [ok] {mod:18s} ({desc})")
        except Exception as e:
            print(f"  [缺] {mod:18s} ({desc})  -> {e}")

    # --- ffmpeg（pydub / audio-separator 都依赖）---
    print("-" * 50)
    import shutil
    if shutil.which("ffmpeg"):
        print("  [ok] ffmpeg 已在 PATH")
    else:
        print("  [缺] ffmpeg 不在 PATH！装它：winget install Gyan.FFmpeg")

    print("=" * 50)
    print("若上面全是 [ok] 且 CUDA 可用，就可以跑 cli_phase1.py 了。")


if __name__ == "__main__":
    main()
