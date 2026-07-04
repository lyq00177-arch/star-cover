"""把转换后的人声混回伴奏。

最简单可靠的做法：用 pydub 把人声叠加（overlay）到伴奏上。
pydub 依赖 ffmpeg，请确保 ffmpeg 在 PATH 里。
"""
from pathlib import Path


def mix(vocal_path, instrumental_path, output_path,
        vocal_gain_db=0.0, inst_gain_db=0.0):
    """人声 overlay 到伴奏，导出成品。

    vocal_gain_db / inst_gain_db: 微调两轨音量（分贝），人声太小就调高 vocal。
    """
    from pydub import AudioSegment

    vocal = AudioSegment.from_file(vocal_path) + vocal_gain_db
    inst = AudioSegment.from_file(instrumental_path) + inst_gain_db

    # 以伴奏为底，把人声叠上去。overlay 会自动从头对齐。
    mixed = inst.overlay(vocal)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fmt = output_path.suffix.lstrip(".") or "wav"
    mixed.export(str(output_path), format=fmt)
    return output_path
