"""人声切分与群星拼接（Phase 2）。

assemble 把每句转换后的音频按其起始时间放回一条与伴奏等长的静音轨，
句首句尾做淡入淡出防爆音，从而保留原曲的节奏与停顿。
"""
import numpy as np
import soundfile as sf


def read_audio(path):
    """读音频为 (mono float32 array, sr)。"""
    audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return audio, sr


def assemble(placements, sr, total_len_samples, crossfade_ms=15):
    """把多句转换后的音频拼回时间轴。

    placements        : [(start_sec, audio_array), ...]，audio_array 已是目标采样率 sr
    total_len_samples : 输出轨长度（通常取伴奏长度，保证混音对齐）
    crossfade_ms      : 每句首尾淡入淡出的毫秒数，防止拼接处爆音
    """
    track = np.zeros(int(total_len_samples), dtype=np.float32)
    fade = int(sr * crossfade_ms / 1000)
    for start, seg in placements:
        seg = np.asarray(seg, dtype=np.float32)
        s = int(start * sr)
        if s >= len(track) or len(seg) == 0:
            continue
        e = min(s + len(seg), len(track))
        seg = seg[: e - s].copy()
        if fade > 0 and len(seg) > 2 * fade:
            seg[:fade] *= np.linspace(0, 1, fade)
            seg[-fade:] *= np.linspace(1, 0, fade)
        track[s:e] += seg
    # 防止叠加后溢出 [-1, 1]
    peak = np.max(np.abs(track)) if track.size else 0
    if peak > 1.0:
        track /= peak
    return track
