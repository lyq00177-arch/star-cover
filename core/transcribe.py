"""用 faster-whisper 转录人声，得到逐句时间戳（Phase 2 分句的基础）。

返回每句的 index / start / end / text，供生成"群星方案"。
"""


def transcribe(vocal_path, model_size="medium", language=None):
    """转录一段人声，返回逐句时间戳列表。

    model_size: small / medium / large-v3，越大越准也越慢；medium 通常够用。
    language  : "zh" 等；留空自动检测（粤语也会识别为中文）。
    """
    from faster_whisper import WhisperModel
    import torch

    # Windows 有 CUDA 走 GPU，否则 CPU；compute_type 相应选择
    if torch.cuda.is_available():
        device, compute = "cuda", "float16"
    else:
        device, compute = "cpu", "int8"

    model = WhisperModel(model_size, device=device, compute_type=compute)
    # vad_filter 用语音活动检测过滤静音，让句子边界更干净
    segments, _info = model.transcribe(vocal_path, language=language, vad_filter=True)

    result = []
    for i, seg in enumerate(segments):
        result.append({
            "index": i,
            "start": round(seg.start, 2),
            "end": round(seg.end, 2),
            "text": seg.text.strip(),
        })
    return result
