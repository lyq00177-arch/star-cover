"""RVC 音色转换 —— 可插拔后端（本地 / 云）。

两种后端暴露同一套接口 load / set_params / convert，所以上层编排
（Phase 1 的 CLI、Phase 2 的群星分句）完全不关心算力来自哪里：

    backend="local"     用 rvc-python 在本机跑，自动选 cuda > mps > cpu
    backend="replicate" 把人声段发到 Replicate 云 GPU 跑（需 REPLICATE_API_TOKEN）

设计要点：人声分离和混音永远在本地做，只有最吃 GPU 的"音色转换"这一步可切换。
"""
import os
import tempfile
from pathlib import Path


def pick_device():
    """本地后端自动选最快可用设备：cuda > mps(Apple) > cpu。"""
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda:0"
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


class BaseConverter:
    """所有后端的统一接口。"""

    def load(self, model_path, index_path=None):
        raise NotImplementedError

    def set_params(self, transpose=0, f0method="rmvpe", index_rate=0.5):
        raise NotImplementedError

    def convert(self, input_wav, output_wav):
        raise NotImplementedError


# --------------------------------------------------------------------------
# 本地后端：rvc-python（cuda / mps / cpu）
# --------------------------------------------------------------------------
def _patch_rvc_compat():
    """修正 rvc-python 0.1.0 与新版 PyAV / PyTorch 的两处不兼容。幂等，可重复调用。"""
    import numpy as np
    import librosa
    import torch
    import rvc_python.modules.vc.modules as _mod

    # 1) PyAV(绑定新 ffmpeg)与 rvc-python 旧解码代码不兼容 → 用 librosa 重写 load_audio
    def _load_audio(file, sr):
        file = str(file).strip().strip('"').strip("\n").strip('"').strip()
        if not os.path.exists(file):
            raise RuntimeError(f"音频路径不存在: {file}")
        audio, _ = librosa.load(file, sr=sr, mono=True)
        return audio.astype(np.float32).flatten()

    _mod.load_audio = _load_audio

    # 2) PyTorch>=2.6 默认 weights_only=True，fairseq/hubert 老 checkpoint 加载失败；
    #    模型来源可信，强制 weights_only=False。
    if not getattr(torch.load, "_sc_patched", False):
        _orig_load = torch.load

        def _patched_load(*args, **kwargs):
            kwargs.setdefault("weights_only", False)
            return _orig_load(*args, **kwargs)

        _patched_load._sc_patched = True
        torch.load = _patched_load

    # 3) rvc-python 的 Config 无视传入 device、且 MPS 路径会在 rmvpe 的 STFT 上段错误
    #    (SIGSEGV，连 PYTORCH_ENABLE_MPS_FALLBACK 都救不了)。禁用 mps 探测，
    #    强制 Mac 走 CPU、Windows 仍走 CUDA(优先级最高，不受影响)。
    try:
        torch.backends.mps.is_available = lambda: False
    except Exception:
        pass


class LocalConverter(BaseConverter):
    """rvc-python 要求模型按 <models_dir>/<模型名>/*.pth(+*.index) 的目录结构组织，
    且 load_model() 接收的是"模型名"而非路径。这里把传入的 .pth/.index 软链接到一个
    临时目录的子文件夹里，再按名字加载，从而对外保持"直接传一个 .pth 路径"的简单接口。
    """

    def __init__(self, device=None):
        self.device = device or pick_device()
        self.rvc = None  # 延迟到 load() 时实例化（那时才知道模型目录）
        self.current_model = None
        self.models_root = str(Path(__file__).resolve().parents[1] / "tmp" / "rvc_models")

    def load(self, model_path, index_path=None):
        import shutil
        from rvc_python.infer import RVCInference

        _patch_rvc_compat()  # 修正 rvc-python 与新版 PyAV / PyTorch 的不兼容
        model_path = Path(model_path)
        name = model_path.stem
        mdir = Path(self.models_root) / name
        mdir.mkdir(parents=True, exist_ok=True)

        # 把 .pth / .index 软链进 rvc-python 期望的子目录（index 可能很大，软链省空间）
        srcs = [model_path] + ([Path(index_path)] if index_path else [])
        for src in srcs:
            dst = mdir / src.name
            if not dst.exists():
                try:
                    os.symlink(src.resolve(), dst)
                except (OSError, NotImplementedError):
                    shutil.copy(src, dst)

        if self.rvc is None:
            self.rvc = RVCInference(models_dir=str(self.models_root), device=self.device)
        else:
            self.rvc.models = self.rvc._load_available_models()  # 重新扫描目录
        self.rvc.load_model(name)
        self.current_model = name
        return self

    def set_params(self, transpose=0, f0method="rmvpe", index_rate=0.5):
        self.rvc.set_params(f0up_key=transpose, f0method=f0method, index_rate=index_rate)
        return self

    def convert(self, input_wav, output_wav):
        if self.current_model is None:
            raise RuntimeError("还没 load() 任何模型")
        Path(output_wav).parent.mkdir(parents=True, exist_ok=True)
        self.rvc.infer_file(str(input_wav), str(output_wav))
        return Path(output_wav)


# --------------------------------------------------------------------------
# 云后端：Replicate
# --------------------------------------------------------------------------
class ReplicateConverter(BaseConverter):
    """通过 Replicate 跑 RVC 推理（备胎用，本地跑不动时再启用）。

    前置：
      1. 环境变量 REPLICATE_API_TOKEN
      2. 把社区下载的歌手模型打包成 zip（含 .pth + 可选 .index），
         上传到一个可公开下载的 URL（huggingface / 自己的对象存储），
         load() 时传入这个 URL（不是本地 .pth 路径）。

    ⚠️ 诚实说明：作者在 Mac 上无 token、无法实测此后端。下面的字段名
       （input_audio / pitch_change / custom_rvc_model_download_url 等）是
       按主流 Replicate RVC 模型的 schema 写的，首次启用时请对照你选用的
       那个 model 的实际 input schema 校对一遍，不对就改这里。
    """

    # 选用的 Replicate 模型引用，格式 "owner/name:version_hash"。
    # 留空表示尚未指定——启用云后端前必须填上一个纯 voice-conversion 模型。
    DEFAULT_MODEL_REF = os.environ.get("REPLICATE_RVC_MODEL", "")

    def __init__(self, model_ref=None):
        import replicate  # 需要 pip install replicate

        self.replicate = replicate
        self.model_ref = model_ref or self.DEFAULT_MODEL_REF
        if not self.model_ref:
            raise RuntimeError(
                "未指定 Replicate 模型。设环境变量 REPLICATE_RVC_MODEL "
                "或 get_converter(..., model_ref='owner/name:hash')。"
            )
        self.model_url = None
        self.params = {}

    def load(self, model_path, index_path=None):
        # 云后端读的是模型 zip 的下载 URL，而非本地文件。
        self.model_url = str(model_path)
        return self

    def set_params(self, transpose=0, f0method="rmvpe", index_rate=0.5):
        self.params = dict(transpose=transpose, f0method=f0method, index_rate=index_rate)
        return self

    def convert(self, input_wav, output_wav):
        if not self.model_url:
            raise RuntimeError("Replicate 后端需先 load(模型zip的下载URL)")
        with open(input_wav, "rb") as f:
            output = self.replicate.run(
                self.model_ref,
                input={
                    "input_audio": f,  # ← 字段名以所选模型 schema 为准
                    "rvc_model": "CUSTOM",
                    "custom_rvc_model_download_url": self.model_url,
                    "f0_method": self.params.get("f0method", "rmvpe"),
                    "pitch_change": self.params.get("transpose", 0),
                    "index_rate": self.params.get("index_rate", 0.5),
                },
            )
        _download_result(output, output_wav)
        return Path(output_wav)


def _download_result(output, output_wav):
    """Replicate 返回可能是 URL 字符串 / 列表 / FileOutput 对象，统一落地成文件。"""
    import urllib.request

    Path(output_wav).parent.mkdir(parents=True, exist_ok=True)

    # FileOutput（新版 replicate SDK）有 .read()
    if hasattr(output, "read"):
        with open(output_wav, "wb") as f:
            f.write(output.read())
        return
    if isinstance(output, (list, tuple)):
        output = output[0]
    url = str(output)
    urllib.request.urlretrieve(url, output_wav)


# --------------------------------------------------------------------------
# 工厂
# --------------------------------------------------------------------------
def get_converter(backend="local", **kwargs) -> BaseConverter:
    if backend == "local":
        return LocalConverter(device=kwargs.get("device"))
    if backend == "replicate":
        return ReplicateConverter(model_ref=kwargs.get("model_ref"))
    raise ValueError(f"未知后端: {backend}（可选 local / replicate）")
