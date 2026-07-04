"""一键下载歌手 RVC 模型到 models/。

默认下载周杰伦(来自公开仓库 ykk648/rvc_models)。
要下别的歌手：改下面的 REPO / FILES，或直接去 weights.gg 手动下 .pth + .index 放进 models/。

    python download_models.py
"""
import os
import shutil
from huggingface_hub import hf_hub_download

REPO = "ykk648/rvc_models"
# (仓库内路径, 保存到 models/ 的文件名)
FILES = [
    ("RVC模型库/周杰伦模型/zhoujielun_e100_s9000.pth", "jaychou.pth"),
    ("RVC模型库/周杰伦模型/added_IVF1803_Flat_nprobe_1_zhoujielun_v2.index", "jaychou.index"),
]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")


def main():
    os.makedirs(OUT, exist_ok=True)
    for src, dst in FILES:
        print(f"下载 {dst} ...")
        p = hf_hub_download(REPO, src)
        d = os.path.join(OUT, dst)
        shutil.copy(p, d)
        print(f"  ✅ {dst}  {round(os.path.getsize(d) / 1024 / 1024, 1)} MB")
    print("完成。模型已放入 models/")


if __name__ == "__main__":
    main()
