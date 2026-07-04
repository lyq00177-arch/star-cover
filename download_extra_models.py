"""Download a small starter pack of extra RVC voice models.

The files are copied into ./models as flat .pth/.index pairs so start.py can
pick them up directly.
"""
from __future__ import annotations

import shutil
import tempfile
import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "models"


DIRECT_MODELS = [
    {
        "name": "taylor_swift",
        "repo": "binant/Taylor_Swift__RVC_v1_",
        "pth": "model.pth",
        "index": "model.index",
    },
    {
        "name": "bruno_mars",
        "repo": "niobures/RVC-Models",
        "pth": "rvc-big-ru-voice-pack/Англоязычные певцы/Бруно Марс/BrunoMars.pth",
        "index": "rvc-big-ru-voice-pack/Англоязычные певцы/Бруно Марс/added_IVF1291_Flat_nprobe_1_BrunoMars_v2.index",
    },
    {
        "name": "rihanna",
        "repo": "niobures/RVC-Models",
        "pth": "rvc-big-ru-voice-pack/Англоязычные певцы/Rihanna/Rihanna_GGGB.pth",
        "index": "rvc-big-ru-voice-pack/Англоязычные певцы/Rihanna/added_IVF922_Flat_nprobe_1_Rihanna_GGGB_v2.index",
    },
    {
        "name": "the_weeknd",
        "repo": "niobures/RVC-Models",
        "pth": "rvc-big-ru-voice-pack/Англоязычные певцы/Weeknd/WeekndV6.pth",
        "index": "rvc-big-ru-voice-pack/Англоязычные певцы/Weeknd/added_IVF9230_Flat_nprobe_1_WeekndV6_v2.index",
    },
]


ZIP_MODELS = [
    {
        "name": "rose_blackpink",
        "repo": "Rvcmodel/Roseanne_Park_rvc",
        "zip": "Roseanne_Park_48K_RVC.zip",
    },
]


def copy_download(repo: str, remote: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 1024:
        print(f"  skip {dest.name} ({dest.stat().st_size / 1024 / 1024:.1f} MB)")
        return
    print(f"  download {dest.name}")
    cached = Path(hf_hub_download(repo, remote))
    shutil.copy2(cached, dest)
    print(f"    ok {dest.name} ({dest.stat().st_size / 1024 / 1024:.1f} MB)")


def install_direct(model: dict[str, str]) -> None:
    print(f"\n== {model['name']} ==")
    copy_download(model["repo"], model["pth"], OUT / f"{model['name']}.pth")
    copy_download(model["repo"], model["index"], OUT / f"{model['name']}.index")


def install_zip(model: dict[str, str]) -> None:
    print(f"\n== {model['name']} ==")
    pth_dest = OUT / f"{model['name']}.pth"
    index_dest = OUT / f"{model['name']}.index"
    if pth_dest.exists() and index_dest.exists():
        print(f"  skip {model['name']} pair already installed")
        return

    zip_path = Path(hf_hub_download(model["repo"], model["zip"]))
    with tempfile.TemporaryDirectory(prefix="star_cover_model_") as td:
        tmp = Path(td)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(tmp)
        pths = sorted(tmp.rglob("*.pth"), key=lambda p: p.stat().st_size, reverse=True)
        indexes = sorted(tmp.rglob("*.index"), key=lambda p: p.stat().st_size, reverse=True)
        if not pths or not indexes:
            raise RuntimeError(f"{model['zip']} did not contain both .pth and .index")
        shutil.copy2(pths[0], pth_dest)
        shutil.copy2(indexes[0], index_dest)
    print(f"    ok {pth_dest.name} ({pth_dest.stat().st_size / 1024 / 1024:.1f} MB)")
    print(f"    ok {index_dest.name} ({index_dest.stat().st_size / 1024 / 1024:.1f} MB)")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for model in DIRECT_MODELS:
        install_direct(model)
    for model in ZIP_MODELS:
        install_zip(model)
    print("\nDone. Installed models:")
    for path in sorted(OUT.glob("*")):
        if path.suffix.lower() in {".pth", ".index"}:
            print(f"  {path.name:32s} {path.stat().st_size / 1024 / 1024:7.1f} MB")


if __name__ == "__main__":
    main()
