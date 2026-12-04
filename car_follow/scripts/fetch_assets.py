"""Download what the demo program and the open-list scripts need but git does not hold, into the places the code
expects. Everything comes from public Hugging Face repositories:

    Qwen/Qwen3-VL-4B-Instruct                      base VLM            -> assets/models/hf (the cache vlm.py reads)
    gyann/failure-aware-car-follow-qlora (model)   QLoRA adapter       -> outputs/demo1_vlm/lora/qlora1/best
                                                   ambiguity threshold -> outputs/demo1_vlm/
    gyann/failure-aware-car-follow-scenes (data)   open dev list       -> outputs/failure_trials/lists/dev
                                                   demo traffic        -> outputs/demo1_follow/traffic/rec1

RF-DETR weights download themselves on first use. CARLA 0.9.16 itself is installed by hand (docs/setup.md).
Only the open `dev` list is published; the sealed lists are not.

Run from the car_follow folder:
    uv run python scripts/fetch_assets.py             # everything (about 9 GB, mostly the base VLM)
    uv run python scripts/fetch_assets.py --skip-base # adapter and scenes only (about 0.2 GB)
"""
import argparse
import shutil
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

BASE = "Qwen/Qwen3-VL-4B-Instruct"
ADAPTER_REPO = "gyann/failure-aware-car-follow-qlora"
SCENES_REPO = "gyann/failure-aware-car-follow-scenes"
OUT = ROOT / "outputs"

# (folder in the downloaded repo, destination under car_follow)
ADAPTER_FILES = [("adapter", OUT / "demo1_vlm" / "lora" / "qlora1" / "best"),
                 ("ambiguity_threshold_qlora1.json", OUT / "demo1_vlm" / "ambiguity_threshold_qlora1.json")]
SCENE_FILES = [("failure_trials/lists/dev", OUT / "failure_trials" / "lists" / "dev"),
               ("demo1_follow/traffic/rec1", OUT / "demo1_follow" / "traffic" / "rec1")]


def place(src_root, items, force):
    for rel, dst in items:
        src = Path(src_root) / rel
        if dst.exists() and not force:
            print(f"  keep   {dst.relative_to(ROOT)} (exists; --force to replace)")
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(src, dst)
        print(f"  placed {dst.relative_to(ROOT)}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--skip-base", action="store_true", help="do not download the base VLM (about 9 GB)")
    p.add_argument("--force", action="store_true", help="replace files that already exist")
    args = p.parse_args()

    if not args.skip_base:
        from src.car_follow.vlm import FILES, HF_CACHE
        print(f"base VLM {BASE} -> {HF_CACHE.relative_to(ROOT)}")
        snapshot_download(BASE, cache_dir=str(HF_CACHE), allow_patterns=FILES)

    print(f"adapter {ADAPTER_REPO}")
    place(snapshot_download(ADAPTER_REPO, repo_type="model"), ADAPTER_FILES, args.force)

    print(f"scenes {SCENES_REPO}")
    place(snapshot_download(SCENES_REPO, repo_type="dataset"), SCENE_FILES, args.force)
    print("done")


if __name__ == "__main__":
    main()
