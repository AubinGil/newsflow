"""Download and unzip MIND-small (train + dev) into data/mind/."""

import os
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

BASE = "https://huggingface.co/datasets/yjw1029/MIND/resolve/main"
SPLITS = ["MINDsmall_train", "MINDsmall_dev"]
DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "mind"


def download(url: str, dest: Path) -> None:
    token = os.environ.get("HF_TOKEN")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    with requests.get(url, headers=headers, stream=True, timeout=60) as response:
        if response.status_code in {401, 403}:
            raise RuntimeError(
                "MIND is now gated on Hugging Face. First accept its terms at "
                "https://huggingface.co/datasets/yjw1029/MIND, create a read token at "
                "https://huggingface.co/settings/tokens, then set $env:HF_TOKEN before "
                "running this script again."
            )
        response.raise_for_status()
        total = int(response.headers.get("content-length", 0))
        with dest.open("wb") as target, tqdm(
            total=total, unit="B", unit_scale=True, desc=dest.name
        ) as bar:
            for chunk in response.iter_content(chunk_size=1 << 20):
                if chunk:
                    target.write(chunk)
                    bar.update(len(chunk))


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        out_dir = DATA_DIR / split
        flat_ready = (out_dir / "behaviors.tsv").exists() and (out_dir / "news.tsv").exists()
        nested_ready = ((out_dir / split / "behaviors.tsv").exists() and
                        (out_dir / split / "news.tsv").exists())
        if flat_ready or nested_ready:
            print(f"{split}: already present, skipping")
            continue
        zip_path = DATA_DIR / f"{split}.zip"
        if not zip_path.exists():
            download(f"{BASE}/{split}.zip?download=true", zip_path)
        try:
            with zipfile.ZipFile(zip_path) as archive:
                archive.extractall(out_dir)
        except zipfile.BadZipFile:
            zip_path.unlink(missing_ok=True)
            raise RuntimeError(f"Invalid archive at {zip_path}; removed it, please retry")
        zip_path.unlink()
        print(f"{split}: extracted to {out_dir}")


if __name__ == "__main__":
    main()
