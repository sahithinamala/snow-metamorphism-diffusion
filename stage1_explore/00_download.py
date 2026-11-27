"""Download + unzip experiments from PANGAEA.

PANGAEA keeps big files on TAPE. The first request returns HTTP 503 ("loading from tape");
after ~1-5 minutes the file is staged and the real download starts. This script waits for that.

    python stage1_explore/00_download.py DF_light_grad_10_3 RG_light_grad_40_8
    python stage1_explore/00_download.py Videos
Download only a few at a time -- requesting many at once makes the server refuse.
"""
import subprocess
import sys
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from snowlib.dataset import DATA_DIR

BASE = "https://download.pangaea.de/dataset/992556/files/"


def http_status(url: str) -> str:
    r = subprocess.run(["curl", "-sS", "-o", "/dev/null", "-w", "%{http_code}", "--max-time", "30",
                        "-r", "0-0", url], capture_output=True, text=True)
    return r.stdout.strip()


def download(name: str, max_wait_min: int = 60) -> None:
    fname = "Videos.zip" if name == "Videos" else f"{name}_seg.zarr.zip"
    out_dir = DATA_DIR / ("Videos" if name == "Videos" else f"{name}_seg")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    zpath, url = DATA_DIR / fname, BASE + fname
    # finished = unzipped folder exists AND the zip is gone (the zip is only deleted after a full extraction)
    if out_dir.exists() and any(out_dir.iterdir()) and not zpath.exists():
        print(f"[skip] {out_dir} already exists")
        return
    if zpath.exists() and zipfile.is_zipfile(zpath):           # complete zip from an interrupted run: just unzip
        print(f"complete zip found, re-extracting {fname}")
        with zipfile.ZipFile(zpath) as z:
            z.extractall(out_dir)
        zpath.unlink()
        print(f"done: {out_dir}")
        return

    deadline = time.time() + max_wait_min * 60
    while (code := http_status(url)) not in ("200", "206"):
        if time.time() > deadline:
            raise RuntimeError(f"{fname}: still HTTP {code} after {max_wait_min} min")
        print(f"[{time.strftime('%X')}] {fname}: HTTP {code} (staging from tape), retry in 30 s")
        time.sleep(30)

    print(f"downloading {fname} ...")
    subprocess.run(["curl", "-sS", "-f", "-C", "-", "-o", str(zpath), url], check=True)
    print(f"unzipping into {out_dir} ...")
    with zipfile.ZipFile(zpath) as z:
        z.extractall(out_dir)
    zpath.unlink()
    print(f"done: {out_dir}")


if __name__ == "__main__":
    for n in sys.argv[1:]:
        download(n)
