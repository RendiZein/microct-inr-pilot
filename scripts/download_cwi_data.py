"""Download and extract the public CWI FleX-ray 2D CT dataset (Zenodo 19933727, CC-BY-4.0, ~1.2 MB).

Usage:
    python scripts/download_cwi_data.py
"""

from __future__ import annotations

import json
import urllib.request
import zipfile
from pathlib import Path

ZENODO_API_URL = "https://zenodo.org/api/records/19933727"
PILOT_ROOT = Path(__file__).resolve().parents[1]
TARGET_DIR = PILOT_ROOT / "data" / "cwi_zenodo_19933727"


def _find_scan_settings(root: Path) -> Path | None:
    if not root.exists():
        return None
    if (root / "scan settings.txt").exists():
        return root
    for sub in root.rglob("scan settings.txt"):
        return sub.parent
    return None


def download_cwi_dataset(target_dir: Path = TARGET_DIR) -> Path:
    existing = _find_scan_settings(target_dir)
    if existing is not None:
        print(f"CWI dataset already present at: {existing}")
        return existing

    target_dir.mkdir(parents=True, exist_ok=True)
    print(f"Fetching metadata from {ZENODO_API_URL} ...")
    req = urllib.request.Request(ZENODO_API_URL, headers={"User-Agent": "microct-inr-pilot/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        record = json.loads(resp.read().decode("utf-8"))

    files = record.get("files", [])
    zip_entry = next((f for f in files if f.get("key", "").lower().endswith(".zip")), None)
    if zip_entry is None:
        raise RuntimeError("No .zip archive found in Zenodo record 19933727.")

    dl_url = zip_entry["links"]["self"]
    zip_path = target_dir / zip_entry["key"]
    print(f"Downloading {zip_entry['key']} ({zip_entry.get('size', 0) / 1e6:.2f} MB) ...")
    urllib.request.urlretrieve(dl_url, zip_path)

    print(f"Extracting archive into {target_dir} ...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(target_dir)
    zip_path.unlink(missing_ok=True)

    dataset_folder = _find_scan_settings(target_dir)
    if dataset_folder is None:
        raise RuntimeError(f"Extraction succeeded, but 'scan settings.txt' was not found under {target_dir}")

    n_scans = len(list(dataset_folder.glob("scan_*.tif")))
    print(f"Ready: {dataset_folder} ({n_scans} scan projections)")
    return dataset_folder


if __name__ == "__main__":
    download_cwi_dataset()
