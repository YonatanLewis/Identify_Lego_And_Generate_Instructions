#!/usr/bin/env python3
"""
Build a training index from ONLY the real photos in data/images/.
These are actual photographs (~60 per part) as opposed to the synthetic
64x64 renders in legoPartsDataset.

Usage:
    python scripts/build_real_only_index.py
Output:
    data/real_only_index.csv
"""
from pathlib import Path
import csv

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

ROOT     = Path(__file__).resolve().parents[1]
REAL_DIR = ROOT / "data" / "images"
OUT_CSV  = ROOT / "data" / "real_only_index.csv"


def main():
    if not REAL_DIR.exists():
        print(f"ERROR: {REAL_DIR} does not exist")
        return

    rows = []
    part_dirs = [p for p in sorted(REAL_DIR.iterdir()) if p.is_dir()]
    print(f"Found {len(part_dirs)} part folders in {REAL_DIR}")

    for part_dir in part_dirs:
        imgs = [p for p in part_dir.rglob("*")
                if p.is_file() and p.suffix.lower() in IMG_EXTS]
        for img in imgs:
            rows.append((img.relative_to(ROOT).as_posix(), part_dir.name))
        print(f"  {part_dir.name}: {len(imgs)} images")

    print(f"\nTotal rows: {len(rows)}")

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image_path", "part_num"])
        w.writerows(rows)

    print(f"Wrote {OUT_CSV}")


if __name__ == "__main__":
    main()
