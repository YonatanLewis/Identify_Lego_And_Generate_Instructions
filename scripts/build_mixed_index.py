#!/usr/bin/env python3
"""
Build a mixed training index that combines:
  - Synthetic images from data/legoPartsDataset/  (shape information)
  - Real photos   from data/images/               (real-world appearance)

Real images are repeated REPEAT_REAL times so that, despite being far fewer
in number, they form a meaningful fraction of each training epoch.
With ~65 real images per class and REPEAT_REAL=50, the real images make up
roughly 40% of the final index — enough for the model to learn real-world
texture and background variation without forgetting part shapes.

Usage:
    python scripts/build_mixed_index.py
Output:
    data/mixed_index.csv
"""
from pathlib import Path
import csv

REPEAT_REAL = 50   # how many times to repeat each real image row

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".jfif"}

ROOT        = Path(__file__).resolve().parents[1]
SYNTH_DIR   = ROOT / "data" / "legoPartsDataset"
REAL_DIR    = ROOT / "data" / "images"
OUT_CSV     = ROOT / "data" / "mixed_index.csv"


def collect_images(base_dir: Path) -> dict[str, list[Path]]:
    """Return {part_num: [image_paths]} for all part folders under base_dir."""
    result: dict[str, list[Path]] = {}
    if not base_dir.exists():
        return result
    for part_dir in sorted(base_dir.iterdir()):
        if not part_dir.is_dir():
            continue
        imgs = [p for p in part_dir.rglob("*")
                if p.is_file() and p.suffix.lower() in IMG_EXTS]
        if imgs:
            result[part_dir.name] = imgs
    return result


def main():
    print("Collecting synthetic images …")
    synth = collect_images(SYNTH_DIR)
    print(f"  {len(synth)} synthetic parts, "
          f"{sum(len(v) for v in synth.values()):,} images")

    print("Collecting real images …")
    real = collect_images(REAL_DIR)
    print(f"  {len(real)} real parts, "
          f"{sum(len(v) for v in real.values()):,} images")

    overlap = sorted(set(synth) & set(real))
    print(f"\nParts in both datasets (will get real images added): {len(overlap)}")
    for p in overlap:
        print(f"  {p}: {len(synth[p])} synthetic + {len(real[p])} real × {REPEAT_REAL} = "
              f"{len(synth[p]) + len(real[p]) * REPEAT_REAL:,} rows")

    rows: list[tuple[str, str]] = []

    # All synthetic images (every part that has a synthetic folder)
    for part_num, imgs in synth.items():
        for img in imgs:
            rows.append((img.relative_to(ROOT).as_posix(), part_num))

    # Real images repeated REPEAT_REAL times for every overlapping part
    repeated = 0
    for part_num in overlap:
        for img in real[part_num]:
            rel = img.relative_to(ROOT).as_posix()
            for _ in range(REPEAT_REAL):
                rows.append((rel, part_num))
                repeated += 1

    print(f"\nTotal rows: {len(rows):,}  "
          f"(synthetic: {sum(len(v) for v in synth.values()):,} + "
          f"real×{REPEAT_REAL}: {repeated:,})")

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image_path", "part_num"])
        w.writerows(rows)

    print(f"Wrote {OUT_CSV}")


if __name__ == "__main__":
    main()
