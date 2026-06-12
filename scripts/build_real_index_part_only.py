from pathlib import Path
import csv

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".jfif", ".heic"}

def main():
    project_root = Path(__file__).resolve().parents[1]
    images_root = project_root / "data" / "legoPartsDataset"
    out_csv = project_root / "data" / "real_index.csv"

    print(" build_real_index_part_only.py started")
    print(" project_root:", project_root)
    print(" images_root:", images_root)

    if not images_root.exists():
        print(" images_root does not exist")
        return

    rows = []
    part_dirs = [p for p in images_root.iterdir() if p.is_dir()]
    print(f" Found {len(part_dirs)} part folders")

    for part_dir in sorted(part_dirs, key=lambda p: p.name):
        part_num = part_dir.name
        img_count = 0

        for img in part_dir.rglob("*"):
            if img.is_file() and img.suffix.lower() in IMG_EXTS:
                rel = img.relative_to(project_root).as_posix()
                rows.append((rel, part_num))
                img_count += 1

        print(f"  - {part_num}: {img_count} images")

    print(f" Total images found: {len(rows)}")

    if len(rows) == 0:
        print(" No images found, not writing CSV.")
        return

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image_path", "part_num"])
        w.writerows(rows)

    print(f" Wrote {len(rows)} rows to {out_csv}")

if __name__ == "__main__":
    main()
