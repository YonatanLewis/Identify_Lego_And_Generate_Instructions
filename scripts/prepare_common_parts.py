import sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
# ----------------------------------------------------------------------

import argparse
from src.dataset_builder import (
    select_common_parts_from_csv,
    write_common_parts_outputs,
)
from src.config import DATASETS_DIR


def main(csv_path: str, top: int):
    """Selects the most common LEGO parts from an inventory CSV and saves them."""
    parts = select_common_parts_from_csv(pathlib.Path(csv_path), top_n=top)
    write_common_parts_outputs(parts)
    print(f"Wrote {len(parts)} common parts to {DATASETS_DIR} (txt + Excel).")


if __name__ == "__main__":
    """CLI entry point — extracts common LEGO parts from a CSV file."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="Path to data/raw/inventory_parts.csv")
    ap.add_argument("--top", type=int, default=150, help="Number of most-common parts to keep")
    args = ap.parse_args()
    main(args.csv, args.top)
