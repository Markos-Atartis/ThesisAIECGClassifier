#!/usr/bin/env python3
"""Write the demo recordings listed in demo_data/manifest.json as CSV files.

    python jetson/make_demo_data.py

The recordings are PTB-XL records, which the repository does not include. Run this where the
dataset is (see prepare_data.py), then copy the jetson/ folder to the device.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from prepare_data import DATA_DIR, SETS, read_signal             # noqa: E402


def main() -> int:
    if not (DATA_DIR / "ptbxl_database.csv").exists():
        print(f"error: PTB-XL not found in {DATA_DIR} (see prepare_data.py)", file=sys.stderr)
        return 2
    manifest = json.loads((HERE / "demo_data" / "manifest.json").read_text(encoding="utf-8"))
    for rec in manifest["records"]:
        x = read_signal(rec["ptbxl_file"], SETS["100hz_3lead"])
        lines = [f"# PTB-XL v1.0.1, ecg_id {rec['ptbxl_ecg_id']}, test fold, CC BY 4.0",
                 "# 100 Hz, 10 s, raw mV (unfiltered)",
                 ",".join(manifest["leads"])]
        lines += [",".join(f"{v:.6f}" for v in row) for row in x]
        path = HERE / "demo_data" / rec["file"]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"wrote {path.name}  ({len(x)} samples)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
