#!/usr/bin/env python3
"""Generate a parameter-sweep showreel grid of diamond-square images.

Center settings (px_detail_p0_pn_c0_cn_gaps_edp_edc):
    4096_12_1_0.5_0.75_0.75_0_0_1

X axis (columns): initial + subsequent position offset (p0 & pn) swept together.
Y axis (rows):    initial + subsequent color offset (c0 & cn) swept together.

Each axis sweeps symmetrically around its center value (clamped to [0.1, 0.9]),
so the middle of the grid reproduces the center settings above.
"""

import argparse
import os
import subprocess
import sys

from PIL import Image

BIN = "./target/release/diamond-square"
OUT_DIR = "showreel"
SEED = 42  # Base seed; each cell offsets this by its row/col so every image
           # is an independent random instance (see `seed = SEED + row * grid_size + col`).

PX = 4096
DETAIL = 12
EDP = 0
EDC = 1
# Gaps stay off (0) for every image, per the center settings.

CENTER = {"p0": 1.0, "pn": 0.5, "c0": 0.75, "cn": 0.75}
AMPLITUDE = 0.5  # +/- spread applied around each center value, clamped to [0.1, 0.9].


def clamp(value, lo=0.1, hi=0.9):
    return max(lo, min(hi, value))


def sweep(center, t):
    return clamp(center + t * AMPLITUDE)


def axis_positions(grid_size):
    mid = (grid_size - 1) / 2
    return [(i - mid) / mid for i in range(grid_size)]


def generate(grid_size):
    if not os.path.exists(BIN):
        sys.exit(f"Binary not found at {BIN}. Build it with `cargo build --release` first.")

    os.makedirs(OUT_DIR, exist_ok=True)
    positions = axis_positions(grid_size)
    thumb_paths = [[None] * grid_size for _ in range(grid_size)]
    total = grid_size * grid_size
    count = 0

    for row, ty in enumerate(positions):
        c0 = sweep(CENTER["c0"], ty)
        cn = sweep(CENTER["cn"], ty)
        for col, tx in enumerate(positions):
            p0 = sweep(CENTER["p0"], tx)
            pn = sweep(CENTER["pn"], tx)
            count += 1
            # Each cell gets its own seed so images are independent random
            # instances, not the same underlying field rescaled/warped.
            seed = SEED + row * grid_size + col
            print(
                f"[{count}/{total}] row={row:02d} col={col:02d} seed={seed} "
                f"p0={p0:.4f} pn={pn:.4f} c0={c0:.4f} cn={cn:.4f}",
                flush=True,
            )

            cmd = [
                os.path.abspath(BIN),
                "-p", str(PX),
                "-d", str(DETAIL),
                "-s", str(seed),
                "-w", f"{p0:.4f}",
                "-x", f"{pn:.4f}",
                "-y", f"{c0:.4f}",
                "-z", f"{cn:.4f}",
                "-a", str(EDP),
                "-b", str(EDC),
            ]
            result = subprocess.run(cmd, capture_output=True, text=True, cwd=OUT_DIR)
            if result.returncode != 0:
                print(result.stdout, file=sys.stderr)
                print(result.stderr, file=sys.stderr)
                sys.exit(f"Image generation failed at row={row} col={col}")

            saved_line = next(
                (l for l in result.stdout.splitlines() if l.startswith("File saved to ")),
                None,
            )
            if saved_line is None:
                print(result.stdout, file=sys.stderr)
                sys.exit(f"Could not find output filename for row={row} col={col}")

            orig_name = saved_line[len("File saved to "):].strip()
            new_name = f"[{row:03d}-{col:03d}] {orig_name}"
            os.rename(
                os.path.join(OUT_DIR, orig_name),
                os.path.join(OUT_DIR, new_name),
            )
            thumb_paths[row][col] = os.path.join(OUT_DIR, new_name)

    return thumb_paths


def build_composite(thumb_paths, grid_size):
    print("Building composite grid...", flush=True)
    cell_size = 4096 // grid_size
    composite_path = os.path.join(OUT_DIR, "grid.png")

    canvas = Image.new("RGB", (cell_size * grid_size, cell_size * grid_size))
    for row_idx, row in enumerate(thumb_paths):
        for col_idx, path in enumerate(row):
            with Image.open(path) as thumb:
                thumb = thumb.convert("RGB").resize(
                    (cell_size, cell_size), Image.Resampling.LANCZOS
                )
                canvas.paste(thumb, (col_idx * cell_size, row_idx * cell_size))
    canvas.save(composite_path)
    print(f"Composite grid saved to {composite_path}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--grid", type=int, default=16, help="Grid side length (default 16, i.e. 256 images).")
    args = parser.parse_args()

    thumb_paths = generate(args.grid)
    build_composite(thumb_paths, args.grid)


if __name__ == "__main__":
    main()
