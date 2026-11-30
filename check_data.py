#!/usr/bin/env python3
"""Run this BEFORE training. It prints dataset statistics and draws the
resampled version of one line to preview_resampled.svg."""
import glob
import json
from collections import Counter

import numpy as np

from train import resample_strokes, STEP_PX, RARE_BELOW

files = sorted(glob.glob("dataset/line_*.json"))
print(f"Number of lines: {len(files)}\n")

counts = Counter()
first = None
for i, fp in enumerate(files):
    with open(fp, "r", encoding="utf-8") as f:
        d = json.load(f)
    text = d["text"].strip()
    counts.update(text)
    seq = resample_strokes(d["strokes"])
    raw = sum(len(s) for s in d["strokes"])
    if i < 5:
        print(f"{fp}: {len(text)} chars | {raw} raw points -> {len(seq)} after resampling "
              f"({len(seq) / max(1, len(text)):.0f} per char)")
    if i == 0:
        first = seq

print(f"\nCharacters seen fewer than {RARE_BELOW} times:")
for c, n in sorted(counts.items(), key=lambda kv: kv[1]):
    if n < RARE_BELOW:
        print(f"  {c!r}: {n}")

# draw the resampled first line
pos = np.cumsum(first[:, :2], axis=0)
parts = []
for i, (x, y) in enumerate(pos):
    new_stroke = i == 0 or first[i - 1, 2] == 1.0
    parts.append(f"{'M' if new_stroke else 'L'}{x:.1f} {y:.1f}")
mn, mx = pos.min(axis=0) - 20, pos.max(axis=0) + 20
w, h = mx - mn
svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w:.0f}" height="{h:.0f}" '
       f'viewBox="{mn[0]:.0f} {mn[1]:.0f} {w:.0f} {h:.0f}"><rect x="{mn[0]:.0f}" y="{mn[1]:.0f}" '
       f'width="100%" height="100%" fill="white"/>'
       f'<path d="{" ".join(parts)}" fill="none" stroke="#111" stroke-width="1.8" '
       f'stroke-linecap="round" stroke-linejoin="round"/></svg>')
with open("preview_resampled.svg", "w", encoding="utf-8") as f:
    f.write(svg)
print("\nSaved preview_resampled.svg - open it and check that it still looks like your handwriting.")

