#!/usr/bin/env python3
import json
import math

with open("dataset/line_0000.json", "r", encoding="utf-8") as f:
    data = json.load(f)

strokes = data["strokes"]
all_pts = [pt for s in strokes for pt in s]
min_x = min(pt["x"] for pt in all_pts)
max_x = max(pt["x"] for pt in all_pts)
min_y = min(pt["y"] for pt in all_pts)
max_y = max(pt["y"] for pt in all_pts)

pad = 20
width = (max_x - min_x) + pad * 2
height = (max_y - min_y) + pad * 2

svg_lines = [
    f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:.1f}" height="{height:.1f}" viewBox="0 0 {width:.1f} {height:.1f}">',
    '<rect width="100%" height="100%" fill="white"/>',
    # Baseline reference (row_height baseline was at y = 120)
    f'<line x1="0" y1="{120 - min_y + pad:.1f}" x2="{width:.1f}" y2="{120 - min_y + pad:.1f}" stroke="#90caf9" stroke-width="1" stroke-dasharray="5,5"/>',
]

for stroke in strokes:
    if len(stroke) < 2:
        continue
    # Smooth polyline path with slight velocity-based width variation
    for i in range(1, len(stroke)):
        p1, p2 = stroke[i - 1], stroke[i]
        dist = math.hypot(p2["x"] - p1["x"], p2["y"] - p1["y"])
        # Faster movement -> slightly thinner ink; slower turns -> slightly thicker ink
        w = max(1.4, min(2.6, 2.5 - dist * 0.08))
        x1, y1 = p1["x"] - min_x + pad, p1["y"] - min_y + pad
        x2, y2 = p2["x"] - min_x + pad, p2["y"] - min_y + pad
        svg_lines.append(
            f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
            f'stroke="#111" stroke-width="{w:.2f}" stroke-linecap="round"/>'
        )

svg_lines.append("</svg>")

with open("preview_line_0000.svg", "w", encoding="utf-8") as f:
    f.write("\n".join(svg_lines))

print(f"Saved preview_line_0000.svg ({len(strokes)} strokes, {len(all_pts)} points)")
print(f"Transcript: {data['text']}")
