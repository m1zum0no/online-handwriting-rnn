#!/usr/bin/env python3
"""Cuts your recorded lines (dataset/line_*.json) into single words (dataset_words/word_*.json).

How it works: strokes that overlap horizontally belong together. The script then chooses the
cuts between words using two clues: word gaps are wide, and a word with more letters is
wider. A line is skipped (and the reason printed) if no split fits both clues well.
"""
import glob
import json
import os
import xml.etree.ElementTree as ET

import numpy as np

SRC = "dataset"
DST = "dataset_words"
BASELINE_Y = 120.0       # baseline in your recording page
MIN_SEPARATION = 5.0     # a word gap must be at least this many pixels
ASSUMED_SPACE = 25.0     # rough guess of a word gap (used only to estimate letter width)
GAP_WEIGHT = 1.0         # how much bigger gaps are preferred as word boundaries
MAX_WIDTH_ERROR = 0.35   # reject a line if any word is more than 35% off its expected width


def extent(stroke):
    xs = [p["x"] for p in stroke]
    return min(xs), max(xs)


def split_line(strokes, tokens):
    """Returns (words, gaps, problem). words = list of stroke lists in writing order.

    Strokes that overlap horizontally are grouped. Then the best way to cut the groups into
    len(tokens) words is found by combining two clues: (1) word gaps are wide, and
    (2) a word with more letters should be proportionally wider (dynamic programming).
    """
    n_words = len(tokens)
    strokes = [s for s in strokes if s]
    if not strokes:
        return None, None, "no strokes"
    if n_words == 1:
        return [strokes], [], None

    items = sorted((*extent(s), i) for i, s in enumerate(strokes))
    clusters = []                                  # [xmin, xmax, [stroke indexes]]
    for xmin, xmax, i in items:
        if clusters and xmin <= clusters[-1][1]:
            clusters[-1][1] = max(clusters[-1][1], xmax)
            clusters[-1][2].append(i)
        else:
            clusters.append([xmin, xmax, [i]])
    m = len(clusters)
    if m < n_words:
        return None, None, f"only {m} separate groups for {n_words} words"

    gaps = [clusters[k + 1][0] - clusters[k][1] for k in range(m - 1)]
    chars = [len(t) for t in tokens]
    extent_total = clusters[-1][1] - clusters[0][0]
    r = max(1.0, extent_total - (n_words - 1) * ASSUMED_SPACE) / sum(chars)   # px per character

    def word_cost(a, b, j):
        width = clusters[b][1] - clusters[a][0]
        expected = r * chars[j]
        return ((width - expected) / expected) ** 2

    def gap_cost(k):                               # k = gap between cluster k and k+1
        return -GAP_WEIGHT * min(gaps[k], 40.0) / 40.0

    INF = float("inf")
    dp = [[INF] * m for _ in range(n_words)]
    back = [[-1] * m for _ in range(n_words)]
    for b in range(m):
        dp[0][b] = word_cost(0, b, 0)
    for j in range(1, n_words):
        for b in range(j, m):
            for a in range(j, b + 1):
                if dp[j - 1][a - 1] == INF:
                    continue
                c = dp[j - 1][a - 1] + word_cost(a, b, j) + gap_cost(a - 1)
                if c < dp[j][b]:
                    dp[j][b], back[j][b] = c, a
    if dp[n_words - 1][m - 1] == INF:
        return None, None, "no valid split"

    starts, b = [], m - 1                          # walk back to find where each word starts
    for j in range(n_words - 1, 0, -1):
        a = back[j][b]
        starts.append(a)
        b = a - 1
    starts = [0] + sorted(starts)
    ends = [s - 1 for s in starts[1:]] + [m - 1]

    words, chosen_gaps, worst = [], [], 0.0
    for j, (a, b) in enumerate(zip(starts, ends)):
        width = clusters[b][1] - clusters[a][0]
        worst = max(worst, abs(width - r * chars[j]) / (r * chars[j]))
        idxs = []
        for c in clusters[a:b + 1]:
            idxs += c[2]
        words.append([strokes[i] for i in sorted(idxs)])   # keep original writing order
        if j > 0:
            chosen_gaps.append(gaps[a - 1])
    if worst > MAX_WIDTH_ERROR:
        return None, None, f"word widths do not match word lengths (worst error {worst * 100:.0f}%)"
    if chosen_gaps and min(chosen_gaps) < MIN_SEPARATION:
        return None, None, f"a chosen word gap is only {min(chosen_gaps):.0f}px"
    return words, chosen_gaps, None


def contact_sheet(words, path, count=60, cols=5):
    cell_w, cell_h = 260, 120
    rows = (min(count, len(words)) + cols - 1) // cols
    root = ET.Element("svg", {"xmlns": "http://www.w3.org/2000/svg",
                              "width": str(cols * cell_w), "height": str(rows * cell_h),
                              "viewBox": f"0 0 {cols * cell_w} {rows * cell_h}"})
    ET.SubElement(root, "rect", {"width": "100%", "height": "100%", "fill": "white"})
    step = max(1, len(words) // count)                    # spread samples across the dataset
    for n, w in enumerate(words[::step][:count]):
        pts = [p for s in w["strokes"] for p in s]
        xs = [p["x"] for p in pts]
        ys = [p["y"] for p in pts]
        sc = min(1.0, (cell_w - 30) / max(1.0, max(xs) - min(xs)), 70.0 / max(1.0, max(ys) - min(ys)))
        ox = (n % cols) * cell_w + 15
        oy = (n // cols) * cell_h + 8
        d = ""
        for s in w["strokes"]:
            d += "".join(("M" if i == 0 else "L") + f"{ox + (p['x'] - min(xs)) * sc:.1f} {oy + (p['y'] - min(ys)) * sc:.1f}"
                         for i, p in enumerate(s))
            if len(s) == 1:
                d += "h0.1"
        ET.SubElement(root, "path", {"d": d, "fill": "none", "stroke": "#111", "stroke-width": "1.6",
                                     "stroke-linecap": "round", "stroke-linejoin": "round"})
        label = ET.SubElement(root, "text", {"x": str(ox), "y": str(oy + 100),
                                             "font-size": "16", "fill": "#c62828",
                                             "font-family": "sans-serif"})
        label.text = w["text"]
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def main():
    files = sorted(glob.glob(os.path.join(SRC, "line_*.json")))
    os.makedirs(DST, exist_ok=True)
    for old in glob.glob(os.path.join(DST, "word_*.json")):
        os.remove(old)

    words_out, all_gaps, skipped = [], [], []
    for fp in files:
        with open(fp, "r", encoding="utf-8") as f:
            item = json.load(f)
        tokens = item["text"].split()
        parts, gaps, problem = split_line(item["strokes"], tokens)
        if problem:
            skipped.append((os.path.basename(fp), problem))
            continue
        all_gaps += gaps
        for token, ws in zip(tokens, parts):
            x0 = min(p["x"] for s in ws for p in s)
            new = [[{"x": round(p["x"] - x0, 2), "y": round(p["y"], 2), "t": p["t"]} for p in s] for s in ws]
            words_out.append({"text": token, "strokes": new, "source": os.path.basename(fp)})

    # Drop words whose width does not fit their text (probably cut in the wrong place)
    def width(w):
        return max(p["x"] for s in w["strokes"] for p in s)
    ratios = [width(w) / len(w["text"]) for w in words_out]
    med = float(np.median(ratios)) if ratios else 1.0
    kept = [w for w, r in zip(words_out, ratios) if 0.35 * med <= r <= 2.5 * med]
    dropped = len(words_out) - len(kept)

    offsets = []
    for k, w in enumerate(kept):
        with open(os.path.join(DST, f"word_{k:05d}.json"), "w", encoding="utf-8") as f:
            json.dump(w, f, ensure_ascii=False)
        ys = [p["y"] for s in w["strokes"] for p in s]
        offsets.append(BASELINE_Y - float(np.median(ys)))
    stats = {"space_px": float(np.median(all_gaps)) if all_gaps else 25.0,
             "baseline_offset": float(np.median(offsets)) if offsets else 21.0,
             "n_words": len(kept)}
    with open(os.path.join(DST, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f)

    ok_lines = len(files) - len(skipped)
    print(f"Lines split cleanly: {ok_lines} of {len(files)}")
    print(f"Words saved: {len(kept)} (dropped {dropped} with a suspicious width)")
    print(f"Typical space between words: {stats['space_px']:.0f} px | baseline offset: {stats['baseline_offset']:.1f} px")
    if skipped:
        print("\nSkipped lines:")
        for name, why in skipped[:25]:
            print(f"  {name}: {why}")
        if len(skipped) > 25:
            print(f"  ... and {len(skipped) - 25} more")
    if kept:
        contact_sheet(kept, "preview_words.svg")
        print("\nOpen preview_words.svg: every word should be drawn above its (red) text.")


if __name__ == "__main__":
    main()