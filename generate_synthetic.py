#!/usr/bin/env python3
"""Synthetic pen strokes from cursive fonts, matched to YOUR recordings (in recording pixels).

python generate_synthetic.py \
  --font Caveat-VariableFont_wght.ttf ofont.ru_Propisi.ttf /home/a_a/.local/share/fonts/1DejaVuSans-ExtraLight.ttf \
  --use ofont.ru_Propisi.ttf=абвгдежЖзийклмнопрстуфхцчшщъыьэюяё \
  --text my_texts --samples 18000 --preview

"""
import argparse, glob, json, math, os, random
from collections import Counter, deque

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
from skimage.morphology import skeletonize

SS = 6                       # render 6x bigger for a cleaner skeleton
CAP_RATIO = 6.0 / 3.5        # your capital height / lowercase height


# ---------- tracing ----------
def graph(skel):
    pix = set(zip(*[a.tolist() for a in np.nonzero(skel)[::-1]]))      # (x, y)
    adj = {p: set() for p in pix}
    for x, y in pix:
        for dx, dy in ((1, 0), (0, 1), (1, 1), (-1, 1)):
            q = (x + dx, y + dy)
            if q in pix and not (dx and dy and ((x + dx, y) in pix or (x, y + dy) in pix)):
                adj[(x, y)].add(q)
                adj[q].add((x, y))
    return adj


def prune_spurs(adj, max_len):
    """Removes the little side hairs that skeletonizing creates."""
    for end in [p for p in adj if len(adj[p]) == 1]:
        if end not in adj or len(adj[end]) != 1:
            continue
        path, prev, cur = [end], None, end
        while len(path) <= max_len:
            nxt = [n for n in adj[cur] if n != prev]
            if len(nxt) != 1:
                break
            prev, cur = cur, nxt[0]
            path.append(cur)
        if len(path) <= max_len and len(adj[cur]) > 2:
            for p in path[:-1]:
                for n in adj.pop(p):
                    adj[n].discard(p)


def shortest(adj, a, b):
    parent, q = {a: None}, deque([a])
    while q:
        p = q.popleft()
        if p == b:
            break
        for n in adj[p]:
            if n not in parent:
                parent[n] = p
                q.append(n)
    path = [b]
    while parent[path[-1]] is not None:
        path.append(parent[path[-1]])
    return path[::-1]


def straightest(adj, path, options):
    """Of the possible next pixels, picks the one that continues the current direction."""
    cur = path[-1]
    back = path[max(0, len(path) - 8)]
    vx, vy = cur[0] - back[0], cur[1] - back[1]

    def score(n):
        prev, p = cur, n
        for _ in range(7):
            nxt = [m for m in adj[p] if m != prev]
            if len(nxt) != 1:
                break
            prev, p = p, nxt[0]
        dx, dy = p[0] - cur[0], p[1] - cur[1]
        return (vx * dx + vy * dy) / (math.hypot(vx, vy) * math.hypot(dx, dy) + 1e-9)

    return max(sorted(options), key=score)


def trace_component(adj, comp):
    """One pen-down stroke: travel left to right, make side trips (loops, ascenders)
    and retrace back, skipping tiny dead-end stubs."""
    ends = [p for p in comp if len(adj[p]) == 1] or comp
    start = min(ends, key=lambda p: (p[0] - 0.3 * p[1], p))      # left, preferably low
    finish = max(ends, key=lambda p: (p[0] + 0.3 * p[1], p))     # right, preferably low
    spine = shortest(adj, start, finish)
    used = {frozenset(e) for e in zip(spine, spine[1:])}
    path = [start]
    min_branch = 2 * SS  # ignore dead-end hairs shorter than 2 recording pixels

    def free(p):
        return [n for n in adj[p] if frozenset((p, n)) not in used]

    for i, p in enumerate(spine):
        if i:
            path.append(p)
        stack = [p]
        branch_start_idx = len(path) - 1
        going_out = True
        while stack:
            cur = stack[-1]
            options = free(cur)
            if options:
                if not going_out:
                    branch_start_idx = len(path) - 1
                    going_out = True
                n = straightest(adj, path, options)
                used.add(frozenset((cur, n)))
                stack.append(n)
                path.append(n)
            else:
                if going_out:
                    # If the branch we just walked out on is a tiny hair, erase it instead of retracing
                    if len(path) - 1 - branch_start_idx <= min_branch:
                        del path[branch_start_idx + 1:]
                        while len(stack) > 1 and path[-1] != stack[-1]:
                            stack.pop()
                        going_out = False
                        continue
                    going_out = False
                stack.pop()
                if stack:
                    path.append(stack[-1])      # retrace genuine loops/ascenders
    return path


def trace(skel, baseline, xh, stroke_w):
    adj = graph(skel)
    prune_spurs(adj, int(stroke_w * 2.2))
    seen, main, marks = set(), [], []
    for p in sorted(adj):
        if p in seen:
            continue
        comp, q = [p], deque([p])
        seen.add(p)
        while q:
            for n in adj[q.popleft()]:
                if n not in seen:
                    seen.add(n)
                    comp.append(n)
                    q.append(n)
        xs, ys = [c[0] for c in comp], [c[1] for c in comp]
        is_mark = max(ys) < baseline - xh and max(xs) - min(xs) < 1.2 * xh    # dots, breve
        (marks if is_mark else main).append((min(xs), trace_component(adj, comp)))
    return [s for _, s in sorted(main)] + [s for _, s in sorted(marks)]   # marks are written last


# ---------- fonts and measurements ----------
class Font:
    def __init__(self, path, x_px):
        probe = ImageFont.truetype(path, 500)
        x_h = -probe.getbbox("х", anchor="ls")[1]
        self.font = ImageFont.truetype(path, round(500 * x_px * SS / x_h))
        self.xh = x_px * SS
        self.cap = -self.font.getbbox("Н", anchor="ls")[1]
        self.notdef = bytes(self.font.getmask("\U0010FFFF"))
        self.name = os.path.basename(path)
        self.scale_x, self.shear = 1.0, 0.0

    def has(self, c):
        m = self.font.getmask(c)
        return m.getbbox() is not None and bytes(m) != self.notdef
    
    def strokes(self, text):
        """Strokes in recording pixels, baseline at y = 0."""
        l, t, r, b = self.font.getbbox(text, anchor="ls")
        img = Image.new("L", (r - l + 40, b - t + 40), 0)
        ImageDraw.Draw(img).text((20 - l, 20 - t), text, fill=255, font=self.font, anchor="ls")
        binary = np.array(img) > 110
        if not binary.any():
            return []
        skel = skeletonize(binary)
        width = 2 * float(np.median(ndimage.distance_transform_edt(binary)[skel]))
        base = 20 - t
        out = []
        for s in trace(skel, base, self.xh, width):
            a = np.array(s, dtype=float)
            if len(a) >= 7:
                a[:, 0] = ndimage.gaussian_filter1d(a[:, 0], sigma=2.5, mode="nearest")
                a[:, 1] = ndimage.gaussian_filter1d(a[:, 1], sigma=2.5, mode="nearest")
            a = np.concatenate([a[:-1:12], a[-1:]])
            a[:, 1] -= base
            out.append(a / SS)
        return out

def slant_of(words):
    """Average lean (tangent) of the downstrokes. words = list of lists of (n,2) arrays."""
    sx = sy = 0.0
    for strokes in words:
        for a in strokes:
            if len(a) > 1:
                d = np.diff(a, axis=0)
                d = d[(d[:, 1] > 0) & (d[:, 1] > np.abs(d[:, 0]))]     # going down, steeply
                sx -= d[:, 0].sum()
                sy += d[:, 1].sum()
    return sx / sy if sy else 0.0


def width_per_char(words, texts):
    w = [np.ptp(np.concatenate(s)[:, 0]) for s in words if s]
    return sum(w) / sum(len(t) for s, t in zip(words, texts) if s)


def load_real(folder):
    texts, words = [], []
    for fp in sorted(glob.glob(os.path.join(folder, "word_*.json"))):
        with open(fp, encoding="utf-8") as f:
            d = json.load(f)
        strokes = [np.array([(p["x"], p["y"]) for p in s], float) for s in d["strokes"] if s]
        if strokes and d["text"].strip():
            texts.append(d["text"].strip())
            words.append(strokes)
    return texts, words


def pick_font(c, fonts, chosen):
    """The font set with --use for this letter, otherwise the first --font that has it."""
    return chosen.get(c) or next((f for f in fonts if f.has(c)), None)


def render(text, fonts, chosen, rng):
    """Draws each run of letters with its own font, matched to your size, width and slant."""
    runs = []
    for c in text:
        f = pick_font(c, fonts, chosen)
        if runs and runs[-1][0] is f:
            runs[-1][1] += c
        else:
            runs.append([f, c])
    size, lean, offset, out = rng.uniform(0.95, 1.05), rng.uniform(-0.05, 0.05), 0.0, []
    for f, run in runs:
        xh, cap = f.xh / SS, f.cap / SS
        k = np.clip((CAP_RATIO - 1) * xh / max(cap - xh, 1e-6), 0.6, 1.6)
        for a in f.strokes(run):
            x, y = a[:, 0], a[:, 1]
            y = np.where(y < -xh, -xh + (y + xh) * k, y)      # capitals / ascenders height
            x = offset + x * f.scale_x - (f.shear + lean) * y
            out.append([{"x": round(float(px * size), 2), "y": round(float(py * size), 2)} for px, py in zip(x, y)])
        offset += f.font.getlength(run) / SS * f.scale_x
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--font", nargs="+", required=True, help="fonts in order of preference")
    ap.add_argument("--use", nargs="+", default=[], help="letters a given font must draw: FONT.ttf=ДГ")
    ap.add_argument("--text", nargs="+", default=["my_texts"], help=".txt files or folders")
    ap.add_argument("--real", default="dataset", help="your recorded words")
    ap.add_argument("--out", default="synthetic_v2")
    ap.add_argument("--samples", type=int, default=15000)
    ap.add_argument("--x-px", type=float, default=0.0, help="your x-height in recording pixels (0 = detect)")
    ap.add_argument("--preview", action="store_true")
    args = ap.parse_args()
    rng = random.Random(42)

    tokens = []
    for t in args.text:
        for fp in sorted(glob.glob(os.path.join(t, "*.txt"))) if os.path.isdir(t) else [t]:
            with open(fp, encoding="utf-8") as f:
                tokens += f.read().split()
    assert tokens, "no text found"

    x_px = args.x_px
    if not x_px:
        try:
            from style_tools import dataset_geometry
            x_px = dataset_geometry(args.real)["x_height_px"]
        except Exception:
            x_px = 42.0

    real_texts, real_words = load_real(args.real)
    fonts = [Font(p, x_px) for p in args.font]
    real_slant = slant_of(real_words)
    if real_words:
        r_w = width_per_char(real_words, real_texts)
        print(f"Yours: x-height {x_px:.0f} px | {r_w:.1f} px/char = {r_w * 3.5 / x_px:.2f} mm at 3.5 mm "
              f"(38 symbols in 120 mm = 3.16) | slant {math.degrees(math.atan(real_slant)):+.0f} deg")
    chosen = {}
    for item in args.use:
        path, letters = item.rsplit("=", 1)
        f = next((f for f in fonts if f.name == os.path.basename(path)), None)
        assert f, f"{path} must also be listed in --font"
        for c in letters:
            assert f.has(c), f"{f.name} has no glyph for {c}"
            chosen[c] = f
    for f in fonts:
        idx = [i for i, t in enumerate(real_texts) if all(f.has(c) for c in t)]
        idx = rng.sample(idx, min(150, len(idx)))
        texts = [real_texts[i] for i in idx] or rng.sample(tokens, min(150, len(tokens)))
        texts = [t for t in texts if all(f.has(c) for c in t)]
        words = [f.strokes(t) for t in texts]
        font_slant, font_w = slant_of(words), width_per_char(words, texts)
        if real_words:
            f.scale_x = width_per_char([real_words[i] for i in idx], [real_texts[i] for i in idx]) / font_w
        else:
            print("No recorded words found: width and slant are NOT matched.")
            real_slant = font_slant
        f.shear = real_slant - f.scale_x * font_slant
        print(f"{f.name}: {font_w:.1f} px/char, capital/small {f.cap / f.xh:.2f}, "
              f"slant {math.degrees(math.atan(font_slant)):+.0f} deg -> width x{f.scale_x:.2f}")

    chars = sorted(set("".join(tokens)) | set("".join(real_texts)))
    drawn = {c: pick_font(c, fonts, chosen) for c in chars}
    for f in fonts:
        print(f"{f.name} draws: {''.join(c for c in chars if drawn[c] is f)}")
    missing = {c for c in chars if drawn[c] is None}
    if missing:
        print(f"NO font can draw (words skipped): {''.join(sorted(missing))}")
    tokens = [t for t in tokens if not set(t) & missing]

    # every unique word once, drills for rare characters, then frequency-weighted repeats
    unique = sorted(set(tokens))
    counts = Counter("".join(tokens))
    rare = [c for c in chars if counts[c] < 150 and c not in missing]
    drills = ["".join(rng.sample(rare[i:i + 4], len(rare[i:i + 4]))) for i in range(0, len(rare), 4)] * 50
    pool = unique + drills
    pool += rng.choices(tokens, k=max(0, args.samples - len(pool)))
    rng.shuffle(pool)

    if args.preview:
        other = [t for t in pool if any(drawn[c] is not fonts[0] for c in t)]
        sample = other[:14] + [t for t in pool if t not in other][:10]
        img = Image.new("RGB", (1600, 12 * 170), "white")
        d = ImageDraw.Draw(img)
        colors = ["black", "red", "blue", "green", "orange", "purple"]
        for i, t in enumerate(sample):
            ox, oy = 30 + 800 * (i % 2), 110 + 170 * (i // 2)
            for j, s in enumerate(render(t, fonts, chosen, rng)):
                pts = [(ox + p["x"], oy + p["y"]) for p in s]
                d.line(pts if len(pts) > 1 else pts * 2, fill=colors[j % 6], width=2)
                x, y = pts[0]
                d.ellipse((x - 4, y - 4, x + 4, y + 4), fill=colors[j % 6])     # stroke start
        img.save("preview.png")
        print("Saved preview.png (each colour = one stroke, dot = where it starts)")
        return

    os.makedirs(args.out, exist_ok=True)
    for old in glob.glob(os.path.join(args.out, "word_syn*.json")):
        os.remove(old)
    saved = 0
    for text in pool[:args.samples]:
        strokes = render(text, fonts, chosen, rng)
        if not strokes:
            continue
        with open(os.path.join(args.out, f"word_syn{saved:05d}.json"), "w", encoding="utf-8") as out:
            json.dump({"text": text, "strokes": strokes}, out, ensure_ascii=False)
        saved += 1
        if saved % 1000 == 0:
            print(f"  {saved} words")
    print(f"Saved {saved} words in {args.out}/")


if __name__ == "__main__":
    main()