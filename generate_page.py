#!/usr/bin/env python3
"""Turns a text file into handwritten A5 pages (SVG), writing word by word.

Usage:   python generate_page.py --input input_text.txt --out notes.svg
Output:  notes_1.svg, notes_2.svg, ...  (one file per page)
"""
import argparse
import glob
import json
import math
import os
import random
import xml.etree.ElementTree as ET

import numpy as np
import torch
import torch.nn.functional as F

from style_tools import dataset_geometry
from train import GravesHandwritingModel, END_IDX

X_HEIGHT_PX = 42.0             # baseline (120) minus x-height line (78) in the recording page
GUIDE_SPAN_PX = 110.0          # typical top-to-bottom height of a written line, in recording pixels


# ==========================================
# 1. Measurements taken from your own words
# ==========================================

def word_stats(data_dir="dataset"):
    path = os.path.join(data_dir, "stats.json")
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    print("WARNING: dataset/stats.json not found, using default measurements.")
    return dict(space_px=25.0, baseline_offset=21.0)


def load_width_model(data_dir="dataset"):
    """Learns how wide each character usually is in your handwriting, so we can tell
    when a generated word came out too narrow (skipped letters) or too wide."""
    texts, widths = [], []
    for fp in sorted(glob.glob(os.path.join(data_dir, "word_*.json"))):
        with open(fp, "r", encoding="utf-8") as f:
            d = json.load(f)
        xs = [p["x"] for s in d["strokes"] for p in s]
        if xs and d["text"]:
            texts.append(d["text"])
            widths.append(max(xs) - min(xs))
    if len(texts) < 20:
        return {"r": 30.0, "w": {}}
    r = sum(widths) / sum(len(t) for t in texts)
    chars = sorted(set("".join(texts)))
    idx = {c: j for j, c in enumerate(chars)}
    A = np.zeros((len(texts), len(chars)))
    for i, t in enumerate(texts):
        for c in t:
            A[i, idx[c]] += 1.0
    y = np.array(widths) - r * np.array([len(t) for t in texts])
    delta = np.linalg.solve(A.T @ A + 5.0 * np.eye(len(chars)), A.T @ y)   # ridge: rare chars stay near average
    return {"r": r, "w": {c: max(0.3 * r, r + delta[j]) for c, j in idx.items()}}


def expected_width(model, text):
    return max(1.0, sum(model["w"].get(c, model["r"]) for c in text))


# ==========================================
# 2. Generating one line of handwriting
# ==========================================

@torch.no_grad()
def synthesize_line(model, text, char2idx, mean, std, bias=0.75, device="cpu", tail_steps=12):
    """Returns (strokes, finished). 'finished' is False if the model never reached the end of the text."""
    model.eval()
    ids = [char2idx.get(c, 1) for c in text.strip()] + [END_IDX]
    chars = torch.tensor([ids], dtype=torch.long, device=device)
    U = chars.shape[1]
    char_vecs = model.char_embed(chars)
    u_idx = torch.arange(U, device=device, dtype=torch.float32).view(1, 1, U)

    H = model.hidden_size
    h1 = torch.zeros(1, H, device=device); c1 = torch.zeros(1, H, device=device)
    h2 = torch.zeros(1, H, device=device); c2 = torch.zeros(1, H, device=device)
    h3 = torch.zeros(1, H, device=device); c3 = torch.zeros(1, H, device=device)

    kappa = torch.zeros(1, model.K, 1, device=device)
    w = torch.zeros(1, 64, device=device)
    x_t = torch.zeros(1, 3, device=device)

    reading_speed = float(model.kappa_scale) * 0.693        # characters per step
    max_steps = int(U / reading_speed * 2.5) + 200

    strokes = []
    cur_stroke = [(0.0, 0.0)]
    cur_x, cur_y = 0.0, 0.0
    finished = False
    last_pen_up = False       # was the previous point the end of a stroke?
    ending = False            # reading head reached <END>: finish the current stroke, then stop
    tail_left = tail_steps

    for step in range(max_steps):
        h1, c1 = model.lstm1(torch.cat([x_t, w], dim=-1), (h1, c1))

        win_params = model.window_layer(h1)
        alpha, beta, kappa_delta = torch.chunk(win_params, 3, dim=-1)
        alpha = F.softplus(alpha).unsqueeze(-1) + 1e-4
        beta = F.softplus(beta).unsqueeze(-1) + 1e-4
        kappa = kappa + F.softplus(kappa_delta).unsqueeze(-1) * model.kappa_scale

        phi = torch.sum(alpha * torch.exp(-beta * (kappa - u_idx) ** 2), dim=1)   # (1, U)
        w = torch.bmm(phi.unsqueeze(1), char_vecs).squeeze(1)

        # When the reading head reaches <END>, let the pen finish its current stroke, then stop
        if not ending and step > 2 and phi[0, -1] > phi[0, :-1].max():
            if last_pen_up or tail_steps <= 0:
                finished = True
                break
            ending = True

        h2, c2 = model.lstm2(torch.cat([x_t, w, h1], dim=-1), (h2, c2))
        h3, c3 = model.lstm3(torch.cat([x_t, w, h2], dim=-1), (h3, c3))

        out = model.mdn_out(torch.cat([h1, h2, h3], dim=-1))[0]
        eos_prob = torch.sigmoid(out[0]).item()
        pi, mu_x, mu_y, sig_x, sig_y, rho = torch.split(out[1:], model.M, dim=-1)

        # "Neatness" bias: favour the most likely options and shrink randomness
        pi = F.softmax(pi * (1.0 + bias), dim=-1)
        sig_x = torch.exp(torch.clamp(sig_x, -4.0, 3.0) - bias) + 1e-2
        sig_y = torch.exp(torch.clamp(sig_y, -4.0, 3.0) - bias) + 1e-2
        rho = torch.tanh(rho) * 0.95

        comp = torch.multinomial(pi, 1).item()
        mx, my = mu_x[comp].item(), mu_y[comp].item()
        sx, sy = sig_x[comp].item(), sig_y[comp].item()
        r = rho[comp].item()

        z1, z2 = np.random.randn(), np.random.randn()
        nx = mx + sx * z1
        ny = my + sy * (r * z1 + math.sqrt(max(1e-6, 1.0 - r * r)) * z2)
        pen_up = 1.0 if np.random.rand() < eos_prob else 0.0

        cur_x += nx * std[0] + mean[0]
        cur_y += ny * std[1] + mean[1]
        cur_stroke.append((cur_x, cur_y))

        if pen_up > 0.5:
            strokes.append(cur_stroke)
            cur_stroke = []
        last_pen_up = pen_up > 0.5

        if ending:
            tail_left -= 1
            if pen_up > 0.5 or tail_left <= 0:
                finished = True
                break

        x_t = torch.tensor([[nx, ny, pen_up]], dtype=torch.float32, device=device)

    if len(cur_stroke) > 0:
        strokes.append(cur_stroke)
    return strokes, finished


# ==========================================
# 3. Cleaning up and placing words
# ==========================================

def smooth(stroke):
    """Very light smoothing to remove tiny sampling jitter (endpoints stay fixed)."""
    if len(stroke) < 4:
        return stroke
    out = stroke.copy()
    out[1:-1] = (stroke[:-2] + 2.0 * stroke[1:-1] + stroke[2:]) / 4.0
    return out


def normalize_word(strokes, baseline_offset, slant_deg=0.0):
    """Moves a word to start at x=0 and puts its baseline at y=0 (negative y = above the line).
    slant_deg > 0 leans the word further to the right, < 0 to the left."""
    arrs = [np.array(s, dtype=np.float64) for s in strokes if len(s) > 0]
    if not arrs:
        return []
    allp = np.concatenate(arrs, axis=0)
    baseline = float(np.median(allp[:, 1])) + baseline_offset
    t = math.tan(math.radians(slant_deg))
    for a in arrs:
        a[:, 1] -= baseline
        a[:, 0] -= a[:, 1] * t          # points above the baseline (negative y) move right when t > 0
    x0 = min(a[:, 0].min() for a in arrs)
    out = []
    for a in arrs:
        a[:, 0] -= x0
        out.append(smooth(a))
    return out


def layout_words(words, avail_px, space_px, wobble=1.2, max_squeeze=0.80):
    """Fits a line of words into avail_px. If slightly too wide (or ending in '-'),
    tightens word gaps and gently narrows words instead of wrapping an orphan word."""
    valid = [w for w in words if w]
    if not valid:
        return []

    widths = [max(a[:, 0].max() for a in w) for w in valid]
    gaps = [space_px * random.uniform(0.85, 1.2) for _ in range(len(valid) - 1)]
    total_w = sum(widths) + sum(gaps)

    # Calculate gentle horizontal compression if the line slightly overflows avail_px
    squeeze = 1.0
    if total_w > avail_px:
        # 1. First shrink inter-word gaps down to 65% of normal space
        min_gaps = [g * 0.65 for g in gaps]
        if sum(widths) + sum(min_gaps) <= avail_px:
            gaps = min_gaps
        else:
            gaps = min_gaps
            # 2. Gently narrow words horizontally so the line fits without wrapping
            needed_squeeze = (avail_px - sum(gaps)) / max(1.0, sum(widths))
            squeeze = max(max_squeeze, needed_squeeze)

    lines, cur, cursor = [], [], 0.0
    for i, w in enumerate(valid):
        gap = gaps[i - 1] if i > 0 else 0.0
        width = widths[i] * squeeze
        # Only wrap if the line is STILL way too long even after max_squeeze
        if cur and cursor + gap + width > avail_px * 1.02:
            lines.append(cur)
            cur, cursor, gap = [], 0.0, 0.0
        start = cursor + gap
        dy = random.gauss(0.0, wobble)
        for a in w:
            b = a.copy()
            b[:, 0] = b[:, 0] * squeeze + start
            b[:, 1] += dy
            cur.append(b)
        cursor = start + width

    if cur:
        lines.append(cur)
    return lines


# ==========================================
# 4. Drawing pages
# ==========================================

def line_path(strokes_px, scale, ox, oy):
    parts = []
    for s in strokes_px:
        xs = ox + s[:, 0] * scale
        ys = oy + s[:, 1] * scale
        if len(s) == 1:
            parts.append(f"M{xs[0]:.2f} {ys[0]:.2f}h0.01")   # a dot
        else:
            parts.append(f"M{xs[0]:.2f} {ys[0]:.2f}" +
                         "".join(f"L{x:.2f} {y:.2f}" for x, y in zip(xs[1:], ys[1:])))
    return "".join(parts)


def smooth_noise(n, rng, corr=1.5):
    """Random numbers with mean 0 and standard deviation about 1. 'corr' = how many points
    it takes for the value to change noticeably (small = quick changes)."""
    if n < 2:
        return np.zeros(n)
    m = int(math.ceil(3 * corr))
    k = np.exp(-0.5 * (np.arange(-m, m + 1) / corr) ** 2)
    z = np.convolve(rng.standard_normal(n + 2 * m), k / k.sum(), mode="valid")[:n]
    return z / math.sqrt((k ** 2).sum() / k.sum() ** 2)


def stroke_polygon(xy, widths, cap_points=5):
    """Outline (as a list of points) of a pen stroke whose thickness changes along its length."""
    n = len(xy)
    if n == 1:
        a = np.linspace(0, 2 * math.pi, 13)[:-1]
        r = widths[0] / 2
        return list(zip(xy[0, 0] + r * np.cos(a), xy[0, 1] + r * np.sin(a)))
    idx = np.arange(n)
    t = xy[np.minimum(idx + 2, n - 1)] - xy[np.maximum(idx - 2, 0)]    # direction over a few points: stable at the ends
    length = np.hypot(t[:, 0], t[:, 1])
    length[length < 1e-9] = 1.0
    t = t / length[:, None]
    nrm = np.stack([-t[:, 1], t[:, 0]], axis=1)
    half = (widths / 2.0)[:, None]
    left, right = xy + nrm * half, xy - nrm * half
    phis = np.linspace(math.pi / 2, -math.pi / 2, cap_points + 2)[1:-1]
    end_cap = [xy[-1] + half[-1] * (math.sin(p) * nrm[-1] + math.cos(p) * t[-1]) for p in phis]
    start_cap = [xy[0] + half[0] * (math.sin(p) * -nrm[0] + math.cos(p) * -t[0]) for p in phis]
    return list(map(tuple, left)) + list(map(tuple, end_cap)) + list(map(tuple, right[::-1])) + list(map(tuple, start_cap))


def line_shapes(strokes_px, scale, ox, oy, ink_width, variation, rng, direction=0.0, detail=1.5, taper=0.0):
    """Draws each stroke as a filled shape whose thickness varies along the stroke:
    random changes (variation, detail) plus an optional 'direction' effect (off by default)."""
    parts = []
    for s in strokes_px:
        xy = np.stack([ox + s[:, 0] * scale, oy + s[:, 1] * scale], axis=1)
        factor = 1.0 + variation * smooth_noise(len(xy), rng, detail)
        if direction != 0 and len(xy) >= 3:
            t = np.gradient(xy, axis=0)
            t = np.stack([np.convolve(t[:, 0], np.ones(3) / 3, mode="same"),
                          np.convolve(t[:, 1], np.ones(3) / 3, mode="same")], axis=1)
            cos2 = (t[:, 0] ** 2 - t[:, 1] ** 2) / np.maximum(t[:, 0] ** 2 + t[:, 1] ** 2, 1e-12)
            factor = factor * (1.0 - direction * cos2)        # direction > 0: vertical thicker; direction < 0: vertical thinner
        if taper > 0 and len(xy) >= 3:
            m = len(xy)
            reach = min(3, (m - 1) // 2)                  # the taper covers the last 3 points
            ramp = np.ones(m)
            for j in range(reach + 1):
                ramp[m - 1 - j] = min(ramp[m - 1 - j], 1.0 - taper * (1.0 - j / max(1, reach)))          # end: thinner
                ramp[j] = min(ramp[j], 1.0 - 0.5 * taper * (1.0 - j / max(1, reach)))                    # start: a little thinner
            factor = factor * ramp
        factor = np.clip(factor, 0.4, 1.6)
        poly = stroke_polygon(xy, ink_width * factor)
        parts.append("M" + "L".join(f"{x:.2f} {y:.2f}" for x, y in poly) + "Z")
    return "".join(parts)


def render_pages(lines, out_path, scale, spacing, margins, ruled, ink_width=0.35, ink_color="#162447",
                 pen_variation=0.0, rng=None, pen_direction=0.0, pen_detail=1.5, pen_taper=0.0,
                 page_size=(210.0, 297.0), mirror=False, first_back=False):
    page_w, page_h = page_size
    ml, mr, mt, mb = margins
    per_page = max(1, int((page_h - mt - mb) / spacing + 1e-6))
    stem, ext = os.path.splitext(out_path)
    ext = ext or ".svg"

    written = []
    for page_idx in range(0, len(lines), per_page):
        page_lines = lines[page_idx:page_idx + per_page]
        back = mirror and (page_idx // per_page + int(first_back)) % 2 == 1
        ml, mr = (margins[1], margins[0]) if back else (margins[0], margins[1])
        root = ET.Element("svg", {
            "xmlns": "http://www.w3.org/2000/svg",
            "width": f"{page_w}mm", "height": f"{page_h}mm",
            "viewBox": f"0 0 {page_w} {page_h}",
        })
        ET.SubElement(root, "rect", {"width": "100%", "height": "100%", "fill": "white"})
        for row, strokes_px in enumerate(page_lines):
            y_base = mt + (row + 1) * spacing
            if ruled:
                ET.SubElement(root, "line", {
                    "x1": f"{ml:.2f}", "y1": f"{y_base:.2f}",
                    "x2": f"{page_w - mr:.2f}", "y2": f"{y_base:.2f}",
                    "stroke": "#cfd8dc", "stroke-width": "0.2"})
            if pen_variation > 0:
                d = line_shapes(strokes_px, scale, ml, y_base, ink_width, pen_variation, rng,
                                pen_direction, pen_detail, pen_taper)
                if d:
                    ET.SubElement(root, "path", {"d": d, "fill": ink_color, "stroke": "none"})
            else:
                d = line_path(strokes_px, scale, ml, y_base)
                if d:
                    ET.SubElement(root, "path", {
                        "d": d, "fill": "none", "stroke": ink_color,
                        "stroke-width": f"{ink_width}", "stroke-linecap": "round",
                        "stroke-linejoin": "round"})
        path = f"{stem}_{page_idx // per_page + 1}{ext}"
        ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
        written.append(path)
    return written


# ==========================================
# 5. Main
# ==========================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="checkpoints/handwriting_model.pt")
    parser.add_argument("--input", default="input_text.txt", help="UTF-8 text file to write out")
    parser.add_argument("--out", default="output_page.svg", help="output name; pages become name_1.svg, name_2.svg ...")
    parser.add_argument("--bias", type=float, default=0.75, help="neatness: 0.3 = messy, 1.0 = very neat")
    parser.add_argument("--scale", type=float, default=0.07, help="mm per recording pixel (0.07 = letters about 3 mm high)")
    parser.add_argument("--x-height-mm", type=float, default=0.0,
                        help="height of small letters in mm (overrides --scale); measure_sample.py suggests a value")
    parser.add_argument("--slant", type=float, default=0.0,
                        help="extra lean in degrees: positive leans right, negative leans left")
    parser.add_argument("--ink-width", type=float, default=0.35, help="pen thickness in mm")
    parser.add_argument("--ink-color", default="#162447", help="ink colour, e.g. #000000 for black")
    parser.add_argument("--pen-variation", type=float, default=0.2,
                        help="how much the pen thickness varies along a stroke (0 = constant, 0.2 = about +-20%%)")
    parser.add_argument("--pen-detail", type=float, default=1.5,
                        help="how quickly the thickness changes along a stroke, in points (smaller = quicker)")
    parser.add_argument("--pen-taper", type=float, default=0.3,
                        help="stroke ends get thinner by this fraction (0 = no taper)")
    parser.add_argument("--pen-direction", type=float, default=0.0,
                        help="positive = vertical parts thicker than horizontal ones, negative = thinner (0 = off)")
    parser.add_argument("--line-spacing", type=float, default=0.0, help="mm between lines; 0 = automatic")
    parser.add_argument("--margin-left", type=float, default=20.0)
    parser.add_argument("--margin-right", type=float, default=15.0)
    parser.add_argument("--margin-top", type=float, default=20.0)
    parser.add_argument("--margin-bottom", type=float, default=15.0)
    parser.add_argument("--candidates", type=int, default=4,
                        help="generate each word this many times and keep the best-looking one")
    parser.add_argument("--tail-steps", type=int, default=12,
                        help="extra steps allowed to finish the last stroke of a word")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--ruled", action="store_true", help="draw faint ruled lines")
    parser.add_argument("--notebook", action="store_true", help="14.5x20.5 cm ringed notebook, 19 lines")
    parser.add_argument("--first-side", choices=["front", "back"], default="front")
    parser.add_argument("--space-mm", type=float, default=0.0, help="space between words; 0 = as recorded")
    args = parser.parse_args()
    page_size = (210.0, 297.0)
    if args.notebook:
        page_size = (145.0, 205.0)
        args.line_spacing = 10.0                                  # 10 mm between baselines
        args.x_height_mm = args.x_height_mm or 4.5                # bump from 3.5 -> 4.5 mm to compensate for dataset x_height_px
        args.space_mm = args.space_mm or 4.5                      # 4.5 mm between words
        args.margin_left, args.margin_right = 14.0, 11.0          # 1.4 cm left, 1.1 cm right
        args.margin_top = 6.0                                     # first baseline at 16.0 mm
        args.margin_bottom = 9.0                                  # 19 lines total

    if args.seed is not None:
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    model = GravesHandwritingModel(vocab_size=len(ckpt["char2idx"]), **ckpt["config"]).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    char2idx, mean, std = ckpt["char2idx"], ckpt["mean"], ckpt["std"]
    print(f"Loaded model from epoch {ckpt.get('epoch', '?')} (validation loss {ckpt.get('val_loss', float('nan')):.3f})")

    stats = word_stats()
    width_model = load_width_model()

    if not os.path.exists(args.input):
        with open(args.input, "w", encoding="utf-8") as f:
            f.write("Конспект по физике: второй закон Ньютона F = m * a.\n"
                    "Угловая скорость ω = 2 * π * ν = Δφ / Δt; погрешность ≈ 2%.")
    with open(args.input, "r", encoding="utf-8") as f:
        paragraphs = [line.strip() for line in f if line.strip()]

    unknown = sorted({c for p in paragraphs for c in p if c not in char2idx and not c.isspace()})
    if unknown:
        print(f"WARNING: not in your handwriting data, will look wrong: {''.join(unknown)}")

    geom = dataset_geometry()
    x_height_px = X_HEIGHT_PX if args.notebook else (geom["x_height_px"] if geom else X_HEIGHT_PX)
    scale = args.x_height_mm / x_height_px if args.x_height_mm else args.scale
    # Calibrate horizontal width so ~38 characters (including spaces) fit 120 mm
    avail_w = page_size[0] - args.margin_left - args.margin_right

    avail_w = page_size[0] - args.margin_left - args.margin_right
    spacing = args.line_spacing or max(6.0, GUIDE_SPAN_PX * scale)
    margins = (args.margin_left, args.margin_right, args.margin_top, args.margin_bottom)

    total_words = sum(len(p.split()) for p in paragraphs)
    print(f"{total_words} words | letter height about {x_height_px * scale:.1f} mm | line spacing {spacing:.1f} mm")

    lines, done = [], 0
    for para in paragraphs:
        words = []
        for token in para.split():
            expected = expected_width(width_model, token)
            best = None
            for _ in range(max(1, args.candidates)):
                strokes, finished = synthesize_line(model, token, char2idx, mean, std,
                                                    bias=args.bias, device=device,
                                                    tail_steps=args.tail_steps)
                norm = normalize_word(strokes, stats["baseline_offset"], args.slant)
                if not norm:
                    continue
                width = max(a[:, 0].max() for a in norm)
                score = abs(width - expected) / expected + (0.0 if finished else 1.0)
                if best is None or score < best[0]:
                    best = (score, norm)
            if best is None:
                print(f"  note: could not generate: {token}")
                words.append([])
            else:
                if best[0] > 0.5:
                    print(f"  note: this word probably looks off: {token}")
                # Recorded writing was a bit wider than the real handwriting 
                # words.append([a * [0.88, 1.0] for a in best[1]])
                words.append([a for a in best[1]])

            done += 1
            if done % 10 == 0 or done == total_words:
                print(f"  {done}/{total_words} words")
        is_hyphenated = para.rstrip().endswith("-")
        lines += layout_words(
            words,
            avail_w / scale,
            args.space_mm / scale if args.space_mm else stats["space_px"],
            max_squeeze=0.72 if is_hyphenated else 0.80,
        )

    for path in render_pages(lines, args.out, scale, spacing, margins, args.ruled, args.ink_width, args.ink_color,
                           args.pen_variation, np.random.default_rng(args.seed),
                           args.pen_direction, args.pen_detail, args.pen_taper,
                           page_size, args.notebook, args.first_side == "back"):
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
