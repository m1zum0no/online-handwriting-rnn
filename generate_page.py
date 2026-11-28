#!/usr/bin/env python3
import argparse
import math
import textwrap
import xml.etree.ElementTree as ET
import numpy as np
import torch
import torch.nn.functional as F
from train import GravesHandwritingModel


@torch.no_grad()
def synthesize_line(model, text, char2idx, mean, std, bias=0.75, device="cpu"):
    model.eval()
    text = text.strip() + " "
    chars = torch.tensor([[char2idx.get(c, 1) for c in text]], dtype=torch.long, device=device)
    U = chars.shape[1]
    char_vecs = model.char_embed(chars)
    u_idx = torch.arange(U, device=device, dtype=torch.float32).view(1, 1, U)

    h1 = torch.zeros(1, model.hidden_size, device=device)
    c1 = torch.zeros(1, model.hidden_size, device=device)
    h2 = torch.zeros(1, model.hidden_size, device=device)
    c2 = torch.zeros(1, model.hidden_size, device=device)
    h3 = torch.zeros(1, model.hidden_size, device=device)
    c3 = torch.zeros(1, model.hidden_size, device=device)

    kappa = torch.zeros(1, model.K, 1, device=device)
    w = torch.zeros(1, 64, device=device)
    x_t = torch.zeros(1, 3, device=device)

    strokes = []
    cur_stroke = [(0.0, 0.0)]
    cur_x, cur_y = 0.0, 0.0

    max_steps = max(400, len(text) * 45)
    for _ in range(max_steps):
        inp1 = torch.cat([x_t, w], dim=-1)
        h1, c1 = model.lstm1(inp1, (h1, c1))

        win_params = model.window_layer(h1)
        alpha, beta, kappa_delta = torch.chunk(win_params, 3, dim=-1)
        alpha = F.softplus(alpha).unsqueeze(-1) + 1e-4
        beta = F.softplus(beta).unsqueeze(-1) + 1e-4
        kappa = kappa + F.softplus(kappa_delta).unsqueeze(-1) * 0.5

        phi = torch.sum(alpha * torch.exp(-beta * (kappa - u_idx) ** 2), dim=1)
        w = torch.bmm(phi.unsqueeze(1), char_vecs).squeeze(1)

        # Stop once attention passes the last character
        if kappa[0, :, 0].mean().item() > U + 0.5:
            break

        inp2 = torch.cat([x_t, w, h1], dim=-1)
        h2, c2 = model.lstm2(inp2, (h2, c2))
        inp3 = torch.cat([x_t, w, h2], dim=-1)
        h3, c3 = model.lstm3(inp3, (h3, c3))

        out = model.mdn_out(torch.cat([h1, h2, h3], dim=-1))[0]
        eos_prob = torch.sigmoid(out[0]).item()
        pi, mu_x, mu_y, sig_x, sig_y, rho = torch.split(out[1:], model.M, dim=-1)

        # Apply neatness bias
        pi = F.softmax(pi * (1.0 + bias), dim=-1)
        sig_x = torch.exp(torch.clamp(sig_x - bias, -6.0, 3.0))
        sig_y = torch.exp(torch.clamp(sig_y - bias, -6.0, 3.0))
        rho = torch.tanh(rho) * 0.995

        comp = torch.multinomial(pi, 1).item()
        mx, my = mu_x[comp].item(), mu_y[comp].item()
        sx, sy = sig_x[comp].item(), sig_y[comp].item()
        r = rho[comp].item()

        z1, z2 = np.random.randn(), np.random.randn()
        nx = mx + sx * z1
        ny = my + sy * (r * z1 + math.sqrt(max(1e-6, 1.0 - r * r)) * z2)

        dx = nx * std[0] + mean[0]
        dy = ny * std[1] + mean[1]
        pen_up = 1.0 if (np.random.rand() < eos_prob) else 0.0

        cur_x += dx
        cur_y += dy
        cur_stroke.append((cur_x, cur_y))

        if pen_up > 0.5:
            if len(cur_stroke) > 1:
                strokes.append(cur_stroke)
            cur_stroke = []

        x_t = torch.tensor([[nx, ny, pen_up]], dtype=torch.float32, device=device)

    if len(cur_stroke) > 1:
        strokes.append(cur_stroke)
    return strokes


def render_a4_svg(lines_strokes, out_path="output_page.svg", page_w_mm=210.0, page_h_mm=297.0,
                  margin_left_mm=20.0, margin_top_mm=20.0, line_spacing_mm=10.0, scale=0.065,
                  show_ruled_lines=False):
    ns = "http://www.w3.org/2000/" + "svg"
    tag = "s" + "vg"
    root = ET.Element(
        tag,
        {
            "xmlns": ns,
            "width": f"{page_w_mm}mm",
            "height": f"{page_h_mm}mm",
            "viewBox": f"0 0 {page_w_mm} {page_h_mm}",
        },
    )
    ET.SubElement(root, "rect", {"width": "100%", "height": "100%", "fill": "white"})

    for row_idx, strokes in enumerate(lines_strokes):
        y_base = margin_top_mm + (row_idx + 1) * line_spacing_mm
        if y_base > page_h_mm - 15.0:
            break

        if show_ruled_lines:
            ET.SubElement(
                root,
                "line",
                {
                    "x1": f"{margin_left_mm:.2f}",
                    "y1": f"{y_base:.2f}",
                    "x2": f"{page_w_mm - 15.0:.2f}",
                    "y2": f"{y_base:.2f}",
                    "stroke": "#cfd8dc",
                    "stroke-width": "0.2",
                },
            )

        for stroke in strokes:
            for i in range(1, len(stroke)):
                x1 = margin_left_mm + stroke[i - 1][0] * scale
                y1 = y_base + stroke[i - 1][1] * scale
                x2 = margin_left_mm + stroke[i][0] * scale
                y2 = y_base + stroke[i][1] * scale

                # Velocity-based ballpoint ink thickness (in mm)
                dist = math.hypot(stroke[i][0] - stroke[i - 1][0], stroke[i][1] - stroke[i - 1][1])
                w_mm = max(0.28, min(0.46, 0.44 - dist * 0.015))

                ET.SubElement(
                    root,
                    "line",
                    {
                        "x1": f"{x1:.3f}",
                        "y1": f"{y1:.3f}",
                        "x2": f"{x2:.3f}",
                        "y2": f"{y2:.3f}",
                        "stroke": "#162447",  # Dark blue ballpoint ink
                        "stroke-width": f"{w_mm:.3f}",
                        "stroke-linecap": "round",
                    },
                )

    ET.ElementTree(root).write(out_path, encoding="utf-8", xml_declaration=True)
    print(f"Generated printable vector page: {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="checkpoints/handwriting_model.pt")
    parser.add_argument("--input", default="input_text.txt", help="UTF-8 text file to render")
    parser.add_argument("--out", default="output_page.svg")
    parser.add_argument("--bias", type=float, default=0.75, help="Neatness (0.3 = messy, 1.0 = neat)")
    parser.add_argument("--chars-per-line", type=int, default=55)
    parser.add_argument("--ruled", action="store_true", help="Draw faint ruled notebook lines")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)

    model = GravesHandwritingModel(vocab_size=len(ckpt["char2idx"])).to(device)
    model.load_state_dict(ckpt["model_state"])

    if not os.path.exists(args.input):
        sample_text = (
            "Конспект по физике: второй закон Ньютона F = m * a.\n"
            "Основное тригонометрическое тождество: sin^2(α) + cos^2(α) = 1.\n"
            "Угловая скорость ω = 2 * π * ν = Δφ / Δt; погрешность ≈ 2%."
        )
        with open(args.input, "w", encoding="utf-8") as f:
            f.write(sample_text)

    with open(args.input, "r", encoding="utf-8") as f:
        raw_paragraphs = [line.strip() for line in f if line.strip()]

    wrapped_lines = []
    for para in raw_paragraphs:
        wrapped_lines.extend(textwrap.wrap(para, width=args.chars_per_line))

    all_strokes = []
    for line in wrapped_lines:
        print(f"Synthesizing: {line}")
        s = synthesize_line(model, line, ckpt["char2idx"], ckpt["mean"], ckpt["std"], bias=args.bias, device=device)
        all_strokes.append(s)

    render_a4_svg(all_strokes, out_path=args.out, show_ruled_lines=args.ruled)


if __name__ == "__main__":
    main()
