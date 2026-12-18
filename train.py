#!/usr/bin/env python3
import glob
import json
import math
import os
import random
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

def log(*args):
    """Print and also append to training_log.txt (so you can read it later)."""
    import builtins
    builtins.print(*args)
    with open("training_log.txt", "a", encoding="utf-8") as f:
        builtins.print(*args, file=f)


# ==========================================
# Settings you may want to change
# ==========================================
STEP_PX = 4.0        # distance between resampled points (bigger = shorter sequences, faster)
RARE_BELOW = 30      # characters seen fewer times than this get their lines repeated
MAX_REPEAT = 4       # a line is repeated at most this many times per epoch
VAL_FRACTION = 0.1   # share of lines kept aside to check for memorizing
END_IDX = 2          # index of the special <END> token (end of the text)


# ==========================================
# 1. Stroke preprocessing
# ==========================================

def resample_strokes(strokes, step_px=STEP_PX):
    """Remove duplicate tablet packets, then place points evenly along the pen path."""
    pts = []
    for stroke in strokes:
        if not stroke:
            continue
        # 1) drop points where the pen barely moved
        clean = [stroke[0]]
        for p in stroke[1:]:
            if math.hypot(p["x"] - clean[-1]["x"], p["y"] - clean[-1]["y"]) >= 0.8:
                clean.append(p)
        if len(clean) == 1:
            pts.append((clean[0]["x"], clean[0]["y"], 1.0))
            continue

        # 2) walk along the path and drop a point every step_px
        resampled = [(clean[0]["x"], clean[0]["y"])]
        carry = 0.0  # distance walked since the last dropped point
        for a, b in zip(clean[:-1], clean[1:]):
            x0, y0, x1, y1 = a["x"], a["y"], b["x"], b["y"]
            seg = math.hypot(x1 - x0, y1 - y0)
            if seg < 1e-9:
                continue
            d = step_px - carry  # distance into this segment where the next point goes
            while d <= seg:
                t = d / seg
                resampled.append((x0 + t * (x1 - x0), y0 + t * (y1 - y0)))
                d += step_px
            carry = seg - (d - step_px)

        end = (clean[-1]["x"], clean[-1]["y"])
        if len(resampled) > 1 and math.hypot(end[0] - resampled[-1][0], end[1] - resampled[-1][1]) < 1.0:
            resampled[-1] = end
        else:
            resampled.append(end)

        for idx, (rx, ry) in enumerate(resampled):
            pen_up = 1.0 if idx == len(resampled) - 1 else 0.0
            pts.append((rx, ry, pen_up))

    if len(pts) < 2:
        return np.zeros((1, 3), dtype=np.float32)

    arr = np.array(pts, dtype=np.float32)
    dx = np.diff(arr[:, 0], prepend=arr[0, 0])
    dy = np.diff(arr[:, 1], prepend=arr[0, 1])
    return np.stack([dx, dy, arr[:, 2]], axis=1)


def augment(seq):
    """Slightly resize / tilt / slant a line so repeated copies are not identical."""
    out = seq.copy()
    dx, dy = out[:, 0].copy(), out[:, 1].copy()

    size = random.uniform(0.9, 1.1)
    sx = size
    sy = size * random.uniform(0.95, 1.05)
    shear = random.uniform(-0.15, 0.15)
    angle = math.radians(random.uniform(-3.0, 3.0))

    dx2 = sx * (dx + shear * dy)
    dy2 = sy * dy
    out[:, 0] = math.cos(angle) * dx2 - math.sin(angle) * dy2
    out[:, 1] = math.sin(angle) * dx2 + math.cos(angle) * dy2
    return out


class HandwritingDataset(Dataset):
    def __init__(self, samples, std, augment_data):
        self.samples = samples      # list of (encoded_text, raw_sequence_in_pixels)
        self.std = std
        self.augment_data = augment_data

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        text_ids, seq = self.samples[idx]
        seq = augment(seq) if self.augment_data else seq.copy()
        seq[:, :2] = seq[:, :2] / self.std
        return text_ids, seq.astype(np.float32)


def build_datasets(data_dir="dataset", val_fraction=VAL_FRACTION, seed=0, init=None):
    files = sorted(fp for d in data_dir.split(",") for kind in ("line", "word", "sample")
                   for fp in glob.glob(os.path.join(d, f"{kind}_*.json")))
    if not files:
        raise RuntimeError(f"No line_*.json or word_*.json or sample_*.json files found in {data_dir}/")

    items = []
    for fp in files:
        with open(fp, "r", encoding="utf-8") as f:
            item = json.load(f)
        text = item["text"].strip()
        seq = resample_strokes(item["strokes"])
        if len(seq) < 4 or len(text) == 0:
            continue
        items.append((text, seq))
    if len(items) < 5:
        raise RuntimeError(f"Only {len(items)} usable samples found - need at least 5.")

    # Vocabulary: 0 = padding, 1 = unknown, 2 = end-of-text
    all_chars = Counter()
    for text, _ in items:
        all_chars.update(text)
    vocab = ["<PAD>", "<UNK>", "<END>"] + sorted(all_chars.keys())
    if init:        # keep the pretrained character numbers, add new characters at the end
        old = sorted(init["char2idx"], key=init["char2idx"].get)
        vocab = old + [c for c in vocab if c not in init["char2idx"]]
    char2idx = {c: i for i, c in enumerate(vocab)}
    idx2char = {i: c for i, c in enumerate(vocab)}

    # Split lines into training and validation
    order = list(range(len(items)))
    random.Random(seed).shuffle(order)
    n_val = max(1, round(len(items) * val_fraction))
    val_items = [items[i] for i in order[:n_val]]
    train_items = [items[i] for i in order[n_val:]]

    # Scale factor: typical pen-down step size (jumps between strokes are ignored,
    # and no mean is subtracted)
    deltas = []
    for _, s in train_items:
        pen_was_down = s[:-1, 2] == 0
        deltas.append(s[1:, :2][pen_was_down])
    deltas = np.concatenate(deltas, axis=0)
    std = np.sqrt((deltas ** 2).mean(axis=0)) + 1e-6
    mean = np.zeros(2, dtype=np.float32)

    # How fast should the "reading head" move at the start? (characters per step)
    ratio = float(np.mean([(len(t) + 1) / len(s) for t, s in train_items]))
    kappa_scale = ratio / 0.693  # 0.693 = softplus(0), the starting value inside the model

    def encode(text):
        return np.array([char2idx.get(c, 1) for c in text] + [END_IDX], dtype=np.int64)

    if init:        # the network only understands the scale it was pretrained with
        std, mean, kappa_scale = init["std"], init["mean"], init["kappa_scale"]

    # Repeat lines that contain rare characters (augmentation makes each copy different)
    train_counts = Counter()
    for text, _ in train_items:
        train_counts.update(text)
    rare_chars = {c for c, n in train_counts.items() if n < RARE_BELOW}

    train_samples = []
    for text, seq in train_items:
        repeat = 1
        rare_in_line = sum(1 for c in text if c in rare_chars)
        if rare_in_line > 0:
            repeat = min(MAX_REPEAT, 1 + rare_in_line)
        for _ in range(repeat):
            train_samples.append((encode(text), seq))
    val_samples = [(encode(text), seq) for text, seq in val_items]

    log(f"Lines: {len(train_items)} train / {len(val_items)} validation "
          f"-> {len(train_samples)} training samples per epoch")
    log(f"Average points per line: {np.mean([len(s) for _, s in items]):.0f} | "
          f"Vocabulary size: {len(vocab)}")
    log(f"Reading speed at start: {ratio:.4f} characters per step")
    log(f"Rare characters (boosted): {''.join(sorted(rare_chars))}")

    info = dict(char2idx=char2idx, idx2char=idx2char, mean=mean, std=std, kappa_scale=kappa_scale)
    return (HandwritingDataset(train_samples, std, True),
            HandwritingDataset(val_samples, std, False), info)


def collate_fn(batch):
    texts, seqs = zip(*batch)
    max_t = max(len(t) for t in texts)
    max_s = max(len(s) for s in seqs)

    padded_t = torch.zeros(len(batch), max_t, dtype=torch.long)
    t_mask = torch.zeros(len(batch), max_t, dtype=torch.float32)
    padded_s = torch.zeros(len(batch), max_s, 3, dtype=torch.float32)
    s_mask = torch.zeros(len(batch), max_s - 1, dtype=torch.float32)

    for i, (t, s) in enumerate(zip(texts, seqs)):
        padded_t[i, :len(t)] = torch.from_numpy(t)
        t_mask[i, :len(t)] = 1.0
        padded_s[i, :len(s)] = torch.from_numpy(s)
        s_mask[i, :len(s) - 1] = 1.0

    return padded_t, t_mask, padded_s, s_mask


# ==========================================
# 2. Graves LSTM + Gaussian Window + MDN
# ==========================================

class GravesHandwritingModel(nn.Module):
    def __init__(self, vocab_size, hidden_size=256, num_gaussians=10, num_mixtures=20,
                 dropout=0.2, kappa_scale=0.05):
        super().__init__()
        self.hidden_size = hidden_size
        self.K = num_gaussians
        self.M = num_mixtures

        self.char_embed = nn.Embedding(vocab_size, 64, padding_idx=0)
        self.lstm1 = nn.LSTMCell(3 + 64, hidden_size)
        self.window_layer = nn.Linear(hidden_size, 3 * num_gaussians)
        self.lstm2 = nn.LSTMCell(3 + 64 + hidden_size, hidden_size)
        self.lstm3 = nn.LSTMCell(3 + 64 + hidden_size, hidden_size)
        self.drop = nn.Dropout(dropout)
        self.mdn_out = nn.Linear(hidden_size * 3, 1 + 6 * num_mixtures)

        # saved inside the checkpoint automatically
        self.register_buffer("kappa_scale", torch.tensor(float(kappa_scale)))

    def forward(self, strokes, chars, char_mask, return_attention=False):
        B, T, _ = strokes.shape
        U = chars.shape[1]
        device = strokes.device

        char_vecs = self.char_embed(chars)
        u_idx = torch.arange(U, device=device, dtype=torch.float32).view(1, 1, U)

        h1 = torch.zeros(B, self.hidden_size, device=device)
        c1 = torch.zeros(B, self.hidden_size, device=device)
        h2 = torch.zeros(B, self.hidden_size, device=device)
        c2 = torch.zeros(B, self.hidden_size, device=device)
        h3 = torch.zeros(B, self.hidden_size, device=device)
        c3 = torch.zeros(B, self.hidden_size, device=device)

        kappa = torch.zeros(B, self.K, 1, device=device)
        w = torch.zeros(B, 64, device=device)

        hidden_states = []
        attention = []
        for t in range(T):
            x_t = strokes[:, t, :]
            h1, c1 = self.lstm1(torch.cat([x_t, w], dim=-1), (h1, c1))

            win_params = self.window_layer(h1)
            alpha, beta, kappa_delta = torch.chunk(win_params, 3, dim=-1)
            alpha = F.softplus(alpha).unsqueeze(-1) + 1e-4
            beta = F.softplus(beta).unsqueeze(-1) + 1e-4
            kappa = kappa + F.softplus(kappa_delta).unsqueeze(-1) * self.kappa_scale

            phi = torch.sum(alpha * torch.exp(-beta * (kappa - u_idx) ** 2), dim=1)
            phi = phi * char_mask
            w = torch.bmm(phi.unsqueeze(1), char_vecs).squeeze(1)

            h2, c2 = self.lstm2(torch.cat([x_t, w, self.drop(h1)], dim=-1), (h2, c2))
            h3, c3 = self.lstm3(torch.cat([x_t, w, self.drop(h2)], dim=-1), (h3, c3))

            hidden_states.append(torch.cat([h1, h2, h3], dim=-1))
            if return_attention:
                attention.append(phi)

        # output layer applied once for all time steps (faster)
        out = self.mdn_out(self.drop(torch.stack(hidden_states, dim=1)))
        if return_attention:
            return out, torch.stack(attention, dim=1)
        return out


def mdn_loss(params, targets, mask, M=20):
    eos_logit = params[..., 0]
    pi, mu_x, mu_y, sig_x, sig_y, rho = torch.split(params[..., 1:], M, dim=-1)

    log_pi = F.log_softmax(pi, dim=-1)
    # sigma can never shrink below 0.01 (prevents the loss from "cheating" toward -infinity)
    sig_x = torch.exp(torch.clamp(sig_x, -4.0, 3.0)) + 1e-2
    sig_y = torch.exp(torch.clamp(sig_y, -4.0, 3.0)) + 1e-2
    rho = torch.tanh(rho) * 0.95

    dx = targets[..., 0].unsqueeze(-1)
    dy = targets[..., 1].unsqueeze(-1)
    eos_target = targets[..., 2]

    nx = (dx - mu_x) / sig_x
    ny = (dy - mu_y) / sig_y
    z = nx ** 2 + ny ** 2 - 2.0 * rho * nx * ny
    one_minus_rho2 = 1.0 - rho ** 2

    log_norm = (
        -0.5 * z / one_minus_rho2
        - torch.log(2.0 * math.pi * sig_x * sig_y * torch.sqrt(one_minus_rho2))
    )
    stroke_nll = -torch.logsumexp(log_pi + log_norm, dim=-1)
    eos_nll = F.binary_cross_entropy_with_logits(eos_logit, eos_target, reduction="none")

    loss = (stroke_nll + eos_nll) * mask
    return loss.sum() / (mask.sum() + 1e-6)


# ==========================================
# 3. Training helpers
# ==========================================

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    total = 0.0
    for chars, c_mask, strokes, s_mask in loader:
        chars, c_mask = chars.to(device), c_mask.to(device)
        strokes, s_mask = strokes.to(device), s_mask.to(device)
        out = model(strokes[:, :-1, :], chars, c_mask)
        total += mdn_loss(out, strokes[:, 1:, :], s_mask, M=model.M).item()
    return total / len(loader)


@torch.no_grad()
def report_alignment(model, loader, device):
    """Shows which character the model is 'reading' at 25/50/75/100% of a line."""
    model.eval()
    chars, c_mask, strokes, s_mask = next(iter(loader))
    chars, c_mask = chars.to(device), c_mask.to(device)
    strokes, s_mask = strokes.to(device), s_mask.to(device)
    _, phi = model(strokes[:, :-1, :], chars, c_mask, return_attention=True)
    n_steps = int(s_mask[0].sum().item())
    n_chars = int(c_mask[0].sum().item())
    peaks = []
    for frac in (0.25, 0.5, 0.75, 1.0):
        t = max(0, min(n_steps - 1, int(n_steps * frac) - 1))
        peaks.append(phi[0, t].argmax().item())
    log(f"  Alignment check: reading character #{peaks} of {n_chars} "
          f"(healthy = numbers grow steadily, roughly {[round(n_chars*f) for f in (0.25,0.5,0.75,1.0)]})")


def train(data_dir="dataset", epochs=100, batch_size=8, lr=5e-4, warmup_steps=200, resume="", init="", out_dir="checkpoints"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Training on device: {device}")

    pre = torch.load(init, map_location=device, weights_only=False) if init else None
    train_ds, val_ds, info = build_datasets(data_dir, init=pre)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    config = dict(hidden_size=256, num_gaussians=10, num_mixtures=20, dropout=0.2)
    model = GravesHandwritingModel(
        vocab_size=len(info["char2idx"]), kappa_scale=info["kappa_scale"], **config
    ).to(device)

    best_val = float("inf")        # not taken from --init: synthetic loss is not comparable
    if pre:
        state = dict(pre["model_state"])
        emb = model.char_embed.weight.detach().clone()
        old_emb = state["char_embed.weight"]
        emb[:len(old_emb)] = old_emb
        state["char_embed.weight"] = emb
        model.load_state_dict(state)
        log(f"Fine-tuning from {init} ({len(emb) - len(old_emb)} new characters)")
    if resume and os.path.isfile(resume):
        ckpt = torch.load(resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        best_val = ckpt.get("val_loss", float("inf"))
        log(f"Resumed weights from {resume} (starting best_val = {best_val:.3f})")

    # Warm-start lookalike characters from their high-frequency synthetic twins
    HOMOGLYPH_GROUPS = [
        ("е", "e", "ѐ", "ё"), ("о", "o"), ("а", "a"), ("с", "c"), ("р", "p"), ("х", "x"), ("у", "y"),
        ("Е", "E", "Ё"), ("О", "O"), ("А", "A"), ("С", "C"), ("Р", "P"), ("Х", "X"), ("Т", "T"),
        ("М", "M"), ("Н", "H"), ("В", "B"), ("К", "K"), ('"', "»", "«"), 
        ("∆", "Δ"), ("-", "−", "–", "—"), ("·", "⋅", "∗"), ("/", "∕"),
    ]
    char2idx = info["char2idx"]
    with torch.no_grad():
        for group in HOMOGLYPH_GROUPS:
            ids = [char2idx[c] for c in group if c in char2idx]
            if len(ids) > 1:
                src_id = ids[0]
                for dst_id in ids[1:]:
                    model.char_embed.weight[dst_id].copy_(model.char_embed.weight[src_id])
                    
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    # optimizer = torch.optim.AdamW([
    #     {"params": model.char_embed.parameters(), "lr": lr * 5.0},
    #     {"params": [p for n, p in model.named_parameters() if not n.startswith("char_embed")], "lr": lr},
    # ], weight_decay=1e-4)

    total_steps = epochs * len(train_loader)

    def lr_factor(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)

    os.makedirs(out_dir, exist_ok=True)

    # If validation loss doesn't improve for 35 epochs, training exits.
    epochs_no_improve = 0
    patience = 35

    def save(path, epoch, val_loss):
        torch.save({
            "model_state": model.state_dict(),
            "config": config,
            "char2idx": info["char2idx"],
            "idx2char": info["idx2char"],
            "mean": info["mean"],
            "std": info["std"],
            "kappa_scale": info["kappa_scale"],
            "step_px": STEP_PX,
            "epoch": epoch,
            "val_loss": val_loss,
        }, path)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for chars, c_mask, strokes, s_mask in train_loader:
            chars, c_mask = chars.to(device), c_mask.to(device)
            strokes, s_mask = strokes.to(device), s_mask.to(device)

            optimizer.zero_grad()
            out = model(strokes[:, :-1, :], chars, c_mask)
            loss = mdn_loss(out, strokes[:, 1:, :], s_mask, M=model.M)
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()

        train_loss = total_loss / len(train_loader)
        val_loss = evaluate(model, val_loader, device)

        if val_loss < best_val:
            best_val = val_loss
            epochs_no_improve = 0
            save(os.path.join(out_dir, "handwriting_model.pt"), epoch, val_loss)
        else:
            epochs_no_improve += 1

        if epoch % 5 == 0 or epoch == 1:
            log(f"Epoch {epoch:03d}/{epochs} | train {train_loss:.3f} | "
                  f"validation {val_loss:.3f} | best {best_val:.3f}")
        if epoch % 25 == 0:
            report_alignment(model, val_loader, device)
            save(os.path.join(out_dir, "last.pt"), epoch, val_loss)

        # Early exit when training is stuck.
        if epochs_no_improve >= patience:
            log(f"Early stopping at epoch {epoch} (no improvement for {patience} epochs).")
            break


    save(os.path.join(out_dir, "last.pt"), epochs, val_loss)
    log(f"Done. Best validation loss {best_val:.3f} saved in {out_dir}/handwriting_model.pt")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset", help="folder with line_*.json or word_*.json")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--resume", default="", help="specify 'checkpoints/handwriting_model.pt' if want to resume")

    ap.add_argument("--init", default="", help="pretrained checkpoint to fine-tune from")
    ap.add_argument("--out", default="checkpoints", help="folder for the checkpoints")
    a = ap.parse_args()
    train(init=a.init, out_dir=a.out, data_dir=a.data, epochs=a.epochs, batch_size=a.batch, lr=a.lr, resume=a.resume)