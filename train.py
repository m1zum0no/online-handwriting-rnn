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

# ==========================================
# 1. Stroke Preprocessing & Rare-Char Oversampling
# ==========================================

def resample_strokes(strokes, step_px=3.5):
    """Filters duplicate 266Hz tablet packets and resamples evenly in space."""
    pts = []
    for stroke in strokes:
        if not stroke:
            continue
        # Filter stationary duplicates
        clean = [stroke[0]]
        for p in stroke[1:]:
            if math.hypot(p["x"] - clean[-1]["x"], p["y"] - clean[-1]["y"]) >= 0.8:
                clean.append(p)
        if len(clean) == 1:
            pts.append((clean[0]["x"], clean[0]["y"], 1.0))
            continue

        # Resample along polyline at fixed step_px intervals
        resampled = [(clean[0]["x"], clean[0]["y"])]
        acc = 0.0
        for i in range(1, len(clean)):
            x0, y0 = clean[i - 1]["x"], clean[i - 1]["y"]
            x1, y1 = clean[i]["x"], clean[i]["y"]
            seg_len = math.hypot(x1 - x0, y1 - y0)
            if seg_len < 1e-6:
                continue
            while acc + step_px <= seg_len:
                t = (step_px - acc) / seg_len
                nx = x0 + t * (x1 - x0)
                ny = y0 + t * (y1 - y0)
                resampled.append((nx, ny))
                x0, y0 = nx, ny
                seg_len = math.hypot(x1 - x0, y1 - y0)
                acc = 0.0
            acc += seg_len
        resampled.append((clean[-1]["x"], clean[-1]["y"]))

        for idx, (rx, ry) in enumerate(resampled):
            pen_up = 1.0 if idx == len(resampled) - 1 else 0.0
            pts.append((rx, ry, pen_up))

    if len(pts) < 2:
        return np.zeros((1, 3), dtype=np.float32)

    # Convert to relative offsets (dx, dy, pen_up)
    arr = np.array(pts, dtype=np.float32)
    dx = np.diff(arr[:, 0], prepend=arr[0, 0])
    dy = np.diff(arr[:, 1], prepend=arr[0, 1])
    pen_up = arr[:, 2]
    return np.stack([dx, dy, pen_up], axis=1)


class HandwritingDataset(Dataset):
    def __init__(self, data_dir="dataset", oversample_rare=True):
        files = sorted(glob.glob(os.path.join(data_dir, "line_*.json")))
        if not files:
            raise RuntimeError(f"No line_*.json files found in {data_dir}/")

        raw_items = []
        char_counts = Counter()

        for fp in files:
            with open(fp, "r", encoding="utf-8") as f:
                item = json.load(f)
            text = item["text"].strip()
            seq = resample_strokes(item["strokes"])
            if len(seq) < 10 or len(text) == 0:
                continue
            raw_items.append((text, seq))
            char_counts.update(text)

        # Build vocabulary (0 = <PAD>, 1 = <UNK>)
        vocab = ["<PAD>", "<UNK>"] + sorted(char_counts.keys())
        self.char2idx = {c: i for i, c in enumerate(vocab)}
        self.idx2char = {i: c for i, c in enumerate(vocab)}

        # Compute global dx/dy normalization stats
        all_deltas = np.concatenate([s[:, :2] for _, s in raw_items], axis=0)
        self.mean = all_deltas.mean(axis=0)
        self.std = all_deltas.std(axis=0) + 1e-6

        # Oversample lines containing rare characters (count < 12)
        rare_chars = {c for c, cnt in char_counts.items() if cnt < 12}
        self.samples = []
        for text, seq in raw_items:
            norm_seq = seq.copy()
            norm_seq[:, :2] = (norm_seq[:, :2] - self.mean) / self.std
            encoded = np.array([self.char2idx.get(c, 1) for c in text], dtype=np.int64)

            repeat = 1
            if oversample_rare:
                rare_in_line = sum(1 for c in text if c in rare_chars)
                if rare_in_line > 0:
                    repeat = min(4, 1 + rare_in_line)
            for _ in range(repeat):
                self.samples.append((encoded, norm_seq))

        print(f"Loaded {len(raw_items)} unique lines -> {len(self.samples)} training samples (with rare-symbol oversampling).")
        print(f"Vocabulary size: {len(vocab)} | Rare chars boosted: {''.join(sorted(rare_chars))}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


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
    def __init__(self, vocab_size, hidden_size=384, num_gaussians=10, num_mixtures=20):
        super().__init__()
        self.hidden_size = hidden_size
        self.K = num_gaussians
        self.M = num_mixtures

        self.char_embed = nn.Embedding(vocab_size, 64, padding_idx=0)
        self.lstm1 = nn.LSTMCell(3 + 64, hidden_size)
        self.window_layer = nn.Linear(hidden_size, 3 * num_gaussians)
        self.lstm2 = nn.LSTMCell(3 + 64 + hidden_size, hidden_size)
        self.lstm3 = nn.LSTMCell(3 + 64 + hidden_size, hidden_size)

        # Output: 1 end-of-stroke logit + 6 * M mixture params (pi, mu_x, mu_y, sig_x, sig_y, rho)
        self.mdn_out = nn.Linear(hidden_size * 3, 1 + 6 * num_mixtures)

    def forward(self, strokes, chars, char_mask):
        B, T, _ = strokes.shape
        U = chars.shape[1]
        device = strokes.device

        char_vecs = self.char_embed(chars)  # (B, U, 64)
        u_idx = torch.arange(U, device=device, dtype=torch.float32).view(1, 1, U)

        h1 = torch.zeros(B, self.hidden_size, device=device)
        c1 = torch.zeros(B, self.hidden_size, device=device)
        h2 = torch.zeros(B, self.hidden_size, device=device)
        c2 = torch.zeros(B, self.hidden_size, device=device)
        h3 = torch.zeros(B, self.hidden_size, device=device)
        c3 = torch.zeros(B, self.hidden_size, device=device)

        kappa = torch.zeros(B, self.K, 1, device=device)
        w = torch.zeros(B, 64, device=device)

        outputs = []
        for t in range(T):
            x_t = strokes[:, t, :]
            inp1 = torch.cat([x_t, w], dim=-1)
            h1, c1 = self.lstm1(inp1, (h1, c1))

            # Soft-window attention
            win_params = self.window_layer(h1)
            alpha, beta, kappa_delta = torch.chunk(win_params, 3, dim=-1)
            alpha = F.softplus(alpha).unsqueeze(-1) + 1e-4
            beta = F.softplus(beta).unsqueeze(-1) + 1e-4
            kappa = kappa + F.softplus(kappa_delta).unsqueeze(-1) * 0.5

            phi = torch.sum(alpha * torch.exp(-beta * (kappa - u_idx) ** 2), dim=1)  # (B, U)
            phi = phi * char_mask
            w = torch.bmm(phi.unsqueeze(1), char_vecs).squeeze(1)  # (B, 64)

            inp2 = torch.cat([x_t, w, h1], dim=-1)
            h2, c2 = self.lstm2(inp2, (h2, c2))

            inp3 = torch.cat([x_t, w, h2], dim=-1)
            h3, c3 = self.lstm3(inp3, (h3, c3))

            out_t = self.mdn_out(torch.cat([h1, h2, h3], dim=-1))
            outputs.append(out_t)

        return torch.stack(outputs, dim=1)  # (B, T, 1 + 6*M)


def mdn_loss(params, targets, mask, M=20):
    eos_logit = params[..., 0]
    pi, mu_x, mu_y, sig_x, sig_y, rho = torch.split(params[..., 1:], M, dim=-1)

    log_pi = F.log_softmax(pi, dim=-1)
    sig_x = torch.exp(torch.clamp(sig_x, -6.0, 4.0))
    sig_y = torch.exp(torch.clamp(sig_y, -6.0, 4.0))
    rho = torch.tanh(rho) * 0.995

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
# 3. Training Loop
# ==========================================

def train(epochs=150, batch_size=8, lr=1e-3):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")

    dataset = HandwritingDataset("dataset", oversample_rare=True)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)

    model = GravesHandwritingModel(vocab_size=len(dataset.char2idx)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    os.makedirs("checkpoints", exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for chars, c_mask, strokes, s_mask in loader:
            chars, c_mask = chars.to(device), c_mask.to(device)
            strokes, s_mask = strokes.to(device), s_mask.to(device)

            inp = strokes[:, :-1, :]
            tgt = strokes[:, 1:, :]

            optimizer.zero_grad()
            out = model(inp, chars, c_mask)
            loss = mdn_loss(out, tgt, s_mask, M=model.M)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += loss.item()

        scheduler.step()
        avg_loss = total_loss / len(loader)
        if epoch % 5 == 0 or epoch == 1:
            print(f"Epoch {epoch:03d}/{epochs} | Loss: {avg_loss:.4f}")

        if epoch % 25 == 0 or epoch == epochs:
            ckpt = {
                "model_state": model.state_dict(),
                "char2idx": dataset.char2idx,
                "idx2char": dataset.idx2char,
                "mean": dataset.mean,
                "std": dataset.std,
            }
            torch.save(ckpt, "checkpoints/handwriting_model.pt")
            print("  -> Saved checkpoint to checkpoints/handwriting_model.pt")


if __name__ == "__main__":
    train(epochs=150, batch_size=8, lr=1e-3)

