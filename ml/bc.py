"""Teach the attention + GRU brain by imitation (behaviour cloning, then DAgger rounds).

The model mirrors sim/src/attn.rs exactly (layer sizes, softsign, the "nothing"
attention slot, PyTorch GRU gate order), and `export` writes weights in the Rust
layout. The Rust forward pass is the canonical policy: `check` compares the two
on a recorded trajectory.

    .venv/bin/python ml/bc.py train --data data/bc0 [--data data/dagger1 ...] --out league/genomes/NEW-bc0.f32
    .venv/bin/python ml/bc.py check --weights league/genomes/NEW-bc0.f32 --data data/bc0
"""

import argparse
import json
import math
import os
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

N_EGO, N_CAR, N_PUCK, N_PICK = 30, 14, 7, 6
D, HEADS, DK, DV, HID, N_ACT = 24, 2, 12, 16, 64, 5
MAX_TOK, TOK_W = 20, 15
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def softsign(x):
    return x / (1 + x.abs())


class AttnBrain(nn.Module):
    def __init__(self):
        super().__init__()
        self.ego = nn.Linear(N_EGO, D)
        self.car = nn.Linear(N_CAR, D)
        self.puck = nn.Linear(N_PUCK, D)
        self.pick = nn.Linear(N_PICK, D)
        self.q = nn.Linear(D, HEADS * DK, bias=False)
        self.k = nn.Linear(D, HEADS * DK, bias=False)
        self.v = nn.Linear(D, HEADS * DV, bias=False)
        self.mix = nn.Linear(D + HEADS * DV, HID)
        self.gru = nn.GRU(HID, HID, batch_first=True)
        self.out = nn.Linear(HID, N_ACT)

    def features(self, ego, tok, mask):
        """ego [B,T,30], tok [B,T,M,15] (kind, feats), mask [B,T,M] -> GRU input [B,T,HID]."""
        e = softsign(self.ego(ego))
        kind = tok[..., 0]
        f = tok[..., 1:]
        emb = torch.where(
            (kind == 0).unsqueeze(-1),
            softsign(self.car(f[..., :N_CAR])),
            torch.where((kind == 1).unsqueeze(-1), softsign(self.puck(f[..., :N_PUCK])), softsign(self.pick(f[..., :N_PICK]))),
        )
        B, T, M, _ = emb.shape
        q = self.q(e).view(B, T, HEADS, DK)
        k = self.k(emb).view(B, T, M, HEADS, DK)
        v = self.v(emb).view(B, T, M, HEADS, DV)
        s = torch.einsum("bthd,btmhd->bthm", q, k) / math.sqrt(DK)
        s = s.masked_fill(~mask.unsqueeze(2), float("-inf"))
        null = torch.zeros(B, T, HEADS, 1, device=s.device)
        a = torch.softmax(torch.cat([null, s], dim=-1), dim=-1)[..., 1:]  # slot 0: attend to nothing
        ctx = torch.einsum("bthm,btmhd->bthd", a, v).reshape(B, T, HEADS * DV)
        return softsign(self.mix(torch.cat([e, ctx], dim=-1)))

    def forward(self, ego, tok, mask, h=None):
        x = self.features(ego, tok, mask)
        y, h = self.gru(x, h)
        return self.out(y), h


def export(model, path):
    """Flatten in the order sim/src/attn.rs reads (nn.Linear weights are [out][in])."""
    parts = []
    for lin in (model.ego, model.car, model.puck, model.pick):
        parts += [lin.weight, lin.bias]
    parts += [model.q.weight, model.k.weight, model.v.weight, model.mix.weight, model.mix.bias]
    g = model.gru
    parts += [g.weight_ih_l0, g.weight_hh_l0, g.bias_ih_l0, g.bias_hh_l0, model.out.weight, model.out.bias]
    w = torch.cat([p.detach().float().cpu().reshape(-1) for p in parts]).numpy().astype("<f4")
    w.tofile(path)
    return len(w)


def load_weights(model, path):
    w = torch.from_numpy(np.fromfile(path, dtype="<f4"))
    k = 0
    tensors = []
    for lin in (model.ego, model.car, model.puck, model.pick):
        tensors += [lin.weight, lin.bias]
    tensors += [model.q.weight, model.k.weight, model.v.weight, model.mix.weight, model.mix.bias]
    g = model.gru
    tensors += [g.weight_ih_l0, g.weight_hh_l0, g.bias_ih_l0, g.bias_hh_l0, model.out.weight, model.out.bias]
    with torch.no_grad():
        for t in tensors:
            n = t.numel()
            t.copy_(w[k : k + n].view_as(t))
            k += n
    assert k == len(w), (k, len(w))


class Data:
    def __init__(self, dirs):
        ego, act, ntok, tok, traj = [], [], [], [], []
        s0 = 0
        for m_off, d in enumerate(dirs):
            meta = json.load(open(os.path.join(d, "meta.json")))
            S = meta["samples"]
            ego.append(np.fromfile(os.path.join(d, "ego.f32"), dtype="<f4").reshape(S, N_EGO))
            act.append(np.fromfile(os.path.join(d, "act.f32"), dtype="<f4").reshape(S, N_ACT))
            ntok.append(np.fromfile(os.path.join(d, "ntok.u8"), dtype=np.uint8))
            tok.append(np.fromfile(os.path.join(d, "tok.f32"), dtype="<f4").reshape(-1, TOK_W))
            t = np.fromfile(os.path.join(d, "traj.u32"), dtype="<u4").reshape(-1, 4).astype(np.int64)
            t[:, 0] += s0
            t[:, 3] += m_off * 1_000_000  # keep match ids distinct across datasets
            traj.append(t)
            s0 += S
        self.ego = np.concatenate(ego)
        self.act = np.concatenate(act)
        self.ntok = np.concatenate(ntok).astype(np.int64)
        self.tok = np.concatenate(tok)
        self.off = np.concatenate([[0], np.cumsum(self.ntok)[:-1]])
        self.traj = np.concatenate(traj)

    def batch(self, rows, t0, T):
        """Samples t0..t0+T of trajectories `rows` -> padded tensors + validity mask."""
        B = len(rows)
        first, length = self.traj[rows, 0], self.traj[rows, 1]
        tt = t0 + np.arange(T)
        valid = tt[None, :] < length[:, None]
        idx = np.where(valid, first[:, None] + tt[None, :], 0)
        ego = self.ego[idx]
        act = self.act[idx]
        n = np.where(valid, self.ntok[idx], 0)
        kk = np.arange(MAX_TOK)
        tmask = kk[None, None, :] < n[..., None]
        tidx = np.where(tmask, self.off[idx][..., None] + kk, 0)
        tok = self.tok[tidx]
        return ego, tok, tmask, act, valid


def run_train(args):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    data = Data(args.data)
    dev = torch.device(args.device)
    R = len(data.traj)
    matches = np.unique(data.traj[:, 3])
    val_m = set(rng.choice(matches, size=max(1, len(matches) // 20), replace=False).tolist())
    is_val = np.array([m in val_m for m in data.traj[:, 3]])
    tr_rows, va_rows = np.where(~is_val)[0], np.where(is_val)[0]
    acts = data.act
    pos = acts[:, 2:].mean(0)
    pos_w = torch.tensor(np.clip((1 - pos) / np.maximum(pos, 1e-4), 1.0, 8.0), dtype=torch.float32, device=dev)
    print(f"{len(data.ego)} samples, {R} trajectories ({len(tr_rows)} train / {len(va_rows)} val) · button rates turbo {pos[0]:.3f} item {pos[1]:.3f} blast {pos[2]:.4f}")

    model = AttnBrain().to(dev)
    if args.init:
        load_weights(model, args.init)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    steps_total = args.epochs * math.ceil(len(tr_rows) / args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps_total, pct_start=0.1)

    def tensors(rows, t0):
        ego, tok, tmask, act, valid = data.batch(rows, t0, args.chunk)
        f = lambda x: torch.from_numpy(np.ascontiguousarray(x)).to(dev)
        return f(ego), f(tok), f(tmask), f(act), f(valid)

    def run(rows, train):
        model.train(train)
        lengths = data.traj[rows, 1]
        order = rows[np.argsort(lengths + rng.random(len(rows)))]  # similar lengths together
        batches = [order[i : i + args.batch] for i in range(0, len(order), args.batch)]
        if train:
            rng.shuffle(batches)
        tot = {"loss": 0.0, "steer": 0.0, "thr": 0.0, "n": 0.0, "bt": np.zeros(3), "bp": np.zeros(3), "bpp": np.zeros(3)}
        for rows_b in batches:
            h = None
            maxlen = int(data.traj[rows_b, 1].max())
            for t0 in range(0, maxlen, args.chunk):
                ego, tok, tmask, act, valid = tensors(rows_b, t0)
                with torch.set_grad_enabled(train):
                    o, h = model(ego, tok, tmask, h)
                    h = h.detach()
                    v = valid.float()
                    nv = v.sum().clamp(min=1)
                    cont = torch.tanh(o[..., :2])
                    mse = (((cont - act[..., :2]) ** 2).sum(-1) * v).sum() / nv
                    bce = (F.binary_cross_entropy_with_logits(o[..., 2:], act[..., 2:], pos_weight=pos_w, reduction="none").sum(-1) * v).sum() / nv
                    loss = mse + 0.5 * bce
                    if train:
                        opt.zero_grad()
                        loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        opt.step()
                with torch.no_grad():
                    m = valid
                    tot["loss"] += loss.item() * nv.item()
                    tot["thr"] += ((cont[..., 0] - act[..., 0]).abs() * v).sum().item()
                    tot["steer"] += ((cont[..., 1] - act[..., 1]).abs() * v).sum().item()
                    tot["n"] += nv.item()
                    pred = (o[..., 2:] > 0)[m].cpu().numpy()
                    truth = (act[..., 2:] > 0.5)[m].cpu().numpy()
                    tot["bt"] += (pred & truth).sum(0)
                    tot["bp"] += pred.sum(0)
                    tot["bpp"] += truth.sum(0)
            if train:
                sched.step()
        n = tot["n"]
        f1 = 2 * tot["bt"] / np.maximum(tot["bp"] + tot["bpp"], 1)
        return tot["loss"] / n, tot["thr"] / n, tot["steer"] / n, f1

    best = float("inf")
    for ep in range(args.epochs):
        t = time.time()
        tl, tthr, tst, tf1 = run(tr_rows, True)
        vl, vthr, vst, vf1 = run(va_rows, False)
        print(
            f"epoch {ep + 1:>2}/{args.epochs}  train {tl:.4f}  val {vl:.4f}  |throttle err| {vthr:.3f}  |steer err| {vst:.3f}  "
            f"F1 turbo {vf1[0]:.2f} item {vf1[1]:.2f} blast {vf1[2]:.2f}  ({time.time() - t:.0f}s)",
            flush=True,
        )
        if vl < best:
            best = vl
            n = export(model, args.out)
    print(f"best val {best:.4f} · exported {n} weights to {args.out}")


def run_check(args):
    model = AttnBrain()
    load_weights(model, args.weights)
    data = Data([args.data])
    k = args.traj
    out = os.path.join("/tmp" if not os.environ.get("TMPDIR") else os.environ["TMPDIR"], "bump_check.f32")
    subprocess.run([os.path.join(ROOT, "sim/target/release/distill"), "forward", "--weights", args.weights, "--data", args.data, "--traj", str(k), "--out", out], check=True)
    L = int(data.traj[k, 1])
    rust = np.fromfile(out, dtype="<f4").reshape(L, N_ACT)
    ego, tok, tmask, _, _ = data.batch(np.array([k]), 0, L)
    with torch.no_grad():
        o, _ = model(torch.from_numpy(ego), torch.from_numpy(tok), torch.from_numpy(tmask))
    o = o[0].numpy()
    diff = np.abs(o - rust).max()
    agree = ((o[:, 2:] > 0) == (rust[:, 2:] > 0)).mean()
    print(f"trajectory {k}: {L} decisions · max |torch - rust| = {diff:.2e} · button decisions agree {100 * agree:.2f}%")
    if diff > 1e-3:
        sys.exit("MISMATCH: the Rust brain does not compute what PyTorch trained")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", action="append", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--init")
    t.add_argument("--epochs", type=int, default=12)
    t.add_argument("--batch", type=int, default=128)
    t.add_argument("--chunk", type=int, default=48)
    t.add_argument("--lr", type=float, default=3e-3)
    t.add_argument("--seed", type=int, default=1)
    t.add_argument("--device", default="cpu")
    c = sub.add_parser("check")
    c.add_argument("--weights", required=True)
    c.add_argument("--data", required=True)
    c.add_argument("--traj", type=int, default=3)
    a = ap.parse_args()
    run_train(a) if a.cmd == "train" else run_check(a)
