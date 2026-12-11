"""Train Conexo Policy v3 (LBM-BounceBack):
Lattice-Boltzmann Porous-Media Streaming + Partial Bounce-Back + Opposing-Ray Collision + Global Attention.

Supports:
  - Clean scientific ablation (--no-bounceback for pure Rizoma-style streaming vs full LBM-BounceBack)
  - Exact legal-move masking via ./conexo extract_legal (<2s for 500k positions)
  - Stockfish MultiPV KL distillation + hard bestmove CE + auxiliary value head
  - Leak-free evaluation on nexo/lab/datasets/lichess_20000_v1/validation.jsonl (excludes val+test keys!)
  - Compact binary export (LBM1 format) for AVX-512 C++ inference
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]

# Ray directions in opposite pairs: (N, S), (E, W), (NE, SW), (NW, SE)
RAY_DIRS = [
    (0, 1), (0, -1),
    (1, 0), (-1, 0),
    (1, 1), (-1, -1),
    (-1, 1), (1, -1),
]
KNIGHT_DIRS = [
    (1, 2), (2, 1), (2, -1), (1, -2),
    (-1, -2), (-2, -1), (-2, 1), (-1, 2),
]


def build_neighbor_tables():
    ray_src = np.zeros((8, 64), dtype=np.int64)
    ray_val = np.zeros((8, 64), dtype=np.float32)
    for d, (df, dr) in enumerate(RAY_DIRS):
        for sq in range(64):
            f, r = sq & 7, sq >> 3
            sf, sr = f - df, r - dr
            if 0 <= sf < 8 and 0 <= sr < 8:
                ray_src[d, sq] = sr * 8 + sf
                ray_val[d, sq] = 1.0
            else:
                ray_src[d, sq] = 0
                ray_val[d, sq] = 0.0

    kn_src = np.zeros((8, 64), dtype=np.int64)
    kn_val = np.zeros((8, 64), dtype=np.float32)
    for d, (df, dr) in enumerate(KNIGHT_DIRS):
        for sq in range(64):
            f, r = sq & 7, sq >> 3
            sf, sr = f - df, r - dr
            if 0 <= sf < 8 and 0 <= sr < 8:
                kn_src[d, sq] = sr * 8 + sf
                kn_val[d, sq] = 1.0
            else:
                kn_src[d, sq] = 0
                kn_val[d, sq] = 0.0
    return ray_src, ray_val, kn_src, kn_val


def encode_uci_stm(uci: str, is_black: bool) -> int:
    flip = 56 if is_black else 0
    fr = ((ord(uci[0]) - 97) + 8 * (int(uci[1]) - 1)) ^ flip
    to = ((ord(uci[2]) - 97) + 8 * (int(uci[3]) - 1)) ^ flip
    pr = 0
    if len(uci) == 5:
        c = uci[4].lower()
        if c == "n":
            pr = 1
        elif c == "b":
            pr = 2
        elif c == "r":
            pr = 3
    return fr | (to << 6) | (pr << 12)


def extract_legal_shard(exe: Path, fens: list[str]):
    payload = ("\n".join(fens) + "\n").encode("ascii")
    proc = subprocess.run([str(exe), "extract_legal"], input=payload,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    buf = memoryview(proc.stdout)
    pos = 0
    out = []
    for _ in range(len(fens)):
        board = np.frombuffer(buf[pos:pos + 64], dtype=np.uint8).copy()
        flags = buf[pos + 64]
        ep_sq = buf[pos + 65]
        n_legal = buf[pos + 66] | (buf[pos + 67] << 8)
        pos += 68
        moves = np.frombuffer(buf[pos:pos + 2 * n_legal], dtype=np.uint16).copy()
        pos += 2 * n_legal
        out.append((board, flags, ep_sq, moves))
    assert pos == len(buf), f"trailing bytes: {len(buf) - pos}"
    return out


def extract_legal_parallel(exe: Path, fens: list[str], workers: int = 4):
    if not fens:
        return []
    workers = max(1, min(workers, len(fens)))
    chunk = (len(fens) + workers - 1) // workers
    shards = [fens[i:i + chunk] for i in range(0, len(fens), chunk)]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(extract_legal_shard, exe, s) for s in shards]
        out = []
        for f in futs:
            out.extend(f.result())
    return out


def pack_records(fens, bests, cps, mpv_maps, exe: Path, workers: int = 4):
    extracted = []
    for start in range(0, len(fens), 40000):
        extracted.extend(extract_legal_parallel(exe, fens[start:start + 40000], workers=workers))

    boards, flags_l, eps_l, val_targets = [], [], [], []
    move_offsets = [0]
    moves_flat = []
    labels = []
    mpv_offsets = [0]
    mpv_local_idx = []
    mpv_scores = []
    mpv_elig = []

    for fen, best_uci, cp_stm, cp_map, (board, fl, ep, moves) in zip(fens, bests, cps, mpv_maps, extracted):
        if len(moves) < 2:
            continue
        is_black = fen.split()[1] == "b"
        try:
            tgt_code = encode_uci_stm(best_uci, is_black)
        except Exception:
            continue
        m2i = {int(m): i for i, m in enumerate(moves)}
        if tgt_code not in m2i:
            continue

        boards.append(board)
        flags_l.append(fl)
        eps_l.append(ep)
        val_targets.append(1.0 / (1.0 + math.exp(-max(-2000.0, min(2000.0, cp_stm)) / 400.0)))
        moves_flat.append(moves)
        move_offsets.append(move_offsets[-1] + len(moves))
        labels.append(m2i[tgt_code])

        if cp_map is not None:
            valid = {}
            for mv_u, mv_cp in cp_map.items():
                try:
                    c = encode_uci_stm(mv_u, is_black)
                except Exception:
                    continue
                if c in m2i and c not in valid:
                    valid[c] = mv_cp
            if len(valid) >= 2:
                mpv_elig.append(True)
                for c, mv_cp in sorted(valid.items(), key=lambda kv: m2i[kv[0]]):
                    mpv_local_idx.append(m2i[c])
                    mpv_scores.append(mv_cp)
            else:
                mpv_elig.append(False)
        else:
            mpv_elig.append(False)
        mpv_offsets.append(len(mpv_local_idx))

    return dict(
        boards=np.stack(boards, axis=0),
        flags=np.array(flags_l, dtype=np.uint8),
        eps=np.array(eps_l, dtype=np.uint8),
        val_targets=np.array(val_targets, dtype=np.float32),
        moves=np.concatenate(moves_flat, axis=0).astype(np.uint16),
        move_offsets=np.array(move_offsets, dtype=np.int64),
        labels=np.array(labels, dtype=np.int64),
        mpv_offsets=np.array(mpv_offsets, dtype=np.int64),
        mpv_local_idx=np.array(mpv_local_idx, dtype=np.int64),
        mpv_scores=np.array(mpv_scores, dtype=np.float32),
        mpv_elig=np.array(mpv_elig, dtype=bool),
    )


def load_nexo_split(jsonl_path: Path, exe: Path, workers: int = 4):
    fens, bests, cps, mpv_maps = [], [], [], []
    with jsonl_path.open() as f:
        for line in f:
            rec = json.loads(line)
            fens.append(rec["fen"])
            bests.append(rec["bestmove"])
            t_scores = rec.get("teacher", {}).get("scores", [])
            has_mate = any(e.get("kind") == "mate" for e in t_scores)
            cp0 = 0.0
            for e in t_scores:
                if e.get("kind") == "cp":
                    cp0 = float(e["cp"])
                    break
                if e.get("kind") == "mate":
                    cp0 = 1800.0 if float(e.get("mate", 1)) > 0 else -1800.0
                    break
            cps.append(cp0)
            cp_map = {}
            if not has_mate:
                for e in t_scores:
                    if e.get("kind") == "cp":
                        cp_map[e["move"]] = float(e["cp"])
            mpv_maps.append(cp_map if len(cp_map) >= 2 else None)
    return pack_records(fens, bests, cps, mpv_maps, exe, workers=workers)


def load_lichess_zst(zst_path: Path, n_extra: int, forbidden: set[str], exe: Path,
                     skip_lines: int = 300000, workers: int = 4):
    if n_extra <= 0:
        return None
    t0 = time.time()
    proc = subprocess.Popen(["zstdcat", str(zst_path)], stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, text=True, bufsize=1 << 20)
    fens, bests, cps, mpv_maps = [], [], [], []
    seen = set(forbidden)
    line_no = 0
    want = int(n_extra * 1.04)
    try:
        for line in proc.stdout:
            line_no += 1
            if line_no <= skip_lines:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            raw_fen = obj.get("fen", "")
            parts = raw_fen.split()
            if len(parts) < 4:
                continue
            if parts[2] != "-" and any(ch not in "KQkq" for ch in parts[2]):
                continue
            k = f"{parts[0]} {parts[1]}"
            if k in seen:
                continue
            evals = obj.get("evals")
            if not evals:
                continue
            best_ev = None
            for ev in evals:
                pvs = ev.get("pvs")
                if not pvs or not pvs[0].get("line"):
                    continue
                if best_ev is None:
                    best_ev = ev
                else:
                    ev_mpv = len(pvs) >= 2 and ev.get("depth", 0) >= 18
                    b_mpv = len(best_ev.get("pvs", [])) >= 2 and best_ev.get("depth", 0) >= 18
                    if (ev_mpv and not b_mpv) or (ev_mpv == b_mpv and ev.get("depth", 0) > best_ev.get("depth", 0)):
                        best_ev = ev
            if best_ev is None or best_ev.get("depth", 0) < 15:
                continue
            pvs = best_ev["pvs"]
            best_mv = pvs[0]["line"].split()[0]
            if len(best_mv) < 4 or len(best_mv) > 5:
                continue
            sign = 1.0 if parts[1] == "w" else -1.0
            if "cp" in pvs[0]:
                cp0 = float(pvs[0]["cp"]) * sign
            elif "mate" in pvs[0]:
                cp0 = (1800.0 if pvs[0]["mate"] > 0 else -1800.0) * sign
            else:
                continue
            has_mate = any("mate" in pv for pv in pvs)
            cp_map = {}
            if not has_mate and len(pvs) >= 2:
                for pv in pvs:
                    if "cp" in pv and pv.get("line"):
                        mv = pv["line"].split()[0]
                        if mv not in cp_map:
                            cp_map[mv] = float(pv["cp"]) * sign
            fen = raw_fen if len(parts) >= 6 else f"{raw_fen} 0 1"
            seen.add(k)
            fens.append(fen)
            bests.append(best_mv)
            cps.append(cp0)
            mpv_maps.append(cp_map if len(cp_map) >= 2 else None)
            if len(fens) >= want:
                break
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except Exception:
            proc.kill()

    print(f"[Lichess Cloud SF] Lidas {len(fens):,} posições em {time.time() - t0:.1f}s. Extraindo máscaras legais em C++...", flush=True)
    ds = pack_records(fens, bests, cps, mpv_maps, exe, workers=workers)
    print(f"[Lichess Cloud SF] Prontas {len(ds['labels']):,} posições ({int(ds['mpv_elig'].sum()):,} MultiPV) em {time.time() - t0:.1f}s.", flush=True)
    return ds


def concat_ds(d1, d2):
    if d2 is None:
        return d1
    n1_mv = len(d1["moves"])
    n1_mpv = len(d1["mpv_local_idx"])
    return dict(
        boards=np.concatenate([d1["boards"], d2["boards"]], axis=0),
        flags=np.concatenate([d1["flags"], d2["flags"]], axis=0),
        eps=np.concatenate([d1["eps"], d2["eps"]], axis=0),
        val_targets=np.concatenate([d1["val_targets"], d2["val_targets"]], axis=0),
        moves=np.concatenate([d1["moves"], d2["moves"]], axis=0),
        move_offsets=np.concatenate([d1["move_offsets"], d2["move_offsets"][1:] + n1_mv]),
        labels=np.concatenate([d1["labels"], d2["labels"]], axis=0),
        mpv_offsets=np.concatenate([d1["mpv_offsets"], d2["mpv_offsets"][1:] + n1_mpv]),
        mpv_local_idx=np.concatenate([d1["mpv_local_idx"], d2["mpv_local_idx"]], axis=0),
        mpv_scores=np.concatenate([d1["mpv_scores"], d2["mpv_scores"]], axis=0),
        mpv_elig=np.concatenate([d1["mpv_elig"], d2["mpv_elig"]], axis=0),
    )


class LBMBounceBackBlock(nn.Module):
    """Porous-media Lattice-Boltzmann block:
    Injection -> 7-step Ray Streaming + Partial Bounce-Back (1-tau)*r -> Knight Jumps ->
    Opposing-Ray Collision Product (pins/skewers) -> Collision MLP.
    """
    def __init__(self, d: int, c: int, use_bounceback: bool = True):
        super().__init__()
        self.d = d
        self.c = c
        self.use_bounceback = use_bounceback
        self.ln = nn.LayerNorm(d)
        self.w_inj = nn.Linear(d, 8 * c)
        self.w_tau = nn.Linear(d, 8)
        nn.init.constant_(self.w_tau.bias, 2.0)  # sigmoid(2.0) ~= 0.88 initial transmission
        if use_bounceback:
            self.w_refl = nn.Linear(d, 8)
            nn.init.zeros_(self.w_refl.bias)
            nn.init.normal_(self.w_refl.weight, 0.0, 0.02)
        self.w_kn = nn.Linear(d, 8 * c)
        in_col = 20 * c if use_bounceback else 16 * c
        self.col1 = nn.Linear(in_col, 2 * d)
        self.col2 = nn.Linear(2 * d, d)

    def forward(self, x, ray_src, ray_val, kn_src, kn_val):
        # x: (B, 64, D); ray_src/kn_src: (8, 64); ray_val/kn_val: (8, 64)
        B = x.shape[0]
        u = self.ln(x)
        q = self.w_inj(u).view(B, 64, 8, self.c)
        tau = torch.sigmoid(self.w_tau(u)).unsqueeze(-1)  # (B, 64, 8, 1)
        if self.use_bounceback:
            refl = 0.85 * torch.tanh(self.w_refl(u)).unsqueeze(-1)  # (B, 64, 8, 1)
            # Precompute opposite-channel (1-tau)*r for bounce-back at destination square s
            bb_coeff = ((1.0 - tau) * refl).view(B, 64, 4, 2, 1).flip(3).reshape(B, 64, 8, 1)

        # Transpose to (B, 8, 64, C) for fast vectorized gather along dim=2
        q_t = q.permute(0, 2, 1, 3)            # (B, 8, 64, C)
        tau_t = tau.permute(0, 2, 1, 3)        # (B, 8, 64, 1)
        f_t = torch.zeros_like(q_t)

        # Expand index once: (B, 8, 64, C) and (B, 8, 64, 1)
        r_idx_c = ray_src.unsqueeze(0).unsqueeze(-1).expand(B, 8, 64, self.c)
        r_idx_1 = ray_src.unsqueeze(0).unsqueeze(-1).expand(B, 8, 64, 1)
        r_mask = ray_val.unsqueeze(0).unsqueeze(-1)  # (1, 8, 64, 1)

        q_shifted = torch.gather(q_t, 2, r_idx_c) * r_mask
        tau_shifted = torch.gather(tau_t, 2, r_idx_1) * r_mask
        if self.use_bounceback:
            bb_t = bb_coeff.permute(0, 2, 1, 3)  # (B, 8, 64, 1)

        for _ in range(7):
            f_prev = torch.gather(f_t, 2, r_idx_c)
            f_in = q_shifted + tau_shifted * f_prev
            if self.use_bounceback:
                f_opp = f_in.view(B, 4, 2, 64, self.c).flip(2).reshape(B, 8, 64, self.c)
                f_t = f_in + bb_t * f_opp
            else:
                f_t = f_in

        f = f_t.permute(0, 2, 1, 3).reshape(B, 64, 8 * self.c)

        # Knight jumps (1 step)
        kn_t = self.w_kn(u).view(B, 64, 8, self.c).permute(0, 2, 1, 3)
        k_idx_c = kn_src.unsqueeze(0).unsqueeze(-1).expand(B, 8, 64, self.c)
        k_mask = kn_val.unsqueeze(0).unsqueeze(-1)
        g_t = torch.gather(kn_t, 2, k_idx_c) * k_mask
        g = g_t.permute(0, 2, 1, 3).reshape(B, 64, 8 * self.c)

        if self.use_bounceback:
            # Opposing-ray collision product f_{2a} * f_{2a+1}: exact pin / skewer / interposition invariant!
            f_pairs = f_t.view(B, 4, 2, 64, self.c)
            p_col = torch.clamp(f_pairs[:, :, 0] * f_pairs[:, :, 1], -8.0, 8.0)  # (B, 4, 64, C)
            p = p_col.permute(0, 2, 1, 3).reshape(B, 64, 4 * self.c)
            col_in = torch.cat([f, g, p], dim=-1)
        else:
            col_in = torch.cat([f, g], dim=-1)

        return x + self.col2(F.gelu(self.col1(col_in), approximate="tanh"))


class AttentionBlock(nn.Module):
    def __init__(self, d: int, n_heads: int = 4, mlp_dim: int = 256):
        super().__init__()
        self.d = d
        self.n_heads = n_heads
        self.hd = d // n_heads
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.rel_bias = nn.Parameter(torch.zeros(n_heads, 64, 64))
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, mlp_dim)
        self.fc2 = nn.Linear(mlp_dim, d)

    def forward(self, x):
        B = x.shape[0]
        u = self.ln1(x)
        qkv = self.qkv(u).view(B, 64, 3, self.n_heads, self.hd)
        q = qkv[:, :, 0].permute(0, 2, 1, 3)  # (B, H, 64, hd)
        k = qkv[:, :, 1].permute(0, 2, 1, 3)
        v = qkv[:, :, 2].permute(0, 2, 1, 3)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.hd)) + self.rel_bias.unsqueeze(0)
        att = F.softmax(att, dim=-1)
        y = (att @ v).permute(0, 2, 1, 3).reshape(B, 64, self.d)
        x = x + self.proj(y)
        x = x + self.fc2(F.gelu(self.fc1(self.ln2(x)), approximate="tanh"))
        return x


class LBMPolicyNet(nn.Module):
    def __init__(self, d: int = 96, c: int = 12, d_pol: int = 64, layout: str = "SASA", use_bounceback: bool = True):
        super().__init__()
        self.d = d
        self.c = c
        self.d_pol = d_pol
        self.layout = layout
        self.use_bounceback = use_bounceback

        ray_src, ray_val, kn_src, kn_val = build_neighbor_tables()
        self.register_buffer("ray_src", torch.from_numpy(ray_src))
        self.register_buffer("ray_val", torch.from_numpy(ray_val))
        self.register_buffer("kn_src", torch.from_numpy(kn_src))
        self.register_buffer("kn_val", torch.from_numpy(kn_val))

        self.tok_emb = nn.Embedding(13, d)
        self.sq_emb = nn.Parameter(torch.randn(64, d) * 0.02)
        self.flag_proj = nn.Linear(5, d, bias=False)
        self.ep_emb = nn.Parameter(torch.zeros(d))

        blocks = []
        for ch in layout:
            if ch == "S":
                blocks.append(LBMBounceBackBlock(d, c, use_bounceback=use_bounceback))
            elif ch == "A":
                blocks.append(AttentionBlock(d, n_heads=4, mlp_dim=256))
            else:
                raise ValueError(f"Unknown block type: {ch}")
        self.blocks = nn.ModuleList(blocks)
        self.ln_f = nn.LayerNorm(d)

        # Policy head: bilinear (from, to) + square biases + underpromotion head (N, B, R)
        self.pol_q = nn.Linear(d, d_pol, bias=False)
        self.pol_k = nn.Linear(d, d_pol, bias=False)
        self.from_b = nn.Parameter(torch.zeros(64))
        self.to_b = nn.Parameter(torch.zeros(64))
        self.promo_w = nn.Parameter(torch.zeros(3, d))

        # Auxiliary value head (trains sharper internal board representations)
        self.val_fc1 = nn.Linear(d, d)
        self.val_fc2 = nn.Linear(d, 1)

    def encode_board(self, boards, flags_f, eps):
        # boards: (B, 64) long, flags_f: (B, 5) float, eps: (B,) long (0..64)
        x = self.tok_emb(boards) + self.sq_emb.unsqueeze(0) + self.flag_proj(flags_f).unsqueeze(1)
        has_ep = eps < 64
        if has_ep.any():
            b_idx = torch.nonzero(has_ep, as_tuple=False).squeeze(1)
            x = x.clone()
            x[b_idx, eps[b_idx]] = x[b_idx, eps[b_idx]] + self.ep_emb
        for ch, blk in zip(self.layout, self.blocks):
            if ch == "S":
                x = blk(x, self.ray_src, self.ray_val, self.kn_src, self.kn_val)
            else:
                x = blk(x)
        return self.ln_f(x)

    def forward_legal(self, boards, flags_f, eps, pos_id, moves_u16):
        h = self.encode_board(boards, flags_f, eps)  # (B, 64, D)
        q = self.pol_q(h)  # (B, 64, Dp)
        k = self.pol_k(h)  # (B, 64, Dp)

        fr = (moves_u16 & 63).long()
        to = ((moves_u16 >> 6) & 63).long()
        pr = ((moves_u16 >> 12) & 3).long()

        qm = q[pos_id, fr]  # (N_moves, Dp)
        km = k[pos_id, to]  # (N_moves, Dp)
        logits = (qm * km).sum(dim=-1) * (1.0 / math.sqrt(self.d_pol)) + self.from_b[fr] + self.to_b[to]
        has_pr = pr > 0
        if has_pr.any():
            hm_to = h[pos_id[has_pr], to[has_pr]]
            pw = self.promo_w[pr[has_pr] - 1]
            logits = logits.clone()
            logits[has_pr] = logits[has_pr] + (hm_to * pw).sum(dim=-1)

        val_logit = self.val_fc2(F.gelu(self.val_fc1(h.mean(dim=1)), approximate="tanh")).squeeze(-1)
        return logits, val_logit


def legal_log_softmax(logits, pos_id, B):
    max_l = torch.full((B,), -1e9, device=logits.device, dtype=logits.dtype)
    max_l.scatter_reduce_(0, pos_id, logits, reduce="amax", include_self=False)
    shifted = logits - max_l[pos_id]
    exp_l = torch.exp(shifted)
    sum_exp = torch.zeros(B, device=logits.device, dtype=logits.dtype)
    sum_exp.index_add_(0, pos_id, exp_l)
    return shifted - torch.log(sum_exp[pos_id].clamp_min(1e-30))


def unpack_flags(flags_u8: np.ndarray) -> np.ndarray:
    f = np.empty((len(flags_u8), 5), dtype=np.float32)
    for b in range(5):
        f[:, b] = ((flags_u8 >> b) & 1).astype(np.float32)
    return f


def iter_batches(ds, order, batch_size):
    offs = ds["move_offsets"]
    moves = ds["moves"]
    labels = ds["labels"]
    for start in range(0, len(order), batch_size):
        ids = order[start:start + batch_size]
        sizes = offs[ids + 1] - offs[ids]
        ends = np.cumsum(sizes)
        begins = ends - sizes
        src = np.arange(ends[-1]) + np.repeat(offs[ids] - begins, sizes)
        pos_id = np.repeat(np.arange(len(ids), dtype=np.int64), sizes)
        yield (
            ids,
            ds["boards"][ids],
            unpack_flags(ds["flags"][ids]),
            ds["eps"][ids],
            ds["val_targets"][ids],
            pos_id,
            moves[src],
            begins,
            sizes,
            begins + labels[ids],
        )


@torch.no_grad()
def evaluate_val(model: LBMPolicyNet, ds, device, batch_size=256):
    model.eval()
    n = len(ds["labels"])
    hits = top3 = 0
    ce_sum = 0.0
    val_mse_sum = 0.0
    pair_ok = pair_tot = 0
    mpv_off = ds["mpv_offsets"]
    mpv_loc = ds["mpv_local_idx"]
    mpv_sc = ds["mpv_scores"]
    mpv_el = ds["mpv_elig"]

    for ids, bd, fl, ep, vt, pid_np, mv_np, begins, sizes, tgts in iter_batches(ds, np.arange(n), batch_size):
        B = len(ids)
        logits, vlogit = model.forward_legal(
            torch.from_numpy(bd).long().to(device),
            torch.from_numpy(fl).to(device),
            torch.from_numpy(ep).long().to(device),
            torch.from_numpy(pid_np).to(device),
            torch.from_numpy(mv_np.astype(np.int32)).to(device),
        )
        lp = legal_log_softmax(logits, torch.from_numpy(pid_np).to(device), B)
        ce_sum += float(-lp[torch.from_numpy(tgts).to(device)].sum().item())
        vp = torch.sigmoid(vlogit)
        val_mse_sum += float(((vp - torch.from_numpy(vt).to(device)) ** 2).sum().item())

        l_cpu = logits.cpu().numpy()
        for li, (b, sz, t) in enumerate(zip(begins, sizes, tgts)):
            seg = l_cpu[b:b + sz]
            rank = int((seg > l_cpu[t]).sum())
            hits += rank == 0
            top3 += rank < 3
            pid = int(ids[li])
            if mpv_el[pid]:
                s0, s1 = int(mpv_off[pid]), int(mpv_off[pid + 1])
                locs = mpv_loc[s0:s1]
                cps = mpv_sc[s0:s1]
                for i in range(len(locs)):
                    for j in range(len(locs)):
                        if cps[i] > cps[j]:
                            pair_tot += 1
                            if seg[locs[i]] > seg[locs[j]]:
                                pair_ok += 1

    return dict(
        top1=hits / n,
        top3=top3 / n,
        ce=ce_sum / n,
        val_mse=val_mse_sum / n,
        pair_acc=(pair_ok / pair_tot) if pair_tot else 0.0,
    )


def export_lbm1(model: LBMPolicyNet, path: Path):
    """Export compact little-endian float32 LBM1 binary for AVX-512 C++ inference."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")

    def wr(f, t: torch.Tensor):
        f.write(t.detach().cpu().contiguous().numpy().astype("<f4").tobytes())

    layout_mask = 0
    for i, ch in enumerate(model.layout):
        if ch == "A":
            layout_mask |= (1 << i)

    with tmp.open("wb") as f:
        f.write(struct.pack(
            "<4s7I", b"LBM1", 1, model.d, model.c, model.d_pol,
            len(model.layout), layout_mask, 1 if model.use_bounceback else 0,
        ))
        wr(f, model.tok_emb.weight)     # [13, D]
        wr(f, model.sq_emb)             # [64, D]
        wr(f, model.flag_proj.weight)   # [D, 5]
        wr(f, model.ep_emb)             # [D]

        for ch, blk in zip(model.layout, model.blocks):
            if ch == "S":
                wr(f, blk.ln.weight); wr(f, blk.ln.bias)
                wr(f, blk.w_inj.weight); wr(f, blk.w_inj.bias)
                wr(f, blk.w_tau.weight); wr(f, blk.w_tau.bias)
                if model.use_bounceback:
                    wr(f, blk.w_refl.weight); wr(f, blk.w_refl.bias)
                wr(f, blk.w_kn.weight); wr(f, blk.w_kn.bias)
                wr(f, blk.col1.weight); wr(f, blk.col1.bias)
                wr(f, blk.col2.weight); wr(f, blk.col2.bias)
            else:
                wr(f, blk.ln1.weight); wr(f, blk.ln1.bias)
                wr(f, blk.qkv.weight); wr(f, blk.qkv.bias)
                wr(f, blk.proj.weight); wr(f, blk.proj.bias)
                wr(f, blk.rel_bias)
                wr(f, blk.ln2.weight); wr(f, blk.ln2.bias)
                wr(f, blk.fc1.weight); wr(f, blk.fc1.bias)
                wr(f, blk.fc2.weight); wr(f, blk.fc2.bias)

        wr(f, model.ln_f.weight); wr(f, model.ln_f.bias)
        wr(f, model.pol_q.weight)       # [Dp, D]
        wr(f, model.pol_k.weight)       # [Dp, D]
        wr(f, model.from_b)             # [64]
        wr(f, model.to_b)               # [64]
        wr(f, model.promo_w)            # [3, D]
        wr(f, model.val_fc1.weight); wr(f, model.val_fc1.bias)
        wr(f, model.val_fc2.weight); wr(f, model.val_fc2.bias)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nexo-dir", type=Path, default=ROOT.parent / "nexo/lab/datasets/lichess_20000_v1")
    ap.add_argument("--lichess-zst", type=Path, default=ROOT.parent / "Rizoma/data/lichess_db_eval.jsonl.zst")
    ap.add_argument("--extra", type=int, default=350000)
    ap.add_argument("--skip-lines", type=int, default=300000)
    ap.add_argument("--layout", type=str, default="SASA")
    ap.add_argument("--d", type=int, default=96)
    ap.add_argument("--c", type=int, default=12)
    ap.add_argument("--d-pol", type=int, default=64)
    ap.add_argument("--no-bounceback", action="store_true", help="Ablation: disable Partial Bounce-Back + Opposing-Ray Collision")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--mpv-lam", type=float, default=0.35)
    ap.add_argument("--mpv-temp", type=float, default=50.0)
    ap.add_argument("--val-weight", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", type=Path, default=None, help="Resume model weights from checkpoint")
    ap.add_argument("--out", type=Path, default=ROOT / "models/lbm_policy.bin")
    ap.add_argument("--ckpt", type=Path, default=ROOT / "experiments/lbm_policy_latest.pt")
    args = ap.parse_args()

    exe = ROOT / "conexo"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bb = not args.no_bounceback
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    model = LBMPolicyNet(d=args.d, c=args.c, d_pol=args.d_pol, layout=args.layout, use_bounceback=use_bb).to(device)
    if args.resume and args.resume.exists():
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        print(f"Resumed LBM-Policy weights from {args.resume} (prev val={ck.get('val', {})})", flush=True)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"LBM-Policy ({args.layout}, D={args.d}, C={args.c}, BounceBack={use_bb}) | params={n_params:,} | device={device}")

    forbidden = set()
    for name in ("validation.jsonl", "test.jsonl", "train.jsonl"):
        with (args.nexo_dir / name).open() as f:
            for line in f:
                p = json.loads(line)["fen"].split()
                forbidden.add(f"{p[0]} {p[1]}")

    t0 = time.time()
    nexo_train = load_nexo_split(args.nexo_dir / "train.jsonl", exe)
    nexo_val = load_nexo_split(args.nexo_dir / "validation.jsonl", exe)
    print(f"Nexo carregado em {time.time() - t0:.1f}s (train={len(nexo_train['labels']):,}, val={len(nexo_val['labels']):,})", flush=True)

    extra_ds = load_lichess_zst(args.lichess_zst, args.extra, forbidden, exe, skip_lines=args.skip_lines)
    train_ds = concat_ds(nexo_train, extra_ds)
    n_train = len(train_ds["labels"])
    print(f"Total treino: {n_train:,} posições ({len(train_ds['moves']):,} lances legais)", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    total_steps = args.epochs * ((n_train + args.batch - 1) // args.batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=args.lr * 0.03)

    mpv_off = train_ds["mpv_offsets"]
    mpv_loc = train_ds["mpv_local_idx"]
    mpv_sc = train_ds["mpv_scores"]
    mpv_el = train_ds["mpv_elig"]

    rng = np.random.default_rng(args.seed)
    best_top1 = -1.0
    best_ce = 1e9

    for ep in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(n_train)
        t_ep = time.time()
        loss_sum = 0.0
        n_seen = 0

        for step, (ids, bd, fl, ep_arr, vt, pid_np, mv_np, begins, sizes, tgts) in enumerate(iter_batches(train_ds, order, args.batch), 1):
            B = len(ids)
            pid_t = torch.from_numpy(pid_np).to(device, non_blocking=True)
            logits, vlogit = model.forward_legal(
                torch.from_numpy(bd).long().to(device, non_blocking=True),
                torch.from_numpy(fl).to(device, non_blocking=True),
                torch.from_numpy(ep_arr).long().to(device, non_blocking=True),
                pid_t,
                torch.from_numpy(mv_np.astype(np.int32)).to(device, non_blocking=True),
            )
            lp = legal_log_softmax(logits, pid_t, B)
            ce_vec = -lp[torch.from_numpy(tgts).to(device, non_blocking=True)]

            sel = np.nonzero(mpv_el[ids])[0]
            if len(sel) > 0 and args.mpv_lam > 0:
                pids = ids[sel]
                m0 = mpv_off[pids]
                msz = mpv_off[pids + 1] - m0
                m_ends = np.cumsum(msz)
                m_beg = m_ends - msz
                src = np.arange(m_ends[-1]) + np.repeat(m0 - m_beg, msz)
                flat_idx = np.repeat(begins[sel], msz) + mpv_loc[src]
                m_pid = np.repeat(np.arange(len(sel), dtype=np.int64), msz)

                sub_l = logits[torch.from_numpy(flat_idx).to(device)]
                sub_pid = torch.from_numpy(m_pid).to(device)
                sub_lp = legal_log_softmax(sub_l, sub_pid, len(sel))
                q_l = torch.from_numpy((mpv_sc[src] / np.float32(args.mpv_temp))).to(device)
                q_p = torch.exp(legal_log_softmax(q_l, sub_pid, len(sel)))

                kl = torch.zeros(len(sel), device=device)
                kl.index_add_(0, sub_pid, -(q_p * sub_lp))
                sel_t = torch.from_numpy(sel).to(device)
                ce_vec = ce_vec.clone()
                ce_vec[sel_t] = (1.0 - args.mpv_lam) * ce_vec[sel_t] + args.mpv_lam * kl

            pol_loss = ce_vec.mean()
            vt_t = torch.from_numpy(vt).to(device, non_blocking=True)
            val_loss = F.mse_loss(torch.sigmoid(vlogit), vt_t)
            loss = pol_loss + args.val_weight * val_loss

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            loss_sum += float(pol_loss.item()) * B
            n_seen += B

            if step % 600 == 0:
                spd = n_seen / max(1e-3, time.time() - t_ep)
                print(f"  ep {ep} step {step:4d} | pol_loss {loss_sum/n_seen:.4f} | {spd:.0f} pos/s", flush=True)

        val = evaluate_val(model, nexo_val, device)
        dt = time.time() - t_ep
        mark = ""
        if val["top1"] > best_top1 or (val["top1"] == best_top1 and val["ce"] < best_ce):
            best_top1 = val["top1"]
            best_ce = val["ce"]
            if args.out:
                export_lbm1(model, args.out)
            if args.ckpt:
                args.ckpt.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"model": model.state_dict(), "args": vars(args), "val": val}, args.ckpt)
            mark = " *BEST*"
        print(
            f"ep {ep:2d}/{args.epochs} | train_ce {loss_sum/n_seen:.4f} | "
            f"val_top1 {val['top1']*100:.2f}% | val_top3 {val['top3']*100:.2f}% | "
            f"val_ce {val['ce']:.4f} | val_mse {val['val_mse']:.4f} | "
            f"pair {val['pair_acc']*100:.2f}% | {n_seen/dt:.0f} pos/s ({dt:.1f}s){mark}",
            flush=True,
        )

    print(f"\nConcluído ({args.layout}, BounceBack={use_bb}): melhor val_top1 = {best_top1*100:.2f}% | val_ce = {best_ce:.4f}")


if __name__ == "__main__":
    main()
