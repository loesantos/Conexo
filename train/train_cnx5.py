"""Train Conexo 5.0 (CNX5) Deep AVX-512 VNNI NNUE:
6144 (8 King Buckets + Mirror) -> 768x2 (Pairwise -> 768 uint8) -> L2(32, SCReLU) -> L3(32, CReLU) -> 1 + Skip (8 Output Buckets).

Upgrades over CNX4:
  1. +50% Feature Transformer capacity (H1=768, bit-exact compatible with CNX4 VNNI C++ kernel!)
  2. Endgame-focused bucket weighting (1.50x/1.45x/1.30x on buckets 0..2, <=13 pieces) + separate val_eg_mse tracking
  3. Within-root MultiPV sibling pairwise ranking loss (applies Rizoma H4 lesson: optimizes relative move ordering
     between sibling child positions of the same root without compressing eval spread!) + held-out val_pair_acc tracking
"""
import argparse
import ctypes
import json
import math
import os
from pathlib import Path
import queue
import struct
import subprocess
import sys
import threading
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "pichess"))
sys.path.insert(0, str(ROOT.parent / "pichess/vendor"))

BASE_INPUTS = 768
KING_BUCKETS = 8
POS_INPUTS = KING_BUCKETS * BASE_INPUTS  # 6144
L2 = 32
L3 = 32
BUCKETS = 8
QA = 127
QW = 64
SCALE = 400

FT_POS_LIMIT = 3.0
W_INT8_LIMIT = 127.0 / QW
BIAS_LIMIT = 8.0

# Endgame-focused loss weights by output bucket (bk=0: 2-5 pcs, bk=1: 6-9 pcs, bk=2: 10-13 pcs, ...)
ENDGAME_BUCKET_WEIGHTS = [1.50, 1.45, 1.30, 1.10, 1.00, 1.00, 1.00, 1.00]

FEN_PIECE_TO_CODE = {
    "P": 0, "N": 1, "B": 2, "R": 3, "Q": 4, "K": 5,
    "p": 6, "n": 7, "b": 8, "r": 9, "q": 10, "k": 11,
}


def pack_2d(arr, pad_val):
    mask = arr < pad_val
    counts = mask.sum(axis=1, dtype=np.int32)
    offsets = np.empty(len(counts), dtype=np.int32)
    offsets[0] = 0
    if len(counts) > 1:
        np.cumsum(counts[:-1], out=offsets[1:])
    flat = arr[mask].astype(np.int32, copy=False)
    return flat, offsets


def king_bucket_py(persp: int, ksq: int) -> int:
    rk = (ksq >> 3) if persp == 0 else (7 - (ksq >> 3))
    fk = ksq & 7
    mf = (7 - fk) if fk >= 4 else fk
    return (rk >> 1) * 2 + (mf >> 1)


def pos_feature_py(persp: int, ksq: int, piece_code: int, sq: int) -> int:
    b = king_bucket_py(persp, ksq)
    p_color = 0 if piece_code < 6 else 1
    p_type = piece_code if piece_code < 6 else (piece_code - 6)
    rel = 0 if p_color == persp else 1
    s = sq if persp == 0 else (sq ^ 56)
    if (ksq & 7) >= 4:
        s ^= 7
    return ((b * 2 + rel) * 6 + p_type) * 64 + s


def encode_fen_to_cnx4(fen: str):
    """Exact bit-for-bit match to cnx2::pos_feature + cnx2::output_bucket."""
    parts = fen.split()
    placement = parts[0]
    stm = 0 if parts[1] == "w" else 1
    pieces = []
    wk = bk = -1
    r = 7
    f = 0
    for ch in placement:
        if ch == "/":
            r -= 1
            f = 0
        elif "1" <= ch <= "8":
            f += ord(ch) - 48
        else:
            code = FEN_PIECE_TO_CODE[ch]
            sq = r * 8 + f
            pieces.append((code, sq))
            if code == 5:
                wk = sq
            elif code == 11:
                bk = sq
            f += 1
    if wk < 0 or bk < 0 or len(pieces) > 32:
        return None
    pu = np.full(32, POS_INPUTS, dtype=np.int32)
    pt = np.full(32, POS_INPUTS, dtype=np.int32)
    us = stm
    them = 1 - stm
    kus = wk if us == 0 else bk
    kth = bk if us == 0 else wk
    for idx, (code, sq) in enumerate(pieces):
        pu[idx] = pos_feature_py(us, kus, code, sq)
        pt[idx] = pos_feature_py(them, kth, code, sq)
    bk_out = max(0, min(BUCKETS - 1, (len(pieces) - 2) // 4))
    return pu, pt, bk_out


def build_or_load_mpv_pairs(cache_path: Path, nexo_dir: Path, zst_path: Path, max_train_pairs: int = 50000):
    if cache_path.exists():
        d = np.load(cache_path)
        print(f"Carregado cache MultiPV Pairwise: {len(d['tr_bk_a']):,} pares treino, {len(d['va_bk_a']):,} pares val ({cache_path.name})", flush=True)
        return {k: d[k] for k in d.files}

    from pychess.Utils.const import CASTLE_KK
    from pychess.Utils.lutils.LBoard import LBoard
    from pychess.Utils.lutils.lmovegen import genAllMoves
    from pychess.Utils.lutils.lmove import toAN

    def child_fen_map(root_fen: str, target_ucis: set[str]):
        b = LBoard()
        b.applyFen(root_fen)
        out = {}
        for mv in genAllMoves(b):
            b.applyMove(mv)
            ok = not b.opIsChecked()
            if ok:
                u = toAN(b, mv, short=True, castleNotation=CASTLE_KK)
                # Note: toAN needs board BEFORE move! Let's pop first.
            b.popMove()
        return out

    def extract_children(root_fen: str, wanted_ucis: set[str]):
        b = LBoard()
        try:
            b.applyFen(root_fen)
        except Exception:
            return {}
        out = {}
        for mv in genAllMoves(b):
            u = toAN(b, mv, short=True, castleNotation=CASTLE_KK)
            if u not in wanted_ucis:
                continue
            b.applyMove(mv)
            if not b.opIsChecked():
                out[u] = b.asFen()
            b.popMove()
            if len(out) == len(wanted_ucis):
                break
        return out

    t0 = time.time()
    print("[MultiPV Pairs] Extraindo pares irmãos da mesma raiz (validação Nexo + treino Lichess Cloud)...", flush=True)

    # 1. Held-out validation pairs from validation.jsonl
    va_pua, va_pta, va_bka, va_pub, va_ptb, va_bkb, va_sa, va_sb = [], [], [], [], [], [], [], []
    forbidden = set()
    for name in ("validation.jsonl", "test.jsonl"):
        with (nexo_dir / name).open() as f:
            for line in f:
                rec = json.loads(line)
                p = rec["fen"].split()
                forbidden.add(f"{p[0]} {p[1]}")
                if name != "validation.jsonl":
                    continue
                t_scores = rec.get("teacher", {}).get("scores", [])
                if any(e.get("kind") == "mate" for e in t_scores):
                    continue
                cp_list = [(e["move"], float(e["cp"])) for e in t_scores if e.get("kind") == "cp"]
                if len(cp_list) < 2:
                    continue
                cp_list.sort(key=lambda x: -x[1])
                best_mv, best_cp = cp_list[0]
                if abs(best_cp) > 900:
                    continue
                wanted = {best_mv}
                cands = []
                for mv, cp in cp_list[1:]:
                    if best_cp - cp >= 35.0:
                        wanted.add(mv)
                        cands.append((mv, cp))
                if not cands:
                    continue
                cfens = extract_children(rec["fen"], wanted)
                if best_mv not in cfens:
                    continue
                enc_a = encode_fen_to_cnx4(cfens[best_mv])
                if enc_a is None:
                    continue
                for mv, cp in cands[:2]:
                    if mv not in cfens:
                        continue
                    enc_b = encode_fen_to_cnx4(cfens[mv])
                    if enc_b is None:
                        continue
                    va_pua.append(enc_a[0]); va_pta.append(enc_a[1]); va_bka.append(enc_a[2])
                    va_pub.append(enc_b[0]); va_ptb.append(enc_b[1]); va_bkb.append(enc_b[2])
                    va_sa.append(best_cp); va_sb.append(cp)

    # 2. Training sibling pairs from lichess_db_eval.jsonl.zst (skip first 350k, exclude val+test, boost endgames!)
    tr_pua, tr_pta, tr_bka, tr_pub, tr_ptb, tr_bkb, tr_sa, tr_sb = [], [], [], [], [], [], [], []
    proc = subprocess.Popen(["zstdcat", str(zst_path)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1 << 20)
    line_no = 0
    seen = set(forbidden)
    try:
        for line in proc.stdout:
            line_no += 1
            if line_no <= 350000:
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
                pvs = ev.get("pvs", [])
                if len(pvs) >= 2 and ev.get("depth", 0) >= 18:
                    if best_ev is None or ev.get("depth", 0) > best_ev.get("depth", 0):
                        best_ev = ev
            if best_ev is None:
                continue
            pvs = best_ev["pvs"]
            if any("mate" in pv for pv in pvs):
                continue
            sign = 1.0 if parts[1] == "w" else -1.0
            cp_list = []
            seen_mv = set()
            for pv in pvs:
                if "cp" in pv and pv.get("line"):
                    mv = pv["line"].split()[0]
                    if 4 <= len(mv) <= 5 and mv not in seen_mv:
                        seen_mv.add(mv)
                        cp_list.append((mv, float(pv["cp"]) * sign))
            if len(cp_list) < 2:
                continue
            cp_list.sort(key=lambda x: -x[1])
            best_mv, best_cp = cp_list[0]
            if abs(best_cp) > 900:
                continue
            cands = [(mv, cp) for mv, cp in cp_list[1:] if best_cp - cp >= 40.0]
            if not cands:
                continue
            fen = raw_fen if len(parts) >= 6 else f"{raw_fen} 0 1"
            wanted = {best_mv} | {mv for mv, _ in cands[:2]}
            cfens = extract_children(fen, wanted)
            if best_mv not in cfens:
                continue
            enc_a = encode_fen_to_cnx4(cfens[best_mv])
            if enc_a is None:
                continue
            seen.add(k)
            for mv, cp in cands[:2]:
                if mv not in cfens:
                    continue
                enc_b = encode_fen_to_cnx4(cfens[mv])
                if enc_b is None:
                    continue
                tr_pua.append(enc_a[0]); tr_pta.append(enc_a[1]); tr_bka.append(enc_a[2])
                tr_pub.append(enc_b[0]); tr_ptb.append(enc_b[1]); tr_bkb.append(enc_b[2])
                tr_sa.append(best_cp); tr_sb.append(cp)
                if len(tr_bka) >= max_train_pairs:
                    break
            if len(tr_bka) >= max_train_pairs:
                break
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except Exception:
            proc.kill()

    out = dict(
        tr_pu_a=np.stack(tr_pua), tr_pt_a=np.stack(tr_pta), tr_bk_a=np.array(tr_bka, dtype=np.int32),
        tr_pu_b=np.stack(tr_pub), tr_pt_b=np.stack(tr_ptb), tr_bk_b=np.array(tr_bkb, dtype=np.int32),
        tr_sa=np.array(tr_sa, dtype=np.float32), tr_sb=np.array(tr_sb, dtype=np.float32),
        va_pu_a=np.stack(va_pua), va_pt_a=np.stack(va_pta), va_bk_a=np.array(va_bka, dtype=np.int32),
        va_pu_b=np.stack(va_pub), va_pt_b=np.stack(va_ptb), va_bk_b=np.array(va_bkb, dtype=np.int32),
        va_sa=np.array(va_sa, dtype=np.float32), va_sb=np.array(va_sb, dtype=np.float32),
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, **out)
    print(f"[MultiPV Pairs] Salvos {len(tr_bka):,} pares treino + {len(va_bka):,} pares val em {time.time() - t0:.1f}s -> {cache_path}", flush=True)
    return out


class Cnx4Decoder:
    def __init__(self, lib_path=ROOT / "build/libcnx2_fe.so", threads=4):
        self.lib = ctypes.CDLL(str(lib_path))
        self.lib.cnx2_fe_init.argtypes = []
        self.lib.cnx4_decode_pos_batch.argtypes = [
            ctypes.c_void_p, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int,
        ]
        self.lib.cnx4_decode_pos_batch.restype = ctypes.c_int
        self.lib.cnx2_fe_init()
        self.threads = threads

    def decode(self, raw_bytes_2d):
        n = raw_bytes_2d.shape[0]
        pu = np.empty((n, 32), dtype=np.int32)
        pt = np.empty((n, 32), dtype=np.int32)
        bk = np.empty(n, dtype=np.int32)
        sc = np.empty(n, dtype=np.float32)
        nv = self.lib.cnx4_decode_pos_batch(
            raw_bytes_2d.ctypes.data, n,
            pu.ctypes.data, pt.ctypes.data,
            bk.ctypes.data, sc.ctypes.data,
            self.threads,
        )
        pu_f, pu_o = pack_2d(pu[:nv], POS_INPUTS)
        pt_f, pt_o = pack_2d(pt[:nv], POS_INPUTS)
        return pu_f, pu_o, pt_f, pt_o, bk[:nv], sc[:nv]


class CNX5Net(nn.Module):
    def __init__(self, h1=768, l2=L2, l3=L3, buckets=BUCKETS):
        super().__init__()
        self.h1 = h1
        self.l2 = l2
        self.l3 = l3
        self.buckets = buckets

        self.ft_base = nn.EmbeddingBag(BASE_INPUTS, h1, mode="sum")
        self.ft_pos = nn.EmbeddingBag(POS_INPUTS, h1, mode="sum")
        self.ft_b = nn.Parameter(torch.zeros(h1))

        self.l2_w = nn.Parameter(torch.empty(buckets, l2, h1))
        self.l2_b = nn.Parameter(torch.zeros(buckets, l2))
        self.l3_w = nn.Parameter(torch.empty(buckets, l3, l2))
        self.l3_b = nn.Parameter(torch.zeros(buckets, l3))
        self.l4_w = nn.Parameter(torch.empty(buckets, l3))
        self.l4_b = nn.Parameter(torch.zeros(buckets))

        nn.init.normal_(self.ft_base.weight, 0.0, 0.08)
        nn.init.zeros_(self.ft_pos.weight)
        with torch.no_grad():
            nn.init.normal_(self.l2_w, 0.0, 1.0 / math.sqrt(h1))
            nn.init.normal_(self.l3_w, 0.0, 1.0 / math.sqrt(l2))
            nn.init.normal_(self.l4_w, 0.0, 1.0 / math.sqrt(l3))

    def forward(self, pu_f, pu_o, pt_f, pt_o, buckets):
        bu_f = torch.remainder(pu_f, BASE_INPUTS)
        bt_f = torch.remainder(pt_f, BASE_INPUTS)
        a_u = torch.clamp(self.ft_pos(pu_f, pu_o) + self.ft_base(bu_f, pu_o) + self.ft_b, 0.0, 1.0)
        a_t = torch.clamp(self.ft_pos(pt_f, pt_o) + self.ft_base(bt_f, pt_o) + self.ft_b, 0.0, 1.0)
        half = self.h1 // 2
        u1 = torch.cat([a_u[:, :half] * a_u[:, half:], a_t[:, :half] * a_t[:, half:]], dim=1)

        ar = torch.arange(u1.shape[0], device=u1.device)
        z2_all = F.linear(u1, self.l2_w.reshape(self.buckets * self.l2, self.h1), self.l2_b.reshape(-1))
        z2 = z2_all.view(-1, self.buckets, self.l2)[ar, buckets]
        skip = z2[:, -1]
        u2 = torch.clamp(z2, 0.0, 1.0)
        u2 = u2 * u2

        z3_all = F.linear(u2, self.l3_w.reshape(self.buckets * self.l3, self.l2), self.l3_b.reshape(-1))
        z3 = z3_all.view(-1, self.buckets, self.l3)[ar, buckets]
        u3 = torch.clamp(z3, 0.0, 1.0)

        out_all = F.linear(u3, self.l4_w, self.l4_b)
        return out_all[ar, buckets] + skip

    @torch.no_grad()
    def clip_weights(self):
        self.ft_base.weight.clamp_(-1.8, 1.8)
        self.ft_pos.weight.clamp_(-1.2, 1.2)
        self.ft_b.clamp_(-FT_POS_LIMIT, FT_POS_LIMIT)
        self.l2_w.clamp_(-W_INT8_LIMIT, W_INT8_LIMIT)
        self.l2_b.clamp_(-BIAS_LIMIT, BIAS_LIMIT)
        self.l3_w.clamp_(-W_INT8_LIMIT, W_INT8_LIMIT)
        self.l3_b.clamp_(-BIAS_LIMIT, BIAS_LIMIT)
        self.l4_w.clamp_(-W_INT8_LIMIT, W_INT8_LIMIT)
        self.l4_b.clamp_(-BIAS_LIMIT, BIAS_LIMIT)


def export_cnx4_compat(model: CNX5Net, path: Path):
    """Exports CNX5 (H1=768) in bit-exact CNX4 v4 binary format (loads directly in C++ AVX-512 VNNI!)."""
    model.clip_weights()
    base_w = model.ft_base.weight.detach().cpu().numpy()
    res_w = model.ft_pos.weight.detach().cpu().numpy().reshape(KING_BUCKETS, BASE_INPUTS, model.h1)
    ft_w = np.clip(res_w + base_w[None, :, :], -FT_POS_LIMIT, FT_POS_LIMIT).reshape(POS_INPUTS, model.h1)
    ft_b = model.ft_b.detach().cpu().numpy()

    l2_w = model.l2_w.detach().cpu().numpy().reshape(model.buckets, model.l2, model.h1 // 4, 4).transpose(0, 2, 1, 3)
    l2_b = model.l2_b.detach().cpu().numpy()
    l3_w = model.l3_w.detach().cpu().numpy().reshape(model.buckets, model.l3, model.l2 // 4, 4).transpose(0, 2, 1, 3)
    l3_b = model.l3_b.detach().cpu().numpy()
    l4_w = model.l4_w.detach().cpu().numpy()
    l4_b = model.l4_b.detach().cpu().numpy()

    def q16(arr, scale):
        q = np.round(arr * scale)
        assert np.abs(q).max() <= 32767
        return q.astype("<i2")

    def q8(arr, scale):
        return np.clip(np.round(arr * scale), -127, 127).astype("<i1")

    def q32(arr, scale):
        q = np.round(arr * scale)
        assert np.abs(q).max() <= 2147483647
        return q.astype("<i4")

    bias_scale = 126 * QW
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        f.write(struct.pack(
            "<4s9I", b"CNX4", 4, POS_INPUTS, model.h1, model.l2, model.l3, model.buckets, QA, QW, SCALE
        ))
        f.write(q16(ft_w, QA).tobytes())
        f.write(q16(ft_b, QA).tobytes())
        f.write(q8(l2_w, QW).tobytes())
        f.write(q32(l2_b, bias_scale).tobytes())
        f.write(q8(l3_w, QW).tobytes())
        f.write(q32(l3_b, bias_scale).tobytes())
        f.write(q8(l4_w, QW).tobytes())
        f.write(q32(l4_b, bias_scale).tobytes())
    os.replace(tmp, path)


def eval_pair_batch(model, pu_a, pt_a, bk_a, pu_b, pt_b, bk_b, device):
    pua_f, pua_o = pack_2d(pu_a, POS_INPUTS)
    pta_f, pta_o = pack_2d(pt_a, POS_INPUTS)
    pub_f, pub_o = pack_2d(pu_b, POS_INPUTS)
    ptb_f, ptb_o = pack_2d(pt_b, POS_INPUTS)
    pred_a = model(
        torch.from_numpy(pua_f).to(device), torch.from_numpy(pua_o).to(device),
        torch.from_numpy(pta_f).to(device), torch.from_numpy(pta_o).to(device),
        torch.from_numpy(bk_a).long().to(device),
    )
    pred_b = model(
        torch.from_numpy(pub_f).to(device), torch.from_numpy(pub_o).to(device),
        torch.from_numpy(ptb_f).to(device), torch.from_numpy(ptb_o).to(device),
        torch.from_numpy(bk_b).long().to(device),
    )
    return pred_a, pred_b


@torch.no_grad()
def evaluate_mpv_pairs(model, pairs_d, device, batch_size=512):
    model.eval()
    n = len(pairs_d["va_bk_a"])
    if n == 0:
        return 0.0
    ok = 0
    for s in range(0, n, batch_size):
        e = min(n, s + batch_size)
        pa, pb = eval_pair_batch(
            model,
            pairs_d["va_pu_a"][s:e], pairs_d["va_pt_a"][s:e], pairs_d["va_bk_a"][s:e],
            pairs_d["va_pu_b"][s:e], pairs_d["va_pt_b"][s:e], pairs_d["va_bk_b"][s:e],
            device,
        )
        # Child positions have flipped STM, so better root move A has LOWER opponent eval (pb > pa)!
        ok += int((pb > pa).sum().item())
    return ok / n


def iter_prefetched(mmap_u8, start, end, batch_size, rng, decoder, limit=None):
    n_blocks = (end - start) // batch_size
    order = rng.permutation(n_blocks)
    if limit:
        order = order[:max(1, limit // batch_size)]

    q = queue.Queue(maxsize=4)
    stop_ev = threading.Event()

    def producer():
        try:
            for b in order:
                if stop_ev.is_set():
                    break
                lo = start + int(b) * batch_size
                raw = np.asarray(mmap_u8[lo:lo + batch_size])
                q.put(decoder.decode(raw))
        finally:
            q.put(None)

    th = threading.Thread(target=producer, daemon=True)
    th.start()
    try:
        while True:
            item = q.get()
            if item is None:
                break
            yield item
    finally:
        stop_ev.set()
        while not q.empty():
            try:
                q.get_nowait()
            except queue.Empty:
                break
        th.join(timeout=2.0)


def run_pass(model, mmap_u8, start, end, args, device, rng, decoder,
             optimizer=None, scheduler=None, limit=None, pairs_d=None):
    training = optimizer is not None
    model.train(training)
    bk_weights = torch.tensor(
        ENDGAME_BUCKET_WEIGHTS if args.endgame_boost > 0 else [1.0] * BUCKETS,
        device=device, dtype=torch.float32,
    )
    loss_sum = 0.0
    eg_loss_sum = 0.0
    count = eg_count = seen = step = 0
    t0 = time.time()
    n_pairs = len(pairs_d["tr_bk_a"]) if (training and pairs_d is not None and args.pair_weight > 0) else 0

    with torch.set_grad_enabled(training):
        for pu_f, pu_o, pt_f, pt_o, bk, sc in iter_prefetched(
            mmap_u8, start, end, args.batch, rng, decoder, limit=limit,
        ):
            if len(sc) == 0:
                continue
            step += 1
            pu_ft = torch.from_numpy(pu_f).to(device, non_blocking=True)
            pu_ot = torch.from_numpy(pu_o).to(device, non_blocking=True)
            pt_ft = torch.from_numpy(pt_f).to(device, non_blocking=True)
            pt_ot = torch.from_numpy(pt_o).to(device, non_blocking=True)
            bk_t = torch.from_numpy(bk).long().to(device, non_blocking=True)
            sc_t = torch.from_numpy(sc).to(device, non_blocking=True)

            target_wdl = torch.sigmoid(sc_t / SCALE)
            pred = model(pu_ft, pu_ot, pt_ft, pt_ot, bk_t)
            sq_err = (torch.sigmoid(pred) - target_wdl) ** 2

            if training:
                w = bk_weights[bk_t]
                loss = (sq_err * w).sum() / w.sum()
                if n_pairs >= args.pair_batch and (step % args.pair_every == 0):
                    pidx = rng.integers(0, n_pairs, size=args.pair_batch)
                    pa, pb = eval_pair_batch(
                        model,
                        pairs_d["tr_pu_a"][pidx], pairs_d["tr_pt_a"][pidx], pairs_d["tr_bk_a"][pidx],
                        pairs_d["tr_pu_b"][pidx], pairs_d["tr_pt_b"][pidx], pairs_d["tr_bk_b"][pidx],
                        device,
                    )
                    sa = torch.from_numpy(pairs_d["tr_sa"][pidx]).to(device)
                    sb = torch.from_numpy(pairs_d["tr_sb"][pidx]).to(device)
                    d_cp = sa - sb  # > 0 since A is better from root POV
                    # From child STM (opponent), pred_b > pred_a!
                    rank_bce = F.binary_cross_entropy_with_logits(2.0 * (pb - pa), torch.sigmoid(d_cp / 120.0))
                    wdl_diff_pred = torch.sigmoid(-pa) - torch.sigmoid(-pb)
                    wdl_diff_tgt = torch.sigmoid(sa / SCALE) - torch.sigmoid(sb / SCALE)
                    diff_mse = F.mse_loss(wdl_diff_pred, wdl_diff_tgt)
                    loss = loss + args.pair_weight * (0.04 * rank_bce + 0.5 * diff_mse)

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                scheduler.step()
                model.clip_weights()

            bs = len(sc)
            loss_sum += float(sq_err.sum().item())
            count += bs
            seen += bs
            eg_mask = bk_t <= 2
            if eg_mask.any():
                eg_loss_sum += float(sq_err[eg_mask].sum().item())
                eg_count += int(eg_mask.sum().item())

            if training and step % 200 == 0:
                rate = seen / max(1e-6, time.time() - t0)
                print(
                    f"    {seen / 1e6:6.2f}M pos  mse={loss_sum/count:.6f}  eg_mse={eg_loss_sum/max(1,eg_count):.6f}  "
                    f"({rate/1e3:.0f}k pos/s, lr={scheduler.get_last_lr()[0]:.2e})",
                    flush=True,
                )

    dt = max(1e-6, time.time() - t0)
    return loss_sum / max(count, 1), eg_loss_sum / max(eg_count, 1), seen, dt


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", type=Path)
    ap.add_argument("--h1", type=int, default=768)
    ap.add_argument("--nexo-dir", type=Path, default=ROOT.parent / "nexo/lab/datasets/lichess_20000_v1")
    ap.add_argument("--lichess-zst", type=Path, default=ROOT.parent / "Rizoma/data/lichess_db_eval.jsonl.zst")
    ap.add_argument("--pair-cache", type=Path, default=ROOT / "experiments/cnx5_mpv_pairs.npz")
    ap.add_argument("--max-pairs", type=int, default=50000)
    ap.add_argument("--pair-weight", type=float, default=0.10)
    ap.add_argument("--pair-every", type=int, default=4)
    ap.add_argument("--pair-batch", type=int, default=512)
    ap.add_argument("--endgame-boost", type=float, default=1.0)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--reset-schedule", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "models/conexo5.nnue")
    ap.add_argument("--ckpt", type=Path, default=ROOT / "experiments/cnx5_latest.pt")
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--epoch-size", type=int, default=16_000_000)
    ap.add_argument("--val-size", type=int, default=262_144)
    ap.add_argument("--batch", type=int, default=6144)
    ap.add_argument("--lr", type=float, default=2.0e-3)
    ap.add_argument("--seed", type=int, default=51)
    ap.add_argument("--decode-threads", type=int, default=4)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    decoder = Cnx4Decoder(threads=args.decode_threads)

    pairs_d = None
    if args.pair_weight > 0 and args.lichess_zst.exists():
        pairs_d = build_or_load_mpv_pairs(args.pair_cache, args.nexo_dir, args.lichess_zst, max_train_pairs=args.max_pairs)

    n_total = args.data.stat().st_size // 32
    mmap_u8 = np.memmap(args.data, dtype=np.uint8, mode="r", shape=(n_total, 32))
    n_val = min(args.val_size, max(args.batch, n_total // 100))
    n_train = n_total - n_val
    epoch_size = min(args.epoch_size, n_train)
    steps_per_epoch = max(1, epoch_size // args.batch)
    total_steps = steps_per_epoch * args.epochs

    model = CNX5Net(h1=args.h1).to(device)
    try:
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, fused=(device.type == "cuda"))
    except Exception:
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(s, total_steps) / total_steps)),
    )
    start_epoch = 1
    best_val = float("inf")
    if args.resume and args.resume.exists():
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        best_val = ck.get("val_mse", float("inf"))
        if not args.reset_schedule:
            optimizer.load_state_dict(ck["optimizer"])
            scheduler.load_state_dict(ck["scheduler"])
            start_epoch = ck["epoch"] + 1
        print(f"Resumed CNX5 (H1={args.h1}) from {args.resume} (best_val={best_val:.6f})", flush=True)

    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"CNX5 Deep VNNI (H1={args.h1}) | device={dev_name} | total={n_total:,} | "
          f"{epoch_size:,}/epoch x {args.epochs} epochs | batch={args.batch} | "
          f"endgame_boost={args.endgame_boost} | pair_w={args.pair_weight}", flush=True)

    for epoch in range(start_epoch, args.epochs + 1):
        print(f"\nÉpoca {epoch}/{args.epochs}", flush=True)
        tr_loss, tr_eg, seen, dt = run_pass(
            model, mmap_u8, 0, n_train, args, device, rng, decoder,
            optimizer=optimizer, scheduler=scheduler, limit=epoch_size, pairs_d=pairs_d,
        )
        va_loss, va_eg, _, _ = run_pass(
            model, mmap_u8, n_train, n_total, args, device, np.random.default_rng(0), decoder,
            limit=n_val,
        )
        va_pair = evaluate_mpv_pairs(model, pairs_d, device) if pairs_d is not None else 0.0
        print(
            f"  treino={tr_loss:.6f} (eg={tr_eg:.6f}) | valid={va_loss:.6f} (eg={va_eg:.6f}) | "
            f"val_pair_acc={va_pair*100:.2f}% | {seen/dt/1e3:.0f}k pos/s ({dt:.1f}s)",
            flush=True,
        )
        args.ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                 scheduler=scheduler.state_dict(), epoch=epoch, val_mse=va_loss,
                 val_eg_mse=va_eg, val_pair_acc=va_pair, h1=args.h1),
            args.ckpt,
        )
        if va_loss < best_val:
            best_val = va_loss
            export_cnx4_compat(model, args.out)
            print(f"  -> exportado melhor CNX5 (H1={args.h1}) para {args.out} (val_mse={best_val:.6f}, eg={va_eg:.6f}, pair={va_pair*100:.2f}%)", flush=True)


if __name__ == "__main__":
    main()
