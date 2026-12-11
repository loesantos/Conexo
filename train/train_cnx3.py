"""Train Conexo 3.0 (CNX3): Dual-Speed Positional+Relational NNUE + Uncertainty σ + Bilinear Tree Policy.

Features:
  - Warm-starts from CNX2 checkpoints (reusing 30M+ trained positional/relational weights);
  - Jointly trains Fast Positional Head (qsearch @ ~1+ MNPS), Full Relational Head (depth >= 2),
    Uncertainty Head σ, and Bilinear 64x64 Internal Tree Policy over Stockfish bestmoves;
  - Supports mixing Lichess packed data with Conexo Curiosity Self-Play packed `.bin` data.
"""
import argparse
import ctypes
import math
import os
from pathlib import Path
import queue
import struct
import threading
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]

BASE_INPUTS = 768
KING_BUCKETS = 8
POS_INPUTS = KING_BUCKETS * BASE_INPUTS  # 6144
REL_INPUTS = 768
MAX_REL_ACTIVE = 128
H_POS = 512
H_REL = 64
BUCKETS = 8
POL_DIM = 32
QA = 181
QB = 64
SCALE = 400

FT_POS_LIMIT = 3.0
FT_REL_LIMIT = 1.5
OUT_LIMIT = 4.0
BIAS_LIMIT = 8.0


def pack_2d(arr, pad_val):
    mask = arr < pad_val
    counts = mask.sum(axis=1, dtype=np.int32)
    offsets = np.empty(len(counts), dtype=np.int32)
    offsets[0] = 0
    if len(counts) > 1:
        np.cumsum(counts[:-1], out=offsets[1:])
    flat = arr[mask].astype(np.int32, copy=False)
    return flat, offsets


class Cnx3Decoder:
    def __init__(self, lib_path=ROOT / "build/libcnx2_fe.so", threads=4):
        self.lib = ctypes.CDLL(str(lib_path))
        self.lib.cnx2_fe_init.argtypes = []
        self.lib.cnx2_decode_batch.argtypes = [
            ctypes.c_void_p, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int,
        ]
        self.lib.cnx2_decode_batch.restype = ctypes.c_int
        self.lib.cnx2_fe_init()
        self.threads = threads

    def decode(self, raw_bytes_2d):
        n = raw_bytes_2d.shape[0]
        pu = np.empty((n, 32), dtype=np.int32)
        pt = np.empty((n, 32), dtype=np.int32)
        ru = np.empty((n, MAX_REL_ACTIVE), dtype=np.int32)
        rt = np.empty((n, MAX_REL_ACTIVE), dtype=np.int32)
        bk = np.empty(n, dtype=np.int32)
        sc = np.empty(n, dtype=np.float32)
        rs = np.empty(n, dtype=np.uint8)
        mv = np.empty(n, dtype=np.int32)
        nv = self.lib.cnx2_decode_batch(
            raw_bytes_2d.ctypes.data, n,
            pu.ctypes.data, pt.ctypes.data,
            ru.ctypes.data, rt.ctypes.data,
            bk.ctypes.data, sc.ctypes.data, rs.ctypes.data,
            mv.ctypes.data, self.threads,
        )
        pu_f, pu_o = pack_2d(pu[:nv], POS_INPUTS)
        pt_f, pt_o = pack_2d(pt[:nv], POS_INPUTS)
        ru_f, ru_o = pack_2d(ru[:nv], REL_INPUTS)
        rt_f, rt_o = pack_2d(rt[:nv], REL_INPUTS)
        return pu_f, pu_o, pt_f, pt_o, ru_f, ru_o, rt_f, rt_o, bk[:nv], sc[:nv], mv[:nv]


class CNX3Net(nn.Module):
    def __init__(self, h_pos=H_POS, h_rel=H_REL, buckets=BUCKETS, pol_dim=POL_DIM):
        super().__init__()
        self.h_pos = h_pos
        self.h_rel = h_rel
        self.buckets = buckets
        self.pol_dim = pol_dim

        # Factorized Positional Stream (folded into 8 King Buckets at export)
        self.ft_base = nn.EmbeddingBag(BASE_INPUTS, h_pos, mode="sum")
        self.ft_pos = nn.EmbeddingBag(POS_INPUTS, h_pos, mode="sum")
        self.ft_b = nn.Parameter(torch.zeros(h_pos))

        # Conexo Relational Graph Stream
        self.ft_rel = nn.EmbeddingBag(REL_INPUTS, h_rel, mode="sum")
        self.rel_b = nn.Parameter(torch.zeros(h_rel))

        pos_dim = 2 * h_pos
        full_dim = 2 * h_pos + 2 * h_rel

        # Dual-Speed Output Heads
        self.out_fast_w = nn.Parameter(torch.empty(buckets, pos_dim))
        self.out_fast_b = nn.Parameter(torch.zeros(buckets))
        self.out_val_w = nn.Parameter(torch.empty(buckets, full_dim))
        self.out_val_b = nn.Parameter(torch.zeros(buckets))
        self.out_unc_w = nn.Parameter(torch.empty(buckets, full_dim))
        self.out_unc_b = nn.Parameter(torch.full((buckets,), 0.15))

        # Bilinear Internal Policy Head
        self.pol_ctx_w = nn.Parameter(torch.empty(pol_dim, pos_dim))
        self.pol_ctx_b = nn.Parameter(torch.zeros(pol_dim))
        self.pol_from = nn.Parameter(torch.empty(64, pol_dim))
        self.pol_to = nn.Parameter(torch.empty(64, pol_dim))
        self.pol_bf = nn.Parameter(torch.zeros(64))
        self.pol_bt = nn.Parameter(torch.zeros(64))

        nn.init.normal_(self.ft_base.weight, 0.0, 0.08)
        nn.init.zeros_(self.ft_pos.weight)
        nn.init.normal_(self.ft_rel.weight, 0.0, 0.05)
        with torch.no_grad():
            nn.init.normal_(self.out_fast_w, 0.0, 1.0 / math.sqrt(pos_dim))
            nn.init.normal_(self.out_val_w, 0.0, 1.0 / math.sqrt(full_dim))
            nn.init.normal_(self.out_unc_w, 0.0, 0.25 / math.sqrt(full_dim))
            nn.init.normal_(self.pol_ctx_w, 0.0, 0.5 / math.sqrt(pos_dim))
            nn.init.normal_(self.pol_from, 0.0, 0.25)
            nn.init.normal_(self.pol_to, 0.0, 0.25)

    def forward(self, pu_f, pu_o, pt_f, pt_o, ru_f, ru_o, rt_f, rt_o, buckets):
        bu_f = torch.remainder(pu_f, BASE_INPUTS)
        bt_f = torch.remainder(pt_f, BASE_INPUTS)
        a_pu = torch.clamp(self.ft_pos(pu_f, pu_o) + self.ft_base(bu_f, pu_o) + self.ft_b, 0.0, 1.0)
        a_pt = torch.clamp(self.ft_pos(pt_f, pt_o) + self.ft_base(bt_f, pt_o) + self.ft_b, 0.0, 1.0)
        a_ru = torch.clamp(self.ft_rel(ru_f, ru_o) + self.rel_b, 0.0, 1.0)
        a_rt = torch.clamp(self.ft_rel(rt_f, rt_o) + self.rel_b, 0.0, 1.0)

        h_pos = torch.cat([a_pu * a_pu, a_pt * a_pt], dim=1)
        h_full = torch.cat([h_pos, a_ru * a_ru, a_rt * a_rt], dim=1)

        pred_fast = (h_pos * self.out_fast_w[buckets]).sum(dim=1) + self.out_fast_b[buckets]
        pred_val = (h_full * self.out_val_w[buckets]).sum(dim=1) + self.out_val_b[buckets]
        pred_unc = (h_full.detach() * self.out_unc_w[buckets]).sum(dim=1) + self.out_unc_b[buckets]

        # Bilinear Policy logits (B, 4096) over (rel_from, rel_to) from detached h_pos (zero interference to value!)
        ctx = F.linear(h_pos.detach(), self.pol_ctx_w, self.pol_ctx_b)  # (B, POL_DIM)
        q = ctx.unsqueeze(1) * self.pol_from.unsqueeze(0)               # (B, 64, POL_DIM)
        logits = torch.matmul(q, self.pol_to.T) + self.pol_bf.view(1, 64, 1) + self.pol_bt.view(1, 1, 64)
        return pred_fast, pred_val, pred_unc, logits.view(-1, 4096)

    @torch.no_grad()
    def clip_weights(self):
        self.ft_base.weight.clamp_(-1.8, 1.8)
        self.ft_pos.weight.clamp_(-1.2, 1.2)
        self.ft_b.clamp_(-FT_POS_LIMIT, FT_POS_LIMIT)
        self.ft_rel.weight.clamp_(-FT_REL_LIMIT, FT_REL_LIMIT)
        self.rel_b.clamp_(-FT_REL_LIMIT, FT_REL_LIMIT)
        self.out_fast_w.clamp_(-OUT_LIMIT, OUT_LIMIT)
        self.out_fast_b.clamp_(-BIAS_LIMIT, BIAS_LIMIT)
        self.out_val_w.clamp_(-OUT_LIMIT, OUT_LIMIT)
        self.out_val_b.clamp_(-BIAS_LIMIT, BIAS_LIMIT)
        self.out_unc_w.clamp_(-OUT_LIMIT, OUT_LIMIT)
        self.out_unc_b.clamp_(-BIAS_LIMIT, BIAS_LIMIT)
        self.pol_ctx_w.clamp_(-OUT_LIMIT, OUT_LIMIT)
        self.pol_ctx_b.clamp_(-BIAS_LIMIT, BIAS_LIMIT)

    def warm_start_from_cnx2(self, ckpt_path: Path, device):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        sd = ck["model"]
        cur = self.state_dict()
        loaded = 0
        for k, v in sd.items():
            if k in cur and cur[k].shape == v.shape:
                cur[k].copy_(v)
                loaded += 1
        # Initialize Fast Positional Head from the positional slice of CNX2's Value Head!
        if "out_val_w" in sd and "out_val_b" in sd:
            cur["out_fast_w"].copy_(sd["out_val_w"][:, :2 * self.h_pos])
            cur["out_fast_b"].copy_(sd["out_val_b"])
        self.load_state_dict(cur)
        print(f"Warm-start CNX2 -> CNX3: {loaded} tensores carregados de {ckpt_path} "
              f"(val_mse anterior={ck.get('val_mse', 0):.6f})", flush=True)


def export_cnx3(model: CNX3Net, path: Path):
    model.clip_weights()
    base_w = model.ft_base.weight.detach().cpu().numpy()
    res_w = model.ft_pos.weight.detach().cpu().numpy().reshape(KING_BUCKETS, BASE_INPUTS, model.h_pos)
    ft_w = np.clip(res_w + base_w[None, :, :], -FT_POS_LIMIT, FT_POS_LIMIT).reshape(POS_INPUTS, model.h_pos)
    ft_b = model.ft_b.detach().cpu().numpy()
    rel_w = model.ft_rel.weight.detach().cpu().numpy()
    rel_b = model.rel_b.detach().cpu().numpy()
    out_fast_w = model.out_fast_w.detach().cpu().numpy()
    out_fast_b = model.out_fast_b.detach().cpu().numpy()
    out_val_w = model.out_val_w.detach().cpu().numpy()
    out_val_b = model.out_val_b.detach().cpu().numpy()
    out_unc_w = model.out_unc_w.detach().cpu().numpy()
    out_unc_b = model.out_unc_b.detach().cpu().numpy()
    pol_ctx_w = model.pol_ctx_w.detach().cpu().numpy()
    pol_ctx_b = model.pol_ctx_b.detach().cpu().numpy()
    pol_from = model.pol_from.detach().cpu().numpy().astype("<f4")
    pol_to = model.pol_to.detach().cpu().numpy().astype("<f4")
    pol_bf = model.pol_bf.detach().cpu().numpy().astype("<f4")
    pol_bt = model.pol_bt.detach().cpu().numpy().astype("<f4")

    def q16(arr, scale):
        q = np.round(arr * scale)
        assert np.abs(q).max() <= 32767, f"int16 overflow: {np.abs(q).max()}"
        return q.astype("<i2")

    def q32(arr, scale):
        q = np.round(arr * scale)
        assert np.abs(q).max() <= 2147483647, f"int32 overflow: {np.abs(q).max()}"
        return q.astype("<i4")

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        f.write(struct.pack(
            "<4s10I", b"CNX3", 3, POS_INPUTS, REL_INPUTS,
            model.h_pos, model.h_rel, model.buckets, model.pol_dim, QA, QB, SCALE,
        ))
        f.write(q16(ft_w, QA).tobytes())
        f.write(q16(ft_b, QA).tobytes())
        f.write(q16(rel_w, QA).tobytes())
        f.write(q16(rel_b, QA).tobytes())
        f.write(q16(out_fast_w, QB).tobytes())
        f.write(q32(out_fast_b, QA * QA * QB).tobytes())
        f.write(q16(out_val_w, QB).tobytes())
        f.write(q32(out_val_b, QA * QA * QB).tobytes())
        f.write(q16(out_unc_w, QB).tobytes())
        f.write(q32(out_unc_b, QA * QA * QB).tobytes())
        f.write(q16(pol_ctx_w, QB).tobytes())
        f.write(q32(pol_ctx_b, QA * QA * QB).tobytes())
        f.write(pol_from.tobytes())
        f.write(pol_to.tobytes())
        f.write(pol_bf.tobytes())
        f.write(pol_bt.tobytes())
    os.replace(tmp, path)


def iter_prefetched(mmap_u8, start, end, batch_size, rng, decoder, limit=None, extra_u8=None, extra_frac=0.15):
    n_blocks = (end - start) // batch_size
    order = rng.permutation(n_blocks)
    if limit:
        order = order[:max(1, limit // batch_size)]

    q = queue.Queue(maxsize=4)
    stop_ev = threading.Event()
    n_extra = len(extra_u8) if extra_u8 is not None else 0
    k_extra = int(batch_size * extra_frac) if n_extra >= 256 else 0

    def producer():
        try:
            for b in order:
                if stop_ev.is_set():
                    break
                lo = start + int(b) * batch_size
                if k_extra > 0:
                    main_part = np.asarray(mmap_u8[lo:lo + batch_size - k_extra])
                    e_idx = rng.integers(0, n_extra, size=k_extra)
                    extra_part = np.asarray(extra_u8[e_idx])
                    raw = np.vstack([main_part, extra_part])
                else:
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
        th.join()


def run_pass(model, mmap_u8, start, end, args, device, rng, decoder, optimizer=None, scheduler=None,
             limit=None, extra_u8=None):
    training = optimizer is not None
    model.train(training)
    fast_sum = full_sum = unc_sum = pol_sum = 0.0
    pol_hits = pol_cnt = 0
    count = seen = 0
    t0 = time.time()

    with torch.set_grad_enabled(training):
        for pu_f, pu_o, pt_f, pt_o, ru_f, ru_o, rt_f, rt_o, bk, sc, mv in iter_prefetched(
            mmap_u8, start, end, args.batch, rng, decoder, limit=limit,
            extra_u8=extra_u8 if training else None, extra_frac=args.extra_frac,
        ):
            if len(sc) == 0:
                continue
            pu_ft = torch.from_numpy(pu_f).to(device, non_blocking=True)
            pu_ot = torch.from_numpy(pu_o).to(device, non_blocking=True)
            pt_ft = torch.from_numpy(pt_f).to(device, non_blocking=True)
            pt_ot = torch.from_numpy(pt_o).to(device, non_blocking=True)
            ru_ft = torch.from_numpy(ru_f).to(device, non_blocking=True)
            ru_ot = torch.from_numpy(ru_o).to(device, non_blocking=True)
            rt_ft = torch.from_numpy(rt_f).to(device, non_blocking=True)
            rt_ot = torch.from_numpy(rt_o).to(device, non_blocking=True)
            bk_t = torch.from_numpy(bk).long().to(device, non_blocking=True)
            sc_t = torch.from_numpy(sc).to(device, non_blocking=True)
            mv_t = torch.from_numpy(mv).long().to(device, non_blocking=True)

            target_wdl = torch.sigmoid(sc_t / SCALE)
            pred_fast, pred_val, pred_unc, pol_logits = model(
                pu_ft, pu_ot, pt_ft, pt_ot, ru_ft, ru_ot, rt_ft, rt_ot, bk_t
            )
            loss_fast = torch.mean((torch.sigmoid(pred_fast) - target_wdl) ** 2)
            loss_full = torch.mean((torch.sigmoid(pred_val) - target_wdl) ** 2)

            err_target = torch.clamp((sc_t - pred_val.detach() * SCALE).abs(), 0.0, 600.0) / SCALE
            loss_unc = F.smooth_l1_loss(pred_unc, err_target)

            loss_pol = F.cross_entropy(pol_logits, mv_t, ignore_index=-1)
            loss = loss_full + 0.5 * loss_fast + 0.25 * loss_unc + 0.15 * loss_pol

            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                scheduler.step()
                model.clip_weights()

            bs = len(sc)
            fast_sum += loss_fast.item() * bs
            full_sum += loss_full.item() * bs
            unc_sum += loss_unc.item() * bs
            pol_sum += loss_pol.item() * bs
            valid_m = mv_t >= 0
            if valid_m.any():
                pol_hits += int((pol_logits[valid_m].argmax(dim=1) == mv_t[valid_m]).sum().item())
                pol_cnt += int(valid_m.sum().item())
            count += bs
            seen += bs
            if training and (seen // args.batch) % 200 == 0:
                rate = seen / max(1e-6, time.time() - t0)
                print(
                    f"    {seen / 1e6:5.2f}M pos  full={full_sum/count:.6f} fast={fast_sum/count:.6f} "
                    f"unc={unc_sum/count:.5f} pol_ce={pol_sum/count:.3f} raw_top1={100*pol_hits/max(1,pol_cnt):.1f}% "
                    f"({rate/1e3:.0f}k pos/s, lr={scheduler.get_last_lr()[0]:.2e})",
                    flush=True,
                )
    dt = max(1e-6, time.time() - t0)
    return (
        full_sum / max(count, 1),
        fast_sum / max(count, 1),
        unc_sum / max(count, 1),
        pol_sum / max(count, 1),
        pol_hits / max(pol_cnt, 1),
        seen,
        dt,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", type=Path, help="packed 32-byte Lichess .bin file")
    ap.add_argument("--extra-data", type=Path, default=None, help="optional curiosity self-play .bin file")
    ap.add_argument("--extra-frac", type=float, default=0.15)
    ap.add_argument("--warm-start", type=Path, default=None, help="CNX2 .pt checkpoint to warm-start from")
    ap.add_argument("--resume", type=Path, default=None, help="CNX3 .pt checkpoint to resume")
    ap.add_argument("--reset-schedule", action="store_true", help="keep model weights from --resume with fresh LR schedule")
    ap.add_argument("--out", type=Path, default=ROOT / "models/conexo3.nnue")
    ap.add_argument("--ckpt", type=Path, default=ROOT / "experiments/cnx3_latest.pt")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--epoch-size", type=int, default=6_000_000)
    ap.add_argument("--val-size", type=int, default=262_144)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--pol-lr", type=float, default=4.0e-3)
    ap.add_argument("--seed", type=int, default=23)
    ap.add_argument("--decode-threads", type=int, default=4)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    decoder = Cnx3Decoder(threads=args.decode_threads)

    n_total = args.data.stat().st_size // 32
    mmap_u8 = np.memmap(args.data, dtype=np.uint8, mode="r", shape=(n_total, 32))
    extra_u8 = None
    if args.extra_data and args.extra_data.exists() and args.extra_data.stat().st_size >= 32 * 256:
        ne = args.extra_data.stat().st_size // 32
        extra_u8 = np.memmap(args.extra_data, dtype=np.uint8, mode="r", shape=(ne, 32))
        print(f"Extra Curiosity Self-Play data: {ne:,} posições ({args.extra_data})", flush=True)

    n_val = min(args.val_size, max(args.batch, n_total // 100))
    n_train = n_total - n_val
    epoch_size = min(args.epoch_size, n_train)
    steps_per_epoch = max(1, epoch_size // args.batch)
    total_steps = steps_per_epoch * args.epochs

    model = CNX3Net().to(device)
    if args.warm_start and args.warm_start.exists() and not (args.resume and args.resume.exists()):
        model.warm_start_from_cnx2(args.warm_start, device)

    pol_params = [model.pol_ctx_w, model.pol_ctx_b, model.pol_from, model.pol_to, model.pol_bf, model.pol_bt]
    pol_ids = {id(p) for p in pol_params}
    val_params = [p for p in model.parameters() if id(p) not in pol_ids]
    param_groups = [
        {"params": val_params, "lr": args.lr},
        {"params": pol_params, "lr": args.pol_lr},
    ]
    try:
        optimizer = torch.optim.Adam(param_groups, fused=(device.type == "cuda"))
    except Exception:
        optimizer = torch.optim.Adam(param_groups)

    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(s, total_steps) / total_steps)),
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
        print(f"Resumed CNX3 from {args.resume} (best_val={best_val:.6f}, reset_schedule={args.reset_schedule})", flush=True)

    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"CNX3 (Dual-Speed + Bilinear Policy) | device={dev_name} | total={n_total:,} | "
          f"{epoch_size:,}/epoch x {args.epochs} epochs | batch={args.batch}", flush=True)

    for epoch in range(start_epoch, args.epochs + 1):
        print(f"\nÉpoca {epoch}/{args.epochs}", flush=True)
        tr = run_pass(
            model, mmap_u8, 0, n_train, args, device, rng, decoder,
            optimizer=optimizer, scheduler=scheduler, limit=epoch_size, extra_u8=extra_u8,
        )
        va = run_pass(
            model, mmap_u8, n_train, n_total, args, device, np.random.default_rng(0), decoder,
            limit=n_val,
        )
        print(
            f"  treino full={tr[0]:.6f} fast={tr[1]:.6f} unc={tr[2]:.5f} pol_ce={tr[3]:.3f} raw_top1={100*tr[4]:.1f}%\n"
            f"  valid  full={va[0]:.6f} fast={va[1]:.6f} unc={va[2]:.5f} pol_ce={va[3]:.3f} raw_top1={100*va[4]:.1f}% "
            f"| {tr[5]/tr[6]/1e3:.0f}k pos/s ({tr[6]:.1f}s)",
            flush=True,
        )
        args.ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                 scheduler=scheduler.state_dict(), epoch=epoch,
                 val_mse=va[0], val_fast_mse=va[1], val_unc=va[2], val_pol_ce=va[3]),
            args.ckpt,
        )
        if va[0] < best_val:
            best_val = va[0]
            export_cnx3(model, args.out)
            print(f"  -> exportado melhor CNX3 para {args.out} (full={va[0]:.6f}, fast={va[1]:.6f})", flush=True)
        elif not args.out.exists():
            export_cnx3(model, args.out)


if __name__ == "__main__":
    main()
