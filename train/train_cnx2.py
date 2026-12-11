"""Train Conexo 2.0 (CNX2) Dual-Stream Edge-King-SCReLU + Uncertainty network on packed Lichess data.

Uses:
  - C++ shared feature extractor (build/libcnx2_fe.so) for exact train/inference parity;
  - Packed 1D EmbeddingBag (zero padding lookups on GPU);
  - Virtual 768-feature shared base factorizer folded into all 8 King Buckets at export (zero C++ cost).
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
QA = 181
QB = 64
SCALE = 400

FT_POS_LIMIT = 3.0
FT_REL_LIMIT = 1.5
OUT_LIMIT = 4.0
BIAS_LIMIT = 8.0


def pack_2d(arr, pad_val):
    """Pack padded 2D int32 array -> (flat_idx int32, offsets int32) with zero padding elements."""
    mask = arr < pad_val
    counts = mask.sum(axis=1, dtype=np.int32)
    offsets = np.empty(len(counts), dtype=np.int32)
    offsets[0] = 0
    if len(counts) > 1:
        np.cumsum(counts[:-1], out=offsets[1:])
    flat = arr[mask].astype(np.int32, copy=False)
    return flat, offsets


class Cnx2Decoder:
    def __init__(self, lib_path=ROOT / "build/libcnx2_fe.so", threads=4):
        self.lib = ctypes.CDLL(str(lib_path))
        self.lib.cnx2_fe_init.argtypes = []
        self.lib.cnx2_decode_batch.argtypes = [
            ctypes.c_void_p, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int,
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
        nv = self.lib.cnx2_decode_batch(
            raw_bytes_2d.ctypes.data, n,
            pu.ctypes.data, pt.ctypes.data,
            ru.ctypes.data, rt.ctypes.data,
            bk.ctypes.data, sc.ctypes.data, rs.ctypes.data,
            self.threads,
        )
        pu_f, pu_o = pack_2d(pu[:nv], POS_INPUTS)
        pt_f, pt_o = pack_2d(pt[:nv], POS_INPUTS)
        ru_f, ru_o = pack_2d(ru[:nv], REL_INPUTS)
        rt_f, rt_o = pack_2d(rt[:nv], REL_INPUTS)
        return pu_f, pu_o, pt_f, pt_o, ru_f, ru_o, rt_f, rt_o, bk[:nv], sc[:nv]


class CNX2Net(nn.Module):
    def __init__(self, h_pos=H_POS, h_rel=H_REL, buckets=BUCKETS):
        super().__init__()
        self.h_pos = h_pos
        self.h_rel = h_rel
        self.buckets = buckets
        # Virtual factorizer: shared 768 base + 8-bucket residual (folded into ft_pos at export!).
        self.ft_base = nn.EmbeddingBag(BASE_INPUTS, h_pos, mode="sum")
        self.ft_pos = nn.EmbeddingBag(POS_INPUTS, h_pos, mode="sum")
        self.ft_b = nn.Parameter(torch.zeros(h_pos))

        self.ft_rel = nn.EmbeddingBag(REL_INPUTS, h_rel, mode="sum")
        self.rel_b = nn.Parameter(torch.zeros(h_rel))

        out_dim = 2 * h_pos + 2 * h_rel
        self.out_val_w = nn.Parameter(torch.empty(buckets, out_dim))
        self.out_val_b = nn.Parameter(torch.zeros(buckets))
        self.out_unc_w = nn.Parameter(torch.empty(buckets, out_dim))
        self.out_unc_b = nn.Parameter(torch.full((buckets,), 0.15))

        nn.init.normal_(self.ft_base.weight, 0.0, 0.08)
        nn.init.zeros_(self.ft_pos.weight)
        nn.init.normal_(self.ft_rel.weight, 0.0, 0.05)
        with torch.no_grad():
            nn.init.normal_(self.out_val_w, 0.0, 1.0 / math.sqrt(out_dim))
            nn.init.normal_(self.out_unc_w, 0.0, 0.25 / math.sqrt(out_dim))

    def forward(self, pu_f, pu_o, pt_f, pt_o, ru_f, ru_o, rt_f, rt_o, buckets):
        bu_f = torch.remainder(pu_f, BASE_INPUTS)
        bt_f = torch.remainder(pt_f, BASE_INPUTS)
        a_pu = torch.clamp(self.ft_pos(pu_f, pu_o) + self.ft_base(bu_f, pu_o) + self.ft_b, 0.0, 1.0)
        a_pt = torch.clamp(self.ft_pos(pt_f, pt_o) + self.ft_base(bt_f, pt_o) + self.ft_b, 0.0, 1.0)
        a_ru = torch.clamp(self.ft_rel(ru_f, ru_o) + self.rel_b, 0.0, 1.0)
        a_rt = torch.clamp(self.ft_rel(rt_f, rt_o) + self.rel_b, 0.0, 1.0)
        h = torch.cat([a_pu * a_pu, a_pt * a_pt, a_ru * a_ru, a_rt * a_rt], dim=1)
        pred_val = (h * self.out_val_w[buckets]).sum(dim=1) + self.out_val_b[buckets]
        pred_unc = (h.detach() * self.out_unc_w[buckets]).sum(dim=1) + self.out_unc_b[buckets]
        return pred_val, pred_unc

    @torch.no_grad()
    def clip_weights(self):
        # Ensure folded weight (ft_pos + ft_base) stays well inside [-FT_POS_LIMIT, FT_POS_LIMIT].
        self.ft_base.weight.clamp_(-1.8, 1.8)
        self.ft_pos.weight.clamp_(-1.2, 1.2)
        self.ft_b.clamp_(-FT_POS_LIMIT, FT_POS_LIMIT)
        self.ft_rel.weight.clamp_(-FT_REL_LIMIT, FT_REL_LIMIT)
        self.rel_b.clamp_(-FT_REL_LIMIT, FT_REL_LIMIT)
        self.out_val_w.clamp_(-OUT_LIMIT, OUT_LIMIT)
        self.out_val_b.clamp_(-BIAS_LIMIT, BIAS_LIMIT)
        self.out_unc_w.clamp_(-OUT_LIMIT, OUT_LIMIT)
        self.out_unc_b.clamp_(-BIAS_LIMIT, BIAS_LIMIT)


def export_cnx2(model: CNX2Net, path: Path):
    model.clip_weights()
    base_w = model.ft_base.weight.detach().cpu().numpy()                         # (768, H_POS)
    res_w = model.ft_pos.weight.detach().cpu().numpy().reshape(KING_BUCKETS, BASE_INPUTS, model.h_pos)
    ft_w = np.clip(res_w + base_w[None, :, :], -FT_POS_LIMIT, FT_POS_LIMIT).reshape(POS_INPUTS, model.h_pos)
    ft_b = model.ft_b.detach().cpu().numpy()
    rel_w = model.ft_rel.weight.detach().cpu().numpy()
    rel_b = model.rel_b.detach().cpu().numpy()
    out_val_w = model.out_val_w.detach().cpu().numpy()
    out_val_b = model.out_val_b.detach().cpu().numpy()
    out_unc_w = model.out_unc_w.detach().cpu().numpy()
    out_unc_b = model.out_unc_b.detach().cpu().numpy()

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
            "<4s9I", b"CNX2", 2, POS_INPUTS, REL_INPUTS,
            model.h_pos, model.h_rel, model.buckets, QA, QB, SCALE,
        ))
        f.write(q16(ft_w, QA).tobytes())
        f.write(q16(ft_b, QA).tobytes())
        f.write(q16(rel_w, QA).tobytes())
        f.write(q16(rel_b, QA).tobytes())
        f.write(q16(out_val_w, QB).tobytes())
        f.write(q32(out_val_b, QA * QA * QB).tobytes())
        f.write(q16(out_unc_w, QB).tobytes())
        f.write(q32(out_unc_b, QA * QA * QB).tobytes())
    os.replace(tmp, path)


def iter_prefetched(mmap_u8, start, end, batch_size, rng, decoder, limit=None):
    n_blocks = (end - start) // batch_size
    order = rng.permutation(n_blocks)
    if limit:
        max_blocks = max(1, limit // batch_size)
        order = order[:max_blocks]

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
        th.join()


def run_pass(model, mmap_u8, start, end, args, device, rng, decoder, optimizer=None, scheduler=None, limit=None):
    training = optimizer is not None
    model.train(training)
    val_loss_sum = unc_loss_sum = 0.0
    count = seen = 0
    t0 = time.time()

    with torch.set_grad_enabled(training):
        for pu_f, pu_o, pt_f, pt_o, ru_f, ru_o, rt_f, rt_o, bk, sc in iter_prefetched(
            mmap_u8, start, end, args.batch, rng, decoder, limit=limit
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

            target_wdl = torch.sigmoid(sc_t / SCALE)
            pred_val, pred_unc = model(pu_ft, pu_ot, pt_ft, pt_ot, ru_ft, ru_ot, rt_ft, rt_ot, bk_t)
            pred_wdl = torch.sigmoid(pred_val)
            loss_val = torch.mean((pred_wdl - target_wdl) ** 2)

            err_target = torch.clamp((sc_t - pred_val.detach() * SCALE).abs(), 0.0, 600.0) / SCALE
            loss_unc = F.smooth_l1_loss(pred_unc, err_target)
            loss = loss_val + 0.25 * loss_unc

            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                scheduler.step()
                model.clip_weights()

            bs = len(sc)
            val_loss_sum += loss_val.item() * bs
            unc_loss_sum += loss_unc.item() * bs
            count += bs
            seen += bs
            if training and (seen // args.batch) % 150 == 0:
                rate = seen / max(1e-6, time.time() - t0)
                print(
                    f"    {seen / 1e6:6.2f}M pos  val_mse={val_loss_sum / count:.6f}  "
                    f"unc_l1={unc_loss_sum / count:.5f}  ({rate / 1e3:.0f}k pos/s, "
                    f"lr={scheduler.get_last_lr()[0]:.2e})",
                    flush=True,
                )
    dt = max(1e-6, time.time() - t0)
    return val_loss_sum / max(count, 1), unc_loss_sum / max(count, 1), seen, dt


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", type=Path, help="packed 32-byte Lichess .bin file")
    ap.add_argument("--out", type=Path, default=ROOT / "models/conexo2.nnue")
    ap.add_argument("--ckpt", type=Path, default=ROOT / "experiments/cnx2_latest.pt")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--epoch-size", type=int, default=6_000_000)
    ap.add_argument("--val-size", type=int, default=262_144)
    ap.add_argument("--batch", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--decode-threads", type=int, default=4)
    ap.add_argument("--resume", type=Path, default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    decoder = Cnx2Decoder(threads=args.decode_threads)

    total_bytes = args.data.stat().st_size
    n_total = total_bytes // 32
    mmap_u8 = np.memmap(args.data, dtype=np.uint8, mode="r", shape=(n_total, 32))
    n_val = min(args.val_size, max(args.batch, n_total // 100))
    n_train = n_total - n_val
    epoch_size = min(args.epoch_size, n_train)
    steps_per_epoch = max(1, epoch_size // args.batch)
    total_steps = steps_per_epoch * args.epochs

    model = CNX2Net().to(device)
    try:
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, fused=(device.type == "cuda"))
    except Exception:
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(s, total_steps) / total_steps)),
    )
    start_epoch = 1
    if args.resume and args.resume.exists():
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        start_epoch = ck["epoch"] + 1

    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"CNX2 (Factorized+Packed) | device={dev_name} | total={n_total:,} (train={n_train:,}, val={n_val:,}) | "
          f"{epoch_size:,}/epoch x {args.epochs} epochs | batch={args.batch}", flush=True)

    best_val = float("inf")
    for epoch in range(start_epoch, args.epochs + 1):
        print(f"\nÉpoca {epoch}/{args.epochs}", flush=True)
        tr_v, tr_u, seen, dt = run_pass(
            model, mmap_u8, 0, n_train, args, device, rng, decoder,
            optimizer=optimizer, scheduler=scheduler, limit=epoch_size,
        )
        va_v, va_u, _, _ = run_pass(
            model, mmap_u8, n_train, n_total, args, device, np.random.default_rng(0), decoder,
            limit=n_val,
        )
        print(
            f"  treino val_mse={tr_v:.6f} unc={tr_u:.5f} | "
            f"validação val_mse={va_v:.6f} unc={va_u:.5f} | "
            f"{seen / dt / 1e3:.0f}k pos/s ({dt:.1f}s)",
            flush=True,
        )
        args.ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                 scheduler=scheduler.state_dict(), epoch=epoch, val_mse=va_v, val_unc=va_u),
            args.ckpt,
        )
        if va_v < best_val:
            best_val = va_v
            export_cnx2(model, args.out)
            print(f"  -> exportado melhor modelo CNX2 para {args.out} (val_mse={best_val:.6f})", flush=True)


if __name__ == "__main__":
    main()
