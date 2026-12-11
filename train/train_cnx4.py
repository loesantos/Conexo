"""Train Conexo 4.0 (CNX4) Deep AVX-512 VNNI NNUE:
6144 (8 King Buckets + Mirror) -> 512x2 (Pairwise -> 512) -> L2(32, SCReLU) -> L3(32, CReLU) -> 1 + Skip (8 Output Buckets).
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

ROOT = Path(__file__).resolve().parents[1]

BASE_INPUTS = 768
KING_BUCKETS = 8
POS_INPUTS = KING_BUCKETS * BASE_INPUTS  # 6144
H1 = 512
L2 = 32
L3 = 32
BUCKETS = 8
QA = 127
QW = 64
SCALE = 400

FT_POS_LIMIT = 3.0
W_INT8_LIMIT = 127.0 / QW  # 1.984375 -> fits signed int8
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


class CNX4Net(nn.Module):
    def __init__(self, h1=H1, l2=L2, l3=L3, buckets=BUCKETS):
        super().__init__()
        self.h1 = h1
        self.l2 = l2
        self.l3 = l3
        self.buckets = buckets

        # Factorized Positional Stream (folded into 8 King Buckets at export)
        self.ft_base = nn.EmbeddingBag(BASE_INPUTS, h1, mode="sum")
        self.ft_pos = nn.EmbeddingBag(POS_INPUTS, h1, mode="sum")
        self.ft_b = nn.Parameter(torch.zeros(h1))

        # Per-bucket dense layers: L2 (512 -> 32), L3 (32 -> 32), L4 (32 -> 1)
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
        # Pairwise multiplication: (B, 512) -> (B, 256) per perspective -> (B, 512)
        u1 = torch.cat([a_u[:, :half] * a_u[:, half:], a_t[:, :half] * a_t[:, half:]], dim=1)

        # L2/L3/L4 via single cuBLAS GEMM + bucket gather (low VRAM, zero CPU-GPU sync)
        ar = torch.arange(u1.shape[0], device=u1.device)
        z2_all = nn.functional.linear(u1, self.l2_w.reshape(self.buckets * self.l2, self.h1), self.l2_b.reshape(-1))
        z2 = z2_all.view(-1, self.buckets, self.l2)[ar, buckets]
        skip = z2[:, -1]
        u2 = torch.clamp(z2, 0.0, 1.0)
        u2 = u2 * u2  # SCReLU

        z3_all = nn.functional.linear(u2, self.l3_w.reshape(self.buckets * self.l3, self.l2), self.l3_b.reshape(-1))
        z3 = z3_all.view(-1, self.buckets, self.l3)[ar, buckets]
        u3 = torch.clamp(z3, 0.0, 1.0)  # CReLU

        out_all = nn.functional.linear(u3, self.l4_w, self.l4_b)
        out = out_all[ar, buckets] + skip
        return out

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


def export_cnx4(model: CNX4Net, path: Path):
    model.clip_weights()
    base_w = model.ft_base.weight.detach().cpu().numpy()
    res_w = model.ft_pos.weight.detach().cpu().numpy().reshape(KING_BUCKETS, BASE_INPUTS, model.h1)
    ft_w = np.clip(res_w + base_w[None, :, :], -FT_POS_LIMIT, FT_POS_LIMIT).reshape(POS_INPUTS, model.h1)
    ft_b = model.ft_b.detach().cpu().numpy()

    # Pack L2 (B, 32, 512) -> (B, 128, 32, 4) and L3 (B, 32, 32) -> (B, 8, 32, 4) for AVX-512 VNNI vpdpbusd!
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
        q = np.clip(np.round(arr * scale), -127, 127)
        return q.astype("<i1")

    def q32(arr, scale):
        q = np.round(arr * scale)
        assert np.abs(q).max() <= 2147483647
        return q.astype("<i4")

    bias_scale = 126 * QW  # matches pairwise scale 127*127>>7 = 126 times QW=64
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
    loss_sum = 0.0
    count = seen = 0
    t0 = time.time()

    with torch.set_grad_enabled(training):
        for pu_f, pu_o, pt_f, pt_o, bk, sc in iter_prefetched(
            mmap_u8, start, end, args.batch, rng, decoder, limit=limit,
            extra_u8=extra_u8 if training else None, extra_frac=args.extra_frac,
        ):
            if len(sc) == 0:
                continue
            pu_ft = torch.from_numpy(pu_f).to(device, non_blocking=True)
            pu_ot = torch.from_numpy(pu_o).to(device, non_blocking=True)
            pt_ft = torch.from_numpy(pt_f).to(device, non_blocking=True)
            pt_ot = torch.from_numpy(pt_o).to(device, non_blocking=True)
            bk_t = torch.from_numpy(bk).long().to(device, non_blocking=True)
            sc_t = torch.from_numpy(sc).to(device, non_blocking=True)

            target_wdl = torch.sigmoid(sc_t / SCALE)
            pred = model(pu_ft, pu_ot, pt_ft, pt_ot, bk_t)
            loss = torch.mean((torch.sigmoid(pred) - target_wdl) ** 2)

            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                scheduler.step()
                model.clip_weights()

            bs = len(sc)
            loss_sum += loss.item() * bs
            count += bs
            seen += bs
            if training and (seen // args.batch) % 200 == 0:
                rate = seen / max(1e-6, time.time() - t0)
                print(
                    f"    {seen / 1e6:6.2f}M pos  val_mse={loss_sum/count:.6f}  "
                    f"({rate/1e3:.0f}k pos/s, lr={scheduler.get_last_lr()[0]:.2e})",
                    flush=True,
                )
    dt = max(1e-6, time.time() - t0)
    return loss_sum / max(count, 1), seen, dt


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", type=Path)
    ap.add_argument("--extra-data", type=Path, default=None)
    ap.add_argument("--extra-frac", type=float, default=0.15)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--reset-schedule", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "models/conexo4.nnue")
    ap.add_argument("--ckpt", type=Path, default=ROOT / "experiments/cnx4_latest.pt")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--epoch-size", type=int, default=16_000_000)
    ap.add_argument("--val-size", type=int, default=262_144)
    ap.add_argument("--batch", type=int, default=8192)
    ap.add_argument("--lr", type=float, default=2.5e-3)
    ap.add_argument("--seed", type=int, default=31)
    ap.add_argument("--decode-threads", type=int, default=4)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    decoder = Cnx4Decoder(threads=args.decode_threads)

    n_total = args.data.stat().st_size // 32
    mmap_u8 = np.memmap(args.data, dtype=np.uint8, mode="r", shape=(n_total, 32))
    extra_u8 = None
    if args.extra_data and args.extra_data.exists() and args.extra_data.stat().st_size >= 32 * 256:
        ne = args.extra_data.stat().st_size // 32
        extra_u8 = np.memmap(args.extra_data, dtype=np.uint8, mode="r", shape=(ne, 32))
        print(f"Extra Curiosity Self-Play: {ne:,} posições", flush=True)

    n_val = min(args.val_size, max(args.batch, n_total // 100))
    n_train = n_total - n_val
    epoch_size = min(args.epoch_size, n_train)
    steps_per_epoch = max(1, epoch_size // args.batch)
    total_steps = steps_per_epoch * args.epochs

    model = CNX4Net().to(device)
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
        print(f"Resumed CNX4 from {args.resume} (best_val={best_val:.6f})", flush=True)

    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"CNX4 Deep VNNI | device={dev_name} | total={n_total:,} | "
          f"{epoch_size:,}/epoch x {args.epochs} epochs | batch={args.batch}", flush=True)

    for epoch in range(start_epoch, args.epochs + 1):
        print(f"\nÉpoca {epoch}/{args.epochs}", flush=True)
        tr_loss, seen, dt = run_pass(
            model, mmap_u8, 0, n_train, args, device, rng, decoder,
            optimizer=optimizer, scheduler=scheduler, limit=epoch_size, extra_u8=extra_u8,
        )
        va_loss, _, _ = run_pass(
            model, mmap_u8, n_train, n_total, args, device, np.random.default_rng(0), decoder,
            limit=n_val,
        )
        print(f"  treino={tr_loss:.6f} | valid={va_loss:.6f} | {seen/dt/1e3:.0f}k pos/s ({dt:.1f}s)", flush=True)
        args.ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                 scheduler=scheduler.state_dict(), epoch=epoch, val_mse=va_loss),
            args.ckpt,
        )
        if va_loss < best_val:
            best_val = va_loss
            export_cnx4(model, args.out)
            print(f"  -> exportado melhor CNX4 para {args.out} (val_mse={best_val:.6f})", flush=True)


if __name__ == "__main__":
    main()
