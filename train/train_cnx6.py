"""Train Conexo 6.0 (CNX6) — Mixed Lichess + Self-Play WDL NNUE (AVX-512 VNNI / NNZ compatible).

Implementa o Bloco 3 do plano competitivo:
  1. Mistura configurável entre `Rizoma/data/lichess_full.bin` (sem resultado, result=255)
     e dados próprios gerados por `./conexo --cnx5 datagen` (com rótulo WDL STM POV: 0/1/2).
  2. Calibração automática do fator K ótimo que melhor prevê WDL a partir do escore da busca.
  3. Alvo misto WDL: target = λ * sigmoid(score / K) + (1 - λ) * wdl para posições com resultado,
     e sigmoid(score / 400) para posições sem resultado (Lichess).
  4. Mantém ênfase em finais (buckets 0..2), MultiPV Pairwise Ranking e exportação bit-exata
     compatível com o kernel C++ CNX4/V4 AVX-512 VNNI + NNZ Sparse L2 (H1=768 ou 1024).
"""
import argparse
import ctypes
import math
from pathlib import Path
import queue
import sys
import threading
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_cnx5 as c5

ROOT = c5.ROOT


class Cnx6WdlDecoder:
    def __init__(self, lib_path=ROOT / "build/libcnx2_fe.so", threads=4):
        self.lib = ctypes.CDLL(str(lib_path))
        self.lib.cnx2_fe_init.argtypes = []
        self.lib.cnx6_decode_wdl_batch.argtypes = [
            ctypes.c_void_p, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int,
        ]
        self.lib.cnx6_decode_wdl_batch.restype = ctypes.c_int
        self.lib.cnx2_fe_init()
        self.threads = threads

    def decode(self, raw_bytes_2d):
        n = raw_bytes_2d.shape[0]
        pu = np.empty((n, 32), dtype=np.int32)
        pt = np.empty((n, 32), dtype=np.int32)
        bk = np.empty(n, dtype=np.int32)
        sc = np.empty(n, dtype=np.float32)
        res = np.empty(n, dtype=np.uint8)
        nv = self.lib.cnx6_decode_wdl_batch(
            raw_bytes_2d.ctypes.data, n,
            pu.ctypes.data, pt.ctypes.data,
            bk.ctypes.data, sc.ctypes.data,
            res.ctypes.data, self.threads,
        )
        pu_f, pu_o = c5.pack_2d(pu[:nv], c5.POS_INPUTS)
        pt_f, pt_o = c5.pack_2d(pt[:nv], c5.POS_INPUTS)
        return pu_f, pu_o, pt_f, pt_o, bk[:nv], sc[:nv], res[:nv]


def calibrate_optimal_k(sp_mmap_u8, max_samples=500_000, seed=61) -> float:
    """Encontra o K (escala da sigmoide em cp) que minimiza MSE(sigmoid(score/K), wdl) nos dados próprios."""
    n = sp_mmap_u8.shape[0]
    if n < 1000:
        return float(c5.SCALE)
    rng = np.random.default_rng(seed)
    take = min(n, max_samples)
    idx = rng.choice(n, size=take, replace=False) if take < n else np.arange(n)
    sample = np.asarray(sp_mmap_u8[idx])
    scores = sample[:, 24:26].view("<i2").reshape(-1).astype(np.float64)
    results = sample[:, 27].astype(np.int32)
    mask = (results <= 2) & (np.abs(scores) <= 3000)
    if mask.sum() < 500:
        return float(c5.SCALE)
    s = scores[mask]
    w = results[mask].astype(np.float64) * 0.5  # 0.0, 0.5, 1.0

    def loss_k(k):
        z = np.clip(s / k, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-z))
        return float(np.mean((p - w) ** 2))

    # Busca fina em [150, 700] seguida de refinamento por seção áurea
    grid = np.linspace(180.0, 620.0, 45)
    best_k = float(grid[int(np.argmin([loss_k(k) for k in grid]))])
    lo, hi = max(120.0, best_k - 25.0), min(750.0, best_k + 25.0)
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    for _ in range(28):
        m1 = hi - phi * (hi - lo)
        m2 = lo + phi * (hi - lo)
        if loss_k(m1) < loss_k(m2):
            hi = m2
        else:
            lo = m1
    k_opt = 0.5 * (lo + hi)
    print(f"[Calibração K] n={mask.sum():,} pos WDL | K ótimo = {k_opt:.1f} cp "
          f"(MSE@K={loss_k(k_opt):.5f} vs MSE@400={loss_k(400.0):.5f})", flush=True)
    return float(k_opt)


def iter_blended_prefetched(lich_u8, lich_end, sp_u8, sp_end, batch_size, sp_ratio,
                            steps, rng, decoder):
    """Produz lotes misturados de Lichess (1 - sp_ratio) + Self-Play WDL (sp_ratio)."""
    sp_bs = int(round(batch_size * sp_ratio)) if (sp_u8 is not None and sp_end >= 64) else 0
    lich_bs = batch_size - sp_bs
    q = queue.Queue(maxsize=4)
    stop_ev = threading.Event()

    def producer():
        try:
            for _ in range(steps):
                if stop_ev.is_set():
                    break
                parts = []
                if lich_bs > 0 and lich_end >= lich_bs:
                    lo = int(rng.integers(0, lich_end - lich_bs + 1))
                    parts.append(np.asarray(lich_u8[lo:lo + lich_bs]))
                if sp_bs > 0 and sp_end > 0:
                    if sp_end >= sp_bs * 4:
                        # Amostragem em mini-blocos de 64 para quebrar correlação entre lances da mesma partida
                        n_chunks = (sp_bs + 63) // 64
                        starts = rng.integers(0, sp_end - 64 + 1, size=n_chunks)
                        sp_arr = np.concatenate([np.asarray(sp_u8[s:s + 64]) for s in starts], axis=0)[:sp_bs]
                    else:
                        idx = rng.integers(0, sp_end, size=sp_bs)
                        sp_arr = np.asarray(sp_u8[idx])
                    parts.append(sp_arr)
                raw = np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]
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


@torch.no_grad()
def eval_split(model, mmap_u8, start, end, batch_size, device, decoder, k_wdl, wdl_lambda):
    model.eval()
    loss_sum = eg_sum = 0.0
    cnt = eg_cnt = 0
    for lo in range(start, end, batch_size):
        raw = np.asarray(mmap_u8[lo:min(end, lo + batch_size)])
        if len(raw) == 0:
            continue
        pu_f, pu_o, pt_f, pt_o, bk, sc, res = decoder.decode(raw)
        if len(sc) == 0:
            continue
        pu_ft = torch.from_numpy(pu_f).to(device)
        pu_ot = torch.from_numpy(pu_o).to(device)
        pt_ft = torch.from_numpy(pt_f).to(device)
        pt_ot = torch.from_numpy(pt_o).to(device)
        bk_t = torch.from_numpy(bk).long().to(device)
        sc_t = torch.from_numpy(sc).to(device)
        res_t = torch.from_numpy(res).to(device)

        has_wdl = res_t <= 2
        wdl_val = torch.clamp(res_t.float() * 0.5, 0.0, 1.0)
        tgt_lich = torch.sigmoid(sc_t / c5.SCALE)
        tgt_sp = wdl_lambda * torch.sigmoid(sc_t / k_wdl) + (1.0 - wdl_lambda) * wdl_val
        tgt = torch.where(has_wdl, tgt_sp, tgt_lich)

        pred = model(pu_ft, pu_ot, pt_ft, pt_ot, bk_t)
        sq = (torch.sigmoid(pred) - tgt) ** 2
        loss_sum += float(sq.sum().item())
        cnt += len(sc)
        eg_m = bk_t <= 2
        if eg_m.any():
            eg_sum += float(sq[eg_m].sum().item())
            eg_cnt += int(eg_m.sum().item())
    return loss_sum / max(1, cnt), eg_sum / max(1, eg_cnt)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lichess", type=Path, default=ROOT.parent / "Rizoma/data/lichess_full.bin")
    ap.add_argument("--selfplay", type=Path, default=ROOT / "experiments/selfplay_cnx5.bin")
    ap.add_argument("--selfplay-ratio", type=float, default=0.50, help="Fração de dados próprios por lote (0..1)")
    ap.add_argument("--wdl-lambda", type=float, default=0.75, help="Peso do score vs resultado WDL (1.0=só score, 0.0=só WDL)")
    ap.add_argument("--k-scale", type=float, default=400.0, help="Escala K em cp (400 = alinhado ao SCALE=400 do motor; 0 = usa K ótimo calibrado)")
    ap.add_argument("--h1", type=int, default=768)
    ap.add_argument("--nexo-dir", type=Path, default=ROOT.parent / "nexo/lab/datasets/lichess_20000_v1")
    ap.add_argument("--lichess-zst", type=Path, default=ROOT.parent / "Rizoma/data/lichess_db_eval.jsonl.zst")
    ap.add_argument("--pair-cache", type=Path, default=ROOT / "experiments/cnx5_mpv_pairs.npz")
    ap.add_argument("--pair-weight", type=float, default=0.10)
    ap.add_argument("--pair-every", type=int, default=4)
    ap.add_argument("--pair-batch", type=int, default=512)
    ap.add_argument("--endgame-boost", type=float, default=1.0)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--reset-schedule", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "models/conexo6.nnue")
    ap.add_argument("--ckpt", type=Path, default=ROOT / "experiments/cnx6_latest.pt")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--epoch-size", type=int, default=16_000_000)
    ap.add_argument("--val-size", type=int, default=262_144)
    ap.add_argument("--batch", type=int, default=6144)
    ap.add_argument("--lr", type=float, default=5.0e-4)
    ap.add_argument("--seed", type=int, default=61)
    ap.add_argument("--decode-threads", type=int, default=4)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    decoder = Cnx6WdlDecoder(threads=args.decode_threads)

    # 1. Lichess memmap
    lich_u8 = None
    lich_train = lich_val = lich_total = 0
    if args.lichess.exists() and args.selfplay_ratio < 1.0:
        lich_total = args.lichess.stat().st_size // 32
        lich_u8 = np.memmap(args.lichess, dtype=np.uint8, mode="r", shape=(lich_total, 32))
        lich_val = min(args.val_size, max(args.batch, lich_total // 100))
        lich_train = lich_total - lich_val

    # 2. Self-play WDL memmap
    sp_u8 = None
    sp_train = sp_val = sp_total = 0
    if args.selfplay.exists() and args.selfplay.stat().st_size >= 32 * 200 and args.selfplay_ratio > 0.0:
        sp_total = args.selfplay.stat().st_size // 32
        sp_u8 = np.memmap(args.selfplay, dtype=np.uint8, mode="r", shape=(sp_total, 32))
        sp_val = min(65_536, max(128, sp_total // 20))
        sp_train = sp_total - sp_val
    else:
        print(f"AVISO: arquivo de autojogo ausente ou pequeno ({args.selfplay}); usando apenas Lichess.", flush=True)
        args.selfplay_ratio = 0.0

    k_opt = calibrate_optimal_k(sp_u8, seed=args.seed) if sp_u8 is not None else float(c5.SCALE)
    k_wdl = float(args.k_scale) if args.k_scale > 0 else k_opt
    if args.k_scale <= 0 and args.selfplay_ratio < 1.0 and abs(k_wdl - c5.SCALE) > 100.0:
        print(f"  [Aviso escala] Misturando com Lichess (SCALE={c5.SCALE}): considere --k-scale 400 para preservar margens da busca.", flush=True)

    pairs_d = None
    if args.pair_weight > 0 and args.pair_cache.exists():
        pairs_d = dict(np.load(args.pair_cache))
    elif args.pair_weight > 0 and args.lichess_zst.exists():
        pairs_d = c5.build_or_load_mpv_pairs(args.pair_cache, args.nexo_dir, args.lichess_zst, max_train_pairs=50000)

    steps_per_epoch = max(1, args.epoch_size // args.batch)
    total_steps = steps_per_epoch * args.epochs

    model = c5.CNX5Net(h1=args.h1).to(device)
    try:
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, fused=(device.type == "cuda"))
    except Exception:
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda s: 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * min(s, total_steps) / total_steps)),
    )

    start_epoch = 1
    best_score = float("inf")
    if args.resume and args.resume.exists():
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        if not args.reset_schedule and "optimizer" in ck and "scheduler" in ck:
            optimizer.load_state_dict(ck["optimizer"])
            scheduler.load_state_dict(ck["scheduler"])
            start_epoch = ck.get("epoch", 0) + 1
            best_score = ck.get("val_blend", float("inf"))
        print(f"Resumed CNX6 (H1={args.h1}) from {args.resume} (reset_schedule={args.reset_schedule})", flush=True)

    bk_weights = torch.tensor(
        c5.ENDGAME_BUCKET_WEIGHTS if args.endgame_boost > 0 else [1.0] * c5.BUCKETS,
        device=device, dtype=torch.float32,
    )
    n_pairs = len(pairs_d["tr_bk_a"]) if (pairs_d is not None and args.pair_weight > 0) else 0
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"CNX6 Mixed WDL (H1={args.h1}) | device={dev_name} | lichess={lich_total:,} | selfplay={sp_total:,} "
          f"| sp_ratio={args.selfplay_ratio:.2f} | lambda={args.wdl_lambda:.2f} | K={k_wdl:.1f} | "
          f"{args.epoch_size:,}/ep x {args.epochs}", flush=True)

    for epoch in range(start_epoch, args.epochs + 1):
        model.train(True)
        t0 = time.time()
        loss_sum = eg_sum = 0.0
        cnt = eg_cnt = step = 0

        for pu_f, pu_o, pt_f, pt_o, bk, sc, res in iter_blended_prefetched(
            lich_u8, lich_train, sp_u8, sp_train, args.batch, args.selfplay_ratio,
            steps_per_epoch, rng, decoder,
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
            res_t = torch.from_numpy(res).to(device, non_blocking=True)

            has_wdl = res_t <= 2
            wdl_val = torch.clamp(res_t.float() * 0.5, 0.0, 1.0)
            tgt_lich = torch.sigmoid(sc_t / c5.SCALE)
            tgt_sp = args.wdl_lambda * torch.sigmoid(sc_t / k_wdl) + (1.0 - args.wdl_lambda) * wdl_val
            tgt = torch.where(has_wdl, tgt_sp, tgt_lich)

            pred = model(pu_ft, pu_ot, pt_ft, pt_ot, bk_t)
            sq_err = (torch.sigmoid(pred) - tgt) ** 2
            w = bk_weights[bk_t]
            loss = (sq_err * w).sum() / w.sum()

            if n_pairs >= args.pair_batch and (step % args.pair_every == 0):
                pidx = rng.integers(0, n_pairs, size=args.pair_batch)
                pa, pb = c5.eval_pair_batch(
                    model,
                    pairs_d["tr_pu_a"][pidx], pairs_d["tr_pt_a"][pidx], pairs_d["tr_bk_a"][pidx],
                    pairs_d["tr_pu_b"][pidx], pairs_d["tr_pt_b"][pidx], pairs_d["tr_bk_b"][pidx],
                    device,
                )
                sa = torch.from_numpy(pairs_d["tr_sa"][pidx]).to(device)
                sb = torch.from_numpy(pairs_d["tr_sb"][pidx]).to(device)
                d_cp = sa - sb
                rank_bce = F.binary_cross_entropy_with_logits(2.0 * (pb - pa), torch.sigmoid(d_cp / 120.0))
                wdl_diff_pred = torch.sigmoid(-pa) - torch.sigmoid(-pb)
                wdl_diff_tgt = torch.sigmoid(sa / c5.SCALE) - torch.sigmoid(sb / c5.SCALE)
                diff_mse = F.mse_loss(wdl_diff_pred, wdl_diff_tgt)
                loss = loss + args.pair_weight * (0.04 * rank_bce + 0.5 * diff_mse)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            model.clip_weights()

            bs = len(sc)
            loss_sum += float(sq_err.sum().item())
            cnt += bs
            eg_m = bk_t <= 2
            if eg_m.any():
                eg_sum += float(sq_err[eg_m].sum().item())
                eg_cnt += int(eg_m.sum().item())

            if step % 200 == 0:
                rate = cnt / max(1e-6, time.time() - t0)
                print(f"    {cnt/1e6:6.2f}M pos  mse={loss_sum/cnt:.6f}  eg={eg_sum/max(1,eg_cnt):.6f}  "
                      f"({rate/1e3:.0f}k pos/s, lr={scheduler.get_last_lr()[0]:.2e})", flush=True)

        dt = time.time() - t0
        va_l, va_leg = eval_split(model, lich_u8, lich_train, lich_total, args.batch, device, decoder, k_wdl, args.wdl_lambda) if lich_u8 is not None else (0.0, 0.0)
        va_s, va_seg = eval_split(model, sp_u8, sp_train, sp_total, args.batch, device, decoder, k_wdl, args.wdl_lambda) if sp_u8 is not None else (0.0, 0.0)
        pacc = c5.evaluate_mpv_pairs(model, pairs_d, device) if pairs_d is not None else 0.0
        va_blend = (1.0 - args.selfplay_ratio) * va_l + args.selfplay_ratio * va_s if (lich_u8 is not None and sp_u8 is not None) else (va_s or va_l)

        mark = ""
        if va_blend < best_score:
            best_score = va_blend
            c5.export_cnx4_compat(model, args.out)
            mark = " *BEST*"
        args.ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "val_lichess": va_l,
            "val_selfplay": va_s,
            "val_blend": va_blend,
            "k_wdl": k_wdl,
            "wdl_lambda": args.wdl_lambda,
        }, args.ckpt)
        print(
            f"Época {epoch:2d}/{args.epochs} ({dt:.1f}s) | tr={loss_sum/max(1,cnt):.6f} | "
            f"val_lich={va_l:.6f} (eg={va_leg:.6f}) | val_sp={va_s:.6f} (eg={va_seg:.6f}) | "
            f"pair={100*pacc:.2f}% | blend={va_blend:.6f}{mark}",
            flush=True,
        )

    print(f"\nCNX6 concluído! Melhor val_blend={best_score:.6f} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
