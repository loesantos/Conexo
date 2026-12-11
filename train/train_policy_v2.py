"""Train Conexo Policy v2 (CONEXO2): DeepSets Legal-Move Set-Aware MLP (128 -> 128 + SetPool -> 64 -> 1) in PyTorch CUDA.

Combines:
  - All 16,000 Stockfish MultiPV positions from nexo/lab/datasets/lichess_20000_v1/train.jsonl
  - Up to 160,000 extra leak-free positions sampled from Rizoma/data/lichess_full.bin
    (strictly excluding any board+stm present in validation.jsonl or test.jsonl!)
Evaluates strictly on the exact 2,000 positions of validation.jsonl (top-1, top-3, CE, MultiPV pair acc).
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

ROOT = Path(__file__).resolve().parents[1]
INPUTS = 128
H1 = 128
H2 = 64

PIECE_CHARS = "PNBRQKpnbrqk"
FILES = "abcdefgh"


def board_stm_key(fen: str) -> str:
    parts = fen.split()
    return f"{parts[0]} {parts[1]}"


def unpack_record_to_fen_move(raw_32: bytes):
    occ, pieces_b, score, stm, result, depth, move16, _res = struct.unpack("<Q16shBBBH B", raw_32)
    if stm > 1:
        return None
    board = [-1] * 64
    slot = 0
    tmp = occ
    wk = bk = -1
    while tmp:
        lsb = tmp & -tmp
        sq = lsb.bit_length() - 1
        tmp ^= lsb
        b = pieces_b[slot >> 1]
        code = (b >> 4) if (slot & 1) else (b & 15)
        slot += 1
        if code >= 12:
            return None
        board[sq] = code
        if code == 5:
            wk = sq
        elif code == 11:
            bk = sq
    if wk < 0 or bk < 0:
        return None

    rows = []
    for r in range(7, -1, -1):
        empty = 0
        s = []
        base = r * 8
        for f in range(8):
            p = board[base + f]
            if p < 0:
                empty += 1
            else:
                if empty:
                    s.append(str(empty))
                    empty = 0
                s.append(PIECE_CHARS[p])
        if empty:
            s.append(str(empty))
        rows.append("".join(s))

    castle = []
    if wk == 4 and board[7] == 3:
        castle.append("K")
    if wk == 4 and board[0] == 3:
        castle.append("Q")
    if bk == 60 and board[63] == 9:
        castle.append("k")
    if bk == 60 and board[56] == 9:
        castle.append("q")
    cstr = "".join(castle) if castle else "-"
    fen = f"{'/'.join(rows)} {'w' if stm == 0 else 'b'} {cstr} - 0 1"

    from_sq = move16 & 63
    to_sq = (move16 >> 6) & 63
    if from_sq == to_sq:
        return None
    uci4 = f"{FILES[from_sq & 7]}{1 + (from_sq >> 3)}{FILES[to_sq & 7]}{1 + (to_sq >> 3)}"
    return fen, uci4, depth


def run_extract_shard(exe: Path, eval_path: Path, fens: list[str]):
    cmd = [str(exe), "--eval", str(eval_path), "extract_v2"]
    payload = ("\n".join(fens) + "\n").encode("ascii")
    proc = subprocess.run(cmd, input=payload, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    buf = memoryview(proc.stdout)
    pos = 0
    results = []
    for _ in range(len(fens)):
        n, dim = struct.unpack_from("=ii", buf, pos)
        pos += 8
        assert dim == INPUTS, f"expected dim={INPUTS}, got {dim}"
        raw_moves = bytes(buf[pos:pos + n * 6])
        pos += n * 6
        moves = [raw_moves[i * 6:(i + 1) * 6].split(b"\x00", 1)[0].decode("ascii") for i in range(n)]
        nbytes = n * dim * 4
        feat = np.frombuffer(buf[pos:pos + nbytes], dtype=np.float32).reshape(n, dim).astype(np.float16)
        pos += nbytes
        results.append((moves, feat))
    assert pos == len(buf), f"trailing bytes: {len(buf) - pos}"
    return results


def extract_parallel(exe: Path, eval_path: Path, fens: list[str], workers: int = 4):
    if not fens:
        return []
    workers = max(1, min(workers, len(fens)))
    chunk = (len(fens) + workers - 1) // workers
    shards = [fens[i:i + chunk] for i in range(0, len(fens), chunk)]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(run_extract_shard, exe, eval_path, s) for s in shards]
        out = []
        for f in futs:
            out.extend(f.result())
    return out


def build_nexo_split(jsonl_path: Path, exe: Path, eval_path: Path, workers: int = 4):
    records = []
    fens = []
    with jsonl_path.open() as f:
        for line in f:
            rec = json.loads(line)
            records.append(rec)
            fens.append(rec["fen"])
    extracted = extract_parallel(exe, eval_path, fens, workers=workers)

    sizes, labels, rows = [], [], []
    mpv_offsets = [0]
    mpv_local_idx = []
    mpv_scores_cp = []
    mpv_eligible = []

    for rec, (moves, feat) in zip(records, extracted):
        m2i = {m: i for i, m in enumerate(moves)}
        best = rec["bestmove"]
        assert best in m2i, f"bestmove {best} not legal"
        sizes.append(len(moves))
        labels.append(m2i[best])
        rows.append(feat)

        t_scores = rec.get("teacher", {}).get("scores", [])
        has_mate = any(e.get("kind") == "mate" for e in t_scores)
        seen = {}
        for e in t_scores:
            if e.get("kind") != "cp":
                continue
            mv = e.get("move")
            if mv in m2i and mv not in seen:
                seen[mv] = float(e["cp"])
        elig = (not has_mate) and (len(seen) >= 2)
        mpv_eligible.append(elig)
        if elig:
            for mv, cp in sorted(seen.items(), key=lambda kv: m2i[kv[0]]):
                mpv_local_idx.append(m2i[mv])
                mpv_scores_cp.append(cp)
        mpv_offsets.append(len(mpv_local_idx))

    return dict(
        features=np.concatenate(rows, axis=0),
        offsets=np.r_[0, np.cumsum(sizes)].astype(np.int64),
        labels=np.array(labels, dtype=np.int64),
        mpv_offsets=np.array(mpv_offsets, dtype=np.int64),
        mpv_local_idx=np.array(mpv_local_idx, dtype=np.int64),
        mpv_scores_cp=np.array(mpv_scores_cp, dtype=np.float32),
        mpv_eligible=np.array(mpv_eligible, dtype=bool),
    )


def sample_extra_lichess_zst(zst_path: Path, n_extra: int, forbidden_keys: set[str],
                             exe: Path, eval_path: Path, workers: int = 4, skip_lines: int = 300000):
    if n_extra <= 0 or not zst_path.exists():
        return None
    t0 = time.time()
    proc = subprocess.Popen(["zstdcat", str(zst_path)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1 << 20)
    fens = []
    bests = []
    mpv_raw = []  # list of dict[move -> cp_stm] or None
    seen_keys = set(forbidden_keys)
    line_no = 0
    want = int(n_extra * 1.03)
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
                continue  # skip Chess960 / Shredder-FEN castling
            k = f"{parts[0]} {parts[1]}"
            if k in seen_keys:
                continue
            evals = obj.get("evals")
            if not evals:
                continue
            # Prefer deepest MultiPV entry (depth >= 18), else deepest single-PV entry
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
            has_mate = any("mate" in pv for pv in pvs)
            cp_map = {}
            if not has_mate and len(pvs) >= 2:
                for pv in pvs:
                    if "cp" in pv and pv.get("line"):
                        mv = pv["line"].split()[0]
                        if mv not in cp_map:
                            cp_map[mv] = float(pv["cp"]) * sign
            fen = raw_fen if len(parts) >= 6 else f"{raw_fen} 0 1"
            seen_keys.add(k)
            fens.append(fen)
            bests.append(best_mv)
            mpv_raw.append(cp_map if len(cp_map) >= 2 else None)
            if len(fens) >= want:
                break
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except Exception:
            proc.kill()

    n_mpv = sum(1 for m in mpv_raw if m is not None)
    print(f"[Lichess Cloud SF] Lidas {len(fens):,} posições Stockfish depth>=15 ({n_mpv:,} MultiPV, skip={skip_lines:,}) em {time.time() - t0:.1f}s. Extraindo features v2...", flush=True)
    extracted = []
    for start in range(0, len(fens), 20000):
        part = extract_parallel(exe, eval_path, fens[start:start + 20000], workers=workers)
        extracted.extend(part)
        print(f"  extraídas {len(extracted):,}/{len(fens):,} ({time.time() - t0:.1f}s)", flush=True)

    sizes, labels, rows = [], [], []
    mpv_offsets = [0]
    mpv_local_idx = []
    mpv_scores_cp = []
    mpv_eligible = []
    kept = 0
    for best_mv, cp_map, (moves, feat) in zip(bests, mpv_raw, extracted):
        if len(moves) < 2:
            continue
        m2i = {m: i for i, m in enumerate(moves)}
        if best_mv not in m2i:
            continue
        sizes.append(len(moves))
        labels.append(m2i[best_mv])
        rows.append(feat)
        if cp_map is not None:
            valid = {mv: cp for mv, cp in cp_map.items() if mv in m2i}
            if len(valid) >= 2:
                mpv_eligible.append(True)
                for mv, cp in sorted(valid.items(), key=lambda kv: m2i[kv[0]]):
                    mpv_local_idx.append(m2i[mv])
                    mpv_scores_cp.append(cp)
            else:
                mpv_eligible.append(False)
        else:
            mpv_eligible.append(False)
        mpv_offsets.append(len(mpv_local_idx))
        kept += 1
        if kept >= n_extra:
            break

    print(f"[Lichess Cloud SF] Mantidas {kept:,} posições válidas ({sum(mpv_eligible):,} MultiPV) em {time.time() - t0:.1f}s.", flush=True)
    return dict(
        features=np.concatenate(rows, axis=0),
        offsets=np.r_[0, np.cumsum(sizes)].astype(np.int64),
        labels=np.array(labels, dtype=np.int64),
        mpv_offsets=np.array(mpv_offsets, dtype=np.int64),
        mpv_local_idx=np.array(mpv_local_idx, dtype=np.int64),
        mpv_scores_cp=np.array(mpv_scores_cp, dtype=np.float32),
        mpv_eligible=np.array(mpv_eligible, dtype=bool),
    )


def concat_datasets(d1, d2):
    if d2 is None:
        return d1
    n1_moves = len(d1["features"])
    n1_mpv = len(d1["mpv_local_idx"])
    return dict(
        features=np.concatenate([d1["features"], d2["features"]], axis=0),
        offsets=np.concatenate([d1["offsets"], d2["offsets"][1:] + n1_moves]),
        labels=np.concatenate([d1["labels"], d2["labels"]]),
        mpv_offsets=np.concatenate([d1["mpv_offsets"], d2["mpv_offsets"][1:] + n1_mpv]),
        mpv_local_idx=np.concatenate([d1["mpv_local_idx"], d2["mpv_local_idx"]]),
        mpv_scores_cp=np.concatenate([d1["mpv_scores_cp"], d2["mpv_scores_cp"]]),
        mpv_eligible=np.concatenate([d1["mpv_eligible"], d2["mpv_eligible"]]),
    )


class PolicyV2Net(nn.Module):
    def __init__(self, inputs=INPUTS, h1=H1, h2=H2, dropout=0.05):
        super().__init__()
        self.inputs = inputs
        self.h1 = h1
        self.h2 = h2
        self.w1 = nn.Parameter(torch.empty(inputs, h1))
        self.b1 = nn.Parameter(torch.zeros(h1))
        self.w2_self = nn.Parameter(torch.empty(h1, h2))
        self.w2_max = nn.Parameter(torch.empty(h1, h2))
        self.w2_mean = nn.Parameter(torch.empty(h1, h2))
        self.b2 = nn.Parameter(torch.zeros(h2))
        self.w3 = nn.Parameter(torch.empty(h2))
        self.drop = nn.Dropout(dropout)

        nn.init.kaiming_uniform_(self.w1, a=0.0, nonlinearity="relu")
        nn.init.kaiming_uniform_(self.w2_self, a=0.0, nonlinearity="relu")
        nn.init.normal_(self.w2_max, 0.0, 0.5 / math.sqrt(h1))
        nn.init.normal_(self.w2_mean, 0.0, 0.5 / math.sqrt(h1))
        nn.init.normal_(self.w3, 0.0, 1.0 / math.sqrt(h2))

    def forward(self, x, pos_id, counts):
        # x: (N, 128), pos_id: (N,) int64 in 0..B-1, counts: (B, 1)
        B = counts.shape[0]
        h1 = torch.relu(x @ self.w1 + self.b1)
        if self.training and self.drop.p > 0:
            h1 = self.drop(h1)

        p_max = torch.zeros((B, self.h1), device=x.device, dtype=h1.dtype)
        p_max.scatter_reduce_(0, pos_id.unsqueeze(1).expand(-1, self.h1), h1, reduce="amax", include_self=False)
        p_sum = torch.zeros((B, self.h1), device=x.device, dtype=h1.dtype)
        p_sum.index_add_(0, pos_id, h1)
        p_mean = p_sum / counts

        ctx = p_max @ self.w2_max + p_mean @ self.w2_mean + self.b2
        h2 = torch.relu(h1 @ self.w2_self + ctx[pos_id])
        if self.training and self.drop.p > 0:
            h2 = self.drop(h2)
        return h2 @ self.w3


def legal_log_softmax(logits, pos_id, B):
    max_l = torch.full((B,), -1e9, device=logits.device, dtype=logits.dtype)
    max_l.scatter_reduce_(0, pos_id, logits, reduce="amax", include_self=False)
    shifted = logits - max_l[pos_id]
    exp_l = torch.exp(shifted)
    sum_exp = torch.zeros(B, device=logits.device, dtype=logits.dtype)
    sum_exp.index_add_(0, pos_id, exp_l)
    return shifted - torch.log(sum_exp[pos_id].clamp_min(1e-30))


def iter_batches(data, order, batch_size):
    feats = data["features"]
    offsets = data["offsets"]
    labels = data["labels"]
    for start in range(0, len(order), batch_size):
        ids = order[start:start + batch_size]
        sizes = offsets[ids + 1] - offsets[ids]
        ends = np.cumsum(sizes)
        begins = ends - sizes
        source = np.arange(ends[-1]) + np.repeat(offsets[ids] - begins, sizes)
        pos_id = np.repeat(np.arange(len(ids), dtype=np.int64), sizes)
        yield ids, feats[source], pos_id, begins, sizes, begins + labels[ids]


@torch.no_grad()
def evaluate_val(model: PolicyV2Net, data, device, batch_size=256):
    model.eval()
    n = len(data["labels"])
    hits = top3 = 0
    ce_sum = 0.0
    pair_ok = pair_tot = 0
    cp_loss_sum = 0.0
    mpv_cov = 0
    mpv_off = data["mpv_offsets"]
    mpv_loc = data["mpv_local_idx"]
    mpv_cp = data["mpv_scores_cp"]
    mpv_elig = data["mpv_eligible"]

    for ids, x_np, pos_id_np, begins, sizes, targets in iter_batches(data, np.arange(n), batch_size):
        x = torch.from_numpy(x_np.astype(np.float32, copy=False)).to(device)
        pos_id = torch.from_numpy(pos_id_np).to(device)
        counts = torch.from_numpy(sizes.astype(np.float32)).unsqueeze(1).to(device)
        logits = model(x, pos_id, counts)
        lp = legal_log_softmax(logits, pos_id, len(ids))
        ce_sum += float(-lp[torch.from_numpy(targets).to(device)].sum().item())

        logits_cpu = logits.cpu().numpy()
        for local_i, (b, sz, tgt) in enumerate(zip(begins, sizes, targets)):
            seg = logits_cpu[b:b + sz]
            rank = int((seg > logits_cpu[tgt]).sum())
            hits += rank == 0
            top3 += rank < 3
            pid = int(ids[local_i])
            if mpv_elig[pid]:
                s0, s1 = int(mpv_off[pid]), int(mpv_off[pid + 1])
                locs = mpv_loc[s0:s1]
                cps = mpv_cp[s0:s1]
                pred_loc = int(np.argmax(seg))
                for i in range(len(locs)):
                    for j in range(len(locs)):
                        if cps[i] > cps[j]:
                            pair_tot += 1
                            if seg[locs[i]] > seg[locs[j]]:
                                pair_ok += 1
                m = np.where(locs == pred_loc)[0]
                if len(m) > 0:
                    mpv_cov += 1
                    cp_loss_sum += float(cps.max() - cps[m[0]])

    return dict(
        top1=hits / n,
        top3=top3 / n,
        ce=ce_sum / n,
        pair_acc=(pair_ok / pair_tot) if pair_tot else 0.0,
        cp_loss=(cp_loss_sum / mpv_cov) if mpv_cov else 0.0,
    )


def save_conexo2(model: PolicyV2Net, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with torch.no_grad():
        tensors = [
            model.w1.clamp(-99.0, 99.0).cpu().numpy(),
            model.b1.clamp(-99.0, 99.0).cpu().numpy(),
            model.w2_self.clamp(-99.0, 99.0).cpu().numpy(),
            model.w2_max.clamp(-99.0, 99.0).cpu().numpy(),
            model.w2_mean.clamp(-99.0, 99.0).cpu().numpy(),
            model.b2.clamp(-99.0, 99.0).cpu().numpy(),
            model.w3.clamp(-99.0, 99.0).cpu().numpy(),
        ]
    with tmp.open("w") as f:
        f.write(f"CONEXO2 {model.inputs} {model.h1} {model.h2}\n")
        for t in tensors:
            if t.ndim == 2:
                for row in t:
                    f.write(" ".join(f"{float(v):.6f}" for v in row) + "\n")
            else:
                f.write(" ".join(f"{float(v):.6f}" for v in t) + "\n")
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nexo-dir", type=Path, default=ROOT.parent / "nexo/lab/datasets/lichess_20000_v1")
    ap.add_argument("--lichess-zst", type=Path, default=ROOT.parent / "Rizoma/data/lichess_db_eval.jsonl.zst")
    ap.add_argument("--eval-net", type=Path, default=ROOT / "models/conexo3.nnue")
    ap.add_argument("--extra", type=int, default=160000)
    ap.add_argument("--skip-lines", type=int, default=300000)
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2.0e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--mpv-lam", type=float, default=0.35)
    ap.add_argument("--mpv-temp", type=float, default=50.0)
    ap.add_argument("--nexo-weight", type=float, default=1.0, help="Relative weight of Nexo train positions")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=ROOT / "models/policy_v2.txt")
    args = ap.parse_args()

    exe = ROOT / "conexo"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | EvalNet: {args.eval_net.name} | Extra: {args.extra:,} | Epochs: {args.epochs}")

    # Collect forbidden keys from validation.jsonl, test.jsonl, AND train.jsonl (100% leak-free + zero dupes!)
    forbidden = set()
    for name in ("validation.jsonl", "test.jsonl", "train.jsonl"):
        p = args.nexo_dir / name
        with p.open() as f:
            for line in f:
                forbidden.add(board_stm_key(json.loads(line)["fen"]))
    print(f"Chaves excluídas da amostragem extra (train+val+test): {len(forbidden):,}")

    t0 = time.time()
    print("[1/3] Extraindo features v2 do conjunto Nexo (16k train + 2k val)...")
    nexo_train = build_nexo_split(args.nexo_dir / "train.jsonl", exe, args.eval_net, workers=args.workers)
    nexo_val = build_nexo_split(args.nexo_dir / "validation.jsonl", exe, args.eval_net, workers=args.workers)
    print(f"  Nexo pronto em {time.time() - t0:.1f}s (train={len(nexo_train['labels']):,}, val={len(nexo_val['labels']):,})")

    print(f"[2/3] Amostrando e extraindo {args.extra:,} posições Stockfish MultiPV leak-free de {args.lichess_zst.name}...")
    extra_data = sample_extra_lichess_zst(args.lichess_zst, args.extra, forbidden, exe, args.eval_net,
                                          workers=args.workers, skip_lines=args.skip_lines)
    n_nexo = len(nexo_train["labels"])
    train_data = concat_datasets(nexo_train, extra_data)
    n_train = len(train_data["labels"])
    print(f"  Total de treino: {n_train:,} posições ({len(train_data['features']):,} lances legais)")

    torch.manual_seed(42)
    model = PolicyV2Net(INPUTS, H1, H2, dropout=0.05).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.03)

    mpv_off = train_data["mpv_offsets"]
    mpv_loc = train_data["mpv_local_idx"]
    mpv_cp = train_data["mpv_scores_cp"]
    mpv_elig = train_data["mpv_eligible"]

    rng = np.random.default_rng(42)
    best_top1 = -1.0
    best_ce = 1e9
    print("[3/3] Treinando CONEXO2 DeepSets Policy em CUDA...")
    for ep in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(n_train)
        t_ep = time.time()
        loss_sum = 0.0
        n_pos_seen = 0

        for ids, x_np, pos_id_np, begins, sizes, targets in iter_batches(train_data, order, args.batch):
            B = len(ids)
            x = torch.from_numpy(x_np.astype(np.float32, copy=False)).to(device, non_blocking=True)
            pos_id = torch.from_numpy(pos_id_np).to(device, non_blocking=True)
            counts = torch.from_numpy(sizes.astype(np.float32)).unsqueeze(1).to(device, non_blocking=True)
            tgt = torch.from_numpy(targets).to(device, non_blocking=True)

            logits = model(x, pos_id, counts)
            lp = legal_log_softmax(logits, pos_id, B)
            ce_vec = -lp[tgt]

            # Per-position weight: upweight clean Stockfish Nexo positions
            w_pos = torch.where(
                torch.from_numpy(ids < n_nexo).to(device),
                torch.tensor(args.nexo_weight, device=device),
                torch.tensor(1.0, device=device),
            )

            # Optional MultiPV KL distillation on eligible Nexo positions
            sel = np.nonzero(mpv_elig[ids])[0]
            if len(sel) > 0 and args.mpv_lam > 0:
                pids = ids[sel]
                m0 = mpv_off[pids]
                msz = mpv_off[pids + 1] - m0
                m_ends = np.cumsum(msz)
                m_beg = m_ends - msz
                src = np.arange(m_ends[-1]) + np.repeat(m0 - m_beg, msz)
                flat_idx = np.repeat(begins[sel], msz) + mpv_loc[src]
                m_pos_id = np.repeat(np.arange(len(sel), dtype=np.int64), msz)

                sub_logits = logits[torch.from_numpy(flat_idx).to(device)]
                sub_pid = torch.from_numpy(m_pos_id).to(device)
                sub_lp = legal_log_softmax(sub_logits, sub_pid, len(sel))
                q_logits = torch.from_numpy((mpv_cp[src] / np.float32(args.mpv_temp))).to(device)
                q_probs = torch.exp(legal_log_softmax(q_logits, sub_pid, len(sel)))

                kl_per_pos = torch.zeros(len(sel), device=device)
                kl_per_pos.index_add_(0, sub_pid, -(q_probs * sub_lp))

                sel_t = torch.from_numpy(sel).to(device)
                ce_vec = ce_vec.clone()
                ce_vec[sel_t] = (1.0 - args.mpv_lam) * ce_vec[sel_t] + args.mpv_lam * kl_per_pos

            loss = (ce_vec * w_pos).sum() / w_pos.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            loss_sum += float(loss.item()) * B
            n_pos_seen += B

        sched.step()
        val = evaluate_val(model, nexo_val, device)
        dt = time.time() - t_ep
        mark = ""
        if val["top1"] > best_top1 or (val["top1"] == best_top1 and val["ce"] < best_ce):
            best_top1 = val["top1"]
            best_ce = val["ce"]
            save_conexo2(model, args.out)
            mark = " *BEST*"
        print(
            f"ep {ep:2d}/{args.epochs} | train_loss {loss_sum / n_pos_seen:.4f} | "
            f"val_top1 {val['top1']*100:.2f}% | val_top3 {val['top3']*100:.2f}% | "
            f"val_ce {val['ce']:.4f} | pair {val['pair_acc']*100:.2f}% | "
            f"cp_loss {val['cp_loss']:.1f} | lr {sched.get_last_lr()[0]:.5f} | {dt:.1f}s{mark}",
            flush=True,
        )

    print(f"\nConcluído! Melhor validação: top-1 = {best_top1*100:.2f}% | CE = {best_ce:.4f} -> {args.out}")


if __name__ == "__main__":
    main()
