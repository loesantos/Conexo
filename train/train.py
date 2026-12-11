"""Train Conexo's move policy on per-position legal move lists (single-target or MultiPV)."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HIDDEN = 32


def dataset(path, shuffle_teacher_seed=None):
    records = []
    requests = []
    rng = np.random.default_rng(shuffle_teacher_seed) if shuffle_teacher_seed is not None else None
    with path.open() as stream:
        for line in stream:
            record = json.loads(line)
            if rng is not None and "teacher" in record and "scores" in record["teacher"]:
                scores = list(record["teacher"]["scores"])
                rng.shuffle(scores)
                record["teacher"]["scores"] = scores
            records.append(record)
            requests.append(f"{record['fen']}\n")
    sizes, labels, rows = [], [], []
    mpv_offsets = [0]
    mpv_local_idx = []
    mpv_scores_cp = []
    mpv_eligible = []

    with tempfile.TemporaryFile(dir=ROOT) as data:
        subprocess.run([ROOT / "conexo", "extract_moves"], input="".join(requests).encode(),
                       stdout=data, check=True)
        data.seek(0)
        for rec in records:
            n, dim = struct.unpack("=ii", data.read(8))
            assert 1 <= n <= 256
            raw_moves = data.read(n * 6)
            moves = [raw_moves[i * 6:(i + 1) * 6].split(b"\x00", 1)[0].decode("ascii") for i in range(n)]
            move_to_idx = {m: i for i, m in enumerate(moves)}
            bestmove = rec["bestmove"]
            assert bestmove in move_to_idx, f"bestmove {bestmove} not in legal moves"
            label = move_to_idx[bestmove]
            feat = np.frombuffer(data.read(n * dim * 4), dtype="=f4").reshape(n, dim)

            sizes.append(n)
            labels.append(label)
            rows.append(feat)

            # Align MultiPV teacher scores by exact UCI move identity (order-invariant).
            teacher_scores = rec.get("teacher", {}).get("scores", [])
            has_mate = any(entry.get("kind") == "mate" for entry in teacher_scores)
            seen = {}
            for entry in teacher_scores:
                if entry.get("kind") != "cp":
                    continue
                mv = entry.get("move")
                if mv in move_to_idx and mv not in seen:
                    seen[mv] = float(entry["cp"])
            eligible = (not has_mate) and (len(seen) >= 2)
            mpv_eligible.append(eligible)
            if eligible:
                # Deterministic canonical order by C++ move index so alignment is 100% invariant to teacher list order.
                for mv, cp in sorted(seen.items(), key=lambda kv: move_to_idx[kv[0]]):
                    mpv_local_idx.append(move_to_idx[mv])
                    mpv_scores_cp.append(cp)
            mpv_offsets.append(len(mpv_local_idx))
        assert data.read(1) == b""

    return dict(
        features=np.concatenate(rows),
        offsets=np.r_[0, np.cumsum(sizes)],
        labels=np.array(labels, dtype=np.int64),
        mpv_offsets=np.array(mpv_offsets, dtype=np.int64),
        mpv_local_idx=np.array(mpv_local_idx, dtype=np.int64),
        mpv_scores_cp=np.array(mpv_scores_cp, dtype=np.float32),
        mpv_eligible=np.array(mpv_eligible, dtype=bool),
    )


def batches(data, order, batch_size=128):
    features, offsets, labels = data["features"], data["offsets"], data["labels"]
    for start in range(0, len(order), batch_size):
        ids = order[start:start + batch_size]
        sizes = offsets[ids + 1] - offsets[ids]
        ends = np.cumsum(sizes)
        begins = ends - sizes
        source = np.arange(ends[-1]) + np.repeat(offsets[ids] - begins, sizes)
        yield ids, features[source], begins, sizes, begins + labels[ids]


def forward(x, parameters):
    w, b, v = parameters
    h = np.maximum(x @ w + b, 0)
    return h, h @ v


def probabilities(scores, begins, sizes):
    e = np.exp(scores - np.repeat(np.maximum.reduceat(scores, begins), sizes))
    return e / np.repeat(np.add.reduceat(e, begins), sizes)


def multipv_batch_terms(data, ids, begins, logits, temp):
    """Compute MultiPV target distribution q(m), softmax_S(z), and per-position MultiPV loss."""
    mpv_off = data["mpv_offsets"]
    mpv_loc = data["mpv_local_idx"]
    mpv_cp = data["mpv_scores_cp"]
    mpv_elig = data["mpv_eligible"]

    sel_pos = np.nonzero(mpv_elig[ids])[0]
    if len(sel_pos) == 0:
        return None
    pos_ids = ids[sel_pos]
    m_begins_src = mpv_off[pos_ids]
    m_sizes = mpv_off[pos_ids + 1] - m_begins_src
    m_ends = np.cumsum(m_sizes)
    m_begins = m_ends - m_sizes
    src_idx = np.arange(m_ends[-1]) + np.repeat(m_begins_src - m_begins, m_sizes)

    flat_logit_idx = np.repeat(begins[sel_pos], m_sizes) + mpv_loc[src_idx]
    s_cp = mpv_cp[src_idx] / np.float32(temp)
    q = probabilities(s_cp, m_begins, m_sizes)
    p_sub = probabilities(logits[flat_logit_idx], m_begins, m_sizes)
    loss_multi = float(-(q * np.log(np.maximum(p_sub, 1e-30))).sum())
    return sel_pos, flat_logit_idx, q, p_sub, loss_multi


def validate(data, parameters, temp=50.0, lam=0.0):
    hits = top3 = 0
    loss_primary = 0.0
    loss_combined = 0.0
    pair_ok = pair_tot = 0
    mpv_covered = mpv_total = 0
    cp_loss_sum = 0.0

    n = len(data["labels"])
    mpv_off = data["mpv_offsets"]
    mpv_loc = data["mpv_local_idx"]
    mpv_cp = data["mpv_scores_cp"]
    mpv_elig = data["mpv_eligible"]

    for ids, x, begins, sizes, targets in batches(data, np.arange(n)):
        _, logits = forward(x, parameters)
        p = probabilities(logits, begins, sizes)
        ce = -np.log(np.maximum(p[targets], 1e-30))
        loss_primary += float(ce.sum())

        if lam > 0.0:
            terms = multipv_batch_terms(data, ids, begins, logits, temp)
            if terms is not None:
                sel_pos, _, _, _, l_multi = terms
                # Non-eligible positions get full primary loss; eligible get (1-lam)*primary + lam*multi.
                el_mask = np.zeros(len(ids), dtype=bool)
                el_mask[sel_pos] = True
                loss_combined += float(ce[~el_mask].sum() + (1.0 - lam) * ce[el_mask].sum() + lam * l_multi)
            else:
                loss_combined += float(ce.sum())
        else:
            loss_combined += float(ce.sum())

        for pos_i, start, size, target in zip(ids, begins, sizes, targets):
            seg = logits[start:start + size]
            ranks = np.argsort(-seg, kind="stable")
            top_move = int(ranks[0])
            hits += int(top_move == target - start)
            top3 += int(target - start in ranks[:3])
            if mpv_elig[pos_i]:
                mpv_total += 1
                a, b = int(mpv_off[pos_i]), int(mpv_off[pos_i + 1])
                locs = mpv_loc[a:b]
                cps = mpv_cp[a:b]
                best_cp = float(np.max(cps))
                # Pairwise concordance over strictly ordered MultiPV pairs.
                for i in range(len(locs)):
                    for j in range(i + 1, len(locs)):
                        if cps[i] == cps[j]:
                            continue
                        pair_tot += 1
                        if (cps[i] > cps[j] and seg[locs[i]] > seg[locs[j]]) or (
                            cps[j] > cps[i] and seg[locs[j]] > seg[locs[i]]
                        ):
                            pair_ok += 1
                match = np.nonzero(locs == top_move)[0]
                if len(match) > 0:
                    mpv_covered += 1
                    cp_loss_sum += best_cp - float(cps[match[0]])

    return dict(
        top1=hits / n,
        top3=top3 / n,
        loss=float(loss_primary / n),
        combined_loss=float(loss_combined / n),
        pair_concordance=(pair_ok / pair_tot) if pair_tot else 0.0,
        multipv_positions=mpv_total,
        multipv_coverage=(mpv_covered / mpv_total) if mpv_total else 0.0,
        mean_cp_loss_covered=(cp_loss_sum / mpv_covered) if mpv_covered else 0.0,
    )


def save(path, params):
    w, b, v = params
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
        stream.write(f"CONEXO1 {len(w)} {HIDDEN}\n")
        for array in (w, b[None, :], v[None, :]):
            np.savetxt(stream, array, fmt="%.9g")
    os.replace(stream.name, path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="folder with train.jsonl and validation.jsonl")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--temp", type=float, default=50.0, help="MultiPV softmax temperature in cp")
    parser.add_argument("--lam", type=float, default=0.0, help="MultiPV loss weight lambda (0 = single-target)")
    parser.add_argument("--select-by", choices=("loss", "combined_loss"), default="loss",
                        help="validation metric used to select best epoch")
    parser.add_argument("--shuffle-teacher-seed", type=int, default=None,
                        help="diagnostic: shuffle teacher score lists to verify alignment invariance")
    parser.add_argument("--out", type=Path, default=ROOT / "models/policy.txt")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if not (0.0 <= args.lam <= 1.0):
        parser.error("--lam must be in [0, 1]")
    if args.temp <= 0.0:
        parser.error("--temp must be positive")

    train_path = args.dataset / "train.jsonl"
    val_path = args.dataset / "validation.jsonl"
    train = dataset(train_path, shuffle_teacher_seed=args.shuffle_teacher_seed)
    val = dataset(val_path, shuffle_teacher_seed=args.shuffle_teacher_seed)
    rng = np.random.default_rng(args.seed)
    dim = train["features"].shape[1]
    params = [rng.normal(0, (2 / dim)**0.5, (dim, HIDDEN)).astype("f"),
              np.zeros(HIDDEN, dtype="f"), rng.normal(0, .1, HIDDEN).astype("f")]
    moment = [np.zeros_like(p) for p in params]
    variance = [np.zeros_like(p) for p in params]
    best, step, best_epoch = float("inf"), 0, 1
    history = []
    args.out.parent.mkdir(parents=True, exist_ok=True)
    n_train = len(train["labels"])
    lam = float(args.lam)

    for epoch in range(1, args.epochs + 1):
        for ids, x, begins, sizes, targets in batches(train, rng.permutation(n_train)):
            step += 1
            hidden, logits = forward(x, params)
            gradient = probabilities(logits, begins, sizes)
            gradient[targets] -= 1.0
            if lam > 0.0:
                terms = multipv_batch_terms(train, ids, begins, logits, args.temp)
                if terms is not None:
                    sel_pos, flat_logit_idx, q, p_sub, _ = terms
                    pos_weights = np.ones(len(ids), dtype=np.float32)
                    pos_weights[sel_pos] = 1.0 - lam
                    gradient *= np.repeat(pos_weights, sizes)
                    np.add.at(gradient, flat_logit_idx, lam * (p_sub - q))
            gradient /= len(targets)
            dh = gradient[:, None] * params[2] * (hidden > 0)
            grads = [x.T @ dh, dh.sum(axis=0), hidden.T @ gradient]
            for p, m, v, g in zip(params, moment, variance, grads):
                m *= .9
                m += .1 * g
                v *= .999
                v += .001 * g * g
                p -= .002 * (m / (1 - .9**step)) / (np.sqrt(v / (1 - .999**step)) + 1e-8)
        metrics = validate(val, params, temp=args.temp, lam=lam)
        history.append(metrics)
        print(
            f"{epoch:2d}  loss {metrics['loss']:.4f}  comb {metrics['combined_loss']:.4f}  "
            f"top1 {metrics['top1']:.2%}  top3 {metrics['top3']:.2%}  "
            f"pair {metrics['pair_concordance']:.2%}  cpLoss {metrics['mean_cp_loss_covered']:.1f} "
            f"(cov {metrics['multipv_coverage']:.1%})",
            flush=True,
        )
        sel_val = metrics[args.select_by]
        if sel_val < best:
            best, best_epoch = sel_val, epoch
            save(args.out, params)

    report = dict(
        seed=args.seed,
        temp=args.temp,
        lam=lam,
        select_by=args.select_by,
        selected_epoch=best_epoch,
        train_positions=n_train,
        train_multipv_positions=int(train["mpv_eligible"].sum()),
        validation_positions=len(val["labels"]),
        validation_multipv_positions=int(val["mpv_eligible"].sum()),
        validation_uniform_top1=float(np.mean(1 / np.diff(val["offsets"]))),
        train_sha256=digest(train_path),
        validation_sha256=digest(val_path),
        nnue_sha256=digest(ROOT / "models/value.nnue"),
        policy_sha256=digest(args.out),
        validation_history=history,
    )
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
