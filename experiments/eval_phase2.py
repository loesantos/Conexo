"""Phase 2 evaluation: CNX2 nnuecheck, Partida 5 diagnostic, ablation, and paired matches."""
import argparse
import json
from pathlib import Path
import random
import subprocess
import sys
import threading
import time

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "pichess"))
from rules import Position
from uci import UCIEngine

ENGINE = ROOT / "conexo"
CNX2_PATH = ROOT / "models/conexo2.nnue"
V1_PATH = ROOT / "models/value.nnue"
VAL_PATH = ROOT.parent / "nexo/lab/datasets/lichess_20000_v1/validation.jsonl"

OPENINGS_8 = [
    "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6",
    "d2d4 d7d5 c2c4 e7e6 b1c3 g8f6",
    "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6",
    "d2d4 g8f6 c2c4 g7g6 b1c3 f8g7 e2e4 d7d6",
    "e2e4 e7e6 d2d4 d7d5 b1c3 g8f6",
    "e2e4 c7c6 d2d4 d7d5 b1c3 d5e4",
    "c2c4 e7e5 b1c3 g8f6 g1f3 b8c6",
    "g1f3 d7d5 g2g3 g8f6 f1g2 e7e6",
]


def uci_batch(cmds, wait_prefix="readyok"):
    p = subprocess.Popen(
        [str(ENGINE)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1
    )
    lines = []
    try:
        for c in cmds:
            p.stdin.write(c + "\n")
        if wait_prefix == "readyok":
            p.stdin.write("isready\n")
        p.stdin.flush()
        for line in p.stdout:
            s = line.strip()
            if s:
                lines.append(s)
            if s.startswith(wait_prefix):
                break
        p.stdin.write("quit\n")
        p.stdin.flush()
        p.wait(timeout=10)
    finally:
        if p.poll() is None:
            p.kill()
            p.wait()
    return lines


def check_nnue_and_bench():
    print("=== 1. Integridade CNX2 (nnuecheck 15.278 verificações) e NPS ===")
    lines = uci_batch([
        f"setoption name EvalFile value {CNX2_PATH}",
        "nnuecheck",
        "bench 8",
    ])
    for l in lines:
        if l.startswith(("nnuecheck:", "Nodes:", "Time (ms):", "NPS:")):
            print(" ", l)
    lines4 = uci_batch([
        f"setoption name EvalFile value {CNX2_PATH}",
        "setoption name Threads value 4",
        "bench 10",
    ])
    for l in lines4:
        if l.startswith(("Nodes:", "Time (ms):", "NPS:")):
            print("  [4 threads bench 10]", l)


def check_partida5():
    print("\n=== 2. Diagnóstico da Partida 5 (Bxc6 vs lances de torre): RZNN v1 vs CNX2 ===")
    fen = "8/1p6/p1b5/P2B1R2/1kP5/8/7r/1K6 w - - 19 75"
    for label, net in (("RZNN v1", V1_PATH), ("CNX2 v2", CNX2_PATH)):
        out = uci_batch([
            f"setoption name EvalFile value {net}",
            "ucinewgame",
            f"position fen {fen}",
            "eval",
            "go depth 10",
        ], wait_prefix="bestmove")
        ev_line = next((l for l in out if "Avaliacao NNUE" in l), "")
        d10 = next((l for l in out if l.startswith("info depth 10 ")), "")
        bm = out[-1]
        # Also evaluate child after Bxc6 bxc6
        c_out = uci_batch([
            f"setoption name EvalFile value {net}",
            f"position fen {fen} moves d5c6 b7c6",
            "eval",
        ])
        c_ev = next((l for l in c_out if "Avaliacao NNUE" in l), "")
        print(f"  {label}:")
        print(f"    raiz: {ev_line}")
        print(f"    após Bxc6 bxc6: {c_ev}")
        print(f"    d=10: {d10[:110]}")
        print(f"    {bm}")


def check_ablation_256():
    print("\n=== 3. Ablação CNX2 + UncertaintySearch + OnlineAdapt (4096 nós, 256 pos) ===")
    with VAL_PATH.open() as f:
        rows = random.Random(17).sample([json.loads(l) for l in f], 256)
    configs = [
        ("v1_baseline", V1_PATH, "false", "false"),
        ("v1_online", V1_PATH, "false", "true"),
        ("cnx2_raw", CNX2_PATH, "false", "false"),
        ("cnx2_unc", CNX2_PATH, "true", "false"),
        ("cnx2_unc_online", CNX2_PATH, "true", "true"),
    ]
    eng = UCIEngine(str(ENGINE))
    results = {}
    try:
        for name, net, unc, adapt in configs:
            eng.send("setoption name Threads value 1")
            eng.send(f"setoption name EvalFile value {net}")
            eng.send(f"setoption name UncertaintySearch value {unc}")
            eng.send(f"setoption name OnlineAdapt value {adapt}")
            hits = 0
            for r in rows:
                eng.send("ucinewgame")
                eng.send("position fen " + r["fen"])
                eng.send("go nodes 4096")
                lines = list(eng.wait_for("bestmove", 10))
                mv = lines[-1].split()[1]
                assert mv in r["legal"]
                hits += int(mv == r["bestmove"])
            results[name] = hits
            print(f"  {name:18s}: {hits}/256 ({100.0 * hits / 256:.2f}%)")
    finally:
        eng.close()
    return results


def play_match(name_a, bin_a, opts_a, name_b, bin_b, opts_b, openings, ms=100, pgn_out=None):
    print(f"\n=== Confronto: {name_a} vs {name_b} ({len(openings)*2} partidas, {ms} ms/lance) ===")
    cancel = threading.Event()
    a = UCIEngine(str(bin_a))
    b = UCIEngine(str(bin_b))
    w = d = l = 0
    pgns = []
    try:
        for k, v in opts_a.items():
            a.send(f"setoption name {k} value {v}")
        for k, v in opts_b.items():
            b.send(f"setoption name {k} value {v}")
        a.send("isready"); list(a.wait_for("readyok", 10))
        b.send("isready"); list(b.wait_for("readyok", 10))
        for idx, opening in enumerate(openings):
            for rev in (False, True):
                engines = [b, a] if rev else [a, b]
                names = [name_b, name_a] if rev else [name_a, name_b]
                board, moves = Position(), opening.split()
                for m in moves:
                    board.push(m)
                game = 2 * idx + int(rev) + 1
                while True:
                    outcome = board.outcome()
                    if outcome or board.claimable_draw():
                        res, reason = outcome or ("1/2-1/2", "Empate")
                        break
                    mv = engines[board.turn].play(board.initial_fen, moves, ms, cancel, game)
                    board.push(mv)
                    moves.append(mv)
                if res == "1/2-1/2":
                    d += 1
                elif (res == "1-0" and not rev) or (res == "0-1" and rev):
                    w += 1
                else:
                    l += 1
                pgns.append(board.pgn(names, res).replace('[Round "-"]', f'[Round "{game}"]'))
                print(f"  Jogo {game:2d}: {names[0]} vs {names[1]} -> {res} ({reason}, {len(moves)} plies) | Placar A: +{w} ={d} -{l}", flush=True)
    finally:
        b.close()
        a.close()
    if pgn_out:
        Path(pgn_out).write_text("\n\n".join(pgns) + "\n")
    pts = w + 0.5 * d
    tot = w + d + l
    print(f"  RESULTADO FINAL {name_a}: {pts:.1f}/{tot} ({100.0*pts/tot:.1f}%) [+{w} ={d} -{l}]")
    return dict(wins=w, draws=d, losses=l, score=pts, total=tot)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=8, help="number of openings (x2 games)")
    ap.add_argument("--ms", type=int, default=100)
    args = ap.parse_args()
    check_nnue_and_bench()
    check_partida5()
    abl = check_ablation_256()
    ops = OPENINGS_8[:args.games]
    m1 = play_match(
        "Conexo 2.0", ENGINE,
        {"EvalFile": str(CNX2_PATH), "PolicyFile": str(ROOT / "experiments/policy_multipv.txt"),
         "SmartTime": "true", "UncertaintySearch": "true", "OnlineAdapt": "true", "Threads": "1"},
        "Conexo 0.1", ENGINE,
        {"EvalFile": str(V1_PATH), "PolicyFile": str(ROOT / "models/policy.txt"),
         "SmartTime": "false", "UncertaintySearch": "false", "OnlineAdapt": "false", "Threads": "1"},
        ops, ms=args.ms, pgn_out=ROOT / "experiments/match_cnx2_vs_01.pgn",
    )
    m2 = play_match(
        "Conexo 2.0", ENGINE,
        {"EvalFile": str(CNX2_PATH), "PolicyFile": str(ROOT / "experiments/policy_multipv.txt"),
         "SmartTime": "true", "UncertaintySearch": "true", "OnlineAdapt": "true", "Threads": "1"},
        "Rizoma 0.9", ROOT.parent / "Rizoma/rizoma",
        {},
        ops, ms=args.ms, pgn_out=ROOT / "experiments/match_cnx2_vs_rizoma.pgn",
    )
    summary = dict(ablation_4096=abl, match_vs_01=m1, match_vs_rizoma=m2)
    (ROOT / "experiments/phase2_results.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\nSalvo em experiments/phase2_results.json")


if __name__ == "__main__":
    main()
