"""Calibrated match runner: Conexo vs Stockfish 16 at chosen UCI_Elo (or vs Rizoma)."""
import argparse
from pathlib import Path
import sys
import threading
import time

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "pichess"))
from rules import Position
from uci import UCIEngine

OPENINGS = [
    "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6",
    "d2d4 d7d5 c2c4 e7e6 b1c3 g8f6",
    "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6",
    "d2d4 g8f6 c2c4 g7g6 b1c3 f8g7 e2e4 d7d6",
    "e2e4 e7e6 d2d4 d7d5 b1c3 g8f6",
    "e2e4 c7c6 d2d4 d7d5 b1c3 d5e4",
    "c2c4 e7e5 b1c3 g8f6 g1f3 b8c6",
    "g1f3 d7d5 g2g3 g8f6 f1g2 e7e6",
]


def play_clock(eng, initial_fen, moves, wt, bt, inc_ms, game_id):
    if eng.game_id != game_id:
        eng.send("ucinewgame")
        eng.send("isready")
        list(eng.wait_for("readyok", 10))
        eng.game_id = game_id
    pos = "startpos" if initial_fen.startswith("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR") else "fen " + initial_fen
    eng.send("position " + pos + (" moves " + " ".join(moves) if moves else ""))
    t0 = time.monotonic()
    eng.send(f"go wtime {max(1, int(wt))} btime {max(1, int(bt))} winc {int(inc_ms)} binc {int(inc_ms)}")
    for line in eng.wait_for("bestmove ", timeout=max(30.0, max(wt, bt) / 1000.0 + 15.0)):
        if line.startswith("bestmove "):
            dt_ms = (time.monotonic() - t0) * 1000.0
            return line.split()[1], dt_ms
    raise RuntimeError("bestmove ausente")


def run_match(conexo_path, sf_path, sf_elo, openings, ms=100, threads=1, pgn_out=None,
              extra_opts=None, extra_opts_b=None, tc=None):
    cancel = threading.Event()
    a = UCIEngine(str(conexo_path))
    b = UCIEngine(str(sf_path))
    w = d = l = 0
    pgns = []
    label_a = a.name
    label_b = f"Stockfish 16 ({sf_elo})" if sf_elo else b.name
    rem_a_list, rem_b_list = [], []
    flags_a = flags_b = 0
    try:
        a.send(f"setoption name Threads value {threads}")
        a.send("setoption name Hash value 64")
        if extra_opts:
            for k, v in extra_opts.items():
                a.send(f"setoption name {k} value {v}")
        a.send("isready"); list(a.wait_for("readyok", 10))

        b.send(f"setoption name Threads value {1 if sf_elo else threads}")
        b.send("setoption name Hash value 64")
        if sf_elo:
            b.send("setoption name UCI_LimitStrength value true")
            b.send(f"setoption name UCI_Elo value {sf_elo}")
        if extra_opts_b:
            for k, v in extra_opts_b.items():
                b.send(f"setoption name {k} value {v}")
        b.send("isready"); list(b.wait_for("readyok", 10))

        tc_str = f"{tc[0]:.1f}+{tc[1]:.2f}s" if tc else f"{ms} ms/lance"
        print(f"=== {label_a} (T={threads}) vs {label_b} ({len(openings)*2} partidas, {tc_str}) ===", flush=True)
        for idx, op in enumerate(openings):
            for rev in (False, True):
                engines = [b, a] if rev else [a, b]
                names = [label_b, label_a] if rev else [label_a, label_b]
                board, moves = Position(), op.split()
                for m in moves:
                    board.push(m)
                game = 2 * idx + int(rev) + 1
                clocks = [tc[0] * 1000.0, tc[0] * 1000.0] if tc else None
                inc_ms = tc[1] * 1000.0 if tc else 0.0
                while True:
                    outcome = board.outcome()
                    if outcome or board.claimable_draw():
                        res, reason = outcome or ("1/2-1/2", "Empate")
                        break
                    side = board.turn
                    if tc:
                        mv, dt_ms = play_clock(engines[side], board.initial_fen, moves, clocks[0], clocks[1], inc_ms, game)
                        clocks[side] -= dt_ms
                        if clocks[side] < -50.0:
                            res = "0-1" if side == 0 else "1-0"
                            reason = "Tempo esgotado"
                            if (side == 0 and not rev) or (side == 1 and rev):
                                flags_a += 1
                            else:
                                flags_b += 1
                            break
                        clocks[side] = max(1.0, clocks[side]) + inc_ms
                    else:
                        mv = engines[side].play(board.initial_fen, moves, ms, cancel, game)
                    board.push(mv)
                    moves.append(mv)
                if tc:
                    rem_a = clocks[1 if rev else 0] / 1000.0
                    rem_b = clocks[0 if rev else 1] / 1000.0
                    rem_a_list.append(rem_a)
                    rem_b_list.append(rem_b)
                if res == "1/2-1/2":
                    d += 1
                elif (res == "1-0" and not rev) or (res == "0-1" and rev):
                    w += 1
                else:
                    l += 1
                pgns.append(board.pgn(names, res).replace('[Round "-"]', f'[Round "{game}"]'))
                clk_info = f" | rem A={rem_a:.1f}s B={rem_b:.1f}s" if tc else ""
                print(f"  Jogo {game:2d}: {names[0]} vs {names[1]} -> {res} ({reason}, {len(moves)} plies{clk_info}) | A: +{w} ={d} -{l}", flush=True)
    finally:
        b.close()
        a.close()
    if pgn_out:
        Path(pgn_out).write_text("\n\n".join(pgns) + "\n")
    pts = w + 0.5 * d
    tot = w + d + l
    print(f"RESULTADO {label_a} vs {label_b}: {pts:.1f}/{tot} ({100.0*pts/tot:.1f}%) [+{w} ={d} -{l}]", flush=True)
    if tc and rem_a_list:
        print(f"RELÓGIO MÉDIO RESTANTE: A={sum(rem_a_list)/len(rem_a_list):.2f}s (flags={flags_a}) | B={sum(rem_b_list)/len(rem_b_list):.2f}s (flags={flags_b})", flush=True)
    return pts, tot


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--elo", type=int, default=2400, help="Stockfish UCI_Elo (0 = full strength or non-SF opponent)")
    ap.add_argument("--opponent", type=Path, default=Path("/usr/games/stockfish"))
    ap.add_argument("--engine", type=Path, default=ROOT / "iniciar_conexo.sh")
    ap.add_argument("--games", type=int, default=4, help="number of openings (x2 games)")
    ap.add_argument("--ms", type=int, default=100)
    ap.add_argument("--tc", type=str, default=None, help="Clock control BASE+INC in seconds, e.g. 10+0.1")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--eval", type=str, default=None, help="Override EvalFile option on engine A")
    ap.add_argument("--opt-a", action="append", default=[], help="Extra UCI option KEY=VAL for engine A")
    ap.add_argument("--opt-b", action="append", default=[], help="Extra UCI option KEY=VAL for engine B")
    ap.add_argument("--pgn", type=Path, default=None)
    args = ap.parse_args()
    extra_a = {}
    if args.eval:
        extra_a["EvalFile"] = args.eval
    for item in args.opt_a:
        k, v = item.split("=", 1)
        extra_a[k] = v
    extra_b = {}
    for item in args.opt_b:
        k, v = item.split("=", 1)
        extra_b[k] = v
    tc = None
    if args.tc:
        base_s, inc_s = args.tc.split("+", 1)
        tc = (float(base_s), float(inc_s))
    run_match(args.engine, args.opponent, args.elo, OPENINGS[:args.games], ms=args.ms,
              threads=args.threads, pgn_out=args.pgn, extra_opts=extra_a or None,
              extra_opts_b=extra_b or None, tc=tc)


if __name__ == "__main__":
    main()
