"""Curiosity-Driven Self-Play Generator for Conexo 3.0 (Pillar 5).

Plays diverse rapid self-play games with Conexo (CNX3 + Lazy SMP), compares each position's
static evaluation and policy top-1 against a depth-7/8 search, and saves 'surprising' (high-curiosity)
positions directly in the 32-byte packed binary format consumed by train_cnx3.py --extra-data.
"""
import argparse
from pathlib import Path
import random
import struct
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "pichess"))
from rules import Position
from uci import UCIEngine

PIECE_TO_CODE = {
    "P": 0, "N": 1, "B": 2, "R": 3, "Q": 4, "K": 5,
    "p": 6, "n": 7, "b": 8, "r": 9, "q": 10, "k": 11,
}


def pack_fen_record(fen: str, score_cp: int, bestmove_uci: str, depth: int, result_code: int = 255) -> bytes:
    """Pack a position into the exact 32-byte Rizoma/Conexo binary record format."""
    parts = fen.split()
    stm = 0 if parts[1] == "w" else 1
    board = {}
    r, f = 7, 0
    for ch in parts[0]:
        if ch == "/":
            r -= 1
            f = 0
        elif ch.isdigit():
            f += int(ch)
        else:
            board[r * 8 + f] = PIECE_TO_CODE[ch]
            f += 1
    occ = 0
    nibbles = []
    for sq in range(64):
        if sq in board:
            occ |= (1 << sq)
            nibbles.append(board[sq])
    if len(nibbles) > 32:
        return b""
    pieces = bytearray(16)
    for i, code in enumerate(nibbles):
        if i & 1:
            pieces[i >> 1] |= (code << 4)
        else:
            pieces[i >> 1] |= (code & 15)

    mv_u16 = 0
    if len(bestmove_uci) >= 4 and bestmove_uci != "0000":
        fr = (ord(bestmove_uci[1]) - ord("1")) * 8 + (ord(bestmove_uci[0]) - ord("a"))
        to = (ord(bestmove_uci[3]) - ord("1")) * 8 + (ord(bestmove_uci[2]) - ord("a"))
        mv_u16 = fr | (to << 6)
    sc_i16 = max(-30000, min(30000, int(score_cp)))
    return struct.pack(
        "<Q16shBBBHB",
        occ, bytes(pieces), sc_i16, stm, result_code, min(255, depth), mv_u16, 0,
    )


def eval_static_and_policy(eng: UCIEngine, fen: str):
    eng.send("position fen " + fen)
    eng.send("eval")
    eng.send("policy")
    eng.send("isready")
    lines = list(eng.wait_for("readyok", 10))
    static_cp = 0
    best_pol_mv, best_pol_sc = None, -1e9
    for l in lines:
        if "Avaliacao NNUE" in l:
            static_cp = int(l.split(":")[1].split("cp")[0].strip())
        elif l.startswith("policy "):
            _, mv, sc = l.split()
            sc_f = float(sc)
            if sc_f > best_pol_sc:
                best_pol_sc, best_pol_mv = sc_f, mv
    return static_cp, best_pol_mv


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--net", type=Path, default=ROOT / "models/conexo3.nnue")
    ap.add_argument("--out", type=Path, default=ROOT / "experiments/curiosity_selfplay.bin")
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--depth", type=int, default=7)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--cp-thresh", type=int, default=80, help="curiosity threshold |static - search| in cp")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    eng = UCIEngine(str(ROOT / "conexo"))
    total_pos = curious_pos = 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    try:
        eng.send(f"setoption name EvalFile value {args.net.resolve()}")
        eng.send(f"setoption name Threads value {args.threads}")
        eng.send("setoption name UncertaintySearch value true")
        eng.send("setoption name OnlineAdapt value true")
        eng.send("setoption name TreePolicy value true")
        eng.send("isready")
        list(eng.wait_for("readyok", 10))

        with args.out.open("ab") as fout:
            for g in range(1, args.games + 1):
                board = Position()
                # 6 random opening plies for high diversity
                for _ in range(6):
                    leg = list(board.legal())
                    if not leg:
                        break
                    board.push(rng.choice(leg))
                game_records = []  # (fen, stm, score_cp, bestmove, depth, is_curious)
                eng.send("ucinewgame")
                for ply in range(120):
                    if board.outcome() or board.claimable_draw():
                        break
                    fen = board.fens[-1]
                    static_cp, pol_mv = eval_static_and_policy(eng, fen)
                    eng.send("position fen " + fen)
                    eng.send(f"go depth {args.depth}")
                    lines = list(eng.wait_for("bestmove", 30))
                    bm = lines[-1].split()[1]
                    if bm == "0000":
                        break
                    search_cp = None
                    for l in lines:
                        if " score cp " in l:
                            parts = l.split()
                            search_cp = int(parts[parts.index("cp") + 1])
                        elif " score mate " in l:
                            parts = l.split()
                            m = int(parts[parts.index("mate") + 1])
                            search_cp = 20000 if m > 0 else -20000
                    if search_cp is not None and abs(search_cp) < 10000:
                        total_pos += 1
                        is_cur = (abs(static_cp - search_cp) >= args.cp_thresh) or (pol_mv is not None and pol_mv != bm)
                        if is_cur:
                            curious_pos += 1
                            game_records.append((fen, board.turn, search_cp, bm, args.depth))
                    board.push(bm)

                outc = board.outcome()
                for fen, turn, sc, bm, d in game_records:
                    if outc is None or outc[0] == "1/2-1/2":
                        rc = 1
                    elif (outc[0] == "1-0" and turn == 0) or (outc[0] == "0-1" and turn == 1):
                        rc = 2
                    else:
                        rc = 0
                    rec = pack_fen_record(fen, sc, bm, d, rc)
                    if rec:
                        fout.write(rec)
                fout.flush()
                print(f"Jogo {g:3d}/{args.games}: {len(game_records)} curiosas | total={curious_pos}/{total_pos}", flush=True)
    finally:
        eng.close()
    print(f"Salvo {curious_pos} posições curiosas em {args.out}")


if __name__ == "__main__":
    main()
