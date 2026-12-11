"""Lightweight 1-thread Stockfish 16 autopsy of PiChess PGN matches (Conexo vs Rizoma)."""
import glob
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "pichess"))
sys.path.insert(0, str(ROOT.parent / "pichess/vendor"))

from pychess.Utils.const import FEN_START, CASTLE_KK
from pychess.Utils.lutils.LBoard import LBoard
from pychess.Utils.lutils.lmovegen import genAllMoves
from pychess.Utils.lutils.lmove import toAN, toSAN


def parse_pgn_file(path: Path):
    txt = path.read_text()
    hdr = dict(re.findall(r'\[(\w+)\s+"([^"]*)"\]', txt))
    body = re.sub(r"\[.*?\]\s*", "", txt, flags=re.S).strip()
    body = re.sub(r"\{[^}]*\}", "", body)
    tokens = [t for t in body.split() if not re.match(r"^\d+\.+$", t) and t not in ("1-0", "0-1", "1/2-1/2", "*")]

    board = LBoard()
    board.applyFen(FEN_START)
    moves_uci = []
    moves_san = []
    fens = [board.asFen()]
    non_pawn_counts = []

    for tok in tokens:
        clean = tok.rstrip("+#!?")
        found = None
        for mv in genAllMoves(board):
            board.applyMove(mv)
            ok = not board.opIsChecked()
            board.popMove()
            if not ok:
                continue
            s = toSAN(board, mv)
            if s == tok or s.rstrip("+#") == clean:
                found = mv
                break
        if found is None:
            raise ValueError(f"{path.name}: failed to parse SAN '{tok}' at ply {len(moves_uci)}")
        uci = toAN(board, found, short=True, castleNotation=CASTLE_KK)
        fen_board = board.asFen().split()[0]
        np_cnt = sum(1 for c in fen_board if c in "NBRQnbrq")
        non_pawn_counts.append(np_cnt)
        moves_uci.append(uci)
        moves_san.append(tok)
        board.applyMove(found)
        fens.append(board.asFen())

    return dict(
        name=path.name,
        white=hdr.get("White", ""),
        black=hdr.get("Black", ""),
        result=hdr.get("Result", "*"),
        uci=moves_uci,
        san=moves_san,
        fens=fens,
        non_pawn=non_pawn_counts,
    )


class SFAnalyzer:
    def __init__(self, depth=10):
        self.depth = depth
        self.p = subprocess.Popen(
            ["/usr/games/stockfish"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self.send("uci")
        self.wait("uciok")
        self.send("setoption name Threads value 1")
        self.send("setoption name Hash value 32")
        self.send("isready")
        self.wait("readyok")

    def send(self, cmd):
        self.p.stdin.write(cmd + "\n")
        self.p.stdin.flush()

    def wait(self, token):
        while True:
            line = self.p.stdout.readline()
            if not line:
                break
            if token in line:
                return line

    def eval_pos(self, fen):
        # Returns (white_cp, bestmove_uci)
        self.send(f"position fen {fen}")
        self.send(f"go depth {self.depth}")
        stm_white = fen.split()[1] == "w"
        cp_stm = 0
        best = ""
        while True:
            line = self.p.stdout.readline()
            if not line:
                break
            if " score cp " in line:
                m = re.search(r"score cp (-?\d+)", line)
                if m:
                    cp_stm = int(m.group(1))
            elif " score mate " in line:
                m = re.search(r"score mate (-?\d+)", line)
                if m:
                    mt = int(m.group(1))
                    cp_stm = 1500 if mt > 0 else -1500
            elif line.startswith("bestmove "):
                best = line.split()[1]
                break
        white_cp = cp_stm if stm_white else -cp_stm
        return max(-1500, min(1500, white_cp)), best

    def close(self):
        try:
            self.send("quit")
            self.p.wait(timeout=3)
        except Exception:
            self.p.kill()


def phase_of(ply, np_cnt):
    if ply < 20:
        return "Abertura"
    if np_cnt >= 7:
        return "Meio-Jogo"
    return "Final"


def main():
    pgn_dir = ROOT / "experiments/disputa_rizoma_1"
    files = sorted(pgn_dir.glob("*.pgn"))
    games = [parse_pgn_file(p) for p in files]
    print(f"Carregadas e validadas {len(games)} partidas ({sum(len(g['uci']) for g in games)} plies totais).")

    t0 = time.time()
    sf = SFAnalyzer(depth=10)

    # Stats: engine -> bucket -> [cpl_sum, count, b150, b300]
    stats = {}
    def add_stat(eng, key, cpl):
        d = stats.setdefault(eng, {}).setdefault(key, [0.0, 0, 0, 0])
        d[0] += cpl
        d[1] += 1
        if cpl >= 150:
            d[2] += 1
        if cpl >= 300:
            d[3] += 1

    critical_events = []  # (cpl, game_name, eng, color, ply, phase, san, best, before_pov, after_pov, res)
    advantage_conv = {
        "Conexo": {"had_win": 0, "converted": 0, "drew": 0, "lost": 0},
        "Rizoma": {"had_win": 0, "converted": 0, "drew": 0, "lost": 0},
    }
    first_decisive_phase = {"Conexo_loss": {}, "Rizoma_loss": {}}
    eval_at_ply20 = {"Conexo_W": [], "Conexo_B": []}

    try:
        for gi, g in enumerate(games, 1):
            c_white = "Conexo" in g["white"]
            max_ply = min(len(g["uci"]), 180)
            w_evals = []
            bests = []
            decided_streak = 0
            for ply in range(max_ply + 1):
                wcp, bm = sf.eval_pos(g["fens"][ply])
                w_evals.append(wcp)
                bests.append(bm)
                if abs(wcp) >= 750:
                    decided_streak += 1
                    if decided_streak >= 6:
                        break
                else:
                    decided_streak = 0

            # Eval at ply 20 (end of opening) from Conexo's POV
            p20 = min(20, len(w_evals) - 1)
            cp20 = w_evals[p20] if c_white else -w_evals[p20]
            eval_at_ply20["Conexo_W" if c_white else "Conexo_B"].append(cp20)

            # Track advantage >= +180 cp for each side
            max_c = max((e if c_white else -e) for e in w_evals)
            max_r = max((-e if c_white else e) for e in w_evals)
            c_won = (g["result"] == "1-0" and c_white) or (g["result"] == "0-1" and not c_white)
            r_won = (g["result"] == "0-1" and c_white) or (g["result"] == "1-0" and not c_white)
            draw = g["result"] == "1/2-1/2"

            if max_c >= 180:
                advantage_conv["Conexo"]["had_win"] += 1
                advantage_conv["Conexo"]["converted" if c_won else ("drew" if draw else "lost")] += 1
            if max_r >= 180:
                advantage_conv["Rizoma"]["had_win"] += 1
                advantage_conv["Rizoma"]["converted" if r_won else ("drew" if draw else "lost")] += 1

            # Per-move CPL in competitive positions (|eval_before| <= 450)
            first_c_collapse = None
            first_r_collapse = None
            for ply in range(len(w_evals) - 1):
                side_white = (ply % 2 == 0)
                eng = "Conexo" if (side_white == c_white) else "Rizoma"
                col = "Brancas" if side_white else "Pretas"
                before_pov = w_evals[ply] if side_white else -w_evals[ply]
                after_pov = w_evals[ply + 1] if side_white else -w_evals[ply + 1]
                if abs(before_pov) > 450:
                    continue
                cpl = max(0, min(500, before_pov - after_pov))
                ph = phase_of(ply, g["non_pawn"][ply])
                add_stat(eng, "Geral", cpl)
                add_stat(eng, col, cpl)
                add_stat(eng, ph, cpl)
                add_stat(eng, f"{col}/{ph}", cpl)

                if cpl >= 150:
                    critical_events.append((
                        cpl, g["name"], eng, col, ply + 1, ph, g["san"][ply],
                        bests[ply], before_pov, after_pov, g["result"],
                    ))
                    if eng == "Conexo" and first_c_collapse is None and after_pov <= -150:
                        first_c_collapse = ph
                    if eng == "Rizoma" and first_r_collapse is None and after_pov <= -150:
                        first_r_collapse = ph

            if r_won and first_c_collapse:
                first_decisive_phase["Conexo_loss"][first_c_collapse] = first_decisive_phase["Conexo_loss"].get(first_c_collapse, 0) + 1
            if c_won and first_r_collapse:
                first_decisive_phase["Rizoma_loss"][first_r_collapse] = first_decisive_phase["Rizoma_loss"].get(first_r_collapse, 0) + 1

            if gi % 10 == 0:
                print(f"  analisadas {gi}/{len(games)} partidas ({time.time() - t0:.1f}s)", flush=True)
    finally:
        sf.close()

    print(f"\n=== AUTOPSIA STOCKFISH 16 (depth=10, 40 partidas em {time.time() - t0:.1f}s) ===")
    for key in ["Geral", "Brancas", "Pretas", "Abertura", "Meio-Jogo", "Final",
                "Brancas/Abertura", "Brancas/Meio-Jogo", "Brancas/Final",
                "Pretas/Abertura", "Pretas/Meio-Jogo", "Pretas/Final"]:
        c = stats["Conexo"].get(key, [0, 1, 0, 0])
        r = stats["Rizoma"].get(key, [0, 1, 0, 0])
        print(f"  {key:18s} | Conexo: ACPL {c[0]/max(1,c[1]):5.1f} (n={c[1]:4d}, >=150:{c[2]:2d}, >=300:{c[3]:2d}) | "
              f"Rizoma: ACPL {r[0]/max(1,r[1]):5.1f} (n={r[1]:4d}, >=150:{r[2]:2d}, >=300:{r[3]:2d})")

    print("\nAvaliacao media no lance 10 (ply 20, POV do Conexo):")
    for k, vals in eval_at_ply20.items():
        print(f"  {k}: media = {sum(vals)/len(vals):+.1f} cp (min={min(vals):+d}, max={max(vals):+d})")

    print("\nConversao de vantagem (>= +180 cp):")
    for eng, d in advantage_conv.items():
        print(f"  {eng}: teve vantagem em {d['had_win']} partidas -> venceu {d['converted']}, empatou {d['drew']}, PERDEU {d['lost']}")

    print("\nFase do 1o colapso decisivo nas derrotas:")
    print(f"  Derrotas do Conexo (por fase): {first_decisive_phase['Conexo_loss']}")
    print(f"  Derrotas do Rizoma (por fase): {first_decisive_phase['Rizoma_loss']}")

    print("\nTop 15 maiores erros do CONEXO em posicoes competitivas:")
    c_err = [e for e in critical_events if e[2] == "Conexo"]
    c_err.sort(key=lambda x: -x[0])
    for e in c_err[:15]:
        cpl, gn, eng, col, ply, ph, san, bm, bef, aft, res = e
        print(f"  {gn} (res {res}) | {col:7s} ply {ply:3d} ({ph:9s}) | jogou {san:6s} (SF: {bm}) | {bef:+4d} -> {aft:+4d} (perda {cpl} cp)")

    print("\nTop 10 maiores erros do RIZOMA em posicoes competitivas:")
    r_err = [e for e in critical_events if e[2] == "Rizoma"]
    r_err.sort(key=lambda x: -x[0])
    for e in r_err[:10]:
        cpl, gn, eng, col, ply, ph, san, bm, bef, aft, res = e
        print(f"  {gn} (res {res}) | {col:7s} ply {ply:3d} ({ph:9s}) | jogou {san:6s} (SF: {bm}) | {bef:+4d} -> {aft:+4d} (perda {cpl} cp)")


if __name__ == "__main__":
    main()
