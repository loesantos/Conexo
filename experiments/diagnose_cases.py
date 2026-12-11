"""Depth-by-depth root trace diagnostic for the three Conexo 0.2 reference cases."""
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "conexo"

CASES = [
    ("Caso 5 (Partida 5, lance 75)", "8/1p6/p1b5/P2B1R2/1kP5/8/7r/1K6 w - - 19 75", "f5f6", "d5c6", 12),
    ("Caso 3 (Partida 3, lance 44)", "4r3/5p2/2b4k/2N5/p2P1P2/R3p3/4K2P/8 w - - 0 44", "d4d5", "a3e3", 12),
    ("Caso 8 (Partida 8, lance 23)", "3q1bk1/1p3p1p/3p2p1/1N1P4/P1p2P1r/3n3P/1P1Q2P1/4RRK1 b - - 0 23", "d8d7", "d3e1", 11),
]


def run_uci(commands, wait_prefix="bestmove"):
    proc = subprocess.Popen(
        [str(ENGINE)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    lines = []
    try:
        for cmd in commands:
            proc.stdin.write(cmd + "\n")
        if wait_prefix == "readyok":
            proc.stdin.write("isready\n")
        proc.stdin.flush()
        for line in proc.stdout:
            s = line.strip()
            if s:
                lines.append(s)
            if s.startswith(wait_prefix):
                break
        proc.stdin.write("quit\n")
        proc.stdin.flush()
        proc.wait(timeout=5)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    return lines


def parse_trace(lines):
    by_depth = {}
    cur_complete = {}
    last_status = None
    last_depth = None
    cur_moves = []
    for line in lines:
        if line.startswith("info string trace_iter "):
            parts = line.split()
            d = int(parts[parts.index("depth") + 1])
            status = parts[parts.index("status") + 1]
            last_depth, last_status = d, status
            cur_moves = []
            by_depth.setdefault(d, []).append((status, cur_moves))
        elif line.startswith("info string trace_move "):
            parts = line.split()
            def get(k):
                return parts[parts.index(k) + 1]
            pv = line.split(" pv ", 1)[1] if " pv " in line else ""
            rec = {
                "move": get("move"),
                "nrank": int(get("nrank")),
                "erank": int(get("erank")),
                "reqd": int(get("reqd")),
                "srchd": int(get("srchd")),
                "score": int(get("score")),
                "bound": get("bound"),
                "narrow": int(get("narrow")),
                "red": int(get("red")),
                "nodes": int(get("nodes")),
                "reply": get("reply"),
                "pv": pv,
            }
            cur_moves.append(rec)
            if last_status == "COMPLETE":
                cur_complete[last_depth] = cur_moves
    return by_depth, cur_complete


def full_window_child(fen, move, depth):
    if depth <= 0:
        out = run_uci([f"position fen {fen} moves {move}", "eval"], wait_prefix="readyok")
        for l in out:
            if "NNUE" in l:
                cp = int(l.split(":")[1].split("cp")[0].strip())
                return -cp, "-"
        return 0, "-"
    out = run_uci([
        "ucinewgame",
        f"position fen {fen} moves {move}",
        f"go depth {depth}",
    ])
    score, pv = 0, ""
    for l in out:
        if l.startswith(f"info depth {depth} ") and " score cp " in l:
            parts = l.split()
            score = -int(parts[parts.index("cp") + 1])
            pv = l.split(" pv ", 1)[1] if " pv " in l else ""
        elif l.startswith(f"info depth {depth} ") and " score mate " in l:
            parts = l.split()
            m = int(parts[parts.index("mate") + 1])
            score = -30000 if m > 0 else 30000
            pv = l.split(" pv ", 1)[1] if " pv " in l else ""
    return score, pv


def main():
    for title, fen, played, alt, max_d in CASES:
        print("=" * 90)
        print(f"{title} | jogado={played} | alt_neural={alt}")
        print(f"FEN: {fen}")
        lines = run_uci([
            "setoption name RootTrace value true",
            "ucinewgame",
            f"position fen {fen}",
            f"go depth {max_d}",
        ])
        by_depth, complete = parse_trace(lines)
        print(f"{'D':>2} | {'Líder':<6} {'Sc':>6} {'nRk':>3} | {'Alt':<6} {'Sc':>6} {'Bnd':<5} {'eRk':>3} {'nRk':>3} {'Nrw':>3} {'Red':>3} {'Reply':<6} | {'PV Líder'}")
        print("-" * 90)
        for d in sorted(complete.keys()):
            moves = complete[d]
            leader = max(moves, key=lambda r: (r["bound"] == "EXACT", r["score"]))
            # Actually leader in PVS is the last EXACT move (strictly raised alpha)
            exacts = [r for r in moves if r["bound"] == "EXACT"]
            if exacts:
                leader = exacts[-1]
            alt_r = next((r for r in moves if r["move"] == alt), None)
            if alt_r:
                print(
                    f"{d:>2} | {leader['move']:<6} {leader['score']:>6} {leader['nrank']:>3} | "
                    f"{alt_r['move']:<6} {alt_r['score']:>6} {alt_r['bound']:<5} {alt_r['erank']:>3} {alt_r['nrank']:>3} "
                    f"{alt_r['narrow']:>3} {alt_r['red']:>3} {alt_r['reply']:<6} | {leader['pv'][:42]}"
                )
        # Full-window isolated child check at d=6,8,10 for alt vs final leader
        final_exacts = [r for r in complete[max_d] if r["bound"] == "EXACT"]
        final_leader = final_exacts[-1]["move"] if final_exacts else played
        print(f"\nComparação isolada em janela completa (tabela limpa) para {alt} vs {final_leader}:")
        for d in (1, 4, 6, 8, 10):
            if d > max_d:
                continue
            s_alt, pv_alt = full_window_child(fen, alt, d - 1)
            s_lead, pv_lead = full_window_child(fen, final_leader, d - 1)
            print(f"  d={d:2d}: {alt} = {s_alt:+5d} cp ({pv_alt[:35]}) | {final_leader} = {s_lead:+5d} cp ({pv_lead[:35]})")


if __name__ == "__main__":
    main()
