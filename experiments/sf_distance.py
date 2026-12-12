#!/usr/bin/env python3
"""Mede a distância real do Conexo até o Stockfish 16 PLENO (sem UCI_LimitStrength) via vantagem de tempo.

Exemplo:
  python3 experiments/sf_distance.py --base-tc 8+0.08 --ratios 8 16 32 --pairs 12 --concurrency 3

Se fastchess + livro UHO estiverem instalados em tools/, executa em paralelo via fastchess
(muito mais rápido, com estatística pentanomial e IC95 real). Caso contrário, usa fallback sequencial.
"""
import argparse
import math
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
FASTCHESS = ROOT / "tools/fastchess/fastchess"
BOOK = ROOT / "tools/books/UHO_Lichess_4852_v1.epd"


def fmt_tc(base_s: float, inc_s: float) -> str:
    return f"{base_s:.4g}+{inc_s:.4g}"


def run_fastchess_ratio(engine: Path, sf: Path, base_s: float, inc_s: float, ratio: float,
                        pairs: int, threads: int, hash_mb: int, concurrency: int, pgn_dir: Path):
    sf_base = max(0.05, base_s / ratio)
    sf_inc = max(0.001, inc_s / ratio)
    c_tc = fmt_tc(base_s, inc_s)
    s_tc = fmt_tc(sf_base, sf_inc)
    pgn = pgn_dir / f"sf_full_odds_{ratio:g}x.pgn"
    cmd = [
        str(FASTCHESS),
        "-engine", f"cmd={engine}", "args=--cnx5", "name=Conexo_5", f"tc={c_tc}",
        "-engine", f"cmd={sf}", "name=Stockfish_16_Full", f"tc={s_tc}",
        "-each", f"option.Threads={threads}", f"option.Hash={hash_mb}",
        "-openings", f"file={BOOK}", "format=epd", "order=random",
        "-rounds", str(pairs), "-games", "2", "-repeat",
        "-concurrency", str(concurrency),
        "-recover", "-ratinginterval", str(max(2, pairs // 4)),
        "-pgnout", f"file={pgn}",
    ]
    print(f"\n=== Vantagem {ratio:g}x: Conexo ({c_tc}) vs Stockfish 16 PLENO ({s_tc}) | {pairs*2} partidas ===", flush=True)
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    out = proc.stdout
    for ln in out.splitlines():
        if any(k in ln for k in ("Score of ", "Elo difference:", "Ptnml(", "Finished match")):
            print(" ", ln, flush=True)
    if proc.returncode != 0:
        print(out[-1500:], flush=True)
        raise RuntimeError(f"fastchess falhou com código {proc.returncode}")

    # Parse score & Elo
    m_score = re.search(r"Score of Conexo_5 vs Stockfish_16_Full:\s*(\d+)\s*-\s*(\d+)\s*-\s*(\d+)\s*\[([0-9.]+)\]", out)
    m_elo = re.search(r"Elo difference:\s*([+-]?[0-9.]+|inf|-inf)\s*\+/-\s*([0-9.]+|nan|inf)", out)
    if m_score:
        w, l, d, pct = int(m_score.group(1)), int(m_score.group(2)), int(m_score.group(3)), float(m_score.group(4))
        elo_s = f"{m_elo.group(1)} +/- {m_elo.group(2)}" if m_elo else "n/a"
        # Regra empírica clássica: ~70-85 Elo por dobramento de tempo nesta faixa de blitz/rápido
        est_gap_lo = 70.0 * math.log2(ratio) - (float(m_elo.group(1)) if (m_elo and m_elo.group(1) not in ("inf", "-inf")) else 0.0)
        est_gap_hi = 85.0 * math.log2(ratio) - (float(m_elo.group(1)) if (m_elo and m_elo.group(1) not in ("inf", "-inf")) else 0.0)
        return dict(ratio=ratio, c_tc=c_tc, s_tc=s_tc, w=w, d=d, l=l, pct=100.0 * pct,
                    elo=elo_s, gap_lo=est_gap_lo, gap_hi=est_gap_hi, pgn=pgn)
    return dict(ratio=ratio, c_tc=c_tc, s_tc=s_tc, w=0, d=0, l=0, pct=0.0, elo="n/a",
                gap_lo=0.0, gap_hi=0.0, pgn=pgn)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--engine", type=Path, default=ROOT / "conexo")
    ap.add_argument("--sf", type=Path, default=Path("/usr/games/stockfish"))
    ap.add_argument("--base-tc", type=str, default="8+0.08", help="Relógio do Conexo (BASE+INC em segundos)")
    ap.add_argument("--ratios", type=float, nargs="+", default=[8.0, 16.0, 32.0],
                    help="Fatores de vantagem de tempo sobre o Stockfish pleno")
    ap.add_argument("--pairs", type=int, default=12, help="Pares de aberturas (x2 partidas por fator)")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--hash", type=int, default=32)
    ap.add_argument("--concurrency", type=int, default=3)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "experiments/sf_distance")
    args = ap.parse_args()

    if not FASTCHESS.is_file() or not BOOK.is_file():
        print(f"ERRO: instale fastchess ({FASTCHESS}) e livro UHO ({BOOK}) primeiro.", file=sys.stderr)
        sys.exit(1)

    base_s, inc_s = map(float, args.base_tc.split("+", 1))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in args.ratios:
        rows.append(run_fastchess_ratio(
            args.engine, args.sf, base_s, inc_s, r, args.pairs,
            args.threads, args.hash, args.concurrency, args.out_dir,
        ))

    print("\n" + "=" * 78)
    print(f"RESUMO — Distância Real: Conexo 5.0 ({args.base_tc}, T={args.threads}) vs Stockfish 16 PLENO")
    print("=" * 78)
    print(f"{'Vantagem':>9s} | {'Relógio SF':>12s} | {'Placar (+ = -)':>16s} | {'%':>6s} | {'Elo local':>15s} | {'Gap est. SF pleno':>18s}")
    print("-" * 78)
    for x in rows:
        rec = f"+{x['w']} ={x['d']} -{x['l']}"
        gap = f"~{x['gap_lo']:.0f} a {x['gap_hi']:.0f} Elo"
        print(f"{x['ratio']:>8g}x | {x['s_tc']:>12s} | {rec:>16s} | {x['pct']:5.1f}% | {x['elo']:>15s} | {gap:>18s}")
    print("=" * 78)


if __name__ == "__main__":
    main()
