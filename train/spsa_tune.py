#!/usr/bin/env python3
"""
Conexo — Sintonizador SPSA (Simultaneous Perturbation Stochastic Approximation)
via fastchess + livro UHO (Stockfish).

Ajusta automaticamente os parâmetros numéricos de busca/poda expostos por
`./conexo_tune` (compilado com `make tune` / `-DTUNE_PARAMS`) usando partidas
pareadas de auto-jogo (θ+ vs θ-) com o cronograma clássico de Spall / Fishtest.

Exemplos:
  # Piloto rápido (4 iterações)
  python3 train/spsa_tune.py --iterations 4 --games-per-iter 16 --tc 2+0.02

  # Sessão noturna (margens do Conexo 6.0, ~7h)
  python3 train/spsa_tune.py --preset margins --iterations 800 --games-per-iter 32 --tc 3+0.03 --minutes 420

  # Sessão noturna recalibrando margens no regime de podas profundas
  python3 train/spsa_tune.py --preset deep --iterations 800 --games-per-iter 32 --tc 3+0.03 --minutes 420

  # Retomar sessão interrompida e imprimir snippet C++ / flags UCI
  python3 train/spsa_tune.py --resume --state experiments/spsa_state.json
  python3 train/spsa_tune.py --print-only --state experiments/spsa_state.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple


ROOT = Path(__file__).resolve().parent.parent
FASTCHESS = ROOT / "tools" / "fastchess" / "fastchess"
BOOK = ROOT / "tools" / "books" / "UHO_Lichess_4852_v1.epd"
DEFAULT_BIN = ROOT / "conexo_tune"


@dataclass(frozen=True)
class ParamSpec:
    uci: str          # Nome da opção UCI (ex.: TuneRfpMargin)
    cpp: str          # Campo em SearchParams (ex.: rfp_margin)
    default: float    # Valor padrão Conexo 6.0
    lo: int
    hi: int
    c_end: float      # Perturbação final desejada (escala SPSA)


# Tabela completa alinhada 1:1 com SearchParams (src/search.h) e TuneTable (src/uci.cpp).
ALL_SPECS: Dict[str, ParamSpec] = {
    s.uci: s
    for s in [
        ParamSpec("TuneRfpDepth", "rfp_depth", 6, 3, 10, 0.7),
        ParamSpec("TuneRfpMargin", "rfp_margin", 85, 40, 150, 8.0),
        ParamSpec("TuneRazorDepth", "razor_depth", 3, 0, 5, 0.6),
        ParamSpec("TuneRazorBase", "razor_base", 260, 100, 500, 28.0),
        ParamSpec("TuneRazorMult", "razor_mult", 180, 60, 350, 22.0),
        ParamSpec("TuneNmpBase", "nmp_base", 3, 2, 5, 0.6),
        ParamSpec("TuneNmpDiv", "nmp_div", 4, 2, 8, 0.7),
        ParamSpec("TuneNmpEvalDiv", "nmp_eval_div", 200, 80, 400, 22.0),
        ParamSpec("TuneProbcutMargin", "probcut_margin", 200, 100, 350, 22.0),
        ParamSpec("TuneSingularDepth", "singular_depth", 8, 5, 12, 0.7),
        ParamSpec("TuneSingularMult", "singular_mult", 20, 10, 40, 3.0),
        ParamSpec("TuneDoubleExtMargin", "double_ext_margin", 25, 5, 80, 5.0),
        ParamSpec("TuneLmpDepth", "lmp_depth", 3, 2, 8, 0.7),
        ParamSpec("TuneLmpBase", "lmp_base", 3, 1, 10, 0.8),
        ParamSpec("TuneLmpMult", "lmp_mult", 4, 1, 8, 0.7),
        ParamSpec("TuneLmpQuad", "lmp_quad", 0, 0, 25, 1.5),
        ParamSpec("TuneFpDepth", "fp_depth", 2, 1, 8, 0.7),
        ParamSpec("TuneFpBase", "fp_base", 0, 0, 250, 18.0),
        ParamSpec("TuneFpMargin", "fp_margin", 120, 50, 220, 14.0),
        ParamSpec("TuneHistPruneDepth", "hist_prune_depth", 4, 2, 7, 0.7),
        ParamSpec("TuneHistPruneMult", "hist_prune_mult", 2400, 800, 5000, 260.0),
        ParamSpec("TuneSeePruneDepth", "see_prune_depth", 6, 3, 9, 0.7),
        ParamSpec("TuneSeeQuiet", "see_quiet", 50, 20, 120, 8.0),
        ParamSpec("TuneSeeCap", "see_cap", 100, 40, 200, 12.0),
        ParamSpec("TuneLmrBase", "lmr_base", 75, 20, 150, 8.0),
        ParamSpec("TuneLmrDiv", "lmr_div", 225, 130, 360, 15.0),
        ParamSpec("TuneHistLmrDiv", "hist_lmr_div", 11000, 4000, 22000, 1100.0),
        ParamSpec("TuneCorrDiv", "corr_div", 480, 200, 900, 40.0),
        ParamSpec("TuneAspDelta", "asp_delta", 20, 8, 45, 3.0),
        ParamSpec("TuneHistBonusMax", "hist_bonus_max", 400, 200, 800, 35.0),
    ]
}

PRESETS: Dict[str, Tuple[List[str], Dict[str, int], Dict[str, float]]] = {
    # 18 margens e divisores contínuos mantendo as profundidades exatas do Conexo 6.0
    "margins": (
        [
            "TuneRfpMargin",
            "TuneRazorBase",
            "TuneRazorMult",
            "TuneNmpEvalDiv",
            "TuneProbcutMargin",
            "TuneSingularMult",
            "TuneDoubleExtMargin",
            "TuneLmpBase",
            "TuneLmpMult",
            "TuneFpBase",
            "TuneFpMargin",
            "TuneHistPruneMult",
            "TuneSeeQuiet",
            "TuneSeeCap",
            "TuneLmrBase",
            "TuneLmrDiv",
            "TuneHistLmrDiv",
            "TuneCorrDiv",
            "TuneAspDelta",
            "TuneHistBonusMax",
        ],
        {},  # sem parâmetros fixados fora do padrão
        {},  # sem overrides iniciais
    ),
    # Regime de podas profundas (estilo Stockfish): fixa profundidades maiores + LMP quadrático
    # e calibra conjuntamente todas as 20 margens contínuas via SPSA.
    "deep": (
        [
            "TuneRfpMargin",
            "TuneRazorBase",
            "TuneRazorMult",
            "TuneNmpEvalDiv",
            "TuneProbcutMargin",
            "TuneSingularMult",
            "TuneDoubleExtMargin",
            "TuneLmpBase",
            "TuneLmpQuad",
            "TuneFpBase",
            "TuneFpMargin",
            "TuneHistPruneMult",
            "TuneSeeQuiet",
            "TuneSeeCap",
            "TuneLmrBase",
            "TuneLmrDiv",
            "TuneHistLmrDiv",
            "TuneCorrDiv",
            "TuneAspDelta",
            "TuneHistBonusMax",
        ],
        {
            "TuneRfpDepth": 8,
            "TuneSingularDepth": 6,
            "TuneLmpDepth": 6,
            "TuneFpDepth": 6,
            "TuneHistPruneDepth": 5,
        },
        {
            "TuneLmpQuad": 10.0,
            "TuneFpBase": 90.0,
            "TuneFpMargin": 85.0,
            "TuneRfpMargin": 75.0,
        },
    ),
    # Todos os parâmetros contínuos + limites de profundidade
    "all": (
        [k for k in ALL_SPECS.keys() if k != "TuneLmpQuad"],
        {},
        {},
    ),
}


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def parse_pgn_results(pgn_path: Path, plus_name: str = "theta_plus") -> Tuple[int, int, int, int]:
    """Lê vitórias, empates, derrotas e flags de `plus_name` direto do PGN."""
    wins = draws = losses = timeouts = 0
    if not pgn_path.exists():
        return wins, draws, losses, timeouts

    white = ""
    black = ""
    result = ""
    term = ""

    def commit():
        nonlocal wins, draws, losses, timeouts
        if not result or result == "*":
            return
        if result == "1/2-1/2":
            draws += 1
        elif result == "1-0":
            if white == plus_name:
                wins += 1
            elif black == plus_name:
                losses += 1
        elif result == "0-1":
            if black == plus_name:
                wins += 1
            elif white == plus_name:
                losses += 1
        if "time forfeit" in term.lower():
            timeouts += 1

    with pgn_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("[Event "):
                commit()
                white = black = result = term = ""
            elif line.startswith("[White "):
                m = re.search(r'"([^"]*)"', line)
                if m:
                    white = m.group(1)
            elif line.startswith("[Black "):
                m = re.search(r'"([^"]*)"', line)
                if m:
                    black = m.group(1)
            elif line.startswith("[Result "):
                m = re.search(r'"([^"]*)"', line)
                if m:
                    result = m.group(1)
            elif line.startswith("[Termination "):
                m = re.search(r'"([^"]*)"', line)
                if m:
                    term = m.group(1)
        commit()
    return wins, draws, losses, timeouts


def run_match(
    binary: Path,
    plus_opts: Dict[str, int],
    minus_opts: Dict[str, int],
    fixed_opts: Dict[str, int],
    games: int,
    tc: str,
    concurrency: int,
    threads: int,
    hash_mb: int,
) -> Tuple[int, int, int, int]:
    rounds = max(1, games // 2)
    with tempfile.TemporaryDirectory(prefix="conexo_spsa_") as tmpdir:
        pgn_path = Path(tmpdir) / "iter.pgn"
        cmd = [str(FASTCHESS)]

        # Engine theta_plus
        cmd += ["-engine", f"cmd={binary}", "args=--cnx6", "name=theta_plus"]
        for k, v in fixed_opts.items():
            cmd.append(f"option.{k}={v}")
        for k, v in plus_opts.items():
            cmd.append(f"option.{k}={v}")

        # Engine theta_minus
        cmd += ["-engine", f"cmd={binary}", "args=--cnx6", "name=theta_minus"]
        for k, v in fixed_opts.items():
            cmd.append(f"option.{k}={v}")
        for k, v in minus_opts.items():
            cmd.append(f"option.{k}={v}")

        cmd += [
            "-each",
            f"tc={tc}",
            f"option.Threads={threads}",
            f"option.Hash={hash_mb}",
            "-openings",
            f"file={BOOK}",
            "format=epd",
            "order=random",
            "-rounds",
            str(rounds),
            "-games",
            "2",
            "-repeat",
            "-concurrency",
            str(concurrency),
            "-recover",
            "-pgnout",
            f"file={pgn_path}",
        ]

        proc = subprocess.run(
            cmd,
            cwd=tmpdir,  # evita poluir o repositório com config.json do fastchess
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        w, d, l, to = parse_pgn_results(pgn_path, "theta_plus")
        if w + d + l == 0:
            tail = "\n".join(proc.stdout.splitlines()[-25:])
            raise RuntimeError(f"fastchess não gerou partidas (rc={proc.returncode}):\n{tail}")
        return w, d, l, to


def round_pair(val: float, c_k: float, delta: int, lo: int, hi: int) -> Tuple[int, int]:
    """Calcula par inteiro (plus, minus) garantindo que não colapsem quando c_k >= 0.5."""
    p = int(round(clamp(val + c_k * delta, lo, hi)))
    m = int(round(clamp(val - c_k * delta, lo, hi)))
    if p == m and c_k >= 0.5 and hi > lo:
        if delta > 0:
            if p < hi:
                p += 1
            elif m > lo:
                m -= 1
        else:
            if m < hi:
                m += 1
            elif p > lo:
                p -= 1
    return p, m


def format_outputs(theta: Dict[str, float], fixed: Dict[str, int]) -> Tuple[str, str]:
    merged: Dict[str, int] = {k: int(round(s.default)) for k, s in ALL_SPECS.items()}
    for k, v in fixed.items():
        merged[k] = int(v)
    for k, v in theta.items():
        s = ALL_SPECS[k]
        merged[k] = int(round(clamp(v, s.lo, s.hi)))

    # Snippet C++ pronto para colar em src/search.h
    cpp_lines = ["struct SearchParams {"]
    uci_flags: List[str] = []
    for k, s in ALL_SPECS.items():
        val = merged[k]
        diff = val - int(round(s.default))
        tag = f"  // Conexo 6.0: {int(round(s.default))} ({diff:+d})" if diff != 0 else ""
        cpp_lines.append(f"    int {s.cpp} = {val};{tag}")
        if diff != 0:
            uci_flags.append(f"option.{k}={val}")
    cpp_lines.append("};")
    return "\n".join(cpp_lines), " ".join(uci_flags)


def parse_fixed_arg(raw: str) -> Dict[str, int]:
    out: Dict[str, int] = {}
    if not raw.strip():
        return out
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Formato inválido em --fixed: {item!r} (esperado Nome=Valor)")
        k, v = item.split("=", 1)
        k = k.strip()
        if k not in ALL_SPECS:
            raise ValueError(f"Parâmetro desconhecido em --fixed: {k!r}")
        s = ALL_SPECS[k]
        out[k] = int(clamp(int(v.strip()), s.lo, s.hi))
    return out


def save_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def main() -> int:
    ap = argparse.ArgumentParser(description="Sintonizador SPSA do Conexo via fastchess + UHO")
    ap.add_argument("--bin", type=Path, default=DEFAULT_BIN, help="Binário compilado com make tune (conexo_tune)")
    ap.add_argument("--preset", choices=list(PRESETS.keys()), default="margins", help="Conjunto de parâmetros")
    ap.add_argument("--fixed", type=str, default="", help="Parâmetros fixados: Ex. TuneSingularDepth=6,TuneRfpDepth=8")
    ap.add_argument("--iterations", type=int, default=500, help="Total de iterações SPSA (alvo do cronograma)")
    ap.add_argument("--games-per-iter", type=int, default=16, help="Partidas por iteração (par; padrão 16 = 8 pares)")
    ap.add_argument("--tc", type=str, default="2+0.02", help="Controle de tempo (padrão 2+0.02)")
    ap.add_argument("--concurrency", type=int, default=3, help="Partidas simultâneas no fastchess")
    ap.add_argument("--threads", type=int, default=1, help="Threads por engine")
    ap.add_argument("--hash", type=int, default=16, help="Hash em MiB por engine")
    ap.add_argument("--r-end", type=float, default=0.0, help="Taxa r_end Fishtest (0 = automático por orçamento)")
    ap.add_argument("--alpha", type=float, default=0.602, help="Expoente alpha de Spall (padrão 0.602)")
    ap.add_argument("--gamma", type=float, default=0.101, help="Expoente gamma de Spall (padrão 0.101)")
    ap.add_argument("--minutes", type=float, default=0.0, help="Limite opcional de tempo em minutos (0 = ilimitado)")
    ap.add_argument("--seed", type=int, default=20261216, help="Semente aleatória")
    ap.add_argument("--state", type=Path, default=ROOT / "experiments" / "spsa_state.json", help="Arquivo de checkpoint")
    ap.add_argument("--resume", action="store_true", help="Retoma do arquivo --state se existir")
    ap.add_argument("--print-only", action="store_true", help="Apenas exibe os parâmetros atuais do --state e sai")
    args = ap.parse_args()

    if args.print_only:
        if not args.state.exists():
            print(f"ERRO: estado não encontrado em {args.state}", file=sys.stderr)
            return 1
        st = json.loads(args.state.read_text(encoding="utf-8"))
        cpp, flags = format_outputs(st["theta"], st.get("fixed", {}))
        print(f"# SPSA estado: iter {st['iter']}/{st['total_iters']} ({st['total_games']} partidas)")
        print("\n--- SearchParams (src/search.h) ---")
        print(cpp)
        print("\n--- EXTRA_NEW (run_sprt.sh) ---")
        print(flags)
        return 0

    if not FASTCHESS.exists():
        print(f"ERRO: fastchess não encontrado em {FASTCHESS}", file=sys.stderr)
        return 1
    if not BOOK.exists():
        print(f"ERRO: livro UHO não encontrado em {BOOK}", file=sys.stderr)
        return 1
    if not args.bin.exists():
        print(f"ERRO: binário de tuning não encontrado em {args.bin} (rode `make tune`)", file=sys.stderr)
        return 1

    user_fixed = parse_fixed_arg(args.fixed)

    if args.resume and args.state.exists():
        state = json.loads(args.state.read_text(encoding="utf-8"))
        active_names: List[str] = list(state["active"])
        fixed: Dict[str, int] = {k: int(v) for k, v in state.get("fixed", {}).items()}
        theta: Dict[str, float] = {k: float(v) for k, v in state["theta"].items()}
        start_iter = int(state["iter"])
        total_iters = max(int(state["total_iters"]), args.iterations)
        total_games = int(state.get("total_games", 0))
        total_timeouts = int(state.get("total_timeouts", 0))
        rng = random.Random(args.seed + start_iter * 1009)
        print(f"[SPSA] Retomando {args.state}: iter {start_iter}/{total_iters} ({total_games} partidas)")
    else:
        preset_active, preset_fixed, preset_init = PRESETS[args.preset]
        fixed = dict(preset_fixed)
        fixed.update(user_fixed)
        active_names = [k for k in preset_active if k not in fixed]
        theta = {}
        for k in active_names:
            theta[k] = float(preset_init.get(k, ALL_SPECS[k].default))
        start_iter = 0
        total_iters = args.iterations
        total_games = 0
        total_timeouts = 0
        rng = random.Random(args.seed)

    if args.games_per_iter < 2 or args.games_per_iter % 2 != 0:
        print("ERRO: --games-per-iter deve ser par e >= 2", file=sys.stderr)
        return 1

    budget_games = max(1, total_iters * args.games_per_iter)
    r_end = args.r_end if args.r_end > 0.0 else clamp(0.002 * ((32000.0 / budget_games) ** 0.35), 0.0015, 0.008)
    A = 0.1 * total_iters

    stop_requested = False

    def handle_sig(signum, _frame):
        nonlocal stop_requested
        stop_requested = True
        print(f"\n[SPSA] Sinal {signum} recebido — finalizando após a iteração atual e salvando checkpoint...", flush=True)

    signal.signal(signal.SIGINT, handle_sig)
    signal.signal(signal.SIGTERM, handle_sig)

    print("========================================================================", flush=True)
    print(f"Conexo SPSA Tuner ({args.preset})", flush=True)
    print(f"  Binário     : {args.bin}", flush=True)
    print(f"  Parâmetros  : {len(active_names)} ativos | {len(fixed)} fixados ({fixed})", flush=True)
    print(f"  Orçamento   : iters {start_iter} -> {total_iters} x {args.games_per_iter} jogos ({args.tc}, conc={args.concurrency})", flush=True)
    print(f"  Schedule    : alpha={args.alpha}, gamma={args.gamma}, A={A:.1f}, r_end={r_end:.5f}", flush=True)
    print(f"  Checkpoint  : {args.state}", flush=True)
    if args.minutes > 0:
        print(f"  Limite tempo: {args.minutes:.1f} min", flush=True)
    print("========================================================================", flush=True)

    t0 = time.monotonic()
    for it in range(start_iter + 1, total_iters + 1):
        if stop_requested:
            break
        if args.minutes > 0 and (time.monotonic() - t0) / 60.0 >= args.minutes:
            print(f"[SPSA] Limite de {args.minutes:.1f} min atingido antes da iter {it}.", flush=True)
            break

        it_t0 = time.monotonic()
        c_factor = min(2.5, (total_iters / float(it)) ** args.gamma)
        a_factor = ((A + total_iters) / (A + it)) ** args.alpha

        deltas: Dict[str, int] = {}
        plus_opts: Dict[str, int] = {}
        minus_opts: Dict[str, int] = {}
        c_vals: Dict[str, float] = {}

        for k in active_names:
            s = ALL_SPECS[k]
            d_sign = 1 if rng.random() < 0.5 else -1
            c_k = s.c_end * c_factor
            p_val, m_val = round_pair(theta[k], c_k, d_sign, s.lo, s.hi)
            deltas[k] = d_sign
            c_vals[k] = c_k
            plus_opts[k] = p_val
            minus_opts[k] = m_val

        w, d, l, to = run_match(
            binary=args.bin,
            plus_opts=plus_opts,
            minus_opts=minus_opts,
            fixed_opts=fixed,
            games=args.games_per_iter,
            tc=args.tc,
            concurrency=args.concurrency,
            threads=args.threads,
            hash_mb=args.hash,
        )
        net = w - l
        played = w + d + l
        total_games += played
        total_timeouts += to

        # Atualização Spall / Fishtest:
        #   a_k / c_k = (r_end * c_end^2 * a_factor) / (c_end * c_factor) = r_end * c_end * (a_factor / c_factor)
        if net != 0:
            step_scale = r_end * (a_factor / c_factor) * net
            for k in active_names:
                s = ALL_SPECS[k]
                theta[k] = clamp(theta[k] + step_scale * s.c_end * deltas[k], float(s.lo), float(s.hi))

        it_dt = time.monotonic() - it_t0
        elapsed_min = (time.monotonic() - t0) / 60.0

        # Top 4 parâmetros que mais se afastaram do padrão Conexo 6.0 (normalizado por c_end)
        movers = sorted(
            active_names,
            key=lambda k: abs(theta[k] - ALL_SPECS[k].default) / max(1e-6, ALL_SPECS[k].c_end),
            reverse=True,
        )[:4]
        movers_str = " ".join(f"{k.replace('Tune', '')}={theta[k]:.1f}" for k in movers)
        print(
            f"[iter {it:4d}/{total_iters}] +{w:2d} ={d:2d} -{l:2d} (net {net:+3d}, to={to}) "
            f"| {it_dt:4.1f}s | {total_games:6d}g | {elapsed_min:5.1f}m | {movers_str}",
            flush=True,
        )

        # Salva checkpoint seguro após toda iteração
        state_out = {
            "preset": args.preset,
            "iter": it,
            "total_iters": total_iters,
            "games_per_iter": args.games_per_iter,
            "tc": args.tc,
            "total_games": total_games,
            "total_timeouts": total_timeouts,
            "alpha": args.alpha,
            "gamma": args.gamma,
            "r_end": r_end,
            "active": active_names,
            "fixed": fixed,
            "theta": theta,
            "rounded": {k: int(round(clamp(v, ALL_SPECS[k].lo, ALL_SPECS[k].hi))) for k, v in theta.items()},
        }
        save_state(args.state, state_out)

    cpp, flags = format_outputs(theta, fixed)
    print("\n========================================================================", flush=True)
    print(f"[SPSA] Encerrado: {total_games} partidas acumuladas (timeouts={total_timeouts}).", flush=True)
    print("\n--- SearchParams sugerido (src/search.h) ---", flush=True)
    print(cpp, flush=True)
    print("\n--- Validação SPRT imediata contra Conexo 6.0 (mesmo binário = mesmo NPS) ---", flush=True)
    print(
        f'EXTRA_NEW="{flags}" bash experiments/run_sprt.sh ./conexo_tune ./conexo_tune 5+0.05 0 5 3',
        flush=True,
    )
    print("========================================================================", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
