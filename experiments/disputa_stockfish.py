#!/usr/bin/env python3
"""Disputa Conexo × Stockfish: mede a força do Conexo contra um adversário de força conhecida.

Uso (na pasta Conexo; o python-chess está no ambiente do Rizoma):
  ../Rizoma/.venv/bin/python experiments/disputa_stockfish.py                   # Elo 3000, 100 partidas, 30+0.3
  ../Rizoma/.venv/bin/python experiments/disputa_stockfish.py --elo 2700        # outro nível
  ../Rizoma/.venv/bin/python experiments/disputa_stockfish.py --elo 0 --nos 8000  # força total, 8000 nós/lance
  ../Rizoma/.venv/bin/python experiments/disputa_stockfish.py --tc 60+0.6       # relógio da calibração do UCI_Elo
  ../Rizoma/.venv/bin/python experiments/disputa_stockfish.py --retomar experiments/disputa_stockfish_20261209_1930

Como é jogada
- O mesmo livro de 50 aberturas da disputa com o Rizoma (importado de disputa_rizoma.py), cada uma
  jogada duas vezes com as cores trocadas; a ordem depende só de --semente.
- O Stockfish joga com UCI_LimitStrength e UCI_Elo (padrão 3000). --elo 0 deixa a força total.
  Com --nos N, o Stockfish pensa N nós por lance em vez de usar o relógio (o Conexo continua no relógio).
- Os dois motores usam 1 thread e 64 MB de hash. Relógio padrão 30+0.3; quem estoura o tempo perde.
- Um motor que cai ou joga lance ilegal perde a partida (--descartar-erros para não contar).
- Partidas com mais de 400 meios-lances são declaradas empatadas.

O que sai, numa pasta experiments/disputa_stockfish_AAAAMMDD_HHMM/
- partidas.pgn, jogos.csv (permite retomar) e resumo.txt, como na disputa com o Rizoma;
- o resumo também vai para experiments/disputas_stockfish.csv.

Sobre o Elo: o intervalo de 95% usa os pares de partidas (pentanomial). O "Elo estimado" do Conexo é o
UCI_Elo do Stockfish mais a diferença medida, e só é uma indicação: o UCI_Elo foi calibrado em partidas
mais longas (60+0.6 ou 120+1, conforme a versão), ancorado na lista CCRL 40/4, e a força limitada do
Stockfish não escala com o tempo como a de um motor normal. Placar abaixo de ~10% ou acima de ~90%
mede mal: nesse caso vale repetir com um --elo mais próximo do Conexo.
"""
import argparse
import csv
import datetime
import os
import random
import sys
import time

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from disputa_rizoma import (OPENINGS, MAX_PLIES, GRACE, EngineFailure, check_openings, elo, open_engine,  # noqa: E402
                            parse_options, statistics, chess)
import chess.engine  # noqa: E402
import chess.pgn  # noqa: E402

CONEXO_DIR = os.path.dirname(HERE)
DEFAULT_CONEXO = os.path.join(CONEXO_DIR, "iniciar_conexo.sh")
DEFAULT_STOCKFISH = "/usr/games/stockfish"
CLOCK = "relógio"

REASONS = {
    chess.Termination.CHECKMATE: "xeque-mate", chess.Termination.STALEMATE: "afogamento",
    chess.Termination.INSUFFICIENT_MATERIAL: "material insuficiente",
    chess.Termination.FIFTY_MOVES: "regra dos 50 lances", chess.Termination.SEVENTYFIVE_MOVES: "regra dos 75 lances",
    chess.Termination.THREEFOLD_REPETITION: "tripla repetição", chess.Termination.FIVEFOLD_REPETITION: "repetição",
}


def play_game(engines, limits, opening, tc, game_id):
    """engines e limits indexados por cor; limits[cor] é um chess.engine.Limit fixo ou CLOCK."""
    board = chess.Board()
    for uci in opening.split():
        board.push_uci(uci)
    clock = {chess.WHITE: tc[0], chess.BLACK: tc[0]} if tc else None
    spent = {chess.WHITE: 0.0, chess.BLACK: 0.0}
    while not board.is_game_over(claim_draw=True):
        if board.ply() >= MAX_PLIES:
            return "1/2-1/2", board, "limite de lances", spent
        side = board.turn
        on_clock = limits[side] == CLOCK
        if on_clock:
            limit = chess.engine.Limit(white_clock=clock[chess.WHITE], black_clock=clock[chess.BLACK],
                                       white_inc=tc[1], black_inc=tc[1])
        else:
            limit = limits[side]
        t0 = time.perf_counter()
        try:
            result = engines[side].play(board, limit, game=game_id)  # ucinewgame a cada partida
        except (chess.engine.EngineError, chess.engine.EngineTerminatedError, OSError) as e:
            raise EngineFailure(side, board, e) from e
        dt = time.perf_counter() - t0
        spent[side] += dt
        if on_clock:
            clock[side] -= dt
            if clock[side] < -GRACE:
                return ("0-1" if side == chess.WHITE else "1-0"), board, "tempo esgotado", spent
            clock[side] = max(clock[side], 0.0) + tc[1]
        if result.move is None or result.move not in board.legal_moves:
            raise EngineFailure(side, board, RuntimeError(f"lance ilegal {result.move}"))
        board.push(result.move)
    outcome = board.outcome(claim_draw=True)
    return board.result(claim_draw=True), board, REASONS.get(outcome.termination, outcome.termination.name), spent


def open_stockfish(path, options, target_elo):
    engine = open_engine(path, options)
    if target_elo:
        if "UCI_Elo" not in engine.options:
            engine.quit()
            sys.exit(f"{path} não tem a opção UCI_Elo; use --elo 0")
        opt = engine.options["UCI_Elo"]
        if not opt.min <= target_elo <= opt.max:
            engine.quit()
            sys.exit(f"UCI_Elo deste Stockfish vai de {opt.min} a {opt.max}; pedido {target_elo}")
        engine.configure({"UCI_LimitStrength": True, "UCI_Elo": target_elo})
    return engine


def write_pgn(path, game_no, white, black, opening_name, board, result, reason, spent, limit_text, date):
    game = chess.pgn.Game.from_board(board)
    game.headers.update({"Event": "Disputa Conexo x Stockfish", "Site": "local", "Date": date,
                         "Round": str(game_no), "White": white, "Black": black, "Result": result,
                         "Opening": opening_name, "TimeControl": limit_text, "Termination": reason,
                         "WhiteTime": f"{spent[chess.WHITE]:.1f}s", "BlackTime": f"{spent[chess.BLACK]:.1f}s"})
    with open(path, "a") as f:
        print(game, file=f, end="\n\n")


FIELDS = ["partida", "par", "abertura", "conexo_cor", "resultado", "pontos_conexo", "motivo", "meios_lances",
          "tempo_conexo", "tempo_stockfish", "erro"]


def summarize(rows, names, target_elo, limit_text, seconds, folder, args, interrupted=False):
    score, e, lo, hi, n = statistics(rows)
    w = sum(float(r["pontos_conexo"]) == 1 for r in rows)
    d = sum(float(r["pontos_conexo"]) == 0.5 for r in rows)
    l = n - w - d
    status = "  (INCOMPLETA: interrompida)" if interrupted else ""
    sf = names["stockfish"]
    lines = [f"Disputa {names['conexo']} × {sf}  ({limit_text}, {n} partidas, {seconds / 60:.0f} min){status}",
             "",
             f"Conexo: +{w} ={d} -{l}  ({100 * score:.1f}% dos pontos)",
             f"Elo do Conexo em relação ao Stockfish: {round(e):+d}  (intervalo de 95%: {round(lo):+d} a {round(hi):+d})"]
    if target_elo:
        lines.append(f"Elo estimado do Conexo (escala do UCI_Elo, só indicativo): {target_elo + round(e)}"
                     f"  ({target_elo + round(lo)} a {target_elo + round(hi)})")
    if score < 0.1 or score > 0.9:
        lines.append("  Atenção: placar extremo, a estimativa é imprecisa; repita com um --elo mais próximo.")
    for color, label in (("brancas", "de brancas"), ("pretas", "de pretas ")):
        sub = [r for r in rows if r["conexo_cor"] == color]
        if sub:
            s = sum(float(r["pontos_conexo"]) for r in sub)
            lines.append(f"  Conexo {label}: {s:.1f}/{len(sub)} ({100 * s / len(sub):.0f}%)")
    lines += ["", "Como terminaram as partidas:"]
    reasons = {}
    for r in rows:
        key = r["motivo"]
        if r["motivo"] in ("xeque-mate", "tempo esgotado", "erro do motor"):
            winner = "Conexo" if float(r["pontos_conexo"]) == 1 else "Stockfish"
            key = f"{r['motivo']} (vitória do {winner})"
        reasons[key] = reasons.get(key, 0) + 1
    for key, count in sorted(reasons.items(), key=lambda kv: -kv[1]):
        lines.append(f"  {count:3}  {key}")
    plies = [int(r["meios_lances"]) for r in rows]
    book = {name: len(line.split()) for name, line in OPENINGS}
    played = max(1, sum(int(r["meios_lances"]) - book.get(r["abertura"], 0) for r in rows) / 2)
    t_c = sum(float(r["tempo_conexo"]) for r in rows) / played
    t_s = sum(float(r["tempo_stockfish"]) for r in rows) / played
    lines += ["", f"Duração média: {sum(plies) / n / 2:.0f} lances",
              f"Tempo médio por lance: Conexo {t_c:.2f} s, Stockfish {t_s:.2f} s"]
    by_opening = {}
    for r in rows:
        by_opening.setdefault(r["abertura"], []).append(float(r["pontos_conexo"]))
    best = sorted(by_opening.items(), key=lambda kv: -sum(kv[1]) / len(kv[1]))[:5]
    lines += ["", "Aberturas em que o Conexo foi melhor (pontos do Conexo):"]
    lines += [f"  {sum(v):.1f}/{len(v)}  {k}" for k, v in best]
    text = "\n".join(lines)
    with open(os.path.join(folder, "resumo.txt"), "w") as f:
        f.write(text + "\n")
    print("\n" + text)
    summary_csv = os.path.join(HERE, "disputas_stockfish.csv")
    new = not os.path.exists(summary_csv)
    with open(summary_csv, "a", newline="") as f:
        out = csv.writer(f)
        if new:
            out.writerow(["data", "conexo", "stockfish", "uci_elo", "opcoes_conexo", "opcoes_stockfish", "limite",
                          "partidas", "vitorias", "empates", "derrotas", "pontos_pct", "elo_diferenca",
                          "elo_min", "elo_max", "elo_estimado", "pasta"])
        out.writerow([datetime.datetime.now().isoformat(timespec="seconds"), names["conexo"], sf,
                      target_elo or "total", " ".join(args.opt_conexo or []), " ".join(args.opt_stockfish or []),
                      limit_text + (" (interrompida)" if interrupted else ""), n, w, d, l, f"{100 * score:.1f}",
                      round(e), round(lo), round(hi), (target_elo + round(e)) if target_elo else "",
                      os.path.relpath(folder, CONEXO_DIR)])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--conexo", default=DEFAULT_CONEXO, help="executável do Conexo (padrão: iniciar_conexo.sh)")
    ap.add_argument("--stockfish", default=DEFAULT_STOCKFISH, help="executável do Stockfish")
    ap.add_argument("--elo", type=int, default=3000, help="UCI_Elo do Stockfish (0 = força total)")
    ap.add_argument("--nos", type=int, default=0, help="nós por lance do Stockfish, em vez do relógio")
    ap.add_argument("--partidas", type=int, default=100, help="número de partidas (par; 100 = 50 aberturas)")
    ap.add_argument("--tc", default="30+0.3", help="relógio por partida, BASE+INCREMENTO em segundos")
    ap.add_argument("--movetime", type=int, default=0, help="milissegundos por lance (substitui o relógio)")
    ap.add_argument("--semente", type=int, default=1, help="ordem das aberturas")
    ap.add_argument("--opt-conexo", action="append", help="opção UCI do Conexo, NOME=VALOR (pode repetir)")
    ap.add_argument("--opt-stockfish", action="append", help="opção UCI do Stockfish, NOME=VALOR (pode repetir)")
    ap.add_argument("--descartar-erros", action="store_true",
                    help="não contar partidas em que um motor caiu (padrão: quem cai perde)")
    ap.add_argument("--retomar", help="pasta de uma disputa interrompida, para continuar de onde parou")
    args = ap.parse_args()

    check_openings()
    for path in (args.conexo, args.stockfish):
        if not os.access(path, os.X_OK):
            sys.exit(f"não encontrei o executável {path}")
    if args.partidas % 2:
        args.partidas += 1
    tc = None
    if args.movetime:
        conexo_limit = chess.engine.Limit(time=args.movetime / 1000)
        limit_text = f"{args.movetime} ms por lance"
    else:
        base, _, inc = args.tc.partition("+")
        tc = (float(base), float(inc or 0))
        conexo_limit, limit_text = CLOCK, f"relógio {args.tc}"
    if args.nos:
        sf_limit = chess.engine.Limit(nodes=args.nos)
        limit_text = f"Conexo {limit_text}, Stockfish {args.nos} nós"
    else:
        sf_limit = conexo_limit

    order = list(range(len(OPENINGS)))
    random.Random(args.semente).shuffle(order)
    schedule = []
    for g in range(args.partidas):
        pair = g // 2
        schedule.append((g + 1, pair + 1, OPENINGS[order[pair % len(OPENINGS)]], g % 2 == 0))

    if args.retomar:
        folder = args.retomar
        with open(os.path.join(folder, "jogos.csv")) as f:
            rows = list(csv.DictReader(f))
        print(f"retomando: {len(rows)} partidas já jogadas em {folder}")
    else:
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
        folder = os.path.join(HERE, f"disputa_stockfish_{stamp}")
        k = 2
        while os.path.exists(folder):  # duas disputas no mesmo minuto
            folder = os.path.join(HERE, f"disputa_stockfish_{stamp}_{k}")
            k += 1
        os.makedirs(folder)
        rows = []
        with open(os.path.join(folder, "jogos.csv"), "w", newline="") as f:
            csv.DictWriter(f, FIELDS).writeheader()
    done = {int(r["partida"]) for r in rows}

    opts_c, opts_s = parse_options(args.opt_conexo), parse_options(args.opt_stockfish)

    def start():
        sf = open_stockfish(args.stockfish, opts_s, args.elo)  # primeiro: valida o Elo antes de abrir o Conexo
        return open_engine(args.conexo, opts_c), sf

    conexo, stockfish = start()
    sf_name = stockfish.id.get("name", "Stockfish")
    names = {"conexo": conexo.id.get("name", "Conexo"),
             "stockfish": f"{sf_name} (Elo {args.elo})" if args.elo else sf_name}
    print(f"{names['conexo']} × {names['stockfish']}: {args.partidas} partidas, {limit_text}. Resultados em {folder}")
    date = datetime.date.today().strftime("%Y.%m.%d")
    t_start = time.time()
    interrupted = False
    try:
        for game_no, pair, (opening_name, opening), conexo_white in schedule:
            if game_no in done:
                continue
            c_side = chess.WHITE if conexo_white else chess.BLACK
            engines = {c_side: conexo, not c_side: stockfish}
            limits = {c_side: conexo_limit, not c_side: sf_limit}
            white, black = (names["conexo"], names["stockfish"]) if conexo_white else (names["stockfish"], names["conexo"])
            error = ""
            try:
                result, board, reason, spent = play_game(engines, limits, opening, tc, game_no)
            except EngineFailure as e:
                culprit = names["conexo"] if e.side == c_side else names["stockfish"]
                with open(os.path.join(folder, "erros.log"), "a") as f:
                    f.write(f"{datetime.datetime.now().isoformat(timespec='seconds')} partida {game_no}: "
                            f"{culprit}: {e}\n  FEN {e.board.fen()}\n"
                            f"  lances {' '.join(m.uci() for m in e.board.move_stack)}\n")
                for engine in (conexo, stockfish):
                    try:
                        engine.quit()
                    except Exception:
                        pass
                conexo, stockfish = start()
                print(f"partida {game_no:3}: ERRO de {culprit} ({e})", flush=True)
                if args.descartar_erros:
                    continue
                result = "0-1" if e.side == chess.WHITE else "1-0"
                board, reason, spent, error = e.board, "erro do motor", {chess.WHITE: 0.0, chess.BLACK: 0.0}, str(e)
            pts_white = {"1-0": 1.0, "0-1": 0.0}.get(result, 0.5)
            pts = pts_white if conexo_white else 1 - pts_white
            row = {"partida": game_no, "par": pair, "abertura": opening_name,
                   "conexo_cor": "brancas" if conexo_white else "pretas", "resultado": result,
                   "pontos_conexo": pts, "motivo": reason, "meios_lances": board.ply(),
                   "tempo_conexo": f"{spent[c_side]:.1f}", "tempo_stockfish": f"{spent[not c_side]:.1f}",
                   "erro": error}
            rows.append(row)
            with open(os.path.join(folder, "jogos.csv"), "a", newline="") as f:
                csv.DictWriter(f, FIELDS).writerow(row)
            write_pgn(os.path.join(folder, "partidas.pgn"), game_no, white, black, opening_name, board, result,
                      reason, spent, limit_text, date)
            total = sum(float(r["pontos_conexo"]) for r in rows)
            print(f"partida {game_no:3} ({opening_name[:28]:28}) Conexo de {row['conexo_cor']:7} {result:7} "
                  f"{reason:22} {board.ply():3} m.l. | Conexo {total:.1f}/{len(rows)}", flush=True)
    except KeyboardInterrupt:
        interrupted = True
        print(f"\ninterrompido: o que foi jogado está em {folder}; para continuar use --retomar {folder}")
    finally:
        for engine in (conexo, stockfish):
            try:
                engine.quit()
            except Exception:
                pass
    if rows:
        summarize(rows, names, args.elo, limit_text, time.time() - t_start, folder, args, interrupted)


if __name__ == "__main__":
    main()
