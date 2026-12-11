#!/usr/bin/env python3
"""Disputa Conexo × Rizoma: avalia o Conexo como motor de competição.

Uso (na pasta Conexo; o python-chess está no ambiente do Rizoma):
  ../Rizoma/.venv/bin/python experiments/disputa_rizoma.py                 # 100 partidas, relógio 30+0.3
  ../Rizoma/.venv/bin/python experiments/disputa_rizoma.py --tc 60+0.6     # relógio mais longo
  ../Rizoma/.venv/bin/python experiments/disputa_rizoma.py --movetime 200  # 200 ms por lance, sem relógio
  ../Rizoma/.venv/bin/python experiments/disputa_rizoma.py --retomar experiments/disputa_rizoma_20261207_1530

Como é jogada
- Cada abertura de um livro de 50 linhas equilibradas é jogada duas vezes, com as cores trocadas
  (100 partidas = 50 pares). A ordem das aberturas depende só de --semente.
- Por padrão há relógio por partida (BASE+INCREMENTO em segundos), porque o controle de tempo faz
  parte da força de competição; quem estoura o tempo perde.
- Um motor que cai ou joga um lance ilegal perde a partida (é o que aconteceria num torneio). O motor
  é reaberto e a disputa segue; os detalhes vão para erros.log. Use --descartar-erros para, em vez
  disso, não contar essas partidas.
- Partidas com mais de 400 meios-lances são declaradas empatadas.

O que sai, numa pasta experiments/disputa_rizoma_AAAAMMDD_HHMM/
- partidas.pgn  todas as partidas, com abertura, motivo do término e tempo gasto;
- jogos.csv     uma linha por partida (permite retomar uma disputa interrompida);
- resumo.txt    o placar do Conexo, Elo com intervalo de 95%, desempenho por cor, motivos de término.
O resumo também é acrescentado em experiments/disputas.csv.

O intervalo de Elo usa os pares de partidas (pentanomial): como as duas partidas de um par começam
da mesma abertura, tratá-las como independentes daria um intervalo enganoso.
"""
import argparse
import csv
import datetime
import math
import os
import random
import sys
import time

try:
    import chess
    import chess.engine
    import chess.pgn
except ImportError:
    sys.exit("falta o python-chess: rode com ../Rizoma/.venv/bin/python ou instale com pip install chess")

HERE = os.path.dirname(os.path.abspath(__file__))
CONEXO_DIR = os.path.dirname(HERE)
DEFAULT_CONEXO = os.path.join(CONEXO_DIR, "iniciar_conexo.sh")
DEFAULT_RIZOMA = os.path.join(os.path.dirname(CONEXO_DIR), "Rizoma", "rizoma")
MAX_PLIES = 400
GRACE = 0.25  # segundos de tolerância no relógio (atraso de comunicação entre processos)

# 50 aberturas equilibradas, de 6 a 10 meios-lances (nome, lances em UCI).
OPENINGS = [
    ("Ruy Lopez, Morphy", "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6 b5a4 g8f6"),
    ("Ruy Lopez, Berlim", "e2e4 e7e5 g1f3 b8c6 f1b5 g8f6 e1g1 f6e4"),
    ("Italiana, Giuoco Piano", "e2e4 e7e5 g1f3 b8c6 f1c4 f8c5 c2c3 g8f6"),
    ("Italiana, dois cavalos", "e2e4 e7e5 g1f3 b8c6 f1c4 g8f6 d2d3 f8e7"),
    ("Escocesa", "e2e4 e7e5 g1f3 b8c6 d2d4 e5d4 f3d4 g8f6"),
    ("Petrov", "e2e4 e7e5 g1f3 g8f6 f3e5 d7d6 e5f3 f6e4"),
    ("Quatro cavalos", "e2e4 e7e5 g1f3 b8c6 b1c3 g8f6 f1b5 f8b4"),
    ("Gambito do rei recusado", "e2e4 e7e5 f2f4 f8c5 g1f3 d7d6"),
    ("Viena", "e2e4 e7e5 b1c3 g8f6 f2f4 d7d5"),
    ("Siciliana Najdorf", "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 a7a6"),
    ("Siciliana Dragão", "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 g7g6"),
    ("Siciliana Scheveningen", "e2e4 c7c5 g1f3 e7e6 d2d4 c5d4 f3d4 g8f6 b1c3 d7d6"),
    ("Siciliana Taimanov", "e2e4 c7c5 g1f3 e7e6 d2d4 c5d4 f3d4 b8c6"),
    ("Siciliana Sveshnikov", "e2e4 c7c5 g1f3 b8c6 d2d4 c5d4 f3d4 g8f6 b1c3 e7e5"),
    ("Siciliana Alapin", "e2e4 c7c5 c2c3 g8f6 e4e5 f6d5 d2d4 c5d4"),
    ("Siciliana Rossolimo", "e2e4 c7c5 g1f3 b8c6 f1b5 g7g6 e1g1 f8g7"),
    ("Siciliana fechada", "e2e4 c7c5 b1c3 b8c6 g2g3 g7g6 f1g2 f8g7"),
    ("Francesa Winawer", "e2e4 e7e6 d2d4 d7d5 b1c3 f8b4 e4e5 c7c5"),
    ("Francesa clássica", "e2e4 e7e6 d2d4 d7d5 b1c3 g8f6 c1g5 f8e7"),
    ("Francesa Tarrasch", "e2e4 e7e6 d2d4 d7d5 b1d2 g8f6 e4e5 f6d7"),
    ("Francesa avanço", "e2e4 e7e6 d2d4 d7d5 e4e5 c7c5 c2c3 b8c6"),
    ("Caro-Kann clássica", "e2e4 c7c6 d2d4 d7d5 b1c3 d5e4 c3e4 c8f5"),
    ("Caro-Kann avanço", "e2e4 c7c6 d2d4 d7d5 e4e5 c8f5 g1f3 e7e6"),
    ("Pirc", "e2e4 d7d6 d2d4 g8f6 b1c3 g7g6 g1f3 f8g7"),
    ("Escandinava", "e2e4 d7d5 e4d5 d8d5 b1c3 d5a5 d2d4 g8f6"),
    ("Alekhine moderna", "e2e4 g8f6 e4e5 f6d5 d2d4 d7d6 g1f3 c8g4"),
    ("Gambito da dama recusado", "d2d4 d7d5 c2c4 e7e6 b1c3 g8f6 c1g5 f8e7"),
    ("Gambito da dama aceito", "d2d4 d7d5 c2c4 d5c4 g1f3 g8f6 e2e3 e7e6"),
    ("Eslava", "d2d4 d7d5 c2c4 c7c6 g1f3 g8f6 b1c3 d5c4"),
    ("Semi-Eslava", "d2d4 d7d5 c2c4 c7c6 g1f3 g8f6 b1c3 e7e6"),
    ("Tarrasch", "d2d4 d7d5 c2c4 e7e6 b1c3 c7c5 c4d5 e6d5"),
    ("Nimzoíndia", "d2d4 g8f6 c2c4 e7e6 b1c3 f8b4 e2e3 e8g8"),
    ("Índia da dama", "d2d4 g8f6 c2c4 e7e6 g1f3 b7b6 g2g3 c8b7"),
    ("Bogoíndia", "d2d4 g8f6 c2c4 e7e6 g1f3 f8b4 c1d2 d8e7"),
    ("Catalã", "d2d4 g8f6 c2c4 e7e6 g2g3 d7d5 f1g2 f8e7"),
    ("Índia do rei clássica", "d2d4 g8f6 c2c4 g7g6 b1c3 f8g7 e2e4 d7d6 g1f3 e8g8"),
    ("Grünfeld", "d2d4 g8f6 c2c4 g7g6 b1c3 d7d5 c4d5 f6d5"),
    ("Benoni moderna", "d2d4 g8f6 c2c4 c7c5 d4d5 e7e6 b1c3 e6d5"),
    ("Gambito Benko", "d2d4 g8f6 c2c4 c7c5 d4d5 b7b5 c4b5 a7a6"),
    ("Holandesa", "d2d4 f7f5 g2g3 g8f6 f1g2 e7e6 g1f3 d7d5"),
    ("Londres", "d2d4 d7d5 g1f3 g8f6 c1f4 e7e6 e2e3 c7c5"),
    ("Colle", "d2d4 d7d5 g1f3 g8f6 e2e3 e7e6 f1d3 c7c5"),
    ("Inglesa simétrica", "c2c4 c7c5 b1c3 b8c6 g2g3 g7g6 f1g2 f8g7"),
    ("Inglesa, siciliana invertida", "c2c4 e7e5 b1c3 g8f6 g1f3 b8c6 g2g3 d7d5"),
    ("Inglesa, Anglo-índia", "c2c4 g8f6 b1c3 e7e6 g1f3 d7d5 d2d4 f8e7"),
    ("Réti", "g1f3 d7d5 c2c4 e7e6 g2g3 g8f6 f1g2 f8e7"),
    ("Índia do rei atacante", "g1f3 d7d5 g2g3 g8f6 f1g2 c7c6 e1g1 c8g4"),
    ("Larsen", "b2b3 e7e5 c1b2 b8c6 e2e3 g8f6"),
    ("Bird", "f2f4 d7d5 g1f3 g8f6 e2e3 g7g6"),
    ("Trompowsky", "d2d4 g8f6 c1g5 e7e6 e2e4 h7h6 g5f6 d8f6"),
]


def check_openings():
    for name, line in OPENINGS:
        board = chess.Board()
        for uci in line.split():
            move = chess.Move.from_uci(uci)
            if move not in board.legal_moves:
                raise SystemExit(f"abertura inválida no livro: {name} ({uci})")
            board.push(move)


def parse_options(pairs):
    options = {}
    for pair in pairs or []:
        name, _, value = pair.partition("=")
        options[name.strip()] = value.strip()
    return options


def open_engine(path, options):
    engine = chess.engine.SimpleEngine.popen_uci(path, cwd=os.path.dirname(os.path.abspath(path)))
    base = {"Threads": 1, "Hash": 64}
    for name, value in {**base, **options}.items():
        if name in engine.options:
            engine.configure({name: value})
    return engine


class EngineFailure(Exception):
    def __init__(self, side, board, cause):
        super().__init__(f"{type(cause).__name__}: {cause}")
        self.side, self.board, self.cause = side, board, cause


def play_game(engines, opening, limit, tc, game_id):
    """engines: {chess.WHITE: motor, chess.BLACK: motor}. Devolve (resultado, tabuleiro, motivo, tempos)."""
    board = chess.Board()
    for uci in opening.split():
        board.push_uci(uci)
    clock = {chess.WHITE: tc[0], chess.BLACK: tc[0]} if tc else None
    spent = {chess.WHITE: 0.0, chess.BLACK: 0.0}
    while not board.is_game_over(claim_draw=True):
        if board.ply() >= MAX_PLIES:
            return "1/2-1/2", board, "limite de lances", spent
        side = board.turn
        if tc:
            limit = chess.engine.Limit(white_clock=clock[chess.WHITE], black_clock=clock[chess.BLACK],
                                       white_inc=tc[1], black_inc=tc[1])
        t0 = time.perf_counter()
        try:
            result = engines[side].play(board, limit, game=game_id)  # ucinewgame a cada partida
        except (chess.engine.EngineError, chess.engine.EngineTerminatedError, OSError) as e:
            raise EngineFailure(side, board, e) from e
        dt = time.perf_counter() - t0
        spent[side] += dt
        if tc:
            clock[side] -= dt
            if clock[side] < -GRACE:
                return ("0-1" if side == chess.WHITE else "1-0"), board, "tempo esgotado", spent
            clock[side] = max(clock[side], 0.0) + tc[1]
        if result.move is None or result.move not in board.legal_moves:
            raise EngineFailure(side, board, RuntimeError(f"lance ilegal {result.move}"))
        board.push(result.move)
    outcome = board.outcome(claim_draw=True)
    reasons = {
        chess.Termination.CHECKMATE: "xeque-mate", chess.Termination.STALEMATE: "afogamento",
        chess.Termination.INSUFFICIENT_MATERIAL: "material insuficiente",
        chess.Termination.FIFTY_MOVES: "regra dos 50 lances", chess.Termination.SEVENTYFIVE_MOVES: "regra dos 75 lances",
        chess.Termination.THREEFOLD_REPETITION: "tripla repetição", chess.Termination.FIVEFOLD_REPETITION: "repetição",
    }
    return board.result(claim_draw=True), board, reasons.get(outcome.termination, outcome.termination.name), spent


def elo(score):
    score = min(max(score, 1e-4), 1 - 1e-4)
    return -400 * math.log10(1 / score - 1)


def statistics(rows):
    """Placar do Conexo e Elo com intervalo de 95% calculado sobre os pares de partidas."""
    pts = [float(r["pontos_conexo"]) for r in rows]
    n = len(pts)
    score = sum(pts) / n
    pairs = {}
    for r in rows:
        pairs.setdefault(r["par"], []).append(float(r["pontos_conexo"]))
    pair_scores = [sum(p) / len(p) for p in pairs.values()]
    m = len(pair_scores)
    if m > 1:
        mean = sum(pair_scores) / m
        var = sum((s - mean) ** 2 for s in pair_scores) / (m - 1)
        se = math.sqrt(var / m)
    else:
        se = math.sqrt(score * (1 - score) / n)
    return score, elo(score), elo(score - 1.96 * se), elo(score + 1.96 * se), n


def write_pgn(path, game_no, white, black, opening_name, board, result, reason, spent, limit_text, date):
    game = chess.pgn.Game.from_board(board)
    game.headers.update({"Event": "Disputa Conexo x Rizoma", "Site": "local", "Date": date,
                         "Round": str(game_no), "White": white, "Black": black, "Result": result,
                         "Opening": opening_name, "TimeControl": limit_text, "Termination": reason,
                         "WhiteTime": f"{spent[chess.WHITE]:.1f}s", "BlackTime": f"{spent[chess.BLACK]:.1f}s"})
    with open(path, "a") as f:
        print(game, file=f, end="\n\n")


FIELDS = ["partida", "par", "abertura", "conexo_cor", "resultado", "pontos_conexo", "motivo", "meios_lances",
          "tempo_conexo", "tempo_rizoma", "erro"]


def summarize(rows, names, limit_text, seconds, folder, args, interrupted=False):
    score, e, lo, hi, n = statistics(rows)
    w = sum(float(r["pontos_conexo"]) == 1 for r in rows)
    d = sum(float(r["pontos_conexo"]) == 0.5 for r in rows)
    l = n - w - d
    status = "  (INCOMPLETA: interrompida)" if interrupted else ""
    lines = [f"Disputa {names['conexo']} × {names['rizoma']}  ({limit_text}, {n} partidas, {seconds / 60:.0f} min){status}",
             "",
             f"Conexo: +{w} ={d} -{l}  ({100 * score:.1f}% dos pontos)",
             f"Elo do Conexo sobre o Rizoma: {round(e):+d}  (intervalo de 95%: {round(lo):+d} a {round(hi):+d})"]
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
            winner = "Conexo" if float(r["pontos_conexo"]) == 1 else "Rizoma"
            key = f"{r['motivo']} (vitória do {winner})"
        reasons[key] = reasons.get(key, 0) + 1
    for key, count in sorted(reasons.items(), key=lambda kv: -kv[1]):
        lines.append(f"  {count:3}  {key}")
    plies = [int(r["meios_lances"]) for r in rows]
    book = {name: len(line.split()) for name, line in OPENINGS}
    played = max(1, sum(int(r["meios_lances"]) - book.get(r["abertura"], 0) for r in rows) / 2)
    tc_c = sum(float(r["tempo_conexo"]) for r in rows) / played
    tc_r = sum(float(r["tempo_rizoma"]) for r in rows) / played
    lines += ["", f"Duração média: {sum(plies) / n / 2:.0f} lances",
              f"Tempo médio por lance: Conexo {tc_c:.2f} s, Rizoma {tc_r:.2f} s"]
    by_opening = {}
    for r in rows:
        by_opening.setdefault(r["abertura"], []).append(float(r["pontos_conexo"]))
    worst = sorted(by_opening.items(), key=lambda kv: sum(kv[1]) / len(kv[1]))[:5]
    lines += ["", "Aberturas em que o Conexo foi pior (pontos do Conexo):"]
    lines += [f"  {sum(v):.1f}/{len(v)}  {k}" for k, v in worst]
    text = "\n".join(lines)
    with open(os.path.join(folder, "resumo.txt"), "w") as f:
        f.write(text + "\n")
    print("\n" + text)
    summary_csv = os.path.join(HERE, "disputas.csv")
    new = not os.path.exists(summary_csv)
    with open(summary_csv, "a", newline="") as f:
        out = csv.writer(f)
        if new:
            out.writerow(["data", "conexo", "rizoma", "opcoes_conexo", "opcoes_rizoma", "limite", "partidas",
                          "vitorias", "empates", "derrotas", "pontos_pct", "elo", "elo_min", "elo_max", "pasta"])
        out.writerow([datetime.datetime.now().isoformat(timespec="seconds"), names["conexo"], names["rizoma"],
                      " ".join(args.opt_conexo or []), " ".join(args.opt_rizoma or []),
                      limit_text + (" (interrompida)" if interrupted else ""), n, w, d, l,
                      f"{100 * score:.1f}", round(e), round(lo), round(hi), os.path.relpath(folder, CONEXO_DIR)])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--conexo", default=DEFAULT_CONEXO, help="executável do Conexo (padrão: iniciar_conexo.sh)")
    ap.add_argument("--rizoma", default=DEFAULT_RIZOMA, help="executável do Rizoma")
    ap.add_argument("--partidas", type=int, default=100, help="número de partidas (par; 100 = 50 aberturas)")
    ap.add_argument("--tc", default="30+0.3", help="relógio por partida, BASE+INCREMENTO em segundos")
    ap.add_argument("--movetime", type=int, default=0, help="milissegundos por lance (substitui o relógio)")
    ap.add_argument("--semente", type=int, default=1, help="ordem das aberturas")
    ap.add_argument("--opt-conexo", action="append", help="opção UCI do Conexo, NOME=VALOR (pode repetir)")
    ap.add_argument("--opt-rizoma", action="append", help="opção UCI do Rizoma, NOME=VALOR (pode repetir)")
    ap.add_argument("--descartar-erros", action="store_true",
                    help="não contar partidas em que um motor caiu (padrão: quem cai perde)")
    ap.add_argument("--retomar", help="pasta de uma disputa interrompida, para continuar de onde parou")
    args = ap.parse_args()

    check_openings()
    for path in (args.conexo, args.rizoma):
        if not os.access(path, os.X_OK):
            sys.exit(f"não encontrei o executável {path}")
    if args.partidas % 2:
        args.partidas += 1
    tc = None
    if args.movetime:
        limit = chess.engine.Limit(time=args.movetime / 1000)
        limit_text = f"{args.movetime} ms por lance"
    else:
        base, _, inc = args.tc.partition("+")
        tc = (float(base), float(inc or 0))
        limit, limit_text = None, f"relógio {args.tc}"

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
        folder = os.path.join(HERE, f"disputa_rizoma_{stamp}")
        k = 2
        while os.path.exists(folder):  # duas disputas no mesmo minuto
            folder = os.path.join(HERE, f"disputa_rizoma_{stamp}_{k}")
            k += 1
        os.makedirs(folder)
        rows = []
        with open(os.path.join(folder, "jogos.csv"), "w", newline="") as f:
            csv.DictWriter(f, FIELDS).writeheader()
    done = {int(r["partida"]) for r in rows}

    opts_c, opts_r = parse_options(args.opt_conexo), parse_options(args.opt_rizoma)
    conexo, rizoma = open_engine(args.conexo, opts_c), open_engine(args.rizoma, opts_r)
    names = {"conexo": conexo.id.get("name", "Conexo"), "rizoma": rizoma.id.get("name", "Rizoma")}
    print(f"{names['conexo']} × {names['rizoma']}: {args.partidas} partidas, {limit_text}. Resultados em {folder}")
    date = datetime.date.today().strftime("%Y.%m.%d")
    t_start = time.time()
    interrupted = False
    try:
        for game_no, pair, (opening_name, opening), conexo_white in schedule:
            if game_no in done:
                continue
            engines = {chess.WHITE: conexo if conexo_white else rizoma,
                       chess.BLACK: rizoma if conexo_white else conexo}
            white, black = (names["conexo"], names["rizoma"]) if conexo_white else (names["rizoma"], names["conexo"])
            error = ""
            try:
                result, board, reason, spent = play_game(engines, opening, limit, tc, game_no)
            except EngineFailure as e:
                culprit_is_conexo = (e.side == chess.WHITE) == conexo_white
                culprit = names["conexo"] if culprit_is_conexo else names["rizoma"]
                with open(os.path.join(folder, "erros.log"), "a") as f:
                    f.write(f"{datetime.datetime.now().isoformat(timespec='seconds')} partida {game_no}: "
                            f"{culprit}: {e}\n  FEN {e.board.fen()}\n"
                            f"  lances {' '.join(m.uci() for m in e.board.move_stack)}\n")
                for engine in (conexo, rizoma):
                    try:
                        engine.quit()
                    except Exception:
                        pass
                conexo, rizoma = open_engine(args.conexo, opts_c), open_engine(args.rizoma, opts_r)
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
                   "tempo_conexo": f"{spent[chess.WHITE if conexo_white else chess.BLACK]:.1f}",
                   "tempo_rizoma": f"{spent[chess.BLACK if conexo_white else chess.WHITE]:.1f}", "erro": error}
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
        for engine in (conexo, rizoma):
            try:
                engine.quit()
            except Exception:
                pass
    if rows:
        summarize(rows, names, limit_text, time.time() - t_start, folder, args, interrupted)


if __name__ == "__main__":
    main()
