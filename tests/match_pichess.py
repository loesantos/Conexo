"""Run a paired integration match through the local PiChess adapter and rules."""
import argparse
from pathlib import Path
import sys
import threading

# Importing the neighbour must not create bytecode caches there.
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "pichess"))
from rules import Position
from uci import UCIEngine

OPENINGS = [
    "e2e4 e7e5 g1f3 b8c6 f1b5",
    "d2d4 d7d5 c2c4 e7e6",
    "e2e4 c7c5 g1f3 d7d6",
    "d2d4 g8f6 c2c4 g7g6",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("opponent", type=Path)
    parser.add_argument("--ms", type=int, default=100)
    parser.add_argument("--out", type=Path, required=True, help="new PGN file")
    args = parser.parse_args()
    cancel = threading.Event()
    with args.out.open("x") as stream:
        a = UCIEngine(str(ROOT / "conexo"))
        try:
            b = UCIEngine(str(args.opponent.resolve()))
            try:
                for index, opening in enumerate(OPENINGS):
                    for reverse in (False, True):
                        engines = [b, a] if reverse else [a, b]
                        names = [engine.name for engine in engines]
                        board, moves = Position(), opening.split()
                        for move in moves:
                            board.push(move)
                        game = 2 * index + int(reverse) + 1
                        while True:
                            outcome = board.outcome()
                            if outcome or board.claimable_draw():
                                result, reason = outcome or ("1/2-1/2", "Empate reivindicado")
                                break
                            engine = engines[board.turn]
                            move = engine.play(board.initial_fen, moves, args.ms, cancel, game)
                            board.push(move)
                            moves.append(move)
                        pgn = board.pgn(names, result).replace('[Round "-"]', f'[Round "{game}"]')
                        stream.write(pgn + "\n\n")
                        stream.flush()
                        print(game, names, result, reason, len(moves), flush=True)
            finally:
                b.close()
        finally:
            a.close()


if __name__ == "__main__":
    main()
