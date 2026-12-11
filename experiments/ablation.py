"""Paired, deterministic fixed-node evaluation of the root policy switch."""
import argparse
import json
from pathlib import Path
import random
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "pichess"))
from uci import UCIEngine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("validation", type=Path)
    args = parser.parse_args()
    with args.validation.open() as stream:
        rows = random.Random(17).sample([json.loads(line) for line in stream], 256)
    engine = UCIEngine(str(ROOT / "conexo"))
    result = {"both": 0, "only_on": 0, "only_off": 0, "neither": 0}
    try:
        for row in rows:
            hits = []
            for enabled in ("true", "false"):
                engine.send("setoption name NeuralPolicy value " + enabled)
                engine.send("ucinewgame")
                engine.send("position fen " + row["fen"])
                engine.send("go nodes 4096")
                lines = list(engine.wait_for("bestmove", 10))
                move = lines[-1].split()[1]
                assert move in row["legal"]
                hits.append(move == row["bestmove"])
            result[{(True, True): "both", (True, False): "only_on",
                    (False, True): "only_off", (False, False): "neither"}[tuple(hits)]] += 1
    finally:
        engine.close()
    print(json.dumps(dict(positions=len(rows), nodes=4096, seed=17, top1=result), indent=2))


if __name__ == "__main__":
    main()
