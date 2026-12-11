"""Compare move rankings of two running engines on the same validation positions."""
import argparse
import json
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]


def evaluate(engine, command, rows):
    with subprocess.Popen([engine], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          cwd=engine.parent, text=True, bufsize=1) as proc:
        def query(commands):
            proc.stdin.write(commands + "\nisready\n")
            proc.stdin.flush()
            reply = []
            for line in proc.stdout:
                if line.strip() == "readyok":
                    return reply
                reply.append(line.split())
            raise RuntimeError(f"{engine} exited early")

        try:
            query("uci")
            query("position startpos\n" + command)
            top1 = top3 = 0
            start = time.perf_counter()
            for row in rows:
                lines = query("position fen " + row["fen"] + "\n" + command)
                if command == "policy":
                    entries = [(t[1], float(t[2])) for t in lines if t and t[0] == "policy"]
                else:
                    entries = [(t[0], float(t[1])) for t in lines if len(t) == 3]
                assert set(row["legal"]) == {m for m, _ in entries}
                ranking = [m for m, _ in sorted(entries, key=lambda e: -e[1])]
                top1 += row["bestmove"] == ranking[0]
                top3 += row["bestmove"] in ranking[:3]
            ms = 1000 * (time.perf_counter() - start) / len(rows)
        finally:
            if proc.poll() is None:
                proc.stdin.write("quit\n")
                proc.stdin.flush()
    return dict(positions=len(rows), top1=top1, top3=top3, mean_query_ms=ms)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("validation", type=Path)
    parser.add_argument("rizoma", type=Path)
    args = parser.parse_args()
    with args.validation.open() as stream:
        rows = [json.loads(line) for line in stream]
    result = {name: evaluate(engine, command, rows) for name, engine, command in (
        ("Conexo", ROOT / "conexo", "policy"), ("Rizoma", args.rizoma.resolve(), "strat"))}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
