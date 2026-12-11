"""Phase 1 validation: H1 latency, A-D 2x2 ablation, H3 MultiPV check, and Lazy SMP scaling."""
import json
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "pichess"))
from uci import UCIEngine

VAL_PATH = ROOT.parent / "nexo/lab/datasets/lichess_20000_v1/validation.jsonl"


def parse_last_info(lines):
    depth = nodes = 0
    for line in lines:
        if line.startswith("info depth "):
            parts = line.split()
            depth = int(parts[parts.index("depth") + 1])
            if "nodes" in parts:
                nodes = int(parts[parts.index("nodes") + 1])
    move = lines[-1].split()[1]
    return move, depth, nodes


def run_latency_bench(rows_sample):
    print("=== 1. Latência e profundidade H1 (A: SmartTime=false vs B: SmartTime=true) ===")
    engine = UCIEngine(str(ROOT / "conexo"))
    out = {}
    try:
        for ms in (20, 50, 100):
            out[str(ms)] = {}
            for label, smart in (("A_old", "false"), ("B_smart", "true")):
                engine.send("setoption name Threads value 1")
                engine.send("setoption name NeuralReanalyze value false")
                engine.send("setoption name SmartTime value " + smart)
                lats, depths, nodes_l = [], [], []
                overruns = 0
                for row in rows_sample:
                    engine.send("ucinewgame")
                    engine.send("position fen " + row["fen"])
                    t0 = time.perf_counter()
                    engine.send(f"go movetime {ms}")
                    lines = list(engine.wait_for("bestmove", 10))
                    dt = (time.perf_counter() - t0) * 1000.0
                    _, d, n = parse_last_info(lines)
                    lats.append(dt)
                    depths.append(d)
                    nodes_l.append(n)
                    if dt > ms:
                        overruns += 1
                lats_s = sorted(lats)
                p95 = lats_s[min(len(lats_s) - 1, int(0.95 * len(lats_s)))]
                stats = dict(
                    median_ms=round(statistics.median(lats), 2),
                    p95_ms=round(p95, 2),
                    max_ms=round(max(lats), 2),
                    overrun_pct=round(100.0 * overruns / len(lats), 1),
                    mean_depth=round(statistics.mean(depths), 2),
                    mean_nodes=int(statistics.mean(nodes_l)),
                )
                out[str(ms)][label] = stats
                print(f"  T={ms:3d}ms {label:7s}: med={stats['median_ms']:5.1f}ms p95={stats['p95_ms']:5.1f}ms "
                      f"max={stats['max_ms']:5.1f}ms >T={stats['overrun_pct']:4.1f}% "
                      f"depth={stats['mean_depth']:4.2f} nodes={stats['mean_nodes']}")
    finally:
        engine.close()
    return out


def run_ablation_2x2(rows_256):
    print("\n=== 2. Ablação 2x2 (A/B/C/D) a 4096 nós (256 pos) e 100 ms (64 pos) ===")
    engine = UCIEngine(str(ROOT / "conexo"))
    configs = [
        ("A", "false", "false"),
        ("B", "true", "false"),
        ("C", "false", "true"),
        ("D", "true", "true"),
    ]
    res = {"nodes_4096": {}, "movetime_100": {}}
    try:
        engine.send("setoption name Threads value 1")
        # Fixed 4096 nodes on all 256 positions (verify A == B, measure C vs A).
        moves_by_cfg = {c[0]: [] for c in configs[:3]}
        hits = {c[0]: 0 for c in configs[:3]}
        for row in rows_256:
            for name, smart, rean in configs[:3]:
                engine.send("setoption name SmartTime value " + smart)
                engine.send("setoption name NeuralReanalyze value " + rean)
                engine.send("ucinewgame")
                engine.send("position fen " + row["fen"])
                engine.send("go nodes 4096")
                lines = list(engine.wait_for("bestmove", 10))
                mv, _, _ = parse_last_info(lines)
                assert mv in row["legal"]
                moves_by_cfg[name].append(mv)
                hits[name] += int(mv == row["bestmove"])
        ab_identical = (moves_by_cfg["A"] == moves_by_cfg["B"])
        diff_ac = sum(1 for a, c in zip(moves_by_cfg["A"], moves_by_cfg["C"]) if a != c)
        res["nodes_4096"] = dict(positions=len(rows_256), A_hits=hits["A"], B_hits=hits["B"],
                                 C_hits=hits["C"], A_equals_B=ab_identical, A_vs_C_diff=diff_ac)
        print(f"  4096 nós (256 pos): A={hits['A']} B={hits['B']} (A==B: {ab_identical}) | "
              f"C={hits['C']} (diferenças A vs C: {diff_ac})")

        # 100 ms timed comparison on 64 positions (alternating order per position).
        sub64 = rows_256[:64]
        t_hits = {c[0]: 0 for c in configs}
        t_depths = {c[0]: [] for c in configs}
        t_nodes = {c[0]: [] for c in configs}
        t_lats = {c[0]: [] for c in configs}
        for idx, row in enumerate(sub64):
            order = configs[idx % 4:] + configs[:idx % 4]
            for name, smart, rean in order:
                engine.send("setoption name SmartTime value " + smart)
                engine.send("setoption name NeuralReanalyze value " + rean)
                engine.send("ucinewgame")
                engine.send("position fen " + row["fen"])
                t0 = time.perf_counter()
                engine.send("go movetime 100")
                lines = list(engine.wait_for("bestmove", 10))
                dt = (time.perf_counter() - t0) * 1000.0
                mv, d, n = parse_last_info(lines)
                assert mv in row["legal"]
                t_hits[name] += int(mv == row["bestmove"])
                t_depths[name].append(d)
                t_nodes[name].append(n)
                t_lats[name].append(dt)
        for name, _, _ in configs:
            s = dict(hits=t_hits[name], mean_depth=round(statistics.mean(t_depths[name]), 2),
                     mean_nodes=int(statistics.mean(t_nodes[name])),
                     median_ms=round(statistics.median(t_lats[name]), 1))
            res["movetime_100"][name] = s
            print(f"  100 ms (64 pos) {name}: hits={s['hits']}/64 depth={s['mean_depth']:.2f} "
                  f"nodes={s['mean_nodes']} med={s['median_ms']}ms")
    finally:
        engine.close()
    return res


def run_h3_comparison(rows_256):
    print("\n=== 3. Política H3 MultiPV vs 0.1 dentro da busca (4096 nós, 256 pos) ===")
    engine = UCIEngine(str(ROOT / "conexo"))
    hits = {}
    try:
        engine.send("setoption name Threads value 1")
        engine.send("setoption name SmartTime value false")
        engine.send("setoption name NeuralReanalyze value false")
        for label, pfile in (("policy_0_1", "models/policy.txt"), ("policy_multipv", "experiments/policy_multipv.txt")):
            engine.send("setoption name PolicyFile value " + pfile)
            h = 0
            for row in rows_256:
                engine.send("ucinewgame")
                engine.send("position fen " + row["fen"])
                engine.send("go nodes 4096")
                lines = list(engine.wait_for("bestmove", 10))
                mv, _, _ = parse_last_info(lines)
                h += int(mv == row["bestmove"])
            hits[label] = h
            print(f"  {label:15s}: {h}/256 ({100.0*h/256:.2f}%)")
    finally:
        engine.close()
    return hits


def run_smp_scaling():
    print("\n=== 4. Escalabilidade Lazy SMP (bench depth 10, Threads 1 / 2 / 4) ===")
    out = {}
    for th in (1, 2, 4):
        proc = subprocess.run(
            [str(ROOT / "conexo")],
            input=f"setoption name Threads value {th}\nbench 10\nquit\n",
            text=True,
            capture_output=True,
            check=True,
        )
        nodes = ms = nps = 0
        for line in proc.stdout.splitlines():
            if line.startswith("Nodes:"):
                nodes = int(line.split(":")[1].strip())
            elif line.startswith("Time (ms):"):
                ms = int(line.split(":")[1].strip())
            elif line.startswith("NPS:"):
                nps = int(line.split(":")[1].strip())
        out[str(th)] = dict(nodes=nodes, time_ms=ms, nps=nps)
        print(f"  Threads={th}: nodes={nodes} time={ms}ms NPS={nps}")
    return out


def main():
    with VAL_PATH.open() as stream:
        all_val = [json.loads(line) for line in stream]
    rows_256 = random.Random(17).sample(all_val, 256)
    summary = {
        "latency": run_latency_bench(rows_256[:32]),
        "ablation": run_ablation_2x2(rows_256),
        "h3_search": run_h3_comparison(rows_256),
        "smp_bench10": run_smp_scaling(),
    }
    (ROOT / "experiments/phase1_results.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\nResultados salvos em experiments/phase1_results.json")


if __name__ == "__main__":
    main()
