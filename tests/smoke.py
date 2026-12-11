"""Checks for the shipped neural policy, search and UCI transport (stdlib only)."""
import math
from pathlib import Path
import queue
import struct
import subprocess
import threading
import unittest

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "conexo"
START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


class UCI(unittest.TestCase):
    def setUp(self):
        self.proc = subprocess.Popen([ENGINE], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     text=True, bufsize=1, cwd=ROOT.parent)
        self.lines = queue.Queue()

        def reader():
            for line in self.proc.stdout:
                self.lines.put(line.strip())
            self.lines.put(None)

        self.reader = threading.Thread(target=reader, daemon=True)
        self.reader.start()
        self.send("uci")
        self.assertIn("id name Conexo 0.1", self.until("uciok"))

    def tearDown(self):
        if self.proc.poll() is None:
            self.send("quit")
        try:
            self.proc.wait(timeout=3)
        finally:
            if self.proc.poll() is None:
                self.proc.kill()
                self.proc.wait()
            self.reader.join()
            self.proc.stdin.close()
            self.proc.stdout.close()

    def send(self, command):
        self.proc.stdin.write(command + "\n")
        self.proc.stdin.flush()

    def until(self, prefix):
        lines = []
        while True:
            line = self.lines.get(timeout=10)
            self.assertIsNotNone(line, "engine exited")
            lines.append(line)
            if line.startswith(prefix):
                return lines

    def logits(self, fen):
        self.send("position fen " + fen)
        self.send("policy")
        self.send("isready")
        return {move: float(score) for line in self.until("readyok")
                if line.startswith("policy ") for _, move, score in [line.split()]}

    def test_features_and_export(self):
        # Independent forward pass from file, using the same records consumed during training.
        words = (ROOT / "models/policy.txt").read_text().split()
        self.assertEqual(words[0], "CONEXO1")
        dim, hidden = map(int, words[1:3])
        weights = list(map(float, words[3:]))
        self.assertEqual(len(weights), (dim + 2) * hidden)
        for fen, move in [(START, "e2e4"),
                          ("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", "e8c8"),
                          ("8/8/1k6/2b5/2pP4/8/5K2/8 b - d3 0 1", "c4d3"),
                          ("4k3/1P6/8/8/8/8/K7/8 w - - 0 1", "b7b8n")]:
            raw = subprocess.check_output([ENGINE, "extract"], input=f"{fen}\t{move}\n".encode())
            n, idx, width = struct.unpack_from("=iii", raw)
            self.assertEqual(width, dim)
            features = struct.unpack_from(f"={dim}f", raw, 12 + idx * dim * 4)
            logits = self.logits(fen)
            self.assertEqual(len(logits), n)
            self.assertTrue(all(map(math.isfinite, logits.values())))
            predicted = 0.
            for j in range(hidden):
                activation = sum(x * weights[i * hidden + j] for i, x in enumerate(features))
                activation += weights[dim * hidden + j]
                predicted += max(0, activation) * weights[(dim + 1) * hidden + j]
            self.assertAlmostEqual(predicted, logits[move], places=4)
            self.send("d")
            self.assertIn("FEN: " + fen, self.until("FEN:")[-1])

    def test_clock_and_network_switch(self):
        self.send("setoption name EvalFile value none")
        self.send("position startpos moves e2e4")
        self.send("go wtime 250 btime 250 winc 5 binc 5 movestogo 10")
        lines = self.until("bestmove")
        self.assertNotEqual(lines[-1], "bestmove 0000")
        self.assertFalse(any("politica Conexo:" in line for line in lines))
        self.send("setoption name EvalFile value models/value.nnue")
        self.send("go movetime 30")
        lines = self.until("bestmove")
        self.assertTrue(any("politica Conexo:" in line for line in lines))

    def test_search_and_stop(self):
        # Fool's mate is unique.
        self.send("position startpos moves f2f3 e7e5 g2g4")
        self.send("go depth 4")
        lines = self.until("bestmove")
        self.assertEqual(lines[-1], "bestmove d8h4")
        self.assertTrue(any("score mate 1" in line for line in lines))
        self.assertTrue(any("politica Conexo:" in line for line in lines))
        legal = self.logits(START)
        self.send("go infinite")
        self.until("info depth")
        self.send("stop")
        self.assertIn(self.until("bestmove")[-1].split()[1], legal)
        self.send("setoption name NeuralPolicy value false")
        self.send("ucinewgame")
        self.send("go nodes 1")
        lines = self.until("bestmove")
        self.assertIn(lines[-1].split()[1], legal)
        self.assertFalse(any("politica Conexo:" in line for line in lines))
        for fen in ("7k/6Q1/5K2/8/8/8/8/8 b - - 0 1", "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"):
            self.send("position fen " + fen)
            self.send("go movetime 30")
            self.assertEqual(self.until("bestmove")[-1], "bestmove 0000")

    def test_phase1_options_and_smp(self):
        legal = self.logits(START)
        # Equivalence of A and B in fixed-node mode.
        self.send("setoption name SmartTime value false")
        self.send("setoption name NeuralReanalyze value false")
        self.send("ucinewgame")
        self.send("position fen " + START)
        self.send("go nodes 2048")
        res_a = self.until("bestmove")[-1]
        self.send("setoption name SmartTime value true")
        self.send("ucinewgame")
        self.send("position fen " + START)
        self.send("go nodes 2048")
        res_b = self.until("bestmove")[-1]
        self.assertEqual(res_a, res_b)

        # SmartTime on minimal movetime returns a legal move.
        self.send("position fen " + START)
        self.send("go movetime 1")
        self.assertIn(self.until("bestmove")[-1].split()[1], legal)

        # NeuralReanalyze on fixed nodes respects budget and returns a legal move.
        self.send("setoption name NeuralReanalyze value true")
        self.send("ucinewgame")
        self.send("position fen 8/1p6/p1b5/P2B1R2/1kP5/8/7r/1K6 w - - 19 75")
        self.send("go nodes 4096")
        lines = self.until("bestmove")
        self.assertNotEqual(lines[-1], "bestmove 0000")

        # Lazy SMP with 4 threads returns a legal move and stops cleanly.
        self.send("setoption name NeuralReanalyze value false")
        self.send("setoption name Threads value 4")
        self.send("ucinewgame")
        self.send("position fen " + START)
        self.send("go movetime 40")
        self.assertIn(self.until("bestmove")[-1].split()[1], legal)
        self.send("go infinite")
        self.until("info depth")
        self.send("stop")
        self.assertIn(self.until("bestmove")[-1].split()[1], legal)


if __name__ == "__main__":
    unittest.main()
