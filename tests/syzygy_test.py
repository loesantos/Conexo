#!/usr/bin/env python3
"""
Testes automatizados das tablebases Syzygy (Fathom) no Conexo:
  1. Carregamento via UCI (`SyzygyPath`) e desativação limpa.
  2. Sondagem DTZ na raiz em finais clássicos de 4 e 5 peças (KBNvK, KQvKR, Philidor).
  3. Sondagem WDL interna durante busca a partir de posição com 6 peças (1T e 4T SMP).
"""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "conexo"
TB_DIR = ROOT / "tools" / "syzygy"


def run_uci(commands: list[str], extra_args: list[str] | None = None) -> list[str]:
    cmd = [str(BIN), "--cnx6"] + (extra_args or [])
    lines: list[str] = []
    with subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        cwd=str(ROOT),
    ) as proc:
        assert proc.stdin is not None and proc.stdout is not None
        try:
            for c in commands:
                proc.stdin.write(c + "\n")
                proc.stdin.flush()
                wait_prefix = None
                if c == "uci":
                    wait_prefix = "uciok"
                elif c == "isready":
                    wait_prefix = "readyok"
                elif c.startswith("go "):
                    wait_prefix = "bestmove "
                if wait_prefix:
                    for raw in proc.stdout:
                        ln = raw.strip()
                        if ln:
                            lines.append(ln)
                        if ln.startswith(wait_prefix):
                            break
            proc.stdin.write("quit\n")
            proc.stdin.flush()
            proc.wait(timeout=15)
        finally:
            if proc.poll() is None:
                proc.kill()
        if proc.returncode != 0:
            err = proc.stderr.read() if proc.stderr else ""
            raise AssertionError(f"Engine exited with {proc.returncode}: {err}")
    return lines


@unittest.skipUnless(TB_DIR.is_dir() and any(TB_DIR.glob("*.rtbw")), "tools/syzygy não instalado")
class SyzygyTests(unittest.TestCase):
    def test_uci_load_and_disable(self) -> None:
        lines = run_uci([
            "uci",
            f"setoption name SyzygyPath value {TB_DIR}",
            "isready",
            "setoption name SyzygyPath value <empty>",
            "isready",
        ])
        self.assertTrue(any("option name SyzygyPath type string" in l for l in lines))
        self.assertTrue(any("Syzygy: 5 pecas carregadas" in l for l in lines), f"Saída: {lines}")
        self.assertTrue(any("Syzygy: desativado" in l for l in lines), f"Saída: {lines}")

    def test_root_dtz_kbn_vs_k_win(self) -> None:
        # Final KBN vs K (4 peças): vitória exata em DTZ
        lines = run_uci([
            f"setoption name SyzygyPath value {TB_DIR}",
            "isready",
            "position fen 8/8/8/4k3/8/8/8/4KBN1 w - - 0 1",
            "go depth 10",
        ])
        infos = [l for l in lines if l.startswith("info depth")]
        best = [l for l in lines if l.startswith("bestmove ")]
        self.assertTrue(infos and best, f"Saída: {lines}")
        self.assertIn("tbhits 1", infos[-1])
        self.assertIn("score cp 27", infos[-1])  # VALUE_TB_WIN - dtz (~279xx)

    def test_root_dtz_kq_vs_kr_win(self) -> None:
        # Final KQ vs KR (4 peças): vitória exata
        lines = run_uci([
            f"setoption name SyzygyPath value {TB_DIR}",
            "isready",
            "position fen 8/8/8/3k4/8/2r5/8/2K1Q3 w - - 0 1",
            "go movetime 500",
        ])
        infos = [l for l in lines if l.startswith("info depth")]
        self.assertTrue(infos, f"Saída: {lines}")
        self.assertIn("tbhits 1", infos[-1])
        self.assertIn("score cp 27", infos[-1])

    def test_root_dtz_5piece_philidor_draw(self) -> None:
        # Posição clássica de Philidor (5 peças): empate teórico exato com Rb6!
        lines = run_uci([
            f"setoption name SyzygyPath value {TB_DIR}",
            "isready",
            "position fen 4k3/8/4P3/4K3/8/1r6/8/R7 b - - 0 1",
            "go movetime 500",
        ])
        infos = [l for l in lines if l.startswith("info depth")]
        best = [l for l in lines if l.startswith("bestmove ")]
        self.assertTrue(infos and best, f"Saída: {lines}")
        self.assertIn("tbhits 1", infos[-1])
        self.assertIn("score cp 0", infos[-1])

    def test_in_search_wdl_6piece_smp(self) -> None:
        # Posição de 6 peças onde trocas caem direto em 5 peças (testa WDL thread-safe em 4 threads)
        lines = run_uci([
            "setoption name Threads value 4",
            f"setoption name SyzygyPath value {TB_DIR}",
            "isready",
            "position fen 4k3/4p3/8/3r4/8/8/4R3/4K1B1 w - - 0 1",
            "go depth 10",
        ])
        infos = [l for l in lines if l.startswith("info depth")]
        best = [l for l in lines if l.startswith("bestmove ")]
        self.assertTrue(infos and best, f"Saída: {lines}")
        self.assertTrue(any("tbhits " in l for l in infos), f"Sem tbhits na busca 6->5 peças: {infos}")

    def test_cli_syzygy_flag(self) -> None:
        lines = run_uci(
            ["position fen 8/8/8/4k3/8/8/8/4KBN1 w - - 0 1", "go depth 8"],
            extra_args=["--syzygy", str(TB_DIR)],
        )
        infos = [l for l in lines if l.startswith("info depth")]
        self.assertTrue(infos and "tbhits 1" in infos[-1], f"Saída: {lines}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
