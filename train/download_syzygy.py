#!/usr/bin/env python3
"""
Baixa as tablebases Syzygy de 3, 4 e 5 peças (WDL + DTZ, ~939 MB, 290 arquivos)
do espelho oficial da Lichess para `tools/syzygy/` (retomável e paralelo).

Uso:
  python3 train/download_syzygy.py                   # baixa 3-4-5 WDL + DTZ
  python3 train/download_syzygy.py --only-34         # apenas 3-4 peças (~13 MB, teste rápido)
  python3 train/download_syzygy.py --dest tools/syzygy --workers 6
"""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import List, Tuple

ROOT = Path(__file__).resolve().parent.parent
URLS = [
    ("wdl", "https://tablebase.lichess.ovh/tables/standard/3-4-5-wdl/"),
    ("dtz", "https://tablebase.lichess.ovh/tables/standard/3-4-5-dtz/"),
]
USER_AGENT = "ConexoChess/6.0 (SyzygyDownloader)"


def fetch_listing(base_url: str, ext: str) -> List[str]:
    req = urllib.request.Request(base_url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        html = resp.read().decode("utf-8", errors="ignore")
    names = sorted(set(re.findall(r'href="([A-Za-z0-9]+v[A-Za-z0-9]+\.' + re.escape(ext) + r')"', html)))
    return names


def piece_count(filename: str) -> int:
    stem = filename.split(".")[0]
    return sum(1 for c in stem if c in "KQRBNP")


def download_one(task: Tuple[str, Path]) -> Tuple[str, int, bool]:
    url, dest = task
    if dest.exists() and dest.stat().st_size > 0:
        return dest.name, dest.stat().st_size, False
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=60) as resp, tmp.open("wb") as out:
                while True:
                    chunk = resp.read(1 << 16)
                    if not chunk:
                        break
                    out.write(chunk)
            os.replace(tmp, dest)
            return dest.name, dest.stat().st_size, True
        except Exception:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            if attempt == 2:
                raise
            time.sleep(1.5 * (attempt + 1))
    return dest.name, 0, False


def main() -> int:
    ap = argparse.ArgumentParser(description="Downloader Syzygy 3-4-5 peças (Lichess mirror)")
    ap.add_argument("--dest", type=Path, default=ROOT / "tools" / "syzygy", help="Diretório destino")
    ap.add_argument("--workers", type=int, default=6, help="Downloads simultâneos")
    ap.add_argument("--only-34", action="store_true", help="Baixa apenas finais de 3 e 4 peças")
    args = ap.parse_args()

    args.dest.mkdir(parents=True, exist_ok=True)
    tasks: List[Tuple[str, Path]] = []
    for kind, base_url in URLS:
        ext = "rtbw" if kind == "wdl" else "rtbz"
        files = fetch_listing(base_url, ext)
        if args.only_34:
            files = [f for f in files if piece_count(f) <= 4]
        for f in files:
            tasks.append((base_url + f, args.dest / f))

    if not tasks:
        print("ERRO: nenhum arquivo listado no espelho da Lichess.", file=sys.stderr)
        return 1

    print(f"[Syzygy] {len(tasks)} arquivos planejados em {args.dest} (workers={args.workers})", flush=True)
    t0 = time.monotonic()
    done = 0
    downloaded = 0
    total_bytes = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for name, sz, was_new in pool.map(download_one, tasks):
            done += 1
            total_bytes += sz
            if was_new:
                downloaded += 1
            if done % 25 == 0 or done == len(tasks):
                dt = max(0.1, time.monotonic() - t0)
                mb = total_bytes / (1024 * 1024)
                print(
                    f"  [{done:3d}/{len(tasks)}] {mb:6.1f} MiB total ({downloaded} novos) | {dt:5.1f}s | ultimo={name}",
                    flush=True,
                )

    print(f"[Syzygy] Concluído: {done} arquivos ({total_bytes / (1024*1024):.1f} MiB) em {args.dest}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
