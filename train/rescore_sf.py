#!/usr/bin/env python3
"""Reavalia posições de autojogo (32B .bin) com Stockfish 16 em profundidade fixa, preservando o rótulo WDL.

Junta a distribuição real visitada pelo Conexo (finais longos, linhas táticas pós-poda) com
um professor forte (Stockfish 16 depth 10-12), mantendo o resultado real da partida (`result`).
Suporta retomada automática (pula registros já presentes no arquivo de saída).
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import struct
import subprocess
import time

PIECE_CHARS = "PNBRQKpnbrqk"


def unpack_to_fen(raw32: bytes):
    occ, pcs, sc, stm, res, dep, mv, pad = struct.unpack("<Q16shBBBHB", raw32)
    board = [-1] * 64
    slot = 0
    tmp = occ
    wk = bk = -1
    while tmp:
        lsb = tmp & -tmp
        sq = lsb.bit_length() - 1
        tmp ^= lsb
        b = pcs[slot >> 1]
        code = (b >> 4) if (slot & 1) else (b & 15)
        slot += 1
        if code >= 12:
            return None
        board[sq] = code
        if code == 5:
            wk = sq
        elif code == 11:
            bk = sq
    if wk < 0 or bk < 0:
        return None

    rows = []
    for r in range(7, -1, -1):
        empty = 0
        s = []
        base = r * 8
        for f in range(8):
            p = board[base + f]
            if p < 0:
                empty += 1
            else:
                if empty:
                    s.append(str(empty))
                    empty = 0
                s.append(PIECE_CHARS[p])
        if empty:
            s.append(str(empty))
        rows.append("".join(s))
    fen = f"{'/'.join(rows)} {'w' if stm == 0 else 'b'} - - 0 1"
    return occ, pcs, sc, stm, res, dep, mv, pad, fen


def uci_to_move16(mv: str) -> int:
    if len(mv) < 4 or mv == "0000":
        return 0
    fr = (ord(mv[1]) - ord("1")) * 8 + (ord(mv[0]) - ord("a"))
    to = (ord(mv[3]) - ord("1")) * 8 + (ord(mv[2]) - ord("a"))
    return fr | (to << 6)


def rescore_chunk(chunk_bytes: bytes, sf_path: str, depth: int, hash_mb: int) -> bytes:
    sf = subprocess.Popen(
        [sf_path], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL, text=True, bufsize=1,
    )
    def send(cmd: str):
        sf.stdin.write(cmd + "\n")
        sf.stdin.flush()

    out = bytearray()
    try:
        send("uci")
        send("setoption name Threads value 1")
        send(f"setoption name Hash value {hash_mb}")
        send("isready")
        while sf.stdout.readline().strip() != "readyok":
            pass

        n = len(chunk_bytes) // 32
        for i in range(n):
            raw = chunk_bytes[i * 32:(i + 1) * 32]
            parsed = unpack_to_fen(raw)
            if parsed is None:
                continue
            occ, pcs, old_sc, stm, res, old_dep, old_mv, pad, fen = parsed
            send(f"position fen {fen}")
            send(f"go depth {depth}")
            sc = old_sc
            best = ""
            skip_mate = False
            while True:
                ln = sf.stdout.readline()
                if not ln:
                    break
                ln = ln.strip()
                if " score cp " in ln:
                    sc = int(ln.split(" score cp ")[1].split()[0])
                    skip_mate = False
                elif " score mate " in ln:
                    m = int(ln.split(" score mate ")[1].split()[0])
                    sc = 3000 if m > 0 else -3000
                    skip_mate = True
                if ln.startswith("bestmove "):
                    best = ln.split()[1]
                    break
            if skip_mate or abs(sc) > 3000:
                continue
            mv16 = uci_to_move16(best) or old_mv
            out.extend(struct.pack("<Q16shBBBHB", occ, pcs, max(-30000, min(30000, sc)),
                                   stm, res, min(255, depth), mv16, pad))
    finally:
        try:
            send("quit")
            sf.wait(timeout=2)
        except Exception:
            sf.kill()
    return bytes(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", type=Path, help="Arquivo .bin gerado pelo ./conexo datagen")
    ap.add_argument("--out", type=Path, required=True, help="Arquivo .bin de saída reavaliado pelo Stockfish")
    ap.add_argument("--sf", type=str, default="/usr/games/stockfish")
    ap.add_argument("--depth", type=int, default=10)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--hash", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0, help="Máximo de posições a reavaliar (0 = todas)")
    ap.add_argument("--minutes", type=float, default=0.0, help="Limite de tempo em minutos (0 = até o fim, retomável)")
    ap.add_argument("--batch", type=int, default=1000, help="Posições por bloco por worker")
    args = ap.parse_args()

    total_in = args.input.stat().st_size // 32
    if args.limit > 0:
        total_in = min(total_in, args.limit)
    offset_file = args.out.with_suffix(args.out.suffix + ".offset")
    if offset_file.exists():
        done_in = int(offset_file.read_text().strip() or "0")
    else:
        done_in = (args.out.stat().st_size // 32) if args.out.exists() else 0
    if done_in >= total_in:
        print(f"Nada a fazer: {args.out} já processou {done_in:,}/{total_in:,} posições.")
        return

    args.out.parent.mkdir(parents=True, exist_ok=True)
    print(f"Rescoring Stockfish (depth={args.depth}, workers={args.workers}): "
          f"{args.input} -> {args.out} ({done_in:,}..{total_in:,})", flush=True)
    t0 = time.time()
    deadline = (t0 + args.minutes * 60.0) if args.minutes > 0 else float("inf")
    processed = done_in
    written = 0

    with args.input.open("rb") as fin, args.out.open("ab") as fout:
        fin.seek(done_in * 32)
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            while processed < total_in and time.time() < deadline:
                chunks = []
                for _ in range(args.workers):
                    rem = total_in - processed
                    if rem <= 0:
                        break
                    take = min(args.batch, rem)
                    chunks.append(fin.read(take * 32))
                    processed += take
                futs = [ex.submit(rescore_chunk, ch, args.sf, args.depth, args.hash) for ch in chunks]
                for f in futs:
                    res_bytes = f.result()
                    if res_bytes:
                        fout.write(res_bytes)
                        written += len(res_bytes) // 32
                fout.flush()
                offset_file.write_text(f"{processed}\n")
                dt = max(1e-3, time.time() - t0)
                rate = (processed - done_in) / dt
                eta = (total_in - processed) / max(1e-3, rate)
                print(f"  {processed:,}/{total_in:,} lidas | {written:,} gravadas | "
                      f"{rate:.0f} pos/s | ETA {eta/60:.1f} min", flush=True)

    print(f"Concluído! {processed:,}/{total_in:,} processadas ({written:,} gravadas nesta sessão) em {time.time() - t0:.1f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
