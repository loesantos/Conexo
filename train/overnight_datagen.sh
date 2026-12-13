#!/usr/bin/env bash
# Conexo — Geração noturna de dados de autojogo com rótulos WDL (32B .bin)
# Uso: bash train/overnight_datagen.sh [MINUTES=480] [THREADS=3] [NODES=5000] [OUT=experiments/selfplay_cnx5.bin]
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
MINUTES="${1:-480}"
THREADS="${2:-3}"
NODES="${3:-5000}"
OUT="${4:-experiments/selfplay_cnx5.bin}"
LOG="$ROOT/experiments/datagen_$(date +%Y%m%d_%H%M).log"

mkdir -p "$ROOT/experiments"
exec > >(tee -a "$LOG") 2>&1

cd "$ROOT"
if [[ ! -x ./conexo ]]; then
  make pgo
fi

echo "Iniciando datagen noturno em $(date)"
echo "Log: $LOG | Saída: $OUT (append) | Tempo: ${MINUTES} min | Threads: ${THREADS} | Nós/lance: ${NODES}"

./conexo --cnx5 datagen \
  --out "$OUT" \
  --positions 0 \
  --minutes "$MINUTES" \
  --threads "$THREADS" \
  --nodes "$NODES" \
  --hash 8

TOTAL_BYTES=$(stat -c%s "$OUT" 2>/dev/null || echo 0)
TOTAL_POS=$((TOTAL_BYTES / 32))
echo "Datagen noturno encerrado em $(date) | Total acumulado em $OUT: ${TOTAL_POS} posições ($((TOTAL_BYTES / 1048576)) MiB)"
