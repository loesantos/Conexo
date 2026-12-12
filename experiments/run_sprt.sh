#!/usr/bin/env bash
# Conexo — Runner SPRT oficial com fastchess + livro UHO (Stockfish)
# Uso:
#   bash experiments/run_sprt.sh <conexo_novo> <conexo_base> [TC=5+0.05] [ELO0=0] [ELO1=5] [CONCURRENCY=3]
# Exemplo (simplificação):
#   bash experiments/run_sprt.sh ./conexo /tmp/conexo_base 5+0.05 -3 1 3
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
FASTCHESS="$ROOT/tools/fastchess/fastchess"
BOOK="$ROOT/tools/books/UHO_Lichess_4852_v1.epd"

NEW_BIN="${1:?Informe o binário candidato (ex.: ./conexo)}"
BASE_BIN="${2:?Informe o binário de referência (ex.: tools/baselines/conexo_base)}"
TC="${3:-5+0.05}"
ELO0="${4:-0}"
ELO1="${5:-5}"
CONC="${6:-3}"
THREADS="${THREADS:-1}"
HASH="${HASH:-16}"
EXTRA_NEW="${EXTRA_NEW:-}"
EXTRA_BASE="${EXTRA_BASE:-}"
PGN_OUT="${PGN_OUT:-$ROOT/experiments/sprt_$(date +%Y%m%d_%H%M).pgn}"

if [[ ! -x "$FASTCHESS" ]]; then
  echo "ERRO: fastchess não encontrado em $FASTCHESS" >&2
  exit 1
fi
if [[ ! -f "$BOOK" ]]; then
  echo "ERRO: livro UHO não encontrado em $BOOK" >&2
  exit 1
fi

echo "================================================================"
echo "Conexo SPRT (fastchess)"
echo "  Novo : $NEW_BIN (--cnx5 $EXTRA_NEW)"
echo "  Base : $BASE_BIN (--cnx5 $EXTRA_BASE)"
echo "  TC   : $TC | Threads=$THREADS | Hash=$HASH MiB | Concurrency=$CONC"
echo "  SPRT : [$ELO0, $ELO1] alpha=0.05 beta=0.05 (logistic, pentanomial)"
echo "  PGN  : $PGN_OUT"
echo "================================================================"

exec "$FASTCHESS" \
  -engine cmd="$NEW_BIN" args="--cnx5" name=conexo_novo ${EXTRA_NEW} \
  -engine cmd="$BASE_BIN" args="--cnx5" name=conexo_base ${EXTRA_BASE} \
  -each tc="$TC" option.Threads="$THREADS" option.Hash="$HASH" \
  -openings file="$BOOK" format=epd order=random \
  -rounds 20000 -games 2 -repeat -concurrency "$CONC" \
  -recover -ratinginterval 20 \
  -sprt elo0="$ELO0" elo1="$ELO1" alpha=0.05 beta=0.05 model=logistic \
  -pgnout file="$PGN_OUT"
