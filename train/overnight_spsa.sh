#!/usr/bin/env bash
# Conexo — Pipeline noturno de SPSA Tuning + validação SPRT automática
# Uso:
#   bash train/overnight_spsa.sh                          # padrão: preset margins, 500 iters x 16g (2+0.02, ~6h)
#   PRESET=deep MINUTES=420 bash train/overnight_spsa.sh  # calibra margens no regime de podas profundas
#   ITERS=250 MINUTES=180 bash train/overnight_spsa.sh    # sessão mais curta (~3h)
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PRESET="${PRESET:-margins}"
ITERS="${ITERS:-500}"
GPI="${GPI:-16}"
TC="${TC:-2+0.02}"
CONC="${CONC:-3}"
MINUTES="${MINUTES:-420}"
STATE="${STATE:-$ROOT/experiments/spsa_${PRESET}.json}"
LOG="${LOG:-$ROOT/experiments/spsa_${PRESET}.log}"
RUN_SPRT="${RUN_SPRT:-1}"
BASE_BIN="${BASE_BIN:-$ROOT/conexo_tune}"

echo "================================================================"
echo "Conexo SPSA Noturno"
echo "  Preset     : $PRESET"
echo "  Orçamento  : até $ITERS iters x $GPI jogos | TC=$TC | Conc=$CONC | Limite=${MINUTES}m"
echo "  Checkpoint : $STATE"
echo "  Log        : $LOG"
echo "================================================================"

if [[ ! -x "$ROOT/conexo_tune" ]]; then
  echo "[1/3] Compilando ./conexo_tune (make tune)..."
  make -j4 tune
fi

echo "[2/3] Executando SPSA (retomável com --resume)..."
python3 -u train/spsa_tune.py \
  --preset "$PRESET" \
  --iterations "$ITERS" \
  --games-per-iter "$GPI" \
  --tc "$TC" \
  --concurrency "$CONC" \
  --minutes "$MINUTES" \
  --state "$STATE" \
  --resume 2>&1 | tee -a "$LOG"

if [[ "$RUN_SPRT" == "1" && -x "$BASE_BIN" && -f "$STATE" ]]; then
  echo "[3/3] Extraindo parâmetros sintonizados e lançando SPRT 5+0.05 contra Conexo 6.0..."
  EXTRA_FLAGS="$(python3 train/spsa_tune.py --print-only --state "$STATE" | awk '/^--- EXTRA_NEW/{f=1;next} f{print;exit}')"
  echo "  EXTRA_NEW=$EXTRA_FLAGS"
  EXTRA_NEW="$EXTRA_FLAGS" bash experiments/run_sprt.sh ./conexo_tune "$BASE_BIN" 5+0.05 0 5 "$CONC"
else
  echo "[3/3] Validação SPRT pulada (RUN_SPRT=$RUN_SPRT ou baseline ausente)."
fi
