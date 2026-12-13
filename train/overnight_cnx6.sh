#!/usr/bin/env bash
# Conexo 6.0 (CNX6) — Treino noturno com dados próprios (WDL) + Lichess + validação SPRT automática
# Uso: bash train/overnight_cnx6.sh [SELFPLAY_BIN=experiments/selfplay_cnx5.bin] [EPOCHS=12] [WDL_LAMBDA=0.75] [SP_RATIO=0.50]
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$ROOT/../Rizoma/.venv/bin/python"
SELFPLAY="${1:-experiments/selfplay_cnx5.bin}"
EPOCHS="${2:-12}"
WDL_LAMBDA="${3:-0.75}"
SP_RATIO="${4:-0.50}"
LOG="$ROOT/experiments/overnight_cnx6_$(date +%Y%m%d_%H%M).log"

mkdir -p "$ROOT/experiments"
exec > >(tee -a "$LOG") 2>&1

cd "$ROOT"
make build/libcnx2_fe.so

echo "================================================================"
echo "Conexo 6.0 (CNX6 Mixed WDL) iniciado em $(date)"
echo "Self-play: $SELFPLAY | Épocas: $EPOCHS | λ=$WDL_LAMBDA | sp_ratio=$SP_RATIO"
echo "================================================================"

RESUME_ARGS=()
if [[ -f experiments/cnx5_latest.pt ]]; then
  RESUME_ARGS=(--resume experiments/cnx5_latest.pt --reset-schedule)
fi

"$PY" train/train_cnx6.py \
  "${RESUME_ARGS[@]}" \
  --selfplay "$SELFPLAY" \
  --selfplay-ratio "$SP_RATIO" \
  --wdl-lambda "$WDL_LAMBDA" \
  --h1 768 \
  --epochs "$EPOCHS" \
  --epoch-size 16000000 \
  --batch 6144 \
  --lr 5.0e-4 \
  --endgame-boost 1.0 \
  --pair-weight 0.10 \
  --out models/conexo6.nnue \
  --ckpt experiments/cnx6_latest.pt

echo -e "\n[Verificação] Integridade VNNI H1=768 na nova rede models/conexo6.nnue..."
./conexo --cnx5 --eval models/conexo6.nnue nnuecheck

if [[ -x tools/fastchess/fastchess && -f tools/books/UHO_Lichess_4852_v1.epd ]]; then
  echo -e "\n[SPRT] Validando CNX6 vs CNX5 (5+0.05s, [0, 5] Elo)..."
  EXTRA_NEW="option.EvalFile=models/conexo6.nnue" \
  EXTRA_BASE="option.EvalFile=models/conexo5.nnue" \
  PGN_OUT="$ROOT/experiments/sprt_cnx6_vs_cnx5.pgn" \
  bash experiments/run_sprt.sh ./conexo ./conexo 5+0.05 0 5 3 || true
fi

echo "CNX6 pipeline concluído em $(date)"
