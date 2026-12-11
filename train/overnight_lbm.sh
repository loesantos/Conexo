#!/usr/bin/env bash
# Conexo 4.0 — Treino Noturno da Política LBM-BounceBack (S-A-S-A, D=96, C=12) sobre 3.5M+ amostras Stockfish MultiPV
# Uso: bash train/overnight_lbm.sh [STAGES=4] [EXTRA_PER_STAGE=400000] [EPOCHS_PER_STAGE=2]
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$ROOT/../Rizoma/.venv/bin/python"
LOG="$ROOT/experiments/overnight_lbm_$(date +%Y%m%d_%H%M).log"

STAGES="${1:-4}"
EXTRA="${2:-400000}"
EPOCHS="${3:-2}"

mkdir -p "$ROOT/experiments"
exec > >(tee -a "$LOG") 2>&1

echo "================================================================"
echo "Conexo 4.0 LBM-BounceBack Overnight Policy Training iniciado em $(date)"
echo "Stages: $STAGES x ($EXTRA pos x $EPOCHS epocas) = ~$((STAGES * EXTRA * EPOCHS)) amostras"
echo "================================================================"

cd "$ROOT"
make -j4

LR="6e-4"
for ((s = 0; s < STAGES; s++)); do
  SKIP=$((800000 + s * (EXTRA + 50000)))
  if ((s == 2)); then LR="3e-4"; fi
  if ((s >= 3)); then LR="1.5e-4"; fi
  echo -e "\n[Stage $((s + 1))/$STAGES] skip=$SKIP extra=$EXTRA epochs=$EPOCHS lr=$LR"
  RESUME=()
  if [[ -f experiments/lbm_policy_latest.pt ]]; then
    RESUME=(--resume experiments/lbm_policy_latest.pt)
  fi
  "$PY" train/train_lbm_policy.py \
    "${RESUME[@]}" \
    --extra "$EXTRA" \
    --skip-lines "$SKIP" \
    --epochs "$EPOCHS" \
    --batch 128 \
    --lr "$LR" \
    --seed $((100 + s)) \
    --out models/lbm_policy.bin \
    --ckpt experiments/lbm_policy_latest.pt
done

echo "================================================================"
echo "LBM-BounceBack Overnight Training concluído em $(date)"
echo "================================================================"
