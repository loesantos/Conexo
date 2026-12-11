#!/usr/bin/env bash
# Conexo 5.0 — Pipeline de Treinamento Noturno (CNX5 H1=768 Deep AVX-512 VNNI + Finais + MultiPV Pairwise Ranking)
# Uso: bash train/overnight_cnx5.sh [EPOCHS_MAIN=24] [EPOCHS_POLISH=6]
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$ROOT/../Rizoma/.venv/bin/python"
DATA="$ROOT/../Rizoma/data/lichess_full.bin"
LOG="$ROOT/experiments/overnight_cnx5_$(date +%Y%m%d_%H%M).log"

EPOCHS_1="${1:-24}"
EPOCHS_2="${2:-6}"

mkdir -p "$ROOT/experiments"
exec > >(tee -a "$LOG") 2>&1

echo "================================================================"
echo "Conexo 5.0 (CNX5 H1=768 Deep VNNI) Overnight Pipeline iniciado em $(date)"
echo "Log: $LOG"
echo "Ciclo 1: ${EPOCHS_1} épocas x 16M pos | Ciclo 2 (polish finais+ranking): +${EPOCHS_2} épocas x 16M pos"
echo "================================================================"

cd "$ROOT"
make -j4
make build/libcnx2_fe.so

echo -e "\n[1/3] Treino profundo CNX5 (H1=768, peso de finais + MultiPV Pairwise, ${EPOCHS_1} épocas x 16M)..."
RESUME_FLAG=()
if [[ -f experiments/cnx5_latest.pt ]]; then
  RESUME_FLAG=(--resume experiments/cnx5_latest.pt --reset-schedule)
fi
"$PY" train/train_cnx5.py "$DATA" \
  "${RESUME_FLAG[@]}" \
  --h1 768 \
  --epochs "$EPOCHS_1" \
  --epoch-size 16000000 \
  --val-size 262144 \
  --batch 6144 \
  --lr 2.0e-3 \
  --endgame-boost 1.0 \
  --pair-weight 0.10 \
  --pair-every 4 \
  --out models/conexo5.nnue \
  --ckpt experiments/cnx5_latest.pt

echo -e "\n[2/3] Refinamento de baixa taxa de aprendizado (foco em finais + ranking pareado, +${EPOCHS_2} épocas x 16M)..."
"$PY" train/train_cnx5.py "$DATA" \
  --resume experiments/cnx5_latest.pt \
  --reset-schedule \
  --h1 768 \
  --epochs "$EPOCHS_2" \
  --epoch-size 16000000 \
  --val-size 262144 \
  --batch 6144 \
  --lr 2.5e-4 \
  --endgame-boost 1.0 \
  --pair-weight 0.15 \
  --pair-every 4 \
  --out models/conexo5.nnue \
  --ckpt experiments/cnx5_latest.pt

echo -e "\n[3/3] Validação matinal: integridade VNNI H1=768 + smoke + Rizoma 0.9 + Stockfish 16 (3000 Elo)..."
./conexo --cnx5 nnuecheck
./conexo --cnx5 bench 8
python3 tests/smoke.py
python3 experiments/stockfish_ladder.py --eval models/conexo5.nnue --opponent ../Rizoma/rizoma --elo 0 --games 8 --ms 100 --threads 1 --pgn experiments/overnight_cnx5_vs_rizoma.pgn || true
python3 experiments/stockfish_ladder.py --eval models/conexo5.nnue --elo 3000 --games 4 --ms 100 --threads 1 --pgn experiments/overnight_cnx5_vs_sf3000.pgn || true

echo "================================================================"
echo "Conexo 5.0 Overnight Pipeline concluído em $(date)"
echo "Para ativar no PiChess: troque --cnx4 por --cnx5 em Conexo/iniciar_conexo.sh"
echo "================================================================"
