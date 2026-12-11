#!/usr/bin/env bash
# Conexo 4.0 — Pipeline de Treinamento Noturno (CNX4 Deep AVX-512 VNNI + Self-Play Curioso + Validação Stockfish)
# Uso: bash train/overnight_train.sh [EPOCHS_LICHESS=24] [SELFPLAY_GAMES=300] [EPOCHS_FINETUNE=6]
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$ROOT/../Rizoma/.venv/bin/python"
DATA="$ROOT/../Rizoma/data/lichess_full.bin"
LOG="$ROOT/experiments/overnight_cnx4_$(date +%Y%m%d_%H%M).log"

EPOCHS_1="${1:-24}"
SP_GAMES="${2:-300}"
EPOCHS_2="${3:-6}"

mkdir -p "$ROOT/experiments"
exec > >(tee -a "$LOG") 2>&1

echo "================================================================"
echo "Conexo 4.0 (CNX4 Deep VNNI) Overnight Pipeline iniciado em $(date)"
echo "Log: $LOG"
echo "Ciclo 1: ${EPOCHS_1} épocas x 16M pos (~384M pos) | Ciclo 2: ${SP_GAMES} jogos Self-Play | Ciclo 3: +${EPOCHS_2} épocas fine-tune"
echo "================================================================"

cd "$ROOT"
make -j4
make build/libcnx2_fe.so

echo -e "\n[1/4] Treino profundo CNX4 na base Lichess (${EPOCHS_1} épocas x 16M posições)..."
RESUME_FLAG=()
if [[ -f experiments/cnx4_latest.pt ]]; then
  RESUME_FLAG=(--resume experiments/cnx4_latest.pt --reset-schedule)
fi
"$PY" train/train_cnx4.py "$DATA" \
  "${RESUME_FLAG[@]}" \
  --epochs "$EPOCHS_1" \
  --epoch-size 16000000 \
  --val-size 262144 \
  --batch 8192 \
  --lr 2.0e-3 \
  --out models/conexo4.nnue \
  --ckpt experiments/cnx4_latest.pt

echo -e "\n[2/4] Gerando posições de Self-Play por Curiosidade (${SP_GAMES} partidas em 4 threads, depth 7)..."
python3 train/curiosity_selfplay.py \
  --net models/conexo4.nnue \
  --out experiments/curiosity_cnx4.bin \
  --games "$SP_GAMES" \
  --depth 7 \
  --threads 4 \
  --cp-thresh 75

echo -e "\n[3/4] Fine-tuning CNX4 misturando Lichess + 15% Self-Play Curioso (+${EPOCHS_2} épocas x 12M)..."
"$PY" train/train_cnx4.py "$DATA" \
  --resume experiments/cnx4_latest.pt \
  --reset-schedule \
  --extra-data experiments/curiosity_cnx4.bin \
  --extra-frac 0.15 \
  --epochs "$EPOCHS_2" \
  --epoch-size 12000000 \
  --val-size 262144 \
  --batch 8192 \
  --lr 3e-4 \
  --out models/conexo4.nnue \
  --ckpt experiments/cnx4_latest.pt

echo -e "\n[4/4] Validação matinal: integridade VNNI (nnuecheck + smoke) e escada Stockfish 16..."
printf "setoption name EvalFile value models/conexo4.nnue\nnnuecheck\nbench 8\nquit\n" | ./conexo
python3 tests/smoke.py
python3 experiments/stockfish_ladder.py --eval models/conexo4.nnue --elo 2850 --games 4 --ms 100 --threads 1 --pgn experiments/overnight_cnx4_vs_sf2850.pgn
python3 experiments/stockfish_ladder.py --eval models/conexo4.nnue --elo 3000 --games 4 --ms 100 --threads 1 --pgn experiments/overnight_cnx4_vs_sf3000.pgn

echo "================================================================"
echo "Conexo 4.0 Overnight Pipeline concluído em $(date)"
echo "================================================================"
