// Rizoma — motor de xadrez neural
// Copyright (C) 2026 Projeto Rizoma
// Licença: GPL-3.0-or-later (veja LICENSE)
//
// Avaliação clássica (fase F0) e ponte para o tático NNUE (fase F1).
// Valores em centipeões, do ponto de vista de quem joga.

#pragma once

#include "position.h"

namespace rizoma {

extern const int PieceValueMg[6];
extern const int PieceValueEg[6];

void init_eval();
// Avaliação usada pela busca: o NNUE, se houver rede carregada; senão a clássica.
nnue::EvalOut evaluate_full(const Position& pos);
int evaluate(const Position& pos);
int classical_evaluate(const Position& pos);

}  // namespace rizoma
