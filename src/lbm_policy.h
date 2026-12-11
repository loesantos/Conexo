// Conexo 4.0 • SPDX-License-Identifier: GPL-3.0-or-later
// LBM-BounceBack Policy (LBM1): Porous-Media Lattice-Boltzmann Streaming + Partial Bounce-Back +
// Opposing-Ray Collision + Global Attention, AVX-512 accelerated.
#pragma once

#include <string>
#include <vector>

#include "movegen.h"

namespace rizoma::lbm_policy {

bool load(const std::string& path, std::string& error);
bool available();
const std::string& loaded_path();

// Scores all legal moves in `legal` (exact legal-move masking). Optionally writes win-prob logit.
void score_moves(const Position& pos, const MoveList& legal, std::vector<float>& out, float* value_logit = nullptr);

}  // namespace rizoma::lbm_policy
