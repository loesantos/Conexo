// Conexo • SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "movegen.h"
#include <array>
#include <vector>

namespace rizoma::policy {

// Each relation block counts links to six friendly and six opposing piece types.
enum Feature {
    Mover = 0, Captured = Mover + 6, Promotion = Captured + 6,
    Castle = Promotion + 4, Ep, Check, ExchangeSafe, Phase, FromFile, FromRank,
    ToFile, ToRank, RootValue, ChildValue, ValueChange,
    FromIncoming, FromOutgoing = FromIncoming + 12, ToIncoming = FromOutgoing + 12,
    ToOutgoing = ToIncoming + 12, Inputs = ToOutgoing + 12
};
constexpr int Hidden = 32;
using Features = std::array<float, Inputs>;

// Conexo Policy v2 (CONEXO2): 128 rich relational/tactical/cross-move features + DeepSets MLP (128 -> 128 -> 64 -> 1).
constexpr int InputsV2 = 128;
constexpr int Hidden1V2 = 128;
constexpr int Hidden2V2 = 64;
using FeaturesV2 = std::array<float, InputsV2>;

Features describe(Position& pos, Move move, int root_cp);
void describe_batch_v2(Position& pos, const MoveList& legal, int root_cp, std::vector<FeaturesV2>& out);
bool load(const std::string& path, std::string& error);
bool available();
int version();  // 0 = none, 1 = CONEXO1, 2 = CONEXO2
float logit(const Features& input);
void score_moves(Position& pos, const MoveList& legal, int root_cp, std::vector<float>& out);
void score_hybrid(Position& pos, const MoveList& legal, int root_cp, int lbm_weight, std::vector<float>& out);
bool hybrid_available(int lbm_weight);
int extract();        // Training stream, one tab-separated FEN and target move per line.
int extract_moves();  // Training stream with UCI move identities for MultiPV alignment.
int extract_v2();     // Training stream with 128-dim v2 features + UCI move identities.
int extract_legal();  // Fast STM-canonical board + exact legal move mask stream for LBM policy.
}
