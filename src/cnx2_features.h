// Conexo 2.0 • SPDX-License-Identifier: GPL-3.0-or-later
// Shared positional (8 King Buckets + horizontal mirroring) and relational (768 Conexo graph/tactical)
// feature extractor used identically by the C++ engine and the PyTorch training pipeline.
#pragma once

#include <array>
#include <cstdint>

#include "bitboard.h"
#include "types.h"

namespace rizoma::cnx2 {

constexpr int KING_BUCKETS = 8;
constexpr int POS_INPUTS = KING_BUCKETS * 768;  // 6144
constexpr int REL_INPUTS = 768;                 // 576 piece-to-piece edges + 192 tactical/structural states
constexpr int OUTPUT_BUCKETS = 8;
constexpr int MAX_REL_ACTIVE = 128;             // Cap for compact PyTorch batching (typical ~25-55)

// Precomputed pawn structure masks (initialized once alongside bitboards).
extern U64 PassedMask[2][64];
extern U64 AdjacentFiles[8];
extern U64 OutpostSpan[2][64];

void init_features();

inline int king_bucket(Color persp, int ksq) {
    const int rk = relative_rank(persp, ksq);
    const int fk = file_of(ksq);
    const int mf = fk >= 4 ? (7 - fk) : fk;  // 0=edge(a/h), 1=b/g, 2=c/f, 3=center(d/e)
    return (rk >> 1) * 2 + (mf >> 1);        // 0..7
}

inline bool king_mirror(int ksq) { return file_of(ksq) >= 4; }

inline int pos_feature(Color persp, int ksq, Piece p, int sq) {
    const int b = king_bucket(persp, ksq);
    const int rel = (color_of(p) == persp) ? 0 : 1;
    int s = (persp == WHITE) ? sq : (sq ^ 56);
    if (king_mirror(ksq)) s ^= 7;
    return ((b * 2 + rel) * 6 + type_of(p)) * 64 + s;
}

inline int output_bucket(U64 occupied) {
    int b = (popcount(occupied) - 2) / 4;
    return b < 0 ? 0 : (b >= OUTPUT_BUCKETS ? OUTPUT_BUCKETS - 1 : b);
}

struct RelMask {
    U64 words[REL_INPUTS / 64]{};  // 12 x 64 = 768 binary relational features
    inline void set(int idx) { words[idx >> 6] |= (1ULL << (idx & 63)); }
};

// Extracts the exact 768-bit relational feature masks for WHITE (out[0]) and BLACK (out[1]) perspectives.
void extract_relational_masks(const Piece board[64], const U64 pieces_bb[12], const U64 color_bb[2],
                              U64 occupied, int wk_sq, int bk_sq, RelMask out[2]);

}  // namespace rizoma::cnx2
