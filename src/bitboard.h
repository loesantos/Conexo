// Rizoma — motor de xadrez neural
// Copyright (C) 2026 Projeto Rizoma
// Licença: GPL-3.0-or-later (veja LICENSE)
//
// Bitboards: tabelas de ataque e magic bitboards para peças deslizantes.

#pragma once

#include "types.h"

namespace rizoma {

inline int popcount(U64 b) { return __builtin_popcountll(b); }
inline int lsb(U64 b) { return __builtin_ctzll(b); }
inline int pop_lsb(U64& b) {
    int s = lsb(b);
    b &= b - 1;
    return s;
}
constexpr U64 bit(int s) { return 1ULL << s; }

constexpr U64 FILE_A_BB = 0x0101010101010101ULL;
constexpr U64 FILE_H_BB = FILE_A_BB << 7;
constexpr U64 RANK_1_BB = 0xFFULL;
constexpr U64 RANK_8_BB = 0xFFULL << 56;
constexpr U64 file_bb(int s) { return FILE_A_BB << file_of(s); }
constexpr U64 rank_bb(int s) { return RANK_1_BB << (8 * rank_of(s)); }

extern U64 PawnAttacks[2][64];
extern U64 KnightAttacks[64];
extern U64 KingAttacks[64];

struct Magic {
    U64 mask;
    U64 magic;
    U64* attacks;
    int shift;
    unsigned index(U64 occ) const { return unsigned(((occ & mask) * magic) >> shift); }
};

extern Magic RookMagics[64];
extern Magic BishopMagics[64];

inline U64 rook_attacks(int s, U64 occ) { return RookMagics[s].attacks[RookMagics[s].index(occ)]; }
inline U64 bishop_attacks(int s, U64 occ) { return BishopMagics[s].attacks[BishopMagics[s].index(occ)]; }
inline U64 queen_attacks(int s, U64 occ) { return rook_attacks(s, occ) | bishop_attacks(s, occ); }

void init_bitboards();

}  // namespace rizoma
