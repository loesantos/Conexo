// Rizoma — motor de xadrez neural
// Copyright (C) 2026 Projeto Rizoma
// Licença: GPL-3.0-or-later (veja LICENSE)

#include "bitboard.h"

namespace rizoma {

U64 PawnAttacks[2][64];
U64 KnightAttacks[64];
U64 KingAttacks[64];
Magic RookMagics[64];
Magic BishopMagics[64];

namespace {

U64 RookTable[0x19000];   // 102400 entradas
U64 BishopTable[0x1480];  // 5248 entradas

const int RookDirs[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
const int BishopDirs[4][2] = {{1, 1}, {1, -1}, {-1, 1}, {-1, -1}};

U64 step(int s, int df, int dr) {
    int f = file_of(s) + df, r = rank_of(s) + dr;
    return (f >= 0 && f < 8 && r >= 0 && r < 8) ? bit(make_sq(f, r)) : 0;
}

// Ataque deslizante calculado raio a raio (lento; usado só para montar as tabelas).
U64 slide(int s, U64 occ, const int dirs[4][2]) {
    U64 att = 0;
    for (int d = 0; d < 4; ++d) {
        int f = file_of(s), r = rank_of(s);
        while (true) {
            f += dirs[d][0];
            r += dirs[d][1];
            if (f < 0 || f > 7 || r < 0 || r > 7) break;
            int t = make_sq(f, r);
            att |= bit(t);
            if (occ & bit(t)) break;
        }
    }
    return att;
}

U64 rng_state = 0x9E3779B97F4A7C15ULL;
U64 rng() {
    rng_state ^= rng_state >> 12;
    rng_state ^= rng_state << 25;
    rng_state ^= rng_state >> 27;
    return rng_state * 2685821657736338717ULL;
}
U64 sparse_rand() { return rng() & rng() & rng(); }

// Procura números mágicos em tempo de execução (leva poucos milissegundos).
void init_magics(Magic* magics, U64* table, const int dirs[4][2]) {
    static U64 occs[4096], refs[4096];
    static int epoch[4096];
    int count = 0;
    U64* ptr = table;
    for (int s = 0; s < 64; ++s) {
        U64 edges = ((RANK_1_BB | RANK_8_BB) & ~rank_bb(s)) | ((FILE_A_BB | FILE_H_BB) & ~file_bb(s));
        Magic& m = magics[s];
        m.mask = slide(s, 0, dirs) & ~edges;
        m.shift = 64 - popcount(m.mask);
        m.attacks = ptr;

        int size = 0;
        U64 b = 0;
        do {  // enumera todos os subconjuntos da máscara (Carry-Rippler)
            occs[size] = b;
            refs[size] = slide(s, b, dirs);
            ++size;
            b = (b - m.mask) & m.mask;
        } while (b);

        while (true) {
            m.magic = sparse_rand();
            if (popcount((m.magic * m.mask) >> 56) < 6) continue;
            ++count;
            bool ok = true;
            for (int i = 0; i < size && ok; ++i) {
                unsigned idx = m.index(occs[i]);
                if (epoch[idx] < count) {
                    epoch[idx] = count;
                    m.attacks[idx] = refs[i];
                } else if (m.attacks[idx] != refs[i]) {
                    ok = false;
                }
            }
            if (ok) break;
        }
        ptr += size;
    }
}

}  // namespace

void init_bitboards() {
    for (int s = 0; s < 64; ++s) {
        PawnAttacks[WHITE][s] = step(s, -1, 1) | step(s, 1, 1);
        PawnAttacks[BLACK][s] = step(s, -1, -1) | step(s, 1, -1);
        KnightAttacks[s] = step(s, 1, 2) | step(s, 2, 1) | step(s, 2, -1) | step(s, 1, -2) |
                           step(s, -1, -2) | step(s, -2, -1) | step(s, -2, 1) | step(s, -1, 2);
        KingAttacks[s] = step(s, 1, 0) | step(s, 1, 1) | step(s, 0, 1) | step(s, -1, 1) |
                         step(s, -1, 0) | step(s, -1, -1) | step(s, 0, -1) | step(s, 1, -1);
    }
    init_magics(RookMagics, RookTable, RookDirs);
    init_magics(BishopMagics, BishopTable, BishopDirs);
}

}  // namespace rizoma
