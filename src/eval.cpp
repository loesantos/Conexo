// Rizoma — motor de xadrez neural
// Copyright (C) 2026 Projeto Rizoma
// Licença: GPL-3.0-or-later (veja LICENSE)
//
// Avaliação clássica com interpolação meio-jogo/final. As tabelas de posição são
// geradas por fórmulas simples (centralização, avanço), não copiadas de outro motor.

#include "eval.h"

#include <cstdlib>

namespace rizoma {

const int PieceValueMg[6] = {100, 320, 335, 480, 960, 0};
const int PieceValueEg[6] = {125, 300, 320, 530, 950, 0};

namespace {

int PstMg[6][64], PstEg[6][64];  // do ponto de vista das brancas
U64 PassedMask[2][64];
U64 AdjacentFiles[8];

const int PhaseWeight[6] = {0, 1, 1, 2, 4, 0};
const int PassedMg[8] = {0, 5, 10, 15, 25, 45, 70, 0};
const int PassedEg[8] = {0, 10, 20, 35, 60, 95, 140, 0};

int centrality(int s) {  // de -7 (canto) a -1 (centro)
    int f = file_of(s), r = rank_of(s);
    int df = f < 4 ? 3 - f : f - 4;
    int dr = r < 4 ? 3 - r : r - 4;
    return -(df + dr) - 1;
}

struct Score {
    int mg = 0, eg = 0;
    void add(int m, int e) {
        mg += m;
        eg += e;
    }
};

}  // namespace

void init_eval() {
    for (int s = 0; s < 64; ++s) {
        const int f = file_of(s), r = rank_of(s), c = centrality(s) + 4;  // c: -3..3

        // Peão: avançar vale; peões centrais avançados valem mais no meio-jogo.
        static const int pawnMg[8] = {0, 0, 4, 8, 16, 28, 50, 0};
        static const int pawnEg[8] = {0, 5, 8, 16, 30, 50, 80, 0};
        PstMg[PAWN][s] = pawnMg[r] + ((f == 3 || f == 4) && r >= 2 && r <= 4 ? 12 : 0);
        PstEg[PAWN][s] = pawnEg[r];

        PstMg[KNIGHT][s] = 6 * c - (r == 0 ? 8 : 0);
        PstEg[KNIGHT][s] = 5 * c;
        PstMg[BISHOP][s] = 3 * c - (r == 0 ? 6 : 0);
        PstEg[BISHOP][s] = 3 * c;
        PstMg[ROOK][s] = (r == 6 ? 20 : 0) + ((f == 3 || f == 4) ? 5 : 0);
        PstEg[ROOK][s] = (r == 6 ? 15 : 0);
        PstMg[QUEEN][s] = 2 * c;
        PstEg[QUEEN][s] = 4 * c;

        // Rei: abrigado nos cantos no meio-jogo, centralizado no final.
        int km = r == 0 ? 0 : (r == 1 ? -20 : -45);
        if (r == 0 && (f <= 2 || f >= 6)) km += 15;
        PstMg[KING][s] = km;
        PstEg[KING][s] = 8 * c;
    }

    for (int f = 0; f < 8; ++f)
        AdjacentFiles[f] = (f > 0 ? FILE_A_BB << (f - 1) : 0) | (f < 7 ? FILE_A_BB << (f + 1) : 0);

    for (int s = 0; s < 64; ++s) {
        U64 files = (FILE_A_BB << file_of(s)) | AdjacentFiles[file_of(s)];
        U64 ahead_w = 0, ahead_b = 0;
        for (int r = rank_of(s) + 1; r < 8; ++r) ahead_w |= RANK_1_BB << (8 * r);
        for (int r = rank_of(s) - 1; r >= 0; --r) ahead_b |= RANK_1_BB << (8 * r);
        PassedMask[WHITE][s] = files & ahead_w;
        PassedMask[BLACK][s] = files & ahead_b;
    }
}

namespace {

Score evaluate_side(const Position& pos, Color us, U64 enemy_pawn_attacks) {
    Score sc;
    const Color them = ~us;
    const U64 occ = pos.occupied;
    const U64 own = pos.color_bb[us];
    const U64 our_pawns = pos.pieces(us, PAWN), their_pawns = pos.pieces(them, PAWN);
    const U64 mobility_area = ~own & ~enemy_pawn_attacks;

    for (int pt = PAWN; pt <= KING; ++pt) {
        U64 b = pos.pieces(us, PieceType(pt));
        while (b) {
            const int s = pop_lsb(b);
            const int rs = relative_sq(us, s);
            sc.add(PieceValueMg[pt] + PstMg[pt][rs], PieceValueEg[pt] + PstEg[pt][rs]);

            switch (pt) {
                case PAWN: {
                    const int rr = relative_rank(us, s);
                    if (!(PassedMask[us][s] & their_pawns)) sc.add(PassedMg[rr], PassedEg[rr]);
                    if (!(AdjacentFiles[file_of(s)] & our_pawns)) sc.add(-10, -15);
                    break;
                }
                case KNIGHT: {
                    int m = popcount(KnightAttacks[s] & mobility_area);
                    sc.add(4 * (m - 4), 4 * (m - 4));
                    break;
                }
                case BISHOP: {
                    int m = popcount(bishop_attacks(s, occ) & mobility_area);
                    sc.add(5 * (m - 6), 5 * (m - 6));
                    break;
                }
                case ROOK: {
                    int m = popcount(rook_attacks(s, occ) & mobility_area);
                    sc.add(2 * (m - 7), 4 * (m - 7));
                    const U64 file = FILE_A_BB << file_of(s);
                    if (!(file & our_pawns)) {
                        if (!(file & their_pawns))
                            sc.add(25, 10);
                        else
                            sc.add(12, 5);
                    }
                    break;
                }
                case QUEEN: {
                    int m = popcount(queen_attacks(s, occ) & mobility_area);
                    sc.add(1 * (m - 13), 2 * (m - 13));
                    break;
                }
                case KING: {
                    // Escudo de peões: peões próprios nas duas fileiras à frente do rei.
                    U64 front = 0;
                    const int f = file_of(s);
                    for (int df = -1; df <= 1; ++df) {
                        int ff = f + df;
                        if (ff < 0 || ff > 7) continue;
                        for (int dr = 1; dr <= 2; ++dr) {
                            int rr = rank_of(s) + (us == WHITE ? dr : -dr);
                            if (rr >= 0 && rr < 8) front |= bit(make_sq(ff, rr));
                        }
                    }
                    sc.add(10 * popcount(front & our_pawns), 0);
                    break;
                }
            }
        }
    }

    // Peões dobrados
    for (int f = 0; f < 8; ++f) {
        int n = popcount(our_pawns & (FILE_A_BB << f));
        if (n > 1) sc.add(-10 * (n - 1), -20 * (n - 1));
    }
    // Par de bispos
    if (popcount(pos.pieces(us, BISHOP)) >= 2) sc.add(30, 50);
    return sc;
}

U64 pawn_attacks(U64 pawns, Color c) {
    if (c == WHITE) return ((pawns & ~FILE_A_BB) << 7) | ((pawns & ~FILE_H_BB) << 9);
    return ((pawns & ~FILE_A_BB) >> 9) | ((pawns & ~FILE_H_BB) >> 7);
}

}  // namespace

nnue::EvalOut evaluate_full(const Position& pos) {
    if (nnue::enabled()) return nnue::evaluate(pos.accumulator(), pos);
    return {classical_evaluate(pos), 0};
}

int evaluate(const Position& pos) {
    if (nnue::enabled()) return nnue::evaluate_fast(pos.accumulator(), pos);
    return classical_evaluate(pos);
}

int classical_evaluate(const Position& pos) {
    Score w = evaluate_side(pos, WHITE, pawn_attacks(pos.pieces(BLACK, PAWN), BLACK));
    Score b = evaluate_side(pos, BLACK, pawn_attacks(pos.pieces(WHITE, PAWN), WHITE));

    int phase = 0;
    for (int pt = KNIGHT; pt <= QUEEN; ++pt) phase += PhaseWeight[pt] * popcount(pos.pieces(PieceType(pt)));
    if (phase > 24) phase = 24;

    const int mg = w.mg - b.mg, eg = w.eg - b.eg;
    int score = (mg * phase + eg * (24 - phase)) / 24;
    if (pos.stm == BLACK) score = -score;
    return score + 10;  // bônus de ter a vez
}

}  // namespace rizoma
