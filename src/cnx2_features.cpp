// Conexo 2.0 • SPDX-License-Identifier: GPL-3.0-or-later
#include "cnx2_features.h"

namespace rizoma::cnx2 {

U64 PassedMask[2][64];
U64 AdjacentFiles[8];
U64 OutpostSpan[2][64];

namespace {
bool Inited = false;
constexpr U64 CENTER_BB = 0x00003C3C3C3C0000ULL;  // c3..f6

inline U64 pawn_attacks_bb(U64 pawns, Color c) {
    if (c == WHITE) return ((pawns & ~FILE_A_BB) << 7) | ((pawns & ~FILE_H_BB) << 9);
    return ((pawns & ~FILE_A_BB) >> 9) | ((pawns & ~FILE_H_BB) >> 7);
}
}  // namespace

void init_features() {
    if (Inited) return;
    for (int f = 0; f < 8; ++f) {
        AdjacentFiles[f] = (f > 0 ? (FILE_A_BB << (f - 1)) : 0ULL) |
                           (f < 7 ? (FILE_A_BB << (f + 1)) : 0ULL);
    }
    for (int s = 0; s < 64; ++s) {
        const U64 adj = AdjacentFiles[file_of(s)];
        const U64 files = (FILE_A_BB << file_of(s)) | adj;
        U64 ahead_w = 0, ahead_b = 0;
        for (int r = rank_of(s) + 1; r < 8; ++r) ahead_w |= RANK_1_BB << (8 * r);
        for (int r = rank_of(s) - 1; r >= 0; --r) ahead_b |= RANK_1_BB << (8 * r);
        PassedMask[WHITE][s] = files & ahead_w;
        PassedMask[BLACK][s] = files & ahead_b;
        OutpostSpan[WHITE][s] = adj & ahead_w;
        OutpostSpan[BLACK][s] = adj & ahead_b;
    }
    Inited = true;
}

void extract_relational_masks(const Piece board[64], const U64 pieces_bb[12], const U64 color_bb[2],
                              U64 occupied, int wk_sq, int bk_sq, RelMask out[2]) {
    out[WHITE] = RelMask{};
    out[BLACK] = RelMask{};

    U64 atk_by[2][6]{};
    U64 atk_all[2]{};
    U64 atk_2plus[2]{};
    U64 sq_atk[64]{};  // cache per-piece attacks so Block B never recomputes magic bitboards!

    auto add_atk = [&](Color c, U64 a) {
        atk_2plus[c] |= (atk_all[c] & a);
        atk_all[c] |= a;
    };

    for (int ci = 0; ci < 2; ++ci) {
        const Color c = Color(ci);
        // Pawns: track left and right attacks separately so double pawn attacks are counted in atk_2plus.
        const U64 pawns = pieces_bb[make_piece(c, PAWN)];
        const U64 p_left = (c == WHITE) ? ((pawns & ~FILE_A_BB) << 7) : ((pawns & ~FILE_A_BB) >> 9);
        const U64 p_right = (c == WHITE) ? ((pawns & ~FILE_H_BB) << 9) : ((pawns & ~FILE_H_BB) >> 7);
        atk_by[ci][PAWN] = p_left | p_right;
        add_atk(c, p_left);
        add_atk(c, p_right);

        U64 b = pieces_bb[make_piece(c, KNIGHT)];
        while (b) {
            const int s = pop_lsb(b);
            const U64 a = KnightAttacks[s];
            sq_atk[s] = a;
            atk_by[ci][KNIGHT] |= a;
            add_atk(c, a);
        }
        b = pieces_bb[make_piece(c, BISHOP)];
        while (b) {
            const int s = pop_lsb(b);
            const U64 a = bishop_attacks(s, occupied);
            sq_atk[s] = a;
            atk_by[ci][BISHOP] |= a;
            add_atk(c, a);
        }
        b = pieces_bb[make_piece(c, ROOK)];
        while (b) {
            const int s = pop_lsb(b);
            const U64 a = rook_attacks(s, occupied);
            sq_atk[s] = a;
            atk_by[ci][ROOK] |= a;
            add_atk(c, a);
        }
        b = pieces_bb[make_piece(c, QUEEN)];
        while (b) {
            const int s = pop_lsb(b);
            const U64 a = queen_attacks(s, occupied);
            sq_atk[s] = a;
            atk_by[ci][QUEEN] |= a;
            add_atk(c, a);
        }
        const int ksq = (ci == WHITE) ? wk_sq : bk_sq;
        const U64 ka = KingAttacks[ksq];
        atk_by[ci][KING] = ka;
        add_atk(c, ka);
    }

    const U64 k_ring[2] = {KingAttacks[wk_sq] | bit(wk_sq), KingAttacks[bk_sq] | bit(bk_sq)};
    const U64 lower_atk[2][6] = {
        {
            0ULL,
            atk_by[WHITE][PAWN],
            atk_by[WHITE][PAWN],
            atk_by[WHITE][PAWN] | atk_by[WHITE][KNIGHT] | atk_by[WHITE][BISHOP],
            atk_by[WHITE][PAWN] | atk_by[WHITE][KNIGHT] | atk_by[WHITE][BISHOP] | atk_by[WHITE][ROOK],
            atk_all[WHITE],
        },
        {
            0ULL,
            atk_by[BLACK][PAWN],
            atk_by[BLACK][PAWN],
            atk_by[BLACK][PAWN] | atk_by[BLACK][KNIGHT] | atk_by[BLACK][BISHOP],
            atk_by[BLACK][PAWN] | atk_by[BLACK][KNIGHT] | atk_by[BLACK][BISHOP] | atk_by[BLACK][ROOK],
            atk_all[BLACK],
        },
    };

    // Block A (0..575): piece-to-piece relational graph (at[6], tt[6], edge_kind[4], zone[4]).
    // edge_kind from perspective p:
    //   0: p -> ~p (our attack), 1: ~p -> p (enemy threat), 2: p -> p (our defense), 3: ~p -> ~p (enemy defense).
    for (int ac = 0; ac < 2; ++ac) {
        for (int at = 0; at < 6; ++at) {
            U64 hits = atk_by[ac][at] & occupied;
            while (hits) {
                const int sq = pop_lsb(hits);
                const Piece tp = board[sq];
                const int tc = color_of(tp);
                const int tt = type_of(tp);
                const U64 sqb = bit(sq);
                const bool in_wring = (k_ring[WHITE] & sqb) != 0;
                const bool in_bring = (k_ring[BLACK] & sqb) != 0;
                const bool in_center = (CENTER_BB & sqb) != 0;

                // White perspective
                {
                    const int ek = (ac == WHITE) ? (tc == BLACK ? 0 : 2) : (tc == WHITE ? 1 : 3);
                    const int z = in_bring ? 0 : (in_wring ? 1 : (in_center ? 2 : 3));
                    out[WHITE].set(((at * 6 + tt) * 4 + ek) * 4 + z);
                }
                // Black perspective
                {
                    const int ek = (ac == BLACK) ? (tc == WHITE ? 0 : 2) : (tc == BLACK ? 1 : 3);
                    const int z = in_wring ? 0 : (in_bring ? 1 : (in_center ? 2 : 3));
                    out[BLACK].set(((at * 6 + tt) * 4 + ek) * 4 + z);
                }
            }
        }
    }

    // Block B (576..767): per-piece tactical & structural states (rel_color[2], pt[6], state[16]).
    const U64 all_pawns = pieces_bb[make_piece(WHITE, PAWN)] | pieces_bb[make_piece(BLACK, PAWN)];
    U64 occ = occupied;
    while (occ) {
        const int sq = pop_lsb(occ);
        const Piece p = board[sq];
        const int c = color_of(p);
        const int opp = c ^ 1;
        const int pt = type_of(p);
        const U64 b = bit(sq);
        const bool att_opp = (atk_all[opp] & b) != 0;
        const bool def_own = (atk_all[c] & b) != 0;
        const U64 own_pawns = pieces_bb[make_piece(Color(c), PAWN)];
        const U64 opp_pawns = pieces_bb[make_piece(Color(opp), PAWN)];

        uint16_t smask = 0;
        if (att_opp && !def_own) smask |= (1u << 0);                                       // hanging
        if (lower_atk[opp][pt] & b) smask |= (1u << 1);                                    // attacked by lower
        if ((atk_2plus[opp] & b) && !(atk_2plus[c] & b)) smask |= (1u << 2);               // overloaded
        if (att_opp && def_own) smask |= (1u << 3);                                        // tension
        if (atk_by[c][PAWN] & b) smask |= (1u << 4);                                       // pawn defended
        if (!att_opp && def_own) smask |= (1u << 5);                                       // safe & defended
        if (k_ring[opp] & b) smask |= (1u << 6);                                           // in enemy king ring
        if (k_ring[c] & b) smask |= (1u << 7);                                             // in own king ring

        if (pt == PAWN) {
            const bool passed = (PassedMask[c][sq] & opp_pawns) == 0;
            const int rr = relative_rank(Color(c), sq);
            if (passed) {
                smask |= (1u << 8);
                if (rr >= 4) smask |= (1u << 9);
                if (atk_by[c][PAWN] & b) smask |= (1u << 10);
            }
            if ((AdjacentFiles[file_of(sq)] & own_pawns) == 0) smask |= (1u << 11);
            if (rr >= 5) smask |= (1u << 15);
        } else if (pt == ROOK || pt == QUEEN) {
            const U64 fbb = FILE_A_BB << file_of(sq);
            if ((fbb & all_pawns) == 0) smask |= (1u << 12);
            else if ((fbb & own_pawns) == 0) smask |= (1u << 13);
            if (popcount(sq_atk[sq] & ~color_bb[c] & ~atk_by[opp][PAWN]) >= 7) smask |= (1u << 15);
        } else if (pt == KNIGHT || pt == BISHOP) {
            const int rr = relative_rank(Color(c), sq);
            if (rr >= 3 && rr <= 5 && (atk_by[c][PAWN] & b) && (OutpostSpan[c][sq] & opp_pawns) == 0)
                smask |= (1u << 14);
            if (popcount(sq_atk[sq] & ~color_bb[c] & ~atk_by[opp][PAWN]) >= 5) smask |= (1u << 15);
        } else if (pt == KING) {
            if (popcount(atk_all[opp] & KingAttacks[sq]) >= 2) smask |= (1u << 15);
        }

        if (smask) {
            const int base_w = 576 + ((c == WHITE ? 0 : 1) * 6 + pt) * 16;
            const int base_b = 576 + ((c == BLACK ? 0 : 1) * 6 + pt) * 16;
            uint32_t m = smask;
            while (m) {
                const int st = __builtin_ctz(m);
                m &= m - 1;
                out[WHITE].set(base_w + st);
                out[BLACK].set(base_b + st);
            }
        }
    }
}

}  // namespace rizoma::cnx2
