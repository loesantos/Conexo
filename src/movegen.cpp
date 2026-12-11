// Rizoma — motor de xadrez neural
// Copyright (C) 2026 Projeto Rizoma
// Licença: GPL-3.0-or-later (veja LICENSE)

#include "movegen.h"

namespace rizoma {

namespace {

void add_promotions(MoveList& list, int from, int to, GenType type) {
    if (type != GEN_QUIETS) list.add(make_move(from, to, PROMOTION, QUEEN));
    if (type != GEN_CAPTURES) {
        list.add(make_move(from, to, PROMOTION, ROOK));
        list.add(make_move(from, to, PROMOTION, BISHOP));
        list.add(make_move(from, to, PROMOTION, KNIGHT));
    }
}

void add_targets(MoveList& list, int from, U64 targets) {
    while (targets) list.add(make_move(from, pop_lsb(targets)));
}

}  // namespace

void generate(const Position& pos, MoveList& list, GenType type) {
    const Color us = pos.stm, them = ~us;
    const U64 occ = pos.occupied;
    const U64 enemies = pos.color_bb[them];
    const U64 targets = type == GEN_ALL ? ~pos.color_bb[us] : (type == GEN_CAPTURES ? enemies : ~occ);
    const int up = us == WHITE ? 8 : -8;
    const int start_rank = us == WHITE ? 1 : 6;
    const int promo_rank = us == WHITE ? 7 : 0;

    // Peões
    U64 pawns = pos.pieces(us, PAWN);
    while (pawns) {
        const int s = pop_lsb(pawns);
        const int t = s + up;
        const bool promo = rank_of(t) == promo_rank;
        if (!(occ & bit(t))) {
            if (promo) {
                add_promotions(list, s, t, type);
            } else if (type != GEN_CAPTURES) {
                list.add(make_move(s, t));
                if (rank_of(s) == start_rank && !(occ & bit(t + up))) list.add(make_move(s, t + up));
            }
        }
        U64 caps = PawnAttacks[us][s] & enemies;
        while (caps) {
            const int c = pop_lsb(caps);
            if (promo)
                add_promotions(list, s, c, type);
            else if (type != GEN_QUIETS)
                list.add(make_move(s, c));
        }
        if (type != GEN_QUIETS && pos.ep != NO_SQ && (PawnAttacks[us][s] & bit(pos.ep)))
            list.add(make_move(s, pos.ep, EN_PASSANT));
    }

    // Cavalos, bispos, torres, damas e rei
    U64 b = pos.pieces(us, KNIGHT);
    while (b) {
        int s = pop_lsb(b);
        add_targets(list, s, KnightAttacks[s] & targets);
    }
    b = pos.pieces(us, BISHOP);
    while (b) {
        int s = pop_lsb(b);
        add_targets(list, s, bishop_attacks(s, occ) & targets);
    }
    b = pos.pieces(us, ROOK);
    while (b) {
        int s = pop_lsb(b);
        add_targets(list, s, rook_attacks(s, occ) & targets);
    }
    b = pos.pieces(us, QUEEN);
    while (b) {
        int s = pop_lsb(b);
        add_targets(list, s, queen_attacks(s, occ) & targets);
    }
    const int k = pos.king_sq(us);
    add_targets(list, k, KingAttacks[k] & targets);

    // Roque: casas entre rei e torre vazias; rei não pode estar nem passar por casa atacada.
    // A casa final é verificada depois, pelo teste de legalidade.
    if (type != GEN_CAPTURES) {
        if (us == WHITE) {
            if ((pos.castling & WK) && pos.board[7] == make_piece(WHITE, ROOK) && !(occ & (bit(5) | bit(6))) &&
                !pos.attacked(4, BLACK) && !pos.attacked(5, BLACK))
                list.add(make_move(4, 6, CASTLING));
            if ((pos.castling & WQ) && pos.board[0] == make_piece(WHITE, ROOK) &&
                !(occ & (bit(1) | bit(2) | bit(3))) && !pos.attacked(4, BLACK) && !pos.attacked(3, BLACK))
                list.add(make_move(4, 2, CASTLING));
        } else {
            if ((pos.castling & BK) && pos.board[63] == make_piece(BLACK, ROOK) &&
                !(occ & (bit(61) | bit(62))) && !pos.attacked(60, WHITE) && !pos.attacked(61, WHITE))
                list.add(make_move(60, 62, CASTLING));
            if ((pos.castling & BQ) && pos.board[56] == make_piece(BLACK, ROOK) &&
                !(occ & (bit(57) | bit(58) | bit(59))) && !pos.attacked(60, WHITE) && !pos.attacked(59, WHITE))
                list.add(make_move(60, 58, CASTLING));
        }
    }
}

bool is_pseudo_legal(const Position& pos, Move m) {
    if (m == NO_MOVE) return false;
    const int from = from_sq(m), to = to_sq(m);
    if (from == to) return false;
    const MoveType mt = move_type(m);
    if (mt != PROMOTION && ((m >> 12) & 3) != 0) return false;

    const Color us = pos.stm;
    const Piece pc = pos.board[from];
    if (pc == NO_PIECE || color_of(pc) != us) return false;
    const PieceType pt = type_of(pc);

    if (mt == CASTLING) {
        if (pt != KING) return false;
        const U64 occ = pos.occupied;
        if (us == WHITE) {
            if (from != 4) return false;
            if (to == 6)
                return (pos.castling & WK) && pos.board[7] == make_piece(WHITE, ROOK) &&
                       !(occ & (bit(5) | bit(6))) && !pos.attacked(4, BLACK) && !pos.attacked(5, BLACK);
            if (to == 2)
                return (pos.castling & WQ) && pos.board[0] == make_piece(WHITE, ROOK) &&
                       !(occ & (bit(1) | bit(2) | bit(3))) && !pos.attacked(4, BLACK) && !pos.attacked(3, BLACK);
            return false;
        } else {
            if (from != 60) return false;
            if (to == 62)
                return (pos.castling & BK) && pos.board[63] == make_piece(BLACK, ROOK) &&
                       !(occ & (bit(61) | bit(62))) && !pos.attacked(60, WHITE) && !pos.attacked(61, WHITE);
            if (to == 58)
                return (pos.castling & BQ) && pos.board[56] == make_piece(BLACK, ROOK) &&
                       !(occ & (bit(57) | bit(58) | bit(59))) && !pos.attacked(60, WHITE) && !pos.attacked(59, WHITE);
            return false;
        }
    }

    if (mt == EN_PASSANT) {
        if (pt != PAWN || pos.ep == NO_SQ || to != pos.ep) return false;
        if (!(PawnAttacks[us][from] & bit(to))) return false;
        const int capsq = to + (us == WHITE ? -8 : 8);
        return pos.board[to] == NO_PIECE && pos.board[capsq] == make_piece(~us, PAWN);
    }

    const Piece dst = pos.board[to];
    if (dst != NO_PIECE && color_of(dst) == us) return false;

    if (pt == PAWN) {
        const int up = us == WHITE ? 8 : -8;
        const int promo_rank = us == WHITE ? 7 : 0;
        if ((mt == PROMOTION) != (rank_of(to) == promo_rank)) return false;
        if (dst != NO_PIECE) return (PawnAttacks[us][from] & bit(to)) != 0;
        if (to == from + up) return true;
        return to == from + 2 * up && rank_of(from) == (us == WHITE ? 1 : 6) && pos.board[from + up] == NO_PIECE;
    }

    if (mt != NORMAL) return false;
    switch (pt) {
        case KNIGHT: return (KnightAttacks[from] & bit(to)) != 0;
        case BISHOP: return (bishop_attacks(from, pos.occupied) & bit(to)) != 0;
        case ROOK: return (rook_attacks(from, pos.occupied) & bit(to)) != 0;
        case QUEEN: return (queen_attacks(from, pos.occupied) & bit(to)) != 0;
        case KING: return (KingAttacks[from] & bit(to)) != 0;
        default: return false;
    }
}

bool is_legal(Position& pos, Move m) {
    const Color us = pos.stm;
    pos.make(m);
    const bool ok = !pos.attacked(pos.king_sq(us), ~us);
    pos.unmake(m);
    return ok;
}

void generate_legal(Position& pos, MoveList& list) {
    MoveList pseudo;
    generate(pos, pseudo, GEN_ALL);
    for (Move m : pseudo)
        if (is_legal(pos, m)) list.add(m);
}

U64 perft(Position& pos, int depth) {
    MoveList list;
    generate(pos, list, GEN_ALL);
    U64 nodes = 0;
    const Color us = pos.stm;
    for (Move m : list) {
        pos.make(m);
        if (!pos.attacked(pos.king_sq(us), ~us)) nodes += depth <= 1 ? 1 : perft(pos, depth - 1);
        pos.unmake(m);
    }
    return nodes;
}

}  // namespace rizoma
