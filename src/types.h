// Rizoma — motor de xadrez neural
// Copyright (C) 2026 Projeto Rizoma
// Licença: GPL-3.0-or-later (veja LICENSE)
//
// Tipos básicos: cores, peças, casas e a codificação dos lances.

#pragma once

#include <cstdint>
#include <string>

namespace rizoma {

using U64 = std::uint64_t;
using Move = std::uint16_t;

enum Color : int { WHITE = 0, BLACK = 1 };
constexpr Color operator~(Color c) { return Color(c ^ 1); }

enum PieceType : int { PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING, NO_TYPE };

// Peça = cor * 6 + tipo (0..11). 12 = casa vazia.
enum Piece : int { NO_PIECE = 12 };
constexpr Piece make_piece(Color c, PieceType t) { return Piece(c * 6 + t); }
constexpr Color color_of(Piece p) { return Color(p / 6); }
constexpr PieceType type_of(Piece p) { return PieceType(p % 6); }

// Casas: a1 = 0, b1 = 1, ..., h8 = 63.
constexpr int NO_SQ = 64;
constexpr int file_of(int s) { return s & 7; }
constexpr int rank_of(int s) { return s >> 3; }
constexpr int make_sq(int f, int r) { return r * 8 + f; }
// Casa vista do lado de c (espelha verticalmente para as pretas).
constexpr int relative_sq(Color c, int s) { return c == WHITE ? s : s ^ 56; }
constexpr int relative_rank(Color c, int s) { return c == WHITE ? rank_of(s) : 7 - rank_of(s); }

enum Castling : int { WK = 1, WQ = 2, BK = 4, BQ = 8 };

// Lance em 16 bits: origem (6), destino (6), peça de promoção (2), tipo (2).
// No roque, o destino é a casa final do rei (g1, c1, g8 ou c8).
enum MoveType : int { NORMAL = 0, PROMOTION = 1, EN_PASSANT = 2, CASTLING = 3 };
constexpr Move NO_MOVE = 0;

constexpr Move make_move(int from, int to, MoveType t = NORMAL, PieceType promo = KNIGHT) {
    return Move(from | (to << 6) | ((promo - KNIGHT) << 12) | (t << 14));
}
constexpr int from_sq(Move m) { return m & 63; }
constexpr int to_sq(Move m) { return (m >> 6) & 63; }
constexpr MoveType move_type(Move m) { return MoveType(m >> 14); }
constexpr PieceType promo_type(Move m) { return PieceType(((m >> 12) & 3) + KNIGHT); }

std::string sq_name(int s);
std::string move_to_uci(Move m);

// Escala de valores (centipeões) e de mate.
constexpr int MAX_PLY = 128;
constexpr int VALUE_INF = 32001;
constexpr int VALUE_MATE = 32000;
constexpr int VALUE_MATE_IN_MAX = VALUE_MATE - MAX_PLY;
constexpr int VALUE_TB_WIN = 28000;
constexpr int VALUE_TB_WIN_IN_MAX = VALUE_TB_WIN - MAX_PLY;

}  // namespace rizoma
