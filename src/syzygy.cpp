// Conexo — interface para bases de finais Syzygy via Fathom
// Copyright (C) 2026 Projeto Conexo / Rizoma
// Licença: GPL-3.0-or-later (veja LICENSE)

#include "syzygy.h"

#include <algorithm>
#include <atomic>

#include "movegen.h"
#include "tbprobe.h"

namespace rizoma::syzygy {

namespace {

std::atomic<int> MaxPieces{0};
std::string ActivePath;

PieceType fathom_promo(unsigned p) {
    switch (p) {
        case TB_PROMOTES_QUEEN: return QUEEN;
        case TB_PROMOTES_ROOK: return ROOK;
        case TB_PROMOTES_BISHOP: return BISHOP;
        case TB_PROMOTES_KNIGHT: return KNIGHT;
        default: return NO_TYPE;
    }
}

Move match_legal_move(const Position& pos, unsigned from, unsigned to, unsigned promo) {
    Position copy = pos;
    MoveList legal;
    generate_legal(copy, legal);
    const PieceType pt = fathom_promo(promo);
    for (Move m : legal) {
        if (unsigned(from_sq(m)) != from || unsigned(to_sq(m)) != to) continue;
        if (pt == NO_TYPE) {
            if (move_type(m) != PROMOTION) return m;
        } else {
            if (move_type(m) == PROMOTION && promo_type(m) == pt) return m;
        }
    }
    return NO_MOVE;
}

}  // namespace

int init(const std::string& path) {
    MaxPieces.store(0, std::memory_order_release);
    if (path.empty() || path == "none" || path == "<empty>") {
        tb_free();
        ActivePath.clear();
        return 0;
    }
    if (!tb_init(path.c_str())) {
        ActivePath.clear();
        return 0;
    }
    ActivePath = path;
    const int largest = int(TB_LARGEST);
    MaxPieces.store(largest, std::memory_order_release);
    return largest;
}

void shutdown() {
    MaxPieces.store(0, std::memory_order_release);
    tb_free();
    ActivePath.clear();
}

int max_pieces() { return MaxPieces.load(std::memory_order_acquire); }

const std::string& loaded_path() { return ActivePath; }

WdlResult probe_wdl(const Position& pos) {
    const int limit = MaxPieces.load(std::memory_order_relaxed);
    if (limit == 0 || pos.castling != 0 || pos.halfmove != 0) return WdlResult::NONE;
    if (popcount(pos.occupied) > limit) return WdlResult::NONE;

    const unsigned res = tb_probe_wdl(
        pos.color_bb[WHITE],
        pos.color_bb[BLACK],
        pos.pieces(KING),
        pos.pieces(QUEEN),
        pos.pieces(ROOK),
        pos.pieces(BISHOP),
        pos.pieces(KNIGHT),
        pos.pieces(PAWN),
        0u,
        0u,
        pos.ep == NO_SQ ? 0u : unsigned(pos.ep),
        pos.stm == WHITE);

    if (res == TB_RESULT_FAILED) return WdlResult::NONE;
    switch (res) {
        case TB_LOSS: return WdlResult::LOSS;
        case TB_BLESSED_LOSS: return WdlResult::BLESSED_LOSS;
        case TB_DRAW: return WdlResult::DRAW;
        case TB_CURSED_WIN: return WdlResult::CURSED_WIN;
        case TB_WIN: return WdlResult::WIN;
        default: return WdlResult::NONE;
    }
}

RootProbeResult probe_root(const Position& pos, bool use_rule50) {
    RootProbeResult out;
    const int limit = MaxPieces.load(std::memory_order_relaxed);
    if (limit == 0 || pos.castling != 0) return out;
    if (popcount(pos.occupied) > limit) return out;

    // Primeiro tenta tb_probe_root_dtz (respeita regra dos 50 lances e repetição).
    TbRootMoves root_moves{};
    const int ok = tb_probe_root_dtz(
        pos.color_bb[WHITE],
        pos.color_bb[BLACK],
        pos.pieces(KING),
        pos.pieces(QUEEN),
        pos.pieces(ROOK),
        pos.pieces(BISHOP),
        pos.pieces(KNIGHT),
        pos.pieces(PAWN),
        unsigned(pos.halfmove),
        0u,
        pos.ep == NO_SQ ? 0u : unsigned(pos.ep),
        pos.stm == WHITE,
        pos.is_repetition(),
        use_rule50,
        &root_moves);

    if (ok && root_moves.size > 0) {
        const TbRootMove* best = &root_moves.moves[0];
        for (unsigned i = 1; i < root_moves.size; ++i) {
            const TbRootMove& cand = root_moves.moves[i];
            if (cand.tbRank > best->tbRank || (cand.tbRank == best->tbRank && cand.tbScore > best->tbScore))
                best = &cand;
        }
        const unsigned from = TB_MOVE_FROM(best->move);
        const unsigned to = TB_MOVE_TO(best->move);
        const unsigned promo = TB_MOVE_PROMOTES(best->move);
        const Move m = match_legal_move(pos, from, to, promo);
        if (m != NO_MOVE) {
            // Classifica WDL/DTZ via tb_probe_root para reportar score limpo.
            const unsigned raw = tb_probe_root(
                pos.color_bb[WHITE],
                pos.color_bb[BLACK],
                pos.pieces(KING),
                pos.pieces(QUEEN),
                pos.pieces(ROOK),
                pos.pieces(BISHOP),
                pos.pieces(KNIGHT),
                pos.pieces(PAWN),
                unsigned(pos.halfmove),
                0u,
                pos.ep == NO_SQ ? 0u : unsigned(pos.ep),
                pos.stm == WHITE,
                nullptr);
            out.hit = true;
            out.best_move = m;
            if (raw != TB_RESULT_FAILED && raw != TB_RESULT_CHECKMATE && raw != TB_RESULT_STALEMATE) {
                const unsigned wdl = TB_GET_WDL(raw);
                out.dtz = int(TB_GET_DTZ(raw));
                out.wdl = WdlResult(wdl);
                if (wdl == TB_WIN || (!use_rule50 && wdl == TB_CURSED_WIN))
                    out.score = VALUE_TB_WIN - std::min(out.dtz, 500);
                else if (wdl == TB_LOSS || (!use_rule50 && wdl == TB_BLESSED_LOSS))
                    out.score = -VALUE_TB_WIN + std::min(out.dtz, 500);
                else
                    out.score = 0;
            } else {
                out.score = std::clamp(int(best->tbScore), -VALUE_TB_WIN, VALUE_TB_WIN);
            }
            return out;
        }
    }

    // Fallback: tb_probe_root direto (se DTZ existe mas root_dtz falhou por algum caso de borda).
    const unsigned raw = tb_probe_root(
        pos.color_bb[WHITE],
        pos.color_bb[BLACK],
        pos.pieces(KING),
        pos.pieces(QUEEN),
        pos.pieces(ROOK),
        pos.pieces(BISHOP),
        pos.pieces(KNIGHT),
        pos.pieces(PAWN),
        unsigned(pos.halfmove),
        0u,
        pos.ep == NO_SQ ? 0u : unsigned(pos.ep),
        pos.stm == WHITE,
        nullptr);
    if (raw == TB_RESULT_FAILED || raw == TB_RESULT_CHECKMATE || raw == TB_RESULT_STALEMATE) return out;

    const Move m = match_legal_move(pos, TB_GET_FROM(raw), TB_GET_TO(raw), TB_GET_PROMOTES(raw));
    if (m == NO_MOVE) return out;

    const unsigned wdl = TB_GET_WDL(raw);
    out.hit = true;
    out.best_move = m;
    out.dtz = int(TB_GET_DTZ(raw));
    out.wdl = WdlResult(wdl);
    if (wdl == TB_WIN || (!use_rule50 && wdl == TB_CURSED_WIN))
        out.score = VALUE_TB_WIN - std::min(out.dtz, 500);
    else if (wdl == TB_LOSS || (!use_rule50 && wdl == TB_BLESSED_LOSS))
        out.score = -VALUE_TB_WIN + std::min(out.dtz, 500);
    else
        out.score = 0;
    return out;
}

}  // namespace rizoma::syzygy
