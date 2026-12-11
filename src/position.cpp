// Rizoma — motor de xadrez neural
// Copyright (C) 2026 Projeto Rizoma
// Licença: GPL-3.0-or-later (veja LICENSE)

#include "position.h"

#include <cctype>
#include <sstream>

namespace rizoma {

const char* Position::StartFEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

namespace {

struct Zobrist {
    U64 psq[12][64];
    U64 castling[16];
    U64 ep[8];
    U64 side;
} Zob;

int CastleMask[64];
const char PieceChars[] = "PNBRQKpnbrqk";

void castle_rook_squares(int king_to, int& rfrom, int& rto) {
    switch (king_to) {
        case 6:  rfrom = 7;  rto = 5;  break;  // g1
        case 2:  rfrom = 0;  rto = 3;  break;  // c1
        case 62: rfrom = 63; rto = 61; break;  // g8
        default: rfrom = 56; rto = 59; break;  // c8
    }
}

}  // namespace

std::string sq_name(int s) {
    std::string n;
    n += char('a' + file_of(s));
    n += char('1' + rank_of(s));
    return n;
}

std::string move_to_uci(Move m) {
    if (m == NO_MOVE) return "0000";
    std::string s = sq_name(from_sq(m)) + sq_name(to_sq(m));
    if (move_type(m) == PROMOTION) s += "nbrq"[promo_type(m) - KNIGHT];
    return s;
}

void init_zobrist() {
    U64 x = 0x2545F4914F6CDD1DULL;
    auto next = [&x]() {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        return x * 2685821657736338717ULL;
    };
    for (auto& p : Zob.psq)
        for (auto& k : p) k = next();
    for (auto& k : Zob.castling) k = next();
    for (auto& k : Zob.ep) k = next();
    Zob.side = next();

    for (int s = 0; s < 64; ++s) CastleMask[s] = 15;
    CastleMask[0] &= ~WQ;
    CastleMask[4] &= ~(WK | WQ);
    CastleMask[7] &= ~WK;
    CastleMask[56] &= ~BQ;
    CastleMask[60] &= ~(BK | BQ);
    CastleMask[63] &= ~BK;
}

void Position::clear() {
    for (auto& p : board) p = NO_PIECE;
    for (auto& b : pieces_bb) b = 0;
    color_bb[WHITE] = color_bb[BLACK] = occupied = 0;
    stm = WHITE;
    castling = 0;
    ep = NO_SQ;
    halfmove = 0;
    fullmove = 1;
    key = 0;
    pawn_key = 0;
    non_pawn_key[WHITE] = non_pawn_key[BLACK] = 0;
    minor_key = 0;
    states.clear();
    keys.clear();
    if (states.capacity() < 512) states.reserve(512);
    if (keys.capacity() < 512) keys.reserve(512);
    accs.resize(1);
    acc_ply = 0;
    finny.clear();
}

void Position::put_piece(Piece p, int s, bool upd) {
    if (upd) dirty.add(p, s);
    board[s] = p;
    pieces_bb[p] |= bit(s);
    color_bb[color_of(p)] |= bit(s);
    occupied |= bit(s);
    const U64 zk = Zob.psq[p][s];
    key ^= zk;
    const PieceType pt = type_of(p);
    if (pt == PAWN) pawn_key ^= zk;
    else if (pt != KING) non_pawn_key[color_of(p)] ^= zk;
    if (pt == KNIGHT || pt == BISHOP || pt == KING) minor_key ^= zk;
}

void Position::remove_piece(int s, bool upd) {
    Piece p = board[s];
    if (upd) dirty.sub(p, s);
    board[s] = NO_PIECE;
    pieces_bb[p] &= ~bit(s);
    color_bb[color_of(p)] &= ~bit(s);
    occupied &= ~bit(s);
    const U64 zk = Zob.psq[p][s];
    key ^= zk;
    const PieceType pt = type_of(p);
    if (pt == PAWN) pawn_key ^= zk;
    else if (pt != KING) non_pawn_key[color_of(p)] ^= zk;
    if (pt == KNIGHT || pt == BISHOP || pt == KING) minor_key ^= zk;
}

void Position::move_piece(int from, int to, bool upd) {
    Piece p = board[from];
    if (upd) {
        dirty.sub(p, from);
        dirty.add(p, to);
    }
    U64 ft = bit(from) | bit(to);
    board[from] = NO_PIECE;
    board[to] = p;
    pieces_bb[p] ^= ft;
    color_bb[color_of(p)] ^= ft;
    occupied ^= ft;
    const U64 zk = Zob.psq[p][from] ^ Zob.psq[p][to];
    key ^= zk;
    const PieceType pt = type_of(p);
    if (pt == PAWN) pawn_key ^= zk;
    else if (pt != KING) non_pawn_key[color_of(p)] ^= zk;
    if (pt == KNIGHT || pt == BISHOP || pt == KING) minor_key ^= zk;
}

U64 Position::compute_key() const {
    U64 k = 0;
    for (int s = 0; s < 64; ++s)
        if (board[s] != NO_PIECE) k ^= Zob.psq[board[s]][s];
    k ^= Zob.castling[castling];
    if (ep != NO_SQ) k ^= Zob.ep[file_of(ep)];
    if (stm == BLACK) k ^= Zob.side;
    return k;
}

bool Position::set_fen(const std::string& fen) {
    clear();
    std::istringstream in(fen);
    std::string placement, side, cast, eps;
    in >> placement >> side >> cast >> eps;
    if (placement.empty() || (side != "w" && side != "b") || cast.empty() || eps.empty()) return false;

    int r = 7, f = 0;
    for (char c : placement) {
        if (c == '/') {
            if (f != 8 || r == 0) return false;
            --r;
            f = 0;
        } else if (std::isdigit(static_cast<unsigned char>(c))) {
            if (c < '1' || c > '8') return false;
            f += c - '0';
            if (f > 8) return false;
        } else {
            const char* p = std::char_traits<char>::find(PieceChars, 12, c);
            if (!p || f > 7 || r < 0) return false;
            put_piece(Piece(p - PieceChars), make_sq(f, r));
            ++f;
        }
    }
    if (f != 8 || r != 0 || popcount(occupied) > 32 ||
        (pieces(PAWN) & (RANK_1_BB | RANK_8_BB))) return false;
    stm = (side == "b") ? BLACK : WHITE;
    for (char c : cast) {
        if (c == 'K') castling |= WK;
        if (c == 'Q') castling |= WQ;
        if (c == 'k') castling |= BK;
        if (c == 'q') castling |= BQ;
    }
    if (eps.size() == 2 && eps[0] >= 'a' && eps[0] <= 'h' && (eps[1] == '3' || eps[1] == '6')) {
        int s = make_sq(eps[0] - 'a', eps[1] - '1');
        // Só registra o en passant se algum peão puder de fato capturar.
        const int captured = s + (stm == WHITE ? -8 : 8);
        if (relative_rank(stm, s) != 5 || board[s] != NO_PIECE ||
            board[captured] != make_piece(~stm, PAWN)) return false;
        if (PawnAttacks[~stm][s] & pieces(stm, PAWN)) ep = s;
    }
    in >> halfmove >> fullmove;
    if (fullmove < 1) fullmove = 1;
    if (popcount(pieces(WHITE, KING)) != 1 || popcount(pieces(BLACK, KING)) != 1) return false;
    if (attacked(king_sq(~stm), stm)) return false;
    if (board[4] != make_piece(WHITE, KING)) castling &= ~(WK | WQ);
    if (board[60] != make_piece(BLACK, KING)) castling &= ~(BK | BQ);
    key = compute_key();
    refresh_accumulator();
    return true;
}

std::string Position::fen() const {
    std::string s;
    for (int r = 7; r >= 0; --r) {
        int empty = 0;
        for (int f = 0; f < 8; ++f) {
            Piece p = board[make_sq(f, r)];
            if (p == NO_PIECE) {
                ++empty;
            } else {
                if (empty) s += char('0' + empty);
                empty = 0;
                s += PieceChars[p];
            }
        }
        if (empty) s += char('0' + empty);
        if (r) s += '/';
    }
    s += stm == WHITE ? " w " : " b ";
    std::string c;
    if (castling & WK) c += 'K';
    if (castling & WQ) c += 'Q';
    if (castling & BK) c += 'k';
    if (castling & BQ) c += 'q';
    s += c.empty() ? "-" : c;
    s += ' ';
    s += ep == NO_SQ ? "-" : sq_name(ep);
    s += ' ' + std::to_string(halfmove) + ' ' + std::to_string(fullmove);
    return s;
}

std::string Position::pretty() const {
    std::ostringstream o;
    o << "\n +---+---+---+---+---+---+---+---+\n";
    for (int r = 7; r >= 0; --r) {
        for (int f = 0; f < 8; ++f) {
            Piece p = board[make_sq(f, r)];
            o << " | " << (p == NO_PIECE ? ' ' : PieceChars[p]);
        }
        o << " | " << r + 1 << "\n +---+---+---+---+---+---+---+---+\n";
    }
    o << "   a   b   c   d   e   f   g   h\n\nFEN: " << fen() << "\nChave: " << std::hex << key
      << std::dec << "\n";
    return o.str();
}

U64 Position::attackers_to(int sq, U64 occ) const {
    return (PawnAttacks[BLACK][sq] & pieces(WHITE, PAWN)) | (PawnAttacks[WHITE][sq] & pieces(BLACK, PAWN)) |
           (KnightAttacks[sq] & pieces(KNIGHT)) | (KingAttacks[sq] & pieces(KING)) |
           (bishop_attacks(sq, occ) & (pieces(BISHOP) | pieces(QUEEN))) |
           (rook_attacks(sq, occ) & (pieces(ROOK) | pieces(QUEEN)));
}

namespace {
constexpr int SeeValue[6] = {100, 320, 330, 500, 950, 20000};
}

bool Position::see_ge(Move m, int threshold) const {
    if (move_type(m) != NORMAL) return 0 >= threshold;  // roque, en passant e promoção: neutro
    const int from = from_sq(m), to = to_sq(m);
    int swap = (board[to] == NO_PIECE ? 0 : SeeValue[type_of(board[to])]) - threshold;
    if (swap < 0) return false;
    swap = SeeValue[type_of(board[from])] - swap;
    if (swap <= 0) return true;

    U64 occ = occupied ^ (1ULL << from) ^ (1ULL << to);
    Color side = color_of(board[from]);
    U64 attackers = attackers_to(to, occ);
    const U64 diag = pieces(BISHOP) | pieces(QUEEN), orth = pieces(ROOK) | pieces(QUEEN);
    int res = 1;
    while (true) {
        side = ~side;
        attackers &= occ;
        const U64 mine = attackers & color_bb[side];
        if (!mine) break;
        res ^= 1;
        U64 b;
        if ((b = mine & pieces(side, PAWN))) {
            if ((swap = SeeValue[PAWN] - swap) < res) break;
            occ ^= b & (~b + 1);
            attackers |= bishop_attacks(to, occ) & diag;
        } else if ((b = mine & pieces(side, KNIGHT))) {
            if ((swap = SeeValue[KNIGHT] - swap) < res) break;
            occ ^= b & (~b + 1);
        } else if ((b = mine & pieces(side, BISHOP))) {
            if ((swap = SeeValue[BISHOP] - swap) < res) break;
            occ ^= b & (~b + 1);
            attackers |= bishop_attacks(to, occ) & diag;
        } else if ((b = mine & pieces(side, ROOK))) {
            if ((swap = SeeValue[ROOK] - swap) < res) break;
            occ ^= b & (~b + 1);
            attackers |= rook_attacks(to, occ) & orth;
        } else if ((b = mine & pieces(side, QUEEN))) {
            if ((swap = SeeValue[QUEEN] - swap) < res) break;
            occ ^= b & (~b + 1);
            attackers |= (bishop_attacks(to, occ) & diag) | (rook_attacks(to, occ) & orth);
        } else {  // só o rei: captura se o outro lado não tiver mais atacantes
            return (attackers & ~color_bb[side]) ? res ^ 1 : res;
        }
    }
    return res != 0;
}

bool Position::attacked(int sq, Color by) const {
    if (PawnAttacks[~by][sq] & pieces(by, PAWN)) return true;
    if (KnightAttacks[sq] & pieces(by, KNIGHT)) return true;
    if (KingAttacks[sq] & pieces(by, KING)) return true;
    if (bishop_attacks(sq, occupied) & (pieces(by, BISHOP) | pieces(by, QUEEN))) return true;
    if (rook_attacks(sq, occupied) & (pieces(by, ROOK) | pieces(by, QUEEN))) return true;
    return false;
}

void Position::make(Move m) {
    states.push_back({key, castling, ep, halfmove, NO_PIECE});
    keys.push_back(key);
    StateInfo& st = states.back();
    const bool upd = nnue::enabled();
    if (upd) dirty = nnue::Dirty{};

    const int from = from_sq(m), to = to_sq(m);
    const MoveType mt = move_type(m);
    const Color us = stm, them = ~stm;
    const Piece pc = board[from];

    key ^= Zob.side;
    if (ep != NO_SQ) {
        key ^= Zob.ep[file_of(ep)];
        ep = NO_SQ;
    }
    ++halfmove;

    if (mt == CASTLING) {
        int rfrom, rto;
        castle_rook_squares(to, rfrom, rto);
        move_piece(from, to, upd);
        move_piece(rfrom, rto, upd);
    } else {
        if (mt == EN_PASSANT) {
            int capsq = to + (us == WHITE ? -8 : 8);
            st.captured = board[capsq];
            remove_piece(capsq, upd);
            halfmove = 0;
        } else if (board[to] != NO_PIECE) {
            st.captured = board[to];
            remove_piece(to, upd);
            halfmove = 0;
        }
        move_piece(from, to, upd);
        if (type_of(pc) == PAWN) {
            halfmove = 0;
            if (mt == PROMOTION) {
                remove_piece(to, upd);
                put_piece(make_piece(us, promo_type(m)), to, upd);
            } else if ((from ^ to) == 16) {
                int epsq = (from + to) / 2;
                if (PawnAttacks[us][epsq] & pieces(them, PAWN)) {
                    ep = epsq;
                    key ^= Zob.ep[file_of(ep)];
                }
            }
        }
    }

    key ^= Zob.castling[castling];
    castling &= CastleMask[from] & CastleMask[to];
    key ^= Zob.castling[castling];

    if (us == BLACK) ++fullmove;
    stm = them;
    if (upd) {  // pilha pré-alocada: zero realocação/construção por lance!
        ++acc_ply;
        if (acc_ply >= accs.size()) accs.resize(acc_ply + 32);
        auto& ae = accs[acc_ply];
        ae.dirty = dirty;
        ae.ksq[WHITE] = king_sq(WHITE);
        ae.ksq[BLACK] = king_sq(BLACK);
        ae.computed[WHITE] = ae.computed[BLACK] = false;
        ae.refresh[WHITE] = ae.refresh[BLACK] = false;
        if (type_of(pc) == KING && nnue::is_v2()) {
            if (cnx2::king_bucket(us, from) != cnx2::king_bucket(us, to) ||
                cnx2::king_mirror(from) != cnx2::king_mirror(to)) {
                ae.refresh[us] = true;
            }
        }
    }
}

void Position::unmake(Move m) {
    stm = ~stm;
    const Color us = stm;
    const StateInfo st = states.back();
    states.pop_back();
    keys.pop_back();

    const int from = from_sq(m), to = to_sq(m);
    const MoveType mt = move_type(m);

    if (mt == CASTLING) {
        int rfrom, rto;
        castle_rook_squares(to, rfrom, rto);
        move_piece(rto, rfrom);
        move_piece(to, from);
    } else {
        if (mt == PROMOTION) {
            remove_piece(to);
            put_piece(make_piece(us, PAWN), to);
        }
        move_piece(to, from);
        if (st.captured != NO_PIECE) {
            int capsq = (mt == EN_PASSANT) ? to + (us == WHITE ? -8 : 8) : to;
            put_piece(st.captured, capsq);
        }
    }

    key = st.key;
    castling = st.castling;
    ep = st.ep;
    halfmove = st.halfmove;
    if (us == BLACK) --fullmove;
    if (nnue::enabled() && acc_ply > 0) --acc_ply;
}

void Position::make_null() {
    states.push_back({key, castling, ep, halfmove, NO_PIECE});
    keys.push_back(key);
    key ^= Zob.side;
    if (ep != NO_SQ) {
        key ^= Zob.ep[file_of(ep)];
        ep = NO_SQ;
    }
    halfmove = 0;  // repetições não atravessam o lance nulo
    stm = ~stm;
}

void Position::unmake_null() {
    const StateInfo st = states.back();
    states.pop_back();
    keys.pop_back();
    key = st.key;
    ep = st.ep;
    halfmove = st.halfmove;
    stm = ~stm;
}

void Position::refresh_accumulator() {
    if (accs.size() < MAX_PLY + 64) accs.resize(MAX_PLY + 64);
    acc_ply = 0;
    const bool en = nnue::enabled();
    accs[0].computed[WHITE] = accs[0].computed[BLACK] = en;
    accs[0].refresh[WHITE] = accs[0].refresh[BLACK] = false;
    if (en) {
        const int wk = king_sq(WHITE), bk = king_sq(BLACK);
        accs[0].ksq[WHITE] = wk;
        accs[0].ksq[BLACK] = bk;
        nnue::refresh(accs[0].acc, board, wk, bk);
        if (nnue::is_v2()) {
            finny.assign(32, FinnyEntry{});
            for (int ci = 0; ci < 2; ++ci) {
                const int ksq = ci == WHITE ? wk : bk;
                const int slot = ci * 16 + cnx2::king_bucket(Color(ci), ksq) * 2 + int(cnx2::king_mirror(ksq));
                auto& fe = finny[slot];
                std::memcpy(fe.acc, accs[0].acc.v[ci], std::size_t(nnue::Net->hidden) * sizeof(std::int16_t));
                std::memcpy(fe.pieces, pieces_bb, sizeof(fe.pieces));
                fe.valid = true;
            }
        } else {
            finny.clear();
        }
    } else {
        finny.clear();
    }
}

const nnue::Accumulator& Position::accumulator() const {
    const size_t top = acc_ply;
    for (int ci = 0; ci < 2; ++ci) {
        const Color persp = Color(ci);
        if (accs[top].computed[ci]) continue;
        size_t k = top;
        while (k > 0 && !accs[k].computed[ci] && !accs[k].refresh[ci]) --k;
        if (accs[k].refresh[ci]) {
            const int ksq = accs[top].ksq[ci];
            if (nnue::is_v2() && finny.size() == 32) {
                const int slot = ci * 16 + cnx2::king_bucket(persp, ksq) * 2 + int(cnx2::king_mirror(ksq));
                auto& fe = finny[slot];
                if (fe.valid) {
                    nnue::finny_update_persp(accs[top].acc, fe.acc, persp, ksq, fe.pieces, pieces_bb);
                } else {
                    nnue::refresh_persp(accs[top].acc, persp, board, ksq);
                    std::memcpy(fe.acc, accs[top].acc.v[ci], std::size_t(nnue::Net->hidden) * sizeof(std::int16_t));
                    std::memcpy(fe.pieces, pieces_bb, sizeof(fe.pieces));
                    fe.valid = true;
                }
            } else {
                nnue::refresh_persp(accs[top].acc, persp, board, ksq);
            }
            accs[top].computed[ci] = true;
        } else {
            for (size_t j = k + 1; j <= top; ++j) {
                nnue::update_persp(accs[j].acc, accs[j - 1].acc, persp, accs[j].ksq[ci], accs[j].dirty);
                accs[j].computed[ci] = true;
            }
        }
    }
    return accs[top].acc;
}

bool Position::is_repetition() const {
    const int n = int(keys.size());
    const int limit = halfmove < n ? halfmove : n;
    for (int i = 4; i <= limit; i += 2)
        if (keys[n - i] == key) return true;
    return false;
}

bool Position::insufficient_material() const {
    if (pieces(PAWN) | pieces(ROOK) | pieces(QUEEN)) return false;
    // Só reis, ou rei e uma peça menor contra rei.
    return popcount(occupied) <= 3;
}

}  // namespace rizoma
