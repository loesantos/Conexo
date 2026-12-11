// Conexo • SPDX-License-Identifier: GPL-3.0-or-later
#include "policy.h"
#include "eval.h"
#include "lbm_policy.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>

namespace rizoma::policy {
namespace {
struct WeightsV1 {
    float input[Inputs][Hidden], bias[Hidden], output[Hidden];
};

struct WeightsV2 {
    float w1[InputsV2][Hidden1V2];
    float b1[Hidden1V2];
    float w2_self[Hidden1V2][Hidden2V2];
    float w2_max[Hidden1V2][Hidden2V2];
    float w2_mean[Hidden1V2][Hidden2V2];
    float b2[Hidden2V2];
    float w3[Hidden2V2];
};

WeightsV1 weights_v1{};
std::unique_ptr<WeightsV2> weights_v2;
int loaded_ver = 0;

constexpr int PVal[6] = {100, 320, 330, 500, 900, 2000};
constexpr U64 FILE_A_BB = 0x0101010101010101ULL;
constexpr U64 FILE_H_BB = 0x8080808080808080ULL;

U64 outgoing(const Position& pos, int square) {
    const Piece piece = pos.board[square];
    switch (type_of(piece)) {
        case PAWN: return PawnAttacks[color_of(piece)][square];
        case KNIGHT: return KnightAttacks[square];
        case BISHOP: return bishop_attacks(square, pos.occupied);
        case ROOK: return rook_attacks(square, pos.occupied);
        case QUEEN: return queen_attacks(square, pos.occupied);
        default: return KingAttacks[square];
    }
}

void relations(const Position& pos, int square, Color us, float* incoming, float* targets) {
    const U64 attacks = pos.attackers_to(square, pos.occupied);
    const U64 links = outgoing(pos, square);
    for (int group = 0; group < 12; ++group) {
        const U64 pieces = pos.pieces(group < 6 ? us : ~us, PieceType(group % 6));
        incoming[group] = float(popcount(attacks & pieces));
        targets[group] = float(popcount(links & pieces));
    }
}

float scaled(int cp, int scale) {
    return float(std::clamp(cp, -4 * scale, 4 * scale)) / scale;
}

int cheb_dist(int a, int b) {
    return std::max(std::abs(file_of(a) - file_of(b)), std::abs(rank_of(a) - rank_of(b)));
}

float center_dist(int sq) {
    return std::abs(float(file_of(sq)) - 3.5f) + std::abs(float(rank_of(sq)) - 3.5f);
}

int cheapest_attacker(const Position& pos, U64 mask, Color by) {
    for (int pt = PAWN; pt <= KING; ++pt) {
        if (mask & pos.pieces(by, PieceType(pt))) return PVal[pt];
    }
    return 9999;
}

int value_sum(const Position& pos, U64 mask, Color c) {
    int s = 0;
    for (int pt = PAWN; pt <= QUEEN; ++pt) {
        s += PVal[pt] * popcount(mask & pos.pieces(c, PieceType(pt)));
    }
    return s;
}

bool is_passed_pawn(const Position& pos, int sq, Color us) {
    const int f = file_of(sq), r = rank_of(sq);
    const U64 fm = FILE_A_BB << f;
    const U64 span = fm | ((fm & ~FILE_A_BB) >> 1) | ((fm & ~FILE_H_BB) << 1);
    U64 ahead = 0ULL;
    if (us == WHITE) {
        ahead = (r < 7) ? (~0ULL << ((r + 1) * 8)) : 0ULL;
    } else {
        ahead = (r > 0) ? ((1ULL << (r * 8)) - 1ULL) : 0ULL;
    }
    return (pos.pieces(~us, PAWN) & span & ahead) == 0ULL;
}

int material_balance(const Position& pos, Color us) {
    int bal = 0;
    for (int pt = PAWN; pt <= QUEEN; ++pt) {
        bal += PVal[pt] * (popcount(pos.pieces(us, PieceType(pt))) - popcount(pos.pieces(~us, PieceType(pt))));
    }
    return bal;
}
}  // namespace

Features describe(Position& pos, Move move, int root_cp) {
    Features x{};
    const Color us = pos.stm;
    const int from = from_sq(move), to = to_sq(move);
    x[Mover + type_of(pos.board[from])] = 1;
    if (pos.is_capture(move)) {
        const auto victim = move_type(move) == EN_PASSANT ? PAWN : type_of(pos.board[to]);
        x[Captured + victim] = 1;
    }
    if (move_type(move) == PROMOTION) x[Promotion + promo_type(move) - KNIGHT] = 1;
    x[Castle] = move_type(move) == CASTLING;
    x[Ep] = move_type(move) == EN_PASSANT;
    x[ExchangeSafe] = pos.see_ge(move, 0);
    x[Phase] = float(popcount(pos.occupied)) / 32;
    x[FromFile] = float(file_of(from)) / 7;
    x[FromRank] = float(relative_rank(us, from)) / 7;
    x[ToFile] = float(file_of(to)) / 7;
    x[ToRank] = float(relative_rank(us, to)) / 7;
    x[RootValue] = scaled(root_cp, 400);
    relations(pos, from, us, &x[FromIncoming], &x[FromOutgoing]);

    pos.make(move);
    const int child_cp = -evaluate(pos);  // Both values from the mover's perspective.
    x[ChildValue] = scaled(child_cp, 400);
    x[ValueChange] = scaled(child_cp - root_cp, 100);
    x[Check] = pos.in_check();
    relations(pos, to, us, &x[ToIncoming], &x[ToOutgoing]);
    pos.unmake(move);
    return x;
}

void describe_batch_v2(Position& pos, const MoveList& legal, int root_cp, std::vector<FeaturesV2>& out) {
    const int M = legal.size;
    out.assign(M, FeaturesV2{});
    if (M == 0) return;

    const Color us = pos.stm;
    const Color them = ~us;
    const int own_k_root = pos.king_sq(us);
    const int opp_k_root = pos.king_sq(them);
    const float phase = float(popcount(pos.occupied)) / 32.0f;
    const float root_val = scaled(root_cp, 400);
    const float root_in_chk = pos.in_check() ? 1.0f : 0.0f;
    const float num_legal = std::min(float(M), 64.0f) / 40.0f;
    const float mat_bal = std::clamp(float(material_balance(pos, us)) / 1000.0f, -4.0f, 4.0f);
    const float can_castle_us = (pos.castling & (us == WHITE ? 3 : 12)) ? 1.0f : 0.0f;
    const float can_castle_them = (pos.castling & (us == WHITE ? 12 : 3)) ? 1.0f : 0.0f;

    std::vector<int> child_cps(M, 0);
    for (int idx = 0; idx < M; ++idx) {
        const Move move = legal.moves[idx];
        FeaturesV2& x = out[idx];
        const int from = from_sq(move), to = to_sq(move);
        const PieceType mover = type_of(pos.board[from]);
        const bool is_cap = pos.is_capture(move);
        const PieceType victim = is_cap ? (move_type(move) == EN_PASSANT ? PAWN : type_of(pos.board[to])) : PAWN;

        // Block 0: exact 76 v1 features
        x[Mover + mover] = 1.0f;
        if (is_cap) x[Captured + victim] = 1.0f;
        if (move_type(move) == PROMOTION) x[Promotion + promo_type(move) - KNIGHT] = 1.0f;
        x[Castle] = move_type(move) == CASTLING ? 1.0f : 0.0f;
        x[Ep] = move_type(move) == EN_PASSANT ? 1.0f : 0.0f;
        x[ExchangeSafe] = pos.see_ge(move, 0) ? 1.0f : 0.0f;
        x[Phase] = phase;
        x[FromFile] = float(file_of(from)) / 7.0f;
        x[FromRank] = float(relative_rank(us, from)) / 7.0f;
        x[ToFile] = float(file_of(to)) / 7.0f;
        x[ToRank] = float(relative_rank(us, to)) / 7.0f;
        x[RootValue] = root_val;

        const U64 atk_from = pos.attackers_to(from, pos.occupied);
        const U64 out_from = outgoing(pos, from);
        for (int g = 0; g < 12; ++g) {
            const U64 bb = pos.pieces(g < 6 ? us : them, PieceType(g % 6));
            x[FromIncoming + g] = float(popcount(atk_from & bb));
            x[FromOutgoing + g] = float(popcount(out_from & bb));
        }

        const int own_atk_from = popcount(atk_from & pos.color_bb[us]);
        const int opp_atk_from = popcount(atk_from & pos.color_bb[them]);
        const int cheap_from = cheapest_attacker(pos, atk_from, them);
        const bool hanging_before = opp_atk_from > 0 && (own_atk_from == 0 || cheap_from < PVal[mover]);
        const int atk_enemy_from = value_sum(pos, out_from, them);
        const int def_own_from = value_sum(pos, out_from, us);
        const int mob_from = popcount(out_from);

        // Tactical SEE & pre-move geometry
        x[83] = num_legal;
        x[84] = root_in_chk;
        x[86] = pos.see_ge(move, 100) ? 1.0f : 0.0f;
        x[87] = pos.see_ge(move, 300) ? 1.0f : 0.0f;
        x[88] = pos.see_ge(move, -100) ? 1.0f : 0.0f;
        x[89] = hanging_before ? 1.0f : 0.0f;
        x[91] = (PawnAttacks[us][from] & pos.pieces(them, PAWN)) ? 1.0f : 0.0f;
        x[94] = float(PVal[mover]) / 900.0f;
        x[95] = is_cap ? float(PVal[victim]) / 900.0f : 0.0f;
        x[96] = (is_cap && PVal[victim] > PVal[mover]) ? 1.0f : 0.0f;
        x[97] = (is_cap && PVal[victim] == PVal[mover]) ? 1.0f : 0.0f;
        x[100] = std::clamp(float(own_atk_from - opp_atk_from) / 4.0f, -2.0f, 2.0f);

        x[104] = float(cheb_dist(from, own_k_root)) / 7.0f;
        x[106] = float(cheb_dist(from, opp_k_root)) / 7.0f;
        x[114] = center_dist(from) / 7.0f;
        x[115] = center_dist(to) / 7.0f;
        x[116] = float(cheb_dist(from, to)) / 7.0f;
        x[117] = float(relative_rank(us, to) - relative_rank(us, from)) / 7.0f;
        x[118] = float(file_of(to) - file_of(from)) / 7.0f;
        x[122] = mat_bal;
        x[123] = can_castle_us;
        x[124] = can_castle_them;

        // Make move and extract post-move eval + relations + threats
        pos.make(move);
        const int child_cp = -evaluate(pos);
        child_cps[idx] = child_cp;
        x[ChildValue] = scaled(child_cp, 400);
        x[ValueChange] = scaled(child_cp - root_cp, 100);
        const U64 checkers = pos.attackers_to(pos.king_sq(them), pos.occupied) & pos.color_bb[us];
        x[Check] = checkers ? 1.0f : 0.0f;
        x[85] = popcount(checkers) >= 2 ? 1.0f : 0.0f;

        const PieceType moved_pt = type_of(pos.board[to]);
        const U64 atk_to = pos.attackers_to(to, pos.occupied);
        const U64 out_to = outgoing(pos, to);
        for (int g = 0; g < 12; ++g) {
            const U64 bb = pos.pieces(g < 6 ? us : them, PieceType(g % 6));
            x[ToIncoming + g] = float(popcount(atk_to & bb));
            x[ToOutgoing + g] = float(popcount(out_to & bb));
        }

        const int own_atk_to = popcount(atk_to & pos.color_bb[us]);
        const int opp_atk_to = popcount(atk_to & pos.color_bb[them]);
        const int cheap_to = cheapest_attacker(pos, atk_to, them);
        const bool hanging_after = opp_atk_to > 0 && (own_atk_to == 0 || cheap_to < PVal[moved_pt]);
        const int atk_enemy_to = value_sum(pos, out_to, them);
        const int def_own_to = value_sum(pos, out_to, us);
        const int mob_to = popcount(out_to);

        x[90] = hanging_after ? 1.0f : 0.0f;
        x[92] = (PawnAttacks[us][to] & pos.pieces(them, PAWN)) ? 1.0f : 0.0f;
        x[93] = (PawnAttacks[them][to] & pos.pieces(us, PAWN)) ? 1.0f : 0.0f;
        x[98] = std::clamp(float(atk_enemy_to - atk_enemy_from) / 900.0f, -3.0f, 3.0f);
        x[99] = std::clamp(float(def_own_to - def_own_from) / 900.0f, -3.0f, 3.0f);
        x[101] = std::clamp(float(own_atk_to - opp_atk_to) / 4.0f, -2.0f, 2.0f);
        x[102] = std::clamp(float(mob_to - mob_from) / 14.0f, -2.0f, 2.0f);

        bool direct_threat = false;
        U64 enemy_hit = out_to & pos.color_bb[them];
        while (enemy_hit) {
            const int tsq = pop_lsb(enemy_hit);
            const PieceType tpt = type_of(pos.board[tsq]);
            if (tpt == KING) { direct_threat = true; break; }
            if (PVal[tpt] > PVal[moved_pt] ||
                (pos.attackers_to(tsq, pos.occupied) & pos.color_bb[them]) == 0ULL) {
                direct_threat = true;
                break;
            }
        }
        x[103] = direct_threat ? 1.0f : 0.0f;

        const int own_k = pos.king_sq(us);
        const int opp_k = pos.king_sq(them);
        x[105] = float(cheb_dist(to, own_k)) / 7.0f;
        x[107] = float(cheb_dist(to, opp_k)) / 7.0f;
        x[108] = float(file_of(to) - file_of(opp_k)) / 7.0f;
        x[109] = float(relative_rank(us, to) - relative_rank(us, opp_k)) / 7.0f;
        x[110] = float(file_of(to) - file_of(own_k)) / 7.0f;
        x[111] = float(relative_rank(us, to) - relative_rank(us, own_k)) / 7.0f;
        x[112] = float(std::min(4, popcount(out_to & KingAttacks[opp_k]))) / 4.0f;
        x[113] = float(std::min(4, popcount(out_to & KingAttacks[own_k]))) / 4.0f;
        x[119] = (moved_pt == PAWN && is_passed_pawn(pos, to, us)) ? 1.0f : 0.0f;
        const U64 to_file_bb = FILE_A_BB << file_of(to);
        x[120] = ((moved_pt == ROOK || moved_pt == QUEEN) && (pos.pieces(us, PAWN) & to_file_bb) == 0ULL) ? 1.0f : 0.0f;
        x[121] = ((moved_pt == ROOK || moved_pt == QUEEN) && (pos.pieces(them, PAWN) & to_file_bb) == 0ULL) ? 1.0f : 0.0f;
        x[125] = std::clamp(float(child_cp), -200.0f, 200.0f) / 100.0f;
        x[126] = std::clamp(float(child_cp - root_cp), -100.0f, 100.0f) / 50.0f;

        pos.unmake(move);
    }

    // Block 1: Cross-move set-wise relative evaluation features (order-invariant!)
    int max_cp = child_cps[0], second_cp = -VALUE_INF;
    double sum_cp = 0.0;
    for (int i = 0; i < M; ++i) {
        const int c = child_cps[i];
        sum_cp += c;
        if (c > max_cp) {
            second_cp = max_cp;
            max_cp = c;
        } else if (i > 0 && c > second_cp) {
            second_cp = c;
        }
    }
    if (M == 1) second_cp = max_cp;
    const double mean_cp = sum_cp / double(M);
    double var_cp = 0.0;
    for (int i = 0; i < M; ++i) {
        const double d = double(child_cps[i]) - mean_cp;
        var_cp += d * d;
    }
    const float std_cp = float(std::max(25.0, std::sqrt(var_cp / double(M))));

    for (int i = 0; i < M; ++i) {
        const int c = child_cps[i];
        int better = 0;
        for (int j = 0; j < M; ++j)
            if (child_cps[j] > c) ++better;
        FeaturesV2& x = out[i];
        x[76] = std::clamp(float(c - max_cp), -400.0f, 0.0f) / 100.0f;
        x[77] = std::clamp(float(c - second_cp), -400.0f, 400.0f) / 100.0f;
        x[78] = std::clamp(float(c - mean_cp), -400.0f, 400.0f) / 100.0f;
        x[79] = std::clamp(float(c - mean_cp) / std_cp, -4.0f, 4.0f);
        x[80] = M > 1 ? float(better) / float(M - 1) : 0.0f;
        x[81] = (c == max_cp) ? 1.0f : 0.0f;
        x[82] = (better < 3) ? 1.0f : 0.0f;
        x[127] = std::clamp(float(c - max_cp), -100.0f, 0.0f) / 50.0f;
    }
}

bool load(const std::string& path, std::string& error) {
    if (path == "none") {
        loaded_ver = 0;
        return true;
    }
    std::ifstream in(path);
    std::string tag;
    auto read = [&](float& v) { return (in >> v) && std::isfinite(v) && std::abs(v) <= 100.0f; };
    if (!(in >> tag)) {
        error = "politica ausente ou invalida: " + path;
        return false;
    }
    if (tag == "CONEXO1") {
        int inputs = 0, hidden = 0;
        WeightsV1 next;
        if (in >> inputs >> hidden && inputs == Inputs && hidden == Hidden) {
            bool ok = true;
            for (auto& row : next.input)
                for (auto& v : row) ok = ok && read(v);
            for (auto& v : next.bias) ok = ok && read(v);
            for (auto& v : next.output) ok = ok && read(v);
            if (ok && !(in >> tag)) {
                weights_v1 = next;
                loaded_ver = 1;
                return true;
            }
        }
    } else if (tag == "CONEXO2") {
        int inputs = 0, h1 = 0, h2 = 0;
        auto next = std::make_unique<WeightsV2>();
        if (in >> inputs >> h1 >> h2 && inputs == InputsV2 && h1 == Hidden1V2 && h2 == Hidden2V2) {
            bool ok = true;
            for (auto& row : next->w1)
                for (auto& v : row) ok = ok && read(v);
            for (auto& v : next->b1) ok = ok && read(v);
            for (auto& row : next->w2_self)
                for (auto& v : row) ok = ok && read(v);
            for (auto& row : next->w2_max)
                for (auto& v : row) ok = ok && read(v);
            for (auto& row : next->w2_mean)
                for (auto& v : row) ok = ok && read(v);
            for (auto& v : next->b2) ok = ok && read(v);
            for (auto& v : next->w3) ok = ok && read(v);
            if (ok && !(in >> tag)) {
                weights_v2 = std::move(next);
                loaded_ver = 2;
                return true;
            }
        }
    }
    error = "politica ausente ou invalida: " + path;
    return false;
}

bool available() { return loaded_ver > 0 && nnue::enabled(); }
int version() { return loaded_ver; }

float logit(const Features& input) {
    float h[Hidden];
    std::copy_n(weights_v1.bias, Hidden, h);
    for (int i = 0; i < Inputs; ++i) {
        if (input[i] == 0) continue;
        for (int j = 0; j < Hidden; ++j) h[j] += input[i] * weights_v1.input[i][j];
    }
    float result = 0;
    for (int j = 0; j < Hidden; ++j) result += std::max(0.f, h[j]) * weights_v1.output[j];
    return result;
}

void score_moves(Position& pos, const MoveList& legal, int root_cp, std::vector<float>& out) {
    const int M = legal.size;
    out.assign(M, 0.0f);
    if (M == 0 || !available()) return;

    if (loaded_ver == 1) {
        for (int i = 0; i < M; ++i) out[i] = logit(describe(pos, legal.moves[i], root_cp));
        return;
    }

    // CONEXO2: DeepSets Legal-Move Set-Aware 2-Layer MLP (128 -> 128 + SetPool -> 64 -> 1)
    std::vector<FeaturesV2> feats;
    describe_batch_v2(pos, legal, root_cp, feats);

    const WeightsV2& w = *weights_v2;
    std::vector<float> h1(std::size_t(M) * Hidden1V2, 0.0f);
    alignas(64) float p_max[Hidden1V2];
    alignas(64) float p_mean[Hidden1V2];
    std::fill_n(p_max, Hidden1V2, 0.0f);
    std::fill_n(p_mean, Hidden1V2, 0.0f);

    for (int m = 0; m < M; ++m) {
        float* hm = h1.data() + std::size_t(m) * Hidden1V2;
        std::copy_n(w.b1, Hidden1V2, hm);
        const FeaturesV2& xm = feats[m];
        for (int i = 0; i < InputsV2; ++i) {
            const float xi = xm[i];
            if (xi == 0.0f) continue;
            const float* wi = w.w1[i];
            for (int j = 0; j < Hidden1V2; ++j) hm[j] += xi * wi[j];
        }
        for (int j = 0; j < Hidden1V2; ++j) {
            const float v = hm[j] > 0.0f ? hm[j] : 0.0f;
            hm[j] = v;
            if (v > p_max[j]) p_max[j] = v;
            p_mean[j] += v;
        }
    }
    const float inv_m = 1.0f / float(M);
    for (int j = 0; j < Hidden1V2; ++j) p_mean[j] *= inv_m;

    // Global set context computed ONCE per position!
    alignas(64) float ctx[Hidden2V2];
    std::copy_n(w.b2, Hidden2V2, ctx);
    for (int j = 0; j < Hidden1V2; ++j) {
        const float pmx = p_max[j];
        const float pmn = p_mean[j];
        if (pmx != 0.0f) {
            const float* wm = w.w2_max[j];
            for (int k = 0; k < Hidden2V2; ++k) ctx[k] += pmx * wm[k];
        }
        if (pmn != 0.0f) {
            const float* wn = w.w2_mean[j];
            for (int k = 0; k < Hidden2V2; ++k) ctx[k] += pmn * wn[k];
        }
    }

    for (int m = 0; m < M; ++m) {
        alignas(64) float h2[Hidden2V2];
        std::copy_n(ctx, Hidden2V2, h2);
        const float* hm = h1.data() + std::size_t(m) * Hidden1V2;
        for (int j = 0; j < Hidden1V2; ++j) {
            const float hj = hm[j];
            if (hj == 0.0f) continue;
            const float* ws = w.w2_self[j];
            for (int k = 0; k < Hidden2V2; ++k) h2[k] += hj * ws[k];
        }
        float z = 0.0f;
        for (int k = 0; k < Hidden2V2; ++k) z += (h2[k] > 0.0f ? h2[k] : 0.0f) * w.w3[k];
        out[m] = z;
    }
}

bool hybrid_available(int lbm_weight) {
    return (lbm_policy::available() && lbm_weight > 0) || available();
}

void score_hybrid(Position& pos, const MoveList& legal, int root_cp, int lbm_weight, std::vector<float>& out) {
    const bool use_lbm = lbm_policy::available() && lbm_weight > 0;
    const bool use_v2 = available() && (!use_lbm || lbm_weight < 100);
    if (use_lbm && !use_v2) {
        lbm_policy::score_moves(pos, legal, out);
        return;
    }
    if (!use_lbm && use_v2) {
        score_moves(pos, legal, root_cp, out);
        return;
    }
    if (!use_lbm && !use_v2) {
        out.assign(legal.size, 0.0f);
        return;
    }
    std::vector<float> lbm_s, v2_s;
    lbm_policy::score_moves(pos, legal, lbm_s);
    score_moves(pos, legal, root_cp, v2_s);
    auto to_log_softmax = [](std::vector<float>& v) {
        float mx = v[0];
        for (float x : v) if (x > mx) mx = x;
        float sum = 0.0f;
        for (float& x : v) { x -= mx; sum += std::exp(x); }
        const float lse = std::log(std::max(sum, 1e-30f));
        for (float& x : v) x -= lse;
    };
    to_log_softmax(lbm_s);
    to_log_softmax(v2_s);
    const float wl = float(std::clamp(lbm_weight, 0, 100)) * 0.01f;
    const float wv = 1.0f - wl;
    out.resize(legal.size);
    for (int i = 0; i < legal.size; ++i) out[i] = wl * lbm_s[i] + wv * v2_s[i];
}

int extract() {
    if (!nnue::enabled()) {
        std::cerr << "A extracao requer models/value.nnue.\n";
        return 1;
    }
    std::string line;
    Position pos;
    while (std::getline(std::cin, line)) {
        const auto tab = line.find('\t');
        if (tab == std::string::npos || !pos.set_fen(line.substr(0, tab))) return 1;
        const auto target = line.substr(tab + 1);
        MoveList legal;
        generate_legal(pos, legal);
        int label = -1;
        for (int i = 0; i < legal.size; ++i)
            if (move_to_uci(legal.moves[i]) == target) label = i;
        if (label < 0) {
            std::cerr << "Lance professor ilegal: " << line << '\n';
            return 1;
        }
        const std::int32_t header[] = {legal.size, label, Inputs};
        std::cout.write(reinterpret_cast<const char*>(header), sizeof(header));
        const int cp = evaluate(pos);
        for (Move m : legal) {
            auto row = describe(pos, m, cp);
            std::cout.write(reinterpret_cast<const char*>(row.data()), sizeof(float) * Inputs);
        }
    }
    return std::cout ? 0 : 1;
}

int extract_moves() {
    if (!nnue::enabled()) {
        std::cerr << "A extracao requer models/value.nnue.\n";
        return 1;
    }
    std::string line;
    Position pos;
    while (std::getline(std::cin, line)) {
        const auto tab = line.find('\t');
        const std::string fen = tab == std::string::npos ? line : line.substr(0, tab);
        if (!pos.set_fen(fen)) return 1;
        MoveList legal;
        generate_legal(pos, legal);
        const std::int32_t header[] = {legal.size, Inputs};
        std::cout.write(reinterpret_cast<const char*>(header), sizeof(header));
        for (Move m : legal) {
            char name[6] = {};
            const std::string uci = move_to_uci(m);
            for (size_t i = 0; i < uci.size() && i < 5; ++i) name[i] = uci[i];
            std::cout.write(name, sizeof(name));
        }
        const int cp = evaluate(pos);
        for (Move m : legal) {
            auto row = describe(pos, m, cp);
            std::cout.write(reinterpret_cast<const char*>(row.data()), sizeof(float) * Inputs);
        }
    }
    return std::cout ? 0 : 1;
}

int extract_v2() {
    if (!nnue::enabled()) {
        std::cerr << "A extracao requer uma rede NNUE carregada.\n";
        return 1;
    }
    std::string line;
    Position pos;
    std::vector<FeaturesV2> feats;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        const auto tab = line.find('\t');
        const std::string fen = tab == std::string::npos ? line : line.substr(0, tab);
        if (!pos.set_fen(fen)) {
            const std::int32_t header[] = {0, InputsV2};
            std::cout.write(reinterpret_cast<const char*>(header), sizeof(header));
            continue;
        }
        MoveList legal;
        generate_legal(pos, legal);
        const std::int32_t header[] = {legal.size, InputsV2};
        std::cout.write(reinterpret_cast<const char*>(header), sizeof(header));
        for (Move m : legal) {
            char name[6] = {};
            const std::string uci = move_to_uci(m);
            for (size_t i = 0; i < uci.size() && i < 5; ++i) name[i] = uci[i];
            std::cout.write(name, sizeof(name));
        }
        const int cp = evaluate(pos);
        describe_batch_v2(pos, legal, cp, feats);
        for (int i = 0; i < legal.size; ++i) {
            std::cout.write(reinterpret_cast<const char*>(feats[i].data()), sizeof(float) * InputsV2);
        }
    }
    return std::cout ? 0 : 1;
}

int extract_legal() {
    std::string line;
    Position pos;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        const auto tab = line.find('\t');
        const std::string fen = tab == std::string::npos ? line : line.substr(0, tab);
        std::uint8_t header[68] = {};  // 64 board + flags + ep_sq + uint16 n_legal
        if (!pos.set_fen(fen)) {
            std::cout.write(reinterpret_cast<const char*>(header), sizeof(header));
            continue;
        }
        const Color us = pos.stm;
        const int flip = (us == BLACK) ? 56 : 0;
        for (int sq = 0; sq < 64; ++sq) {
            const Piece p = pos.board[sq];
            if (p == NO_PIECE) continue;
            const int pt = int(type_of(p));  // 0..5
            const int code = (color_of(p) == us) ? (1 + pt) : (7 + pt);
            header[sq ^ flip] = std::uint8_t(code);
        }
        std::uint8_t flags = 0;
        if (us == WHITE) {
            if (pos.castling & 1) flags |= 1;
            if (pos.castling & 2) flags |= 2;
            if (pos.castling & 4) flags |= 4;
            if (pos.castling & 8) flags |= 8;
        } else {
            if (pos.castling & 4) flags |= 1;
            if (pos.castling & 8) flags |= 2;
            if (pos.castling & 1) flags |= 4;
            if (pos.castling & 2) flags |= 8;
        }
        if (pos.in_check()) flags |= 16;
        header[64] = flags;
        header[65] = (pos.ep != NO_SQ) ? std::uint8_t(pos.ep ^ flip) : std::uint8_t(64);

        MoveList legal;
        generate_legal(pos, legal);
        const std::uint16_t n = std::uint16_t(legal.size);
        header[66] = std::uint8_t(n & 0xFF);
        header[67] = std::uint8_t((n >> 8) & 0xFF);
        std::cout.write(reinterpret_cast<const char*>(header), sizeof(header));

        std::uint16_t packed[256];
        for (int i = 0; i < legal.size; ++i) {
            const Move m = legal.moves[i];
            const int fr = from_sq(m) ^ flip;
            const int to = to_sq(m) ^ flip;
            int pr = 0;
            if (move_type(m) == PROMOTION) {
                const PieceType pt = promo_type(m);
                if (pt == KNIGHT) pr = 1;
                else if (pt == BISHOP) pr = 2;
                else if (pt == ROOK) pr = 3;
            }
            packed[i] = std::uint16_t(fr | (to << 6) | (pr << 12));
        }
        if (legal.size > 0) {
            std::cout.write(reinterpret_cast<const char*>(packed), sizeof(std::uint16_t) * legal.size);
        }
    }
    return std::cout ? 0 : 1;
}
}
