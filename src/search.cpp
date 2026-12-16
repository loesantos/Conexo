// Rizoma — motor de xadrez neural
// Copyright (C) 2026 Projeto Rizoma
// Licença: GPL-3.0-or-later (veja LICENSE)

#include "search.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>
#include <sstream>
#include <thread>

#include "eval.h"
#include "movegen.h"
#include "policy.h"
#include "syzygy.h"
#include "tt.h"
#include "uci.h"

namespace rizoma {

std::atomic<bool> StopSearch{false};
SearchOptions Options;
ReanalyzeStats LastReanalyzeStats;
#ifdef TUNE_PARAMS
SearchParams Params;
#endif

namespace {

using Clock = std::chrono::steady_clock;

struct ThreadHeuristics {
    Move killers[MAX_PLY + 1][2]{};
    int history[2][64][64]{};
    Move counter_moves[12][64]{};
    int cont_hist[12][64][12 * 64]{};
    int cap_hist[12][64][6]{};  // [peça movida][casa destino][tipo capturado]
    // Fase 2/4: Adaptação Neural Online (Fast-Weights + memória de correção multi-chave)
    float fast_w[2][32]{};
    std::int16_t pawn_corr[2][16384]{};
    std::int16_t non_pawn_corr[2][2][16384]{};
    std::int16_t minor_corr[2][16384]{};

    void clear() {
        std::memset(killers, 0, sizeof(killers));
        std::memset(history, 0, sizeof(history));
        for (auto& row : counter_moves)
            for (Move& m : row) m = NO_MOVE;
        std::memset(cont_hist, 0, sizeof(cont_hist));
        std::memset(cap_hist, 0, sizeof(cap_hist));
        std::memset(fast_w, 0, sizeof(fast_w));
        std::memset(pawn_corr, 0, sizeof(pawn_corr));
        std::memset(non_pawn_corr, 0, sizeof(non_pawn_corr));
        std::memset(minor_corr, 0, sizeof(minor_corr));
    }
};

std::vector<std::unique_ptr<ThreadHeuristics>> ThreadData;

ThreadHeuristics& get_heuristics(int tid) {
    if (int(ThreadData.size()) <= tid) {
        const size_t old = ThreadData.size();
        ThreadData.resize(size_t(tid + 1));
        for (size_t i = old; i < ThreadData.size(); ++i) {
            ThreadData[i] = std::make_unique<ThreadHeuristics>();
            ThreadData[i]->clear();
        }
    }
    return *ThreadData[tid];
}

int Reductions[64][64];
U64 PassedSpan[2][64];

inline bool is_passed_pawn_sq(const Position& p, Color us, int sq) {
    return (PassedSpan[us][sq] & p.pieces(~us, PAWN)) == 0;
}

inline int non_pawn_count(const Position& p, Color c) {
    return popcount(p.pieces(c, KNIGHT) | p.pieces(c, BISHOP) | p.pieces(c, ROOK) | p.pieces(c, QUEEN));
}

struct RootMoveTrace {
    Move move = NO_MOVE;
    int neural_rank = 0;
    int eff_rank = 0;
    int req_depth = 0;
    int searched_depth = 0;
    int alpha = 0;
    int beta = 0;
    int score = 0;
    Bound bound = BOUND_NONE;
    U64 nodes = 0;
    bool narrow = false;
    bool reduced = false;
    Move reply = NO_MOVE;
    std::string pv_str;
};

struct SharedRootPolicy {
    MoveList legal;
    bool have_order = false;
    Move best = NO_MOVE;
    Move top_moves[3] = {NO_MOVE, NO_MOVE, NO_MOVE};
    int top_count = 0;
    std::vector<std::pair<Move, int>> move_scores;
    std::vector<std::pair<Move, int>> move_ranks;
};

int eval_net_pos(const Position& p) {
    if (Options.fast_eval && nnue::is_v3()) return evaluate(p);
    if (nnue::is_v2()) return evaluate_full(p).cp;
    return evaluate(p);
}

void prepare_root_policy(Position& p, SharedRootPolicy& out) {
    generate_legal(p, out.legal);
    if (out.legal.size > 0) out.best = out.legal.moves[0];
    if (!Options.policy ||
        (!policy::hybrid_available(Options.lbm_weight) && !(Options.tree_policy && nnue::has_internal_policy())) ||
        out.legal.size <= 1) {
        return;
    }
    const bool use_ext = policy::hybrid_available(Options.lbm_weight);
    const bool use_int = !use_ext && Options.tree_policy && nnue::has_internal_policy();
    nnue::PolicyContext pctx;
    if (use_int) nnue::compute_policy_context(p.accumulator(), p, pctx);
    // Usa avaliação crua da rede (alinhada ao treino da Policy v2 e ao comando UCI `policy`).
    const int cp = (use_ext && policy::available() && Options.lbm_weight < 100) ? eval_net_pos(p) : 0;
    std::vector<float> ext_scores;
    if (use_ext) policy::score_hybrid(p, out.legal, cp, Options.lbm_weight, ext_scores);
    std::vector<std::pair<int, Move>> ranked;
    ranked.reserve(out.legal.size);
    out.move_scores.reserve(out.legal.size);
    int best_sc = -VALUE_INF * 10000;
    for (int i = 0; i < out.legal.size; ++i) {
        const Move m = out.legal.moves[i];
        const float score = use_ext ? ext_scores[i] : nnue::score_policy_move(pctx, m);
        const int isc = int(std::clamp(score, -1000.f, 1000.f) * 10000);
        out.move_scores.push_back({m, isc});
        ranked.push_back({isc, m});
        if (i == 0 || isc > best_sc) {
            best_sc = isc;
            out.best = m;
        }
    }
    std::stable_sort(ranked.begin(), ranked.end(),
                     [](const auto& a, const auto& b) { return a.first > b.first; });
    out.move_ranks.reserve(ranked.size());
    for (size_t i = 0; i < ranked.size(); ++i) out.move_ranks.push_back({ranked[i].second, int(i + 1)});
    out.top_count = int(std::min<size_t>(Options.strategic_crown ? 3 : 2, ranked.size()));
    for (int k = 0; k < out.top_count; ++k) out.top_moves[k] = ranked[k].second;
    out.have_order = true;
}

struct Searcher {
    Position pos;
    SearchLimits limits;
    ThreadHeuristics* heur = nullptr;
    TranspositionTable* tt = &TT;
    const SharedRootPolicy* shared_root = nullptr;
    bool allow_policy = true;
    int thread_id = 0;
    bool is_helper = false;
    std::atomic<bool>* smp_stop = nullptr;
    std::atomic<U64>* smp_nodes = nullptr;
    std::atomic<U64>* smp_tbhits = nullptr;
    Clock::time_point start;
    long long soft_ms = 0, hard_ms = 0, active_hard_ms = 0;
    bool timed = false;
    bool clock_mode = false;
    bool local_stop = false;
    U64 nodes = 0;
    U64 reported_nodes = 0;
    U64 tb_hits = 0;
    U64 reported_tbhits = 0;
    U64 node_cap = 0;
    U64 root_best_nodes = 0;
    int nmp_min_ply = 0;
    int root_depth = 0;
    int seldepth = 0;
    Move pv[MAX_PLY + 1][MAX_PLY + 1];
    int pv_len[MAX_PLY + 1];

    bool have_order = false;
    int root_scores[1u << 16]{};  // Move inclui a peça da promoção.
    int neural_rank[1u << 16]{};  // 1-based rank da política (0 se indisponível)
    Move top_moves[3] = {NO_MOVE, NO_MOVE, NO_MOVE};
    int top_count = 0;
    bool cand_suspicious[3] = {false, false, false};
    int root_unc = 0;
    std::vector<RootMoveTrace> root_traces;
    int eval_stack[MAX_PLY + 4];   // avaliação estática por meio-lance (-VALUE_INF em xeque)
    float latent_stack[MAX_PLY + 4][32]{};
    bool has_latent[MAX_PLY + 4]{};
    Move move_stack[MAX_PLY + 4];  // lance que levou a cada meio-lance (NO_MOVE: raiz ou lance nulo)
    Piece piece_stack[MAX_PLY + 4]; // peça que se moveu para cada meio-lance (NO_PIECE: raiz/nulo)
    int double_exts[MAX_PLY + 4]{};
    Move excluded[MAX_PLY + 4];    // lance excluído na busca de verificação da extensão singular
    long long elapsed() const {
        return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - start).count();
    }
    double elapsed_ms_f() const {
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    }
    inline bool stopped() const {
        return local_stop || StopSearch.load(std::memory_order_relaxed) ||
               (smp_stop && smp_stop->load(std::memory_order_relaxed));
    }

    void flush_nodes() {
        if (smp_nodes && nodes > reported_nodes) {
            smp_nodes->fetch_add(nodes - reported_nodes, std::memory_order_relaxed);
            reported_nodes = nodes;
        }
        if (smp_tbhits && tb_hits > reported_tbhits) {
            smp_tbhits->fetch_add(tb_hits - reported_tbhits, std::memory_order_relaxed);
            reported_tbhits = tb_hits;
        }
    }

    void check_limits() {
        flush_nodes();
        if (StopSearch.load(std::memory_order_relaxed) ||
            (smp_stop && smp_stop->load(std::memory_order_relaxed))) {
            local_stop = true;
            return;
        }
        if (is_helper) return;
        const U64 cur_nodes = smp_nodes ? smp_nodes->load(std::memory_order_relaxed) : nodes;
        if ((timed && elapsed() >= active_hard_ms) || (node_cap && cur_nodes >= node_cap))
            local_stop = true;
    }

    struct Threats {
        U64 pawn = 0;
        U64 minor = 0;
        U64 rook = 0;
    };

    Threats compute_enemy_threats() const {
        Threats t{};
        const Color them = ~pos.stm;
        const U64 ep = pos.pieces(them, PAWN);
        constexpr U64 NOT_A = ~0x0101010101010101ULL;
        constexpr U64 NOT_H = ~0x8080808080808080ULL;
        t.pawn = (them == WHITE)
                     ? (((ep & NOT_A) << 7) | ((ep & NOT_H) << 9))
                     : (((ep & NOT_H) >> 7) | ((ep & NOT_A) >> 9));
        t.minor = t.pawn;
        U64 bb = pos.pieces(them, KNIGHT);
        while (bb) t.minor |= KnightAttacks[pop_lsb(bb)];
        bb = pos.pieces(them, BISHOP);
        while (bb) t.minor |= bishop_attacks(pop_lsb(bb), pos.occupied);
        t.rook = t.minor;
        bb = pos.pieces(them, ROOK);
        while (bb) t.rook |= rook_attacks(pop_lsb(bb), pos.occupied);
        return t;
    }

    static inline bool escaped_threat(PieceType pt, int from, int to, const Threats& t) {
        if (pt == PAWN || pt == KING) return false;
        const U64 fb = bit(from), tb = bit(to);
        if ((fb & t.pawn) && !(tb & t.pawn)) return true;
        if (pt >= ROOK && (fb & t.minor) && !(tb & t.minor)) return true;
        if (pt == QUEEN && (fb & t.rook) && !(tb & t.rook)) return true;
        return false;
    }

    static inline bool walked_into_threat(PieceType pt, int to, const Threats& t) {
        if (pt == PAWN || pt == KING) return false;
        const U64 tb = bit(to);
        if (tb & t.pawn) return true;
        if (pt >= ROOK && (tb & t.minor)) return true;
        return false;
    }

    int score_move(Move m, Move tt_move, int ply, Move counter = NO_MOVE,
                   bool use_see = true, const int* cont = nullptr, const int* cont2 = nullptr,
                   const int* cont4 = nullptr, const Threats* thr = nullptr) const {
        if (m == tt_move) return 1 << 30;
        if (ply == 0 && have_order) return root_scores[m];
        if (pos.is_capture(m)) {
            const int victim = move_type(m) == EN_PASSANT ? PAWN : type_of(pos.board[to_sq(m)]);
            const Piece moved = pos.board[from_sq(m)];
            const int attacker = type_of(moved);
            int mvv = 100 * victim - attacker + (move_type(m) == PROMOTION ? 1000 : 0);
            if (Options.search_v4) mvv += heur->cap_hist[moved][to_sq(m)][victim] / 32;
            // Capturas que perdem material na troca vão para depois dos lances silenciosos.
            if (use_see && Options.see && !pos.see_ge(m, 0)) return -(1 << 24) + mvv;
            return (1 << 28) + mvv;
        }
        if (move_type(m) == PROMOTION) return promo_type(m) == QUEEN ? (1 << 27) : -(1 << 20);
        if (m == heur->killers[ply][0]) return (1 << 26);
        if (m == heur->killers[ply][1]) return (1 << 26) - 1;
        if (m == counter) return (1 << 26) - 2;
        const int from = from_sq(m), to = to_sq(m);
        int h = heur->history[pos.stm][from][to];
        const Piece moved = pos.board[from];
        const int idx = moved * 64 + to;
        if (cont) h += cont[idx];
        if (cont2) h += cont2[idx];
        if (cont4) h += cont4[idx] / 2;
        if (thr) {
            const PieceType pt = type_of(moved);
            if (escaped_threat(pt, from, to, *thr)) h += 1400;
            else if (walked_into_threat(pt, to, *thr)) h -= 1100;
        }
        if (Options.search_v6 && type_of(moved) == PAWN) {
            const int rr = relative_rank(pos.stm, to);
            if (rr >= 4 && is_passed_pawn_sq(pos, pos.stm, to))
                h += (rr == 6) ? 5000 : (rr == 5 ? 2500 : 1000);
        }
        return h;
    }

    // Seleciona o próximo lance de maior nota (ordenação preguiçosa).
    static Move pick(MoveList& list, int* scores, int i) {
        int best = i;
        for (int j = i + 1; j < list.size; ++j)
            if (scores[j] > scores[best]) best = j;
        std::swap(list.moves[i], list.moves[best]);
        std::swap(scores[i], scores[best]);
        return list.moves[i];
    }

    void update_pv(int ply, Move m) {
        pv[ply][ply] = m;
        for (int i = ply + 1; i < pv_len[ply + 1]; ++i) pv[ply][i] = pv[ply + 1][i];
        pv_len[ply] = pv_len[ply + 1];
    }

    static int scale_endgame_eval(const Position& p, int e) {
        if (Options.search_v4 && p.halfmove > 10) e = e * (200 - p.halfmove) / 200;
        if (Options.search_v6 && p.halfmove >= 60) {
            const int rem = std::max(0, 110 - p.halfmove);
            e = e * rem / 50;
        }
        if (!Options.search_v5 || e == 0) return e;

        // Bispos de cores opostas puros (sem damas, torres ou cavalos): forte tendência de empate.
        const U64 wb = p.pieces(WHITE, BISHOP), bb = p.pieces(BLACK, BISHOP);
        const bool single_ocb = wb && bb && (wb & (wb - 1)) == 0 && (bb & (bb - 1)) == 0 &&
                                (((wb & 0xAA55AA55AA55AA55ULL) != 0) != ((bb & 0xAA55AA55AA55AA55ULL) != 0));
        if (single_ocb && (p.pieces(QUEEN) | p.pieces(ROOK) | p.pieces(KNIGHT)) == 0) {
            return e * 6 / 10;
        }
        // Lado vencedor sem peões ou com apenas 1 peão em final de material muito reduzido.
        const Color strong = e > 0 ? p.stm : ~p.stm;
        const Color weak = ~strong;
        const int strong_pawns = popcount(p.pieces(strong, PAWN));
        const int weak_pawns = popcount(p.pieces(weak, PAWN));
        if (Options.search_v6 && single_ocb && (p.pieces(QUEEN) | p.pieces(KNIGHT)) == 0 &&
            popcount(p.pieces(WHITE, ROOK)) <= 1 && popcount(p.pieces(BLACK, ROOK)) <= 1 && strong_pawns <= 2) {
            e = e * 3 / 4;
        }
        if (strong_pawns == 0) {
            const int npm = 320 * popcount(p.pieces(strong, KNIGHT)) +
                            330 * popcount(p.pieces(strong, BISHOP)) +
                            500 * popcount(p.pieces(strong, ROOK)) +
                            900 * popcount(p.pieces(strong, QUEEN));
            if (npm <= 330) return e / 8;
            if (npm < 650 && p.pieces(strong, ROOK) == 0 && p.pieces(strong, QUEEN) == 0 &&
                popcount(p.pieces(strong, BISHOP)) < 2)
                return e / 4;
            if (Options.search_v6) {
                const int wnpm = 320 * popcount(p.pieces(weak, KNIGHT)) +
                                 330 * popcount(p.pieces(weak, BISHOP)) +
                                 500 * popcount(p.pieces(weak, ROOK)) +
                                 900 * popcount(p.pieces(weak, QUEEN));
                if (wnpm > 0 && npm - wnpm <= 330) {
                    if (npm == wnpm && weak_pawns == 0) return e / 8;
                    return e * 2 / 5;  // KRB/KRN vs KR, KQB/KQN vs KQ, KBB/KBN vs KB sem peões -> quase empate
                }
            }
        } else if (strong_pawns == 1 && std::abs(e) < 350) {
            const int total_np = popcount(p.pieces(KNIGHT) | p.pieces(BISHOP) | p.pieces(ROOK) | p.pieces(QUEEN));
            if (total_np <= 2) e = e * 85 / 100;
        }
        return e;
    }

    // Avaliação da rede, sem a escala de finais. É este o valor guardado na tabela de
    // transposição: a escala depende do contador de 50 lances, que não entra na chave, e
    // aplicá-la antes de guardar fazia cada releitura escalar de novo o valor já escalado.
    int eval_net() const { return eval_net_pos(pos); }

    int eval_leaf() const { return scale_endgame_eval(pos, eval_net()); }

    int qsearch(int alpha, int beta, int ply) {
        pv_len[ply] = ply;
        ++nodes;
        if ((nodes & 255) == 0 || (node_cap && nodes >= node_cap)) check_limits();
        if (stopped()) return 0;
        if (ply > seldepth) seldepth = ply;
        if (ply >= MAX_PLY - 1) return eval_leaf();

        const int orig_alpha = alpha;
        Move tt_move = NO_MOVE;
        bool tt_found = false;
        TTData ttd;
        TTEntry* tte = nullptr;
        if (Options.qs_tt) {
            tte = tt->probe(pos.key, tt_found, ttd);
            if (tt_found) {
                tt_move = ttd.move;
                const int s = score_from_tt(ttd.score, ply);
                if (beta - alpha == 1 &&
                    (ttd.bound == BOUND_EXACT || (ttd.bound == BOUND_LOWER && s >= beta) ||
                     (ttd.bound == BOUND_UPPER && s <= alpha)))
                    return s;
            }
        }

        const bool in_check = pos.in_check();
        int best = -VALUE_MATE + ply;
        int stand = 0;
        int stand_net = EVAL_NONE;
        if (!in_check) {
            stand_net = eval_net();
            stand = scale_endgame_eval(pos, stand_net);
            if (stand >= beta) return stand;
            if (stand > alpha) alpha = stand;
            best = stand;
        }

        MoveList list;
        generate(pos, list, in_check ? GEN_ALL : GEN_CAPTURES);
        int scores[256];
        for (int i = 0; i < list.size; ++i)
            scores[i] = score_move(list.moves[i], tt_move, ply, NO_MOVE, false);  // SEE só na poda

        const Color us = pos.stm;
        int legal = 0;
        Move best_move = NO_MOVE;
        for (int i = 0; i < list.size; ++i) {
            const Move m = pick(list, scores, i);
            // Poda delta: nem capturando a peça a avaliação alcança alfa.
            if (!in_check && move_type(m) != PROMOTION && pos.board[to_sq(m)] != NO_PIECE &&
                stand + PieceValueEg[type_of(pos.board[to_sq(m)])] + 200 < alpha)
                continue;
            // Capturas que perdem material na troca não mudam o resultado da busca de capturas.
            if (!in_check && Options.see && !pos.see_ge(m, 0)) continue;
            pos.make(m);
            if (Options.qs_tt) tt->prefetch(pos.key);
            if (pos.attacked(pos.king_sq(us), ~us)) {
                pos.unmake(m);
                continue;
            }
            ++legal;
            const int s = -qsearch(-beta, -alpha, ply + 1);
            pos.unmake(m);
            if (stopped()) return 0;
            if (s > best) {
                best = s;
                best_move = m;
                if (s > alpha) {
                    alpha = s;
                    update_pv(ply, m);
                    if (s >= beta) break;
                }
            }
        }
        if (in_check && legal == 0) return -VALUE_MATE + ply;
        if (Options.search_v4 && Options.qs_tt && tte && (!tt_found || ttd.depth <= 0)) {
            const Bound b = best >= beta ? BOUND_LOWER : (best > orig_alpha ? BOUND_EXACT : BOUND_UPPER);
            tt->store(tte, pos.key, best_move, score_to_tt(best, ply), in_check ? EVAL_NONE : stand_net, 0, b);
        }
        return best;
    }

    int negamax(int depth, int alpha, int beta, int ply, bool allow_null, bool cut_node = false) {
        pv_len[ply] = ply;
        const bool pv_node = beta - alpha > 1;
        const bool root = ply == 0;

        if (!root) {
            if (pos.halfmove >= 100 || pos.is_repetition() || pos.insufficient_material()) return 0;
            // Poda pela distância do mate
            alpha = std::max(alpha, -VALUE_MATE + ply);
            beta = std::min(beta, VALUE_MATE - ply - 1);
            if (alpha >= beta) return alpha;
        }

        const bool in_check = pos.in_check();
        if (in_check) ++depth;  // extensão de xeque
        if (depth <= 0) return qsearch(alpha, beta, ply);

        ++nodes;
        if ((nodes & 255) == 0 || (node_cap && nodes >= node_cap)) check_limits();
        if (stopped()) return 0;
        if (ply >= MAX_PLY - 1) return eval_leaf();

        const Move excl = excluded[ply];
        bool found;
        TTData ttd;
        TTEntry* tte = tt->probe(pos.key, found, ttd);
        const Move tt_move = found ? ttd.move : NO_MOVE;
        if (found && !pv_node && excl == NO_MOVE && ttd.depth >= depth) {
            const int s = score_from_tt(ttd.score, ply);
            if (ttd.bound == BOUND_EXACT || (ttd.bound == BOUND_LOWER && s >= beta) ||
                (ttd.bound == BOUND_UPPER && s <= alpha))
                return s;
        }

        // Sondagem Syzygy WDL durante a busca (thread-safe via Fathom).
        const int tb_cap = std::min(syzygy::max_pieces(), Options.syzygy_probe_limit);
        if (!root && excl == NO_MOVE && tb_cap > 0 && pos.castling == 0 && pos.halfmove == 0) {
            const int pc = popcount(pos.occupied);
            if (pc <= tb_cap && (pc < syzygy::max_pieces() || depth >= Options.syzygy_probe_depth)) {
                const auto wdl = syzygy::probe_wdl(pos);
                if (wdl != syzygy::WdlResult::NONE) {
                    ++tb_hits;
                    int tb_score = 0;
                    Bound tb_bound = BOUND_EXACT;
                    if (wdl == syzygy::WdlResult::WIN ||
                        (!Options.syzygy_50_move_rule && wdl == syzygy::WdlResult::CURSED_WIN)) {
                        tb_score = VALUE_TB_WIN - ply;
                        tb_bound = BOUND_LOWER;
                    } else if (wdl == syzygy::WdlResult::LOSS ||
                               (!Options.syzygy_50_move_rule && wdl == syzygy::WdlResult::BLESSED_LOSS)) {
                        tb_score = -VALUE_TB_WIN + ply;
                        tb_bound = BOUND_UPPER;
                    }
                    if (tb_bound == BOUND_EXACT || (tb_bound == BOUND_LOWER ? tb_score >= beta : tb_score <= alpha)) {
                        tt->store(tte, pos.key, NO_MOVE, score_to_tt(tb_score, ply), EVAL_NONE,
                                  std::min(MAX_PLY - 1, depth + 6), tb_bound);
                        return tb_score;
                    }
                }
            }
        }

        // Redução iterativa interna: sem lance da tabela, a ordem é pior; busca um nível a menos
        // (a próxima iteração já encontra o lance na tabela).
        if (Options.iir && depth >= 4 && tt_move == NO_MOVE && !in_check && excl == NO_MOVE) --depth;

        // Avaliação estática consistente em toda a árvore:
        //   - fast_eval=true (CNX3): cabeça posicional rápida (~1+ MNPS) em qsearch e negamax;
        //   - fast_eval=false (CNX2/CNX3): cabeça relacional completa + incerteza σ em toda a árvore.
        int static_eval = -VALUE_INF;
        int raw_eval = -VALUE_INF;
        int net_eval = EVAL_NONE;  // saída da rede antes da escala de finais (é o que vai para a tabela)
        int eval_unc = 0;
        has_latent[ply] = false;
        const bool use_fast_v3 = Options.fast_eval && nnue::is_v3();
        if (!in_check) {
            const bool need_unc = !use_fast_v3 &&
                                  ((Options.uncertainty_search && nnue::is_v2()) ||
                                   (root && Options.strategic_crown && nnue::is_v2()));
            if (!need_unc && found && ttd.eval != EVAL_NONE && ttd.generation == tt->generation()) {
                net_eval = ttd.eval;
            } else if (!use_fast_v3 && nnue::is_v2()) {
                const auto ev = evaluate_full(pos);
                net_eval = ev.cp;
                eval_unc = ev.unc;
            } else {
                net_eval = evaluate(pos);
            }
            if (root) root_unc = eval_unc;
            raw_eval = scale_endgame_eval(pos, net_eval);
            static_eval = raw_eval;
            if (Options.online_adapt && nnue::enabled()) {
                const Color us_c = pos.stm;
                int corr = 0;
                if (Options.search_v4) {
                    const int pc = heur->pawn_corr[us_c][pos.pawn_key & 16383];
                    const int npw = heur->non_pawn_corr[us_c][WHITE][pos.non_pawn_key[WHITE] & 16383];
                    const int npb = heur->non_pawn_corr[us_c][BLACK][pos.non_pawn_key[BLACK] & 16383];
                    const int mc = heur->minor_corr[us_c][pos.minor_key & 16383];
                    corr = std::clamp((pc * 10 + npw * 7 + npb * 7 + mc * 6) / Params.corr_div, -180, 180);
                    if (depth >= 3) {
                        nnue::extract_latent32(pos.accumulator(), us_c, latent_stack[ply]);
                        has_latent[ply] = true;
                        float fdot = 0.0f;
                        for (int i = 0; i < 32; ++i) fdot += heur->fast_w[us_c][i] * latent_stack[ply][i];
                        corr += std::clamp(int(fdot), -64, 64);
                    }
                } else {
                    corr = std::clamp(int(heur->pawn_corr[us_c][pos.pawn_key & 16383]) / 16, -120, 120);
                    nnue::extract_latent32(pos.accumulator(), us_c, latent_stack[ply]);
                    has_latent[ply] = true;
                    float fdot = 0.0f;
                    for (int i = 0; i < 32; ++i) fdot += heur->fast_w[us_c][i] * latent_stack[ply][i];
                    corr += std::clamp(int(fdot), -80, 80);
                }
                static_eval = std::clamp(raw_eval + corr, -VALUE_MATE_IN_MAX + 1, VALUE_MATE_IN_MAX - 1);
            }
        }
        eval_stack[ply] = static_eval;
        const bool unc_on = !use_fast_v3 && Options.uncertainty_search && nnue::is_v2() && !in_check;
        // Avaliação usada nas podas: se a tabela tem um limite que a contradiz, fica com o limite.
        int prune_eval = static_eval;
        if (Options.tt_eval && found && !in_check && excl == NO_MOVE) {
            const int ts = score_from_tt(ttd.score, ply);
            if (std::abs(ts) < VALUE_MATE_IN_MAX &&
                (ttd.bound == BOUND_EXACT || (ttd.bound == BOUND_LOWER && ts > static_eval) ||
                 (ttd.bound == BOUND_UPPER && ts < static_eval)))
                prune_eval = ts;
        }
        // "Melhorando": a avaliação subiu em relação à da última vez que este lado jogou.
        bool improving = false;
        if (!in_check) {
            if (ply >= 2 && eval_stack[ply - 2] != -VALUE_INF) improving = static_eval > eval_stack[ply - 2];
            else if (ply >= 4 && eval_stack[ply - 4] != -VALUE_INF) improving = static_eval > eval_stack[ply - 4];
            else improving = true;
        }
        const bool imp_on = Options.improving;

        // Razoring (Fase 4): se avaliação estática está muito abaixo de alfa em baixa profundidade, verifica na qsearch.
        if (Options.search_v4 && !pv_node && !in_check && excl == NO_MOVE && depth <= Params.razor_depth &&
            std::abs(alpha) < VALUE_TB_WIN_IN_MAX && static_eval + Params.razor_base + Params.razor_mult * depth <= alpha) {
            const int qv = qsearch(alpha, alpha + 1, ply);
            if (stopped()) return 0;
            if (qv <= alpha) return qv;
        }

        // Poda de futilidade reversa (margem ajustada por improving e incerteza σ)
        int rfp_margin = Params.rfp_margin * (imp_on && improving ? depth - 1 : depth);
        if (unc_on) rfp_margin += std::clamp((eval_unc - 45) * depth / 2, -25 * depth, 60 * depth);
        if (!pv_node && !in_check && excl == NO_MOVE && depth <= Params.rfp_depth &&
            std::abs(beta) < VALUE_TB_WIN_IN_MAX && prune_eval - rfp_margin >= beta)
            return prune_eval;

        // Lance nulo (com busca de verificação em finais/zugzwang na SearchV6)
        if (!pv_node && !in_check && excl == NO_MOVE && allow_null && ply >= nmp_min_ply && depth >= 3 &&
            prune_eval >= beta && pos.has_non_pawn_material(pos.stm)) {
            int R = Params.nmp_base + depth / Params.nmp_div +
                    (Options.null_eval ? std::min((prune_eval - beta) / Params.nmp_eval_div, 3) : 0);
            if (unc_on && eval_unc >= 110) R = std::max(2, R - 1);
            pos.make_null();
            tt->prefetch(pos.key);
            move_stack[ply + 1] = NO_MOVE;
            piece_stack[ply + 1] = NO_PIECE;
            double_exts[ply + 1] = double_exts[ply];
            int s = -negamax(depth - 1 - R, -beta, -beta + 1, ply + 1, false, !cut_node);
            pos.unmake_null();
            if (stopped()) return 0;
            if (s >= beta) {
                if (s >= VALUE_MATE_IN_MAX) s = beta;
                if (!Options.search_v6 || nmp_min_ply > 0 || (depth < 12 && non_pawn_count(pos, pos.stm) >= 2))
                    return s;
                // Verificação de zugzwang em finais com <= 1 peça ou profundidade alta
                nmp_min_ply = ply + std::max(1, 3 * (depth - R) / 4);
                const int v = negamax(std::max(1, depth - R), beta - 1, beta, ply, false, cut_node);
                nmp_min_ply = 0;
                if (stopped()) return 0;
                if (v >= beta) return s;
            }
        }

        // ProbCut (Fase 4): se uma captura boa já supera beta + probcut_margin a profundidade reduzida, poda a subárvore.
        if (Options.search_v4 && !pv_node && !in_check && excl == NO_MOVE && depth >= 5 &&
            std::abs(beta) < VALUE_TB_WIN_IN_MAX) {
            const int prob_beta = std::min(beta + Params.probcut_margin, VALUE_TB_WIN_IN_MAX - 1);
            const int prob_depth = depth - 4;
            if (!(found && ttd.depth >= prob_depth && score_from_tt(ttd.score, ply) < prob_beta)) {
                MoveList caps;
                generate(pos, caps, GEN_CAPTURES);
                int cscores[256];
                for (int i = 0; i < caps.size; ++i)
                    cscores[i] = score_move(caps.moves[i], tt_move, ply, NO_MOVE, false);
                const Color us_pc = pos.stm;
                for (int i = 0; i < caps.size; ++i) {
                    const Move m = pick(caps, cscores, i);
                    if (!pos.see_ge(m, prob_beta - static_eval)) continue;
                    const Piece moved_pc = pos.board[from_sq(m)];
                    pos.make(m);
                    tt->prefetch(pos.key);
                    if (pos.attacked(pos.king_sq(us_pc), ~us_pc)) {
                        pos.unmake(m);
                        continue;
                    }
                    move_stack[ply + 1] = m;
                    piece_stack[ply + 1] = moved_pc;
                    double_exts[ply + 1] = double_exts[ply];
                    int v = -qsearch(-prob_beta, -prob_beta + 1, ply + 1);
                    if (!stopped() && v >= prob_beta)
                        v = -negamax(prob_depth, -prob_beta, -prob_beta + 1, ply + 1, true, !cut_node);
                    pos.unmake(m);
                    if (stopped()) return 0;
                    if (v >= prob_beta) {
                        tt->store(tte, pos.key, m, score_to_tt(v, ply), net_eval, prob_depth + 1, BOUND_LOWER);
                        return v;
                    }
                }
            }
        }

        // Extensão singular (com Double Extension +2 e Negative Extension -1 na Fase 4).
        int singular_ext = 0;
        if (Options.singular && !root && excl == NO_MOVE && depth >= Params.singular_depth && found &&
            tt_move != NO_MOVE && ttd.depth >= depth - 3 &&
            (ttd.bound == BOUND_LOWER || ttd.bound == BOUND_EXACT) && ply < 2 * root_depth) {
            const int tt_score = score_from_tt(ttd.score, ply);
            if (std::abs(tt_score) < VALUE_TB_WIN_IN_MAX) {
                const int sbeta = tt_score - (Params.singular_mult * depth) / 10;
                excluded[ply] = tt_move;
                const int v = negamax((depth - 1) / 2, sbeta - 1, sbeta, ply, false, cut_node);
                excluded[ply] = NO_MOVE;
                if (stopped()) return 0;
                if (v < sbeta) {
                    singular_ext = 1;
                    if (Options.search_v4 && !pv_node && v < sbeta - Params.double_ext_margin && double_exts[ply] < 6)
                        singular_ext = 2;
                } else if (sbeta >= beta) {
                    return sbeta;
                } else if (Options.search_v4 && tt_score >= beta) {
                    singular_ext = -1;
                }
            }
        }

        const Move prev = move_stack[ply];
        const Piece prev_piece = Options.search_v4 ? piece_stack[ply]
                                                   : (prev != NO_MOVE ? pos.board[to_sq(prev)] : NO_PIECE);
        const Move counter =
            Options.countermove && prev_piece != NO_PIECE ? heur->counter_moves[prev_piece][to_sq(prev)] : NO_MOVE;
        int* cont = Options.cont_hist && prev_piece != NO_PIECE ? heur->cont_hist[prev_piece][to_sq(prev)] : nullptr;
        int* cont2 = nullptr;
        if (Options.search_v4 && Options.cont_hist && ply >= 2 && move_stack[ply - 1] != NO_MOVE &&
            piece_stack[ply - 1] != NO_PIECE) {
            cont2 = heur->cont_hist[piece_stack[ply - 1]][to_sq(move_stack[ply - 1])];
        }
        int* cont4 = nullptr;
        if (Options.search_v5 && Options.cont_hist && ply >= 4 && move_stack[ply - 3] != NO_MOVE &&
            piece_stack[ply - 3] != NO_PIECE) {
            cont4 = heur->cont_hist[piece_stack[ply - 3]][to_sq(move_stack[ply - 3])];
        }
        const bool use_threats = Options.search_v5 && !in_check && depth >= 2;
        Threats thr{};
        bool thr_ready = false;
        auto ensure_threats = [&]() {
            if (use_threats && !thr_ready) {
                thr = compute_enemy_threats();
                thr_ready = true;
            }
        };
        const bool tt_cap = Options.search_v5 && tt_move != NO_MOVE && pos.is_capture(tt_move);

        // Fase 3: Política Bilinear Interna em nós profundos (depth >= 4, < 3% dos nós).
        nnue::PolicyContext pctx;
        const bool use_tree_pol = !root && depth >= 4 && Options.tree_policy && nnue::has_internal_policy();
        float pol_max_quiet = -1e9f;
        const bool use_staged = !root && !use_tree_pol;

        MoveList list;
        int scores[256];
        int list_idx = 0;
        MoveList bad_caps;
        int bad_scores[64];
        int bad_idx = 0;

        enum PickStage {
            ST_ALL,
            ST_TT,
            ST_GEN_CAPS,
            ST_GOOD_CAPS,
            ST_KILLER1,
            ST_KILLER2,
            ST_COUNTER,
            ST_GEN_QUIETS,
            ST_QUIETS,
            ST_BAD_CAPS,
            ST_DONE
        };
        PickStage stage = use_staged ? ST_TT : ST_ALL;
        Move tried_k1 = NO_MOVE, tried_k2 = NO_MOVE, tried_cnt = NO_MOVE;

        if (!use_staged) {
            ensure_threats();
            generate(pos, list, GEN_ALL);
            if (use_tree_pol) nnue::compute_policy_context(pos.accumulator(), pos, pctx);
            for (int i = 0; i < list.size; ++i) {
                const Move m = list.moves[i];
                int sc = score_move(m, tt_move, ply, counter, true, cont, cont2, cont4, thr_ready ? &thr : nullptr);
                if (use_tree_pol && m != tt_move && !pos.is_capture(m) && move_type(m) != PROMOTION) {
                    const float pl = nnue::score_policy_move(pctx, m);
                    if (pl > pol_max_quiet) pol_max_quiet = pl;
                    if (m != heur->killers[ply][0] && m != heur->killers[ply][1] && m != counter) {
                        sc += int(std::clamp(pl, -8.f, 8.f) * 1800.f);
                    }
                }
                scores[i] = sc;
            }
        }

        auto next_move = [&](int& out_score) -> Move {
            while (true) {
                switch (stage) {
                    case ST_ALL:
                        if (list_idx < list.size) {
                            const Move m = pick(list, scores, list_idx);
                            out_score = scores[list_idx++];
                            return m;
                        }
                        stage = ST_DONE;
                        return NO_MOVE;

                    case ST_TT:
                        stage = ST_GEN_CAPS;
                        if (tt_move != NO_MOVE && tt_move != excl && is_pseudo_legal(pos, tt_move)) {
                            out_score = 1 << 30;
                            return tt_move;
                        }
                        break;

                    case ST_GEN_CAPS: {
                        MoveList raw_caps;
                        generate(pos, raw_caps, GEN_CAPTURES);
                        list.size = 0;
                        list_idx = 0;
                        bad_caps.size = 0;
                        bad_idx = 0;
                        for (int i = 0; i < raw_caps.size; ++i) {
                            const Move m = raw_caps.moves[i];
                            if (m == tt_move || m == excl) continue;
                            const int sc = score_move(m, NO_MOVE, ply, NO_MOVE, true);
                            if (sc < 0 && bad_caps.size < 64) {
                                bad_scores[bad_caps.size] = sc;
                                bad_caps.add(m);
                            } else {
                                scores[list.size] = sc;
                                list.add(m);
                            }
                        }
                        stage = ST_GOOD_CAPS;
                        break;
                    }

                    case ST_GOOD_CAPS:
                        if (list_idx < list.size) {
                            const Move m = pick(list, scores, list_idx);
                            out_score = scores[list_idx++];
                            return m;
                        }
                        stage = ST_KILLER1;
                        break;

                    case ST_KILLER1: {
                        stage = ST_KILLER2;
                        const Move k1 = heur->killers[ply][0];
                        if (k1 != NO_MOVE && k1 != tt_move && k1 != excl && !pos.is_capture(k1) &&
                            move_type(k1) != PROMOTION && is_pseudo_legal(pos, k1)) {
                            tried_k1 = k1;
                            out_score = 1 << 26;
                            return k1;
                        }
                        break;
                    }

                    case ST_KILLER2: {
                        stage = ST_COUNTER;
                        const Move k2 = heur->killers[ply][1];
                        if (k2 != NO_MOVE && k2 != tt_move && k2 != tried_k1 && k2 != excl && !pos.is_capture(k2) &&
                            move_type(k2) != PROMOTION && is_pseudo_legal(pos, k2)) {
                            tried_k2 = k2;
                            out_score = (1 << 26) - 1;
                            return k2;
                        }
                        break;
                    }

                    case ST_COUNTER:
                        stage = ST_GEN_QUIETS;
                        if (counter != NO_MOVE && counter != tt_move && counter != tried_k1 && counter != tried_k2 &&
                            counter != excl && !pos.is_capture(counter) && move_type(counter) != PROMOTION &&
                            is_pseudo_legal(pos, counter)) {
                            tried_cnt = counter;
                            out_score = (1 << 26) - 2;
                            return counter;
                        }
                        break;

                    case ST_GEN_QUIETS: {
                        ensure_threats();
                        MoveList raw_q;
                        generate(pos, raw_q, GEN_QUIETS);
                        list.size = 0;
                        list_idx = 0;
                        const Threats* tp = thr_ready ? &thr : nullptr;
                        for (int i = 0; i < raw_q.size; ++i) {
                            const Move m = raw_q.moves[i];
                            if (m == tt_move || m == tried_k1 || m == tried_k2 || m == tried_cnt || m == excl)
                                continue;
                            scores[list.size] = score_move(m, NO_MOVE, ply, NO_MOVE, true, cont, cont2, cont4, tp);
                            list.add(m);
                        }
                        stage = ST_QUIETS;
                        break;
                    }

                    case ST_QUIETS:
                        if (list_idx < list.size) {
                            const Move m = pick(list, scores, list_idx);
                            out_score = scores[list_idx++];
                            return m;
                        }
                        stage = ST_BAD_CAPS;
                        break;

                    case ST_BAD_CAPS:
                        if (bad_idx < bad_caps.size) {
                            const Move m = pick(bad_caps, bad_scores, bad_idx);
                            out_score = bad_scores[bad_idx++];
                            return m;
                        }
                        stage = ST_DONE;
                        return NO_MOVE;

                    case ST_DONE:
                        return NO_MOVE;
                }
            }
        };

        const int lmp_count = (Params.lmp_quad > 0)
                                  ? ((Params.lmp_base + (Params.lmp_quad * depth * depth) / 10) /
                                     (imp_on && !improving ? 2 : 1))
                                  : (imp_on && !improving ? (Params.lmp_base + Params.lmp_mult * depth) / 2 + 1
                                                          : Params.lmp_base + Params.lmp_mult * depth);

        const Color us = pos.stm;
        const int orig_alpha = alpha;
        int best = -VALUE_INF, legal = 0;
        Move best_move = NO_MOVE;
        Move quiets_tried[256];
        Piece quiet_pieces[256];
        int n_quiets = 0;
        Move caps_tried[64];
        Piece cap_pieces[64];
        int cap_victims[64];
        int n_caps = 0;
        if (root && Options.root_trace) root_traces.clear();
        if (root && (Options.reanalyze || Options.strategic_crown))
            cand_suspicious[0] = cand_suspicious[1] = cand_suspicious[2] = false;

        int move_score = 0;
        Move m;
        while ((m = next_move(move_score)) != NO_MOVE) {
            if (m == excl) continue;
            const bool is_cap = pos.is_capture(m);
            const bool quiet = !is_cap && move_type(m) != PROMOTION;
            const Piece moved = pos.board[from_sq(m)];
            const int cap_vic = is_cap ? (move_type(m) == EN_PASSANT ? PAWN : type_of(pos.board[to_sq(m)])) : 0;
            const int q_hist = (quiet && legal >= 1)
                                   ? (heur->history[us][from_sq(m)][to_sq(m)] +
                                      (cont ? cont[moved * 64 + to_sq(m)] : 0) +
                                      (cont2 ? cont2[moved * 64 + to_sq(m)] : 0) +
                                      (cont4 ? cont4[moved * 64 + to_sq(m)] / 2 : 0))
                                   : 0;
            bool esc_thr = false, into_thr = false;
            if (use_threats && quiet && legal >= 1) {
                ensure_threats();
                esc_thr = escaped_threat(type_of(moved), from_sq(m), to_sq(m), thr);
                into_thr = !esc_thr && walked_into_threat(type_of(moved), to_sq(m), thr);
            }
            const bool pawn_push_7 =
                Options.search_v6 && quiet && type_of(moved) == PAWN && relative_rank(us, to_sq(m)) == 6;
            const bool passed_push = Options.search_v6 && quiet && type_of(moved) == PAWN &&
                                     relative_rank(us, to_sq(m)) >= 4 && is_passed_pawn_sq(pos, us, to_sq(m));
            const bool protect_quiet =
                esc_thr || pawn_push_7 || (passed_push && relative_rank(us, to_sq(m)) >= 5);
            // Troca estática, calculada antes do lance (a poda só acontece depois, sem xeque).
            const bool see_prune = Options.see && !root && !in_check && depth <= Params.see_prune_depth && legal >= 1 &&
                                   best > -VALUE_TB_WIN_IN_MAX && !pawn_push_7 &&
                                   !pos.see_ge(m, quiet ? -Params.see_quiet * depth : -Params.see_cap * depth);

            pos.make(m);
            tt->prefetch(pos.key);
            if (pos.attacked(pos.king_sq(us), ~us)) {
                pos.unmake(m);
                continue;
            }
            ++legal;
            const bool gives_check = pos.in_check();

            if (see_prune && !gives_check) {
                pos.unmake(m);
                continue;
            }

            // Podas de lances silenciosos em profundidade baixa
            if (!pv_node && !in_check && !gives_check && quiet && legal > 1 && best > -VALUE_TB_WIN_IN_MAX) {
                if (depth <= Params.lmp_depth && legal > lmp_count && !protect_quiet) {
                    pos.unmake(m);
                    continue;
                }
                if (Options.search_v4 && depth <= Params.hist_prune_depth && q_hist < -Params.hist_prune_mult * depth &&
                    !protect_quiet) {
                    pos.unmake(m);
                    continue;
                }
                if (depth <= Params.fp_depth && !protect_quiet) {
                    int fp_margin = Params.fp_base + Params.fp_margin * depth;
                    if (unc_on) fp_margin += std::clamp((eval_unc - 45) * depth, -30 * depth, 90 * depth);
                    if (prune_eval + fp_margin <= alpha) {
                        pos.unmake(m);
                        continue;
                    }
                }
            }
            if (quiet) {
                quiets_tried[n_quiets] = m;
                quiet_pieces[n_quiets++] = moved;
            } else if (is_cap && n_caps < 64) {
                caps_tried[n_caps] = m;
                cap_pieces[n_caps] = moved;
                cap_victims[n_caps++] = cap_vic;
            }

            int ext = (m == tt_move ? singular_ext : 0);
            if (Options.search_v6 && ext == 0 && pawn_push_7 && !gives_check && popcount(pos.occupied) <= 12 &&
                ply < 2 * root_depth) {
                ext = 1;
            }
            const int new_depth = depth - 1 + ext;
            move_stack[ply + 1] = m;
            piece_stack[ply + 1] = moved;
            double_exts[ply + 1] = double_exts[ply] + (ext >= 2 ? 1 : 0);
            const U64 nodes_before = nodes;
            const int move_alpha = alpha;
            int searched_depth = new_depth;
            bool used_narrow = false;
            bool used_reduced = false;
            int win_lo = alpha, win_hi = beta;
            int s;
            if (legal == 1) {
                used_narrow = (beta - alpha == 1);
                s = -negamax(new_depth, -beta, -alpha, ply + 1, true, pv_node ? false : !cut_node);
            } else {
                int r = 0;
                if (depth >= 3 && legal > 3 && !in_check && !gives_check &&
                    (quiet || (Options.search_v4 && is_cap && move_score < 0))) {
                    r = Reductions[std::min(depth, 63)][std::min(legal, 63)];
                    if (pv_node) --r;
                    if (Options.search_v5 && cut_node && !pv_node && !protect_quiet) ++r;
                    if (m == heur->killers[ply][0] || m == heur->killers[ply][1]) --r;
                    if (imp_on && !improving) ++r;
                    if (esc_thr) --r;
                    else if (into_thr && !pv_node && !cut_node && !protect_quiet) ++r;
                    if (pawn_push_7) r -= 2;
                    else if (passed_push) --r;
                    if (tt_cap && quiet && !cut_node && !protect_quiet) ++r;
                    if (Options.hist_lmr && quiet) {
                        if (Options.search_v5) r -= q_hist / Params.hist_lmr_div;
                        else if (Options.search_v4) r -= q_hist / 10000;
                        else r -= heur->history[us][from_sq(m)][to_sq(m)] / 8192;
                    }
                    if (unc_on) {
                        if (eval_unc >= 90) --r;
                        else if (eval_unc <= 25 && !pv_node) ++r;
                    }
                    if (use_tree_pol && quiet && pol_max_quiet > -1e8f) {
                        const float gap = pol_max_quiet - nnue::score_policy_move(pctx, m);
                        if (gap <= 0.6f) --r;
                        else if (gap >= 3.0f && !pv_node) ++r;
                    }
                    if (root && Options.strategic_crown && neural_rank[m] >= 1 && neural_rank[m] <= 3) --r;
                    r = std::clamp(r, 0, new_depth - 1);
                }
                used_narrow = true;
                used_reduced = (r > 0);
                searched_depth = new_depth - r;
                win_lo = alpha;
                win_hi = alpha + 1;
                s = -negamax(new_depth - r, -alpha - 1, -alpha, ply + 1, true, true);
                if (s > alpha && r > 0) {
                    used_reduced = false;
                    searched_depth = new_depth;
                    s = -negamax(new_depth, -alpha - 1, -alpha, ply + 1, true, !cut_node);
                }
                if (s > alpha && s < beta) {
                    used_narrow = false;
                    used_reduced = false;
                    searched_depth = new_depth;
                    win_lo = alpha;
                    win_hi = beta;
                    s = -negamax(new_depth, -beta, -alpha, ply + 1, true, false);
                }
            }
            if (root && !stopped()) {
                const Bound mbound = s >= beta ? BOUND_LOWER : (s > move_alpha ? BOUND_EXACT : BOUND_UPPER);
                if (Options.reanalyze || Options.strategic_crown) {
                    for (int k = 0; k < top_count; ++k) {
                        if (m == top_moves[k])
                            cand_suspicious[k] = (mbound == BOUND_UPPER) && (used_narrow || used_reduced);
                    }
                }
                if (Options.root_trace) {
                    RootMoveTrace tr;
                    tr.move = m;
                    tr.neural_rank = neural_rank[m];
                    tr.eff_rank = legal;
                    tr.req_depth = new_depth;
                    tr.searched_depth = searched_depth;
                    tr.alpha = win_lo;
                    tr.beta = win_hi;
                    tr.score = s;
                    tr.bound = mbound;
                    tr.nodes = nodes - nodes_before;
                    tr.narrow = used_narrow;
                    tr.reduced = used_reduced;
                    if (pv_len[1] > 1) {
                        tr.reply = pv[1][1];
                        for (int k = 1; k < pv_len[1]; ++k) {
                            if (k > 1) tr.pv_str += ' ';
                            tr.pv_str += move_to_uci(pv[1][k]);
                        }
                    } else {
                        bool cfound = false;
                        TTData cttd;
                        tt->probe(pos.key, cfound, cttd);
                        if (cfound && cttd.move != NO_MOVE) tr.reply = cttd.move;
                    }
                    root_traces.push_back(std::move(tr));
                }
            }
            pos.unmake(m);
            if (stopped()) return 0;

            if (s > best) {
                best = s;
                best_move = m;
                if (root) root_best_nodes = nodes - nodes_before;
                if (s > alpha) {
                    alpha = s;
                    update_pv(ply, m);
                    if (s >= beta) {
                        const int bonus = std::min(depth * depth, Params.hist_bonus_max);
                        if (quiet) {
                            if (heur->killers[ply][0] != m) {
                                heur->killers[ply][1] = heur->killers[ply][0];
                                heur->killers[ply][0] = m;
                            }
                            if (prev_piece != NO_PIECE) heur->counter_moves[prev_piece][to_sq(prev)] = m;
                            int& h = heur->history[us][from_sq(m)][to_sq(m)];
                            h += bonus - h * bonus / 16384;
                            for (int q = 0; q < n_quiets - 1; ++q) {
                                int& hq = heur->history[us][from_sq(quiets_tried[q])][to_sq(quiets_tried[q])];
                                hq -= bonus + hq * bonus / 16384;
                            }
                            if (cont) {
                                int& c = cont[moved * 64 + to_sq(m)];
                                c += bonus - c * bonus / 16384;
                                for (int q = 0; q < n_quiets - 1; ++q) {
                                    int& cq = cont[quiet_pieces[q] * 64 + to_sq(quiets_tried[q])];
                                    cq -= bonus + cq * bonus / 16384;
                                }
                            }
                            if (cont2) {
                                int& c = cont2[moved * 64 + to_sq(m)];
                                c += bonus - c * bonus / 16384;
                                for (int q = 0; q < n_quiets - 1; ++q) {
                                    int& cq = cont2[quiet_pieces[q] * 64 + to_sq(quiets_tried[q])];
                                    cq -= bonus + cq * bonus / 16384;
                                }
                            }
                            if (cont4) {
                                const int b4 = bonus / 2;
                                int& c = cont4[moved * 64 + to_sq(m)];
                                c += b4 - c * b4 / 16384;
                                for (int q = 0; q < n_quiets - 1; ++q) {
                                    int& cq = cont4[quiet_pieces[q] * 64 + to_sq(quiets_tried[q])];
                                    cq -= b4 + cq * b4 / 16384;
                                }
                            }
                        } else if (Options.search_v4 && is_cap) {
                            int& ch = heur->cap_hist[moved][to_sq(m)][cap_vic];
                            ch += bonus - ch * bonus / 16384;
                        }
                        if (Options.search_v4) {
                            const int cap_pen_end = is_cap ? (n_caps - 1) : n_caps;
                            for (int c = 0; c < cap_pen_end; ++c) {
                                int& ch = heur->cap_hist[cap_pieces[c]][to_sq(caps_tried[c])][cap_victims[c]];
                                ch -= bonus + ch * bonus / 16384;
                            }
                        }
                        break;
                    }
                }
            }
        }

        if (legal == 0) return excl != NO_MOVE ? alpha : in_check ? -VALUE_MATE + ply : 0;
        if (excl != NO_MOVE) return best;  // busca de verificação: não grava na tabela

        const Bound bound = best >= beta ? BOUND_LOWER : best > orig_alpha ? BOUND_EXACT : BOUND_UPPER;
        // Fase 2/4: Atualização online de memória de correção multi-chave + Fast-Weights
        if (Options.online_adapt && !in_check && std::abs(best) < VALUE_MATE_IN_MAX &&
            (best_move == NO_MOVE || !pos.is_capture(best_move)) &&
            (bound == BOUND_EXACT || (bound == BOUND_LOWER && best > static_eval) ||
             (bound == BOUND_UPPER && best < static_eval))) {
            const int err = std::clamp(best - static_eval, -200, 200);
            const int wd = std::min(depth * depth + 1, 64);
            auto upd_corr = [&](std::int16_t& slot) {
                const int nv = int(slot) + (err * 16 - int(slot)) * wd / 512;
                slot = std::int16_t(std::clamp(nv, -1920, 1920));
            };
            upd_corr(heur->pawn_corr[us][pos.pawn_key & 16383]);
            if (Options.search_v4) {
                upd_corr(heur->non_pawn_corr[us][WHITE][pos.non_pawn_key[WHITE] & 16383]);
                upd_corr(heur->non_pawn_corr[us][BLACK][pos.non_pawn_key[BLACK] & 16383]);
                upd_corr(heur->minor_corr[us][pos.minor_key & 16383]);
            }
            if (has_latent[ply]) {
                const float* z = latent_stack[ply];
                float norm2 = 1.0f;
                for (int i = 0; i < 32; ++i) norm2 += z[i] * z[i];
                const float lr = (0.04f * float(wd) / 64.0f) / norm2;
                constexpr float decay = 0.9992f;
                for (int i = 0; i < 32; ++i) {
                    heur->fast_w[us][i] =
                        std::clamp(heur->fast_w[us][i] * decay + lr * float(err) * z[i], -25.0f, 25.0f);
                }
            }
        }
        tt->store(tte, pos.key, best_move, score_to_tt(best, ply), in_check ? EVAL_NONE : net_eval, depth, bound);
        return best;
    }

    void set_time() {
        const Color us = pos.stm;
        start = (Options.smart_time && limits.has_start_time) ? limits.start_time : Clock::now();
        node_cap = limits.nodes;
        clock_mode = false;
        if (limits.movetime > 0) {
            timed = true;
            if (Options.smart_time) {
                // Reserva calibrada pela latência de transporte/thread observada (~6 ms de pico).
                const long long mt = static_cast<long long>(limits.movetime);
                const long long reserve = std::clamp<long long>(mt / 12, 7LL, 12LL);
                hard_ms = soft_ms = std::max(1LL, mt - reserve);
            } else {
                hard_ms = soft_ms = std::max(1, limits.movetime - 25);
            }
        } else if (limits.time[us] >= 0 && !limits.infinite) {
            timed = true;
            clock_mode = true;
            const long long t = limits.time[us], inc = limits.inc[us];
            if (Options.smart_time && Options.search_v6) {
                const int move_num = std::max(pos.fullmove, pos.game_ply() / 2 + 1);
                const long long base_mtg = (inc > 0)
                                               ? std::clamp<long long>(30 - move_num / 4, 16, 26)
                                               : std::clamp<long long>(36 - move_num / 5, 22, 32);
                const long long mtg = limits.movestogo > 0 ? std::min<long long>(limits.movestogo, 40) : base_mtg;
                const long long reserve = std::clamp<long long>(t / 25, std::min(t / 4, 15LL), 350LL);
                const long long inc_share = (inc * 85) / 100;
                soft_ms = std::max(1LL, (t - reserve) / mtg + inc_share);
                hard_ms = std::max(1LL, std::min((t - reserve) * 2 / 5, soft_ms * 4));
                soft_ms = std::min(soft_ms, hard_ms);
            } else {
                const long long base_mtg = (Options.smart_time && Options.search_v5 && inc > 0) ? 26 : 30;
                const long long mtg = limits.movestogo > 0 ? std::min<long long>(limits.movestogo, 40) : base_mtg;
                const long long reserve =
                    Options.smart_time ? std::clamp<long long>(t / 20, std::min(t / 4, 10LL), 500LL)
                                       : std::min(t / 10, 1000LL);
                const long long inc_share = (Options.smart_time && Options.search_v5) ? (inc * 4 / 5) : (inc * 3 / 4);
                soft_ms = std::max(1LL, (t - reserve) / mtg + inc_share);
                hard_ms = std::max(1LL, std::min((t - reserve) / 3, soft_ms * 4));
                soft_ms = std::min(soft_ms, hard_ms);
            }
        }
        active_hard_ms = hard_ms;
    }

    std::string score_str(int s) const {
        if (s >= VALUE_MATE_IN_MAX) return "mate " + std::to_string((VALUE_MATE - s + 1) / 2);
        if (s <= -VALUE_MATE_IN_MAX) return "mate " + std::to_string(-(VALUE_MATE + s) / 2);
        return "cp " + std::to_string(s);
    }

    SearchResult run(bool print_info) {
        if (!is_helper) set_time();
        std::memset(heur->killers, 0, sizeof(heur->killers));
        SearchResult result;

        // Garante um lance mesmo se a busca for interrompida muito cedo.
        SharedRootPolicy local_root;
        const SharedRootPolicy* rp = shared_root;
        if (!rp) {
            if (allow_policy) {
                prepare_root_policy(pos, local_root);
            } else {
                generate_legal(pos, local_root.legal);
                if (local_root.legal.size > 0) local_root.best = local_root.legal.moves[0];
            }
            rp = &local_root;
        }
        const MoveList& legal = rp->legal;
        if (legal.size > 0) result.best = rp->best;

        move_stack[0] = NO_MOVE;
        piece_stack[0] = NO_PIECE;
        double_exts[0] = 0;
        eval_stack[0] = -VALUE_INF;
        for (Move& e : excluded) e = NO_MOVE;
        if (rp->have_order) {
            for (const auto& kv : rp->move_scores) root_scores[kv.first] = kv.second;
            for (const auto& kv : rp->move_ranks) neural_rank[kv.first] = kv.second;
            top_count = rp->top_count;
            for (int k = 0; k < top_count; ++k) top_moves[k] = rp->top_moves[k];
            have_order = true;
            if (print_info) sync_print("info string politica Conexo: " + move_to_uci(result.best));
        }
        auto emit_trace = [&](const char* status, int d, int asp_alpha, int asp_beta, int asp_score) {
            if (!Options.root_trace || !print_info) return;
            std::ostringstream hdr;
            hdr << "info string trace_iter depth " << d << " status " << status
                << " window " << asp_alpha << " " << asp_beta << " score " << asp_score
                << " count " << root_traces.size();
            sync_print(hdr.str());
            for (const auto& tr : root_traces) {
                const char* bstr = tr.bound == BOUND_EXACT ? "EXACT" : tr.bound == BOUND_LOWER ? "LOWER" : "UPPER";
                std::ostringstream o;
                o << "info string trace_move depth " << d << " move " << move_to_uci(tr.move)
                  << " nrank " << tr.neural_rank << " erank " << tr.eff_rank
                  << " reqd " << tr.req_depth << " srchd " << tr.searched_depth
                  << " win " << tr.alpha << " " << tr.beta
                  << " score " << tr.score << " bound " << bstr
                  << " narrow " << int(tr.narrow) << " red " << int(tr.reduced)
                  << " nodes " << tr.nodes
                  << " reply " << (tr.reply != NO_MOVE ? move_to_uci(tr.reply) : "-");
                if (!tr.pv_str.empty()) o << " pv " << move_to_uci(tr.move) << ' ' << tr.pv_str;
                sync_print(o.str());
            }
        };
        int prev = 0;
        double prev_iter_ms = -1.0, last_iter_ms = -1.0;
        Move prev_best = NO_MOVE;
        int stable_iters = 0;
        double best_instab = 0.0;
        int prev_iter_score = 0;
        bool have_prev_score = false;
        nmp_min_ply = 0;
        int div_streak[3] = {0, 0, 0};
        bool last_suspicious[3] = {false, false, false};
        const bool crown_or_rean = Options.reanalyze || Options.strategic_crown;
        auto find_eligible = [&](int skip_idx = -1) -> int {
            const int max_k = Options.strategic_crown ? top_count : std::min(top_count, 2);
            const int min_streak = (Options.strategic_crown && root_unc >= 85) ? 1 : 2;
            for (int k = 0; k < max_k; ++k) {
                if (k == skip_idx) continue;
                if (div_streak[k] >= min_streak && last_suspicious[k] && top_moves[k] != result.best) return k;
            }
            return -1;
        };
        for (root_depth = 1; root_depth <= limits.depth && legal.size > 0; ++root_depth) {
            if (is_helper && root_depth >= 4) {
                if (Options.search_v6) {
                    static constexpr int SkipMod[8] = {1, 2, 3, 2, 3, 4, 2, 3};
                    static constexpr int SkipOff[8] = {0, 0, 0, 1, 1, 2, 0, 2};
                    if (((root_depth + SkipOff[thread_id & 7]) % SkipMod[thread_id & 7]) == 0) continue;
                } else if (((root_depth + thread_id) & 1) == 0) {
                    continue;
                }
            }
            const double iter_start = elapsed_ms_f();
            const U64 iter_start_nodes = nodes;
            root_best_nodes = 0;
            seldepth = 0;
            int delta = Options.search_v5 ? Params.asp_delta : 30, alpha = -VALUE_INF, beta = VALUE_INF;
            if (root_depth >= 5) {
                alpha = std::max(prev - delta, -VALUE_INF);
                beta = std::min(prev + delta, VALUE_INF);
            }
            int s;
            while (true) {  // janela de aspiração
                s = negamax(root_depth, alpha, beta, 0, true, false);
                if (stopped()) {
                    emit_trace("ABORTED", root_depth, alpha, beta, s);
                    break;
                }
                if (s <= alpha) {
                    emit_trace("ASP_FAIL_LOW", root_depth, alpha, beta, s);
                    beta = (alpha + beta) / 2;
                    alpha = std::max(s - delta, -VALUE_INF);
                } else if (s >= beta) {
                    emit_trace("ASP_FAIL_HIGH", root_depth, alpha, beta, s);
                    beta = std::min(s + delta, VALUE_INF);
                } else {
                    emit_trace("COMPLETE", root_depth, alpha, beta, s);
                    break;
                }
                delta += delta / 2 + (Options.search_v5 ? 8 : 10);
            }
            if (stopped()) {
                // Interrompida: vale o resultado da última iteração completa.
                if (root_depth == 1 && pv_len[0] > 0) result.best = pv[0][0];
                break;
            }

            prev = s;
            result.best = pv[0][0];
            result.score = s;
            result.depth = root_depth;

            if (crown_or_rean) {
                for (int k = 0; k < top_count; ++k) {
                    if (top_moves[k] == result.best) {
                        div_streak[k] = 0;
                        last_suspicious[k] = false;
                    } else {
                        ++div_streak[k];
                        last_suspicious[k] = cand_suspicious[k];
                    }
                }
                if (limits.nodes > 0 && find_eligible() >= 0) {
                    const U64 reserve = limits.nodes * (Options.strategic_crown ? 18 : 15) / 100;
                    node_cap = limits.nodes > reserve ? limits.nodes - reserve : limits.nodes;
                    if (nodes >= node_cap) break;
                } else {
                    node_cap = limits.nodes;
                }
            }

            if (print_info) {
                flush_nodes();
                const U64 shown_nodes = smp_nodes ? smp_nodes->load(std::memory_order_relaxed) : nodes;
                const U64 shown_tbhits = smp_tbhits ? smp_tbhits->load(std::memory_order_relaxed) : tb_hits;
                const long long ms = elapsed();
                std::ostringstream o;
                o << "info depth " << root_depth << " seldepth " << seldepth << " score " << score_str(s)
                  << " nodes " << shown_nodes << " nps " << (ms > 0 ? shown_nodes * 1000 / ms : shown_nodes)
                  << " time " << ms << " hashfull " << tt->hashfull();
                if (shown_tbhits > 0) o << " tbhits " << shown_tbhits;
                o << " pv";
                for (int i = 0; i < pv_len[0]; ++i) o << ' ' << move_to_uci(pv[0][i]);
                sync_print(o.str());
            }

            if (std::abs(s) >= VALUE_MATE_IN_MAX && root_depth > 8 && !limits.infinite) break;
            if (!is_helper && clock_mode && Options.search_v6 && legal.size == 1 && root_depth >= 2 && !limits.infinite)
                break;
            const double iter_dur = elapsed_ms_f() - iter_start;
            if (Options.search_v6 && root_depth >= 4 && prev_best != NO_MOVE) {
                if (result.best != prev_best) {
                    best_instab = std::min(2.0, best_instab + 1.0);
                    stable_iters = 0;
                } else {
                    best_instab *= 0.55;
                    ++stable_iters;
                }
            }
            prev_best = result.best;
            if (timed) {
                if (Options.smart_time && Options.search_v6) {
                    const double el = elapsed_ms_f();
                    double eff_soft = double(soft_ms);
                    if (clock_mode && root_depth >= 5) {
                        const U64 iter_nodes = std::max<U64>(1, nodes - iter_start_nodes);
                        const double best_frac = std::clamp(double(root_best_nodes) / double(iter_nodes), 0.0, 1.0);
                        double stab_scale = 1.0;
                        if (best_instab < 0.08 && stable_iters >= 4 && best_frac >= 0.78) {
                            stab_scale = 0.65;
                        } else {
                            stab_scale = std::clamp(
                                1.0 + 0.28 * best_instab + std::max(0.0, 0.55 - best_frac) * 0.8, 0.85, 1.75);
                        }
                        double eval_scale = 1.0;
                        if (have_prev_score && std::abs(s) < VALUE_MATE_IN_MAX &&
                            std::abs(prev_iter_score) < VALUE_MATE_IN_MAX) {
                            const int drop = prev_iter_score - s;
                            if (drop > 15) eval_scale = std::clamp(1.0 + double(drop - 15) / 75.0, 1.0, 1.55);
                            else if (drop < -30 && stable_iters >= 2) eval_scale = 0.90;
                        }
                        eff_soft = std::min(double(hard_ms) * 0.90,
                                            double(soft_ms) * std::clamp(stab_scale * eval_scale, 0.55, 2.25));
                    }
                    if (clock_mode) {
                        if (el >= eff_soft * 0.72) break;
                        if (prev_iter_ms >= 0.5 && last_iter_ms >= 0.5) {
                            const double ratio = std::clamp(iter_dur / last_iter_ms, 1.2, 4.0);
                            const double est_next = iter_dur * ratio;
                            if (el >= eff_soft * 0.48 && el + est_next * 0.50 > eff_soft) break;
                        }
                    } else {
                        if (prev_iter_ms >= 0.5 && last_iter_ms >= 0.5) {
                            const double ratio = std::clamp(iter_dur / last_iter_ms, 1.2, 4.0);
                            const double est_next = iter_dur * ratio;
                            if (el + est_next * 0.70 > eff_soft) break;
                        } else if (el >= eff_soft * 0.60) {
                            break;
                        }
                    }
                } else if (Options.smart_time) {
                    const double el = elapsed_ms_f();
                    const double budget = double(soft_ms);
                    if (prev_iter_ms >= 0.5 && last_iter_ms >= 0.5) {
                        const double ratio = std::clamp(iter_dur / last_iter_ms, 1.2, 4.0);
                        const double est_next = iter_dur * ratio;
                        if (el + est_next > budget) break;
                    } else if (el >= budget * 0.55) {
                        break;
                    }
                } else {
                    if (elapsed() >= (long long)(double(soft_ms) * 0.6)) break;
                }
            }
            prev_iter_score = s;
            have_prev_score = true;
            prev_iter_ms = last_iter_ms;
            last_iter_ms = iter_dur;
        }

        // H2 / Fase 3 Coroa Estratégica: Reanálise seletiva em janela completa dos favoritos neurais elegíveis.
        const int max_verifications = Options.strategic_crown ? 2 : 1;
        int prev_verified = -1;
        for (int vtry = 0; vtry < max_verifications && !is_helper && crown_or_rean; ++vtry) {
            const int cand_idx = find_eligible(prev_verified);
            if (cand_idx < 0) break;
            prev_verified = cand_idx;
            const Move re_cand = top_moves[cand_idx];
            if (StopSearch.load(std::memory_order_relaxed) || result.depth < 2 ||
                std::abs(result.score) >= VALUE_MATE_IN_MAX || limits.infinite)
                break;
            ++LastReanalyzeStats.eligible;
            bool can_run = false;
            const double frac = Options.strategic_crown ? 0.18 : 0.15;
            if (timed) {
                const double el = elapsed_ms_f();
                const double rem = double(hard_ms) - el;
                const double alloc = std::min(rem, double(soft_ms) * frac / max_verifications);
                if (alloc >= 2.0) {
                    active_hard_ms = std::min(hard_ms, (long long)std::floor(el + alloc));
                    node_cap = limits.nodes;
                    can_run = true;
                }
            } else if (limits.nodes > 0) {
                const U64 rem = limits.nodes > nodes ? limits.nodes - nodes : 0;
                const U64 alloc = std::min(rem, U64(double(limits.nodes) * frac / max_verifications));
                if (alloc >= 32) {
                    node_cap = nodes + alloc;
                    can_run = true;
                }
            } else {
                node_cap = nodes + std::max<U64>(256, nodes * 15 / 100);
                can_run = true;
            }
            if (!can_run) break;
            local_stop = false;
            ++LastReanalyzeStats.started;
            const U64 n0 = nodes;
            const int cand_depth = result.depth - 1 + (pos.in_check() ? 1 : 0);
            pos.make(re_cand);
            move_stack[1] = re_cand;
            pv_len[1] = 1;
            const int cand_score = -negamax(cand_depth, -VALUE_INF, VALUE_INF, 1, true);
            pos.unmake(re_cand);
            LastReanalyzeStats.nodes += (nodes - n0);
            const bool done = !stopped();
            bool switched = false;
            if (done) {
                ++LastReanalyzeStats.completed;
                if (cand_score > result.score) {
                    switched = true;
                    ++LastReanalyzeStats.switched;
                    result.best = re_cand;
                    result.score = cand_score;
                    if (print_info) {
                        const long long ms = elapsed();
                        std::ostringstream o;
                        o << "info depth " << result.depth << " seldepth " << seldepth << " score "
                          << score_str(cand_score) << " nodes " << nodes << " nps "
                          << (ms > 0 ? nodes * 1000 / ms : nodes) << " time " << ms << " hashfull "
                          << tt->hashfull() << " pv " << move_to_uci(re_cand);
                        for (int i = 1; i < pv_len[1]; ++i) o << ' ' << move_to_uci(pv[1][i]);
                        sync_print(o.str());
                    }
                }
            }
            if (Options.root_trace && print_info) {
                std::ostringstream o;
                o << "info string reanalyze cand " << move_to_uci(re_cand) << " depth " << result.depth
                  << " done " << int(done) << " score " << cand_score << " switched " << int(switched)
                  << " nodes " << (nodes - n0);
                sync_print(o.str());
            }
        }
        flush_nodes();
        result.nodes = smp_nodes ? smp_nodes->load(std::memory_order_relaxed) : nodes;
        if (!is_helper) {
            while (limits.infinite && !StopSearch) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return result;
    }
};

void fill_reductions() {
    const double base = Params.lmr_base / 100.0;
    const double div = std::max(0.5, Params.lmr_div / 100.0);
    for (int d = 1; d < 64; ++d)
        for (int m = 1; m < 64; ++m) Reductions[d][m] = int(base + std::log(d) * std::log(m) / div);
}

void init_search_tables() {
    static std::once_flag flag;
    std::call_once(flag, []() {
        fill_reductions();
        for (int s = 0; s < 64; ++s) {
            const int f = file_of(s), r = rank_of(s);
            U64 files = FILE_A_BB << f;
            if (f > 0) files |= FILE_A_BB << (f - 1);
            if (f < 7) files |= FILE_A_BB << (f + 1);
            U64 ahead_w = 0, ahead_b = 0;
            for (int rr = r + 1; rr < 8; ++rr) ahead_w |= RANK_1_BB << (8 * rr);
            for (int rr = r - 1; rr >= 0; --rr) ahead_b |= RANK_1_BB << (8 * rr);
            PassedSpan[WHITE][s] = files & ahead_w;
            PassedSpan[BLACK][s] = files & ahead_b;
        }
    });
}

}  // namespace

#ifdef TUNE_PARAMS
void rebuild_reductions() { fill_reductions(); }
#endif

void clear_search_heuristics() {
    for (auto& h : ThreadData)
        if (h) h->clear();
    LastReanalyzeStats = ReanalyzeStats{};
}

struct IsolatedSearcher::Impl {
    TranspositionTable tt;
    ThreadHeuristics heur;
    std::unique_ptr<Searcher> searcher;
    Impl(size_t hash_mb) : searcher(std::make_unique<Searcher>()) {
        tt.resize(hash_mb);
        heur.clear();
    }
};

IsolatedSearcher::IsolatedSearcher(size_t hash_mb) : impl_(std::make_unique<Impl>(hash_mb)) {
    init_search_tables();
}

IsolatedSearcher::~IsolatedSearcher() = default;

void IsolatedSearcher::new_game() {
    impl_->tt.clear();
    impl_->heur.clear();
}

SearchResult IsolatedSearcher::search_nodes(const Position& pos, U64 nodes, int max_depth, bool use_policy) {
    impl_->tt.new_search();
    Searcher* s = impl_->searcher.get();
    s->pos = pos;
    s->pos.refresh_accumulator();
    s->limits = SearchLimits{};
    s->limits.nodes = nodes;
    s->limits.depth = std::clamp(max_depth, 1, MAX_PLY - 1);
    s->heur = &impl_->heur;
    s->tt = &impl_->tt;
    s->shared_root = nullptr;
    s->allow_policy = use_policy;
    s->thread_id = 0;
    s->is_helper = false;
    s->smp_stop = nullptr;
    s->smp_nodes = nullptr;
    s->smp_tbhits = nullptr;
    s->timed = false;
    s->clock_mode = false;
    s->local_stop = false;
    s->nodes = 0;
    s->reported_nodes = 0;
    s->tb_hits = 0;
    s->reported_tbhits = 0;
    s->node_cap = nodes;
    s->root_best_nodes = 0;
    s->nmp_min_ply = 0;
    s->root_depth = 0;
    s->seldepth = 0;
    s->have_order = false;
    s->top_count = 0;
    return s->run(false);
}

SearchResult search(Position pos, const SearchLimits& limits, bool print_info) {
    init_search_tables();

    // Sondagem Syzygy DTZ na raiz: se a posição já está na base de finais, retorna imediatamente o lance ótimo DTZ.
    const int root_tb_cap = std::min(syzygy::max_pieces(), Options.syzygy_probe_limit);
    if (!limits.infinite && root_tb_cap > 0 && pos.castling == 0 && popcount(pos.occupied) <= root_tb_cap) {
        const auto tb = syzygy::probe_root(pos, Options.syzygy_50_move_rule);
        if (tb.hit) {
            if (print_info) {
                std::ostringstream o;
                o << "info depth 1 seldepth 1 score cp " << tb.score
                  << " nodes 1 nps 1000 time 1 tbhits 1 pv " << move_to_uci(tb.best_move);
                sync_print(o.str());
            }
            return SearchResult{tb.best_move, tb.score, 1, 1};
        }
    }

    const int nthreads = std::clamp(Options.threads, 1, 8);
    // Pré-aloca heurísticas antes de lançar threads para evitar realocação concorrente.
    for (int t = 0; t < nthreads; ++t) (void)get_heuristics(t);

    if (nthreads == 1) {
        TT.new_search();
        auto s = std::make_unique<Searcher>();
        s->pos = std::move(pos);
        s->pos.refresh_accumulator();
        s->limits = limits;
        s->heur = &get_heuristics(0);
        s->thread_id = 0;
        return s->run(print_info);
    }

    std::atomic<bool> smp_stop{false};
    std::atomic<U64> smp_nodes{0};
    std::atomic<U64> smp_tbhits{0};
    pos.refresh_accumulator();
    TT.new_search();

    // Calcula a política neural da raiz uma única vez e partilha de forma imutável entre todas as threads.
    SharedRootPolicy shared_root;
    prepare_root_policy(pos, shared_root);

    // Thread principal (tid = 0) prepara a raiz e coordena os helpers.
    auto main_s = std::make_unique<Searcher>();
    main_s->pos = pos;
    main_s->limits = limits;
    main_s->heur = &get_heuristics(0);
    main_s->shared_root = &shared_root;
    main_s->thread_id = 0;
    main_s->is_helper = false;
    main_s->smp_stop = &smp_stop;
    main_s->smp_nodes = &smp_nodes;
    main_s->smp_tbhits = &smp_tbhits;

    std::vector<std::thread> helpers;
    helpers.reserve(size_t(nthreads - 1));
    for (int t = 1; t < nthreads; ++t) {
        helpers.emplace_back([pos, limits, t, &smp_stop, &smp_nodes, &smp_tbhits, &shared_root]() {
            auto hs = std::make_unique<Searcher>();
            hs->pos = pos;
            hs->limits = limits;
            hs->limits.infinite = false;
            hs->heur = &get_heuristics(t);
            hs->shared_root = &shared_root;
            hs->thread_id = t;
            hs->is_helper = true;
            hs->smp_stop = &smp_stop;
            hs->smp_nodes = &smp_nodes;
            hs->smp_tbhits = &smp_tbhits;
            hs->run(false);
        });
    }

    SearchResult res = main_s->run(print_info);
    smp_stop.store(true, std::memory_order_relaxed);
    for (auto& th : helpers)
        if (th.joinable()) th.join();
    res.nodes = smp_nodes.load(std::memory_order_relaxed);
    return res;
}

}  // namespace rizoma
