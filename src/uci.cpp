// Rizoma — motor de xadrez neural
// Copyright (C) 2026 Projeto Rizoma
// Licença: GPL-3.0-or-later (veja LICENSE)

#include "uci.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <mutex>
#include <random>
#include <unistd.h>
#include <sstream>
#include <thread>
#include <vector>

#include "datagen.h"
#include "eval.h"
#include "lbm_policy.h"
#include "movegen.h"
#include "nnue.h"
#include "policy.h"
#include "search.h"
#include "syzygy.h"
#include "tt.h"

namespace rizoma {

namespace {

std::mutex IoMutex;
std::thread Worker;
std::string ActiveEngineName = ENGINE_NAME;

#ifdef TUNE_PARAMS
struct TuneEntry {
    const char* name;
    int* ptr;
    int lo;
    int hi;
    bool rebuild_lmr;
};

const TuneEntry TuneTable[] = {
    {"TuneRfpDepth", &Params.rfp_depth, 3, 10, false},
    {"TuneRfpMargin", &Params.rfp_margin, 40, 150, false},
    {"TuneRazorDepth", &Params.razor_depth, 0, 5, false},
    {"TuneRazorBase", &Params.razor_base, 100, 500, false},
    {"TuneRazorMult", &Params.razor_mult, 60, 350, false},
    {"TuneNmpBase", &Params.nmp_base, 2, 5, false},
    {"TuneNmpDiv", &Params.nmp_div, 2, 8, false},
    {"TuneNmpEvalDiv", &Params.nmp_eval_div, 80, 400, false},
    {"TuneProbcutMargin", &Params.probcut_margin, 100, 350, false},
    {"TuneSingularDepth", &Params.singular_depth, 5, 12, false},
    {"TuneSingularMult", &Params.singular_mult, 10, 40, false},
    {"TuneDoubleExtMargin", &Params.double_ext_margin, 5, 80, false},
    {"TuneLmpDepth", &Params.lmp_depth, 2, 8, false},
    {"TuneLmpBase", &Params.lmp_base, 1, 10, false},
    {"TuneLmpMult", &Params.lmp_mult, 1, 8, false},
    {"TuneLmpQuad", &Params.lmp_quad, 0, 25, false},
    {"TuneFpDepth", &Params.fp_depth, 1, 8, false},
    {"TuneFpBase", &Params.fp_base, 0, 250, false},
    {"TuneFpMargin", &Params.fp_margin, 50, 220, false},
    {"TuneHistPruneDepth", &Params.hist_prune_depth, 2, 7, false},
    {"TuneHistPruneMult", &Params.hist_prune_mult, 800, 5000, false},
    {"TuneSeePruneDepth", &Params.see_prune_depth, 3, 9, false},
    {"TuneSeeQuiet", &Params.see_quiet, 20, 120, false},
    {"TuneSeeCap", &Params.see_cap, 40, 200, false},
    {"TuneLmrBase", &Params.lmr_base, 20, 150, true},
    {"TuneLmrDiv", &Params.lmr_div, 130, 360, true},
    {"TuneHistLmrDiv", &Params.hist_lmr_div, 4000, 22000, false},
    {"TuneCorrDiv", &Params.corr_div, 200, 900, false},
    {"TuneAspDelta", &Params.asp_delta, 8, 45, false},
    {"TuneHistBonusMax", &Params.hist_bonus_max, 200, 800, false},
};
#endif
Position& current_position() {
    static Position pos;
    return pos;
}

// Pasta do executável (para achar os pesos mesmo quando a interface usa outra pasta de trabalho).
std::string exe_dir() {
    char buf[4096];
    ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n <= 0) return ".";
    std::string p(buf, size_t(n));
    size_t slash = p.rfind('/');
    return slash == std::string::npos ? "." : p.substr(0, slash);
}

bool file_exists(const std::string& p) { return access(p.c_str(), R_OK) == 0; }

std::string resolve_net(const std::string& name) {
    if (name.empty() || name == "none" || name[0] == '/' || file_exists(name)) return name;
    const std::string base = exe_dir();
    for (const char* prefix : {"/", "/../", "/../../"}) {
        const std::string cand = base + prefix + name;
        if (file_exists(cand)) return cand;
    }
    return base + "/" + name;
}

void load_net(const std::string& name, bool verbose) {
    std::string err;
    const std::string path = resolve_net(name);
    if (nnue::load(path, err)) {
        if (verbose)
            sync_print("info string avaliacao: " +
                       std::string(nnue::enabled() ? "NNUE " + path + " (" + std::to_string(nnue::Net->hidden) +
                                                         " neuronios)"
                                                   : "classica"));
    } else {
        sync_print("info string ERRO ao carregar a rede: " + err + " (usando a avaliacao classica)");
        nnue::load("none", err);
    }
    current_position().refresh_accumulator();
}

void load_policy(const std::string& path) {
    std::string error;
    if (!policy::load(path, error)) sync_print("info string " + error);
}

void load_lbm_policy(const std::string& path) {
    std::string error;
    if (!lbm_policy::load(path, error)) sync_print("info string " + error);
}

// Joga lances aleatórios e confere o acumulador incremental contra o recalculado do zero,
// e a saída vetorial (AVX2) contra a escalar. As posições iniciais têm muitos roques,
// promoções (inclusive com captura) e capturas en passant, os casos delicados da atualização.
void nnue_check(int plies) {
    if (!nnue::enabled()) {
        sync_print("info string nenhuma rede carregada");
        return;
    }
    static const char* fens[] = {
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "n1n5/PPPk4/8/8/8/8/4Kppp/5N1N b - - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "8/8/1k6/2b5/2pP4/8/5K2/8 b - d3 0 1",
        "rnbqkbnr/pp1ppppp/8/2pP4/8/8/PPP1PPPP/RNBQKBNR w KQkq c6 0 3",
    };
    std::mt19937 rng(42);
    long long checks = 0, errors = 0, eval_errors = 0;
    auto verify = [&](const Position& p) {
        nnue::Accumulator fresh;
        nnue::refresh(fresh, p.board, p.king_sq(WHITE), p.king_sq(BLACK));
        ++checks;
        errors += !nnue::same(fresh, p.accumulator());
        const auto ev = nnue::evaluate(p.accumulator(), p);
        const auto es = nnue::evaluate_scalar(p.accumulator(), p);
        const int ef = nnue::evaluate_fast(p.accumulator(), p);
        const int efs = nnue::evaluate_fast_scalar(p.accumulator(), p);
        eval_errors += (ev.cp != es.cp) || (ev.unc != es.unc) || (ef != efs);
    };
    // Todos os lances e todas as respostas a partir de cada posição (cobre en passant e roques).
    for (const char* f : fens) {
        Position p;
        p.set_fen(f);
        MoveList first;
        generate_legal(p, first);
        for (Move m : first) {
            p.make(m);
            verify(p);
            MoveList second;
            generate_legal(p, second);
            for (Move r : second) {
                p.make(r);
                verify(p);
                p.unmake(r);
                verify(p);
            }
            p.unmake(m);
            verify(p);
        }
    }
    for (int game = 0; game < 60; ++game) {
        Position p;
        p.set_fen(fens[game % 6]);
        std::vector<Move> played;
        for (int ply = 0; ply < plies; ++ply) {
            MoveList list;
            generate_legal(p, list);
            if (list.size == 0) break;
            Move m = list.moves[rng() % list.size];
            p.make(m);
            played.push_back(m);
            verify(p);
        }
        while (!played.empty()) {  // desfaz tudo e confere de novo
            p.unmake(played.back());
            played.pop_back();
            verify(p);
        }
    }
    sync_print("nnuecheck: " + std::to_string(checks) + " verificacoes, " + std::to_string(errors) +
               " erros de acumulador, " + std::to_string(eval_errors) + " erros entre AVX2 e escalar");
}

void stop_and_join() {
    StopSearch = true;
    if (Worker.joinable()) Worker.join();
}

Move parse_move(Position& pos, const std::string& str) {
    MoveList list;
    generate_legal(pos, list);
    for (Move m : list)
        if (move_to_uci(m) == str) return m;
    return NO_MOVE;
}

void cmd_position(std::istringstream& in) {
    std::string token, fen;
    in >> token;
    if (token == "startpos") {
        fen = Position::StartFEN;
        in >> token;  // "moves", se houver
    } else if (token == "fen") {
        while (in >> token && token != "moves") fen += token + ' ';
    } else {
        return;
    }
    Position p;
    if (!p.set_fen(fen)) {
        sync_print("info string FEN invalida: " + fen);
        return;
    }
    while (in >> token) {
        Move m = parse_move(p, token);
        if (m == NO_MOVE) {
            sync_print("info string lance invalido: " + token);
            return;
        }
        p.make(m);
    }
    current_position() = p;
}

void cmd_perft(Position pos, int depth) {
    auto t0 = std::chrono::steady_clock::now();
    MoveList list;
    generate_legal(pos, list);
    U64 total = 0;
    for (Move m : list) {
        pos.make(m);
        U64 n = depth <= 1 ? 1 : perft(pos, depth - 1);
        pos.unmake(m);
        total += n;
        sync_print(move_to_uci(m) + ": " + std::to_string(n));
    }
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    sync_print("\nNodes searched: " + std::to_string(total));
    sync_print("info string tempo " + std::to_string(ms) + " ms");
}

void cmd_go(std::istringstream& in) {
    SearchLimits lim;
    lim.start_time = std::chrono::steady_clock::now();
    lim.has_start_time = true;
    std::string token;
    while (in >> token) {
        if (token == "wtime") in >> lim.time[WHITE];
        else if (token == "btime") in >> lim.time[BLACK];
        else if (token == "winc") in >> lim.inc[WHITE];
        else if (token == "binc") in >> lim.inc[BLACK];
        else if (token == "movestogo") in >> lim.movestogo;
        else if (token == "movetime") in >> lim.movetime;
        else if (token == "depth") in >> lim.depth;
        else if (token == "nodes") in >> lim.nodes;
        else if (token == "infinite") lim.infinite = true;
        else if (token == "perft") {
            int d = 1;
            in >> d;
            cmd_perft(current_position(), d);
            return;
        }
    }
    if (lim.depth < 1) lim.depth = 1;
    if (lim.depth > MAX_PLY - 1) lim.depth = MAX_PLY - 1;

    stop_and_join();
    StopSearch = false;
    Position copy = current_position();
    Worker = std::thread([copy, lim]() {
        SearchResult r = search(copy, lim, true);
        sync_print("bestmove " + move_to_uci(r.best));
    });
}

void cmd_bench(int depth) {
    static const char* fens[] = {
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        "6k1/5pp1/7p/8/8/7P/5PP1/3R2K1 w - - 0 1",
        "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4",
    };
    SearchLimits lim;
    lim.depth = depth;
    U64 total = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (const char* f : fens) {
        Position p;
        p.set_fen(f);
        TT.clear();
        clear_search_heuristics();
        StopSearch = false;
        SearchResult r = search(p, lim, false);
        total += r.nodes;
        sync_print(std::string(f) + " | bestmove " + move_to_uci(r.best) + " score " + std::to_string(r.score) +
                   " nodes " + std::to_string(r.nodes));
    }
    auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    sync_print("Nodes: " + std::to_string(total));
    sync_print("Time (ms): " + std::to_string(ms));
    sync_print("NPS: " + std::to_string(ms > 0 ? total * 1000 / ms : total));
}

bool handle(const std::string& line) {
    std::istringstream in(line);
    std::string cmd;
    in >> cmd;
    if (cmd == "uci") {
        sync_print("id name " + ActiveEngineName);
        sync_print(std::string("id author ") + ENGINE_AUTHOR);
        sync_print("option name Hash type spin default 64 min 1 max 4096");
        sync_print("option name Threads type spin default 1 min 1 max 8");
        sync_print("option name SyzygyPath type string default <empty>");
        sync_print("option name SyzygyProbeDepth type spin default " + std::to_string(Options.syzygy_probe_depth) +
                   " min 1 max 100");
        sync_print("option name SyzygyProbeLimit type spin default " + std::to_string(Options.syzygy_probe_limit) +
                   " min 0 max 7");
        sync_print(std::string("option name Syzygy50MoveRule type check default ") +
                   (Options.syzygy_50_move_rule ? "true" : "false"));
        sync_print("option name EvalFile type string default models/value.nnue");
        sync_print("option name PolicyFile type string default models/policy.txt");
        sync_print("option name NeuralPolicy type check default true");
        sync_print("option name LbmPolicyFile type string default none");
        sync_print("option name LbmWeight type spin default " + std::to_string(Options.lbm_weight) + " min 0 max 100");
        sync_print(std::string("option name SmartTime type check default ") + (Options.smart_time ? "true" : "false"));
        sync_print(std::string("option name NeuralReanalyze type check default ") + (Options.reanalyze ? "true" : "false"));
        sync_print(std::string("option name UncertaintySearch type check default ") +
                   (Options.uncertainty_search ? "true" : "false"));
        sync_print(std::string("option name OnlineAdapt type check default ") +
                   (Options.online_adapt ? "true" : "false"));
        sync_print(std::string("option name TreePolicy type check default ") +
                   (Options.tree_policy ? "true" : "false"));
        sync_print(std::string("option name StrategicCrown type check default ") +
                   (Options.strategic_crown ? "true" : "false"));
        sync_print(std::string("option name FastEval type check default ") +
                   (Options.fast_eval ? "true" : "false"));
        sync_print(std::string("option name SearchV4 type check default ") +
                   (Options.search_v4 ? "true" : "false"));
        sync_print(std::string("option name SearchV5 type check default ") +
                   (Options.search_v5 ? "true" : "false"));
        sync_print(std::string("option name SearchV6 type check default ") +
                   (Options.search_v6 ? "true" : "false"));
        sync_print(std::string("option name RootTrace type check default ") + (Options.root_trace ? "true" : "false"));
        sync_print(std::string("option name SEE type check default ") + (Options.see ? "true" : "false"));
        sync_print(std::string("option name IIR type check default ") + (Options.iir ? "true" : "false"));
        sync_print(std::string("option name Improving type check default ") + (Options.improving ? "true" : "false"));
        sync_print(std::string("option name HistoryLMR type check default ") + (Options.hist_lmr ? "true" : "false"));
        sync_print(std::string("option name CounterMove type check default ") + (Options.countermove ? "true" : "false"));
        sync_print(std::string("option name QSearchTT type check default ") + (Options.qs_tt ? "true" : "false"));
        sync_print(std::string("option name Singular type check default ") + (Options.singular ? "true" : "false"));
        sync_print(std::string("option name ContHistory type check default ") + (Options.cont_hist ? "true" : "false"));
        sync_print(std::string("option name NullMoveEval type check default ") + (Options.null_eval ? "true" : "false"));
        sync_print(std::string("option name TTEval type check default ") + (Options.tt_eval ? "true" : "false"));
#ifdef TUNE_PARAMS
        for (const auto& te : TuneTable) {
            sync_print(std::string("option name ") + te.name + " type spin default " + std::to_string(*te.ptr) +
                       " min " + std::to_string(te.lo) + " max " + std::to_string(te.hi));
        }
#endif
        sync_print("uciok");
    } else if (cmd == "isready") {
        sync_print("readyok");
    } else if (cmd == "ucinewgame") {
        stop_and_join();
        TT.clear();
        clear_search_heuristics();
        current_position().set_fen(Position::StartFEN);
    } else if (cmd == "setoption") {
        std::string token, name, value;
        in >> token;  // "name"
        while (in >> token && token != "value") name += (name.empty() ? "" : " ") + token;
        std::getline(in, value);
        value.erase(0, value.find_first_not_of(' '));
        value.erase(value.find_last_not_of(" \r\n") + 1);
        if (name == "Hash" && !value.empty()) {
            stop_and_join();
            TT.resize(std::stoul(value));
        } else if (name == "Threads" && !value.empty()) {
            stop_and_join();
            Options.threads = std::clamp(std::stoi(value), 1, 8);
        } else if (name == "SyzygyPath") {
            stop_and_join();
            const int n = syzygy::init(value);
            TT.clear();
            if (n > 0)
                sync_print("info string Syzygy: " + std::to_string(n) + " pecas carregadas de " + syzygy::loaded_path());
            else
                sync_print("info string Syzygy: desativado");
        } else if (name == "SyzygyProbeDepth" && !value.empty()) {
            stop_and_join();
            Options.syzygy_probe_depth = std::clamp(std::stoi(value), 1, 100);
        } else if (name == "SyzygyProbeLimit" && !value.empty()) {
            stop_and_join();
            Options.syzygy_probe_limit = std::clamp(std::stoi(value), 0, 7);
        } else if (name == "Syzygy50MoveRule") {
            stop_and_join();
            Options.syzygy_50_move_rule = value == "true";
        } else if (name == "EvalFile") {
            stop_and_join();
            load_net(value, true);
            TT.clear();
            clear_search_heuristics();
        } else if (name == "PolicyFile" || name == "NeuralPolicy") {
            stop_and_join();
            if (name == "PolicyFile") load_policy(resolve_net(value));
            else Options.policy = value == "true";
            TT.clear();
            clear_search_heuristics();
        } else if (name == "LbmPolicyFile") {
            stop_and_join();
            load_lbm_policy(resolve_net(value));
            TT.clear();
            clear_search_heuristics();
        } else if (name == "LbmWeight" && !value.empty()) {
            stop_and_join();
            Options.lbm_weight = std::clamp(std::stoi(value), 0, 100);
        } else if (name == "RootTrace") {
            stop_and_join();
            Options.root_trace = value == "true";
        } else if (name == "SmartTime") {
            stop_and_join();
            Options.smart_time = value == "true";
        } else if (name == "NeuralReanalyze") {
            stop_and_join();
            Options.reanalyze = value == "true";
        } else if (name == "UncertaintySearch") {
            stop_and_join();
            Options.uncertainty_search = value == "true";
        } else if (name == "OnlineAdapt") {
            stop_and_join();
            Options.online_adapt = value == "true";
        } else if (name == "TreePolicy") {
            stop_and_join();
            Options.tree_policy = value == "true";
        } else if (name == "StrategicCrown") {
            stop_and_join();
            Options.strategic_crown = value == "true";
        } else if (name == "FastEval") {
            stop_and_join();
            Options.fast_eval = value == "true";
        } else if (name == "SearchV4") {
            stop_and_join();
            Options.search_v4 = value == "true";
        } else if (name == "SearchV5") {
            stop_and_join();
            Options.search_v5 = value == "true";
        } else if (name == "SearchV6") {
            stop_and_join();
            Options.search_v6 = value == "true";
        } else if (name == "SEE") {
            stop_and_join();
            Options.see = value == "true";
        } else if (name == "IIR") {
            stop_and_join();
            Options.iir = value == "true";
        } else if (name == "Improving") {
            stop_and_join();
            Options.improving = value == "true";
        } else if (name == "HistoryLMR") {
            stop_and_join();
            Options.hist_lmr = value == "true";
        } else if (name == "CounterMove") {
            stop_and_join();
            Options.countermove = value == "true";
        } else if (name == "QSearchTT") {
            stop_and_join();
            Options.qs_tt = value == "true";
        } else if (name == "Singular") {
            stop_and_join();
            Options.singular = value == "true";
        } else if (name == "ContHistory") {
            stop_and_join();
            Options.cont_hist = value == "true";
        } else if (name == "NullMoveEval") {
            stop_and_join();
            Options.null_eval = value == "true";
        } else if (name == "TTEval") {
            stop_and_join();
            Options.tt_eval = value == "true";
        }
#ifdef TUNE_PARAMS
        else if (!value.empty()) {
            for (const auto& te : TuneTable) {
                if (name == te.name) {
                    stop_and_join();
                    *te.ptr = std::clamp(std::stoi(value), te.lo, te.hi);
                    if (te.rebuild_lmr) rebuild_reductions();
                    break;
                }
            }
        }
#endif
    } else if (cmd == "position") {
        stop_and_join();
        cmd_position(in);
    } else if (cmd == "go") {
        cmd_go(in);
    } else if (cmd == "stop") {
        stop_and_join();
    } else if (cmd == "quit") {
        stop_and_join();
        return false;
    } else if (cmd == "d") {
        sync_print(current_position().pretty());
    } else if (cmd == "eval") {
        Position p = current_position();
        p.refresh_accumulator();
        sync_print("Avaliacao classica (lado que joga): " + std::to_string(classical_evaluate(p)) + " cp");
        if (nnue::enabled()) {
            const auto ev = evaluate_full(p);
            std::string extra;
            if (nnue::is_v4()) {
                extra = "  (CNX4 Deep VNNI)";
            } else if (nnue::is_v3()) {
                extra = "  (fast " + std::to_string(evaluate(p)) + " cp, incerteza " + std::to_string(ev.unc) +
                        " cp, CNX3)";
            } else if (nnue::is_v2()) {
                extra = "  (incerteza " + std::to_string(ev.unc) + " cp, CNX2)";
            }
            sync_print("Avaliacao NNUE     (lado que joga): " + std::to_string(ev.cp) + " cp" + extra + "  [" +
                       nnue::loaded_path() + "]");
        }
    } else if (cmd == "see") {  // see <lance> <limiar>: 1 se a troca rende pelo menos o limiar
        std::string mv;
        int th = 0;
        in >> mv >> th;
        const Move m = parse_move(current_position(), mv);
        sync_print(m == NO_MOVE ? "lance invalido" : std::to_string(int(current_position().see_ge(m, th))));
    } else if (cmd == "policy") {
        stop_and_join();
        if (policy::hybrid_available(Options.lbm_weight)) {
            const int cp = (policy::available() && Options.lbm_weight < 100) ? evaluate(current_position()) : 0;
            MoveList list;
            generate_legal(current_position(), list);
            std::vector<float> scores;
            policy::score_hybrid(current_position(), list, cp, Options.lbm_weight, scores);
            for (int i = 0; i < list.size; ++i) {
                sync_print("policy " + move_to_uci(list.moves[i]) + " " + std::to_string(scores[i]));
            }
        } else if (nnue::has_internal_policy()) {
            Position& p = current_position();
            p.refresh_accumulator();
            nnue::PolicyContext pctx;
            nnue::compute_policy_context(p.accumulator(), p, pctx);
            MoveList list;
            generate_legal(p, list);
            for (Move m : list) {
                const float score = nnue::score_policy_move(pctx, m);
                sync_print("policy " + move_to_uci(m) + " " + std::to_string(score));
            }
        } else sync_print("info string politica indisponivel");
    } else if (cmd == "nnuecheck") {
        int n = 60;
        in >> n;
        nnue_check(n);
    } else if (cmd == "perft") {
        int d = 1;
        in >> d;
        cmd_perft(current_position(), d);
    } else if (cmd == "bench") {
        int d = 9;
        in >> d;
        cmd_bench(d);
    } else if (!cmd.empty()) {
        sync_print("info string comando desconhecido: " + cmd);
    }
    return true;
}

}  // namespace

void sync_print(const std::string& line) {
    std::lock_guard<std::mutex> lock(IoMutex);
    std::cout << line << std::endl;  // endl força o envio imediato
}

void uci_loop(int argc, char** argv) {
    TT.resize(64);
    if (argc >= 2 && std::string(argv[1]) == "extract_legal") std::exit(policy::extract_legal());
    bool preset_cnx3 = false;
    bool preset_cnx4 = false;
    bool preset_cnx5 = false;
    bool preset_cnx6 = false;
    std::string cli_eval;
    std::string cli_syzygy;
    int arg_start = 1;
    while (arg_start < argc) {
        const std::string a = argv[arg_start];
        if (a == "--cnx3") {
            preset_cnx3 = true;
            ++arg_start;
        } else if (a == "--cnx4") {
            preset_cnx4 = true;
            ++arg_start;
        } else if (a == "--cnx5") {
            preset_cnx5 = true;
            ++arg_start;
        } else if (a == "--cnx6") {
            preset_cnx6 = true;
            ++arg_start;
        } else if (a == "--eval" && arg_start + 1 < argc) {
            cli_eval = argv[arg_start + 1];
            arg_start += 2;
        } else if (a == "--syzygy" && arg_start + 1 < argc) {
            cli_syzygy = argv[arg_start + 1];
            arg_start += 2;
        } else {
            break;
        }
    }
    if (preset_cnx3 || preset_cnx4 || preset_cnx5 || preset_cnx6) {
        ActiveEngineName = preset_cnx6 ? "Conexo 6.0"
                                       : (preset_cnx5 ? "Conexo 5.0" : (preset_cnx4 ? "Conexo 4.0" : "Conexo 3.0"));
        auto find_model = [](const std::string& rel) -> std::string {
            const std::string p = resolve_net(rel);
            return file_exists(p) ? p : std::string();
        };
        const std::string m6 = find_model("models/conexo6.nnue");
        const std::string m5 = find_model("models/conexo5.nnue");
        const std::string m4 = find_model("models/conexo4.nnue");
        const std::string m3 = find_model("models/conexo3.nnue");
        const std::string net_path = !cli_eval.empty() ? cli_eval
            : (preset_cnx6 && !m6.empty() ? m6
               : ((preset_cnx5 || preset_cnx6) && !m5.empty() ? m5
                  : ((preset_cnx4 || preset_cnx5 || preset_cnx6) && !m4.empty() ? m4
                     : (!m3.empty() ? m3 : resolve_net("models/value.nnue")))));
        load_net(net_path, false);
        if (arg_start < argc && std::string(argv[arg_start]) == "extract_v2") std::exit(policy::extract_v2());
        const std::string pol_v2 = find_model("models/policy_v2.txt");
        const std::string mpv_pol = find_model("experiments/policy_multipv.txt");
        if (!pol_v2.empty()) load_policy(pol_v2);
        else if (!mpv_pol.empty()) load_policy(mpv_pol);
        else load_policy(resolve_net("models/policy.txt"));
        const std::string lbm_pol = find_model("models/lbm_policy.bin");
        if (!lbm_pol.empty()) load_lbm_policy(lbm_pol);
        Options.fast_eval = true;
        Options.smart_time = true;
        Options.online_adapt = true;
        Options.search_v4 = true;
        Options.search_v5 = (preset_cnx4 || preset_cnx5 || preset_cnx6);
        Options.search_v6 = (preset_cnx5 || preset_cnx6);
    } else {
        load_net(!cli_eval.empty() ? cli_eval : (exe_dir() + "/models/value.nnue"), false);
        if (arg_start < argc && std::string(argv[arg_start]) == "extract") std::exit(policy::extract());
        if (arg_start < argc && std::string(argv[arg_start]) == "extract_moves") std::exit(policy::extract_moves());
        if (arg_start < argc && std::string(argv[arg_start]) == "extract_v2") std::exit(policy::extract_v2());
        load_policy(exe_dir() + "/models/policy.txt");
    }
    current_position().set_fen(Position::StartFEN);
    if (!cli_syzygy.empty()) syzygy::init(cli_syzygy);

    if (arg_start < argc && std::string(argv[arg_start]) == "datagen") {
        std::exit(datagen::run_cli(argc - arg_start - 1, argv + arg_start + 1));
    }

    if (argc > arg_start) {  // modo de linha de comando: ./conexo bench 9  |  ./conexo perft 5
        std::string line;
        for (int i = arg_start; i < argc; ++i) line += std::string(argv[i]) + (i + 1 < argc ? " " : "");
        handle(line);
        stop_and_join();
        syzygy::shutdown();
        return;
    }

    std::string line;
    while (std::getline(std::cin, line)) {
        if (!handle(line)) {
            syzygy::shutdown();
            return;
        }
    }
    stop_and_join();
    syzygy::shutdown();
}

}  // namespace rizoma
