// Conexo 5.0 • SPDX-License-Identifier: GPL-3.0-or-later
// Gerador multi-thread de dados de autojogo (self-play) com filtro tático e rótulo de resultado WDL.
// Escreve registros de 32 bytes 100% compatíveis com build/libcnx2_fe.so (cnx6_decode_wdl_batch).

#include "datagen.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "movegen.h"
#include "nnue.h"
#include "position.h"
#include "search.h"

namespace rizoma::datagen {

namespace {

#pragma pack(push, 1)
struct PackedRecord {
    std::uint64_t occ;
    std::uint8_t pieces[16];
    std::int16_t score;     // centipeões do ponto de vista de quem joga (STM)
    std::uint8_t stm;       // 0 = brancas, 1 = pretas
    std::uint8_t result;    // 0 = derrota STM, 1 = empate, 2 = vitória STM (255 = desconhecido)
    std::uint8_t depth;
    std::uint16_t move;
    std::uint8_t reserved;
};
#pragma pack(pop)
static_assert(sizeof(PackedRecord) == 32, "PackedRecord deve ter exatamente 32 bytes");

std::atomic<bool> InterruptFlag{false};

void handle_signal(int) {
    InterruptFlag.store(true, std::memory_order_relaxed);
    StopSearch.store(true, std::memory_order_relaxed);
}

PackedRecord pack_position(const Position& pos, int score_cp, Move best, int depth) {
    PackedRecord r{};
    r.occ = pos.occupied;
    U64 o = pos.occupied;
    int slot = 0;
    while (o && slot < 32) {
        const int sq = pop_lsb(o);
        const std::uint8_t code = std::uint8_t(pos.board[sq]);
        if (slot & 1) r.pieces[slot >> 1] |= std::uint8_t(code << 4);
        else r.pieces[slot >> 1] |= std::uint8_t(code & 15);
        ++slot;
    }
    r.score = std::int16_t(std::clamp(score_cp, -30000, 30000));
    r.stm = std::uint8_t(pos.stm);
    r.result = 255;
    r.depth = std::uint8_t(std::clamp(depth, 0, 255));
    r.move = std::uint16_t(best);
    r.reserved = 0;
    return r;
}

// Carrega até `max_fens` FENs de um livro EPD/FEN (ex.: UHO_Lichess_4852_v1.epd) com amostragem uniforme.
std::vector<std::string> load_book_fens(const std::string& path, size_t max_fens, std::uint64_t seed) {
    std::vector<std::string> fens;
    if (path.empty()) return fens;
    std::ifstream in(path);
    if (!in) return fens;
    std::mt19937_64 rng(seed ^ 0x9E3779B97F4A7C15ULL);
    std::string line;
    size_t seen = 0;
    fens.reserve(std::min<size_t>(max_fens, 200000));
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        // EPD tem 4 campos (board stm castling ep) seguidos opcionalmente de operações; converte para FEN completa.
        int spaces = 0;
        size_t end = 0;
        for (; end < line.size(); ++end) {
            if (line[end] == ';' || line[end] == '\r') break;
            if (line[end] == ' ') {
                ++spaces;
                if (spaces == 4) break;
            }
        }
        if (spaces < 3) continue;
        std::string fen = line.substr(0, end) + " 0 1";
        ++seen;
        if (fens.size() < max_fens) {
            fens.push_back(std::move(fen));
        } else {
            const size_t j = size_t(rng() % seen);
            if (j < max_fens) fens[j] = std::move(fen);
        }
    }
    return fens;
}

}  // namespace

int run_cli(int argc, char** argv) {
    std::string out_path = "experiments/selfplay_cnx5.bin";
    std::string book_path = "tools/books/UHO_Lichess_4852_v1.epd";
    std::uint64_t target_positions = 1000000;
    int max_minutes = 0;
    int threads = 3;
    std::uint64_t nodes_per_move = 5000;
    size_t hash_mb = 8;
    std::uint64_t seed = std::uint64_t(std::chrono::steady_clock::now().time_since_epoch().count());
    double book_prob = 0.50;

    for (int i = 0; i < argc; ++i) {
        const std::string a = argv[i];
        auto need = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Falta valor para " << flag << "\n";
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--out") out_path = need("--out");
        else if (a == "--book") book_path = need("--book");
        else if (a == "--no-book") book_path.clear();
        else if (a == "--positions") target_positions = std::stoull(need("--positions"));
        else if (a == "--minutes") max_minutes = std::stoi(need("--minutes"));
        else if (a == "--threads") threads = std::clamp(std::stoi(need("--threads")), 1, 8);
        else if (a == "--nodes") nodes_per_move = std::max<std::uint64_t>(500, std::stoull(need("--nodes")));
        else if (a == "--hash") hash_mb = std::clamp<size_t>(std::stoul(need("--hash")), 1, 256);
        else if (a == "--seed") seed = std::stoull(need("--seed"));
        else if (a == "--book-prob") book_prob = std::clamp(std::stod(need("--book-prob")), 0.0, 1.0);
        else if (a == "--help" || a == "-h") {
            std::cout << "Uso: ./conexo --cnx5 datagen [opcoes]\n"
                      << "  --out PATH         Arquivo .bin de saida (append, padrao: experiments/selfplay_cnx5.bin)\n"
                      << "  --positions N      Total de posicoes a gerar (0 = ilimitado, padrao: 1000000)\n"
                      << "  --minutes M        Limite de tempo em minutos (0 = sem limite, padrao: 0)\n"
                      << "  --threads T        Threads paralelas independentes (1..8, padrao: 3)\n"
                      << "  --nodes N          Nos por lance (padrao: 5000)\n"
                      << "  --hash MB          Hash por thread em MiB (padrao: 8)\n"
                      << "  --book EPD         Livro EPD de aberturas (padrao: tools/books/UHO_Lichess_4852_v1.epd)\n"
                      << "  --no-book          Usa apenas 8-9 meios-lances aleatorios a partir da posicao inicial\n"
                      << "  --book-prob P      Fracao de partidas iniciadas do livro (padrao: 0.50)\n"
                      << "  --seed S           Semente PRNG\n";
            return 0;
        }
    }

    if (!nnue::enabled()) {
        std::cerr << "ERRO: nenhuma rede NNUE carregada (use ./conexo --cnx5 datagen ...)\n";
        return 1;
    }

    // Carrega amostra do livro EPD (se existir) para diversificação de aberturas.
    std::vector<std::string> book = load_book_fens(book_path, 100000, seed);
    if (book.empty()) book_prob = 0.0;

    std::ofstream fout(out_path, std::ios::binary | std::ios::app);
    if (!fout) {
        std::cerr << "ERRO: nao foi possivel abrir para escrita: " << out_path << "\n";
        return 1;
    }

    InterruptFlag.store(false);
    StopSearch.store(false);
    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

    std::cout << "================================================================\n"
              << "Conexo Datagen (32B WDL Self-Play)\n"
              << "  Rede     : " << nnue::loaded_path() << " (H1=" << nnue::Net->hidden << ")\n"
              << "  Saida    : " << out_path << " (append)\n"
              << "  Threads  : " << threads << " | Hash/T=" << hash_mb << " MiB | Nos/lance=" << nodes_per_move << "\n"
              << "  Meta     : " << (target_positions ? std::to_string(target_positions) + " pos" : "ilimitada")
              << (max_minutes > 0 ? (" | Limite=" + std::to_string(max_minutes) + " min") : "") << "\n"
              << "  Livro    : " << (book.empty() ? "nenhum (8-9 plies aleatorios)" : (book_path + " (" + std::to_string(book.size()) + " FENs, p=" + std::to_string(int(book_prob * 100)) + "%)"))
              << "\n================================================================" << std::endl;

    std::mutex io_mtx;
    std::atomic<std::uint64_t> total_pos{0};
    std::atomic<std::uint64_t> total_games{0};
    std::atomic<std::uint64_t> total_w{0}, total_d{0}, total_l{0};
    std::atomic<std::uint64_t> total_eg_pos{0};
    std::atomic<std::uint64_t> total_depth_sum{0};

    const auto t_start = std::chrono::steady_clock::now();
    const auto deadline = max_minutes > 0
                              ? t_start + std::chrono::minutes(max_minutes)
                              : std::chrono::steady_clock::time_point::max();

    auto should_stop = [&]() -> bool {
        if (InterruptFlag.load(std::memory_order_relaxed)) return true;
        if (target_positions > 0 && total_pos.load(std::memory_order_relaxed) >= target_positions) return true;
        if (max_minutes > 0 && std::chrono::steady_clock::now() >= deadline) return true;
        return false;
    };

    auto worker_fn = [&](int tid) {
        IsolatedSearcher engine(hash_mb);
        std::mt19937_64 rng(seed ^ (std::uint64_t(tid + 1) * 0xBF58476D1CE4E5B9ULL));
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        std::vector<PackedRecord> game_buf;
        game_buf.reserve(256);

        while (!should_stop()) {
            Position pos;
            bool ok_start = true;
            if (!book.empty() && u01(rng) < book_prob) {
                const std::string& fen = book[size_t(rng() % book.size())];
                if (!pos.set_fen(fen)) pos.set_fen(Position::StartFEN);
                // 2 meios-lances aleatórios sobre a abertura UHO para máxima variedade
                for (int r = 0; r < 2; ++r) {
                    MoveList leg;
                    generate_legal(pos, leg);
                    if (leg.size == 0) {
                        ok_start = false;
                        break;
                    }
                    pos.make(leg.moves[rng() % size_t(leg.size)]);
                }
            } else {
                pos.set_fen(Position::StartFEN);
                const int rplies = 8 + int(rng() & 1);  // 8 ou 9 meios-lances aleatórios
                for (int r = 0; r < rplies; ++r) {
                    MoveList leg;
                    generate_legal(pos, leg);
                    if (leg.size == 0) {
                        ok_start = false;
                        break;
                    }
                    pos.make(leg.moves[rng() % size_t(leg.size)]);
                }
            }
            if (!ok_start || pos.insufficient_material() || pos.is_repetition()) continue;

            engine.new_game();
            // Filtro de abertura extrema (evita iniciar partida já ganha/perdida por >900 cp)
            {
                const SearchResult probe = engine.search_nodes(pos, 2000, 16, false);
                if (InterruptFlag.load(std::memory_order_relaxed)) break;
                if (probe.best == NO_MOVE || std::abs(probe.score) > 900) continue;
            }

            game_buf.clear();
            int win_streak_w = 0, win_streak_b = 0, draw_streak = 0;
            int white_res = 1;  // 0 = pretas venceram, 1 = empate, 2 = brancas venceram
            int ply = 0;
            bool aborted = false;

            while (ply < 400) {
                if (InterruptFlag.load(std::memory_order_relaxed)) {
                    aborted = true;
                    break;
                }
                if (pos.halfmove >= 100 || pos.insufficient_material() || pos.is_repetition()) {
                    white_res = 1;
                    break;
                }
                MoveList leg;
                generate_legal(pos, leg);
                if (leg.size == 0) {
                    if (pos.in_check()) white_res = (pos.stm == WHITE) ? 0 : 2;
                    else white_res = 1;
                    break;
                }

                const SearchResult res = engine.search_nodes(pos, nodes_per_move, 24, false);
                if (InterruptFlag.load(std::memory_order_relaxed)) {
                    aborted = true;
                    break;
                }
                Move mv = res.best;
                if (mv == NO_MOVE) mv = leg.moves[0];

                const int sc_stm = res.score;
                const int sc_w = (pos.stm == WHITE) ? sc_stm : -sc_stm;

                // Filtro de qualidade (Relatório 2 §4.2): pula xeque, melhor lance tático (captura/promoção) e |score| > 3000
                const bool in_chk = pos.in_check();
                const bool is_tactical = pos.is_capture(mv) || move_type(mv) == PROMOTION;
                if (ply >= 2 && !in_chk && !is_tactical && std::abs(sc_stm) <= 3000 && res.depth >= 4) {
                    game_buf.push_back(pack_position(pos, sc_stm, mv, res.depth));
                }

                // Adjudicação de vitória (|score| >= 2500 por 4 plies seguidos)
                if (sc_w >= 2500) {
                    ++win_streak_w;
                    win_streak_b = 0;
                } else if (sc_w <= -2500) {
                    ++win_streak_b;
                    win_streak_w = 0;
                } else {
                    win_streak_w = win_streak_b = 0;
                }
                if (win_streak_w >= 4) {
                    white_res = 2;
                    break;
                }
                if (win_streak_b >= 4) {
                    white_res = 0;
                    break;
                }

                // Adjudicação de empate (ply >= 80 e |score| <= 12 por 10 plies seguidos)
                if (ply >= 80 && std::abs(sc_stm) <= 12) ++draw_streak;
                else draw_streak = 0;
                if (draw_streak >= 10) {
                    white_res = 1;
                    break;
                }

                pos.make(mv);
                ++ply;
            }

            if (aborted || game_buf.empty()) continue;

            std::uint64_t eg_cnt = 0, d_sum = 0;
            for (auto& r : game_buf) {
                r.result = std::uint8_t(r.stm == WHITE ? white_res : (2 - white_res));
                if (popcount(r.occ) <= 12) ++eg_cnt;
                d_sum += r.depth;
            }

            {
                std::lock_guard<std::mutex> lock(io_mtx);
                fout.write(reinterpret_cast<const char*>(game_buf.data()),
                           std::streamsize(game_buf.size() * sizeof(PackedRecord)));
                fout.flush();
            }

            total_pos.fetch_add(game_buf.size(), std::memory_order_relaxed);
            total_games.fetch_add(1, std::memory_order_relaxed);
            total_eg_pos.fetch_add(eg_cnt, std::memory_order_relaxed);
            total_depth_sum.fetch_add(d_sum, std::memory_order_relaxed);
            if (white_res == 2) total_w.fetch_add(1, std::memory_order_relaxed);
            else if (white_res == 1) total_d.fetch_add(1, std::memory_order_relaxed);
            else total_l.fetch_add(1, std::memory_order_relaxed);
        }
    };

    std::vector<std::thread> pool;
    pool.reserve(size_t(threads));
    for (int t = 0; t < threads; ++t) pool.emplace_back(worker_fn, t);

    // Monitor de progresso a cada 5 segundos
    while (!should_stop()) {
        std::this_thread::sleep_for(std::chrono::seconds(5));
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        const auto pos_n = total_pos.load(std::memory_order_relaxed);
        const auto gms = total_games.load(std::memory_order_relaxed);
        if (gms == 0) continue;
        const double rate = pos_n / std::max(1e-3, sec);
        const double w_pct = 100.0 * total_w.load(std::memory_order_relaxed) / gms;
        const double d_pct = 100.0 * total_d.load(std::memory_order_relaxed) / gms;
        const double l_pct = 100.0 * total_l.load(std::memory_order_relaxed) / gms;
        const double eg_pct = pos_n ? (100.0 * total_eg_pos.load(std::memory_order_relaxed) / pos_n) : 0.0;
        const double avg_d = pos_n ? (double(total_depth_sum.load(std::memory_order_relaxed)) / pos_n) : 0.0;
        std::printf("[datagen %6.0fs] games=%llu | pos=%llu (%.0f pos/s) | W/D/L=%.1f%%/%.1f%%/%.1f%% | eg(<=12)=%.1f%% | avg_d=%.1f\n",
                    sec, (unsigned long long)gms, (unsigned long long)pos_n, rate,
                    w_pct, d_pct, l_pct, eg_pct, avg_d);
        std::fflush(stdout);
    }

    for (auto& th : pool)
        if (th.joinable()) th.join();

    fout.flush();
    fout.close();

    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    const auto pos_n = total_pos.load();
    const auto gms = total_games.load();
    std::printf("Datagen concluido: %llu partidas, %llu posicoes em %.1fs (%.0f pos/s) -> %s\n",
                (unsigned long long)gms, (unsigned long long)pos_n, sec,
                pos_n / std::max(1e-3, sec), out_path.c_str());
    return 0;
}

}  // namespace rizoma::datagen
