// Rizoma — motor de xadrez neural
// Copyright (C) 2026 Projeto Rizoma
// Licença: GPL-3.0-or-later (veja LICENSE)
//
// Busca alfa-beta (PVS) com aprofundamento iterativo e quiescência.

#pragma once

#include <atomic>
#include <chrono>
#include <memory>

#include "position.h"

namespace rizoma {

struct SearchLimits {
    int time[2] = {-1, -1};  // ms restantes para brancas e pretas
    int inc[2] = {0, 0};
    int movestogo = 0;
    int movetime = -1;
    int depth = MAX_PLY - 1;
    U64 nodes = 0;
    bool infinite = false;
    bool has_start_time = false;
    std::chrono::steady_clock::time_point start_time{};
};

struct SearchResult {
    Move best = NO_MOVE;
    int score = 0;
    int depth = 0;
    U64 nodes = 0;
};

struct ReanalyzeStats {
    U64 eligible = 0;
    U64 started = 0;
    U64 completed = 0;
    U64 switched = 0;
    U64 nodes = 0;
};

extern std::atomic<bool> StopSearch;

struct SearchOptions {
    int threads = 1;             // Lazy SMP (1..8)
    int lbm_weight = 50;         // Fusão híbrida log-softmax LBM-BounceBack (0=só CONEXO2, 100=só LBM, 1..99=híbrido)
    bool policy = true;
    bool root_trace = false;
    bool smart_time = false;         // H1: reserva adaptativa + previsão de duração da próxima profundidade
    bool reanalyze = false;          // H2: reanálise seletiva em janela completa de favoritos neurais
    bool uncertainty_search = false; // Fase 2: LMR/RFP/NullMove modulados pela incerteza σ da rede CNX2/CNX3
    bool online_adapt = false;       // Fase 2: Fast-Weights online + memória de correção estrutural
    bool tree_policy = false;        // Fase 3: política bilinear CNX3 interna (ordenação + LMR em depth >= 4)
    bool strategic_crown = false;    // Fase 3: Coroa Estratégica Híbrida (proteção LMR + verificação PUCT na raiz)
    bool fast_eval = false;          // Fase 3: usa cabeça posicional rápida CNX3 consistentemente em toda a árvore (~1+ MNPS)
    bool search_v4 = false;          // Fase 4: ProbCut, Razoring, CapHist, 2-ply ContHist, History Pruning, Double/Neg Ext, Multi-Corr
    bool search_v5 = false;          // Fase 5: Threat-Aware LMR, 4-ply ContHist, Cut-Node LMR, Quad-LMP/FP, Endgame Scaling
    bool search_v6 = false;          // Fase 6: SmartTime v2 (falling eval + estabilidade), NMP Verification (zugzwang), Peões Passados, Finais Teóricos, SMP diversificado

    // Técnicas clássicas de busca (cada uma pode ser desligada para medir sua contribuição)
    bool see = true;          // troca estática: ordena capturas ruins no fim e poda trocas perdedoras
    bool iir = true;          // redução iterativa interna: sem lance da tabela, busca um nível a menos
    bool improving = true;    // poda mais quando a avaliação piorou em relação a dois meios-lances atrás
    bool hist_lmr = true;     // o histórico do lance ajusta a redução tardia
    bool countermove = true;  // lance que refutou o lance anterior do adversário vem logo após os killers
    bool qs_tt = true;        // a busca de capturas consulta a tabela de transposição
    bool singular = true;     // estende o lance da tabela quando todos os outros são bem piores
    bool cont_hist = true;    // histórico de continuação: bom lance depois do lance anterior do adversário
    bool null_eval = true;    // o lance nulo reduz mais quanto mais a avaliação passa de beta
    bool tt_eval = true;      // o valor da tabela corrige a avaliação estática usada nas podas
};
extern SearchOptions Options;
extern ReanalyzeStats LastReanalyzeStats;

void clear_search_heuristics();
SearchResult search(Position pos, const SearchLimits& limits, bool print_info);

// Buscador isolado por thread (TT e heurísticas próprias) para geração de dados em paralelo sem contenção.
class IsolatedSearcher {
public:
    explicit IsolatedSearcher(size_t hash_mb = 8);
    ~IsolatedSearcher();
    IsolatedSearcher(const IsolatedSearcher&) = delete;
    IsolatedSearcher& operator=(const IsolatedSearcher&) = delete;
    void new_game();
    SearchResult search_nodes(const Position& pos, U64 nodes, int max_depth = 24, bool use_policy = false);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace rizoma
