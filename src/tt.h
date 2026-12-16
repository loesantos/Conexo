// Rizoma — motor de xadrez neural
// Copyright (C) 2026 Projeto Rizoma
// Licença: GPL-3.0-or-later (veja LICENSE)
//
// Tabela de transposição lockless (XOR 64 bits) segura para Lazy SMP.

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>

#include "types.h"

namespace rizoma {

enum Bound : std::uint8_t { BOUND_NONE = 0, BOUND_UPPER = 1, BOUND_LOWER = 2, BOUND_EXACT = 3 };

constexpr int EVAL_NONE = -32768;  // avaliação estática não guardada (posição em xeque)

struct TTData {
    Move move = NO_MOVE;
    std::int16_t score = 0;
    std::int16_t eval = EVAL_NONE;
    std::int16_t depth = -1;
    std::uint8_t bound = BOUND_NONE;
    std::uint8_t generation = 0;
};

// 16 bytes; quatro entradas formam um grupo de 64 bytes (uma linha de cache).
// A chave 64-bit é combinada via XOR com os dados empacotados (hashing lockless).
struct TTEntry {
    std::atomic<U64> key_xor{0};
    std::atomic<U64> payload{0};
};
static_assert(sizeof(TTEntry) == 16, "TTEntry deve ter 16 bytes");

constexpr int TT_BUCKET = 4;
struct alignas(64) TTCluster {
    TTEntry e[TT_BUCKET];
};

class TranspositionTable {
public:
    void resize(size_t megabytes);
    void clear();
    void new_search() { generation_ = std::uint8_t((generation_ + 1) & 63); }
    // Devolve o slot da posição (found = true) ou o slot a substituir, preenchendo `out` sem tearing.
    TTEntry* probe(U64 key, bool& found, TTData& out);
    void store(TTEntry* e, U64 key, Move move, int score, int eval, int depth, Bound bound);
    inline void prefetch(U64 key) const { __builtin_prefetch(&table_[key & mask_], 0, 1); }
    std::uint8_t generation() const { return generation_; }
    int hashfull() const;

private:
    std::unique_ptr<TTCluster[]> table_;
    size_t count_ = 0;
    size_t mask_ = 0;
    std::uint8_t generation_ = 0;
};

extern TranspositionTable TT;

// Mates são guardados relativos ao nó, não à raiz.
inline int score_to_tt(int s, int ply) {
    return s >= VALUE_TB_WIN_IN_MAX ? s + ply : s <= -VALUE_TB_WIN_IN_MAX ? s - ply : s;
}
inline int score_from_tt(int s, int ply) {
    return s >= VALUE_TB_WIN_IN_MAX ? s - ply : s <= -VALUE_TB_WIN_IN_MAX ? s + ply : s;
}

}  // namespace rizoma
