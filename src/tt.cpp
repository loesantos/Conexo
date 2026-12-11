// Rizoma — motor de xadrez neural
// Copyright (C) 2026 Projeto Rizoma
// Licença: GPL-3.0-or-later (veja LICENSE)

#include "tt.h"

#include <algorithm>

namespace rizoma {

namespace {

inline U64 pack_tt(Move move, int score, int eval, int depth, std::uint8_t bound, std::uint8_t gen) {
    const int clamped_d = std::clamp(depth, -1, 127);
    const U64 m = U64(std::uint16_t(move));
    const U64 s = U64(std::uint16_t(std::int16_t(score)));
    const U64 ev = U64(std::uint16_t(std::int16_t(eval)));
    const U64 d = U64(std::uint8_t(std::int8_t(clamped_d)));
    const U64 b = U64(bound & 3);
    const U64 g = U64(gen & 63);
    return m | (s << 16) | (ev << 32) | (d << 48) | (b << 56) | (g << 58);
}

inline TTData unpack_tt(U64 p) {
    TTData out;
    out.move = Move(p & 0xFFFFu);
    out.score = std::int16_t((p >> 16) & 0xFFFFu);
    out.eval = std::int16_t((p >> 32) & 0xFFFFu);
    out.depth = std::int16_t(std::int8_t((p >> 48) & 0xFFu));
    out.bound = std::uint8_t((p >> 56) & 3u);
    out.generation = std::uint8_t((p >> 58) & 63u);
    return out;
}

}  // namespace

TranspositionTable TT;

void TranspositionTable::resize(size_t megabytes) {
    if (megabytes < 1) megabytes = 1;
    const size_t clusters = megabytes * 1024 * 1024 / sizeof(TTCluster);
    size_t n = 1;
    while (n * 2 <= clusters) n *= 2;
    table_ = std::make_unique<TTCluster[]>(n);
    count_ = n;
    mask_ = n - 1;
    clear();
}

void TranspositionTable::clear() {
    for (size_t i = 0; i < count_; ++i) {
        for (TTEntry& e : table_[i].e) {
            e.key_xor.store(0, std::memory_order_relaxed);
            e.payload.store(0, std::memory_order_relaxed);
        }
    }
    generation_ = 0;
}

TTEntry* TranspositionTable::probe(U64 key, bool& found, TTData& out) {
    TTCluster& c = table_[key & mask_];
    for (TTEntry& e : c.e) {
        const U64 p = e.payload.load(std::memory_order_relaxed);
        const U64 kx = e.key_xor.load(std::memory_order_relaxed);
        if ((kx ^ p) == key) {
            const TTData d = unpack_tt(p);
            if (d.bound != BOUND_NONE) {
                found = true;
                out = d;
                return &e;
            }
        }
    }
    // Não achou: escolhe a entrada que vale menos (vazia, de busca antiga ou rasa).
    found = false;
    out = TTData{};
    TTEntry* victim = &c.e[0];
    int worst = 1 << 30;
    for (TTEntry& e : c.e) {
        const U64 p = e.payload.load(std::memory_order_relaxed);
        const TTData d = unpack_tt(p);
        if (d.bound == BOUND_NONE) return &e;
        const int age = (generation_ - d.generation) & 63;
        const int value = d.depth - 8 * age;
        if (value < worst) {
            worst = value;
            victim = &e;
        }
    }
    return victim;
}

void TranspositionTable::store(TTEntry* e, U64 key, Move move, int score, int eval, int depth, Bound bound) {
    const U64 old_p = e->payload.load(std::memory_order_relaxed);
    const U64 old_kx = e->key_xor.load(std::memory_order_relaxed);
    const bool same_key = (old_kx ^ old_p) == key;
    const TTData old = unpack_tt(old_p);
    // Na mesma posição, só substitui por busca nova, resultado exato ou profundidade parecida.
    if (!same_key || old.bound == BOUND_NONE || old.generation != generation_ || bound == BOUND_EXACT ||
        depth >= old.depth - 2) {
        const Move final_move = (move != NO_MOVE || !same_key) ? move : old.move;
        const U64 p = pack_tt(final_move, score, eval, depth, bound, generation_);
        e->key_xor.store(key ^ p, std::memory_order_relaxed);
        e->payload.store(p, std::memory_order_relaxed);
    }
}

int TranspositionTable::hashfull() const {
    int used = 0, total = 0;
    const size_t n = count_ < 250 ? count_ : 250;
    for (size_t i = 0; i < n; ++i)
        for (const TTEntry& e : table_[i].e) {
            ++total;
            const TTData d = unpack_tt(e.payload.load(std::memory_order_relaxed));
            used += d.bound != BOUND_NONE && d.generation == generation_;
        }
    return total ? used * 1000 / total : 0;
}

}  // namespace rizoma
