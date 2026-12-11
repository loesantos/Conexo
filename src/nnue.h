// Conexo 3.0 • SPDX-License-Identifier: GPL-3.0-or-later
// Suporta redes NNUE:
//   v1 ("RZNN"): 768 -> H x2 -> 1 CReLU
//   v2 ("CNX2"): Dual-Stream 8 King Buckets (6144 -> 512 x2) + Grafo Relacional (768 -> 64 x2), SCReLU, Valor + σ
//   v3 ("CNX3"): Dual-Speed (Fast Positional Head para qsearch @ ~1+ MNPS + Full Relational+σ Head para depth >= 2)
//                + Cabeça de Política Bilinear Interna (ctx ∈ R^32, E_from ⊙ E_to) em toda a árvore.

#pragma once

#include <cstdint>
#include <cstring>
#include <new>
#include <string>
#include <vector>

#include "cnx2_features.h"
#include "types.h"

namespace rizoma {
class Position;
}

namespace rizoma::nnue {

template <typename T, std::size_t Align = 64>
struct AlignedAllocator {
    using value_type = T;
    AlignedAllocator() noexcept = default;
    template <typename U>
    AlignedAllocator(const AlignedAllocator<U, Align>&) noexcept {}
    T* allocate(std::size_t n) {
        if (n == 0) return nullptr;
        return static_cast<T*>(::operator new(n * sizeof(T), std::align_val_t(Align)));
    }
    void deallocate(T* p, std::size_t) noexcept {
        ::operator delete(p, std::align_val_t(Align));
    }
    template <typename U>
    struct rebind {
        using other = AlignedAllocator<U, Align>;
    };
    bool operator==(const AlignedAllocator&) const noexcept { return true; }
    bool operator!=(const AlignedAllocator&) const noexcept { return false; }
};

template <typename T>
using AlignedVec = std::vector<T, AlignedAllocator<T, 64>>;

constexpr int INPUTS_V1 = 768;
constexpr int MAX_HIDDEN = 1024;
constexpr int QA_V1 = 510;
constexpr int QB_V1 = 1024;
constexpr int SCALE_V1 = 400;

constexpr int QA_V2 = 181;  // 181^2 = 32761 <= INT16_MAX: SCReLU cabe em int16 puro!
constexpr int QB_V2 = 64;
constexpr int SCALE_V2 = 400;
constexpr int MAX_REL_HIDDEN = 128;
constexpr int POL_DIM = 32;

// CNX4: Deep AVX-512 VNNI (6144 -> 512x2 Pairwise -> L2(32) -> L3(32) -> 1 + Skip, 8 buckets)
constexpr int QA_V4 = 127;
constexpr int QW_V4 = 64;
constexpr int L2_V4 = 32;
constexpr int L3_V4 = 32;
constexpr int SCALE_V4 = 400;

enum class NetVersion : int { NONE = 0, V1_RZNN = 1, V2_CNX2 = 2, V3_CNX3 = 3, V4_CNX4 = 4 };

struct EvalOut {
    int cp = 0;
    int unc = 0;  // incerteza tática estimada em centipeões (0 na v1)
};

struct PolicyContext {
    float ctx[POL_DIM]{};
    Color stm = WHITE;
    bool mirror = false;
    bool valid = false;
};

struct alignas(64) Accumulator {
    std::int16_t v[2][MAX_HIDDEN];  // [perspectiva][neurônio posicional]
    Accumulator() {}
};

struct alignas(64) Network {
    NetVersion version = NetVersion::NONE;
    int pos_inputs = 0;
    int rel_inputs = 0;
    int hidden = 0;
    int rel_hidden = 0;
    int buckets = 1;
    int pol_dim = 0;
    int qa = QA_V1;
    int qb = QB_V1;
    int scale = SCALE_V1;

    AlignedVec<std::int16_t> ft_w;        // [pos_inputs * hidden] (64B aligned rows)
    AlignedVec<std::int16_t> ft_b;        // [hidden]
    AlignedVec<std::int16_t> rel_w;       // [rel_inputs * rel_hidden] (v2/v3)
    AlignedVec<std::int16_t> rel_b;       // [rel_hidden] (v2/v3)
    AlignedVec<std::int16_t> out_fast_w;  // [buckets * (2*hidden)] (v3 fast positional head)
    AlignedVec<std::int32_t> out_fast_b;  // [buckets] (v3)
    AlignedVec<std::int16_t> out_val_w;   // [buckets * (2*hidden + 2*rel_hidden)]
    AlignedVec<std::int32_t> out_val_b;   // [buckets]
    AlignedVec<std::int16_t> out_unc_w;   // [buckets * (2*hidden + 2*rel_hidden)] (v2/v3)
    AlignedVec<std::int32_t> out_unc_b;   // [buckets] (v2/v3)

    // v3 Bilinear Internal Policy Head
    AlignedVec<std::int16_t> pol_ctx_w;   // [pol_dim * (2*hidden)]
    AlignedVec<std::int32_t> pol_ctx_b;   // [pol_dim]
    AlignedVec<float> pol_from;           // [64 * pol_dim]
    AlignedVec<float> pol_to;             // [64 * pol_dim]
    AlignedVec<float> pol_bf;             // [64]
    AlignedVec<float> pol_bt;             // [64]

    // v4 Deep AVX-512 VNNI layers (packed for vpdpbusd: [bucket][k/4][out_j][4], 64B aligned)
    AlignedVec<std::int8_t> l2_w;         // [buckets * H1 * 32]
    AlignedVec<std::int32_t> l2_b;        // [buckets * 32]
    AlignedVec<std::int8_t> l3_w;         // [buckets * 32 * 32]
    AlignedVec<std::int32_t> l3_b;        // [buckets * 32]
    AlignedVec<std::int8_t> l4_w;         // [buckets * 32]
    AlignedVec<std::int32_t> l4_b;        // [buckets]
};

extern const Network* Net;

inline bool enabled() { return Net != nullptr; }
inline bool is_v2() { return Net != nullptr && Net->version >= NetVersion::V2_CNX2; }
inline bool is_v3() { return Net != nullptr && Net->version == NetVersion::V3_CNX3; }
inline bool is_v4() { return Net != nullptr && Net->version == NetVersion::V4_CNX4; }
inline bool has_internal_policy() { return Net != nullptr && Net->version == NetVersion::V3_CNX3 && Net->pol_dim == POL_DIM; }

bool load(const std::string& path, std::string& err);
const std::string& loaded_path();

inline int feature_v1(Color perspective, Piece p, int sq) {
    const int rel = color_of(p) == perspective ? 0 : 1;
    const int s = perspective == WHITE ? sq : sq ^ 56;
    return (rel * 6 + type_of(p)) * 64 + s;
}

inline int pos_feature_active(Color perspective, int ksq, Piece p, int sq) {
    if (Net->version >= NetVersion::V2_CNX2) return cnx2::pos_feature(perspective, ksq, p, sq);
    return feature_v1(perspective, p, sq);
}

inline void copy_persp(Accumulator& dst, const Accumulator& src, Color persp) {
    const std::size_t bytes = std::size_t(Net->hidden) * sizeof(std::int16_t);
    std::memcpy(dst.v[persp], src.v[persp], bytes);
}

struct Dirty {
    int n_add = 0, n_sub = 0;
    Piece add_p[4]{};
    int add_sq[4]{};
    Piece sub_p[4]{};
    int sub_sq[4]{};

    void add(Piece p, int sq) {
        for (int k = 0; k < n_sub; ++k) {
            if (sub_p[k] == p && sub_sq[k] == sq) {
                --n_sub;
                sub_p[k] = sub_p[n_sub];
                sub_sq[k] = sub_sq[n_sub];
                return;
            }
        }
        add_p[n_add] = p;
        add_sq[n_add] = sq;
        ++n_add;
    }

    void sub(Piece p, int sq) {
        for (int k = 0; k < n_add; ++k) {
            if (add_p[k] == p && add_sq[k] == sq) {
                --n_add;
                add_p[k] = add_p[n_add];
                add_sq[k] = add_sq[n_add];
                return;
            }
        }
        sub_p[n_sub] = p;
        sub_sq[n_sub] = sq;
        ++n_sub;
    }
};

void refresh_persp(Accumulator& a, Color persp, const Piece board[64], int ksq);
void refresh(Accumulator& a, const Piece board[64], int wk_sq, int bk_sq);
void update_persp(Accumulator& dst, const Accumulator& src, Color persp, int ksq, const Dirty& d);
// Finny Table: atualiza acumulador de um bucket de rei aplicando apenas o XOR diferencial de peças.
void finny_update_persp(Accumulator& dst, std::int16_t* cached_acc, Color persp, int ksq,
                        U64 cached_bb[12], const U64 cur_bb[12]);

inline bool same(const Accumulator& a, const Accumulator& b) {
    const std::size_t bytes = std::size_t(Net->hidden) * sizeof(std::int16_t);
    return std::memcmp(a.v[0], b.v[0], bytes) == 0 && std::memcmp(a.v[1], b.v[1], bytes) == 0;
}

EvalOut evaluate(const Accumulator& a, const Position& pos);         // Full relational + σ (v2/v3)
int evaluate_fast(const Accumulator& a, const Position& pos);        // Fast positional-only (v3 qsearch @ ~1+ MNPS!)
EvalOut evaluate_scalar(const Accumulator& a, const Position& pos);  // Scalar reference for nnuecheck
int evaluate_fast_scalar(const Accumulator& a, const Position& pos); // Scalar reference for fast head

// Política bilinear interna sobre o acumulador posicional (~300 ns/nó, ~5 ns/lance).
void compute_policy_context(const Accumulator& a, const Position& pos, PolicyContext& out);
float score_policy_move(const PolicyContext& ctx, Move m);

// Extrai vetor comprimido de 32 features normalizadas do acumulador para Fast-Weights online.
void extract_latent32(const Accumulator& a, Color stm, float out[32]);

}  // namespace rizoma::nnue
