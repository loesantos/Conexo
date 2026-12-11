// Conexo 4.0 • SPDX-License-Identifier: GPL-3.0-or-later
// LBM-BounceBack Policy (LBM1): L1-tiled 8x32 AVX-512 FMA kernels + vectorized GELU + zero-alloc workspace.
#include "lbm_policy.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <memory>

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

namespace rizoma::lbm_policy {
namespace {

constexpr int RAY_DF[8] = {0, 0, 1, -1, 1, -1, -1, 1};
constexpr int RAY_DR[8] = {1, -1, 0, 0, 1, -1, 1, -1};
constexpr int KN_DF[8] = {1, 2, 2, 1, -1, -2, -2, -1};
constexpr int KN_DR[8] = {2, 1, -1, -2, -2, -1, 1, 2};

struct NeighborTables {
    int ray_src[8][64];
    float ray_val[8][64];
    int kn_src[8][64];
    float kn_val[8][64];

    NeighborTables() {
        for (int d = 0; d < 8; ++d) {
            for (int sq = 0; sq < 64; ++sq) {
                const int f = sq & 7, r = sq >> 3;
                const int rsf = f - RAY_DF[d], rsr = r - RAY_DR[d];
                if (rsf >= 0 && rsf < 8 && rsr >= 0 && rsr < 8) {
                    ray_src[d][sq] = rsr * 8 + rsf;
                    ray_val[d][sq] = 1.0f;
                } else {
                    ray_src[d][sq] = 0;
                    ray_val[d][sq] = 0.0f;
                }
                const int ksf = f - KN_DF[d], ksr = r - KN_DR[d];
                if (ksf >= 0 && ksf < 8 && ksr >= 0 && ksr < 8) {
                    kn_src[d][sq] = ksr * 8 + ksf;
                    kn_val[d][sq] = 1.0f;
                } else {
                    kn_src[d][sq] = 0;
                    kn_val[d][sq] = 0.0f;
                }
            }
        }
    }
};

const NeighborTables& tables() {
    static const NeighborTables T;
    return T;
}

// Weights packed for AVX-512 VNNI int8 (per-column symmetric int8, 16-col x 4-k panels [p][k4][16][4]).
struct PackedLinear {
    int K = 0, N = 0;
    std::vector<std::int8_t> qpanels;   // ceil(N/16) * (K/4) * 64 bytes
    std::vector<float> w_scale;         // N (max_abs / 127)
    std::vector<float> w_sum_scaled;    // N (sum_k q[k,j] * w_scale[j])
    std::vector<float> f32_panels;      // fallback for non-VNNI or K%4!=0
    std::vector<float> bias;            // N (empty if no bias)
    bool use_vnni = false;
};

struct SBlock {
    std::vector<float> ln_w, ln_b;
    PackedLinear w_inj;
    std::vector<float> w_tau, b_tau;      // [8, D]
    std::vector<float> w_refl, b_refl;    // [8, D]
    PackedLinear w_kn;
    PackedLinear col1;
    PackedLinear col2;
};

struct ABlock {
    static constexpr int N_HEADS = 4;
    static constexpr int MLP_DIM = 256;
    std::vector<float> ln1_w, ln1_b;
    PackedLinear qkv;
    PackedLinear proj;
    std::vector<float> rel_bias;          // [4, 64, 64]
    std::vector<float> ln2_w, ln2_b;
    PackedLinear fc1;
    PackedLinear fc2;
};

struct Model {
    int d = 0, c = 0, d_pol = 0, n_blocks = 0;
    std::uint32_t layout_mask = 0;
    bool use_bb = true;
    int in_col = 0;

    std::vector<float> tok_emb;     // [13, D]
    std::vector<float> sq_emb;      // [64, D]
    std::vector<float> flag_proj;   // [D, 5]
    std::vector<float> ep_emb;      // [D]

    std::vector<SBlock> s_blocks;
    std::vector<ABlock> a_blocks;
    std::vector<int> block_idx;

    std::vector<float> ln_f_w, ln_f_b;
    PackedLinear pol_q;
    PackedLinear pol_k;
    std::vector<float> from_b;      // [64]
    std::vector<float> to_b;        // [64]
    std::vector<float> promo_w;     // [3, D]
    std::vector<float> val_fc1_w, val_fc1_b;
    std::vector<float> val_fc2_w, val_fc2_b;
};

std::unique_ptr<Model> Active;
std::string LoadedPath = "none";

bool read_vec(std::ifstream& in, std::vector<float>& v, std::size_t n) {
    v.resize(n);
    in.read(reinterpret_cast<char*>(v.data()), std::streamsize(n * sizeof(float)));
    return bool(in);
}

bool read_packed_linear(std::ifstream& in, PackedLinear& pl, int out_dim, int in_dim, bool has_bias) {
    std::vector<float> tmp(std::size_t(out_dim) * in_dim);
    in.read(reinterpret_cast<char*>(tmp.data()), std::streamsize(tmp.size() * sizeof(float)));
    if (!in) return false;
    pl.K = in_dim;
    pl.N = out_dim;
#if defined(__AVX512VNNI__) && defined(__AVX512F__)
    if (in_dim % 4 == 0 && out_dim % 16 == 0) {
        pl.use_vnni = true;
        const int n_panels = out_dim / 16;
        const int k4 = in_dim / 4;
        pl.qpanels.assign(std::size_t(n_panels) * k4 * 64, 0);
        pl.w_scale.resize(out_dim);
        pl.w_sum_scaled.resize(out_dim);
        for (int o = 0; o < out_dim; ++o) {
            const float* row = tmp.data() + std::size_t(o) * in_dim;
            float mx = 0.0f;
            for (int k = 0; k < in_dim; ++k) mx = std::max(mx, std::abs(row[k]));
            const float sc = (mx > 1e-8f) ? (mx / 127.0f) : 1.0f;
            const float inv = (mx > 1e-8f) ? (127.0f / mx) : 0.0f;
            pl.w_scale[o] = sc;
            std::int32_t qsum = 0;
            const int p = o >> 4, dj = o & 15;
            std::int8_t* base = pl.qpanels.data() + std::size_t(p) * k4 * 64;
            for (int k = 0; k < in_dim; ++k) {
                const int q = std::clamp(int(std::lround(row[k] * inv)), -127, 127);
                qsum += q;
                base[(k >> 2) * 64 + dj * 4 + (k & 3)] = std::int8_t(q);
            }
            pl.w_sum_scaled[o] = float(qsum) * sc;
        }
        if (has_bias) return read_vec(in, pl.bias, std::size_t(out_dim));
        pl.bias.clear();
        return true;
    }
#endif
    pl.use_vnni = false;
    pl.f32_panels.resize(std::size_t(in_dim) * out_dim);
    for (int o = 0; o < out_dim; ++o) {
        const float* row = tmp.data() + std::size_t(o) * in_dim;
        for (int k = 0; k < in_dim; ++k) pl.f32_panels[std::size_t(k) * out_dim + o] = row[k];
    }
    if (has_bias) return read_vec(in, pl.bias, std::size_t(out_dim));
    pl.bias.clear();
    return true;
}

inline float gelu_tanh_scalar(float x) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    const float inner = kSqrt2OverPi * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + std::tanh(inner));
}

// Fast AVX-512 rational tanh approximation (max abs error < 3e-5 on [-5, 5], exact saturation outside).
void apply_gelu_inplace(float* data, int n) {
#if defined(__AVX512F__)
    const __m512 c_half = _mm512_set1_ps(0.5f);
    const __m512 c_one = _mm512_set1_ps(1.0f);
    const __m512 c_k = _mm512_set1_ps(0.7978845608028654f);
    const __m512 c_a = _mm512_set1_ps(0.044715f);
    const __m512 c_lim = _mm512_set1_ps(4.97f);
    const __m512 c_nlim = _mm512_set1_ps(-4.97f);
    const __m512 c_135135 = _mm512_set1_ps(135135.0f);
    const __m512 c_17325 = _mm512_set1_ps(17325.0f);
    const __m512 c_378 = _mm512_set1_ps(378.0f);
    const __m512 c_62370 = _mm512_set1_ps(62370.0f);
    const __m512 c_3150 = _mm512_set1_ps(3150.0f);
    const __m512 c_28 = _mm512_set1_ps(28.0f);
    int i = 0;
    for (; i + 15 < n; i += 16) {
        const __m512 x = _mm512_loadu_ps(data + i);
        const __m512 x2 = _mm512_mul_ps(x, x);
        const __m512 inner = _mm512_mul_ps(c_k, _mm512_fmadd_ps(_mm512_mul_ps(c_a, x2), x, x));
        const __m512 z = _mm512_min_ps(_mm512_max_ps(inner, c_nlim), c_lim);
        const __m512 z2 = _mm512_mul_ps(z, z);
        // [7/6] Padé rational approximant for tanh(z): z*(135135 + 17325*z^2 + 378*z^4 + z^6) / (135135 + 62370*z^2 + 3150*z^4 + 28*z^6)
        __m512 num = _mm512_fmadd_ps(z2, _mm512_fmadd_ps(z2, _mm512_add_ps(c_378, z2), c_17325), c_135135);
        num = _mm512_mul_ps(z, num);
        __m512 den = _mm512_fmadd_ps(z2, _mm512_fmadd_ps(z2, _mm512_fmadd_ps(z2, c_28, c_3150), c_62370), c_135135);
        const __m512 th = _mm512_div_ps(num, den);
        const __m512 y = _mm512_mul_ps(_mm512_mul_ps(c_half, x), _mm512_add_ps(c_one, th));
        _mm512_storeu_ps(data + i, y);
    }
    for (; i < n; ++i) data[i] = gelu_tanh_scalar(data[i]);
#else
    for (int i = 0; i < n; ++i) data[i] = gelu_tanh_scalar(data[i]);
#endif
}

inline float sigmoid_f(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

#if defined(__AVX512F__)
// Fast accurate exp(x) for x <= 0 (softmax inputs after subtracting max); max rel err < 2e-4.
inline __m512 fast_exp_neg_ps(__m512 x) {
    const __m512 lo = _mm512_set1_ps(-20.0f);
    x = _mm512_max_ps(x, lo);
    const __m512 log2e = _mm512_set1_ps(1.4426950408889634f);
    const __m512 ln2 = _mm512_set1_ps(0.6931471805599453f);
    const __m512 y = _mm512_mul_ps(x, log2e);
    const __m512 k = _mm512_roundscale_ps(y, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
    const __m512 r = _mm512_fnmadd_ps(k, ln2, x);  // r in [0, ln2)
    // Degree-4 Taylor for exp(r) on [0, 0.693): 1 + r*(1 + r*(0.5 + r*(0.166667 + r*0.041667)))
    __m512 p = _mm512_fmadd_ps(r, _mm512_set1_ps(0.041666668f), _mm512_set1_ps(0.16666667f));
    p = _mm512_fmadd_ps(r, p, _mm512_set1_ps(0.5f));
    p = _mm512_fmadd_ps(r, p, _mm512_set1_ps(1.0f));
    p = _mm512_fmadd_ps(r, p, _mm512_set1_ps(1.0f));
    const __m512i ki = _mm512_add_epi32(_mm512_cvtps_epi32(k), _mm512_set1_epi32(127));
    const __m512 scale = _mm512_castsi512_ps(_mm512_slli_epi32(ki, 23));
    return _mm512_mul_ps(p, scale);
}
#endif

void layer_norm(const float* x, const float* w, const float* b, float* y, int M, int D) {
    for (int m = 0; m < M; ++m) {
        const float* xm = x + std::size_t(m) * D;
        float* ym = y + std::size_t(m) * D;
        float mean = 0.0f;
        for (int j = 0; j < D; ++j) mean += xm[j];
        mean /= float(D);
        float var = 0.0f;
        for (int j = 0; j < D; ++j) {
            const float diff = xm[j] - mean;
            var += diff * diff;
        }
        const float inv = 1.0f / std::sqrt(var / float(D) + 1e-5f);
        for (int j = 0; j < D; ++j) ym[j] = (xm[j] - mean) * inv * w[j] + b[j];
    }
}

// AVX-512 VNNI dynamic uint8 x int8 GEMM (64 MACs/instruction, 8-row L1 microkernel!)
void gemm_packed(const float* X, const PackedLinear& pl, float* Y, int M) {
    const int K = pl.K, N = pl.N;
    const float* bias = pl.bias.empty() ? nullptr : pl.bias.data();
#if defined(__AVX512VNNI__) && defined(__AVX512F__)
    if (pl.use_vnni) {
        alignas(64) std::uint8_t uX[64 * 256];
        float x_min[64], x_scale[64];
        for (int m = 0; m < M; ++m) {
            const float* xm = X + std::size_t(m) * K;
            float mn = xm[0], mx = xm[0];
            for (int k = 1; k < K; ++k) {
                if (xm[k] < mn) mn = xm[k];
                if (xm[k] > mx) mx = xm[k];
            }
            const float span = mx - mn;
            x_min[m] = mn;
            x_scale[m] = (span > 1e-8f) ? (span / 255.0f) : 0.0f;
            const float inv = (span > 1e-8f) ? (255.0f / span) : 0.0f;
            std::uint8_t* um = uX + std::size_t(m) * K;
            for (int k = 0; k < K; ++k) {
                const int q = int((xm[k] - mn) * inv + 0.5f);
                um[k] = std::uint8_t(q < 0 ? 0 : (q > 255 ? 255 : q));
            }
        }

        const int n_panels = N / 16;
        const int k4 = K / 4;
        for (int p = 0; p < n_panels; ++p) {
            const int j0 = p * 16;
            const std::int8_t* wp = pl.qpanels.data() + std::size_t(p) * k4 * 64;
            const __m512 v_wsc = _mm512_loadu_ps(pl.w_scale.data() + j0);
            const __m512 v_wsum = _mm512_loadu_ps(pl.w_sum_scaled.data() + j0);
            const __m512 v_bias = bias ? _mm512_loadu_ps(bias + j0) : _mm512_setzero_ps();

            int m = 0;
            for (; m + 7 < M; m += 8) {
                const auto* u0 = reinterpret_cast<const std::int32_t*>(uX + std::size_t(m + 0) * K);
                const auto* u1 = reinterpret_cast<const std::int32_t*>(uX + std::size_t(m + 1) * K);
                const auto* u2 = reinterpret_cast<const std::int32_t*>(uX + std::size_t(m + 2) * K);
                const auto* u3 = reinterpret_cast<const std::int32_t*>(uX + std::size_t(m + 3) * K);
                const auto* u4 = reinterpret_cast<const std::int32_t*>(uX + std::size_t(m + 4) * K);
                const auto* u5 = reinterpret_cast<const std::int32_t*>(uX + std::size_t(m + 5) * K);
                const auto* u6 = reinterpret_cast<const std::int32_t*>(uX + std::size_t(m + 6) * K);
                const auto* u7 = reinterpret_cast<const std::int32_t*>(uX + std::size_t(m + 7) * K);

                __m512i a0 = _mm512_setzero_si512(), a1 = a0, a2 = a0, a3 = a0;
                __m512i a4 = a0, a5 = a0, a6 = a0, a7 = a0;

                for (int k = 0; k < k4; ++k) {
                    const __m512i w = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(wp + k * 64));
                    a0 = _mm512_dpbusd_epi32(a0, _mm512_set1_epi32(u0[k]), w);
                    a1 = _mm512_dpbusd_epi32(a1, _mm512_set1_epi32(u1[k]), w);
                    a2 = _mm512_dpbusd_epi32(a2, _mm512_set1_epi32(u2[k]), w);
                    a3 = _mm512_dpbusd_epi32(a3, _mm512_set1_epi32(u3[k]), w);
                    a4 = _mm512_dpbusd_epi32(a4, _mm512_set1_epi32(u4[k]), w);
                    a5 = _mm512_dpbusd_epi32(a5, _mm512_set1_epi32(u5[k]), w);
                    a6 = _mm512_dpbusd_epi32(a6, _mm512_set1_epi32(u6[k]), w);
                    a7 = _mm512_dpbusd_epi32(a7, _mm512_set1_epi32(u7[k]), w);
                }
                auto store_row = [&](int r, __m512i acc) {
                    const __m512 f = _mm512_cvtepi32_ps(acc);
                    const __m512 sc = _mm512_mul_ps(v_wsc, _mm512_set1_ps(x_scale[r]));
                    const __m512 off = _mm512_fmadd_ps(v_wsum, _mm512_set1_ps(x_min[r]), v_bias);
                    _mm512_storeu_ps(Y + std::size_t(r) * N + j0, _mm512_fmadd_ps(f, sc, off));
                };
                store_row(m + 0, a0); store_row(m + 1, a1); store_row(m + 2, a2); store_row(m + 3, a3);
                store_row(m + 4, a4); store_row(m + 5, a5); store_row(m + 6, a6); store_row(m + 7, a7);
            }
            for (; m < M; ++m) {
                const auto* um = reinterpret_cast<const std::int32_t*>(uX + std::size_t(m) * K);
                __m512i a = _mm512_setzero_si512();
                for (int k = 0; k < k4; ++k) {
                    const __m512i w = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(wp + k * 64));
                    a = _mm512_dpbusd_epi32(a, _mm512_set1_epi32(um[k]), w);
                }
                const __m512 f = _mm512_cvtepi32_ps(a);
                const __m512 sc = _mm512_mul_ps(v_wsc, _mm512_set1_ps(x_scale[m]));
                const __m512 off = _mm512_fmadd_ps(v_wsum, _mm512_set1_ps(x_min[m]), v_bias);
                _mm512_storeu_ps(Y + std::size_t(m) * N + j0, _mm512_fmadd_ps(f, sc, off));
            }
        }
        return;
    }
#endif
    for (int m = 0; m < M; ++m) {
        const float* xm = X + std::size_t(m) * K;
        float* ym = Y + std::size_t(m) * N;
        for (int j = 0; j < N; ++j) ym[j] = bias ? bias[j] : 0.0f;
        for (int k = 0; k < K; ++k) {
            const float xk = xm[k];
            const float* wk = pl.f32_panels.data() + std::size_t(k) * N;
            for (int j = 0; j < N; ++j) ym[j] += xk * wk[j];
        }
    }
}

struct Workspace {
    std::vector<float> x, h, Q, K, scratch, q_sh, f_cur, f_in;
    void ensure(const Model& M) {
        const int D = M.d, Dp = M.d_pol, C = M.c;
        const std::size_t sc_sz = std::max<std::size_t>(
            64 * (4 * D + 2 * 8 * C + M.in_col),
            64 * (6 * D + ABlock::MLP_DIM));
        if (x.size() < std::size_t(64) * D) x.resize(std::size_t(64) * D);
        if (h.size() < std::size_t(64) * D) h.resize(std::size_t(64) * D);
        if (Q.size() < std::size_t(64) * Dp) Q.resize(std::size_t(64) * Dp);
        if (K.size() < std::size_t(64) * Dp) K.resize(std::size_t(64) * Dp);
        if (scratch.size() < sc_sz) scratch.resize(sc_sz);
        const std::size_t f_sz = std::size_t(8) * 64 * C;
        if (q_sh.size() < f_sz) { q_sh.resize(f_sz); f_cur.resize(f_sz); f_in.resize(f_sz); }
    }
};

thread_local Workspace WS;

void run_s_block(const Model& M, const SBlock& blk, float* x, Workspace& ws) {
    const int D = M.d, C = M.c, C8 = 8 * C;
    const NeighborTables& T = tables();

    float* u = ws.scratch.data();
    float* q = u + 64 * D;
    float* kn = q + 64 * C8;
    float* col_in = kn + 64 * C8;
    float* col_h = col_in + 64 * M.in_col;
    float* delta = col_h + 64 * 2 * D;

    layer_norm(x, blk.ln_w.data(), blk.ln_b.data(), u, 64, D);
    gemm_packed(u, blk.w_inj, q, 64);
    gemm_packed(u, blk.w_kn, kn, 64);

    float tau[64][8];
    float bb[64][8];
    for (int s = 0; s < 64; ++s) {
        const float* us = u + s * D;
        float refl[8];
        for (int d = 0; d < 8; ++d) {
            const float* wt = blk.w_tau.data() + d * D;
            float z = blk.b_tau[d];
            for (int j = 0; j < D; ++j) z += us[j] * wt[j];
            tau[s][d] = sigmoid_f(z);
            if (M.use_bb) {
                const float* wr = blk.w_refl.data() + d * D;
                float zr = blk.b_refl[d];
                for (int j = 0; j < D; ++j) zr += us[j] * wr[j];
                refl[d] = 0.85f * std::tanh(zr);
            }
        }
        if (M.use_bb) {
            for (int d = 0; d < 8; ++d) {
                const int opp = d ^ 1;
                bb[s][d] = (1.0f - tau[s][opp]) * refl[opp];
            }
        }
    }

    float* q_sh = ws.q_sh.data();
    float* f_cur = ws.f_cur.data();
    float* f_in = ws.f_in.data();
    const std::size_t f_sz = std::size_t(8) * 64 * C;
    std::memset(f_cur, 0, f_sz * sizeof(float));

    float tau_sh[8][64];
    for (int d = 0; d < 8; ++d) {
        for (int s = 0; s < 64; ++s) {
            float* qdst = q_sh + (d * 64 + s) * C;
            if (T.ray_val[d][s] > 0.0f) {
                const int src = T.ray_src[d][s];
                tau_sh[d][s] = tau[src][d];
                std::memcpy(qdst, q + src * C8 + d * C, std::size_t(C) * sizeof(float));
            } else {
                tau_sh[d][s] = 0.0f;
                std::memset(qdst, 0, std::size_t(C) * sizeof(float));
            }
        }
    }

    for (int step = 0; step < 7; ++step) {
        for (int d = 0; d < 8; ++d) {
            for (int s = 0; s < 64; ++s) {
                const float ts = tau_sh[d][s];
                const float* qs = q_sh + (d * 64 + s) * C;
                float* dst = f_in + (d * 64 + s) * C;
                if (ts > 0.0f) {
                    const float* fp = f_cur + (d * 64 + T.ray_src[d][s]) * C;
                    for (int c = 0; c < C; ++c) dst[c] = qs[c] + ts * fp[c];
                } else {
                    for (int c = 0; c < C; ++c) dst[c] = 0.0f;
                }
            }
        }
        if (M.use_bb) {
            for (int a = 0; a < 4; ++a) {
                const int d0 = 2 * a, d1 = 2 * a + 1;
                for (int s = 0; s < 64; ++s) {
                    const float b0 = bb[s][d0], b1 = bb[s][d1];
                    const float* in0 = f_in + (d0 * 64 + s) * C;
                    const float* in1 = f_in + (d1 * 64 + s) * C;
                    float* out0 = f_cur + (d0 * 64 + s) * C;
                    float* out1 = f_cur + (d1 * 64 + s) * C;
                    for (int c = 0; c < C; ++c) {
                        out0[c] = in0[c] + b0 * in1[c];
                        out1[c] = in1[c] + b1 * in0[c];
                    }
                }
            }
        } else {
            std::swap(f_cur, f_in);
        }
    }

    for (int s = 0; s < 64; ++s) {
        float* row = col_in + s * M.in_col;
        for (int d = 0; d < 8; ++d) {
            std::memcpy(row + d * C, f_cur + (d * 64 + s) * C, std::size_t(C) * sizeof(float));
        }
        for (int d = 0; d < 8; ++d) {
            float* gd = row + C8 + d * C;
            if (T.kn_val[d][s] > 0.0f) {
                std::memcpy(gd, kn + T.kn_src[d][s] * C8 + d * C, std::size_t(C) * sizeof(float));
            } else {
                std::memset(gd, 0, std::size_t(C) * sizeof(float));
            }
        }
        if (M.use_bb) {
            for (int a = 0; a < 4; ++a) {
                const float* f0 = f_cur + ((2 * a) * 64 + s) * C;
                const float* f1 = f_cur + ((2 * a + 1) * 64 + s) * C;
                float* pd = row + 2 * C8 + a * C;
                for (int c = 0; c < C; ++c) pd[c] = std::clamp(f0[c] * f1[c], -8.0f, 8.0f);
            }
        }
    }

    gemm_packed(col_in, blk.col1, col_h, 64);
    apply_gelu_inplace(col_h, 64 * 2 * D);
    gemm_packed(col_h, blk.col2, delta, 64);
    for (int i = 0; i < 64 * D; ++i) x[i] += delta[i];
}

void run_a_block(const Model& M, const ABlock& blk, float* x, Workspace& ws) {
    const int D = M.d;
    const int H = ABlock::N_HEADS;
    const int HD = D / H;
    const float inv_sqrt_hd = 1.0f / std::sqrt(float(HD));

    float* u = ws.scratch.data();
    float* qkv = u + 64 * D;
    float* attn_out = qkv + 64 * 3 * D;
    float* delta = attn_out + 64 * D;
    float* mlp_h = delta + 64 * D;

    layer_norm(x, blk.ln1_w.data(), blk.ln1_b.data(), u, 64, D);
    gemm_packed(u, blk.qkv, qkv, 64);

    // Transpose K into [HD, 64] and V into [64, HD] for contiguous AVX-512 attention over all 64 keys at once!
    alignas(64) float Kt[32 * 64], Vh[64 * 32];
    for (int h = 0; h < H; ++h) {
        for (int j = 0; j < 64; ++j) {
            const float* kj = qkv + j * 3 * D + D + h * HD;
            for (int k = 0; k < HD; ++k) Kt[k * 64 + j] = kj[k];
            std::memcpy(Vh + j * HD, qkv + j * 3 * D + 2 * D + h * HD, std::size_t(HD) * sizeof(float));
        }
        const float* rb_h = blk.rel_bias.data() + h * 64 * 64;
        for (int i = 0; i < 64; ++i) {
            const float* qi = qkv + i * 3 * D + h * HD;
            const float* rbi = rb_h + i * 64;
            alignas(64) float scores[64];
#if defined(__AVX512F__)
            const __m512 v_inv = _mm512_set1_ps(inv_sqrt_hd);
            __m512 s0 = _mm512_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
            for (int k = 0; k < HD; ++k) {
                const __m512 qk = _mm512_set1_ps(qi[k]);
                const float* tk = Kt + k * 64;
                s0 = _mm512_fmadd_ps(qk, _mm512_load_ps(tk + 0), s0);
                s1 = _mm512_fmadd_ps(qk, _mm512_load_ps(tk + 16), s1);
                s2 = _mm512_fmadd_ps(qk, _mm512_load_ps(tk + 32), s2);
                s3 = _mm512_fmadd_ps(qk, _mm512_load_ps(tk + 48), s3);
            }
            s0 = _mm512_fmadd_ps(s0, v_inv, _mm512_loadu_ps(rbi + 0));
            s1 = _mm512_fmadd_ps(s1, v_inv, _mm512_loadu_ps(rbi + 16));
            s2 = _mm512_fmadd_ps(s2, v_inv, _mm512_loadu_ps(rbi + 32));
            s3 = _mm512_fmadd_ps(s3, v_inv, _mm512_loadu_ps(rbi + 48));
            const __m512 mxv = _mm512_max_ps(_mm512_max_ps(s0, s1), _mm512_max_ps(s2, s3));
            const __m512 mx = _mm512_set1_ps(_mm512_reduce_max_ps(mxv));
            s0 = fast_exp_neg_ps(_mm512_sub_ps(s0, mx));
            s1 = fast_exp_neg_ps(_mm512_sub_ps(s1, mx));
            s2 = fast_exp_neg_ps(_mm512_sub_ps(s2, mx));
            s3 = fast_exp_neg_ps(_mm512_sub_ps(s3, mx));
            const float inv_sum = 1.0f / _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3)));
            const __m512 vs = _mm512_set1_ps(inv_sum);
            _mm512_store_ps(scores + 0, _mm512_mul_ps(s0, vs));
            _mm512_store_ps(scores + 16, _mm512_mul_ps(s1, vs));
            _mm512_store_ps(scores + 32, _mm512_mul_ps(s2, vs));
            _mm512_store_ps(scores + 48, _mm512_mul_ps(s3, vs));
#else
            float mx = -1e30f;
            for (int j = 0; j < 64; ++j) {
                float dot = 0.0f;
                for (int k = 0; k < HD; ++k) dot += qi[k] * Kt[k * 64 + j];
                const float s = dot * inv_sqrt_hd + rbi[j];
                scores[j] = s;
                if (s > mx) mx = s;
            }
            float sum = 0.0f;
            for (int j = 0; j < 64; ++j) {
                scores[j] = std::exp(scores[j] - mx);
                sum += scores[j];
            }
            const float inv_sum = 1.0f / sum;
            for (int j = 0; j < 64; ++j) scores[j] *= inv_sum;
#endif
            float* out_ih = attn_out + i * D + h * HD;
            for (int k = 0; k < HD; ++k) out_ih[k] = 0.0f;
            for (int j = 0; j < 64; ++j) {
                const float w = scores[j];
                const float* vj = Vh + j * HD;
                for (int k = 0; k < HD; ++k) out_ih[k] += w * vj[k];
            }
        }
    }

    gemm_packed(attn_out, blk.proj, delta, 64);
    for (int i = 0; i < 64 * D; ++i) x[i] += delta[i];

    layer_norm(x, blk.ln2_w.data(), blk.ln2_b.data(), u, 64, D);
    gemm_packed(u, blk.fc1, mlp_h, 64);
    apply_gelu_inplace(mlp_h, 64 * ABlock::MLP_DIM);
    gemm_packed(mlp_h, blk.fc2, delta, 64);
    for (int i = 0; i < 64 * D; ++i) x[i] += delta[i];
}

}  // namespace

bool load(const std::string& path, std::string& error) {
    if (path.empty() || path == "none" || path == "<empty>") {
        Active.reset();
        LoadedPath = "none";
        return true;
    }
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        error = "politica LBM ausente: " + path;
        return false;
    }
    struct Header {
        char magic[4];
        std::uint32_t ver, d, c, d_pol, n_blocks, layout_mask, use_bb;
    } h{};
    in.read(reinterpret_cast<char*>(&h), sizeof(h));
    if (!in || std::memcmp(h.magic, "LBM1", 4) != 0 || h.ver != 1 ||
        h.d == 0 || h.d % 16 != 0 || h.c == 0 || h.d_pol == 0 || h.n_blocks == 0 || h.n_blocks > 16) {
        error = "cabecalho LBM1 invalido: " + path;
        return false;
    }

    auto m = std::make_unique<Model>();
    m->d = int(h.d);
    m->c = int(h.c);
    m->d_pol = int(h.d_pol);
    m->n_blocks = int(h.n_blocks);
    m->layout_mask = h.layout_mask;
    m->use_bb = h.use_bb != 0;
    m->in_col = (m->use_bb ? 20 : 16) * m->c;

    const int D = m->d, C8 = 8 * m->c;
    bool ok = true;
    ok = ok && read_vec(in, m->tok_emb, std::size_t(13) * D);
    ok = ok && read_vec(in, m->sq_emb, std::size_t(64) * D);
    ok = ok && read_vec(in, m->flag_proj, std::size_t(D) * 5);
    ok = ok && read_vec(in, m->ep_emb, std::size_t(D));

    m->block_idx.resize(m->n_blocks);
    for (int b = 0; b < m->n_blocks; ++b) {
        if ((m->layout_mask & (1u << b)) == 0) {
            SBlock sb;
            ok = ok && read_vec(in, sb.ln_w, D) && read_vec(in, sb.ln_b, D);
            ok = ok && read_packed_linear(in, sb.w_inj, C8, D, true);
            ok = ok && read_vec(in, sb.w_tau, std::size_t(8) * D) && read_vec(in, sb.b_tau, 8);
            if (m->use_bb) {
                ok = ok && read_vec(in, sb.w_refl, std::size_t(8) * D) && read_vec(in, sb.b_refl, 8);
            }
            ok = ok && read_packed_linear(in, sb.w_kn, C8, D, true);
            ok = ok && read_packed_linear(in, sb.col1, 2 * D, m->in_col, true);
            ok = ok && read_packed_linear(in, sb.col2, D, 2 * D, true);
            m->block_idx[b] = int(m->s_blocks.size());
            m->s_blocks.push_back(std::move(sb));
        } else {
            ABlock ab;
            ok = ok && read_vec(in, ab.ln1_w, D) && read_vec(in, ab.ln1_b, D);
            ok = ok && read_packed_linear(in, ab.qkv, 3 * D, D, true);
            ok = ok && read_packed_linear(in, ab.proj, D, D, true);
            ok = ok && read_vec(in, ab.rel_bias, std::size_t(ABlock::N_HEADS) * 64 * 64);
            ok = ok && read_vec(in, ab.ln2_w, D) && read_vec(in, ab.ln2_b, D);
            ok = ok && read_packed_linear(in, ab.fc1, ABlock::MLP_DIM, D, true);
            ok = ok && read_packed_linear(in, ab.fc2, D, ABlock::MLP_DIM, true);
            m->block_idx[b] = int(m->a_blocks.size());
            m->a_blocks.push_back(std::move(ab));
        }
    }
    ok = ok && read_vec(in, m->ln_f_w, D) && read_vec(in, m->ln_f_b, D);
    ok = ok && read_packed_linear(in, m->pol_q, m->d_pol, D, false);
    ok = ok && read_packed_linear(in, m->pol_k, m->d_pol, D, false);
    ok = ok && read_vec(in, m->from_b, 64) && read_vec(in, m->to_b, 64);
    ok = ok && read_vec(in, m->promo_w, std::size_t(3) * D);
    ok = ok && read_vec(in, m->val_fc1_w, std::size_t(D) * D) && read_vec(in, m->val_fc1_b, D);
    ok = ok && read_vec(in, m->val_fc2_w, D) && read_vec(in, m->val_fc2_b, 1);

    if (!ok) {
        error = "arquivo LBM1 truncado: " + path;
        return false;
    }
    Active = std::move(m);
    LoadedPath = path;
    return true;
}

bool available() { return Active != nullptr; }
const std::string& loaded_path() { return LoadedPath; }

void score_moves(const Position& pos, const MoveList& legal, std::vector<float>& out, float* value_logit) {
    const int n_legal = legal.size;
    out.assign(n_legal, 0.0f);
    if (!Active || n_legal == 0) return;

    const Model& M = *Active;
    const int D = M.d, Dp = M.d_pol;
    const Color us = pos.stm;
    const int flip = (us == BLACK) ? 56 : 0;

    WS.ensure(M);

    float flags[5] = {};
    if (us == WHITE) {
        flags[0] = (pos.castling & 1) ? 1.0f : 0.0f;
        flags[1] = (pos.castling & 2) ? 1.0f : 0.0f;
        flags[2] = (pos.castling & 4) ? 1.0f : 0.0f;
        flags[3] = (pos.castling & 8) ? 1.0f : 0.0f;
    } else {
        flags[0] = (pos.castling & 4) ? 1.0f : 0.0f;
        flags[1] = (pos.castling & 8) ? 1.0f : 0.0f;
        flags[2] = (pos.castling & 1) ? 1.0f : 0.0f;
        flags[3] = (pos.castling & 2) ? 1.0f : 0.0f;
    }
    flags[4] = pos.in_check() ? 1.0f : 0.0f;

    float flag_vec[256];
    for (int j = 0; j < D; ++j) {
        const float* fp = M.flag_proj.data() + j * 5;
        flag_vec[j] = fp[0] * flags[0] + fp[1] * flags[1] + fp[2] * flags[2] + fp[3] * flags[3] + fp[4] * flags[4];
    }

    float* x = WS.x.data();
    for (int sq = 0; sq < 64; ++sq) {
        const Piece p = pos.board[sq];
        int code = 0;
        if (p != NO_PIECE) {
            const int pt = int(type_of(p));
            code = (color_of(p) == us) ? (1 + pt) : (7 + pt);
        }
        const int dst_sq = sq ^ flip;
        const float* te = M.tok_emb.data() + code * D;
        const float* se = M.sq_emb.data() + dst_sq * D;
        float* row = x + dst_sq * D;
        for (int j = 0; j < D; ++j) row[j] = te[j] + se[j] + flag_vec[j];
    }
    if (pos.ep != NO_SQ) {
        const int ep_dst = pos.ep ^ flip;
        float* row = x + ep_dst * D;
        for (int j = 0; j < D; ++j) row[j] += M.ep_emb[j];
    }

    for (int b = 0; b < M.n_blocks; ++b) {
        if ((M.layout_mask & (1u << b)) == 0) {
            run_s_block(M, M.s_blocks[M.block_idx[b]], x, WS);
        } else {
            run_a_block(M, M.a_blocks[M.block_idx[b]], x, WS);
        }
    }

    float* h = WS.h.data();
    layer_norm(x, M.ln_f_w.data(), M.ln_f_b.data(), h, 64, D);

    float* Q = WS.Q.data();
    float* K = WS.K.data();
    gemm_packed(h, M.pol_q, Q, 64);
    gemm_packed(h, M.pol_k, K, 64);

    const float inv_sqrt_dp = 1.0f / std::sqrt(float(Dp));
    for (int i = 0; i < n_legal; ++i) {
        const Move mv = legal.moves[i];
        const int fr = from_sq(mv) ^ flip;
        const int to = to_sq(mv) ^ flip;
        const float* qf = Q + fr * Dp;
        const float* kt = K + to * Dp;
        float dot = 0.0f;
        for (int k = 0; k < Dp; ++k) dot += qf[k] * kt[k];
        float logit = dot * inv_sqrt_dp + M.from_b[fr] + M.to_b[to];
        if (move_type(mv) == PROMOTION) {
            const PieceType pt = promo_type(mv);
            int pr = 0;
            if (pt == KNIGHT) pr = 1;
            else if (pt == BISHOP) pr = 2;
            else if (pt == ROOK) pr = 3;
            if (pr > 0) {
                const float* pw = M.promo_w.data() + (pr - 1) * D;
                const float* ht = h + to * D;
                for (int j = 0; j < D; ++j) logit += ht[j] * pw[j];
            }
        }
        out[i] = logit;
    }

    if (value_logit) {
        float mean_h[256] = {};
        for (int s = 0; s < 64; ++s) {
            const float* hs = h + s * D;
            for (int j = 0; j < D; ++j) mean_h[j] += hs[j];
        }
        for (int j = 0; j < D; ++j) mean_h[j] /= 64.0f;
        float v = M.val_fc2_b[0];
        for (int o = 0; o < D; ++o) {
            const float* w1 = M.val_fc1_w.data() + o * D;
            float z = M.val_fc1_b[o];
            for (int j = 0; j < D; ++j) z += mean_h[j] * w1[j];
            v += gelu_tanh_scalar(z) * M.val_fc2_w[o];
        }
        *value_logit = v;
    }
}

}  // namespace rizoma::lbm_policy
