// Conexo 3.0 • SPDX-License-Identifier: GPL-3.0-or-later
#include "nnue.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#if defined(__AVX512BW__) || defined(__AVX2__)
#include <immintrin.h>
#endif
#include <memory>

#include "position.h"

namespace rizoma::nnue {

const Network* Net = nullptr;

namespace {

std::unique_ptr<Network> Storage;
std::string LoadedPath = "none";

struct HeaderV1 {
    char magic[4];  // "RZNN"
    std::uint32_t version, inputs, hidden, qa, qb, scale;
};

struct HeaderV2 {
    char magic[4];  // "CNX2"
    std::uint32_t version, pos_inputs, rel_inputs, h_pos, h_rel, buckets, qa, qb, scale;
};

struct HeaderV3 {
    char magic[4];  // "CNX3"
    std::uint32_t version, pos_inputs, rel_inputs, h_pos, h_rel, buckets, pol_dim, qa, qb, scale;
};

struct HeaderV4 {
    char magic[4];  // "CNX4"
    std::uint32_t version, pos_inputs, h1, l2, l3, buckets, qa, qw, scale;
};

void compute_rel_acc(const cnx2::RelMask& mask, std::int16_t* __restrict out) {
    const int HR = Net->rel_hidden;
    const std::int16_t* rel_w = Net->rel_w.data();
    std::memcpy(out, Net->rel_b.data(), std::size_t(HR) * sizeof(std::int16_t));
#if defined(__AVX512BW__)
    if (HR == 64) {
        __m512i v0 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(out));
        __m512i v1 = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(out + 32));
        for (int w = 0; w < cnx2::REL_INPUTS / 64; ++w) {
            U64 bits = mask.words[w];
            while (bits) {
                const int idx = w * 64 + pop_lsb(bits);
                const std::int16_t* row = rel_w + idx * 64;
                v0 = _mm512_add_epi16(v0, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(row)));
                v1 = _mm512_add_epi16(v1, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(row + 32)));
            }
        }
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(out), v0);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(out + 32), v1);
        return;
    }
#endif
    for (int w = 0; w < cnx2::REL_INPUTS / 64; ++w) {
        U64 bits = mask.words[w];
        while (bits) {
            const int idx = w * 64 + pop_lsb(bits);
            const std::int16_t* row = rel_w + idx * HR;
            for (int i = 0; i < HR; ++i) out[i] = std::int16_t(out[i] + row[i]);
        }
    }
}

int eval_v1_vec(const Accumulator& a, Color stm) {
    const int H = Net->hidden;
    const std::int16_t* out_w = Net->out_val_w.data();
    const std::int32_t out_b = Net->out_val_b[0];
#if defined(__AVX512BW__)
    const __m512i zero = _mm512_setzero_si512(), qa = _mm512_set1_epi16(std::int16_t(Net->qa));
    __m512i sum = _mm512_setzero_si512();
    for (int side = 0; side < 2; ++side) {
        const std::int16_t* acc = a.v[side == 0 ? stm : ~stm];
        const std::int16_t* w = out_w + side * H;
        for (int i = 0; i < H; i += 32) {
            __m512i v = _mm512_load_si512(reinterpret_cast<const __m512i*>(acc + i));
            v = _mm512_min_epi16(_mm512_max_epi16(v, zero), qa);
            const __m512i wv = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(w + i));
            sum = _mm512_add_epi32(sum, _mm512_madd_epi16(v, wv));
        }
    }
    alignas(64) std::int32_t lanes[16];
    _mm512_store_si512(reinterpret_cast<__m512i*>(lanes), sum);
    std::int64_t total = 0;
    for (int k = 0; k < 16; ++k) total += lanes[k];
    return int((total + out_b) * Net->scale / (std::int64_t(Net->qa) * Net->qb));
#elif defined(__AVX2__)
    const __m256i zero = _mm256_setzero_si256(), qa = _mm256_set1_epi16(std::int16_t(Net->qa));
    __m256i sum = _mm256_setzero_si256();
    for (int side = 0; side < 2; ++side) {
        const std::int16_t* acc = a.v[side == 0 ? stm : ~stm];
        const std::int16_t* w = out_w + side * H;
        for (int i = 0; i < H; i += 16) {
            __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc + i));
            v = _mm256_min_epi16(_mm256_max_epi16(v, zero), qa);
            const __m256i wv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + i));
            sum = _mm256_add_epi32(sum, _mm256_madd_epi16(v, wv));
        }
    }
    alignas(32) std::int32_t lanes[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), sum);
    std::int64_t total = 0;
    for (int k = 0; k < 8; ++k) total += lanes[k];
    return int((total + out_b) * Net->scale / (std::int64_t(Net->qa) * Net->qb));
#else
    std::int64_t total = 0;
    for (int side = 0; side < 2; ++side) {
        const std::int16_t* acc = a.v[side == 0 ? stm : ~stm];
        const std::int16_t* w = out_w + side * H;
        for (int i = 0; i < H; ++i) {
            const std::int32_t c = acc[i] < 0 ? 0 : (acc[i] > Net->qa ? Net->qa : acc[i]);
            total += c * w[i];
        }
    }
    return int((total + out_b) * Net->scale / (std::int64_t(Net->qa) * Net->qb));
#endif
}

EvalOut eval_v2_vec(const Accumulator& a, const Position& pos) {
    const int HP = Net->hidden;
    const int HR = Net->rel_hidden;
    const int stride = 2 * HP + 2 * HR;
    const int bucket = cnx2::output_bucket(pos.occupied);
    const Color stm = pos.stm;

    cnx2::RelMask masks[2];
    cnx2::extract_relational_masks(pos.board, pos.pieces_bb, pos.color_bb, pos.occupied,
                                   pos.king_sq(WHITE), pos.king_sq(BLACK), masks);
    alignas(64) std::int16_t rel_acc[2][MAX_REL_HIDDEN];
    compute_rel_acc(masks[stm], rel_acc[0]);
    compute_rel_acc(masks[~stm], rel_acc[1]);

    const std::int16_t* wv = Net->out_val_w.data() + bucket * stride;
    const std::int16_t* wu = Net->out_unc_w.data() + bucket * stride;
    const std::int32_t bv = Net->out_val_b[bucket];
    const std::int32_t bu = Net->out_unc_b[bucket];
    const std::int64_t denom = std::int64_t(Net->qa) * Net->qa * Net->qb;

#if defined(__AVX512BW__)
    const __m512i zero = _mm512_setzero_si512();
    const __m512i qa = _mm512_set1_epi16(std::int16_t(Net->qa));
    __m512i sum_v = _mm512_setzero_si512();
    __m512i sum_u = _mm512_setzero_si512();

    auto accum_block = [&](const std::int16_t* src, const std::int16_t* w_val, const std::int16_t* w_unc, int len) {
        for (int i = 0; i < len; i += 32) {
            __m512i v = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(src + i));
            v = _mm512_min_epi16(_mm512_max_epi16(v, zero), qa);
            const __m512i sq = _mm512_mullo_epi16(v, v);
            const __m512i mv = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(w_val + i));
            const __m512i mu = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(w_unc + i));
            sum_v = _mm512_add_epi32(sum_v, _mm512_madd_epi16(sq, mv));
            sum_u = _mm512_add_epi32(sum_u, _mm512_madd_epi16(sq, mu));
        }
    };

    accum_block(a.v[stm], wv, wu, HP);
    accum_block(a.v[~stm], wv + HP, wu + HP, HP);
    accum_block(rel_acc[0], wv + 2 * HP, wu + 2 * HP, HR);
    accum_block(rel_acc[1], wv + 2 * HP + HR, wu + 2 * HP + HR, HR);

    alignas(64) std::int32_t lv[16], lu[16];
    _mm512_store_si512(reinterpret_cast<__m512i*>(lv), sum_v);
    _mm512_store_si512(reinterpret_cast<__m512i*>(lu), sum_u);
    std::int64_t tv = 0, tu = 0;
    for (int k = 0; k < 16; ++k) {
        tv += lv[k];
        tu += lu[k];
    }
    const int cp = int((tv + bv) * Net->scale / denom);
    const int unc = std::clamp(int((tu + bu) * Net->scale / denom), 0, 1000);
    return {cp, unc};
#elif defined(__AVX2__)
    const __m256i zero = _mm256_setzero_si256();
    const __m256i qa = _mm256_set1_epi16(std::int16_t(Net->qa));
    __m256i sum_v = _mm256_setzero_si256();
    __m256i sum_u = _mm256_setzero_si256();

    auto accum_block = [&](const std::int16_t* src, const std::int16_t* w_val, const std::int16_t* w_unc, int len) {
        for (int i = 0; i < len; i += 16) {
            __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            v = _mm256_min_epi16(_mm256_max_epi16(v, zero), qa);
            const __m256i sq = _mm256_mullo_epi16(v, v);
            const __m256i mv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_val + i));
            const __m256i mu = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_unc + i));
            sum_v = _mm256_add_epi32(sum_v, _mm256_madd_epi16(sq, mv));
            sum_u = _mm256_add_epi32(sum_u, _mm256_madd_epi16(sq, mu));
        }
    };

    accum_block(a.v[stm], wv, wu, HP);
    accum_block(a.v[~stm], wv + HP, wu + HP, HP);
    accum_block(rel_acc[0], wv + 2 * HP, wu + 2 * HP, HR);
    accum_block(rel_acc[1], wv + 2 * HP + HR, wu + 2 * HP + HR, HR);

    alignas(32) std::int32_t lv[8], lu[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(lv), sum_v);
    _mm256_store_si256(reinterpret_cast<__m256i*>(lu), sum_u);
    std::int64_t tv = 0, tu = 0;
    for (int k = 0; k < 8; ++k) {
        tv += lv[k];
        tu += lu[k];
    }
    const int cp = int((tv + bv) * Net->scale / denom);
    const int unc = std::clamp(int((tu + bu) * Net->scale / denom), 0, 1000);
    return {cp, unc};
#else
    return evaluate_scalar(a, pos);
#endif
}

// Ultra-fast positional-only SCReLU evaluation for CNX3 qsearch (zero bitboard extraction!).
int eval_v3_fast_vec(const Accumulator& a, const Position& pos) {
    const int HP = Net->hidden;
    const int bucket = cnx2::output_bucket(pos.occupied);
    const Color stm = pos.stm;
    const std::int16_t* wf = Net->out_fast_w.data() + bucket * (2 * HP);
    const std::int32_t bf = Net->out_fast_b[bucket];
    const std::int64_t denom = std::int64_t(Net->qa) * Net->qa * Net->qb;

#if defined(__AVX512BW__)
    const __m512i zero = _mm512_setzero_si512();
    const __m512i qa = _mm512_set1_epi16(std::int16_t(Net->qa));
    __m512i sum = _mm512_setzero_si512();
    for (int side = 0; side < 2; ++side) {
        const std::int16_t* src = a.v[side == 0 ? stm : ~stm];
        const std::int16_t* w = wf + side * HP;
        for (int i = 0; i < HP; i += 32) {
            __m512i v = _mm512_load_si512(reinterpret_cast<const __m512i*>(src + i));
            v = _mm512_min_epi16(_mm512_max_epi16(v, zero), qa);
            const __m512i sq = _mm512_mullo_epi16(v, v);
            sum = _mm512_add_epi32(sum, _mm512_madd_epi16(sq, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(w + i))));
        }
    }
    alignas(64) std::int32_t lv[16];
    _mm512_store_si512(reinterpret_cast<__m512i*>(lv), sum);
    std::int64_t tv = 0;
    for (int k = 0; k < 16; ++k) tv += lv[k];
    return int((tv + bf) * Net->scale / denom);
#elif defined(__AVX2__)
    const __m256i zero = _mm256_setzero_si256();
    const __m256i qa = _mm256_set1_epi16(std::int16_t(Net->qa));
    __m256i sum = _mm256_setzero_si256();
    for (int side = 0; side < 2; ++side) {
        const std::int16_t* src = a.v[side == 0 ? stm : ~stm];
        const std::int16_t* w = wf + side * HP;
        for (int i = 0; i < HP; i += 16) {
            __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            v = _mm256_min_epi16(_mm256_max_epi16(v, zero), qa);
            const __m256i sq = _mm256_mullo_epi16(v, v);
            sum = _mm256_add_epi32(sum, _mm256_madd_epi16(sq, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + i))));
        }
    }
    alignas(32) std::int32_t lv[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(lv), sum);
    std::int64_t tv = 0;
    for (int k = 0; k < 8; ++k) tv += lv[k];
    return int((tv + bf) * Net->scale / denom);
#else
    return evaluate_fast_scalar(a, pos);
#endif
}

// CNX4 Deep AVX-512 VNNI evaluation: Pairwise 512x2 -> 512 uint8 -> L2(32) SCReLU -> L3(32) CReLU -> 1 + Skip.
int eval_v4_scalar(const Accumulator& a, const Position& pos) {
    const int H = Net->hidden;       // 512
    const int half = H / 2;          // 256
    const int l1_out = 2 * half;     // 512
    const int bucket = cnx2::output_bucket(pos.occupied);
    const Color stm = pos.stm;

    std::uint8_t u1[MAX_HIDDEN];
    for (int side = 0; side < 2; ++side) {
        const std::int16_t* acc = a.v[side == 0 ? stm : ~stm];
        for (int i = 0; i < half; ++i) {
            const int lo = acc[i] < 0 ? 0 : (acc[i] > QA_V4 ? QA_V4 : acc[i]);
            const int hi = acc[i + half] < 0 ? 0 : (acc[i + half] > QA_V4 ? QA_V4 : acc[i + half]);
            u1[side * half + i] = std::uint8_t((lo * hi) >> 7);
        }
    }

    // L2: 512 -> 32, weights packed as [k4][j][4]
    const std::int8_t* w2 = Net->l2_w.data() + std::size_t(bucket) * l1_out * L2_V4;
    const std::int32_t* b2 = Net->l2_b.data() + bucket * L2_V4;
    std::int32_t z2[L2_V4];
    std::memcpy(z2, b2, sizeof(z2));
    for (int k4 = 0; k4 < l1_out / 4; ++k4) {
        const std::uint8_t* uk = u1 + k4 * 4;
        const std::int8_t* wk = w2 + k4 * (L2_V4 * 4);
        for (int j = 0; j < L2_V4; ++j) {
            const std::int8_t* wj = wk + j * 4;
            z2[j] += int(uk[0]) * int(wj[0]) + int(uk[1]) * int(wj[1]) +
                     int(uk[2]) * int(wj[2]) + int(uk[3]) * int(wj[3]);
        }
    }
    const std::int32_t skip = z2[L2_V4 - 1];
    std::uint8_t u2[L2_V4];
    for (int j = 0; j < L2_V4; ++j) {
        const int t = z2[j] <= 0 ? 0 : std::min(z2[j] >> 6, QA_V4);
        u2[j] = std::uint8_t((t * t) >> 7);
    }

    // L3: 32 -> 32, weights packed as [k4][j][4]
    const std::int8_t* w3 = Net->l3_w.data() + std::size_t(bucket) * L2_V4 * L3_V4;
    const std::int32_t* b3 = Net->l3_b.data() + bucket * L3_V4;
    std::int32_t z3[L3_V4];
    std::memcpy(z3, b3, sizeof(z3));
    for (int k4 = 0; k4 < L2_V4 / 4; ++k4) {
        const std::uint8_t* uk = u2 + k4 * 4;
        const std::int8_t* wk = w3 + k4 * (L3_V4 * 4);
        for (int j = 0; j < L3_V4; ++j) {
            const std::int8_t* wj = wk + j * 4;
            z3[j] += int(uk[0]) * int(wj[0]) + int(uk[1]) * int(wj[1]) +
                     int(uk[2]) * int(wj[2]) + int(uk[3]) * int(wj[3]);
        }
    }
    std::uint8_t u3[L3_V4];
    for (int j = 0; j < L3_V4; ++j) {
        u3[j] = std::uint8_t(z3[j] <= 0 ? 0 : std::min(z3[j] >> 6, QA_V4));
    }

    // L4: 32 -> 1 + skip
    const std::int8_t* w4 = Net->l4_w.data() + bucket * L3_V4;
    std::int32_t out = Net->l4_b[bucket] + skip;
    for (int j = 0; j < L3_V4; ++j) out += int(u3[j]) * int(w4[j]);
    return int((std::int64_t(out) * Net->scale) / (126 * QW_V4));
}

#if defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__AVX512VL__)
struct alignas(16) NnzEntry {
    std::uint16_t idx[8];
};

const std::array<NnzEntry, 256>& nnz_table() {
    static const auto tbl = []() {
        std::array<NnzEntry, 256> t{};
        for (int m = 0; m < 256; ++m) {
            int c = 0;
            for (int b = 0; b < 8; ++b)
                if (m & (1 << b)) t[m].idx[c++] = std::uint16_t(b);
            while (c < 8) t[m].idx[c++] = 0;
        }
        return t;
    }();
    return tbl;
}
#endif

int eval_v4_vec(const Accumulator& a, const Position& pos) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__AVX512VL__)
    const int H = Net->hidden;
    const int half = H / 2;
    const int l1_out = 2 * half;
    const int bucket = cnx2::output_bucket(pos.occupied);
    const Color stm = pos.stm;

    alignas(64) std::uint8_t u1[MAX_HIDDEN];
    alignas(64) std::uint16_t nnz_idx[MAX_HIDDEN / 4 + 8];
    const __m512i zero = _mm512_setzero_si512();
    const __m256i zero256 = _mm256_setzero_si256();
    const __m512i qa = _mm512_set1_epi16(QA_V4);
    const auto& tbl = nnz_table();
    int nnz_count = 0;
    __m128i base_v = _mm_setzero_si128();
    const __m128i inc8 = _mm_set1_epi16(8);

    for (int side = 0; side < 2; ++side) {
        const std::int16_t* acc = a.v[side == 0 ? stm : ~stm];
        std::uint8_t* dst = u1 + side * half;
        for (int i = 0; i < half; i += 32) {
            __m512i lo = _mm512_load_si512(reinterpret_cast<const __m512i*>(acc + i));
            __m512i hi = _mm512_load_si512(reinterpret_cast<const __m512i*>(acc + half + i));
            lo = _mm512_min_epi16(_mm512_max_epi16(lo, zero), qa);
            hi = _mm512_min_epi16(_mm512_max_epi16(hi, zero), qa);
            const __m512i prod = _mm512_srli_epi16(_mm512_mullo_epi16(lo, hi), 7);
            const __m256i p8 = _mm512_cvtepi16_epi8(prod);
            _mm256_store_si256(reinterpret_cast<__m256i*>(dst + i), p8);
            const unsigned nz = unsigned(_mm256_cmpneq_epi32_mask(p8, zero256));
            const __m128i idxs = _mm_add_epi16(base_v, _mm_load_si128(reinterpret_cast<const __m128i*>(tbl[nz].idx)));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(nnz_idx + nnz_count), idxs);
            nnz_count += __builtin_popcount(nz);
            base_v = _mm_add_epi16(base_v, inc8);
        }
    }

    // L2 Esparsa (NNZ): pula quads 4-byte nulos via tabela de 256 entradas + 4 acumuladores VNNI
    const std::int8_t* w2 = Net->l2_w.data() + std::size_t(bucket) * l1_out * L2_V4;
    const std::int32_t* b2 = Net->l2_b.data() + bucket * L2_V4;
    __m512i acc0 = _mm512_load_si512(reinterpret_cast<const __m512i*>(b2));
    __m512i acc1 = _mm512_load_si512(reinterpret_cast<const __m512i*>(b2 + 16));
    __m512i acc0b = zero;
    __m512i acc1b = zero;
    const auto* u1_32 = reinterpret_cast<const std::int32_t*>(u1);
    int n = 0;
    for (; n + 1 < nnz_count; n += 2) {
        const int k0 = nnz_idx[n];
        const int k1 = nnz_idx[n + 1];
        const __m512i u0 = _mm512_set1_epi32(u1_32[k0]);
        const __m512i u1v = _mm512_set1_epi32(u1_32[k1]);
        const std::int8_t* wk0 = w2 + std::size_t(k0) * 128;
        const std::int8_t* wk1 = w2 + std::size_t(k1) * 128;
        acc0  = _mm512_dpbusd_epi32(acc0,  u0,  _mm512_load_si512(reinterpret_cast<const __m512i*>(wk0)));
        acc1  = _mm512_dpbusd_epi32(acc1,  u0,  _mm512_load_si512(reinterpret_cast<const __m512i*>(wk0 + 64)));
        acc0b = _mm512_dpbusd_epi32(acc0b, u1v, _mm512_load_si512(reinterpret_cast<const __m512i*>(wk1)));
        acc1b = _mm512_dpbusd_epi32(acc1b, u1v, _mm512_load_si512(reinterpret_cast<const __m512i*>(wk1 + 64)));
    }
    if (n < nnz_count) {
        const int k0 = nnz_idx[n];
        const __m512i u0 = _mm512_set1_epi32(u1_32[k0]);
        const std::int8_t* wk0 = w2 + std::size_t(k0) * 128;
        acc0 = _mm512_dpbusd_epi32(acc0, u0, _mm512_load_si512(reinterpret_cast<const __m512i*>(wk0)));
        acc1 = _mm512_dpbusd_epi32(acc1, u0, _mm512_load_si512(reinterpret_cast<const __m512i*>(wk0 + 64)));
    }
    acc0 = _mm512_add_epi32(acc0, acc0b);
    acc1 = _mm512_add_epi32(acc1, acc1b);
    const std::int32_t skip = _mm_extract_epi32(_mm512_extracti32x4_epi32(acc1, 3), 3);

    // SCReLU on L2: clamp(z2 >> 6, 0, 127)^2 >> 7 -> uint8[32]
    const __m512i qa32 = _mm512_set1_epi32(QA_V4);
    const __m512i t0 = _mm512_min_epi32(_mm512_max_epi32(_mm512_srai_epi32(acc0, 6), zero), qa32);
    const __m512i t1 = _mm512_min_epi32(_mm512_max_epi32(_mm512_srai_epi32(acc1, 6), zero), qa32);
    const __m512i s0 = _mm512_srli_epi32(_mm512_mullo_epi32(t0, t0), 7);
    const __m512i s1 = _mm512_srli_epi32(_mm512_mullo_epi32(t1, t1), 7);
    alignas(32) std::uint8_t u2[L2_V4];
    _mm_store_si128(reinterpret_cast<__m128i*>(u2), _mm512_cvtepi32_epi8(s0));
    _mm_store_si128(reinterpret_cast<__m128i*>(u2 + 16), _mm512_cvtepi32_epi8(s1));

    // L3: 32 -> 32 via AVX-512 VNNI vpdpbusd (2x unrolled, 4 acumuladores)
    const std::int8_t* w3 = Net->l3_w.data() + std::size_t(bucket) * L2_V4 * L3_V4;
    const std::int32_t* b3 = Net->l3_b.data() + bucket * L3_V4;
    __m512i c0 = _mm512_load_si512(reinterpret_cast<const __m512i*>(b3));
    __m512i c1 = _mm512_load_si512(reinterpret_cast<const __m512i*>(b3 + 16));
    __m512i c0b = zero;
    __m512i c1b = zero;
    const auto* u2_32 = reinterpret_cast<const std::int32_t*>(u2);
    for (int k4 = 0; k4 < L2_V4 / 4; k4 += 2) {
        const __m512i u4a = _mm512_set1_epi32(u2_32[k4]);
        const __m512i u4b = _mm512_set1_epi32(u2_32[k4 + 1]);
        const std::int8_t* wk = w3 + k4 * 128;
        c0  = _mm512_dpbusd_epi32(c0,  u4a, _mm512_load_si512(reinterpret_cast<const __m512i*>(wk)));
        c1  = _mm512_dpbusd_epi32(c1,  u4a, _mm512_load_si512(reinterpret_cast<const __m512i*>(wk + 64)));
        c0b = _mm512_dpbusd_epi32(c0b, u4b, _mm512_load_si512(reinterpret_cast<const __m512i*>(wk + 128)));
        c1b = _mm512_dpbusd_epi32(c1b, u4b, _mm512_load_si512(reinterpret_cast<const __m512i*>(wk + 192)));
    }
    c0 = _mm512_add_epi32(c0, c0b);
    c1 = _mm512_add_epi32(c1, c1b);
    const __m512i r0 = _mm512_min_epi32(_mm512_max_epi32(_mm512_srai_epi32(c0, 6), zero), qa32);
    const __m512i r1 = _mm512_min_epi32(_mm512_max_epi32(_mm512_srai_epi32(c1, 6), zero), qa32);

    // L4: 32 -> 1 + skip em uma única instrução AVX2-VNNI (sem ida à stack!)
    const std::int8_t* w4 = Net->l4_w.data() + bucket * L3_V4;
    const __m256i u3_v = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm512_cvtepi32_epi8(r0)),
                                                 _mm512_cvtepi32_epi8(r1), 1);
    const __m256i w4_v = _mm256_load_si256(reinterpret_cast<const __m256i*>(w4));
    const __m256i d4 = _mm256_dpbusd_epi32(zero256, u3_v, w4_v);
    const __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(d4), _mm256_extracti128_si256(d4, 1));
    const __m128i s64 = _mm_add_epi32(s128, _mm_srli_si128(s128, 8));
    const __m128i s32 = _mm_add_epi32(s64, _mm_srli_si128(s64, 4));
    const std::int32_t out = Net->l4_b[bucket] + skip + _mm_cvtsi128_si32(s32);
    return int((std::int64_t(out) * Net->scale) / (126 * QW_V4));
#else
    return eval_v4_scalar(a, pos);
#endif
}

}  // namespace

const std::string& loaded_path() { return LoadedPath; }

bool load(const std::string& path, std::string& err) {
    if (path.empty() || path == "none" || path == "<empty>") {
        Net = nullptr;
        LoadedPath = "none";
        return true;
    }
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        err = "arquivo nao encontrado: " + path;
        return false;
    }
    char magic[4]{};
    in.read(magic, 4);
    if (!in) {
        err = "arquivo vazio: " + path;
        return false;
    }
    in.seekg(0);

    if (std::memcmp(magic, "RZNN", 4) == 0) {
        HeaderV1 h{};
        in.read(reinterpret_cast<char*>(&h), sizeof(h));
        if (!in || h.version != 1 || h.inputs != INPUTS_V1 || h.hidden == 0 || h.hidden > MAX_HIDDEN ||
            h.hidden % 32 != 0 || h.qa != QA_V1 || h.qb != QB_V1 || h.scale != SCALE_V1) {
            err = "rede RZNN incompativel: " + path;
            return false;
        }
        const int H = int(h.hidden);
        auto net = std::make_unique<Network>();
        net->version = NetVersion::V1_RZNN;
        net->pos_inputs = INPUTS_V1;
        net->hidden = H;
        net->buckets = 1;
        net->qa = int(h.qa);
        net->qb = int(h.qb);
        net->scale = int(h.scale);
        net->ft_w.resize(std::size_t(INPUTS_V1) * H);
        net->ft_b.resize(std::size_t(H));
        net->out_val_w.resize(std::size_t(2) * H);
        net->out_val_b.resize(1);
        in.read(reinterpret_cast<char*>(net->ft_w.data()), std::streamsize(net->ft_w.size() * 2));
        in.read(reinterpret_cast<char*>(net->ft_b.data()), std::streamsize(net->ft_b.size() * 2));
        in.read(reinterpret_cast<char*>(net->out_val_w.data()), std::streamsize(net->out_val_w.size() * 2));
        in.read(reinterpret_cast<char*>(net->out_val_b.data()), sizeof(std::int32_t));
        if (!in) {
            err = "arquivo RZNN truncado: " + path;
            return false;
        }
        Net = nullptr;
        Storage = std::move(net);
        Net = Storage.get();
        LoadedPath = path;
        return true;
    }

    if (std::memcmp(magic, "CNX2", 4) == 0) {
        HeaderV2 h{};
        in.read(reinterpret_cast<char*>(&h), sizeof(h));
        if (!in || h.version != 2 || h.pos_inputs != cnx2::POS_INPUTS || h.rel_inputs != cnx2::REL_INPUTS ||
            h.h_pos == 0 || h.h_pos > MAX_HIDDEN || h.h_pos % 32 != 0 || h.h_rel == 0 ||
            h.h_rel > MAX_REL_HIDDEN || h.h_rel % 32 != 0 || h.buckets != cnx2::OUTPUT_BUCKETS ||
            h.qa != QA_V2 || h.qb != QB_V2 || h.scale != SCALE_V2) {
            err = "rede CNX2 incompativel: " + path;
            return false;
        }
        const int HP = int(h.h_pos), HR = int(h.h_rel), B = int(h.buckets);
        const std::size_t out_stride = std::size_t(2 * HP + 2 * HR);
        auto net = std::make_unique<Network>();
        net->version = NetVersion::V2_CNX2;
        net->pos_inputs = int(h.pos_inputs);
        net->rel_inputs = int(h.rel_inputs);
        net->hidden = HP;
        net->rel_hidden = HR;
        net->buckets = B;
        net->qa = int(h.qa);
        net->qb = int(h.qb);
        net->scale = int(h.scale);
        net->ft_w.resize(std::size_t(h.pos_inputs) * HP);
        net->ft_b.resize(std::size_t(HP));
        net->rel_w.resize(std::size_t(h.rel_inputs) * HR);
        net->rel_b.resize(std::size_t(HR));
        net->out_val_w.resize(std::size_t(B) * out_stride);
        net->out_val_b.resize(std::size_t(B));
        net->out_unc_w.resize(std::size_t(B) * out_stride);
        net->out_unc_b.resize(std::size_t(B));
        in.read(reinterpret_cast<char*>(net->ft_w.data()), std::streamsize(net->ft_w.size() * 2));
        in.read(reinterpret_cast<char*>(net->ft_b.data()), std::streamsize(net->ft_b.size() * 2));
        in.read(reinterpret_cast<char*>(net->rel_w.data()), std::streamsize(net->rel_w.size() * 2));
        in.read(reinterpret_cast<char*>(net->rel_b.data()), std::streamsize(net->rel_b.size() * 2));
        in.read(reinterpret_cast<char*>(net->out_val_w.data()), std::streamsize(net->out_val_w.size() * 2));
        in.read(reinterpret_cast<char*>(net->out_val_b.data()), std::streamsize(net->out_val_b.size() * 4));
        in.read(reinterpret_cast<char*>(net->out_unc_w.data()), std::streamsize(net->out_unc_w.size() * 2));
        in.read(reinterpret_cast<char*>(net->out_unc_b.data()), std::streamsize(net->out_unc_b.size() * 4));
        if (!in) {
            err = "arquivo CNX2 truncado: " + path;
            return false;
        }
        Net = nullptr;
        Storage = std::move(net);
        Net = Storage.get();
        LoadedPath = path;
        return true;
    }

    if (std::memcmp(magic, "CNX3", 4) == 0) {
        HeaderV3 h{};
        in.read(reinterpret_cast<char*>(&h), sizeof(h));
        if (!in || h.version != 3 || h.pos_inputs != cnx2::POS_INPUTS || h.rel_inputs != cnx2::REL_INPUTS ||
            h.h_pos == 0 || h.h_pos > MAX_HIDDEN || h.h_pos % 32 != 0 || h.h_rel == 0 ||
            h.h_rel > MAX_REL_HIDDEN || h.h_rel % 32 != 0 || h.buckets != cnx2::OUTPUT_BUCKETS ||
            h.pol_dim != POL_DIM || h.qa != QA_V2 || h.qb != QB_V2 || h.scale != SCALE_V2) {
            err = "rede CNX3 incompativel: " + path;
            return false;
        }
        const int HP = int(h.h_pos), HR = int(h.h_rel), B = int(h.buckets), PD = int(h.pol_dim);
        const std::size_t out_stride = std::size_t(2 * HP + 2 * HR);
        auto net = std::make_unique<Network>();
        net->version = NetVersion::V3_CNX3;
        net->pos_inputs = int(h.pos_inputs);
        net->rel_inputs = int(h.rel_inputs);
        net->hidden = HP;
        net->rel_hidden = HR;
        net->buckets = B;
        net->pol_dim = PD;
        net->qa = int(h.qa);
        net->qb = int(h.qb);
        net->scale = int(h.scale);
        net->ft_w.resize(std::size_t(h.pos_inputs) * HP);
        net->ft_b.resize(std::size_t(HP));
        net->rel_w.resize(std::size_t(h.rel_inputs) * HR);
        net->rel_b.resize(std::size_t(HR));
        net->out_fast_w.resize(std::size_t(B) * 2 * HP);
        net->out_fast_b.resize(std::size_t(B));
        net->out_val_w.resize(std::size_t(B) * out_stride);
        net->out_val_b.resize(std::size_t(B));
        net->out_unc_w.resize(std::size_t(B) * out_stride);
        net->out_unc_b.resize(std::size_t(B));
        net->pol_ctx_w.resize(std::size_t(PD) * 2 * HP);
        net->pol_ctx_b.resize(std::size_t(PD));
        net->pol_from.resize(std::size_t(64) * PD);
        net->pol_to.resize(std::size_t(64) * PD);
        net->pol_bf.resize(64);
        net->pol_bt.resize(64);

        in.read(reinterpret_cast<char*>(net->ft_w.data()), std::streamsize(net->ft_w.size() * 2));
        in.read(reinterpret_cast<char*>(net->ft_b.data()), std::streamsize(net->ft_b.size() * 2));
        in.read(reinterpret_cast<char*>(net->rel_w.data()), std::streamsize(net->rel_w.size() * 2));
        in.read(reinterpret_cast<char*>(net->rel_b.data()), std::streamsize(net->rel_b.size() * 2));
        in.read(reinterpret_cast<char*>(net->out_fast_w.data()), std::streamsize(net->out_fast_w.size() * 2));
        in.read(reinterpret_cast<char*>(net->out_fast_b.data()), std::streamsize(net->out_fast_b.size() * 4));
        in.read(reinterpret_cast<char*>(net->out_val_w.data()), std::streamsize(net->out_val_w.size() * 2));
        in.read(reinterpret_cast<char*>(net->out_val_b.data()), std::streamsize(net->out_val_b.size() * 4));
        in.read(reinterpret_cast<char*>(net->out_unc_w.data()), std::streamsize(net->out_unc_w.size() * 2));
        in.read(reinterpret_cast<char*>(net->out_unc_b.data()), std::streamsize(net->out_unc_b.size() * 4));
        in.read(reinterpret_cast<char*>(net->pol_ctx_w.data()), std::streamsize(net->pol_ctx_w.size() * 2));
        in.read(reinterpret_cast<char*>(net->pol_ctx_b.data()), std::streamsize(net->pol_ctx_b.size() * 4));
        in.read(reinterpret_cast<char*>(net->pol_from.data()), std::streamsize(net->pol_from.size() * 4));
        in.read(reinterpret_cast<char*>(net->pol_to.data()), std::streamsize(net->pol_to.size() * 4));
        in.read(reinterpret_cast<char*>(net->pol_bf.data()), std::streamsize(net->pol_bf.size() * 4));
        in.read(reinterpret_cast<char*>(net->pol_bt.data()), std::streamsize(net->pol_bt.size() * 4));
        if (!in) {
            err = "arquivo CNX3 truncado: " + path;
            return false;
        }
        Net = nullptr;
        Storage = std::move(net);
        Net = Storage.get();
        LoadedPath = path;
        return true;
    }

    if (std::memcmp(magic, "CNX4", 4) == 0) {
        HeaderV4 h{};
        in.read(reinterpret_cast<char*>(&h), sizeof(h));
        if (!in || h.version != 4 || h.pos_inputs != cnx2::POS_INPUTS || h.h1 == 0 || h.h1 > MAX_HIDDEN ||
            h.h1 % 64 != 0 || h.l2 != L2_V4 || h.l3 != L3_V4 || h.buckets != cnx2::OUTPUT_BUCKETS ||
            h.qa != QA_V4 || h.qw != QW_V4 || h.scale != SCALE_V4) {
            err = "rede CNX4 incompativel: " + path;
            return false;
        }
        const int H1 = int(h.h1), B = int(h.buckets);
        auto net = std::make_unique<Network>();
        net->version = NetVersion::V4_CNX4;
        net->pos_inputs = int(h.pos_inputs);
        net->hidden = H1;
        net->buckets = B;
        net->qa = int(h.qa);
        net->qb = int(h.qw);
        net->scale = int(h.scale);
        net->ft_w.resize(std::size_t(h.pos_inputs) * H1);
        net->ft_b.resize(std::size_t(H1));
        net->l2_w.resize(std::size_t(B) * H1 * L2_V4);
        net->l2_b.resize(std::size_t(B) * L2_V4);
        net->l3_w.resize(std::size_t(B) * L2_V4 * L3_V4);
        net->l3_b.resize(std::size_t(B) * L3_V4);
        net->l4_w.resize(std::size_t(B) * L3_V4);
        net->l4_b.resize(std::size_t(B));
        in.read(reinterpret_cast<char*>(net->ft_w.data()), std::streamsize(net->ft_w.size() * 2));
        in.read(reinterpret_cast<char*>(net->ft_b.data()), std::streamsize(net->ft_b.size() * 2));
        in.read(reinterpret_cast<char*>(net->l2_w.data()), std::streamsize(net->l2_w.size()));
        in.read(reinterpret_cast<char*>(net->l2_b.data()), std::streamsize(net->l2_b.size() * 4));
        in.read(reinterpret_cast<char*>(net->l3_w.data()), std::streamsize(net->l3_w.size()));
        in.read(reinterpret_cast<char*>(net->l3_b.data()), std::streamsize(net->l3_b.size() * 4));
        in.read(reinterpret_cast<char*>(net->l4_w.data()), std::streamsize(net->l4_w.size()));
        in.read(reinterpret_cast<char*>(net->l4_b.data()), std::streamsize(net->l4_b.size() * 4));
        if (!in) {
            err = "arquivo CNX4 truncado: " + path;
            return false;
        }
        Net = nullptr;
        Storage = std::move(net);
        Net = Storage.get();
        LoadedPath = path;
        return true;
    }

    err = "formato desconhecido (esperado RZNN v1, CNX2 v2, CNX3 v3 ou CNX4 v4): " + path;
    return false;
}

void refresh_persp(Accumulator& a, Color persp, const Piece board[64], int ksq) {
    const int H = Net->hidden;
    std::int16_t* dst = a.v[persp];
    std::memcpy(dst, Net->ft_b.data(), std::size_t(H) * sizeof(std::int16_t));
    const std::int16_t* ft_w = Net->ft_w.data();
    for (int s = 0; s < 64; ++s) {
        if (board[s] == NO_PIECE) continue;
        const int f = pos_feature_active(persp, ksq, board[s], s);
        const std::int16_t* w = ft_w + f * H;
#if defined(__AVX512BW__)
        for (int i = 0; i < H; i += 32) {
            __m512i v = _mm512_load_si512(reinterpret_cast<const __m512i*>(dst + i));
            v = _mm512_add_epi16(v, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(w + i)));
            _mm512_store_si512(reinterpret_cast<__m512i*>(dst + i), v);
        }
#else
        for (int i = 0; i < H; ++i) dst[i] = std::int16_t(dst[i] + w[i]);
#endif
    }
}

void refresh(Accumulator& a, const Piece board[64], int wk_sq, int bk_sq) {
    refresh_persp(a, WHITE, board, wk_sq);
    refresh_persp(a, BLACK, board, bk_sq);
}

void finny_update_persp(Accumulator& dst, std::int16_t* cached_acc, Color persp, int ksq,
                        U64 cached_bb[12], const U64 cur_bb[12]) {
    const int H = Net->hidden;
    const std::int16_t* ft_w = Net->ft_w.data();
    for (int p = 0; p < 12; ++p) {
        const U64 diff = cached_bb[p] ^ cur_bb[p];
        if (!diff) continue;
        U64 added = diff & cur_bb[p];
        U64 removed = diff & cached_bb[p];
        while (added) {
            const int sq = pop_lsb(added);
            const std::int16_t* w = ft_w + pos_feature_active(persp, ksq, Piece(p), sq) * H;
#if defined(__AVX512BW__)
            for (int i = 0; i < H; i += 32) {
                __m512i v = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(cached_acc + i));
                v = _mm512_add_epi16(v, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(w + i)));
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(cached_acc + i), v);
            }
#else
            for (int i = 0; i < H; ++i) cached_acc[i] = std::int16_t(cached_acc[i] + w[i]);
#endif
        }
        while (removed) {
            const int sq = pop_lsb(removed);
            const std::int16_t* w = ft_w + pos_feature_active(persp, ksq, Piece(p), sq) * H;
#if defined(__AVX512BW__)
            for (int i = 0; i < H; i += 32) {
                __m512i v = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(cached_acc + i));
                v = _mm512_sub_epi16(v, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(w + i)));
                _mm512_storeu_si512(reinterpret_cast<__m512i*>(cached_acc + i), v);
            }
#else
            for (int i = 0; i < H; ++i) cached_acc[i] = std::int16_t(cached_acc[i] - w[i]);
#endif
        }
        cached_bb[p] = cur_bb[p];
    }
    std::memcpy(dst.v[persp], cached_acc, std::size_t(H) * sizeof(std::int16_t));
}

void update_persp(Accumulator& dst, const Accumulator& src, Color persp, int ksq, const Dirty& d) {
    if (d.n_add == 0 && d.n_sub == 0) {
        copy_persp(dst, src, persp);
        return;
    }
    const int H = Net->hidden;
    const std::int16_t* ft_w = Net->ft_w.data();
    std::int16_t* __restrict out = dst.v[persp];
    const std::int16_t* __restrict in = src.v[persp];

    const std::int16_t* a0 = d.n_add > 0 ? ft_w + pos_feature_active(persp, ksq, d.add_p[0], d.add_sq[0]) * H : nullptr;
    const std::int16_t* s0 = d.n_sub > 0 ? ft_w + pos_feature_active(persp, ksq, d.sub_p[0], d.sub_sq[0]) * H : nullptr;
#if defined(__AVX512BW__)
    if (d.n_add == 1 && d.n_sub == 1) {
        for (int i = 0; i < H; i += 64) {
            __m512i v0 = _mm512_load_si512(reinterpret_cast<const __m512i*>(in + i));
            __m512i v1 = _mm512_load_si512(reinterpret_cast<const __m512i*>(in + i + 32));
            v0 = _mm512_add_epi16(v0, _mm512_load_si512(reinterpret_cast<const __m512i*>(a0 + i)));
            v1 = _mm512_add_epi16(v1, _mm512_load_si512(reinterpret_cast<const __m512i*>(a0 + i + 32)));
            v0 = _mm512_sub_epi16(v0, _mm512_load_si512(reinterpret_cast<const __m512i*>(s0 + i)));
            v1 = _mm512_sub_epi16(v1, _mm512_load_si512(reinterpret_cast<const __m512i*>(s0 + i + 32)));
            _mm512_store_si512(reinterpret_cast<__m512i*>(out + i), v0);
            _mm512_store_si512(reinterpret_cast<__m512i*>(out + i + 32), v1);
        }
    } else if (d.n_add == 1 && d.n_sub == 2) {
        const std::int16_t* s1 = ft_w + pos_feature_active(persp, ksq, d.sub_p[1], d.sub_sq[1]) * H;
        for (int i = 0; i < H; i += 64) {
            __m512i v0 = _mm512_load_si512(reinterpret_cast<const __m512i*>(in + i));
            __m512i v1 = _mm512_load_si512(reinterpret_cast<const __m512i*>(in + i + 32));
            v0 = _mm512_add_epi16(v0, _mm512_load_si512(reinterpret_cast<const __m512i*>(a0 + i)));
            v1 = _mm512_add_epi16(v1, _mm512_load_si512(reinterpret_cast<const __m512i*>(a0 + i + 32)));
            v0 = _mm512_sub_epi16(v0, _mm512_load_si512(reinterpret_cast<const __m512i*>(s0 + i)));
            v1 = _mm512_sub_epi16(v1, _mm512_load_si512(reinterpret_cast<const __m512i*>(s0 + i + 32)));
            v0 = _mm512_sub_epi16(v0, _mm512_load_si512(reinterpret_cast<const __m512i*>(s1 + i)));
            v1 = _mm512_sub_epi16(v1, _mm512_load_si512(reinterpret_cast<const __m512i*>(s1 + i + 32)));
            _mm512_store_si512(reinterpret_cast<__m512i*>(out + i), v0);
            _mm512_store_si512(reinterpret_cast<__m512i*>(out + i + 32), v1);
        }
    } else if (d.n_add == 2 && d.n_sub == 2) {
        const std::int16_t* a1 = ft_w + pos_feature_active(persp, ksq, d.add_p[1], d.add_sq[1]) * H;
        const std::int16_t* s1 = ft_w + pos_feature_active(persp, ksq, d.sub_p[1], d.sub_sq[1]) * H;
        for (int i = 0; i < H; i += 64) {
            __m512i v0 = _mm512_load_si512(reinterpret_cast<const __m512i*>(in + i));
            __m512i v1 = _mm512_load_si512(reinterpret_cast<const __m512i*>(in + i + 32));
            v0 = _mm512_add_epi16(v0, _mm512_load_si512(reinterpret_cast<const __m512i*>(a0 + i)));
            v1 = _mm512_add_epi16(v1, _mm512_load_si512(reinterpret_cast<const __m512i*>(a0 + i + 32)));
            v0 = _mm512_add_epi16(v0, _mm512_load_si512(reinterpret_cast<const __m512i*>(a1 + i)));
            v1 = _mm512_add_epi16(v1, _mm512_load_si512(reinterpret_cast<const __m512i*>(a1 + i + 32)));
            v0 = _mm512_sub_epi16(v0, _mm512_load_si512(reinterpret_cast<const __m512i*>(s0 + i)));
            v1 = _mm512_sub_epi16(v1, _mm512_load_si512(reinterpret_cast<const __m512i*>(s0 + i + 32)));
            v0 = _mm512_sub_epi16(v0, _mm512_load_si512(reinterpret_cast<const __m512i*>(s1 + i)));
            v1 = _mm512_sub_epi16(v1, _mm512_load_si512(reinterpret_cast<const __m512i*>(s1 + i + 32)));
            _mm512_store_si512(reinterpret_cast<__m512i*>(out + i), v0);
            _mm512_store_si512(reinterpret_cast<__m512i*>(out + i + 32), v1);
        }
    } else {
        for (int i = 0; i < H; ++i) out[i] = in[i];
        for (int k = 0; k < d.n_add; ++k) {
            const std::int16_t* w = ft_w + pos_feature_active(persp, ksq, d.add_p[k], d.add_sq[k]) * H;
            for (int i = 0; i < H; ++i) out[i] = std::int16_t(out[i] + w[i]);
        }
        for (int k = 0; k < d.n_sub; ++k) {
            const std::int16_t* w = ft_w + pos_feature_active(persp, ksq, d.sub_p[k], d.sub_sq[k]) * H;
            for (int i = 0; i < H; ++i) out[i] = std::int16_t(out[i] - w[i]);
        }
    }
#else
    if (d.n_add == 1 && d.n_sub == 1) {
        for (int i = 0; i < H; ++i) out[i] = std::int16_t(in[i] + a0[i] - s0[i]);
    } else if (d.n_add == 1 && d.n_sub == 2) {
        const std::int16_t* s1 = ft_w + pos_feature_active(persp, ksq, d.sub_p[1], d.sub_sq[1]) * H;
        for (int i = 0; i < H; ++i) out[i] = std::int16_t(in[i] + a0[i] - s0[i] - s1[i]);
    } else if (d.n_add == 2 && d.n_sub == 2) {
        const std::int16_t* a1 = ft_w + pos_feature_active(persp, ksq, d.add_p[1], d.add_sq[1]) * H;
        const std::int16_t* s1 = ft_w + pos_feature_active(persp, ksq, d.sub_p[1], d.sub_sq[1]) * H;
        for (int i = 0; i < H; ++i) out[i] = std::int16_t(in[i] + a0[i] + a1[i] - s0[i] - s1[i]);
    } else {
        for (int i = 0; i < H; ++i) out[i] = in[i];
        for (int k = 0; k < d.n_add; ++k) {
            const std::int16_t* w = ft_w + pos_feature_active(persp, ksq, d.add_p[k], d.add_sq[k]) * H;
            for (int i = 0; i < H; ++i) out[i] = std::int16_t(out[i] + w[i]);
        }
        for (int k = 0; k < d.n_sub; ++k) {
            const std::int16_t* w = ft_w + pos_feature_active(persp, ksq, d.sub_p[k], d.sub_sq[k]) * H;
            for (int i = 0; i < H; ++i) out[i] = std::int16_t(out[i] - w[i]);
        }
    }
#endif
}

EvalOut evaluate(const Accumulator& a, const Position& pos) {
    if (Net->version == NetVersion::V4_CNX4) return {eval_v4_vec(a, pos), 0};
    if (Net->version >= NetVersion::V2_CNX2) return eval_v2_vec(a, pos);
    return {eval_v1_vec(a, pos.stm), 0};
}

int evaluate_fast(const Accumulator& a, const Position& pos) {
    if (Net->version == NetVersion::V4_CNX4) return eval_v4_vec(a, pos);
    if (Net->version == NetVersion::V3_CNX3) return eval_v3_fast_vec(a, pos);
    if (Net->version == NetVersion::V2_CNX2) return eval_v2_vec(a, pos).cp;
    return eval_v1_vec(a, pos.stm);
}

int evaluate_fast_scalar(const Accumulator& a, const Position& pos) {
    if (Net->version == NetVersion::V4_CNX4) return eval_v4_scalar(a, pos);
    if (Net->version != NetVersion::V3_CNX3) return evaluate_scalar(a, pos).cp;
    const int HP = Net->hidden;
    const int bucket = cnx2::output_bucket(pos.occupied);
    const Color stm = pos.stm;
    const std::int16_t* wf = Net->out_fast_w.data() + bucket * (2 * HP);
    std::int64_t tv = 0;
    for (int side = 0; side < 2; ++side) {
        const std::int16_t* src = a.v[side == 0 ? stm : ~stm];
        const std::int16_t* w = wf + side * HP;
        for (int i = 0; i < HP; ++i) {
            const std::int32_t c = src[i] < 0 ? 0 : (src[i] > Net->qa ? Net->qa : src[i]);
            tv += std::int64_t(c * c) * w[i];
        }
    }
    const std::int64_t denom = std::int64_t(Net->qa) * Net->qa * Net->qb;
    return int((tv + Net->out_fast_b[bucket]) * Net->scale / denom);
}

EvalOut evaluate_scalar(const Accumulator& a, const Position& pos) {
    if (Net->version == NetVersion::V4_CNX4) return {eval_v4_scalar(a, pos), 0};
    const Color stm = pos.stm;
    if (Net->version == NetVersion::V1_RZNN) {
        const int H = Net->hidden;
        const std::int16_t* us = a.v[stm];
        const std::int16_t* them = a.v[~stm];
        const std::int16_t* w = Net->out_val_w.data();
        const std::int32_t out_b = Net->out_val_b[0];
        std::int64_t sum = 0;
        for (int i = 0; i < H; ++i) {
            const std::int32_t c = us[i] < 0 ? 0 : (us[i] > Net->qa ? Net->qa : us[i]);
            sum += c * w[i];
        }
        for (int i = 0; i < H; ++i) {
            const std::int32_t c = them[i] < 0 ? 0 : (them[i] > Net->qa ? Net->qa : them[i]);
            sum += c * w[H + i];
        }
        return {int((sum + out_b) * Net->scale / (std::int64_t(Net->qa) * Net->qb)), 0};
    }

    const int HP = Net->hidden, HR = Net->rel_hidden;
    const int stride = 2 * HP + 2 * HR;
    const int bucket = cnx2::output_bucket(pos.occupied);
    cnx2::RelMask masks[2];
    cnx2::extract_relational_masks(pos.board, pos.pieces_bb, pos.color_bb, pos.occupied,
                                   pos.king_sq(WHITE), pos.king_sq(BLACK), masks);
    std::int16_t rel_acc[2][MAX_REL_HIDDEN];
    for (int side = 0; side < 2; ++side) {
        const Color c = side == 0 ? stm : ~stm;
        std::memcpy(rel_acc[side], Net->rel_b.data(), std::size_t(HR) * sizeof(std::int16_t));
        for (int w = 0; w < cnx2::REL_INPUTS / 64; ++w) {
            U64 bits = masks[c].words[w];
            while (bits) {
                const int idx = w * 64 + pop_lsb(bits);
                const std::int16_t* row = Net->rel_w.data() + idx * HR;
                for (int i = 0; i < HR; ++i) rel_acc[side][i] = std::int16_t(rel_acc[side][i] + row[i]);
            }
        }
    }
    const std::int16_t* wv = Net->out_val_w.data() + bucket * stride;
    const std::int16_t* wu = Net->out_unc_w.data() + bucket * stride;
    std::int64_t tv = 0, tu = 0;
    auto dot_sq = [&](const std::int16_t* src, int off, int len) {
        for (int i = 0; i < len; ++i) {
            const std::int32_t c = src[i] < 0 ? 0 : (src[i] > Net->qa ? Net->qa : src[i]);
            const std::int32_t sq = c * c;
            tv += std::int64_t(sq) * wv[off + i];
            tu += std::int64_t(sq) * wu[off + i];
        }
    };
    dot_sq(a.v[stm], 0, HP);
    dot_sq(a.v[~stm], HP, HP);
    dot_sq(rel_acc[0], 2 * HP, HR);
    dot_sq(rel_acc[1], 2 * HP + HR, HR);
    const std::int64_t denom = std::int64_t(Net->qa) * Net->qa * Net->qb;
    const int cp = int((tv + Net->out_val_b[bucket]) * Net->scale / denom);
    const int unc = std::clamp(int((tu + Net->out_unc_b[bucket]) * Net->scale / denom), 0, 1000);
    return {cp, unc};
}

void compute_policy_context(const Accumulator& a, const Position& pos, PolicyContext& out) {
    if (!has_internal_policy()) {
        out.valid = false;
        return;
    }
    const int HP = Net->hidden;
    const Color stm = pos.stm;
    out.stm = stm;
    out.mirror = cnx2::king_mirror(pos.king_sq(stm));
    out.valid = true;

    alignas(64) std::int16_t sq_buf[2 * MAX_HIDDEN];
    const float inv_denom = 1.0f / (float(Net->qa) * float(Net->qa) * float(Net->qb));
#if defined(__AVX512BW__)
    const __m512i zero = _mm512_setzero_si512();
    const __m512i qa = _mm512_set1_epi16(std::int16_t(Net->qa));
    for (int side = 0; side < 2; ++side) {
        const std::int16_t* src = a.v[side == 0 ? stm : ~stm];
        std::int16_t* dst = sq_buf + side * HP;
        for (int i = 0; i < HP; i += 32) {
            __m512i v = _mm512_load_si512(reinterpret_cast<const __m512i*>(src + i));
            v = _mm512_min_epi16(_mm512_max_epi16(v, zero), qa);
            _mm512_store_si512(reinterpret_cast<__m512i*>(dst + i), _mm512_mullo_epi16(v, v));
        }
    }
    const int stride = 2 * HP;
    for (int d = 0; d < POL_DIM; ++d) {
        const std::int16_t* w = Net->pol_ctx_w.data() + d * stride;
        __m512i sum = _mm512_setzero_si512();
        for (int i = 0; i < stride; i += 32) {
            const __m512i sv = _mm512_load_si512(reinterpret_cast<const __m512i*>(sq_buf + i));
            const __m512i wv = _mm512_loadu_si512(reinterpret_cast<const __m512i*>(w + i));
            sum = _mm512_add_epi32(sum, _mm512_madd_epi16(sv, wv));
        }
        alignas(64) std::int32_t lv[16];
        _mm512_store_si512(reinterpret_cast<__m512i*>(lv), sum);
        std::int64_t tot = Net->pol_ctx_b[d];
        for (int k = 0; k < 16; ++k) tot += lv[k];
        out.ctx[d] = float(tot) * inv_denom;
    }
#else
    for (int side = 0; side < 2; ++side) {
        const std::int16_t* src = a.v[side == 0 ? stm : ~stm];
        std::int16_t* dst = sq_buf + side * HP;
        for (int i = 0; i < HP; ++i) {
            const int c = src[i] < 0 ? 0 : (src[i] > Net->qa ? Net->qa : src[i]);
            dst[i] = std::int16_t(c * c);
        }
    }
    const int stride = 2 * HP;
    for (int d = 0; d < POL_DIM; ++d) {
        const std::int16_t* w = Net->pol_ctx_w.data() + d * stride;
        std::int64_t tot = Net->pol_ctx_b[d];
        for (int i = 0; i < stride; ++i) tot += std::int64_t(sq_buf[i]) * w[i];
        out.ctx[d] = float(tot) * inv_denom;
    }
#endif
}

float score_policy_move(const PolicyContext& pctx, Move m) {
    int fr = from_sq(m);
    int to = to_sq(m);
    if (pctx.stm == BLACK) {
        fr ^= 56;
        to ^= 56;
    }
    if (pctx.mirror) {
        fr ^= 7;
        to ^= 7;
    }
    const float* ef = Net->pol_from.data() + fr * POL_DIM;
    const float* et = Net->pol_to.data() + to * POL_DIM;
    float s = Net->pol_bf[fr] + Net->pol_bt[to];
    for (int d = 0; d < POL_DIM; ++d) s += pctx.ctx[d] * ef[d] * et[d];
    // Pequeno bônus para promoção a dama vs subpromoções (pois o cabeçalho (from,to) compartilha casas).
    if (move_type(m) == PROMOTION) s += (promo_type(m) == QUEEN ? 0.5f : -1.5f);
    return s;
}

void extract_latent32(const Accumulator& a, Color stm, float out[32]) {
    const int H = Net->hidden;
    const int blk = std::max(1, H / 16);
    const float inv = 1.0f / (float(blk) * float(Net->qa));
#if defined(__AVX512BW__)
    if (blk == 32) {
        const __m512i zero = _mm512_setzero_si512();
        const __m512i qa = _mm512_set1_epi16(std::int16_t(Net->qa));
        const __m512i ones = _mm512_set1_epi16(1);
        for (int side = 0; side < 2; ++side) {
            const std::int16_t* acc = a.v[side == 0 ? stm : ~stm];
            for (int g = 0; g < 16; ++g) {
                __m512i v = _mm512_load_si512(reinterpret_cast<const __m512i*>(acc + g * 32));
                v = _mm512_min_epi16(_mm512_max_epi16(v, zero), qa);
                const __m512i p32 = _mm512_madd_epi16(v, ones);
                out[side * 16 + g] = float(_mm512_reduce_add_epi32(p32)) * inv;
            }
        }
        return;
    }
#endif
    for (int side = 0; side < 2; ++side) {
        const std::int16_t* acc = a.v[side == 0 ? stm : ~stm];
        for (int g = 0; g < 16; ++g) {
            int s = 0;
            const int lo = g * blk, hi = std::min(H, lo + blk);
            for (int i = lo; i < hi; ++i) {
                const int c = acc[i] < 0 ? 0 : (acc[i] > Net->qa ? Net->qa : acc[i]);
                s += c;
            }
            out[side * 16 + g] = float(s) * inv;
        }
    }
}

}  // namespace rizoma::nnue
