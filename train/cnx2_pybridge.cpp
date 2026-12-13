// Conexo 2.0 • SPDX-License-Identifier: GPL-3.0-or-later
// Fast C-ABI batch decoder for Rizoma/Lichess 32-byte packed records -> CNX2 positional + relational indices.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

#include "bitboard.h"
#include "cnx2_features.h"

namespace {
#pragma pack(push, 1)
struct PackedRecord {
    std::uint64_t occ;
    std::uint8_t pieces[16];
    std::int16_t score;
    std::uint8_t stm;
    std::uint8_t result;
    std::uint8_t depth;
    std::uint16_t move;
    std::uint8_t reserved;
};
#pragma pack(pop)
static_assert(sizeof(PackedRecord) == 32, "PackedRecord must be 32 bytes");
}  // namespace

extern "C" {

void cnx2_fe_init() {
    rizoma::init_bitboards();
    rizoma::cnx2::init_features();
}

// Decodes `count` packed records into flat arrays ready for PyTorch EmbeddingBag (zero Python loops).
// Returns number of valid records written.
int cnx2_decode_batch(const void* raw_records, int count,
                      std::int32_t* pos_us,    // [count * 32], padded with POS_INPUTS (6144)
                      std::int32_t* pos_them,  // [count * 32], padded with POS_INPUTS (6144)
                      std::int32_t* rel_us,    // [count * MAX_REL_ACTIVE], padded with REL_INPUTS (768)
                      std::int32_t* rel_them,  // [count * MAX_REL_ACTIVE], padded with REL_INPUTS (768)
                      std::int32_t* buckets,   // [count]
                      float* scores,           // [count]
                      std::uint8_t* results,   // [count]
                      std::int32_t* move_tgt,  // [count]: rel_from*64 + rel_to (0..4095) or -1
                      int num_threads) {
    using namespace rizoma;
    using namespace rizoma::cnx2;

    const auto* recs = static_cast<const PackedRecord*>(raw_records);
    std::vector<int> valid_idx;
    valid_idx.reserve(size_t(count));
    for (int i = 0; i < count; ++i) {
        const int pc = popcount(recs[i].occ);
        if (pc >= 2 && pc <= 32 && recs[i].stm <= 1) valid_idx.push_back(i);
    }
    const int n_valid = int(valid_idx.size());
    const int nt = std::clamp(num_threads, 1, 8);

    auto worker = [&](int lo, int hi) {
        for (int out_i = lo; out_i < hi; ++out_i) {
            const PackedRecord& r = recs[valid_idx[out_i]];
            Piece board[64];
            for (int s = 0; s < 64; ++s) board[s] = NO_PIECE;
            U64 pieces_bb[12]{};
            U64 color_bb[2]{};
            int ksq[2] = {-1, -1};

            U64 occ = r.occ;
            int slot = 0;
            while (occ) {
                const int sq = pop_lsb(occ);
                const std::uint8_t b = r.pieces[slot >> 1];
                const int code = (slot & 1) ? (b >> 4) : (b & 15);
                ++slot;
                if (code < 0 || code >= 12) continue;
                const Piece p = Piece(code);
                board[sq] = p;
                const U64 sqb = bit(sq);
                pieces_bb[code] |= sqb;
                color_bb[color_of(p)] |= sqb;
                if (type_of(p) == KING) ksq[color_of(p)] = sq;
            }
            if (ksq[WHITE] < 0 || ksq[BLACK] < 0) {
                // Degenerate record: fill with padding and neutral score.
                std::fill_n(pos_us + out_i * 32, 32, POS_INPUTS);
                std::fill_n(pos_them + out_i * 32, 32, POS_INPUTS);
                std::fill_n(rel_us + out_i * MAX_REL_ACTIVE, MAX_REL_ACTIVE, REL_INPUTS);
                std::fill_n(rel_them + out_i * MAX_REL_ACTIVE, MAX_REL_ACTIVE, REL_INPUTS);
                buckets[out_i] = 0;
                scores[out_i] = 0.0f;
                results[out_i] = 255;
                if (move_tgt) move_tgt[out_i] = -1;
                continue;
            }

            const Color us = Color(r.stm);
            const Color them = ~us;
            std::int32_t* pu = pos_us + out_i * 32;
            std::int32_t* pt = pos_them + out_i * 32;
            int k = 0;
            U64 o2 = r.occ;
            while (o2) {
                const int sq = pop_lsb(o2);
                const Piece p = board[sq];
                if (p == NO_PIECE) continue;
                pu[k] = pos_feature(us, ksq[us], p, sq);
                pt[k] = pos_feature(them, ksq[them], p, sq);
                ++k;
            }
            for (; k < 32; ++k) pu[k] = pt[k] = POS_INPUTS;

            RelMask masks[2];
            extract_relational_masks(board, pieces_bb, color_bb, r.occ, ksq[WHITE], ksq[BLACK], masks);

            auto write_rel = [](const RelMask& m, std::int32_t* dst) {
                int c = 0;
                for (int w = 0; w < REL_INPUTS / 64 && c < MAX_REL_ACTIVE; ++w) {
                    U64 bits = m.words[w];
                    while (bits && c < MAX_REL_ACTIVE) {
                        dst[c++] = w * 64 + pop_lsb(bits);
                    }
                }
                for (; c < MAX_REL_ACTIVE; ++c) dst[c] = REL_INPUTS;
            };
            write_rel(masks[us], rel_us + out_i * MAX_REL_ACTIVE);
            write_rel(masks[them], rel_them + out_i * MAX_REL_ACTIVE);

            buckets[out_i] = output_bucket(r.occ);
            scores[out_i] = float(r.score);
            results[out_i] = r.result;
            if (move_tgt) {
                if (r.move != 0) {
                    int fr = r.move & 63;
                    int to = (r.move >> 6) & 63;
                    if (us == BLACK) {
                        fr ^= 56;
                        to ^= 56;
                    }
                    if (king_mirror(ksq[us])) {
                        fr ^= 7;
                        to ^= 7;
                    }
                    move_tgt[out_i] = fr * 64 + to;
                } else {
                    move_tgt[out_i] = -1;
                }
            }
        }
    };

    if (nt == 1 || n_valid < 256) {
        worker(0, n_valid);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(size_t(nt));
        const int chunk = (n_valid + nt - 1) / nt;
        for (int t = 0; t < nt; ++t) {
            const int lo = t * chunk;
            const int hi = std::min(n_valid, lo + chunk);
            if (lo < hi) threads.emplace_back(worker, lo, hi);
        }
        for (auto& th : threads) th.join();
    }
    return n_valid;
}

// Ultra-fast positional-only decoder for CNX4 (zero magic bitboards -> >3M pos/s).
int cnx4_decode_pos_batch(const void* raw_records, int count,
                          std::int32_t* pos_us,    // [count * 32], padded with POS_INPUTS (6144)
                          std::int32_t* pos_them,  // [count * 32], padded with POS_INPUTS (6144)
                          std::int32_t* buckets,   // [count]
                          float* scores,           // [count]
                          int num_threads) {
    using namespace rizoma;
    using namespace rizoma::cnx2;

    const auto* recs = static_cast<const PackedRecord*>(raw_records);
    std::vector<int> valid_idx;
    valid_idx.reserve(size_t(count));
    for (int i = 0; i < count; ++i) {
        const int pc = popcount(recs[i].occ);
        if (pc >= 2 && pc <= 32 && recs[i].stm <= 1) valid_idx.push_back(i);
    }
    const int n_valid = int(valid_idx.size());
    const int nt = std::clamp(num_threads, 1, 8);

    auto worker = [&](int lo, int hi) {
        for (int out_i = lo; out_i < hi; ++out_i) {
            const PackedRecord& r = recs[valid_idx[out_i]];
            int sqs[32];
            Piece pcs[32];
            int ksq[2] = {-1, -1};
            int np = 0;
            U64 occ = r.occ;
            while (occ) {
                const int sq = pop_lsb(occ);
                const std::uint8_t b = r.pieces[np >> 1];
                const int code = (np & 1) ? (b >> 4) : (b & 15);
                if (code >= 0 && code < 12) {
                    const Piece p = Piece(code);
                    sqs[np] = sq;
                    pcs[np] = p;
                    if (type_of(p) == KING) ksq[color_of(p)] = sq;
                } else {
                    sqs[np] = sq;
                    pcs[np] = NO_PIECE;
                }
                ++np;
            }
            std::int32_t* pu = pos_us + out_i * 32;
            std::int32_t* pt = pos_them + out_i * 32;
            if (ksq[WHITE] < 0 || ksq[BLACK] < 0) {
                std::fill_n(pu, 32, POS_INPUTS);
                std::fill_n(pt, 32, POS_INPUTS);
                buckets[out_i] = 0;
                scores[out_i] = 0.0f;
                continue;
            }
            const Color us = Color(r.stm);
            const Color them = ~us;
            int k = 0;
            for (int i = 0; i < np; ++i) {
                if (pcs[i] == NO_PIECE) continue;
                pu[k] = pos_feature(us, ksq[us], pcs[i], sqs[i]);
                pt[k] = pos_feature(them, ksq[them], pcs[i], sqs[i]);
                ++k;
            }
            for (; k < 32; ++k) pu[k] = pt[k] = POS_INPUTS;
            buckets[out_i] = output_bucket(r.occ);
            scores[out_i] = float(r.score);
        }
    };

    if (nt == 1 || n_valid < 512) {
        worker(0, n_valid);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(size_t(nt));
        const int chunk = (n_valid + nt - 1) / nt;
        for (int t = 0; t < nt; ++t) {
            const int lo = t * chunk;
            const int hi = std::min(n_valid, lo + chunk);
            if (lo < hi) threads.emplace_back(worker, lo, hi);
        }
        for (auto& th : threads) th.join();
    }
    return n_valid;
}

// Ultra-fast positional + WDL result decoder for CNX6 (self-play + Lichess mixed training).
int cnx6_decode_wdl_batch(const void* raw_records, int count,
                          std::int32_t* pos_us,    // [count * 32], padded with POS_INPUTS (6144)
                          std::int32_t* pos_them,  // [count * 32], padded with POS_INPUTS (6144)
                          std::int32_t* buckets,   // [count]
                          float* scores,           // [count]
                          std::uint8_t* results,   // [count] (0=loss, 1=draw, 2=win STM POV; 255=unknown)
                          int num_threads) {
    using namespace rizoma;
    using namespace rizoma::cnx2;

    const auto* recs = static_cast<const PackedRecord*>(raw_records);
    std::vector<int> valid_idx;
    valid_idx.reserve(size_t(count));
    for (int i = 0; i < count; ++i) {
        const int pc = popcount(recs[i].occ);
        if (pc >= 2 && pc <= 32 && recs[i].stm <= 1) valid_idx.push_back(i);
    }
    const int n_valid = int(valid_idx.size());
    const int nt = std::clamp(num_threads, 1, 8);

    auto worker = [&](int lo, int hi) {
        for (int out_i = lo; out_i < hi; ++out_i) {
            const PackedRecord& r = recs[valid_idx[out_i]];
            int sqs[32];
            Piece pcs[32];
            int ksq[2] = {-1, -1};
            int np = 0;
            U64 occ = r.occ;
            while (occ) {
                const int sq = pop_lsb(occ);
                const std::uint8_t b = r.pieces[np >> 1];
                const int code = (np & 1) ? (b >> 4) : (b & 15);
                if (code >= 0 && code < 12) {
                    const Piece p = Piece(code);
                    sqs[np] = sq;
                    pcs[np] = p;
                    if (type_of(p) == KING) ksq[color_of(p)] = sq;
                } else {
                    sqs[np] = sq;
                    pcs[np] = NO_PIECE;
                }
                ++np;
            }
            std::int32_t* pu = pos_us + out_i * 32;
            std::int32_t* pt = pos_them + out_i * 32;
            if (ksq[WHITE] < 0 || ksq[BLACK] < 0) {
                std::fill_n(pu, 32, POS_INPUTS);
                std::fill_n(pt, 32, POS_INPUTS);
                buckets[out_i] = 0;
                scores[out_i] = 0.0f;
                results[out_i] = 255;
                continue;
            }
            const Color us = Color(r.stm);
            const Color them = ~us;
            int k = 0;
            for (int i = 0; i < np; ++i) {
                if (pcs[i] == NO_PIECE) continue;
                pu[k] = pos_feature(us, ksq[us], pcs[i], sqs[i]);
                pt[k] = pos_feature(them, ksq[them], pcs[i], sqs[i]);
                ++k;
            }
            for (; k < 32; ++k) pu[k] = pt[k] = POS_INPUTS;
            buckets[out_i] = output_bucket(r.occ);
            scores[out_i] = float(r.score);
            results[out_i] = r.result;
        }
    };

    if (nt == 1 || n_valid < 512) {
        worker(0, n_valid);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(size_t(nt));
        const int chunk = (n_valid + nt - 1) / nt;
        for (int t = 0; t < nt; ++t) {
            const int lo = t * chunk;
            const int hi = std::min(n_valid, lo + chunk);
            if (lo < hi) threads.emplace_back(worker, lo, hi);
        }
        for (auto& th : threads) th.join();
    }
    return n_valid;
}

}  // extern "C"
