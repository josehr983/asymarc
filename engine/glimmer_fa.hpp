// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Jose Herbas
// Muse Glimmer 1.5 · attention over long fractional_q4 KV (the global layers): int8 scores, 16 rows per work-item. 256 GRF.
#pragma once
#include <cstdint>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <sycl/sycl.hpp>

#include "glimmer_attn.hpp"

namespace glimmer {
// Prefill: rows at positions p0.. over keys [0, row's own]: qb their queries, y0 their projections (for the gates), out0 o's input. The plain form, from the
// store as it is (the bench's reference; asymarc-engine goes through fa_expand_q4 and fa_prefill_over).
sycl::event fa_prefill_q4(sycl::queue &q, int rows, const float *y0, int p0, const bf16 *qb, const uint8_t *K_q4, const uint8_t *V_q4, bf16 *out0);
// A window layer (bf16 K / V): its keys as int8 once per block, then rows at p0.. over the last win keys; K8, Sk and V start at key `base` (a multiple of 16).
sycl::event fa_expand_bf16(sycl::queue &q, int t0, int tiles, const bf16 *K, uint8_t *K8, float *Sk);
sycl::event fa_prefill_win(sycl::queue &q, int rows, const float *y0, int p0, int win, int base, const bf16 *qb, const uint8_t *K8, const float *Sk, const bf16 *V, bf16 *out0);
// A global layer's block: tiles [t0, t0 + n) of its store expanded once for all the rows, then the rows over them. A long context goes in several pieces:
// acc (fa_acc_floats(rows)) keeps the sums between them, first / last tell the ends; the pieces' cuts change no bit.
constexpr int kFaPast = 4;    // tiles K8 and Sk must have room for after the last one
constexpr int kFaAcc = 2304;  // floats per item: 16 rows x (128 dims + 16 lanes of the weights' sum)
constexpr size_t fa_acc_floats(int rows) { return static_cast<size_t>((rows + 31) / 32) * 64 * kFaAcc; }
sycl::event fa_expand_q4(sycl::queue &q, int t0, int tiles, const uint8_t *K_q4, const uint8_t *V_q4, uint8_t *K8, float *Sk, bf16 *V16);
sycl::event fa_prefill_over(sycl::queue &q, int rows, const float *y0, int p0, int t0, int t_end, const bf16 *qb, const uint8_t *K8, const float *Sk, const bf16 *V16, bf16 *out0, float *acc = nullptr,
                            bool first = true, bool last = true);
// Decode (rows <= 16): fa_splits partial sums per row and head in ascr, in attend_merge's layout. A split is sixteen threads per KV head: twenty fill
// the B60 once, sixteen the B50 (more would only be more sums to write and read back). A short context takes one per stage of 64 keys (the splits it
// drops would be empty: the same sums).
constexpr int kFaSplits = 20, kFaSplits1 = 16;
inline int fa_splits(int rows, int p0) { return (p0 + rows - 1) / 64 + 1 < kFaSplits ? (p0 + rows - 1) / 64 + 1 : kFaSplits; }
// st_lo, st_n: over the keys [64 st_lo, 64 (st_lo + st_n)) only (st_n = 0: to the end), a card's share; the sums of two shares add up.
sycl::event fa_decode_q4(sycl::queue &q, int rows, int p0, const bf16 *qb, const uint8_t *K_q4, const uint8_t *V_q4, float *ascr, int st_lo = 0, int st_n = 0, Branch br = {}, int ns = 0);
// The side rows' own tiles (br.K4, br.V4) as the kernel reads its stages: br.st [side row][kSideTiles][kv heads][kFaSideTile bytes]
constexpr int kFaSideTile = 16 * 128 * 3 + 64;
sycl::event fa_side(sycl::queue &q, int rows, Branch br);
// A share as it crosses the link: the splits summed, sum [rows][heads][128], then the weights' sums [rows][heads].
constexpr int fa_share_words(int rows) { return rows * 32 * 129; }
sycl::event fa_share(sycl::queue &q, int rows, const float *ascr, float *sum, int ns);
// ascr += the other card's share (into its first split)
sycl::event fa_share_add(sycl::queue &q, int rows, const float *sum, float *ascr);
}  // namespace glimmer