// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Jose Herbas
// Muse Glimmer 1.5 · the DFlash 2 drafter's attention: a block of up to 16 rows over the last win context keys and its own (no order among them),
// 32 query heads on 8 key heads. int8 queries and keys, bf16 values (glimmer_wd's method). 256 GRF.
#pragma once
#include <cstdint>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <sycl/sycl.hpp>

namespace glimmer {
constexpr int kDaKVH = 8, kDaQH = 32, kDaPart = 144;
constexpr size_t kDaQ8 = static_cast<size_t>(kDaQH) * 2048;  // the block's queries: [head][32-dim group][16 rows][32]
// Tiles of 16 keys per key head, [tile][kDaKVH]: keys as int8 DPAS operands (2 KB) with their scales [16], values as bf16 operands (4 KB). The context:
// a ring of positions (a multiple of 16); the block: one tile
struct DaKv {
  uint8_t *K8 = nullptr;
  sycl::ext::oneapi::bfloat16 *V = nullptr;
  float *Sk = nullptr;
};
struct DaNorm {  // q_norm / k_norm [128], rope [position][64]
  const sycl::ext::oneapi::bfloat16 *qn = nullptr, *kn = nullptr, *cos = nullptr, *sin = nullptr;
};
int da_splits(sycl::queue &q, int s, int win);  // the partial sums a head's keys go in
inline size_t da_part_floats() { return static_cast<size_t>(16) * kDaQH * 20 * kDaPart; }
// Verified rows' keys and values (ykv [rows][k 8 x 128 | v 8 x 128]), positions p0.., into the ring
sycl::event da_put(sycl::queue &q, int rows, const float *ykv, int p0, int ring, DaNorm nm, DaKv kv);
// The block's (positions s..): queries -> q8, sq [head][16]; keys and values -> blk
sycl::event da_kvq(sycl::queue &q, int rows, const float *yq, const float *ykv, int s, DaNorm nm, uint8_t *q8, float *sq, DaKv blk);
sycl::event da_decode(sycl::queue &q, int rows, int s, int win, int ring, const uint8_t *q8, const float *sq, DaKv kv, DaKv blk, float *part);
// The sums joined -> o's input as int8: codes [row][4096], as / rs [head][32 rows] (k::w4a8_rows_quant_frac's layout)
sycl::event da_merge(sycl::queue &q, int rows, int ns, const float *part, int8_t *codes, float *as, float *rs);
}  // namespace glimmer