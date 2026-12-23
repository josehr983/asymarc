// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Jose Herbas
// Muse Glimmer 1.5 · attention kernels, 256 GRF: 32 query heads, 2 key / value heads of 128. KV: bf16 tiles (4,096 bytes; the 39 window layers, and the
// global ones with --kvq4 0) or the checkpoint's own recipe for the 13 global layers, fractional_q4 in groups of 32 (1,280 bytes).
#pragma once

#include <cstdint>
#include <sycl/sycl.hpp>

namespace glimmer {

using bf16 = sycl::ext::oneapi::bfloat16;

constexpr int kAttnQH = 32;
constexpr int kAttnKVH = 2;
constexpr int kAttnG = kAttnQH / kAttnKVH;  // 16
constexpr int kAttnHD = 128;
constexpr int kAttnTile = 16;
constexpr int kAttnTileElems = 2048;  // 16 * 128 bf16 = 4096 B
constexpr int kAttnBf16TileBytes = kAttnTileElems * 2;  // 4096 B
// Q4 global KV (fractional_q4, group 32, group-major): per 16-token x 1-KV-head tile = 1024 B nibbles [g=0..3][tok=0..15][16 B]
// + 128 B scales fp16 [g=0..3][tok=0..15] + 128 B offsets fp16 [g=0..3][tok=0..15].
constexpr int kAttnQ4TileBytes = 1280;
constexpr int kAttnSuperTile = 64;    // 4 sub-tiles of 16
constexpr int kAttnSplitsLocal = 8;
constexpr int kAttnSplitsGlobal = 64;
constexpr int kAttnPartStride = kAttnHD + 4;  // o[128] | m | l | pad[2] (16-byte aligned)

inline int attn_splits(int win) { return win > 0 ? kAttnSplitsLocal : kAttnSplitsGlobal; }

inline size_t attn_decode_scratch_bytes(int max_rows) {
  return static_cast<size_t>(max_rows) * kAttnQH * kAttnSplitsGlobal * kAttnPartStride * sizeof(float);
}

// A step whose drafts branch. Rows 0..nm - 1 are the main chain: row r at position p0 + r, its K / V in the context as ever. Row nm + s is side
// row s, at position p0 + depth: it reads the last positions (the two tiles from p0's on) from a copy of its own, where the nodes of its path
// stand in their places. The sums run over positions as in a step of that path alone, bit for bit; an accepted path's copy joins the context.
constexpr int kSideRows = 16, kSideTiles = 2, kBranchInts = 32 + 16 * kSideRows;
struct Branch {
  const int *t = nullptr;  // device: [32] every row's depth, then [side row][16] the row at each depth of its path; null: no branches
  int nm = 0, last = 0;    // main rows, the deepest depth
  bf16 *K = nullptr, *V = nullptr;        // a bf16 layer's copies [side row][kSideTiles][kv heads][tile]
  uint8_t *K4 = nullptr, *V4 = nullptr;   // a fractional_q4 layer's
  uint8_t *st = nullptr;                  // the latter as fa_decode_q4 reads them (fa_side)
  float *ln = nullptr;                    // fa_decode_q4's scratch: [16 rows][heads][splits][16] weight sums
};

// bf16 KV. y0 [rows][q | gate | k | v] fp32, qb the queries; win: the last win keys only (0: all of them). Prefill: out0 [rows][32 x 128] bf16, o's input.
// A step (rows <= 16): attn_splits partial sums per row and head in ascr, then attend_merge.
sycl::event attend_prefill_bf16(sycl::queue &q, int rows, const float *y0, int p0, int win, const bf16 *qb, const bf16 *K, const bf16 *Vc, bf16 *out0);
sycl::event attend_decode_bf16(sycl::queue &q, int rows, int p0, int win, const bf16 *qb, const bf16 *K, const bf16 *Vc, float *ascr, Branch br = {});

// fractional_q4 KV (the global layers: no rope). kv_store_q4: a prefill's K / V; kvq_q4: a step's, and its queries. attend_decode_q4: a step with bf16
// scores (the bench's reference for glimmer_fa's).
sycl::event kv_store_q4(sycl::queue &q, int rows, const float *y0, int p0, uint8_t *K_q4, uint8_t *V_q4);
sycl::event kvq_q4(sycl::queue &q, int rows, const float *y0, int p0, uint8_t *K_q4, uint8_t *V_q4, bf16 *qb, Branch br = {});
sycl::event attend_decode_q4(sycl::queue &q, int rows, int p0, const bf16 *qb, const uint8_t *K_q4, const uint8_t *V_q4, float *ascr);

// The ns partial sums of each row and head -> bf16 out0: normalised, times sigmoid(gate) from y0
sycl::event attend_merge(sycl::queue &q, int rows, const float *y0, int ns, const float *ascr, bf16 *out0);

}  // namespace glimmer