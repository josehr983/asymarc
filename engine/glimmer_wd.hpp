// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Jose Herbas
// Muse Glimmer 1.5 · the step's attention (1..16 rows a launch, chains and branches) over the window layers: int8 queries and keys, bf16 values, all
// of it read where it lies. 256 GRF, -fp-model=precise: a row's bits depend neither on its step nor on being a side row.
#pragma once
#include <cstdint>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <sycl/sycl.hpp>

#include "glimmer_attn.hpp"
#include "glimmer_l2.hpp"

namespace glimmer {
constexpr int kWdSplits = 18, kWdPart = 144;                 // a head's keys go in kWdSplits partial sums (tile t of the text in sum t % kWdSplits), each o [128], l, pad
constexpr size_t kWdQ8 = static_cast<size_t>(kAttnQH) * 2048;  // sixteen rows' queries: [head][32-dim group][row][32]
inline int wd_splits(int last) { return last / 16 + 1 < kWdSplits ? last / 16 + 1 : kWdSplits; }  // of a step whose deepest position is `last`
// A layer's context, by tiles of 16 keys and KV head. A step's side rows have one of their own: K, K8 and Sk a tile, side row s in lane s; V by pairs of
// positions, two tiles: in the pair of lanes s, side row s and (at an odd position) the row before it on its path. A pair is a register, so a path's
// last tile is put together from the context's pairs and these before the product: its sums have the bits they have with every key in its place.
struct WdKv {
  bf16 *K = nullptr, *V = nullptr;  // as every other kernel has them
  uint8_t *K8 = nullptr;            // the keys as int8 DPAS operands [4][8 x 4 dims][16 keys][4]
  float *Sk = nullptr;              // their scales [16]
};
// K8 / Sk of the tiles [t0, t0 + nt) from K
sycl::event wd_expand(sycl::queue &q, int t0, int nt, WdKv kv);
// The rows' queries (q8, sq [16 rows' block][head][row]) and their keys and values: a chain row's into the context at p0 + r, a side row's into sd
sycl::event wd_kvq(sycl::queue &q, int rows, const float *y0, int p0, const float *cs0, WdKv kv, uint8_t *q8, float *sq, Branch br = {}, WdKv sd = {}, Ahead ah = {});
// rows <= 16 at p0.. (br: at p0 + depth) over the last win keys -> part [row][head][split][kWdPart]; tb: the text's tile the context starts at
sycl::event wd_decode(sycl::queue &q, int rows, int p0, int win, int tb, const uint8_t *q8, const float *sq, WdKv kv, float *part, Branch br = {}, WdKv sd = {}, Ahead ah = {});
// The sums joined, normalised and gated -> o's input as int8: codes [row][4096], as / rs [head][32 rows] (k::w4a8_rows_quant_frac's bits); out: bf16 too
sycl::event wd_merge(sycl::queue &q, int rows, const float *y0, int ns, const float *part, int8_t *codes, float *as, float *rs, bf16 *out = nullptr, Ahead ah = {});
// The same for the global layers' sums (fa_decode_q4's, in attend_merge's layout)
sycl::event fa_merge(sycl::queue &q, int rows, const float *y0, int ns, const float *ascr, int8_t *codes, float *as, float *rs, bf16 *out = nullptr, Ahead ah = {});
// An accepted path's side rows into the context: idx [n] side rows for the positions p [n]
sycl::event wd_commit(sycl::queue &q, int n, const int *idx, const int *p, WdKv kv, WdKv sd);
}  // namespace glimmer