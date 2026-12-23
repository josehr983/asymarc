// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Jose Herbas
// Muse Glimmer 1.5 · what a step does between two GEMMs, one launch a time: a norm, the residual, the next GEMM's int8 input, and the link's two ends.
// 1..32 rows, a work-group a row: a row's bits do not depend on the step's rows.
#pragma once
#include <cstdint>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <sycl/sycl.hpp>

#include "glimmer_l2.hpp"

namespace glimmer {
constexpr int kNxH = 6656, kNxG = kNxH / 128;
// Rows in pinned host memory. In: a token's int4 codes [kNxH / 2], fp32 scales [26] and offsets [26] of its 256-column groups, its factor; at 3584 its
// rope [128]. Link: int8 codes [kNxH], their fp32 scales [kNxG]. Part: int8 [kNxH], fp32 scales of 32 columns [208].
constexpr int kNxIn = 4096, kNxInScl = kNxH / 2, kNxInRope = 3584, kNxLink = 6912, kNxPart = 7680;
struct NxFrom {  // the other card's part of the sum: there once flag >= seq
  const uint8_t *part = nullptr;
  const uint32_t *flag = nullptr;
  uint32_t *err = nullptr;
  uint32_t seq = 0;
};
struct NxTo {  // the codes to the other card, then flag = seq (count: a zero in this card's memory)
  uint8_t *rows = nullptr;
  uint32_t *flag = nullptr, *count = nullptr;
  uint32_t seq = 0;
};
// t = tt (+ part), less its projection s (v . t) v; res += t rsqrt(mean t^2 + 1e-8) wpost; x = bf16(res rsqrt(mean res^2 + 1e-5) wnext), as int8:
// codes [rows][kNxH], as / rs [kNxG][32 rows] (k::w4a8_rows_quant_frac's); xn: x itself too
sycl::event nx_norm(sycl::queue &q, int rows, const float *tt, const float *wpost, float *res, const float *wnext, const float *v, float s, uint8_t *codes, float *as,
                    float *rs, sycl::ext::oneapi::bfloat16 *xn, NxFrom in, NxTo out, Ahead ah = {});
// The step's start: the tokens' rows from host memory -> res, the rope rows, the first layer's input
sycl::event nx_first(sycl::queue &q, int rows, const uint8_t *host, const float *wnext, float *res, float *cs, uint8_t *codes, float *as, float *rs,
                     sycl::ext::oneapi::bfloat16 *xn);
// The link's rows, once flag >= seq, as the GEMMs take them
sycl::event nx_recv(sycl::queue &q, int rows, const uint8_t *host, uint8_t *codes, float *as, float *rs, const uint32_t *flag, uint32_t *err, uint32_t seq);
// The two alone: bf16 rows as int8 (and to the other card); a part and the other card's -> bf16 rows
sycl::event nx_quant(sycl::queue &q, int rows, const sycl::ext::oneapi::bfloat16 *x, uint8_t *codes, float *as, float *rs, NxTo out);
sycl::event nx_sum(sycl::queue &q, int rows, const float *tt, sycl::ext::oneapi::bfloat16 *x, NxFrom in);
// A launch that only asks: for a card with nothing else to read
sycl::event nx_ahead(sycl::queue &q, Ahead ah);
// Each row's greatest of x [rows][ld], n columns (a multiple of 64), the first of equals -> host [row][16]: its bits, base + its column (-1: none)
sycl::event nx_argmax(sycl::queue &q, const float *x, int ld, int rows, int n, int base, uint32_t *host);
}  // namespace glimmer