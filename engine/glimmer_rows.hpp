// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Jose Herbas
// Muse Glimmer 1.5 · the step's (1..32 rows) GEMMs of fractional_q4 g256 matrices on int8 activations, from weights stored as DPAS
// operands (glimmer_pf.hpp: pf_pack, pf_so). A row's bits do not depend on the step's rows.
#pragma once
#include <cstdint>
#include <sycl/sycl.hpp>

namespace glimmer {
using bf16 = sycl::ext::oneapi::bfloat16;
// codes int8 [rows][k], as / rs fp32 [k / 128][32 rows]: scales and sums of A per 128 k (k::w4a8_rows_quant_frac's); s fp16 [k / 256][n],
// o fp16 bits [k / 256][n]: w = (q + o) s. mm: c fp32 [rows][n]; glu: n = 2 n_half (gate | up), h bf16 [rows][n_half] = swiglu.
// shape 0: a work-group a tile, k in 8 parts; 6, 7: groups that stay for the whole kernel, k in 8 and in 4 parts. hot: the first tiles are read through
// the L2, where the kernels before asked for them
sycl::event rows_mm(sycl::queue &q, int rows, const uint8_t *codes, const float *as, const float *rs, const uint8_t *w, const sycl::half *s, const uint16_t *o,
                    float *c, int n, int k, int shape = 0, int hot = 0);
// mm, the result as int8 [rows][n] with a scale for every 32 columns [n / 32] behind each row (stride bytes from row to row) in host memory; then, by
// the last group to end, flag = seq (count: a zero in the card's memory)
sycl::event rows_mm_host8(sycl::queue &q, int rows, const uint8_t *codes, const float *as, const float *rs, const uint8_t *w, const sycl::half *s, const uint16_t *o,
                          uint8_t *host, int stride, uint32_t *flag, uint32_t seq, uint32_t *count, int n, int k, int hot = 0);
sycl::event rows_glu(sycl::queue &q, int rows, const uint8_t *codes, const float *as, const float *rs, const uint8_t *w, const sycl::half *s, const uint16_t *o,
                     const float *silu_tab, bf16 *h, int n_half, int k, int shape = 0, int hot = 0);
}  // namespace glimmer