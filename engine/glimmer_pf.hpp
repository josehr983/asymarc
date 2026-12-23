// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Jose Herbas
// Muse Glimmer 1.5 · many-row (prefill) GEMMs of fractional_q4 g256 matrices on int8 activations, 256 GRF.
#pragma once
#include <cstdint>
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <sycl/sycl.hpp>

namespace glimmer {
using bf16 = sycl::ext::oneapi::bfloat16;

// bench: raw DPAS rate. kind 0 = s8 x s4, 1 = s8 x s8, 2 = bf16. Returns the event; ops = threads x iters x 8 calls x 8192 (bf16: 4096)
sycl::event xmx_peak(sycl::queue &q, int threads, int iters, int kind, int *sink);

// A [m][k] bf16 -> int8 codes in DPAS order + fp32 scales per (row, 256 / sg k), group-major [sg k/256][lds], and per
// (row, 256-k group: the weights' own) the exact sum of code x scale, sums [k/256][lds].
// Codes: [32-k call][8-row block][8 rows][32 k], 256 bytes per block (one DPAS operand); rows padded to 32.
// mask (or null): [k] uint16, 0 at the outlier channels: they get code 0 and go through pf_outliers / pf_gemm's ow instead,
// so a handful of channels far above the rest no longer sets their group's scale.
constexpr int kPfOut = 16;  // outlier channels per matrix: one bf16 DPAS
inline int pf_lds(int m) { return (m + 31) / 32 * 32; }
inline size_t pf_code_at(int m, int r, int kk) { return (static_cast<size_t>(kk / 32) * (pf_lds(m) / 8) + r / 8) * 256 + (r % 8) * 32 + kk % 32; }
inline size_t pf_codes_bytes(int m, int k) { return static_cast<size_t>(pf_lds(m)) * k; }
sycl::event pf_quant(sycl::queue &q, int m, int k, const bf16 *a, int8_t *codes, float *scl, float *sums, int sg = 1, const uint16_t *mask = nullptr, bf16 *sb = nullptr);
// sb: the sums again as the offsets' DPAS operands, bf16 [k/256 / 16][row block][8 rows][16 groups] (pf_sb_bytes); sums may then be null
inline size_t pf_sb_bytes(int m, int k) { return static_cast<size_t>((k / 256 + 15) / 16) * (pf_lds(m) / 8) * 256; }
// ao [pf_lds(m)][16] bf16 = a's outlier channels ch [16]
sycl::event pf_outliers(sycl::queue &q, int m, int k, const bf16 *a, const int *ch, bf16 *ao);

// c [m][n] fp32 = codes x W (+ ao x ow); W: nib blocks (pack_w4_ct_rows), s / off fp16 per 256-k group [k/256][n];
// ow (or null): [n/16][8 pairs of channels][16 columns][2] bf16, the outlier channels' weights.
// GLU (h != null): W = [gate | up], h [m][n / 2] = bf16(g sigmoid(g) u).
sycl::event pf_gemm(sycl::queue &q, int m, int n, int k, const int8_t *codes, const float *scl, const float *sums, const uint8_t *w, const sycl::half *s,
                    const uint16_t *off, float *c, bf16 *h, int sg = 1, const bf16 *ow = nullptr, const bf16 *ao = nullptr, int shape = 0);
// The same product from weights stored as DPAS operands (pf_pack: the packed blocks, reordered within each 64 bytes): nothing staged, no
// barriers; the offsets' term = pf_quant's sb x so (pf_so: (8 + offset) x scale, in DPAS order), as a DPAS.
void pf_pack(const uint8_t *in, uint8_t *out, size_t bytes);
size_t pf_so_elems(int n, int k);
sycl::event pf_so(sycl::queue &q, int n, int k, const sycl::half *s, const uint16_t *off, bf16 *so);
sycl::event pf_gemm_direct(sycl::queue &q, int m, int n, int k, const int8_t *codes, const float *scl, const bf16 *sb, const uint8_t *w, const sycl::half *s,
                           const bf16 *so, float *c, bf16 *h, int sg = 1, const bf16 *ow = nullptr, const bf16 *ao = nullptr, int shape = 0, int nout = 1, int ldh = 0);
// shape: + 1 = prefetch; + 16 x (1, 2, 3) = 256, 128, 64 rows per work-group (0: by m).  nout: sets of 16 outlier channels: ao [nout][pf_lds(m)][16], ow [nout][n/16][256]; ldh: h's row stride (0 = n / 2)
}  // namespace glimmer