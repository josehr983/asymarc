// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Jose Herbas
// Muse Glimmer 1.5: kernels of the DFlash 2 drafter's pass where xenithium's own (kernels/drafter/dflash.hpp) are slow.
#pragma once
#include <cstddef>
#include <cstdint>
#include <sycl/sycl.hpp>

namespace glimmer {
// The 16 best of each row's n logits (n a multiple of 64) as k::df_topk's keys (the bf16 value's order, ties to the lower index), best first, in
// keys [rows][16] (host or device memory). mx: rows x ceil(n / 4096) x 64 words of scratch
sycl::event df_top16(sycl::queue &q, const float *logits, int ld, int rows, int n, int col_base, uint16_t *mx, uint64_t *keys);
}  // namespace glimmer