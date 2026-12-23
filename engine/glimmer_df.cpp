// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Jose Herbas
// Muse Glimmer 1.5: kernels of the DFlash 2 drafter's pass (see glimmer_df.hpp)
#include "glimmer_df.hpp"

#include <limits>
#include <stdexcept>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>

namespace glimmer {
namespace {
namespace esimd = sycl::ext::intel::esimd;
using bf16 = sycl::ext::oneapi::bfloat16;
constexpr int kBlk = 64, kChunk = 4096;

// the order-preserving 16-bit image of a value rounded to bf16 (0: NaN)
template <int N>
inline esimd::simd<uint16_t, N> image(esimd::simd<float, N> x) SYCL_ESIMD_FUNCTION {
  esimd::simd<bf16, N> h = x;
  esimd::simd<uint16_t, N> b = h.template bit_cast_view<uint16_t>();
  const esimd::simd<uint16_t, N> mag = b & uint16_t(0x7fff);
  b.merge(esimd::simd<uint16_t, N>(0), b == uint16_t(0x8000));
  esimd::simd<uint16_t, N> o = b | uint16_t(0x8000);
  const esimd::simd<uint16_t, N> nb = ~b, sg = b & uint16_t(0x8000);
  o.merge(nb, sg != uint16_t(0));
  o.merge(esimd::simd<uint16_t, N>(0), mag > uint16_t(0x7f80));
  return o;
}
}  // namespace

sycl::event df_top16(sycl::queue &q, const float *logits, int ld, int rows, int n, int col_base, uint16_t *mx, uint64_t *keys) {
  if (rows < 1 || n < kBlk || n % kBlk || ld < n) throw std::invalid_argument("df_top16: shape");
  const int chunks = (n + kChunk - 1) / kChunk;
  // every 64 logits' greatest, as its image
  q.parallel_for<class DfTopMax>(sycl::range<1>(static_cast<size_t>(rows) * chunks), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
    const int r = static_cast<int>(id[0]) / chunks, ch = static_cast<int>(id[0]) % chunks, nb = (n - ch * kChunk) / kBlk;
    const float *x = logits + static_cast<size_t>(r) * ld + static_cast<size_t>(ch) * kChunk;
    esimd::simd<float, 64> m(-std::numeric_limits<float>::infinity());
#pragma unroll
    for (int g = 0; g < 64; g += 8) {
      if (g >= nb) break;
      esimd::simd<float, 64> v[8];
#pragma unroll
      for (int b = 0; b < 8; ++b)
        if (g + b < nb) v[b] = esimd::block_load<float, 64>(x + (g + b) * kBlk);
#pragma unroll
      for (int b = 0; b < 8; ++b)
        if (g + b < nb) m[g + b] = esimd::hmax<float>(v[b]);
    }
    esimd::simd<uint16_t, 64> o = image<64>(m);
    o.merge(esimd::simd<uint16_t, 64>(0), esimd::simd<int, 64>(0, 1) >= nb);
    esimd::block_store<uint16_t, 64>(mx + id[0] * 64, o, esimd::properties{esimd::alignment<128>});
  });
  return q.parallel_for<class DfTopPick>(sycl::range<1>(static_cast<size_t>(rows)), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
    const int r = static_cast<int>(id[0]);
    const uint16_t *m = mx + static_cast<size_t>(r) * chunks * 64;
    const float *x = logits + static_cast<size_t>(r) * ld;
    // the 16th greatest of those: nothing below it is among the row's 16 best
    esimd::simd<uint16_t, 17> top(0);
    const esimd::simd<uint16_t, 17> lane(0, 1);
    const esimd::simd<uint16_t, 32> lane32(0, 1);
    for (int i = 0; i < chunks * 2; ++i) {
      esimd::simd<uint16_t, 32> v = esimd::block_load<uint16_t, 32>(m + i * 32);
      for (int guard = 0; guard < 16; ++guard) {
        const uint16_t t = esimd::hmax<uint16_t>(v);
        if (t <= static_cast<uint16_t>(top[15])) break;
        const esimd::simd<uint16_t, 16> cur = top.select<16, 1>(0);
        const int pos = static_cast<int>(esimd::cbit(static_cast<uint32_t>(esimd::pack_mask(cur >= t))));
        esimd::simd<uint16_t, 17> sh(t);
        sh.select<16, 1>(1) = cur;
        top.merge(sh, lane > pos);
        top.merge(esimd::simd<uint16_t, 17>(t), lane == pos);
        v.merge(esimd::simd<uint16_t, 32>(0), lane32 == static_cast<uint16_t>(esimd::fbl(static_cast<uint32_t>(esimd::pack_mask(v == t)))));
      }
    }
    uint32_t t0 = static_cast<uint16_t>(top[15]);
    if (t0 == 0) t0 = 1;
    esimd::simd<uint32_t, 17> img(0), idx(0);
    const esimd::simd<uint32_t, 17> ln(0, 1);
    for (int i = 0; i < chunks * 2; ++i) {
      const esimd::simd<uint16_t, 32> v = esimd::block_load<uint16_t, 32>(m + i * 32);
      uint32_t bits = esimd::pack_mask(v >= static_cast<uint16_t>(t0));
      while (bits) {
        const int b = i * 32 + static_cast<int>(esimd::fbl(bits));
        bits &= bits - 1;
        esimd::simd<uint16_t, 64> o = image<64>(esimd::block_load<float, 64>(x + static_cast<size_t>(b) * kBlk));
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          esimd::simd<uint16_t, 32> oh = o.select<32, 1>(h * 32);
          uint32_t w = esimd::pack_mask(oh >= static_cast<uint16_t>(t0));
          while (w) {
            const int c = static_cast<int>(esimd::fbl(w));
            w &= w - 1;
            const uint32_t val = static_cast<uint16_t>(oh[c]);
            if (val <= static_cast<uint32_t>(img[15])) continue;
            const esimd::simd<uint32_t, 16> ci = img.select<16, 1>(0), cx = idx.select<16, 1>(0);
            const uint32_t pos = esimd::cbit(static_cast<uint32_t>(esimd::pack_mask(ci >= val)));
            esimd::simd<uint32_t, 17> si(val), sx(static_cast<uint32_t>(b * kBlk + h * 32 + c));
            const esimd::simd<uint32_t, 17> ni = si, nx = sx;
            si.select<16, 1>(1) = ci, sx.select<16, 1>(1) = cx;
            img.merge(si, ln > pos), idx.merge(sx, ln > pos);
            img.merge(ni, ln == pos), idx.merge(nx, ln == pos);
          }
        }
      }
    }
    const esimd::simd<uint32_t, 16> im = img.select<16, 1>(0);
    esimd::simd<uint32_t, 16> lo = uint32_t(0xFFFFFFFEu - static_cast<uint32_t>(col_base)) - esimd::simd<uint32_t, 16>(idx.select<16, 1>(0));
    lo.merge(esimd::simd<uint32_t, 16>(0), im == 0u);
    esimd::simd<uint32_t, 32> k;
    k.select<16, 2>(0) = lo, k.select<16, 2>(1) = im;
    esimd::block_store<uint32_t, 32>(reinterpret_cast<uint32_t *>(keys + static_cast<size_t>(r) * 16), k,
                                     esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>, esimd::cache_hint_L2<esimd::cache_hint::uncached>, esimd::alignment<64>});
    esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::system>();
  });
}
}  // namespace glimmer