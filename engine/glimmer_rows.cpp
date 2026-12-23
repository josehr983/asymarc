// SPDX-License-Identifier: MIT AND Apache-2.0
// Copyright (c) 2026 Jose Herbas
// The structure follows src/kernels/gemm/w4a16_c32.hpp and src/kernels/moe/moe_aff_rows.cpp of Xenithium,
// Copyright 2026 Niluthon, Apache-2.0 (see THIRD_PARTY.md).
// Muse Glimmer 1.5 · the step's INT8 GEMMs from weights in DPAS order, 128 GRF (eight threads per vector engine: more loads in flight).
#include "glimmer_rows.hpp"

#include <algorithm>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <sycl/ext/intel/esimd.hpp>

namespace glimmer {
namespace {
namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;
constexpr int kW = 16, kBlk = 1024, kG = 128, kOp = 256, kLd = 32;

// 1 KB of weights. hot: the kernels before this one asked for it into the L2; else it streams past the caches
inline esimd::simd<uint8_t, kBlk> block(const uint8_t *p, bool hot) SYCL_ESIMD_FUNCTION {
  esimd::simd<uint8_t, kBlk> b;
  auto ld = [&](auto pr) SYCL_ESIMD_FUNCTION {
    b.select<512, 1>(0) = esimd::block_load<uint8_t, 512>(p, pr);
    b.select<512, 1>(512) = esimd::block_load<uint8_t, 512>(p + 512, pr);
  };
  using H = esimd::cache_hint;
  if (hot) ld(esimd::properties{esimd::alignment<64>, esimd::cache_hint_L1<H::uncached>, esimd::cache_hint_L2<H::cached>});
  else ld(esimd::properties{esimd::alignment<64>, esimd::cache_hint_L1<H::streaming>, esimd::cache_hint_L2<H::uncached>});
  return b;
}

// acc [R rows][16] += the tile's columns over the 128-k groups [g0, g1): exact int32 sums per group, then x (s_w x s_a) + ((8 + off) s_w) x sum a,
// the groups in k order. first: g0's weights, when they are here already.
template <int R>
inline void groups(esimd::simd<float, R * kW> &acc, const uint8_t *a8, const float *as, const float *rs, int k, int live, const uint8_t *w, const sycl::half *s,
                   const uint16_t *o, int n, int tile, int g0, int g1, const esimd::simd<uint8_t, kBlk> *first = nullptr, bool hot = false) SYCL_ESIMD_FUNCTION {
  constexpr int NC = (R + 7) / 8, RC = R >= 8 ? 8 : R;  // chains, rows per chain
  const int nt = n / kW;
  esimd::simd<uint8_t, kBlk> b;
  for (int g = g0; g < g1; ++g) {
    if (first && g == g0) b = *first;
    else b = block(w + (static_cast<size_t>(g) * nt + tile) * kBlk, hot);
    const esimd::simd<float, kW> sv = esimd::block_load<sycl::half, kW>(s + static_cast<size_t>(g / 2) * n + tile * kW);
    const esimd::simd<float, kW> ov = esimd::block_load<sycl::half, kW>(reinterpret_cast<const sycl::half *>(o) + static_cast<size_t>(g / 2) * n + tile * kW);
    const esimd::simd<float, kLd> sa = esimd::block_load<float, kLd>(as + static_cast<size_t>(g) * kLd), ra = esimd::block_load<float, kLd>(rs + static_cast<size_t>(g) * kLd);
    esimd::simd<int32_t, R * kW> gs(0);
#pragma unroll
    for (int cc = 0; cc < 4; ++cc) {
      esimd::simd<uint8_t, R * 32> at = esimd::load_2d<uint8_t, 32, R>(a8, k - 1, live - 1, k - 1, g * kG + cc * 32, 0);
#pragma unroll
      for (int ch = 0; ch < NC; ++ch) {
        auto gv = gs.template select<RC * kW, 1>(ch * 8 * kW);
        const esimd::simd<int32_t, RC * kW> cur = gv;
        gv = xmx::dpas<8, RC, int32_t, int32_t, uint8_t, uint8_t, xmx::dpas_argument_type::s4, xmx::dpas_argument_type::s8, RC * kW, kOp, RC * 32>(
            cur, esimd::simd<uint8_t, kOp>(b.template select<kOp, 1>(cc * kOp).read()), esimd::simd<uint8_t, RC * 32>(at.template select<RC * 32, 1>(ch * 8 * 32).read()));
      }
    }
    const esimd::simd<float, kW> bv = (8.f + ov) * sv;
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const esimd::simd<float, kW> f = esimd::simd<int32_t, kW>(gs.template select<kW, 1>(r * kW).read());
      acc.template select<kW, 1>(r * kW) += f * (sv * static_cast<float>(sa[r]));
    }
#pragma unroll
    for (int r = 0; r < R; ++r) acc.template select<kW, 1>(r * kW) += bv * static_cast<float>(ra[r]);
  }
}

template <int KS, int R>
class RMm;
template <int KS, int R>
sycl::event mm(sycl::queue &q, int live, const uint8_t *a8, const float *as, const float *rs, const uint8_t *w, const sycl::half *s, const uint16_t *o, float *c, int n,
               int k, int hot = 0) {
  const int nt = n / kW, ng = k / kG;
  constexpr int kAcc = R * kW;
  return q.parallel_for<RMm<KS, R>>(sycl::nd_range<1>(static_cast<size_t>(nt) * KS, KS), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    esimd::slm_init<KS * kAcc * sizeof(float)>();
    const int tile = static_cast<int>(it.get_group(0)), part = static_cast<int>(it.get_local_id(0));
    esimd::simd<float, kAcc> acc(0.f);
    groups<R>(acc, a8, as, rs, k, live, w, s, o, n, tile, part * ng / KS, (part + 1) * ng / KS, nullptr, tile < hot);
    esimd::slm_block_store<float, kAcc>(static_cast<uint32_t>(part * kAcc * sizeof(float)), acc);
    esimd::barrier();
    for (int row = part; row < live; row += KS) {
      esimd::simd<float, kW> sum(0.f);
#pragma unroll
      for (int p = 0; p < KS; ++p) sum += esimd::slm_block_load<float, kW>(static_cast<uint32_t>((p * kAcc + row * kW) * sizeof(float)));
      sum.copy_to(c + static_cast<size_t>(row) * n + static_cast<size_t>(tile) * kW);
    }
  });
}

// The same by threads that stay for the whole kernel: G groups, group i on the tiles i, i + G, ... A tile's first weights are asked for before the one
// before it is summed up, so the memory keeps working through every group's sums (they come at about the same time on all of them).
int stay_groups(sycl::queue &q, int items, int tiles) {
  static std::mutex mu;  // the prefill has a thread per card
  const std::lock_guard<std::mutex> lk(mu);
  static std::unordered_map<void *, int> seen;
  auto &th = seen[&q];
  if (!th) th = static_cast<int>(q.get_device().get_info<sycl::info::device::max_compute_units>()) * 8;
  return std::min(tiles, th / items);
}
template <int KS, int R>
class RMmStay;
template <int KS, int R>
sycl::event mm_stay(sycl::queue &q, int live, const uint8_t *a8, const float *as, const float *rs, const uint8_t *w, const sycl::half *s, const uint16_t *o, float *c, int n,
                    int k, int hot = 0) {
  const int nt = n / kW, ng = k / kG, G = stay_groups(q, KS, nt);
  constexpr int kAcc = R * kW;
  return q.parallel_for<RMmStay<KS, R>>(sycl::nd_range<1>(static_cast<size_t>(G) * KS, KS), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    esimd::slm_init<KS * kAcc * sizeof(float)>();
    const int part = static_cast<int>(it.get_local_id(0)), g0 = part * ng / KS, g1 = (part + 1) * ng / KS;
    int tile = static_cast<int>(it.get_group(0));
    esimd::simd<uint8_t, kBlk> first = block(w + (static_cast<size_t>(g0) * nt + tile) * kBlk, tile < hot);
    while (true) {
      esimd::simd<float, kAcc> acc(0.f);
      groups<R>(acc, a8, as, rs, k, live, w, s, o, n, tile, g0, g1, &first, tile < hot);
      const int next = tile + G;
      if (next < nt) first = block(w + (static_cast<size_t>(g0) * nt + next) * kBlk, next < hot);
      esimd::slm_block_store<float, kAcc>(static_cast<uint32_t>(part * kAcc * sizeof(float)), acc);
      esimd::barrier();
      for (int row = part; row < live; row += KS) {
        esimd::simd<float, kW> sum(0.f);
#pragma unroll
        for (int p = 0; p < KS; ++p) sum += esimd::slm_block_load<float, kW>(static_cast<uint32_t>((p * kAcc + row * kW) * sizeof(float)));
        sum.copy_to(c + static_cast<size_t>(row) * n + static_cast<size_t>(tile) * kW);
      }
      if (next >= nt) break;
      esimd::barrier();
      tile = next;
    }
  });
}

// mm with the result as int8 in host memory: a group owns four tiles, a row's 64 columns are one store. The bytes cross the link while the other groups
// are still computing; the last group to end raises the flag.
template <int KS, int R>
class RMmHost8;
template <int KS, int R>
sycl::event mm_host8(sycl::queue &q, int live, const uint8_t *a8, const float *as, const float *rs, const uint8_t *w, const sycl::half *s, const uint16_t *o, uint8_t *host,
                     int stride, uint32_t *flag, uint32_t seq, uint32_t *count, int n, int k, int hot) {
  const int ng = k / kG;
  constexpr int kAcc = R * kW, TG = 4, kItems = TG * KS, kC = TG * kW;
  static_assert(kItems >= R);
  const uint32_t groups_n = static_cast<uint32_t>(n / kC);
  return q.parallel_for<RMmHost8<KS, R>>(sycl::nd_range<1>(static_cast<size_t>(n / kC) * kItems, kItems), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    using H = esimd::cache_hint;
    constexpr auto kUc = esimd::properties{esimd::cache_hint_L1<H::uncached>, esimd::cache_hint_L2<H::uncached>, esimd::alignment<64>};
    constexpr auto kUc8 = esimd::properties{esimd::cache_hint_L1<H::uncached>, esimd::cache_hint_L2<H::uncached>, esimd::alignment<8>};
    esimd::slm_init<kItems * kAcc * sizeof(float)>();
    const int t = static_cast<int>(it.get_group(0)), lid = static_cast<int>(it.get_local_id(0)), part = lid % KS;
    esimd::simd<float, kAcc> acc(0.f);
    groups<R>(acc, a8, as, rs, k, live, w, s, o, n, t * TG + lid / KS, part * ng / KS, (part + 1) * ng / KS, nullptr, t * TG < hot);
    esimd::slm_block_store<float, kAcc>(static_cast<uint32_t>(lid * kAcc * sizeof(float)), acc);
    esimd::barrier();
    if (lid < live) {
      esimd::simd<int8_t, kC> c;
      esimd::simd<float, 2> sc;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        esimd::simd<float, 2 * kW> v;
#pragma unroll
        for (int g = 0; g < 2; ++g) {
          esimd::simd<float, kW> sum(0.f);
#pragma unroll
          for (int p = 0; p < KS; ++p) sum += esimd::slm_block_load<float, kW>(static_cast<uint32_t>((((2 * h + g) * KS + p) * kAcc + lid * kW) * sizeof(float)));
          v.template select<kW, 1>(g * kW) = sum;
        }
        const float mx = esimd::hmax<float>(esimd::abs(v)), sv = (mx > 1e-20f ? mx : 1e-20f) * (1.f / 127.f);
        c.template select<2 * kW, 1>(h * 2 * kW) = esimd::simd<int8_t, 2 * kW>(esimd::rnde<float, 2 * kW>(v * (1.f / sv)));
        sc[h] = sv;
      }
      uint8_t *to = host + static_cast<size_t>(lid) * stride;
      esimd::block_store<int8_t, kC>(reinterpret_cast<int8_t *>(to) + t * kC, c, kUc);
      esimd::block_store<float, 2>(reinterpret_cast<float *>(to + n) + t * 2, sc, kUc8);
      esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::system>();
    }
    esimd::barrier();
    if (lid) return;
    const esimd::simd<uint32_t, 1> before = esimd::atomic_update<esimd::atomic_op::inc, uint32_t, 1>(count, esimd::simd<uint32_t, 1>(0u));
    if (static_cast<uint32_t>(before[0]) != groups_n - 1) return;
    esimd::atomic_update<esimd::atomic_op::store, uint32_t, 1>(count, esimd::simd<uint32_t, 1>(0u), esimd::simd<uint32_t, 1>(0u));
    esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::system>();
    esimd::block_store<uint32_t, 16>(flag, esimd::simd<uint32_t, 16>(seq), kUc);
  });
}

template <int KS, int R>
class RGlu;
template <int KS, int R>
sycl::event glu(sycl::queue &q, int live, const uint8_t *a8, const float *as, const float *rs, const uint8_t *w, const sycl::half *s, const uint16_t *o, const float *tab,
                bf16 *h, int n_half, int k, int hot = 0) {
  const int n = 2 * n_half, ht = n_half / kW, ng = k / kG;
  constexpr int kAcc = R * kW, kItems = 2 * KS;
  return q.parallel_for<RGlu<KS, R>>(sycl::nd_range<1>(static_cast<size_t>(ht) * kItems, kItems), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    esimd::slm_init<kItems * kAcc * sizeof(float)>();
    const int t = static_cast<int>(it.get_group(0)), lid = static_cast<int>(it.get_local_id(0)), part = lid % KS;
    esimd::simd<float, kAcc> acc(0.f);
    groups<R>(acc, a8, as, rs, k, live, w, s, o, n, t + lid / KS * ht, part * ng / KS, (part + 1) * ng / KS, nullptr, t < hot);
    esimd::slm_block_store<float, kAcc>(static_cast<uint32_t>(lid * kAcc * sizeof(float)), acc);
    esimd::barrier();
    for (int row = lid; row < live; row += kItems) {
      esimd::simd<float, kW> gs(0.f), us(0.f);
#pragma unroll
      for (int p = 0; p < KS; ++p) {
        gs += esimd::slm_block_load<float, kW>(static_cast<uint32_t>((p * kAcc + row * kW) * sizeof(float)));
        us += esimd::slm_block_load<float, kW>(static_cast<uint32_t>(((KS + p) * kAcc + row * kW) * sizeof(float)));
      }
      esimd::simd<bf16, kW> gb = gs;
      const esimd::simd<float, kW> uv = esimd::simd<bf16, kW>(us);
      const esimd::simd<uint32_t, kW> off = esimd::simd<uint32_t, kW>(gb.template bit_cast_view<uint16_t>().read()) * 4u;
      const esimd::simd<float, kW> sg = esimd::gather<float, kW>(tab, off);
      const esimd::simd<bf16, kW> hv = sg * uv;
      hv.copy_to(h + static_cast<size_t>(row) * n_half + static_cast<size_t>(t) * kW);
    }
  });
}
template <int KS, int R>
class RGluStay;
template <int KS, int R>
sycl::event glu_stay(sycl::queue &q, int live, const uint8_t *a8, const float *as, const float *rs, const uint8_t *w, const sycl::half *s, const uint16_t *o,
                     const float *tab, bf16 *h, int n_half, int k, int hot = 0) {
  constexpr int kAcc = R * kW, kItems = 2 * KS;
  const int n = 2 * n_half, nt = n / kW, ht = n_half / kW, ng = k / kG, G = stay_groups(q, kItems, ht);
  return q.parallel_for<RGluStay<KS, R>>(sycl::nd_range<1>(static_cast<size_t>(G) * kItems, kItems), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    esimd::slm_init<kItems * kAcc * sizeof(float)>();
    const int lid = static_cast<int>(it.get_local_id(0)), part = lid % KS, g0 = part * ng / KS, g1 = (part + 1) * ng / KS, side = lid / KS * ht;
    int t = static_cast<int>(it.get_group(0));
    esimd::simd<uint8_t, kBlk> first = block(w + (static_cast<size_t>(g0) * nt + t + side) * kBlk, t < hot);
    while (true) {
      esimd::simd<float, kAcc> acc(0.f);
      groups<R>(acc, a8, as, rs, k, live, w, s, o, n, t + side, g0, g1, &first, t < hot);
      const int next = t + G;
      if (next < ht) first = block(w + (static_cast<size_t>(g0) * nt + next + side) * kBlk, next < hot);
      esimd::slm_block_store<float, kAcc>(static_cast<uint32_t>(lid * kAcc * sizeof(float)), acc);
      esimd::barrier();
      for (int row = lid; row < live; row += kItems) {
        esimd::simd<float, kW> gs(0.f), us(0.f);
#pragma unroll
        for (int p = 0; p < KS; ++p) {
          gs += esimd::slm_block_load<float, kW>(static_cast<uint32_t>((p * kAcc + row * kW) * sizeof(float)));
          us += esimd::slm_block_load<float, kW>(static_cast<uint32_t>(((KS + p) * kAcc + row * kW) * sizeof(float)));
        }
        esimd::simd<bf16, kW> gb = gs;
        const esimd::simd<float, kW> uv = esimd::simd<bf16, kW>(us);
        const esimd::simd<uint32_t, kW> off = esimd::simd<uint32_t, kW>(gb.template bit_cast_view<uint16_t>().read()) * 4u;
        const esimd::simd<float, kW> sg = esimd::gather<float, kW>(tab, off);
        const esimd::simd<bf16, kW> hv = sg * uv;
        hv.copy_to(h + static_cast<size_t>(row) * n_half + static_cast<size_t>(t) * kW);
      }
      if (next >= ht) break;
      esimd::barrier();
      t = next;
    }
  });
}
}  // namespace

#define GLM_ROWS(F, KS, ...) \
  (rows <= 4 ? F<KS, 4>(__VA_ARGS__) : rows <= 8 ? F<KS, 8>(__VA_ARGS__) : rows <= 16 ? F<KS, 16>(__VA_ARGS__) : rows <= 24 ? F<KS, 24>(__VA_ARGS__) : F<KS, 32>(__VA_ARGS__))
sycl::event rows_mm(sycl::queue &q, int rows, const uint8_t *codes, const float *as, const float *rs, const uint8_t *w, const sycl::half *s, const uint16_t *o, float *c, int n,
                    int k, int shape, int hot) {
  if (rows < 1 || rows > 32 || n % kW || k % 256) throw std::invalid_argument("rows_mm: rows 1..32, n % 16, k % 256");
  switch (shape) {
    case 6: return GLM_ROWS(mm_stay, 8, q, rows, codes, as, rs, w, s, o, c, n, k, hot);
    case 7: return GLM_ROWS(mm_stay, 4, q, rows, codes, as, rs, w, s, o, c, n, k, hot);
    default: return GLM_ROWS(mm, 8, q, rows, codes, as, rs, w, s, o, c, n, k, hot);
  }
}
sycl::event rows_mm_host8(sycl::queue &q, int rows, const uint8_t *codes, const float *as, const float *rs, const uint8_t *w, const sycl::half *s, const uint16_t *o,
                          uint8_t *host, int stride, uint32_t *flag, uint32_t seq, uint32_t *count, int n, int k, int hot) {
  if (rows < 1 || rows > 32 || n % 64 || k % 256) throw std::invalid_argument("rows_mm_host8: rows 1..32, n % 64, k % 256");
  return GLM_ROWS(mm_host8, 8, q, rows, codes, as, rs, w, s, o, host, stride, flag, seq, count, n, k, hot);
}
sycl::event rows_glu(sycl::queue &q, int rows, const uint8_t *codes, const float *as, const float *rs, const uint8_t *w, const sycl::half *s, const uint16_t *o,
                     const float *silu_tab, bf16 *h, int n_half, int k, int shape, int hot) {
  if (rows < 1 || rows > 32 || n_half % kW || k % 256) throw std::invalid_argument("rows_glu: rows 1..32, n_half % 16, k % 256");
  switch (shape) {
    case 6: return GLM_ROWS(glu_stay, 8, q, rows, codes, as, rs, w, s, o, silu_tab, h, n_half, k, hot);
    case 7: return GLM_ROWS(glu_stay, 4, q, rows, codes, as, rs, w, s, o, silu_tab, h, n_half, k, hot);
    default: return GLM_ROWS(glu, 8, q, rows, codes, as, rs, w, s, o, silu_tab, h, n_half, k, hot);
  }
}
}  // namespace glimmer