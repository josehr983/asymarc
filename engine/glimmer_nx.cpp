// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Jose Herbas
// See glimmer_nx.hpp.
#include "glimmer_nx.hpp"

#include <limits>
#include <stdexcept>
#include <sycl/ext/intel/esimd.hpp>

namespace glimmer {
namespace {
namespace esimd = sycl::ext::intel::esimd;
using bf16 = sycl::ext::oneapi::bfloat16;
using F128 = esimd::simd<float, 128>;
using CH = esimd::cache_hint;
constexpr int kIt = kNxH / 256;  // items a row: 256 columns each
constexpr float kEps = 1e-5f, kPostEps = 1e-8f;
constexpr uint64_t kLimit = 2800000000ull;
constexpr auto kA64 = esimd::properties{esimd::alignment<64>};
constexpr auto kUc = esimd::properties{esimd::cache_hint_L1<CH::uncached>, esimd::cache_hint_L2<CH::uncached>, esimd::alignment<64>};
constexpr auto kUc32 = esimd::properties{esimd::cache_hint_L1<CH::uncached>, esimd::cache_hint_L2<CH::uncached>, esimd::alignment<32>};

inline float rinv(float ms) SYCL_ESIMD_FUNCTION {
  esimd::simd<float, 8> v(ms);
  v = esimd::sqrt(v);
  return 1.f / v[0];
}
inline void sys_fence() SYCL_ESIMD_FUNCTION { esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::system>(); }
inline void wait_flag(const uint32_t *flag, uint32_t seq, uint32_t *err) SYCL_ESIMD_FUNCTION {
  const uint64_t t0 = esimd::rdtsc();
  while (true) {
    sys_fence();
    if (esimd::block_load<uint32_t, 16>(flag, kUc)[0] >= seq) break;
    if (esimd::rdtsc() - t0 > kLimit) {
      esimd::block_store<uint32_t, 16>(err, esimd::simd<uint32_t, 16>(2u), kUc);
      break;
    }
  }
}
// an item's partial sum -> the row's, the items' in order
inline float together(int slot, int t, float part) SYCL_ESIMD_FUNCTION {
  esimd::slm_scalar_store<float>(static_cast<uint32_t>(slot * 128 + t * 4), part);
  esimd::barrier();
  esimd::simd<float, 32> a = esimd::slm_block_load<float, 32>(static_cast<uint32_t>(slot * 128));
  return esimd::reduce<float>(esimd::simd<float, kIt>(a.select<kIt, 1>(0)), std::plus<>());
}
// 256 columns as int8: k::w4a8_rows_quant_frac's bits
inline esimd::simd<float, 2> quant(esimd::simd<bf16, 256> b, int row, int t, uint8_t *codes, float *as, float *rs, esimd::simd<int8_t, 256> &c) SYCL_ESIMD_FUNCTION {
  esimd::simd<float, 2> sv(0.f);
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const F128 x = esimd::simd<bf16, 128>(b.select<128, 1>(i * 128));
    const float amax = esimd::hmax<float>(esimd::abs(x));
    float inv = 0.f, s = 0.f;
    if (amax > 0.f) inv = esimd::div_ieee(127.f, amax), s = esimd::div_ieee(amax, 127.f);
    F128 r = esimd::rnde<float, 128>(x * inv);
    r = esimd::max(esimd::min(r, 127.f), -127.f);
    c.select<128, 1>(i * 128) = esimd::simd<int8_t, 128>(r);
    as[(2 * t + i) * 32 + row] = s, rs[(2 * t + i) * 32 + row] = esimd::reduce<float>(r, std::plus<>()) * s;
    sv[i] = s;
  }
  esimd::block_store<int8_t, 256>(reinterpret_cast<int8_t *>(codes) + static_cast<size_t>(row) * kNxH + t * 256, c, kA64);
  return sv;
}
// tv += the other card's part, once it is there
inline void add_part(const NxFrom &in, int row, int t, F128 *tv) SYCL_ESIMD_FUNCTION {
  if (t == 0) wait_flag(in.flag, in.seq, in.err);
  esimd::barrier();
  const uint8_t *p = in.part + static_cast<size_t>(row) * kNxPart;
  esimd::simd<int8_t, 256> c = esimd::block_load<int8_t, 256>(reinterpret_cast<const int8_t *>(p) + t * 256, kUc);
  const esimd::simd<float, 8> sc = esimd::block_load<float, 8>(reinterpret_cast<const float *>(p + kNxH) + t * 8, kUc32);
#pragma unroll
  for (int b = 0; b < 2; ++b) {
    F128 x = esimd::simd<int8_t, 128>(c.select<128, 1>(b * 128));
#pragma unroll
    for (int g = 0; g < 4; ++g) x.select<32, 1>(g * 32) *= static_cast<float>(sc[b * 4 + g]);
    tv[b] += x;
  }
}
// a row's codes and scales to the other card; the last row to finish raises the flag
inline void send_row(const NxTo &out, int rows, int row, int t, esimd::simd<int8_t, 256> c, esimd::simd<float, 2> sv) SYCL_ESIMD_FUNCTION {
  uint8_t *to = out.rows + static_cast<size_t>(row) * kNxLink;
  esimd::block_store<int8_t, 256>(reinterpret_cast<int8_t *>(to) + t * 256, c, kUc);
  esimd::slm_block_store<float, 2>(static_cast<uint32_t>(512 + t * 8), sv);
  sys_fence();
  esimd::barrier();
  if (t) return;
  const esimd::simd<float, 64> all = esimd::slm_block_load<float, 64>(512);
  esimd::block_store<float, 64>(reinterpret_cast<float *>(to + kNxH), all, kUc);
  sys_fence();
  const esimd::simd<uint32_t, 1> before = esimd::atomic_update<esimd::atomic_op::inc, uint32_t, 1>(out.count, esimd::simd<uint32_t, 1>(0u));
  if (static_cast<uint32_t>(before[0]) != static_cast<uint32_t>(rows - 1)) return;
  esimd::atomic_update<esimd::atomic_op::store, uint32_t, 1>(out.count, esimd::simd<uint32_t, 1>(0u), esimd::simd<uint32_t, 1>(0u));
  sys_fence();
  esimd::block_store<uint32_t, 16>(out.flag, esimd::simd<uint32_t, 16>(out.seq), kUc);
}
}  // namespace

sycl::event nx_norm(sycl::queue &q, int rows, const float *tt, const float *wpost, float *res, const float *wnext, const float *v, float s, uint8_t *codes, float *as,
                    float *rs, bf16 *xn, NxFrom in, NxTo out, Ahead ah) {
  if (rows < 1 || rows > 32) throw std::invalid_argument("nx_norm: rows 1..32");
  constexpr int kMore = (kAheadItems + kIt - 1) / kIt;
  return q.parallel_for<class NxNorm>(sycl::nd_range<1>(static_cast<size_t>(rows + (ah.any() ? kMore : 0)) * kIt, kIt), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    esimd::slm_init<1024>();
    if (static_cast<int>(it.get_group(0)) >= rows) {
      ahead_all(ah, static_cast<int>(it.get_global_id(0)) - rows * kIt, kMore * kIt);
      return;
    }
    const int t = static_cast<int>(it.get_local_id(0)), row = static_cast<int>(it.get_group(0)), c0 = t * 256;
    const size_t at = static_cast<size_t>(row) * kNxH + c0;
    F128 tv[2], rv[2], vv[2];
#pragma unroll
    for (int b = 0; b < 2; ++b) tv[b] = esimd::block_load<float, 128>(tt + at + b * 128, kA64), rv[b] = esimd::block_load<float, 128>(res + at + b * 128, kA64);
    if (v) {
#pragma unroll
      for (int b = 0; b < 2; ++b) vv[b] = esimd::block_load<float, 128>(v + c0 + b * 128, kA64);
    }
    if (in.part) add_part(in, row, t, tv);
    const float sq0 = together(0, t, esimd::reduce<float>(F128(tv[0] * tv[0] + tv[1] * tv[1]), std::plus<>()));
    float sq = sq0;
    if (v) {
      const float dot = together(1, t, esimd::reduce<float>(F128(tv[0] * vv[0] + tv[1] * vv[1]), std::plus<>()));
      sq = sq0 + (s * s - 2.f * s) * dot * dot;
      const float a = s * dot;
      tv[0] -= a * vv[0], tv[1] -= a * vv[1];
    }
    const float r1 = rinv((sq > 0.f ? sq : 0.f) / kNxH + kPostEps);
#pragma unroll
    for (int b = 0; b < 2; ++b) {
      rv[b] += tv[b] * r1 * esimd::block_load<float, 128>(wpost + c0 + b * 128, kA64);
      esimd::block_store<float, 128>(res + at + b * 128, rv[b], kA64);
    }
    const float r2 = rinv(together(2, t, esimd::reduce<float>(F128(rv[0] * rv[0] + rv[1] * rv[1]), std::plus<>())) / kNxH + kEps);
    esimd::simd<bf16, 256> x;
#pragma unroll
    for (int b = 0; b < 2; ++b) x.select<128, 1>(b * 128) = esimd::simd<bf16, 128>(rv[b] * r2 * esimd::block_load<float, 128>(wnext + c0 + b * 128, kA64));
    if (xn) {
#pragma unroll
      for (int b = 0; b < 2; ++b) esimd::block_store<bf16, 128>(xn + at + b * 128, esimd::simd<bf16, 128>(x.select<128, 1>(b * 128)), kA64);
    }
    esimd::simd<int8_t, 256> c;
    const esimd::simd<float, 2> sv = quant(x, row, t, codes, as, rs, c);
    if (out.rows) send_row(out, rows, row, t, c, sv);
  });
}

sycl::event nx_first(sycl::queue &q, int rows, const uint8_t *host, const float *wnext, float *res, float *cs, uint8_t *codes, float *as, float *rs, bf16 *xn) {
  if (rows < 1 || rows > 32) throw std::invalid_argument("nx_first: rows 1..32");
  return q.parallel_for<class NxFirst>(sycl::nd_range<1>(static_cast<size_t>(rows) * kIt, kIt), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    esimd::slm_init<1024>();
    const int t = static_cast<int>(it.get_local_id(0)), row = static_cast<int>(it.get_group(0));
    const size_t at = static_cast<size_t>(row) * kNxH + t * 256;
    const uint8_t *in = host + static_cast<size_t>(row) * kNxIn;
    esimd::simd<uint8_t, 128> nb = esimd::block_load<uint8_t, 128>(in + t * 128, kUc);
    const esimd::simd<float, 64> hd = esimd::block_load<float, 64>(reinterpret_cast<const float *>(in + kNxInScl), kUc);
    if (t < 2) esimd::block_store<float, 64>(cs + row * 128 + t * 64, esimd::block_load<float, 64>(reinterpret_cast<const float *>(in + kNxInRope) + t * 64, kUc), kA64);
    const float sc = hd[t], of = hd[26 + t], r = hd[52];
    F128 v[2];
#pragma unroll
    for (int b = 0; b < 2; ++b) {
      const esimd::simd<uint8_t, 64> n = nb.select<64, 1>(b * 64);
      v[b].select<64, 2>(0) = esimd::simd<float, 64>(esimd::simd<uint8_t, 64>(n & uint8_t(15))), v[b].select<64, 2>(1) = esimd::simd<float, 64>(esimd::simd<uint8_t, 64>(n >> 4));
      v[b] = (v[b] + of) * sc * r;
      esimd::block_store<float, 128>(res + at + b * 128, v[b], kA64);
    }
    const float r2 = rinv(together(0, t, esimd::reduce<float>(F128(v[0] * v[0] + v[1] * v[1]), std::plus<>())) / kNxH + kEps);
    esimd::simd<bf16, 256> x;
#pragma unroll
    for (int b = 0; b < 2; ++b) x.select<128, 1>(b * 128) = esimd::simd<bf16, 128>(v[b] * r2 * esimd::block_load<float, 128>(wnext + t * 256 + b * 128, kA64));
    if (xn) {
#pragma unroll
      for (int b = 0; b < 2; ++b) esimd::block_store<bf16, 128>(xn + at + b * 128, esimd::simd<bf16, 128>(x.select<128, 1>(b * 128)), kA64);
    }
    esimd::simd<int8_t, 256> c;
    quant(x, row, t, codes, as, rs, c);
  });
}

sycl::event nx_recv(sycl::queue &q, int rows, const uint8_t *host, uint8_t *codes, float *as, float *rs, const uint32_t *flag, uint32_t *err, uint32_t seq) {
  if (rows < 1 || rows > 32) throw std::invalid_argument("nx_recv: rows 1..32");
  return q.parallel_for<class NxRecv>(sycl::nd_range<1>(static_cast<size_t>(rows) * (kIt + 1), kIt + 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    esimd::slm_init<256>();
    const int t = static_cast<int>(it.get_local_id(0)), row = static_cast<int>(it.get_group(0));
    if (t == 0) wait_flag(flag, seq, err);
    esimd::barrier();
    const uint8_t *in = host + static_cast<size_t>(row) * kNxLink + t * 256;
    if (t == kIt) {
      esimd::slm_block_store<float, 64>(0, esimd::block_load<float, 64>(reinterpret_cast<const float *>(in), kUc));
      esimd::barrier();
      return;
    }
    esimd::simd<int8_t, 256> c = esimd::block_load<int8_t, 256>(reinterpret_cast<const int8_t *>(in), kUc);
    esimd::block_store<int8_t, 256>(reinterpret_cast<int8_t *>(codes) + static_cast<size_t>(row) * kNxH + t * 256, c, kA64);
    esimd::simd<float, 2> sum;
#pragma unroll
    for (int i = 0; i < 2; ++i) sum[i] = esimd::reduce<float>(F128(esimd::simd<int8_t, 128>(c.select<128, 1>(i * 128))), std::plus<>());
    esimd::barrier();
    const esimd::simd<float, 2> sv = esimd::slm_block_load<float, 2>(static_cast<uint32_t>(t * 8));
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const float s = sv[i], m = sum[i];
      as[(2 * t + i) * 32 + row] = s, rs[(2 * t + i) * 32 + row] = m * s;
    }
  });
}

sycl::event nx_quant(sycl::queue &q, int rows, const bf16 *x, uint8_t *codes, float *as, float *rs, NxTo out) {
  if (rows < 1 || rows > 32) throw std::invalid_argument("nx_quant: rows 1..32");
  return q.parallel_for<class NxQuant>(sycl::nd_range<1>(static_cast<size_t>(rows) * kIt, kIt), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    esimd::slm_init<1024>();
    const int t = static_cast<int>(it.get_local_id(0)), row = static_cast<int>(it.get_group(0));
    const bf16 *p = x + static_cast<size_t>(row) * kNxH + t * 256;
    esimd::simd<bf16, 256> v;
#pragma unroll
    for (int b = 0; b < 2; ++b) v.select<128, 1>(b * 128) = esimd::block_load<bf16, 128>(p + b * 128, kA64);
    esimd::simd<int8_t, 256> c;
    const esimd::simd<float, 2> sv = quant(v, row, t, codes, as, rs, c);
    if (out.rows) send_row(out, rows, row, t, c, sv);
  });
}

sycl::event nx_sum(sycl::queue &q, int rows, const float *tt, bf16 *x, NxFrom in) {
  if (rows < 1 || rows > 32) throw std::invalid_argument("nx_sum: rows 1..32");
  return q.parallel_for<class NxSum>(sycl::nd_range<1>(static_cast<size_t>(rows) * kIt, kIt), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const int t = static_cast<int>(it.get_local_id(0)), row = static_cast<int>(it.get_group(0));
    const size_t at = static_cast<size_t>(row) * kNxH + t * 256;
    F128 tv[2];
#pragma unroll
    for (int b = 0; b < 2; ++b) tv[b] = esimd::block_load<float, 128>(tt + at + b * 128, kA64);
    add_part(in, row, t, tv);
#pragma unroll
    for (int b = 0; b < 2; ++b) esimd::block_store<bf16, 128>(x + at + b * 128, esimd::simd<bf16, 128>(tv[b]), kA64);
  });
}

sycl::event nx_argmax(sycl::queue &q, const float *x, int ld, int rows, int n, int base, uint32_t *host) {
  constexpr int kB = 64, kC = 64 * kB;
  if (rows < 1 || n < kB || n % kB || n > 64 * kC || ld < n) throw std::invalid_argument("nx_argmax: shape");
  const int items = (n + kC - 1) / kC;
  return q.parallel_for<class NxArgmax>(sycl::nd_range<1>(static_cast<size_t>(rows) * items, items), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    esimd::slm_init<512>();
    const int t = static_cast<int>(it.get_local_id(0)), row = static_cast<int>(it.get_group(0)), nb = (n - t * kC) / kB;
    const float *p = x + static_cast<size_t>(row) * ld + static_cast<size_t>(t) * kC;
    constexpr float kLow = -std::numeric_limits<float>::infinity();
    esimd::simd<float, 64> m(kLow);
#pragma unroll
    for (int g = 0; g < 64; g += 8) {
      if (g >= nb) break;
      esimd::simd<float, kB> v[8];
#pragma unroll
      for (int b = 0; b < 8; ++b)
        if (g + b < nb) v[b] = esimd::block_load<float, kB>(p + (g + b) * kB, kA64);
#pragma unroll
      for (int b = 0; b < 8; ++b)
        if (g + b < nb) m[g + b] = esimd::hmax<float>(v[b]);
    }
    auto first = [](esimd::simd<float, 64> v, float x) SYCL_ESIMD_FUNCTION {
      const uint32_t lo = esimd::pack_mask(esimd::simd<float, 32>(v.select<32, 1>(0)) == x), hi = esimd::pack_mask(esimd::simd<float, 32>(v.select<32, 1>(32)) == x);
      return lo ? static_cast<int>(esimd::fbl(lo)) : hi ? 32 + static_cast<int>(esimd::fbl(hi)) : -1;
    };
    const float mx = esimd::hmax<float>(m);
    int at = mx > kLow ? first(m, mx) : -1;
    if (at >= 0) at = at * kB + first(esimd::block_load<float, kB>(p + at * kB, kA64), mx) + t * kC;
    esimd::slm_scalar_store<float>(static_cast<uint32_t>(t * 4), at >= 0 ? mx : kLow);
    esimd::slm_scalar_store<int>(static_cast<uint32_t>(256 + t * 4), at);
    esimd::barrier();
    if (t) return;
    float best = kLow;
    int bi = -1;
    for (int i = 0; i < items; ++i) {  // in the columns' order: the first of equals stays
      const float v = esimd::slm_scalar_load<float>(static_cast<uint32_t>(i * 4));
      const int j = esimd::slm_scalar_load<int>(static_cast<uint32_t>(256 + i * 4));
      if (j >= 0 && (bi < 0 || v > best)) best = v, bi = j;
    }
    esimd::simd<uint32_t, 16> o(0u);
    o[0] = sycl::bit_cast<uint32_t>(best), o[1] = static_cast<uint32_t>(bi < 0 ? -1 : base + bi);
    esimd::block_store<uint32_t, 16>(host + row * 16, o, kUc);
    sys_fence();
  });
}
sycl::event nx_ahead(sycl::queue &q, Ahead ah) {
  constexpr int T = 512;
  return q.parallel_for<class NxAhead>(sycl::range<1>(T), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL { ahead_all(ah, static_cast<int>(id[0]), T); });
}
}  // namespace glimmer
