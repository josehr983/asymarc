// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Jose Herbas
// See glimmer_da.hpp.
#include "glimmer_da.hpp"

#include <array>
#include <stdexcept>
#include <sycl/ext/intel/esimd.hpp>

namespace glimmer {
namespace {
namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;
using bf16 = sycl::ext::oneapi::bfloat16;
constexpr int kHD = 128, kKVH = kDaKVH, kQH = kDaQH, kG = kQH / kKVH;
constexpr float kScale = 0.08838834764831845f, kEps = 1e-6f;
using F16 = esimd::simd<float, 16>;
using F64 = esimd::simd<float, 64>;
using I16 = esimd::simd<int, 16>;
constexpr auto kA64 = esimd::properties{esimd::alignment<64>};
constexpr auto kA32 = esimd::properties{esimd::alignment<32>};

// norm, weights, rope
inline esimd::simd<float, 128> turned(const float *y, const bf16 *w, const bf16 *cs, const bf16 *sn, int pos) SYCL_ESIMD_FUNCTION {
  F64 a = esimd::block_load<float, 64>(y), b = esimd::block_load<float, 64>(y + 64);
  esimd::simd<float, 8> m((esimd::reduce<float>(a * a, std::plus<>()) + esimd::reduce<float>(b * b, std::plus<>())) / kHD + kEps);
  const float r = 1.f / esimd::sqrt(m)[0];
  a *= r * F64(esimd::block_load<bf16, 64>(w)), b *= r * F64(esimd::block_load<bf16, 64>(w + 64));
  const F64 c = esimd::block_load<bf16, 64>(cs + static_cast<size_t>(pos) * 64), s = esimd::block_load<bf16, 64>(sn + static_cast<size_t>(pos) * 64);
  esimd::simd<float, 128> v;
  v.select<64, 1>(0) = a * c - b * s, v.select<64, 1>(64) = b * c + a * s;
  return v;
}
inline float quant128(esimd::simd<float, 128> v, esimd::simd<int8_t, 128> &c) SYCL_ESIMD_FUNCTION {
  const float mx = esimd::hmax<float>(esimd::abs(v)), s = (mx > 1e-20f ? mx : 1e-20f) * (1.f / 127.f);
  c = esimd::simd<int8_t, 128>(esimd::rnde<float, 128>(v * (1.f / s)));
  return s;
}
// one key and its value into lane cc of a tile
inline void put(const float *yk, const float *yv, DaNorm nm, int pos, DaKv kv, size_t at, int cc) SYCL_ESIMD_FUNCTION {
  esimd::simd<int8_t, 128> c;
  kv.Sk[at * 16 + cc] = quant128(turned(yk, nm.kn, nm.cos, nm.sin, pos), c);
  esimd::scatter<uint32_t, 32>(reinterpret_cast<uint32_t *>(kv.K8 + at * 2048), esimd::simd<uint32_t, 32>(0, 64) + static_cast<uint32_t>(cc * 4),
                               esimd::simd<uint32_t, 32>(c.bit_cast_view<uint32_t>().read()));
  esimd::simd<bf16, 128> v = esimd::simd<float, 128>(esimd::block_load<float, 128>(yv));
  auto vw = v.bit_cast_view<uint16_t>();
  const esimd::simd<uint32_t, 16> lane(0, 4);
#pragma unroll
  for (int d = 0; d < 8; ++d)
    esimd::scatter<uint16_t, 16>(reinterpret_cast<uint16_t *>(kv.V + at * 2048), lane + static_cast<uint32_t>(d * 512 + (cc / 2) * 64 + (cc & 1) * 2),
                                 esimd::simd<uint16_t, 16>(vw.select<16, 1>(d * 16).read()));
}
inline int first_tile(int s, int win) { return (s - (win - 1) > 0 ? s - (win - 1) : 0) / 16; }
inline int tiles(int s, int win) { return (s > 0 ? (s - 1) / 16 - first_tile(s, win) + 1 : 0) + 1; }  // the context's and the block's
}  // namespace

int da_splits(sycl::queue &q, int s, int win) {
  static const int cores = static_cast<int>(q.get_device().get_info<sycl::info::device::max_compute_units>()) >= 160 ? 20 : 16;
  const int n = tiles(s, win);
  return n < cores ? n : cores;
}

sycl::event da_put(sycl::queue &q, int rows, const float *ykv, int p0, int ring, DaNorm nm, DaKv kv) {
  return q.parallel_for<class DaPut>(sycl::range<1>(static_cast<size_t>(rows) * kKVH), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
    const int r = static_cast<int>(id[0]) / kKVH, h = static_cast<int>(id[0]) % kKVH, p = p0 + r, pl = p % ring;
    const float *y = ykv + static_cast<size_t>(r) * 2 * kKVH * kHD;
    put(y + h * kHD, y + (kKVH + h) * kHD, nm, p, kv, static_cast<size_t>(pl / 16) * kKVH + h, pl % 16);
  });
}

sycl::event da_kvq(sycl::queue &q, int rows, const float *yq, const float *ykv, int s, DaNorm nm, uint8_t *q8, float *sq, DaKv blk) {
  constexpr int N = kQH + kKVH;
  return q.parallel_for<class DaKvq>(sycl::range<1>(static_cast<size_t>(rows) * N), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
    const int r = static_cast<int>(id[0]) / N, j = static_cast<int>(id[0]) % N, h = j - kQH;
    if (h >= 0) {
      const float *y = ykv + static_cast<size_t>(r) * 2 * kKVH * kHD;
      put(y + h * kHD, y + (kKVH + h) * kHD, nm, s + r, blk, static_cast<size_t>(h), r);
      return;
    }
    esimd::simd<int8_t, 128> c;
    sq[j * 16 + r] = quant128(turned(yq + static_cast<size_t>(r) * kQH * kHD + j * kHD, nm.qn, nm.cos, nm.sin, s + r), c) * kScale;
    auto w = c.bit_cast_view<uint8_t>();
#pragma unroll
    for (int g = 0; g < 4; ++g) esimd::block_store<uint8_t, 32>(q8 + j * 2048 + g * 512 + r * 32, esimd::simd<uint8_t, 32>(w.select<32, 1>(g * 32).read()), kA32);
  });
}

sycl::event da_decode(sycl::queue &q, int rows, int s, int win, int ring, const uint8_t *q8, const float *sq, DaKv kv, DaKv blk, float *part) {
  if (rows < 1 || rows > 16 || ring % 16) throw std::invalid_argument("da_decode: shape");
  constexpr int NR = 16, RING = 3, OPS = 12;
  const int ns = da_splits(q, s, win), nt = tiles(s, win), t_lo = first_tile(s, win), rt = ring / 16;
  const int j1 = s + rows - 1 - (win - 1);  // the last row's first key: tiles before it need every row's bound
  // A group: (key head, split), an item per query head, all rows. Tile i of the text's nt (the last: the block's own) is split i % ns's.
  return q.parallel_for<class DaDecode>(sycl::nd_range<1>(static_cast<size_t>(ns) * kKVH * kG, kG), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const int lid = static_cast<int>(it.get_local_id(0)), grp = static_cast<int>(it.get_group(0)), kvh = grp % kKVH, sp = grp / kKVH, h = kvh * kG + lid;
    const bool two = rows > 8;
    auto place = [&](int i) SYCL_ESIMD_FUNCTION { return i == nt - 1 ? static_cast<size_t>(kvh) : static_cast<size_t>((t_lo + i) % rt) * kKVH + kvh; };
    auto kat = [&](int i) SYCL_ESIMD_FUNCTION { return (i == nt - 1 ? blk.K8 : kv.K8) + place(i) * 2048; };
    auto vat = [&](int i) SYCL_ESIMD_FUNCTION { return reinterpret_cast<const uint8_t *>((i == nt - 1 ? blk.V : kv.V) + place(i) * 2048); };
    auto sat = [&](int i) SYCL_ESIMD_FUNCTION { return (i == nt - 1 ? blk.Sk : kv.Sk) + place(i) * 16; };
    // the group's tiles, asked for once, AHEAD tiles before their use (all of them at once are more than a core's L1): 24 pieces of 256 B and the scales
    static constexpr int AHEAD = 3;
    auto ask = [&](int i) SYCL_ESIMD_FUNCTION {
      constexpr auto kP = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::cached>, esimd::cache_hint_L2<esimd::cache_hint::cached>};
      if (i >= nt) return;
      if (lid == 0) esimd::prefetch<uint64_t, 8>(reinterpret_cast<const uint64_t *>(sat(i)), kP);
#pragma unroll
      for (int z = 0; z < 24; z += kG) esimd::prefetch<uint64_t, 32>(reinterpret_cast<const uint64_t *>(z + lid < 8 ? kat(i) + (z + lid) * 256 : vat(i) + (z + lid - 8) * 256), kP);
    };
#pragma unroll
    for (int j = 0; j < AHEAD; ++j) ask(sp + j * ns);
    const I16 pos = I16(0, 1) + s;
    esimd::simd<uint8_t, 512> qs[4];
#pragma unroll
    for (int g = 0; g < 4; ++g) qs[g] = esimd::block_load<uint8_t, 512>(q8 + h * 2048 + g * 512, kA64);
    const F16 sr = esimd::block_load<float, 16>(sq + h * 16, kA64);
    std::array<esimd::simd<float, NR * 16>, 8> o;
#pragma unroll
    for (int d = 0; d < 8; ++d) o[d] = 0.f;
    esimd::simd<float, NR * 16> l(0.f);
    esimd::simd<uint8_t, 512> buf[RING];
    auto fetch = [&](int i, int j, int slot) SYCL_ESIMD_FUNCTION { buf[slot] = esimd::block_load<uint8_t, 512>(j < 4 ? kat(i) + j * 512 : vat(i) + (j - 4) * 512, kA64); };
#pragma unroll
    for (int j = 0; j < RING; ++j) fetch(sp, j, j);
    for (int i = sp; i < nt; i += ns) {
      const bool own = i == nt - 1;
      ask(i + AHEAD * ns);
      const int tok0 = own ? s : (t_lo + i) * 16, ni = i + ns < nt ? i + ns : i;
      const F16 kr = esimd::block_load<float, 16>(sat(i), kA64);
      auto next = [&](int j) SYCL_ESIMD_FUNCTION { fetch(j < OPS ? i : ni, j < OPS ? j : j - OPS, j % RING); };
      esimd::simd<int, NR * 16> sc(0);
#pragma unroll
      for (int g = 0; g < 4; ++g) {
#pragma unroll
        for (int x = 0; x < 2; ++x) {
          if (x == 1 && !two) break;
          const esimd::simd<int, 128> c0 = sc.template select<128, 1>(x * 128);
          sc.template select<128, 1>(x * 128) = xmx::dpas<8, 8, int, int, uint8_t, uint8_t, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8, 128, 512, 256>(
              c0, buf[g % RING], esimd::simd<uint8_t, 256>(qs[g].template select<256, 1>(x * 256)));
        }
        next(g + RING);
      }
      const bool edge = own || tok0 + 15 >= s || tok0 < j1;
      const int hi = own ? s + rows - 1 : s - 1;
      const I16 key = I16(0, 1) + tok0;
      esimd::simd<bf16, NR * 16> p;
#pragma unroll
      for (int r = 0; r < NR; ++r) {
        if (r == 8 && !two) {
          p.template select<128, 1>(128) = bf16(0.f);
          break;
        }
        const float srr = sr[r];
        F16 w = I16(sc.template select<16, 1>(r * 16));
        w = esimd::exp(w * (kr * srr));  // |score| <= 42 with this drafter's norm weights
        if (edge) {
          const int lo = static_cast<int>(pos[r]) - (win - 1);
          w.merge(F16(0.f), (key > hi) | (key < lo));
        }
        const esimd::simd<bf16, 16> wb = w;
        l.template select<16, 1>(r * 16) += F16(wb);
        p.template select<16, 1>(r * 16) = wb;
      }
#pragma unroll
      for (int d = 0; d < 8; ++d) {
        esimd::simd<bf16, 256> b = buf[(4 + d) % RING].template bit_cast_view<bf16>();
#pragma unroll
        for (int x = 0; x < 2; ++x) {
          if (x == 1 && !two) break;
          const esimd::simd<float, 128> c0 = o[d].template select<128, 1>(x * 128);
          o[d].template select<128, 1>(x * 128) = xmx::dpas<8, 8, float, float, bf16, bf16>(c0, b, esimd::simd<bf16, 128>(p.template select<128, 1>(x * 128)));
        }
        next(4 + d + RING);
      }
    }
    for (int r = 0; r < rows; ++r) {
      float *dst = part + (static_cast<size_t>(r * kQH + h) * ns + sp) * kDaPart;
      esimd::simd<float, 128> v;
#pragma unroll
      for (int d = 0; d < 8; ++d) v.template select<16, 1>(d * 16) = o[d].template select<16, 1>(r * 16);
      esimd::block_store<float, 128>(dst, v, kA64);
      F16 t(0.f);
      t[0] = esimd::reduce<float>(F16(l.template select<16, 1>(r * 16)), std::plus<>());
      esimd::block_store<float, 16>(dst + 128, t, kA64);
    }
  });
}

sycl::event da_merge(sycl::queue &q, int rows, int ns, const float *part, int8_t *codes, float *as, float *rs) {
  constexpr int B = 8;
  return q.parallel_for<class DaMerge>(sycl::range<1>(static_cast<size_t>(rows) * kQH), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
    const int row = static_cast<int>(id[0]) / kQH, h = static_cast<int>(id[0]) % kQH;
    const float *base = part + static_cast<size_t>(id[0]) * ns * kDaPart;
    esimd::simd<float, 128> o(0.f), v[B];
    esimd::simd<float, 4> t[B], l(0.f);
    for (int s = 0; s < ns; s += B) {
#pragma unroll
      for (int i = 0; i < B; ++i)
        if (s + i < ns) v[i] = esimd::block_load<float, 128>(base + (s + i) * kDaPart), t[i] = esimd::block_load<float, 4>(base + (s + i) * kDaPart + 128);
#pragma unroll
      for (int i = 0; i < B; ++i)
        if (s + i < ns) o += v[i], l += t[i];
    }
    o *= 1.f / static_cast<float>(l[0]);
    esimd::simd<int8_t, 128> c;
    const float s = quant128(o, c);
    esimd::block_store<int8_t, 128>(codes + static_cast<size_t>(id[0]) * kHD, c, kA64);
    as[h * 32 + row] = s;
    rs[h * 32 + row] = static_cast<float>(esimd::reduce<int>(esimd::simd<int, 128>(c), std::plus<>())) * s;
  });
}
}  // namespace glimmer