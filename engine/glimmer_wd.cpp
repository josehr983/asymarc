// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Jose Herbas
// See glimmer_wd.hpp.
#include "glimmer_wd.hpp"

#include <array>
#include <stdexcept>
#include <sycl/ext/intel/esimd.hpp>

namespace glimmer {
namespace {
namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;
constexpr int kHD = kAttnHD, kQN = kAttnQH * kHD, kNatt = 2 * kQN + 2 * kAttnKVH * kHD;
constexpr float kScale = 0.08838834764831845f, kC = 40.f, kEps = 1e-5f, kQScale = 3.87f;  // the weights: exp(score - kC), |score| <= 43.8
using F16 = esimd::simd<float, 16>;
using F64 = esimd::simd<float, 64>;
using I16 = esimd::simd<int, 16>;
constexpr auto kA64 = esimd::properties{esimd::alignment<64>};
constexpr auto kA32 = esimd::properties{esimd::alignment<32>};

inline float rinv(float ms) SYCL_ESIMD_FUNCTION {
  esimd::simd<float, 8> v(ms);
  v = esimd::sqrt(v);
  return 1.f / v[0];
}
// 128 bf16 values as int8, one scale
inline float quant128(esimd::simd<float, 128> v, esimd::simd<int8_t, 128> &c, float lo) SYCL_ESIMD_FUNCTION {
  const float mx = esimd::hmax<float>(esimd::abs(v)), s = (mx > lo ? mx : lo) * (1.f / 127.f);
  c = esimd::simd<int8_t, 128>(esimd::rnde<float, 128>(v * (1.f / s)));
  return s;
}
// a key's lane of a tile (cc = 0..15)
inline void put_k(bf16 *K, uint8_t *K8, float *Sk, int cc, esimd::simd<bf16, 128> k, esimd::simd<int8_t, 128> c, float s) SYCL_ESIMD_FUNCTION {
  const esimd::simd<uint32_t, 32> off = esimd::simd<uint32_t, 32>(0, 64) + static_cast<uint32_t>(cc * 4);
  auto kd = k.bit_cast_view<uint32_t>();
  esimd::scatter<uint32_t, 32>(reinterpret_cast<uint32_t *>(K), off, esimd::simd<uint32_t, 32>(kd.select<32, 1>(0).read()));
  esimd::scatter<uint32_t, 32>(reinterpret_cast<uint32_t *>(K), off + 2048u, esimd::simd<uint32_t, 32>(kd.select<32, 1>(32).read()));
  esimd::scatter<uint32_t, 32>(reinterpret_cast<uint32_t *>(K8), off, esimd::simd<uint32_t, 32>(c.bit_cast_view<uint32_t>().read()));
  Sk[cc] = s;
}
inline void put_v(bf16 *V, int cc, esimd::simd<bf16, 128> v) SYCL_ESIMD_FUNCTION {
  const esimd::simd<uint32_t, 16> lane(0, 4);
  auto vw = v.bit_cast_view<uint16_t>();
#pragma unroll
  for (int d = 0; d < 8; ++d)
    esimd::scatter<uint16_t, 16>(reinterpret_cast<uint16_t *>(V), lane + static_cast<uint32_t>(d * 512 + (cc / 2) * 64 + (cc & 1) * 2), esimd::simd<uint16_t, 16>(vw.select<16, 1>(d * 16).read()));
}

// one row's weights over a tile: exp(int score x scales - kC), keys outside [lo, hi] at 0, rounded as V's products take them
inline esimd::simd<bf16, 16> weights(I16 sc, F16 kr, float sr, bool edge, int tok0, int lo, int hi) SYCL_ESIMD_FUNCTION {
  F16 w = sc;
  w = esimd::exp(w * (kr * sr) - kC);
  if (edge) {
    const I16 key = I16(0, 1) + tok0;
    w.merge(F16(0.f), (key > hi) | (key < lo));
  }
  return esimd::simd<bf16, 16>(w);
}
template <int NR>
inline void store_part(float *part, int row, int live, int h, int ns, int s, std::array<esimd::simd<float, NR * 16>, 8> &o, esimd::simd<float, NR * 16> &l) SYCL_ESIMD_FUNCTION {
  for (int r = 0; r < live; ++r) {
    float *dst = part + (static_cast<size_t>((row + r) * kAttnQH + h) * ns + s) * kWdPart;
    esimd::simd<float, 128> v;
#pragma unroll
    for (int d = 0; d < 8; ++d) v.template select<16, 1>(d * 16) = o[d].template select<16, 1>(r * 16);
    esimd::block_store<float, 128>(dst, v, kA64);
    F16 t(0.f);
    t[0] = esimd::reduce<float>(F16(l.template select<16, 1>(r * 16)), std::plus<>());
    esimd::block_store<float, 16>(dst + 128, t, kA64);
  }
}

template <int NS, int SG>
class WdDecode;
template <int NS, int SG>
sycl::event decode(sycl::queue &q, int rows, int p0, int win, int tb, const uint8_t *q8, const float *sq, WdKv kv, float *part, Branch br, WdKv sd, Ahead ah) {
  constexpr int KVH = kAttnKVH, WG = kAttnG, RING = 3, OPS = 12;
  const int nm = br.t ? br.nm : rows, last = br.t ? br.last : rows - 1, nside = rows - nm;
  const int T0 = p0 / 16, T1 = (p0 + last) / 16, ntail = T1 - T0 + 1;  // the tiles with this step's own keys
  const int ns = T1 + 1 < NS ? T1 + 1 : NS, mg = ns * KVH, sg = nside > 0 ? (nside + SG - 1) / SG * ntail * KVH : 0;
  const int tb0 = tb % ns;
  const int span = T1 - (p0 - (win - 1) > 0 ? p0 - (win - 1) : 0) / 16 + 1, passes = span / ns > 1 ? span / ns : 1;  // tiles a main thread goes over
  const int each = ah.any() ? (ah.lines() + mg * WG * passes - 1) / (mg * WG * passes) : 0;
  // Main groups: a (KV head, split), one item per Q head, all rows; in the splits of the last tiles the chain's only. Side groups: up to SG side
  // rows over one such split, from its first tile on. In its last tile a row takes its path's side nodes from sd: their scores (exact integers) put in
  // their lanes, their values by pairs of lanes.
  return q.parallel_for<WdDecode<NS, SG>>(sycl::nd_range<1>(static_cast<size_t>(mg + sg) * WG, WG), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const int lid = static_cast<int>(it.get_local_id(0)), grp = static_cast<int>(it.get_group(0));
    const int kvh = grp % KVH, h = kvh * kAttnG + lid;
    const int j0 = p0 - (win - 1) > 0 ? p0 - (win - 1) : 0, j1 = p0 + last - (win - 1) > 0 ? p0 + last - (win - 1) : 0, t_lo = j0 / 16;
    auto kat = [&](int t) SYCL_ESIMD_FUNCTION { return kv.K8 + (static_cast<size_t>(t) * KVH + kvh) * 2048; };
    auto vat = [&](int t) SYCL_ESIMD_FUNCTION { return reinterpret_cast<const uint8_t *>(kv.V) + (static_cast<size_t>(t) * KVH + kvh) * 4096; };
    auto sat = [&](int t) SYCL_ESIMD_FUNCTION { return kv.Sk + (static_cast<size_t>(t) * KVH + kvh) * 16; };
    auto ahead = [&](int t, int n) SYCL_ESIMD_FUNCTION {  // the group's tiles, asked for once: 24 pieces of 256 B a tile, and its scales
      constexpr auto kP = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::cached>, esimd::cache_hint_L2<esimd::cache_hint::cached>};
      if (lid < n) esimd::prefetch<uint64_t, 8>(reinterpret_cast<const uint64_t *>(sat(t + lid * ns)), kP);
      for (int i = lid; i < 24 * n; i += WG) {
        const int tt = t + i / 24 * ns, z = i % 24;
        esimd::prefetch<uint64_t, 32>(reinterpret_cast<const uint64_t *>(z < 8 ? kat(tt) + z * 256 : vat(tt) + (z - 8) * 256), kP);
      }
    };
    I16 pos = I16(0, 1);
    if (br.t) pos = esimd::block_load<int, 16>(br.t);
    pos += p0;
    if (grp < mg) {
      constexpr int NR = 16;
      const int s = grp / KVH;
      const bool own = nside > 0 && (s + 2 * ns - tb0 - T0 % ns) % ns < ntail;
      const int live = own ? nm : rows;
      const bool two = live > 8;
      esimd::simd<uint8_t, 512> qs[4];
#pragma unroll
      for (int g = 0; g < 4; ++g) qs[g] = esimd::block_load<uint8_t, 512>(q8 + h * 2048 + g * 512, kA64);
      const F16 sr = esimd::block_load<float, 16>(sq + h * 16, kA64);
      std::array<esimd::simd<float, NR * 16>, 8> o;
#pragma unroll
      for (int d = 0; d < 8; ++d) o[d] = 0.f;
      esimd::simd<float, NR * 16> l(0.f);
      const int t0 = t_lo + (s + 2 * ns - tb0 - t_lo % ns) % ns;
      if (t0 <= T1) {
        ahead(t0, (T1 - t0) / ns + 1);
        esimd::simd<uint8_t, 512> ring[RING];
        auto fetch = [&](int t, int i, int slot) SYCL_ESIMD_FUNCTION { ring[slot] = esimd::block_load<uint8_t, 512>(i < 4 ? kat(t) + i * 512 : vat(t) + (i - 4) * 512, kA64); };
#pragma unroll
        for (int j = 0; j < RING; ++j) fetch(t0, j, j);
        AheadAt aa;
        if (each) aa = ahead_start(ah, grp * WG + lid, mg * WG);
        for (int t = t0; t <= T1; t += ns) {
          const int tok0 = t * 16, nt = t + ns <= T1 ? t + ns : t;
          for (int z = 0; z < each; ++z)
            if (!ahead_one(ah, aa)) break;
          const F16 kr = esimd::block_load<float, 16>(sat(t), kA64);
          auto next = [&](int j) SYCL_ESIMD_FUNCTION { fetch(j < OPS ? t : nt, j < OPS ? j : j - OPS, j % RING); };
          esimd::simd<int, NR * 16> sc(0);
#pragma unroll
          for (int g = 0; g < 4; ++g) {
#pragma unroll
            for (int x = 0; x < 2; ++x) {
              if (x == 1 && !two) break;
              const esimd::simd<int, 128> c0 = sc.template select<128, 1>(x * 128);
              sc.template select<128, 1>(x * 128) = xmx::dpas<8, 8, int, int, uint8_t, uint8_t, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8, 128, 512, 256>(
                  c0, ring[g % RING], esimd::simd<uint8_t, 256>(qs[g].template select<256, 1>(x * 256)));
            }
            next(g + RING);
          }
          const bool edge = tok0 + 15 > p0 || tok0 < j1;
          esimd::simd<bf16, NR * 16> p;
#pragma unroll
          for (int r = 0; r < NR; ++r) {
            if (r == 8 && !two) {
              p.template select<128, 1>(128) = bf16(0.f);
              break;
            }
            const int pr = pos[r];
            const float srr = sr[r];
            const esimd::simd<bf16, 16> wb = weights(I16(sc.template select<16, 1>(r * 16)), kr, srr, edge, tok0, pr - (win - 1), pr);
            l.template select<16, 1>(r * 16) += F16(wb);
            p.template select<16, 1>(r * 16) = wb;
          }
#pragma unroll
          for (int d = 0; d < 8; ++d) {
            esimd::simd<bf16, 256> b = ring[(4 + d) % RING].template bit_cast_view<bf16>();
#pragma unroll
            for (int x = 0; x < 2; ++x) {
              if (x == 1 && !two) break;
              const esimd::simd<float, 128> c0 = o[d].template select<128, 1>(x * 128);
              o[d].template select<128, 1>(x * 128) = xmx::dpas<8, 8, float, float, bf16, bf16>(c0, b, esimd::simd<bf16, 128>(p.template select<128, 1>(x * 128)));
            }
            next(4 + d + RING);
          }
        }
      }
      store_part<NR>(part, 0, live, h, ns, s, o, l);
      return;
    }
    // ---- side rows a0.. over the split of tile T
    const int sgi = (grp - mg) / KVH, T = T0 + sgi % ntail, s = (T + tb0) % ns, a0 = nm + sgi / ntail * SG, live = rows - a0 < SG ? rows - a0 : SG;
    const int t0 = t_lo + (s + 2 * ns - tb0 - t_lo % ns) % ns;
    ahead(t0, (T - t0) / ns + 1);
    const bool far = nside > 8;  // the second tile of pairs
    esimd::simd<int, 16 * SG> paths;
    esimd::simd<uint8_t, 32 * SG> qs[4];
    esimd::simd<uint8_t, 512> sk[4], ring[RING];
    auto fetch = [&](int t, int i, int slot) SYCL_ESIMD_FUNCTION { ring[slot] = esimd::block_load<uint8_t, 512>(i < 4 ? kat(t) + i * 512 : vat(t) + (i - 4) * 512, kA64); };
    esimd::simd<uint32_t, 3 * 128> pairs[2];  // sixteen dims' values: the context tile's eight pairs of lanes, then the side rows' sixteen
    auto side_v = [&](int d) SYCL_ESIMD_FUNCTION {
      const auto *v = reinterpret_cast<const uint32_t *>(reinterpret_cast<const uint8_t *>(sd.V) + kvh * 2 * 4096 + d * 512);
      pairs[d % 2].template select<128, 1>(128) = esimd::block_load<uint32_t, 128>(v, kA64);
      if (far) pairs[d % 2].template select<128, 1>(256) = esimd::block_load<uint32_t, 128>(v + 1024, kA64);
    };
#pragma unroll
    for (int j = 0; j < RING; ++j) fetch(t0, j, j);
#pragma unroll
    for (int r = 0; r < SG; ++r)
      if (r < live) paths.template select<16, 1>(r * 16) = esimd::block_load<int, 16>(br.t + 32 + (a0 + r - nm) * 16, kA64);
#pragma unroll
    for (int g = 0; g < 4; ++g) qs[g] = esimd::block_load<uint8_t, 32 * SG>(q8 + h * 2048 + g * 512 + a0 * 32, kA32), sk[g] = esimd::block_load<uint8_t, 512>(sd.K8 + kvh * 2048 + g * 512, kA64);
    const esimd::simd<float, SG> sr = esimd::block_load<float, SG>(sq + h * 16 + a0);
    F16 skr = esimd::block_load<float, 16>(sd.Sk + kvh * 16, kA64);
    std::array<esimd::simd<float, SG * 16>, 8> o;
#pragma unroll
    for (int d = 0; d < 8; ++d) o[d] = 0.f;
    esimd::simd<float, SG * 16> l(0.f);
    for (int t = t0; t <= T; t += ns) {
      const int tok0 = t * 16, nt = t + ns <= T ? t + ns : t;
      const bool tail = t == T, edge = tail || tok0 + 15 > p0 || tok0 < j1;
      const F16 kr = esimd::block_load<float, 16>(sat(t), kA64);
      auto next = [&](int j) SYCL_ESIMD_FUNCTION { fetch(j < OPS ? t : nt, j < OPS ? j : j - OPS, j % RING); };
      esimd::simd<int, SG * 16> sc(0), ss(0);
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        sc = xmx::dpas<8, SG, int, int, uint8_t, uint8_t, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8, SG * 16, 512, SG * 32>(sc, ring[g % RING], qs[g]);
        next(g + RING);
      }
      esimd::simd<bf16, SG * 16> p(bf16(0.f));
      if (!tail) {
#pragma unroll
        for (int r = 0; r < SG; ++r) {
          if (r >= live) continue;
          const int pr = pos[a0 + r];
          const float srr = sr[r];
          const esimd::simd<bf16, 16> wb = weights(I16(sc.template select<16, 1>(r * 16)), kr, srr, edge, tok0, pr - (win - 1), pr);
          l.template select<16, 1>(r * 16) += F16(wb);
          p.template select<16, 1>(r * 16) = wb;
        }
#pragma unroll
        for (int d = 0; d < 8; ++d) {
          o[d] = xmx::dpas<8, SG, float, float, bf16, bf16>(o[d], esimd::simd<bf16, 256>(ring[(4 + d) % RING].template bit_cast_view<bf16>().read()), p);
          next(4 + d + RING);
        }
        continue;
      }
#pragma unroll
      for (int g = 0; g < 4; ++g)
        ss = xmx::dpas<8, SG, int, int, uint8_t, uint8_t, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8, SG * 16, 512, SG * 32>(ss, sk[g], qs[g]);
      side_v(0), side_v(1);
      const I16 x = I16(0, 1) + (tok0 - p0);  // the lanes' depths
      const esimd::simd<uint16_t, 16> xi = esimd::max(esimd::min(x, 15), 0);
      esimd::simd<int, 8 * SG> src;  // the rows' eight pairs, as places in `pairs`
#pragma unroll
      for (int r = 0; r < SG; ++r) {
        if (r >= live) continue;
        const int pr = pos[a0 + r];
        const float srr = sr[r];
        I16 path = paths.template select<16, 1>(r * 16) - nm;
        I16 n = path.iselect(xi);  // the lanes' side rows (< 0: the context's lane)
        n.merge(I16(-1), (x < 0) | (x > pr - p0));
        const esimd::simd_mask<16> own = n >= 0;
        const esimd::simd<uint16_t, 16> ni = esimd::max(n, 0);
        I16 sc0 = sc.template select<16, 1>(r * 16), ss0 = ss.template select<16, 1>(r * 16);
        F16 krr = kr;
        sc0.merge(ss0.iselect(ni), own);
        krr.merge(skr.iselect(ni), own);
        const esimd::simd<bf16, 16> wb = weights(sc0, krr, srr, true, tok0, pr - (win - 1), pr);
        l.template select<16, 1>(r * 16) += F16(wb);
        p.template select<16, 1>(r * 16) = wb;
        const esimd::simd<int, 8> last = esimd::max(esimd::simd<int, 8>(n.template select<8, 2>(0)), esimd::simd<int, 8>(n.template select<8, 2>(1)));  // a pair's deeper one has both
        esimd::simd<int, 8> at(0, 1);
        at.merge(last + 8, last >= 0);
        src.template select<8, 1>(r * 8) = at;
      }
#pragma unroll
      for (int d = 0; d < 8; ++d) {
        auto &from = pairs[d % 2];
        from.template select<128, 1>(0) = ring[(4 + d) % RING].template bit_cast_view<uint32_t>().read();
        next(4 + d + RING);
#pragma unroll
        for (int r = 0; r < SG; ++r) {
          if (r >= live) continue;
          esimd::simd<uint32_t, 128> v;
#pragma unroll
          for (int j = 0; j < 8; ++j) v.template select<16, 1>(j * 16) = from.template select<16, 1>(static_cast<int>(src[r * 8 + j]) * 16).read();
          const F16 c0 = o[d].template select<16, 1>(r * 16);
          o[d].template select<16, 1>(r * 16) =
              xmx::dpas<8, 1, float, float, bf16, bf16>(c0, esimd::simd<bf16, 256>(v.template bit_cast_view<bf16>().read()), esimd::simd<bf16, 16>(p.template select<16, 1>(r * 16)));
        }
        if (d < 6) side_v(d + 2);
      }
    }
    store_part<SG>(part, a0, live, h, ns, s, o, l);
  });
}
}  // namespace

sycl::event wd_expand(sycl::queue &q, int t0, int nt, WdKv kv) {
  return q.parallel_for<class WdExpand>(sycl::range<1>(static_cast<size_t>(nt) * kAttnKVH * 16), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
    const size_t at = static_cast<size_t>(t0) * kAttnKVH + id[0] / 16;
    const int cc = static_cast<int>(id[0] % 16);
    const esimd::simd<uint32_t, 32> off = esimd::simd<uint32_t, 32>(0, 64) + static_cast<uint32_t>(cc * 4);
    const auto *K = reinterpret_cast<const uint32_t *>(kv.K + at * kAttnTileElems);
    esimd::simd<uint32_t, 64> kd;
    kd.select<32, 1>(0) = esimd::gather<uint32_t, 32>(K, off), kd.select<32, 1>(32) = esimd::gather<uint32_t, 32>(K, off + 2048u);
    const esimd::simd<float, 128> v = esimd::simd<bf16, 128>(kd.bit_cast_view<bf16>().read());
    esimd::simd<int8_t, 128> c;
    const float s = quant128(v, c, 1e-20f);
    esimd::scatter<uint32_t, 32>(reinterpret_cast<uint32_t *>(kv.K8 + at * 2048), off, esimd::simd<uint32_t, 32>(c.bit_cast_view<uint32_t>().read()));
    kv.Sk[at * 16 + static_cast<size_t>(cc)] = s;
  });
}

sycl::event wd_kvq(sycl::queue &q, int rows, const float *y0, int p0, const float *cs0, WdKv kv, uint8_t *q8, float *sq, Branch br, WdKv sd, Ahead ah) {
  constexpr int N = kAttnQH + kAttnKVH;
  const int nm = br.t ? br.nm : rows;
  return q.parallel_for<class WdKvq>(sycl::range<1>(static_cast<size_t>(rows) * N + (ah.any() ? kAheadItems : 0)), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
    if (static_cast<int>(id[0]) >= rows * N) {
      ahead_all(ah, static_cast<int>(id[0]) - rows * N, kAheadItems);
      return;
    }
    const int row = static_cast<int>(id[0]) / N, j = static_cast<int>(id[0]) % N, kvh = j - kAttnQH;
    const float *y = y0 + static_cast<size_t>(row) * kNatt + (kvh < 0 ? j * kHD : 2 * kQN + kvh * kHD);
    F64 a = esimd::block_load<float, 64>(y), b = esimd::block_load<float, 64>(y + 64), c(1.f), s(0.f);
    if (cs0) c = esimd::block_load<float, 64>(cs0 + row * 128), s = esimd::block_load<float, 64>(cs0 + row * 128 + 64);
    float r = rinv((esimd::reduce<float>(a * a, std::plus<>()) + esimd::reduce<float>(b * b, std::plus<>())) / kHD + kEps);
    if (kvh < 0) r = kQScale * r;
    a *= r, b *= r;
    esimd::simd<bf16, 128> v;
    v.select<64, 1>(0) = esimd::simd<bf16, 64>(a * c - b * s), v.select<64, 1>(64) = esimd::simd<bf16, 64>(b * c + a * s);
    esimd::simd<int8_t, 128> cd;
    const float sc = quant128(esimd::simd<float, 128>(v), cd, 1e-20f);
    if (kvh < 0) {
      const int rb = row / 16, rr = row % 16;
      auto w = cd.bit_cast_view<uint8_t>();
#pragma unroll
      for (int g = 0; g < 4; ++g) esimd::block_store<uint8_t, 32>(q8 + static_cast<size_t>(rb) * kWdQ8 + j * 2048 + g * 512 + rr * 32, esimd::simd<uint8_t, 32>(w.select<32, 1>(g * 32).read()), kA32);
      sq[(rb * kAttnQH + j) * 16 + rr] = sc * kScale;
      return;
    }
    const esimd::simd<bf16, 128> val = esimd::simd<float, 128>(esimd::block_load<float, 128>(y + kAttnKVH * kHD));
    if (row < nm) {
      const int p = p0 + row, cc = p % 16;
      const size_t at = static_cast<size_t>(p / 16) * kAttnKVH + kvh;
      put_k(kv.K + at * kAttnTileElems, kv.K8 + at * 2048, kv.Sk + at * 16, cc, v, cd, sc);
      put_v(kv.V + at * kAttnTileElems, cc, val);
      return;
    }
    const int n = row - nm, x = br.t[row];
    put_k(sd.K + kvh * kAttnTileElems, sd.K8 + kvh * 2048, sd.Sk + kvh * 16, n, v, cd, sc);
    esimd::simd<bf16, 256> pair(bf16(0.f));
    if ((p0 + x) & 1) {
      const esimd::simd<bf16, 128> up = esimd::simd<float, 128>(esimd::block_load<float, 128>(y0 + static_cast<size_t>(br.t[32 + n * 16 + x - 1]) * kNatt + 2 * kQN + (kvh + kAttnKVH) * kHD));
      pair.select<128, 2>(0) = up, pair.select<128, 2>(1) = val;
    } else {
      pair.select<128, 2>(0) = val;
    }
    bf16 *to = sd.V + (static_cast<size_t>(kvh) * 2 + n / 8) * kAttnTileElems + n % 8 * 32;
#pragma unroll
    for (int d = 0; d < 8; ++d) esimd::block_store<bf16, 32>(to + d * 256, esimd::simd<bf16, 32>(pair.select<32, 1>(d * 32).read()), kA64);
  });
}

sycl::event wd_decode(sycl::queue &q, int rows, int p0, int win, int tb, const uint8_t *q8, const float *sq, WdKv kv, float *part, Branch br, WdKv sd, Ahead ah) {
  if (rows < 1 || rows > 16) throw std::invalid_argument("wd_decode: rows out of [1, 16]");
  return decode<kWdSplits, 8>(q, rows, p0, win, tb, q8, sq, kv, part, br, sd, ah);
}

namespace {
template <bool FA>
class WdMerge;
template <bool FA>
sycl::event merge(sycl::queue &q, int rows, const float *y0, int ns, const float *part, int8_t *codes, float *as, float *rs, bf16 *out, Ahead ah) {
  constexpr int ST = FA ? kAttnPartStride : kWdPart, B = 8;
  return q.parallel_for<WdMerge<FA>>(sycl::range<1>(static_cast<size_t>(rows) * kAttnQH + (ah.any() ? kAheadItems : 0)), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
    if (static_cast<int>(id[0]) >= rows * kAttnQH) {
      ahead_all(ah, static_cast<int>(id[0]) - rows * kAttnQH, kAheadItems);
      return;
    }
    const int row = static_cast<int>(id[0]) / kAttnQH, h = static_cast<int>(id[0]) % kAttnQH;
    const float *base = part + static_cast<size_t>(id[0]) * ns * ST;
    esimd::simd<float, 128> o(0.f), v[B];
    esimd::simd<float, 4> t[B], l(0.f);
    const esimd::simd<float, 128> g = esimd::block_load<float, 128>(y0 + static_cast<size_t>(row) * kNatt + kQN + h * kHD);
    for (int s = 0; s < ns; s += B) {
#pragma unroll
      for (int i = 0; i < B; ++i)
        if (s + i < ns) v[i] = esimd::block_load<float, 128>(base + (s + i) * ST), t[i] = esimd::block_load<float, 4>(base + (s + i) * ST + 128);
#pragma unroll
      for (int i = 0; i < B; ++i)
        if (s + i < ns) o += v[i], l += t[i];
    }
    const float il = 1.f / static_cast<float>(l[FA ? 1 : 0]);
    const esimd::simd<bf16, 128> b = o * il / (esimd::exp(-g) + 1.f);
    if (out) esimd::block_store<bf16, 128>(out + static_cast<size_t>(id[0]) * kHD, b, kA64);
    const esimd::simd<float, 128> x = b;
    const float amax = esimd::hmax<float>(esimd::abs(x));
    float inv = 0.f, sv = 0.f;
    if (amax > 0.f) inv = esimd::div_ieee(127.f, amax), sv = esimd::div_ieee(amax, 127.f);
    esimd::simd<float, 128> c = esimd::rnde<float, 128>(x * inv);
    c = esimd::max(esimd::min(c, 127.f), -127.f);
    esimd::block_store<int8_t, 128>(codes + static_cast<size_t>(id[0]) * kHD, esimd::simd<int8_t, 128>(c), kA64);
    as[h * 32 + row] = sv;
    rs[h * 32 + row] = esimd::reduce<float>(c, std::plus<>()) * sv;
  });
}
}  // namespace
sycl::event wd_merge(sycl::queue &q, int rows, const float *y0, int ns, const float *part, int8_t *codes, float *as, float *rs, bf16 *out, Ahead ah) { return merge<false>(q, rows, y0, ns, part, codes, as, rs, out, ah); }
sycl::event fa_merge(sycl::queue &q, int rows, const float *y0, int ns, const float *ascr, int8_t *codes, float *as, float *rs, bf16 *out, Ahead ah) { return merge<true>(q, rows, y0, ns, ascr, codes, as, rs, out, ah); }

sycl::event wd_commit(sycl::queue &q, int n, const int *idx, const int *p, WdKv kv, WdKv sd) {
  if (n < 1 || n > 16) throw std::invalid_argument("wd_commit: n out of [1, 16]");
  std::array<int, 16> ix{}, ps{};
  for (int i = 0; i < n; ++i) ix[static_cast<size_t>(i)] = idx[i], ps[static_cast<size_t>(i)] = p[i];
  return q.parallel_for<class WdCommit>(sycl::range<1>(static_cast<size_t>(n) * kAttnKVH), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
    const size_t i = id[0] / kAttnKVH, kvh = id[0] % kAttnKVH, at = static_cast<size_t>(ps[i] / 16) * kAttnKVH + kvh;
    const uint32_t ca = static_cast<uint32_t>(ix[i]), cb = static_cast<uint32_t>(ps[i] % 16);
    const esimd::simd<uint32_t, 32> off(0, 64);
    auto lane = [&](const void *from, void *to, uint32_t b) SYCL_ESIMD_FUNCTION {
      esimd::scatter<uint32_t, 32>(static_cast<uint32_t *>(to), off + (b + cb * 4), esimd::gather<uint32_t, 32>(static_cast<const uint32_t *>(from), off + (b + ca * 4)));
    };
    const bf16 *K = sd.K + kvh * kAttnTileElems, *V = sd.V + (kvh * 2 + ca / 8) * kAttnTileElems;
    lane(K, kv.K + at * kAttnTileElems, 0), lane(K, kv.K + at * kAttnTileElems, 2048), lane(sd.K8 + kvh * 2048, kv.K8 + at * 2048, 0);
    kv.Sk[at * 16 + cb] = sd.Sk[kvh * 16 + ca];
    const esimd::simd<uint32_t, 16> ln(0, 4);
#pragma unroll
    for (uint32_t d = 0; d < 8; ++d)
      esimd::scatter<uint16_t, 16>(reinterpret_cast<uint16_t *>(kv.V + at * kAttnTileElems), ln + (d * 512 + (cb / 2) * 64 + (cb & 1) * 2),
                                   esimd::gather<uint16_t, 16>(reinterpret_cast<const uint16_t *>(V), ln + (d * 512 + (ca % 8) * 64 + (cb & 1) * 2)));
  });
}
}  // namespace glimmer