// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Jose Herbas
// See glimmer_fa.hpp. Every Q head of a KV head reads the same keys: a work-group stages 64 keys at a time into SLM (K as int8
// with one scale per key, V as bf16), and an item runs 16 rows of one head over them, so an SLM operand feeds two DPAS
// (against one with 8 rows) and K's four operands cover what took eight in bf16.
// |score| <= 43.8 by construction (rms-normalised Q x 3.87, rms-normalised K, 1 / sqrt(128)): the weights are exp(score - kC) with a
// fixed kC, inside bf16's range, so no running maximum and no rescaling; partial sums just add.
#include "glimmer_fa.hpp"

#include <stdexcept>
#include <sycl/ext/intel/esimd.hpp>

#include "glimmer_attn.hpp"

namespace glimmer {
namespace {
namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;
constexpr int kHD = kAttnHD, kNatt = 2 * kAttnQH * kHD + 2 * kAttnKVH * kHD, kQN = kAttnQH * kHD;
constexpr float kScale = 0.08838834764831845f, kC = 40.f;
constexpr int kSub = 4, kKeys = 16 * kSub;                 // sub-tiles of 16 keys per stage
constexpr uint32_t kKB = kKeys * kHD, kVB = kKeys * kHD * 2, kSB = kKeys * 4, kBuf = kKB + kVB + kSB;  // K int8, V bf16, K's scales
using F16 = esimd::simd<float, 16>;
using I16 = esimd::simd<int, 16>;

// exp(score - kC) of sixteen keys: the int8 products, the keys' scales, the row's (its own x 1 / sqrt(128)). One form for every kernel of the step: a
// row's bits must not depend on which of them took it.
constexpr float kLog2e = 1.4426950408889634f;
inline F16 weight_of(const F16 &sc, const F16 &ks, float sr) SYCL_ESIMD_FUNCTION {
  const F16 f = ks * sr, c(-kC * kLog2e);
  return esimd::exp2(F16(__builtin_elementwise_fma(sc.data(), f.data(), c.data())));
}

// Unit u of a stage: 0..15 = K (sub-tile, 32-dim group), 16..31 = V. OWN: a side row's tile (u: 0..3 K, 16..19 V) into memory at `own`
// BESIDE: called with 0..15 along its sixteen steps (the prefill's DPAS go there)
struct Alone {
  void operator()(int) const SYCL_ESIMD_FUNCTION {}
};
template <bool OWN = false, class BESIDE = Alone>
inline void stage_unit(int u, int st, int max_tile, int kvh, const uint8_t *K, const uint8_t *V, uint32_t slm, uint8_t *own = nullptr, BESIDE &&beside = {}, uint8_t *own_s = nullptr) SYCL_ESIMD_FUNCTION {
  const int sub = (u >> 2) & 3, g = u & 3, t = st * kSub + sub;
  if (t > max_tile) {
#pragma unroll
    for (int cc = 0; cc < 16; ++cc) beside(cc);
    return;
  }
  const bool isv = u >= 16;
  const uint8_t *base = (isv ? V : K) + (static_cast<size_t>(t) * kAttnKVH + kvh) * kAttnQ4TileBytes;
  // A nibble becomes a float without a conversion: at bits 16..19 of 128.f's pattern it adds its own value. The value is (128 + nibble) x scale + (offset - 128 x scale).
  constexpr uint32_t kAt = 0x000F0000u, kF128 = 0x43000000u;
  const auto *sp = reinterpret_cast<const sycl::half *>(base + 1024), *op = sp + 64;
  if (!isv) {
    esimd::simd<uint32_t, 64> pk = esimd::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t *>(base + g * 256));  // [key][4 x 8 dims]
    esimd::simd<float, 64> sa = esimd::block_load<sycl::half, 64>(sp), oa = esimd::block_load<sycl::half, 64>(op);
    esimd::simd<float, 64> bd = esimd::max(esimd::abs(oa), esimd::abs(oa + 15.f)) * sa;
    F16 S = esimd::max(esimd::max(bd.select<16, 1>(0).read(), bd.select<16, 1>(16).read()), esimd::max(bd.select<16, 1>(32).read(), bd.select<16, 1>(48).read()));
    S = esimd::max(S, 1e-20f) * (1.f / 127.f);
    if constexpr (OWN) { if (g == 0) S.copy_to(reinterpret_cast<float *>(own_s ? own_s : own + 3 * 16 * kHD)); }
    else if (g == 0) esimd::slm_block_store<float, 16>(slm + kKB + kVB + sub * 64, S);
    const F16 f = sa.select<16, 1>(g * 16) / S, o = f * (F16(oa.select<16, 1>(g * 16)) - 128.f);
    esimd::simd<uint8_t, 512> out;  // [8 x 4 dims][16 keys][4]
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const esimd::simd<uint32_t, 16> x = pk.select<16, 4>(e);
#pragma unroll
      for (int z = 0; z < 8; ++z) {
        esimd::simd<uint32_t, 16> n = z < 4 ? esimd::simd<uint32_t, 16>(x << (16 - 4 * z)) : esimd::simd<uint32_t, 16>(x >> (4 * z - 16));
        n = (n & kAt) | kF128;
        F16 v = F16(__builtin_elementwise_fma(F16(n.bit_cast_view<float>()).data(), f.data(), o.data())) + 12582912.f;  // 1.5 x 2^23: the integer in the low bits
        out.select<16, 4>((e * 2 + z / 4) * 64 + (z & 3)) = v.bit_cast_view<uint8_t>().select<16, 4>(0);
        if (z & 1) beside(e * 4 + z / 2);
      }
    }
    if constexpr (OWN) esimd::block_store<uint8_t, 512>(own + g * 512, out);
    else esimd::slm_block_store<uint8_t, 512>(slm + (sub * 4 + g) * 512, out);
  } else {
    esimd::simd<uint16_t, 128> pk = esimd::block_load<uint16_t, 128>(reinterpret_cast<const uint16_t *>(base + g * 256));  // [key][8 x 4 dims]
    const F16 s = esimd::block_load<sycl::half, 16>(sp + g * 16), o0 = esimd::block_load<sycl::half, 16>(op + g * 16);
    const F16 o = (o0 - 128.f) * s;
    const esimd::simd<uint16_t, 16> cnt({16, 12, 8, 4, 16, 12, 8, 4, 16, 12, 8, 4, 16, 12, 8, 4});
    esimd::simd<bf16, 512> out;  // [16 dims x 2][8 key pairs][16 dims][2]
#pragma unroll
    for (int cc = 0; cc < 16; ++cc) {
      const F16 sc(static_cast<float>(s[cc])), oc(static_cast<float>(o[cc]));
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        esimd::simd<uint32_t, 16> n = esimd::shl<uint32_t>(esimd::simd<uint16_t, 16>(pk.replicate_vs_w_hs<4, 1, 4, 0>(cc * 8 + e * 4)), cnt);
        n = (n & kAt) | kF128;
        const F16 v = F16(__builtin_elementwise_fma(F16(n.bit_cast_view<float>()).data(), sc.data(), oc.data()));
        out.select<16, 2>(e * 256 + (cc / 2) * 32 + (cc & 1)) = esimd::simd<bf16, 16>(v);
      }
      beside(cc);
    }
    if constexpr (OWN) {
      esimd::block_store<bf16, 256>(reinterpret_cast<bf16 *>(own + 16 * kHD + g * 1024), out.select<256, 1>(0));
      esimd::block_store<bf16, 256>(reinterpret_cast<bf16 *>(own + 16 * kHD + g * 1024 + 512), out.select<256, 1>(256));
    } else {
      esimd::slm_block_store<bf16, 256>(slm + kKB + (sub * 8 + g * 2) * 512, out.select<256, 1>(0));
      esimd::slm_block_store<bf16, 256>(slm + kKB + (sub * 8 + g * 2 + 1) * 512, out.select<256, 1>(256));
    }
  }
}

#ifdef GLIM_FA_DEC
// asks the caches for unit u of stage st
inline void stage_ask(int u, int st, int max_tile, int kvh, const uint8_t *K, const uint8_t *V) SYCL_ESIMD_FUNCTION {
  const int sub = (u >> 2) & 3, g = u & 3, t = st * kSub + sub;
  if (t > max_tile) return;
  const bool isv = u >= 16;
  const uint8_t *base = (isv ? V : K) + (static_cast<size_t>(t) * kAttnKVH + kvh) * kAttnQ4TileBytes;
  constexpr auto kP = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::cached>, esimd::cache_hint_L2<esimd::cache_hint::cached>};
  esimd::prefetch<uint32_t, 64>(reinterpret_cast<const uint32_t *>(base + g * 256), kP);
  if (g == 0) esimd::prefetch<uint32_t, 64>(reinterpret_cast<const uint32_t *>(base + 1024), kP);
}
#endif

template <bool DEC, int WG, bool BR>
class GlmFa;

// st_n: stages from st_lo (0 = to the end, < 0 = none). BR: the branched step's last stages only (st_lo.. = where its own tiles begin), each
// adding to the partial sums that the chain's kernel left in ascr for the stages before them (st_first = that kernel's first one) and, for the
// weights' sum, in lanes (by key lane, before their reduction: the additions keep their order, so the bits are the chain's)
template <bool DEC, int WG, bool BR = false>
sycl::event launch(sycl::queue &q, int rows, const float *y0, int p0, const bf16 *qb, const uint8_t *K, const uint8_t *V, bf16 *out0, float *ascr, int st_lo = 0, int st_n = 0, Branch br = {}, int st_first = 0, float *lanes = nullptr, int nsp = 0) {
  constexpr int NR = 16, RB = WG / 16;  // rows per item, row blocks per group
  const int ns = nsp > 0 ? nsp : fa_splits(rows, p0), blocks = BR ? (p0 + br.last) / kKeys - st_lo + 1 : DEC ? ns : (rows + RB * NR - 1) / (RB * NR);
  return q.parallel_for<GlmFa<DEC, WG, BR>>(sycl::nd_range<1>(static_cast<size_t>(blocks) * kAttnKVH * WG, WG), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    esimd::slm_init<2 * kBuf>();
    const int lid = static_cast<int>(it.get_local_id(0)), grp = static_cast<int>(it.get_group(0));
    const int blk = grp / kAttnKVH, kvh = grp % kAttnKVH, h = kvh * kAttnG + (lid & 15);
    const int g_r0 = DEC ? 0 : blk * RB * NR, r0 = g_r0 + (lid >> 4) * NR;
    const int g_live = rows - g_r0 < RB * NR ? rows - g_r0 : RB * NR, live = rows - r0 < NR ? (rows > r0 ? rows - r0 : 0) : NR;
    const int last = BR && br.t ? p0 + br.last : p0 + g_r0 + g_live - 1, max_tile = last / 16, st_end = last / kKeys, st_hi = st_n != 0 && st_lo + (st_n > 0 ? st_n : 0) - 1 < st_end ? st_lo + (st_n > 0 ? st_n : 0) - 1 : st_end, my_last = BR && br.t ? p0 + br.last : p0 + r0 + live - 1, pf = p0 + r0;
    const int step = DEC ? ns : 1, st0 = st_lo + (DEC ? blk : 0);
    const bool two = live > 8;
    I16 hi = I16(0, 1) + pf;  // every row's own position
    const bool side = BR && br.t;
    if constexpr (BR) if (side) hi = I16(esimd::block_load<int, 16>(br.t)) + p0;

    // Q: int8, one scale per row, as DPAS operands [32-dim group][row][32]
    esimd::simd<int8_t, 512> qs[4];
    F16 sq(0.f);
#pragma unroll
    for (int d = 0; d < 4; ++d) qs[d] = 0;
#pragma unroll
    for (int r = 0; r < NR; ++r) {
      if (r >= live) continue;
      const bf16 *qp = qb + (static_cast<size_t>(r0 + r) * kAttnQH + h) * kHD;
      esimd::simd<float, 128> v = esimd::block_load<bf16, 128>(qp);
      const float mx = esimd::hmax<float>(esimd::abs(v)), s = mx > 0.f ? mx * (1.f / 127.f) : 1.f;
      v = esimd::rnde<float, 128>(v * (1.f / s));
      esimd::simd<int8_t, 128> c = v;
      sq[r] = s * (kScale * kLog2e);
#pragma unroll
      for (int d = 0; d < 4; ++d) qs[d].template select<32, 1>(r * 32) = c.template select<32, 1>(d * 32);
    }
    esimd::simd<float, NR * 16> o[8];
#pragma unroll
    for (int d = 0; d < 8; ++d) o[d] = 0.f;
    esimd::simd<float, NR * 16> l(0.f);  // by key lane
    const int part = BR ? (st0 - st_first) % ns : blk;
    if constexpr (BR)
      for (int r = 0; r < live; ++r) {
        const float *src = ascr + (static_cast<size_t>((r0 + r) * kAttnQH + h) * ns + part) * kAttnPartStride;
#pragma unroll
        for (int d = 0; d < 8; ++d) o[d].template select<16, 1>(r * 16) = esimd::block_load<float, 16>(src + d * 16);
        l.template select<16, 1>(r * 16) = esimd::block_load<float, 16>(lanes + (static_cast<size_t>((r0 + r) * kAttnQH + h) * ns + part) * 16);
      }
    const I16 lane(0, 1);

#pragma unroll
    for (int i = 0; i < 32 / WG; ++i)
      if (st0 <= st_hi) stage_unit(lid + i * WG, st0, max_tile, kvh, K, V, 0u);
    esimd::barrier();
    int buf = 0;
    for (int st = st0; st <= st_hi; st += step, buf ^= 1) {
      const uint32_t slm = buf * kBuf;
      if (st + step <= st_hi) {
#pragma unroll
        for (int i = 0; i < 32 / WG; ++i) stage_unit(lid + i * WG, st + step, max_tile, kvh, K, V, (buf ^ 1) * kBuf);
      }
      for (int sub = 0; sub < kSub; ++sub) {
        const int tok0 = (st * kSub + sub) * 16;
        if (live == 0 || tok0 > my_last) break;
        esimd::simd<int, NR * 16> sc(0);
#pragma unroll
        for (int d = 0; d < 4; ++d) {
          const esimd::simd<uint8_t, 512> b = esimd::slm_block_load<uint8_t, 512>(slm + (sub * 4 + d) * 512);
          auto a = qs[d].template bit_cast_view<uint8_t>();
#pragma unroll
          for (int x = 0; x < 2; ++x) {
            if (x == 1 && !two) break;
            esimd::simd<int, 128> c0 = sc.template select<128, 1>(x * 128);
            sc.template select<128, 1>(x * 128) = xmx::dpas<8, 8, int, int, uint8_t, uint8_t, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8, 128, 512, 256>(
                c0, b, esimd::simd<uint8_t, 256>(a.template select<256, 1>(x * 256)));
          }
        }
        const F16 ks = esimd::slm_block_load<float, 16>(slm + kKB + kVB + sub * 64);
        const bool tail = side && tok0 / 16 >= p0 / 16;  // a side row reads its own copy of these tiles, one DPAS row at a time
        constexpr size_t kOwn = static_cast<size_t>(kSideTiles) * kAttnKVH * kFaSideTile;
        const uint8_t *own = tail ? br.st + static_cast<size_t>((tok0 / 16 - p0 / 16) * kAttnKVH + kvh) * kFaSideTile : nullptr;
        if constexpr (BR)
          if (tail) {
#pragma unroll
            for (int r = 1; r < NR; ++r) {
              if (r < br.nm || r >= live) continue;
              const uint8_t *kp = own + (r - br.nm) * kOwn;
              I16 c0(0);
#pragma unroll
              for (int d = 0; d < 4; ++d) {
                auto a = qs[d].template bit_cast_view<uint8_t>();
                c0 = xmx::dpas<8, 1, int, int, uint8_t, uint8_t, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8, 16, 512, 32>(
                    c0, esimd::block_load<uint8_t, 512>(kp + d * 512), esimd::simd<uint8_t, 32>(a.template select<32, 1>(r * 32)));
              }
              sc.template select<16, 1>(r * 16) = c0;
            }
          }
        esimd::simd<bf16, NR * 16> p;
        const bool edge = tok0 + 15 > (side ? p0 : pf);
#pragma unroll
        for (int r = 0; r < NR; ++r) {
          if (r == 8 && !two) {
            p.template select<128, 1>(128) = bf16(0.f);
            break;
          }
          F16 w = sc.template select<16, 1>(r * 16);
          F16 kr = ks;
          if constexpr (BR)
            if (tail && r >= br.nm && r < live) kr = esimd::block_load<float, 16>(reinterpret_cast<const float *>(own + (r - br.nm) * kOwn + 3 * 16 * kHD));
          { const float sr = sq[r]; w = weight_of(w, kr, sr); }
          { const int hr = hi[r]; if (edge) w.merge(F16(0.f), (lane + tok0) > hr); }
          const esimd::simd<bf16, 16> wb = w;  // the sum takes the weights as V's products do (rounded): together they add up to one
          l.template select<16, 1>(r * 16) += F16(wb);
          p.template select<16, 1>(r * 16) = wb;
        }
        if constexpr (BR)
          if (tail) {
#pragma unroll
            for (int r = 1; r < NR; ++r) {
              if (r < br.nm || r >= live) continue;
              const auto *vp = reinterpret_cast<const bf16 *>(own + (r - br.nm) * kOwn + 16 * kHD);
              const esimd::simd<bf16, 16> pr = p.template select<16, 1>(r * 16);
#pragma unroll
              for (int d = 0; d < 8; ++d) {
                const F16 c0 = o[d].template select<16, 1>(r * 16);
                o[d].template select<16, 1>(r * 16) = xmx::dpas<8, 1, float, float, bf16, bf16>(c0, esimd::block_load<bf16, 256>(vp + d * 256), pr);
              }
              p.template select<16, 1>(r * 16) = bf16(0.f);
            }
          }
#pragma unroll
        for (int d = 0; d < 8; ++d) {
          const esimd::simd<bf16, 256> b = esimd::slm_block_load<bf16, 256>(slm + kKB + (sub * 8 + d) * 512);
#pragma unroll
          for (int x = 0; x < 2; ++x) {
            if (x == 1 && !two) break;
            esimd::simd<float, 128> c0 = o[d].template select<128, 1>(x * 128);
            o[d].template select<128, 1>(x * 128) = xmx::dpas<8, 8, float, float, bf16, bf16>(c0, b, esimd::simd<bf16, 128>(p.template select<128, 1>(x * 128)));
          }
        }
      }
      esimd::barrier();
    }

    for (int r = 0; r < live; ++r) {
      const float ls = esimd::reduce<float>(F16(l.template select<16, 1>(r * 16)), std::plus<>());
      if constexpr (DEC) {
        float *dst = ascr + (static_cast<size_t>((r0 + r) * kAttnQH + h) * ns + part) * kAttnPartStride;
#pragma unroll
        for (int d = 0; d < 8; ++d) F16(o[d].template select<16, 1>(r * 16)).copy_to(dst + d * 16);
        dst[kHD] = 0.f, dst[kHD + 1] = ls;
        if constexpr (!BR)
          if (lanes) F16(l.template select<16, 1>(r * 16)).copy_to(lanes + (static_cast<size_t>((r0 + r) * kAttnQH + h) * ns + part) * 16);
      } else {
        const float il = 1.f / ls;
        const float *gp = y0 + static_cast<size_t>(r0 + r) * kNatt + kQN + h * kHD;
        bf16 *out = out0 + static_cast<size_t>(r0 + r) * kQN + h * kHD;
#pragma unroll
        for (int d = 0; d < 8; ++d) {
          const F16 g = esimd::block_load<float, 16>(gp + d * 16);
          const esimd::simd<bf16, 16> res = F16(o[d].template select<16, 1>(r * 16)) * il / (esimd::exp(-g) + 1.f);
          res.copy_to(out + d * 16);
        }
      }
    }
  });
}

#ifdef GLIM_FA_DEC
// The step's launch: rows <= 8 NX over the stages [st_lo, st_lo + st_n) (as above), a split's sums into ascr. The vector units' work lies beside the matrix
// units' (they run at once, but a thread issues in order): half a stage (32 keys, a unit per thread) is expanded beside the V of the half before, the second sub-tile's weights are taken
// beside the first one's V. Four halves in turn: a thread writes h + 1's place (h - 3's) once all have signalled h, which each does after its last read of
// h - 2. Rows behind the last keys (a chain's own) go through the plain code at the end. Same sums in the same order as launch<true, 16>.
template <int NX>
class GlmFaStep;
template <int NX>
sycl::event launch_step(sycl::queue &q, int rows, int p0, const bf16 *qb, const uint8_t *K, const uint8_t *V, float *ascr, int st_lo, int st_n, float *lanes, int nsp) {
  constexpr int NR = 8 * NX, WG = 16, RING = 3;
  const int ns = nsp > 0 ? nsp : fa_splits(rows, p0);
  constexpr int ask = 2;  // halves ahead the caches are asked for
  return q.parallel_for<GlmFaStep<NX>>(sycl::nd_range<1>(static_cast<size_t>(ns) * kAttnKVH * WG, WG), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    esimd::slm_init<2 * kBuf>();
    namespace ex = sycl::ext::intel::experimental::esimd;
    auto signal = [&]() SYCL_ESIMD_FUNCTION {
      esimd::fence<esimd::memory_kind::local, esimd::fence_flush_op::none, esimd::fence_scope::group>();
      ex::split_barrier<ex::split_barrier_action::signal>();
    };
    const int lid = static_cast<int>(it.get_local_id(0)), grp = static_cast<int>(it.get_group(0)), part = grp / kAttnKVH, kvh = grp % kAttnKVH, h = kvh * kAttnG + lid;
    const int last = p0 + rows - 1, max_tile = last / 16, st_end = last / kKeys, st0 = st_lo + part;
    const int st_hi = st_n != 0 && st_lo + (st_n > 0 ? st_n : 0) - 1 < st_end ? st_lo + (st_n > 0 ? st_n : 0) - 1 : st_end;
    const int full_hi = (p0 + 1) / kKeys - 1 < st_hi ? (p0 + 1) / kKeys - 1 : st_hi;  // stages whose keys all stand before p0's successor
    const int full = full_hi >= st0 ? (full_hi - st0) / ns + 1 : 0, halves = 2 * full;
    esimd::simd<int8_t, NR * 32> qs[4];
    F16 sq(0.f);
#pragma unroll
    for (int d = 0; d < 4; ++d) qs[d] = 0;
    for (int r = 0; r < rows; ++r) {
      esimd::simd<float, 128> v = esimd::block_load<bf16, 128>(qb + (static_cast<size_t>(r) * kAttnQH + h) * kHD);
      const float mx = esimd::hmax<float>(esimd::abs(v)), s = mx > 0.f ? mx * (1.f / 127.f) : 1.f;
      v = esimd::rnde<float, 128>(v * (1.f / s));
      esimd::simd<int8_t, 128> c = v;
      sq[r] = s * (kScale * kLog2e);
#pragma unroll
      for (int d = 0; d < 4; ++d) qs[d].template select<32, 1>(r * 32) = c.template select<32, 1>(d * 32);
    }
    esimd::simd<float, NR * 16> o[8];
#pragma unroll
    for (int d = 0; d < 8; ++d) o[d] = 0.f;
    esimd::simd<float, NR * 16> l(0.f);  // by key lane
    esimd::simd<int, NR * 16> sc;
    esimd::simd<bf16, NR * 16> p[2];
    esimd::simd<uint8_t, 512> ring[RING];
    F16 w[NR];
    uint32_t kat = 0, vat = kKB, vprev = kKB;
    // a half's operands in the order their DPAS come: V of the sub-tile before, K0, K1, V0; then the next half's
    auto fetch = [&](int j) SYCL_ESIMD_FUNCTION {
      const uint32_t at = j < 8 ? vprev + j * 512 : j < 16 ? kat + (j - 8) * 512 : vat + (j - 16) * 512;
      ring[j % RING] = esimd::slm_block_load<uint8_t, 512>(at);
    };
    auto kdot = [&](int j) SYCL_ESIMD_FUNCTION {
      sc = 0;
#pragma unroll
      for (int i = 0; i < 4 * NX; ++i) {
        const int d = i / NX, x = i % NX;
        auto a = qs[d].template bit_cast_view<uint8_t>();
        const esimd::simd<int, 128> c0 = sc.template select<128, 1>(x * 128);
        sc.template select<128, 1>(x * 128) = xmx::dpas<8, 8, int, int, uint8_t, uint8_t, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8, 128, 512, 256>(
            c0, ring[(j + d) % RING], esimd::simd<uint8_t, 256>(a.template select<256, 1>(x * 256)));
        if (x == 0) fetch(j + d + RING - 1);  // into the register of the operand before this one
      }
    };
    auto vdot = [&](int j, int pi, int i, bool more) SYCL_ESIMD_FUNCTION {  // DPAS i of 8 NX
      if (i >= 8 * NX) return;
      const int d = i / NX, x = i % NX;
      esimd::simd<bf16, 256> b = ring[(j + d) % RING].template bit_cast_view<bf16>();
      const esimd::simd<float, 128> c0 = o[d].template select<128, 1>(x * 128);
      o[d].template select<128, 1>(x * 128) = xmx::dpas<8, 8, float, float, bf16, bf16>(c0, b, esimd::simd<bf16, 128>(p[pi].template select<128, 1>(x * 128)));
      if (x == 0 && (more || d + RING - 1 < 8)) fetch(j + d + RING - 1);
    };
    auto weigh = [&](int pi, const F16 &kr, int i) SYCL_ESIMD_FUNCTION {  // step i of NR + 1: row i's weights, then the row before into the sums
      if (i < NR) {
        const float sr = sq[i];
        w[i] = weight_of(F16(sc.template select<16, 1>(i * 16)), kr, sr);
      }
      if (i >= 1) {
        p[pi].template select<16, 1>((i - 1) * 16) = esimd::simd<bf16, 16>(w[i - 1]);  // the sum takes the weights as V's products do (rounded)
        l.template select<16, 1>((i - 1) * 16) += F16(p[pi].template select<16, 1>((i - 1) * 16));
      }
    };
    auto place = [&](int i) SYCL_ESIMD_FUNCTION { return static_cast<uint32_t>((i >> 1) & 1) * kBuf; };
    const int unit = (lid >= 8 ? 16 : 0) + ((lid >> 2) & 1) * 4 + (lid & 3);
    auto ahead = [&](int i) SYCL_ESIMD_FUNCTION {
      if (i < halves) stage_ask(unit + (i & 1) * 8, st0 + (i >> 1) * ns, max_tile, kvh, K, V);
    };
    if (halves > 0) {
      for (int i = 1; i < ask; ++i) ahead(i);
      stage_unit(unit, st0, max_tile, kvh, K, V, 0u);
      signal();
      p[1] = bf16(0.f);  // nothing before the first sub-tile
      for (int i = 0; i < halves; ++i) {
        ex::split_barrier<ex::split_barrier_action::wait>();
        const uint32_t at = place(i), z = i & 1;
        kat = at + z * 8 * 512, vat = at + kKB + z * 16 * 512;
        if (i == 0) {
          vprev = vat;
#pragma unroll
          for (int j = 0; j < RING - 1; ++j) fetch(j);
        }
        if (ask > 0) ahead(i + ask);
        if (i + 1 < halves) {
          stage_unit(unit + ((i + 1) & 1) * 8, st0 + ((i + 1) >> 1) * ns, max_tile, kvh, K, V, place(i + 1), nullptr, [&](int e) SYCL_ESIMD_FUNCTION { vdot(0, 1, e, true); });
          signal();
        } else {
#pragma unroll
          for (int e = 0; e < 8 * NX; ++e) vdot(0, 1, e, true);
        }
        esimd::simd<float, 32> ks = esimd::slm_block_load<float, 32>(at + kKB + kVB + z * 128);
        const F16 k0 = ks.template select<16, 1>(0), k1 = ks.template select<16, 1>(16);
        kdot(8);
#pragma unroll
        for (int e = 0; e <= NR; ++e) weigh(0, k0, e);
        kdot(12);
#pragma unroll
        for (int e = 0; e <= NR; ++e) {
          vdot(16, 0, e, true);
          weigh(1, k1, e);
        }
        vprev = vat + 8 * 512;
      }
#pragma unroll
      for (int e = 0; e < 8 * NX; ++e) vdot(0, 1, e, false);
    }
    for (int st = st0 + full * ns; st <= st_hi; st += ns) {  // some of these keys stand after some rows
      esimd::barrier();
      stage_unit(lid, st, max_tile, kvh, K, V, 0u), stage_unit(lid + 16, st, max_tile, kvh, K, V, 0u);
      esimd::barrier();
      for (int sub = 0; sub < kSub; ++sub) {
        const int tok0 = (st * kSub + sub) * 16;
        if (tok0 > last) break;
        sc = 0;
#pragma unroll
        for (int d = 0; d < 4; ++d) {
          const esimd::simd<uint8_t, 512> b = esimd::slm_block_load<uint8_t, 512>((sub * 4 + d) * 512);
          auto a = qs[d].template bit_cast_view<uint8_t>();
#pragma unroll
          for (int x = 0; x < NX; ++x) {
            const esimd::simd<int, 128> c0 = sc.template select<128, 1>(x * 128);
            sc.template select<128, 1>(x * 128) = xmx::dpas<8, 8, int, int, uint8_t, uint8_t, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8, 128, 512, 256>(
                c0, b, esimd::simd<uint8_t, 256>(a.template select<256, 1>(x * 256)));
          }
        }
        const F16 kr = esimd::slm_block_load<float, 16>(kKB + kVB + sub * 64);
        const I16 key = I16(0, 1) + tok0;
#pragma unroll
        for (int r = 0; r < NR; ++r) {
          const float sr = sq[r];
          F16 e = weight_of(F16(sc.template select<16, 1>(r * 16)), kr, sr);
          e.merge(F16(0.f), key > p0 + r);
          p[0].template select<16, 1>(r * 16) = esimd::simd<bf16, 16>(e);
          l.template select<16, 1>(r * 16) += F16(p[0].template select<16, 1>(r * 16));
        }
#pragma unroll
        for (int d = 0; d < 8; ++d) {
          const esimd::simd<bf16, 256> b = esimd::slm_block_load<bf16, 256>(kKB + (sub * 8 + d) * 512);
#pragma unroll
          for (int x = 0; x < NX; ++x) {
            const esimd::simd<float, 128> c0 = o[d].template select<128, 1>(x * 128);
            o[d].template select<128, 1>(x * 128) = xmx::dpas<8, 8, float, float, bf16, bf16>(c0, b, esimd::simd<bf16, 128>(p[0].template select<128, 1>(x * 128)));
          }
        }
      }
    }
    for (int r = 0; r < rows; ++r) {
      float *dst = ascr + (static_cast<size_t>(r * kAttnQH + h) * ns + part) * kAttnPartStride;
#pragma unroll
      for (int d = 0; d < 8; ++d) F16(o[d].template select<16, 1>(r * 16)).copy_to(dst + d * 16);
      const F16 lr = l.template select<16, 1>(r * 16);
      dst[kHD] = 0.f, dst[kHD + 1] = esimd::reduce<float>(lr, std::plus<>());
      if (lanes) lr.copy_to(lanes + (static_cast<size_t>(r * kAttnQH + h) * ns + part) * 16);
    }
  });
}
#endif

#ifndef GLIM_FA_DEC
// ---- Keys and values that lie in memory as the DPAS takes them (K8: int8, one scale per key in Sk; V: bf16): nothing is staged, nobody waits, and the 32
// threads of a group (16 heads x 2 blocks of 16 rows) read the same operands through their core's L1. The vector units and the matrix units run at once,
// but a thread issues in order: so a tile's weights are taken while the DPAS of the V before it run. Tiles that some row sees only in part (its own last
// keys, the window's edge) go through the plain code before and after; same sums in the same order. [base / 16, t_end): the tiles there are. acc: a long
// context comes in several launches, the sums of each item kept there between them (first: they start here; last: the output is written here).
// The threads of a group go together (a split barrier every four tiles): one that runs ahead would miss the L1 at each operand. RING: operands held in
// registers; two are enough, and a third makes the compiler spill. The loop's body has no jump. K8 and Sk must have room for kFaPast tiles
// after the last (read or asked for, not used: a prefetch past an allocation's end takes the device down).
// The rows' weights go down a line of five steps, a row behind the other: taken one by one, each instruction would wait for the one before it, and the
// thread's next DPAS behind it.
sycl::event launch_over(sycl::queue &q, int rows, const float *y0, int p0, int win, int base, int t_end, const bf16 *qb, const uint8_t *K8, const float *Sk, const bf16 *V, bf16 *out0,
                        float *acc = nullptr, bool first = true, bool last = true) {
  constexpr int NR = 16, WG = 32, RB = 2, RING = 2;
  constexpr int PD = 4;                // tiles ahead the caches are asked for
  constexpr int LEAD = 2, LAST = 4;    // DPAS issued before the first row's weights (its scores are still on their way); a row's last step
  const int blocks = (rows + RB * NR - 1) / (RB * NR), tbase = base / 16;
  return q.parallel_for<class GlmFaOver>(sycl::nd_range<1>(static_cast<size_t>(blocks) * kAttnKVH * WG, WG), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    namespace ex = sycl::ext::intel::experimental::esimd;
    constexpr auto kA = esimd::properties{esimd::alignment<64>};
    const int lid = static_cast<int>(it.get_local_id(0)), grp = static_cast<int>(it.get_group(0));
    const int blk = grp / kAttnKVH, kvh = grp % kAttnKVH, h = kvh * kAttnG + (lid & 15);
    const int r0 = blk * RB * NR + (lid >> 4) * NR;
    if (r0 >= rows) return;
    const int live = rows - r0 < NR ? rows - r0 : NR, pf = p0 + r0, pl = pf + live - 1;
    const int jlo = pf - (win - 1) > 0 ? pf - (win - 1) : 0;  // the first row's lowest key
    const int t_lo = jlo / 16 > tbase ? jlo / 16 : tbase, t_hi = pl / 16 < t_end - 1 ? pl / 16 : t_end - 1;
    esimd::simd<int8_t, 512> qs[4];  // Q: int8, one scale per row, [32-dim group][row][32]
    F16 sq(0.f);
#pragma unroll
    for (int d = 0; d < 4; ++d) qs[d] = 0;
    for (int r = 0; r < live; ++r) {
      esimd::simd<float, 128> v = esimd::block_load<bf16, 128>(qb + (static_cast<size_t>(r0 + r) * kAttnQH + h) * kHD);
      const float mx = esimd::hmax<float>(esimd::abs(v)), s = mx > 0.f ? mx * (1.f / 127.f) : 1.f;
      v = esimd::rnde<float, 128>(v * (1.f / s));
      esimd::simd<int8_t, 128> c = v;
      sq[r] = s * (kScale * kLog2e);
#pragma unroll
      for (int d = 0; d < 4; ++d) qs[d].template select<32, 1>(r * 32) = c.template select<32, 1>(d * 32);
    }
    esimd::simd<float, NR * 16> o[8], l;
    float *mine = acc ? acc + static_cast<size_t>(it.get_global_id(0)) * kFaAcc : nullptr;
    if (first) {
#pragma unroll
      for (int d = 0; d < 8; ++d) o[d] = 0.f;
      l = 0.f;
    } else {
#pragma unroll
      for (int d = 0; d < 8; ++d)
#pragma unroll
        for (int i = 0; i < 2; ++i) o[d].template select<128, 1>(i * 128) = esimd::block_load<float, 128>(mine + d * 256 + i * 128, kA);
#pragma unroll
      for (int i = 0; i < 2; ++i) l.template select<128, 1>(i * 128) = esimd::block_load<float, 128>(mine + 2048 + i * 128, kA);
    }
    auto of_k = [&](int t) SYCL_ESIMD_FUNCTION { return K8 + (static_cast<size_t>(t - tbase) * kAttnKVH + kvh) * 2048; };
    auto of_v = [&](int t) SYCL_ESIMD_FUNCTION { return reinterpret_cast<const uint8_t *>(V) + (static_cast<size_t>(t - tbase) * kAttnKVH + kvh) * 4096; };
    auto of_s = [&](int t) SYCL_ESIMD_FUNCTION { return Sk + (static_cast<size_t>(t - tbase) * kAttnKVH + kvh) * 16; };
    // 256 B of a tile per thread: K8's eight parts, V's sixteen, the scales; the last seven ask for K8's again (no jump)
    const uint8_t *pf_at = lid < 8 ? of_k(tbase) + lid * 256 : lid < 24 ? of_v(tbase) + (lid - 8) * 256 : lid == 24 ? reinterpret_cast<const uint8_t *>(of_s(tbase)) : of_k(tbase) + (lid - 25) * 256;
    const int pf_by = kAttnKVH * (lid < 8 || lid > 24 ? 2048 : lid < 24 ? 4096 : 64);
    const int pf_hi = t_hi > tbase ? t_hi : tbase;  // these rows may end before this piece of the context
    auto ahead = [&](int t) SYCL_ESIMD_FUNCTION {
      const int at = (t < pf_hi ? t : pf_hi) - tbase;
      esimd::prefetch<uint64_t, 32>(reinterpret_cast<const uint64_t *>(pf_at + static_cast<int64_t>(at) * pf_by), esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::cached>, esimd::cache_hint_L2<esimd::cache_hint::cached>});
    };
    esimd::simd<int, NR * 16> sc;
    esimd::simd<bf16, NR * 16> p[2];
    auto kdpas = [&](int d, int x, const esimd::simd<uint8_t, 512> &b) SYCL_ESIMD_FUNCTION {
      auto a = qs[d].template bit_cast_view<uint8_t>();
      const esimd::simd<int, 128> c0 = sc.template select<128, 1>(x * 128);
      sc.template select<128, 1>(x * 128) = xmx::dpas<8, 8, int, int, uint8_t, uint8_t, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8, 128, 512, 256>(
          c0, b, esimd::simd<uint8_t, 256>(a.template select<256, 1>(x * 256)));
    };
    auto vdpas = [&](int d, int x, int pi, const esimd::simd<bf16, 256> &b) SYCL_ESIMD_FUNCTION {
      const esimd::simd<float, 128> c0 = o[d].template select<128, 1>(x * 128);
      o[d].template select<128, 1>(x * 128) = xmx::dpas<8, 8, float, float, bf16, bf16>(c0, b, esimd::simd<bf16, 128>(p[pi].template select<128, 1>(x * 128)));
    };
    auto plain = [&](int t) SYCL_ESIMD_FUNCTION {  // a tile some row sees only in part
      sc = 0;
#pragma unroll
      for (int d = 0; d < 4; ++d) {
        const esimd::simd<uint8_t, 512> b = esimd::block_load<uint8_t, 512>(of_k(t) + d * 512, kA);
#pragma unroll
        for (int x = 0; x < 2; ++x) kdpas(d, x, b);
      }
      const F16 kr = esimd::block_load<float, 16>(of_s(t), kA);
      const I16 key = I16(0, 1) + t * 16;
#pragma unroll
      for (int r = 0; r < NR; ++r) {
        F16 w = weight_of(F16(sc.template select<16, 1>(r * 16)), kr, sq[r]);
        w.merge(F16(0.f), (key > pf + r) | (key < pf + r - (win - 1)));
        p[0].template select<16, 1>(r * 16) = esimd::simd<bf16, 16>(w);
        l.template select<16, 1>(r * 16) += F16(p[0].template select<16, 1>(r * 16));
      }
#pragma unroll
      for (int d = 0; d < 8; ++d) {
        const esimd::simd<bf16, 256> b = esimd::block_load<bf16, 256>(reinterpret_cast<const bf16 *>(of_v(t) + d * 512), kA);
#pragma unroll
        for (int x = 0; x < 2; ++x) vdpas(d, x, 0, b);
      }
    };
    for (int i = 0; i < PD; ++i) ahead(t_lo + i);
    int t = t_lo;
    // the group's own range, the same for its two blocks of rows: they count the same barriers
    const int g_p0 = p0 + blk * RB * NR, g_live = rows - blk * RB * NR < RB * NR ? rows - blk * RB * NR : RB * NR, g_pl = g_p0 + g_live - 1;
    const int g_jhl = g_pl - (win - 1) > 0 ? g_pl - (win - 1) : 0;
    int g_lo = (g_jhl + 15) / 16, g_hi = (g_p0 + 1) / 16;
    if (g_lo < tbase) g_lo = tbase;
    if (g_hi > t_end) g_hi = t_end;
    const bool sync = g_live > NR;  // else half the group has left
    for (; t <= t_hi && t < g_lo; ++t) ahead(t + PD), plain(t);
    const int quads = (g_hi - g_lo) / 4;
    if (quads > 0) {
      esimd::simd<uint8_t, 512> ring[RING];
      const uint8_t *k0 = of_k(t), *v0 = of_v(t), *vp = v0;  // vp: the V before (nothing yet: weights of zero)
      const float *s0 = of_s(t);
      constexpr int KS = kAttnKVH * 2048, VS = kAttnKVH * 4096;
      // the operands of four tiles in the order their DPAS come: K, the V before, K, V, K, V, K, V; then the next four's
      auto fetch = [&](int j) SYCL_ESIMD_FUNCTION {
        const int n = j / 12, i = j % 12;
        const uint8_t *at = i < 4 ? k0 + n * KS + i * 512 : (n ? v0 + (n - 1) * VS : vp) + (i - 4) * 512;
        ring[j % RING] = esimd::block_load<uint8_t, 512>(at, kA);
      };
      F16 y[NR], f[NR];
      auto tick = [&](int i, int pi, const F16 &kr) SYCL_ESIMD_FUNCTION {  // row i's first step, row i - 1's second, ...: independent of each other
        if (i < NR) {
          y[i] = sc.template select<16, 1>(i * 16);
          const float sr = sq[i];
          f[i] = kr * sr;
        }
        if (i >= 1 && i - 1 < NR) {
          const F16 c(-kC * kLog2e);
          y[i - 1] = F16(__builtin_elementwise_fma(y[i - 1].data(), f[i - 1].data(), c.data()));
        }
        if (i >= 2 && i - 2 < NR) y[i - 2] = esimd::exp2(y[i - 2]);
        if (i >= 3 && i - 3 < NR) p[pi].template select<16, 1>((i - 3) * 16) = esimd::simd<bf16, 16>(y[i - 3]);
        if (i >= 4 && i - 4 < NR) l.template select<16, 1>((i - 4) * 16) += F16(p[pi].template select<16, 1>((i - 4) * 16));
      };
      // K's DPAS; beside them the last steps of the weights before (into p[pi]; pi < 0: none)
      auto kpart = [&](int j, int pi, const F16 &kr) SYCL_ESIMD_FUNCTION {
        sc = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int d = i >> 1, x = i & 1;
          kdpas(d, x, ring[(j + d) % RING]);
          if (x == 0) fetch(j + d + RING - 1);  // into the register of the operand before this one
          if (pi >= 0 && i < LAST) tick(NR + i, pi, kr);
        }
      };
      auto vpart = [&](int j, int pi, const F16 &kr) SYCL_ESIMD_FUNCTION {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          const int d = i >> 1, x = i & 1;
          vdpas(d, x, pi, ring[(j + d) % RING].template bit_cast_view<bf16>());
          if (x == 0) fetch(j + d + RING - 1);
          if (i >= LEAD) {  // the sixteen rows over the DPAS that are left
            constexpr int N = 16 - LEAD;
#pragma unroll
            for (int r = (i - LEAD) * NR / N; r < (i - LEAD + 1) * NR / N; ++r) tick(r, pi ^ 1, kr);
          }
        }
      };
      auto drain = [&](int pi, const F16 &kr) SYCL_ESIMD_FUNCTION {
#pragma unroll
        for (int i = 0; i < LAST; ++i) tick(NR + i, pi, kr);
      };
      p[1] = bf16(0.f);
#pragma unroll
      for (int j = 0; j < RING - 1; ++j) fetch(j);
      auto run = [&](auto together) SYCL_ESIMD_FUNCTION {
        if constexpr (together) ex::split_barrier<ex::split_barrier_action::signal>();
        for (int i = 0; i < quads; ++i) {
          if constexpr (together) ex::split_barrier<ex::split_barrier_action::wait>();
          ahead(t + PD), ahead(t + PD + 1), ahead(t + PD + 2), ahead(t + PD + 3);
          const F16 a = esimd::block_load<float, 16>(s0, kA), b = esimd::block_load<float, 16>(s0 + 32, kA), c = esimd::block_load<float, 16>(s0 + 64, kA), d = esimd::block_load<float, 16>(s0 + 96, kA);
          kpart(0, -1, a);
          vpart(4, 1, a);
          if constexpr (together) ex::split_barrier<ex::split_barrier_action::signal>();
          kpart(12, 0, a);
          vpart(16, 0, b);
          kpart(24, 1, b);
          vpart(28, 1, c);
          kpart(36, 0, c);
          vpart(40, 0, d);
          drain(1, d);
          vp = v0 + 3 * VS;
          k0 += 4 * KS, v0 += 4 * VS, s0 += 128, t += 4;
        }
        if constexpr (together) ex::split_barrier<ex::split_barrier_action::wait>();
      };
      if (sync) run(std::true_type{});
      else run(std::false_type{});
#pragma unroll
      for (int d = 0; d < 8; ++d) {  // the V of the last one
        const esimd::simd<bf16, 256> b = esimd::block_load<bf16, 256>(reinterpret_cast<const bf16 *>(vp + d * 512), kA);
#pragma unroll
        for (int x = 0; x < 2; ++x) vdpas(d, x, 1, b);
      }
    }
    for (; t <= t_hi; ++t) plain(t);
    if (!last) {
#pragma unroll
      for (int d = 0; d < 8; ++d)
#pragma unroll
        for (int i = 0; i < 2; ++i) esimd::block_store<float, 128>(mine + d * 256 + i * 128, o[d].template select<128, 1>(i * 128), kA);
#pragma unroll
      for (int i = 0; i < 2; ++i) esimd::block_store<float, 128>(mine + 2048 + i * 128, l.template select<128, 1>(i * 128), kA);
      return;
    }
    for (int r = 0; r < live; ++r) {
      const float il = 1.f / esimd::reduce<float>(F16(l.template select<16, 1>(r * 16)), std::plus<>());
      const float *gp = y0 + static_cast<size_t>(r0 + r) * kNatt + kQN + h * kHD;
      bf16 *out = out0 + static_cast<size_t>(r0 + r) * kQN + h * kHD;
#pragma unroll
      for (int d = 0; d < 8; ++d) {
        const F16 g = esimd::block_load<float, 16>(gp + d * 16);
        const esimd::simd<bf16, 16> res = F16(o[d].template select<16, 1>(r * 16)) * il / (esimd::exp(-g) + 1.f);
        res.copy_to(out + d * 16);
      }
    }
  });
}
#endif
}  // namespace

#ifndef GLIM_FA_DEC
// A window layer's bf16 keys as the kernel reads them: K8 [tile][kv head][4][8 x 4 dims][16 keys][4] int8, Sk [tile][kv head][16] their scales, tiles
// [t0, t0 + nt) of K into K8 / Sk from 0 on (its V needs nothing)
sycl::event fa_expand_bf16(sycl::queue &q, int t0, int nt, const bf16 *K, uint8_t *K8, float *Sk) {
  return q.parallel_for<class GlmFaExpBf>(sycl::range<1>(static_cast<size_t>(nt) * kAttnKVH), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
    const size_t at = id[0];
    const bf16 *k = K + (static_cast<size_t>(t0) * kAttnKVH + at) * kAttnTileElems;  // [8 x 16 dims][8 pairs of dims][16 keys][2]
    esimd::simd<bf16, 256> x[8];
    F16 mx(0.f);
#pragma unroll
    for (int d = 0; d < 8; ++d) {
      x[d] = esimd::block_load<bf16, 256>(k + d * 256);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const F16 a = x[d].select<16, 2>(i * 32), b = x[d].select<16, 2>(i * 32 + 1);
        mx = esimd::max(mx, esimd::max(esimd::abs(a), esimd::abs(b)));
      }
    }
    const F16 s = esimd::max(mx, 1e-20f) * (1.f / 127.f), rs = 1.f / s;
    esimd::block_store<float, 16>(Sk + at * 16, s);
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      esimd::simd<int8_t, 512> out;  // [8 x 4 dims][16 keys][4]
#pragma unroll
      for (int i = 0; i < 16; ++i) {  // pairs of dims
#pragma unroll
        for (int z = 0; z < 2; ++z) {
          const F16 a = x[g * 2 + i / 8].select<16, 2>((i % 8) * 32 + z);
          out.select<16, 4>((i / 2) * 64 + (i & 1) * 2 + z) = esimd::simd<int8_t, 16>(esimd::rnde<float, 16>(a * rs));
        }
      }
      esimd::block_store<int8_t, 512>(reinterpret_cast<int8_t *>(K8 + at * 2048 + g * 512), out);
    }
  });
}
// Tiles [t0, t0 + nt) of a global layer's fractional_q4 store as launch_over reads them (K8, Sk, V16 from 0 on): once per block for all its rows
sycl::event fa_expand_q4(sycl::queue &q, int t0, int nt, const uint8_t *K, const uint8_t *V, uint8_t *K8, float *Sk, bf16 *V16) {
  return q.parallel_for<class GlmFaExpQ4>(sycl::range<1>(static_cast<size_t>(nt) * kAttnKVH * 4), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
    const size_t at = id[0] / 4;
    const int g = static_cast<int>(id[0] % 4), t = t0 + static_cast<int>(at / kAttnKVH), kvh = static_cast<int>(at % kAttnKVH);
    // stage_unit's own form writes [K 2048][V 4096][scales 64] of one tile: give it each place in turn
    stage_unit<true>(g, t / kSub, 1 << 28, kvh, K + (t % kSub) * kAttnKVH * kAttnQ4TileBytes, V, 0u, K8 + at * 2048, {}, reinterpret_cast<uint8_t *>(Sk + at * 16));
    stage_unit<true>(16 + g, t / kSub, 1 << 28, kvh, K, V + (t % kSub) * kAttnKVH * kAttnQ4TileBytes, 0u, reinterpret_cast<uint8_t *>(V16) + at * 4096 - 16 * kHD);
  });
}
// A global layer's block from the expanded tiles [t0, t_end)
sycl::event fa_prefill_over(sycl::queue &q, int rows, const float *y0, int p0, int t0, int t_end, const bf16 *qb, const uint8_t *K8, const float *Sk, const bf16 *V16, bf16 *out0, float *acc, bool first,
                            bool last) {
  return launch_over(q, rows, y0, p0, 1 << 28, t0 * 16, t_end, qb, K8, Sk, V16, out0, acc, first, last);
}
sycl::event fa_prefill_win(sycl::queue &q, int rows, const float *y0, int p0, int win, int base, const bf16 *qb, const uint8_t *K8, const float *Sk, const bf16 *V, bf16 *out0) {
  return launch_over(q, rows, y0, p0, win, base, 1 << 28, qb, K8, Sk, V, out0);
}
sycl::event fa_prefill_q4(sycl::queue &q, int rows, const float *y0, int p0, const bf16 *qb, const uint8_t *K, const uint8_t *V, bf16 *out0) {
  return launch<false, 32>(q, rows, y0, p0, qb, K, V, out0, nullptr);
}
#else
// The decode side is a library of its own, compiled -fp-model=precise: with leave to reorder float arithmetic the compiler gives the chain and the
// branched kernel different last bits, and a row's bits must not depend on its step.
sycl::event fa_decode_q4(sycl::queue &q, int rows, int p0, const bf16 *qb, const uint8_t *K, const uint8_t *V, float *ascr, int st_lo, int st_n, Branch br, int ns) {
  if (rows < 1 || rows > 16) throw std::invalid_argument("fa_decode_q4: rows out of [1, 16]");
  auto step = [&](int lo, int n, float *ln, int sp) { return rows <= 8 ? launch_step<1>(q, rows, p0, qb, K, V, ascr, lo, n, ln, sp) : launch_step<2>(q, rows, p0, qb, K, V, ascr, lo, n, ln, sp); };
  if (br.t) {  // the side rows differ from the chain only from the tile of p0 on
    const int tail = p0 / kKeys;
    step(st_lo, tail > st_lo ? tail - st_lo : -1, br.ln, 0);
    return launch<true, 16, true>(q, rows, nullptr, p0, qb, K, V, nullptr, ascr, tail, 0, br, st_lo, br.ln);
  }
  return step(st_lo, st_n, nullptr, ns);
}
sycl::event fa_side(sycl::queue &q, int rows, Branch br) {
  const int ns = rows - br.nm;
  return q.parallel_for<class GlmFaSide>(sycl::range<1>(static_cast<size_t>(ns) * kSideTiles * kAttnKVH * 8), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
    const int i = static_cast<int>(id[0]), u = i % 8, kvh = i / 8 % kAttnKVH;
    const size_t t = static_cast<size_t>(i / (8 * kAttnKVH));  // side row x kSideTiles + tile
    const size_t at = t * kAttnKVH * kAttnQ4TileBytes;
    stage_unit<true>((u & 3) + (u >> 2) * 16, 0, 0, kvh, br.K4 + at, br.V4 + at, 0u, br.st + (t * kAttnKVH + kvh) * kFaSideTile);
  });
}
sycl::event fa_share(sycl::queue &q, int rows, const float *ascr, float *sum, int ns) {
  return q.parallel_for<class GlmFaShare>(sycl::range<1>(static_cast<size_t>(rows) * kAttnQH), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
    const size_t i = id[0];
    esimd::simd<float, 128> o(0.f);
    float l = 0.f;
    for (int b = 0; b < ns; ++b) {
      const float *p = ascr + (i * ns + b) * kAttnPartStride;
      o += esimd::block_load<float, 128>(p);
      l += esimd::block_load<float, 8>(p + kHD)[1];
    }
    esimd::block_store<float, 128>(sum + i * kHD, o);
    sum[static_cast<size_t>(rows) * kAttnQH * kHD + i] = l;
  });
}
sycl::event fa_share_add(sycl::queue &q, int rows, const float *sum, float *ascr) {
  return q.parallel_for<class GlmFaShareAdd>(sycl::range<1>(static_cast<size_t>(rows) * kAttnQH), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
    const size_t i = id[0];
    float *p = ascr + i * kFaSplits * kAttnPartStride;
    const esimd::simd<float, 128> o = esimd::block_load<float, 128>(p) + esimd::block_load<float, 128>(sum + i * kHD);
    esimd::block_store<float, 128>(p, o);
    p[kHD + 1] += sum[static_cast<size_t>(rows) * kAttnQH * kHD + i];
  });
}
#endif
}  // namespace glimmer
