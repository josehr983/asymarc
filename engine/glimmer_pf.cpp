// SPDX-License-Identifier: MIT AND Apache-2.0
// Copyright (c) 2026 Jose Herbas
// The structure follows src/kernels/gemm/w4a16_rows.cpp of Xenithium,
// Copyright 2026 Niluthon, Apache-2.0 (see THIRD_PARTY.md).
// Muse Glimmer 1.5 · many-row (prefill) GEMMs of fractional_q4 g256 matrices on int8 activations, compiled at 256 GRF.
#include "glimmer_pf.hpp"

#include <functional>
#include <stdexcept>
#include <sycl/ext/intel/esimd.hpp>

namespace glimmer {
namespace {
namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;
constexpr int kW = 16, kBlk = 1024, kOp = 256;

template <int KIND>
class GlmPeak;
template <int KIND>
sycl::event peak(sycl::queue &q, int threads, int iters, int *sink) {
  return q.parallel_for<GlmPeak<KIND>>(sycl::range<1>(static_cast<size_t>(threads)), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
    esimd::simd<int32_t, 128> acc[8];
    esimd::simd<float, 128> facc[8];
    const int seed = static_cast<int>(id[0]);
    esimd::simd<uint8_t, 256> a = esimd::simd<uint8_t, 256>(esimd::simd<int, 256>(seed, 3)), b = esimd::simd<uint8_t, 256>(esimd::simd<int, 256>(seed + 1, 5));
    esimd::simd<uint8_t, 512> b8 = esimd::simd<uint8_t, 512>(esimd::simd<int, 512>(seed + 1, 5));
    esimd::simd<bf16, 128> fa = esimd::simd<float, 128>(1.0f);
    esimd::simd<bf16, 256> fb = esimd::simd<float, 256>(0.5f);
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = i, facc[i] = 0.f;
    for (int it = 0; it < iters; ++it) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        if constexpr (KIND == 0)
          acc[i] = xmx::dpas<8, 8, int32_t, int32_t, uint8_t, uint8_t, xmx::dpas_argument_type::s4, xmx::dpas_argument_type::s8, 128, 256, 256>(acc[i], b, a);
        else if constexpr (KIND == 1)
          acc[i] = xmx::dpas<8, 8, int32_t, int32_t, uint8_t, uint8_t, xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8, 128, 512, 256>(acc[i], b8, a);
        else
          facc[i] = xmx::dpas<8, 8, float, float, bf16, bf16>(facc[i], fb, fa);
      }
    }
    int s = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if constexpr (KIND < 2) s += esimd::reduce<int>(acc[i], std::plus<>());
      else s += static_cast<int>(esimd::reduce<float>(facc[i], std::plus<>()));
    }
    if (s == 123456789) sink[0] = s;
  });
}

class GlmPfQuant;
}  // namespace


sycl::event xmx_peak(sycl::queue &q, int threads, int iters, int kind, int *sink) {
  return kind == 0 ? peak<0>(q, threads, iters, sink) : kind == 1 ? peak<1>(q, threads, iters, sink) : peak<2>(q, threads, iters, sink);
}

sycl::event pf_quant(sycl::queue &q, int m, int k, const bf16 *a, int8_t *codes, float *scl, float *sums, int sg, const uint16_t *mask, bf16 *sb) {
  const int G = k / 256, lds = pf_lds(m), rb = (m + 7) / 8, rbt = lds / 8;
  return q.parallel_for<GlmPfQuant>(sycl::range<1>(static_cast<size_t>(rb) * G), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
    const int g = static_cast<int>(id[0]) % G, r0 = static_cast<int>(id[0]) / G * 8;
    esimd::simd<float, 8> sv(0.f), sw(0.f), su(0.f);
    esimd::simd<uint16_t, 128> k0(0xFFFF), k1(0xFFFF);
    if (mask) k0 = esimd::block_load<uint16_t, 128>(mask + static_cast<size_t>(g) * 256), k1 = esimd::block_load<uint16_t, 128>(mask + static_cast<size_t>(g) * 256 + 128);
    esimd::simd<int8_t, 256> out[8];
#pragma unroll
    for (int c = 0; c < 8; ++c) out[c] = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int r = r0 + i;
      if (r >= m) continue;
      const bf16 *p = a + static_cast<size_t>(r) * k + static_cast<size_t>(g) * 256;
      esimd::simd<uint16_t, 128> b0 = esimd::block_load<uint16_t, 128>(reinterpret_cast<const uint16_t *>(p)), b1 = esimd::block_load<uint16_t, 128>(reinterpret_cast<const uint16_t *>(p) + 128);
      b0 &= k0, b1 &= k1;
      const esimd::simd<float, 128> v0 = esimd::simd<bf16, 128>(b0.template bit_cast_view<bf16>()), v1 = esimd::simd<bf16, 128>(b1.template bit_cast_view<bf16>());
      float a0 = esimd::hmax<float>(esimd::abs(v0)), a1 = esimd::hmax<float>(esimd::abs(v1));
      if (sg == 1) a0 = a1 = a0 > a1 ? a0 : a1;
      esimd::simd<float, 128> t0(0.f), t1(0.f);
      float s0 = 0.f, s1 = 0.f;
      if (a0 > 0.f) {
        s0 = esimd::div_ieee(a0, 127.f);
        t0 = esimd::rnde<float, 128>(v0 * esimd::div_ieee(127.f, a0));
        t0 = esimd::max(esimd::min(t0, 127.f), -127.f);
      }
      if (a1 > 0.f) {
        s1 = esimd::div_ieee(a1, 127.f);
        t1 = esimd::rnde<float, 128>(v1 * esimd::div_ieee(127.f, a1));
        t1 = esimd::max(esimd::min(t1, 127.f), -127.f);
      }
      sv[i] = s0, sw[i] = s1;
      su[i] = esimd::reduce<float>(t0, std::plus<>()) * s0 + esimd::reduce<float>(t1, std::plus<>()) * s1;
      esimd::simd<int8_t, 128> q0 = t0, q1 = t1;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        out[c].select<32, 1>(i * 32) = q0.select<32, 1>(c * 32);
        out[4 + c].select<32, 1>(i * 32) = q1.select<32, 1>(c * 32);
      }
    }
#pragma unroll
    for (int c = 0; c < 8; ++c)
      esimd::block_store<int8_t, 256>(codes + (static_cast<size_t>(g * 8 + c) * rbt + r0 / 8) * 256, out[c], esimd::properties{esimd::alignment<64>});
    esimd::block_store<float, 8>(scl + static_cast<size_t>(g * sg) * lds + r0, sv);
    if (sg == 2) esimd::block_store<float, 8>(scl + static_cast<size_t>(g * 2 + 1) * lds + r0, sw);
    if (sums) esimd::block_store<float, 8>(sums + static_cast<size_t>(g) * lds + r0, su);
    if (sb) {  // [16 groups][row block][8 rows][16]: the A operands of the offsets' DPAS
      esimd::simd<bf16, 8> hv = su;
      const esimd::simd<uint16_t, 8> hu = hv.template bit_cast_view<uint16_t>();
      const esimd::simd<uint32_t, 8> at(static_cast<uint32_t>(g % 16) * 2u, 32u);
      esimd::scatter<uint16_t, 8>(reinterpret_cast<uint16_t *>(sb) + (static_cast<size_t>(g / 16) * rbt + r0 / 8) * 128, at, hu);
    }
  });
}

class GlmPfOut;
sycl::event pf_outliers(sycl::queue &q, int m, int k, const bf16 *a, const int *ch, bf16 *ao) {
  return q.parallel_for<GlmPfOut>(sycl::range<2>(static_cast<size_t>(pf_lds(m)), kPfOut), [=](sycl::id<2> id) {
    const size_t r = id[0], j = id[1];
    ao[r * kPfOut + j] = r < static_cast<size_t>(m) ? a[r * static_cast<size_t>(k) + static_cast<size_t>(ch[j])] : bf16(0.f);
  });
}

namespace {
template <int MB, int NT, int R, int CG, bool GLU, int KB, int SG>
class GlmPfGemm;

// Work-group = R row blocks x CG column groups; an item = MB rows x NT tiles of 16 columns. A stage = KB groups of 256 k: the
// column groups' int4 units are staged once per work-group into SLM as s4 DPAS operands (double-buffered, one barrier per
// stage). A (pf_quant's DPAS operands) and B come one 32-k call ahead, in two register buffers taken in turn, so no DPAS
// waits on its own load. Per group: exact int32 sums (SG of them, one per scale of A), then
//   acc += sum_sg float(sum (q - 8) a) x (s_w x s_a) + ((8 + off) x s_w) x (sum a s_a)
// The outlier channels (ow) go first, one bf16 DPAS into acc.
template <int MB, int NT, int R, int CG, bool GLU, int KB, int SG>
sycl::event launch(sycl::queue &q, int m, int n, int k, const int8_t *codes, const float *scl, const float *sums, const uint8_t *w, const sycl::half *sw,
                   const uint16_t *off, float *c, bf16 *h, const bf16 *ow, const bf16 *ao) {
  constexpr int WG = R * CG, NH = GLU ? NT / 2 : NT, UPG = CG * NT * 8, UPI = (UPG + WG - 1) / WG, NC = 8;  // 256-byte units per group, per item
  static_assert(MB % 8 == 0 && UPG % WG == 0);
  const int tiles = n / kW, otiles = GLU ? tiles / 2 : tiles, G = k / 256, S = (G + KB - 1) / KB, lds = pf_lds(m), rbt = lds / 8, ldh = n / 2;
  const int cbs = (otiles + CG * NH - 1) / (CG * NH), rgs = (m + R * MB - 1) / (R * MB);
  const auto *off_h = reinterpret_cast<const sycl::half *>(off);
  return q.parallel_for<GlmPfGemm<MB, NT, R, CG, GLU, KB, SG>>(sycl::nd_range<1>(static_cast<size_t>(cbs) * rgs * WG, WG), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    esimd::slm_init<2 * KB * CG * NT * 2 * kBlk>();
    const int gid = static_cast<int>(it.get_group(0)), lid = static_cast<int>(it.get_local_id(0));
    const int rg = gid % rgs, cb = gid / rgs, rl = lid % R, cl = lid / R, m0 = (rg * R + rl) * MB;
    auto tile_of = [&](int g, int t) SYCL_ESIMD_FUNCTION {
      const int o = (cb * CG + g) * NH;
      if constexpr (GLU) return t < NH ? o + t : otiles + o + (t - NH);
      else return o + t;
    };
    auto tile_ok = [&](int g, int t) SYCL_ESIMD_FUNCTION { return (cb * CG + g) * NH + (GLU && t >= NH ? t - NH : t) < otiles; };
    // SLM unit (buffer, group of the stage, column group, 32-k call, tile)
    auto slot = [&](int buf, int j, int g, int cc, int t) SYCL_ESIMD_FUNCTION { return static_cast<uint32_t>(((((buf * KB + j) * CG + g) * NC + cc) * NT + t) * kOp); };
    // this item's staged units of a group: u = lid + i WG = (column group, tile, call)
    auto unit = [&](int i, int *ug, int *ut, int *uc) SYCL_ESIMD_FUNCTION {
      const int un = lid + i * WG;
      *ug = un / (NT * NC), *ut = (un / NC) % NT, *uc = un % NC;
    };
    auto wload = [&](int g, int i) SYCL_ESIMD_FUNCTION {
      int ug, ut, uc;
      unit(i, &ug, &ut, &uc);
      const int tt = tile_ok(ug, ut) ? tile_of(ug, ut) : tiles - 1;
      return esimd::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t *>(w + (static_cast<size_t>(g * 2 + uc / 4) * tiles + tt) * kBlk + (uc % 4) * kOp),
                                             esimd::properties{esimd::alignment<64>});
    };
    auto wstore = [&](esimd::simd<uint32_t, 64> v, int buf, int j, int i) SYCL_ESIMD_FUNCTION {
      int ug, ut, uc;
      unit(i, &ug, &ut, &uc);
      esimd::simd<uint8_t, 256> nb = v.template bit_cast_view<uint8_t>();
#pragma unroll
      for (int q4 = 0; q4 < 4; ++q4) {
        esimd::simd<uint32_t, 16> x = esimd::simd<uint32_t, 16>(nb.template select<16, 1>(q4 * 64));
#pragma unroll
        for (int b = 1; b < 4; ++b) x |= esimd::simd<uint32_t, 16>(nb.template select<16, 1>(q4 * 64 + b * 16)) << (8 * b);
        v.template select<16, 1>(q4 * 16) = x ^ 0x88888888u;
      }
      esimd::slm_block_store<uint32_t, 64>(slot(buf, j, ug, uc, ut), v);
    };
    const bool live = m0 < m;
    esimd::simd<uint8_t, 32 * MB> a[2];
    esimd::simd<uint8_t, NT * kOp> b[2];
    auto aload = [&](int x, int call) SYCL_ESIMD_FUNCTION {
      const uint8_t *p = reinterpret_cast<const uint8_t *>(codes) + (static_cast<size_t>(call) * rbt + m0 / 8) * 256;
#pragma unroll
      for (int i = 0; i < MB / 16; ++i)
        a[x].template select<512, 1>(i * 512) = esimd::block_load<uint8_t, 512>(p + i * 512, esimd::properties{esimd::alignment<64>});
      if constexpr (MB % 16 != 0) a[x].template select<256, 1>(MB / 16 * 512) = esimd::block_load<uint8_t, 256>(p + MB / 16 * 512, esimd::properties{esimd::alignment<64>});
    };
    auto bload = [&](int x, int buf, int j, int cc) SYCL_ESIMD_FUNCTION {
      const uint32_t o = slot(buf, j, cl, cc, 0);
#pragma unroll
      for (int i = 0; i < NT / 2; ++i) b[x].template select<512, 1>(i * 512) = esimd::slm_block_load<uint8_t, 512>(o + i * 512);
    };
    esimd::simd<float, NT * MB * kW> acc(0.f);
    if (live) aload(0, 0);
    if (live && ow) {
      esimd::simd<bf16, MB * kPfOut> oa;
#pragma unroll
      for (int r = 0; r < MB / 8; ++r) oa.template select<128, 1>(r * 128) = esimd::block_load<bf16, 128>(ao + static_cast<size_t>(m0 + r * 8) * kPfOut);
#pragma unroll
      for (int t = 0; t < NT; ++t) {
        const int tt = tile_ok(cl, t) ? tile_of(cl, t) : tiles - 1;
        const esimd::simd<bf16, 256> ob = esimd::block_load<bf16, 256>(ow + static_cast<size_t>(tt) * 256);
#pragma unroll
        for (int r = 0; r < MB / 8; ++r) {
          auto av = acc.template select<128, 1>((t * MB + r * 8) * kW);
          esimd::simd<float, 128> c0 = av;
          av = xmx::dpas<8, 8, float>(c0, ob, esimd::simd<bf16, 128>(oa.template select<128, 1>(r * 128)));
        }
      }
    }
#pragma unroll
    for (int j = 0; j < KB; ++j)
#pragma unroll
      for (int i = 0; i < UPI; ++i)
        if (j < G) wstore(wload(j, i), 0, j, i);
    esimd::barrier();
    if (live) bload(0, 0, 0, 0);
    for (int s = 0; s < S; ++s) {
      const int buf = s & 1;
      esimd::simd<uint32_t, 64> wn[KB * UPI];
#pragma unroll
      for (int j = 0; j < KB; ++j)
        if ((s + 1) * KB + j < G) {
#pragma unroll
          for (int i = 0; i < UPI; ++i) wn[j * UPI + i] = wload((s + 1) * KB + j, i);
        }
#pragma unroll
      for (int j = 0; j < KB; ++j) {
        const int g = s * KB + j;
        if (g >= G || !live) break;
        esimd::simd<float, NT * kW> sv, so;
#pragma unroll
        for (int t = 0; t < NT; ++t) {
          const size_t at = static_cast<size_t>(g) * n + (tile_ok(cl, t) ? tile_of(cl, t) : tiles - 1) * kW;
          sv.template select<kW, 1>(t * kW) = esimd::block_load<sycl::half, kW>(sw + at);
          so.template select<kW, 1>(t * kW) = esimd::block_load<sycl::half, kW>(off_h + at);
        }
        const esimd::simd<float, MB> su = esimd::block_load<float, MB>(sums + static_cast<size_t>(g) * lds + m0);
        esimd::simd<float, MB> sa[SG];
#pragma unroll
        for (int i = 0; i < SG; ++i) sa[i] = esimd::block_load<float, MB>(scl + static_cast<size_t>(g * SG + i) * lds + m0);
        esimd::simd<int32_t, NT * MB * kW> gs = 0;
#pragma unroll
        for (int cc = 0; cc < NC; ++cc) {
          const int x = cc & 1, y = x ^ 1;
          if (cc + 1 < NC) {
            aload(y, g * NC + cc + 1);
            bload(y, buf, j, cc + 1);
          } else if (g + 1 < G) {
            aload(y, (g + 1) * NC);
            if (j + 1 < KB) bload(y, buf, j + 1, 0);
          }
#pragma unroll
          for (int t = 0; t < NT; ++t)
#pragma unroll
            for (int r = 0; r < MB / 8; ++r) {
              auto gv = gs.template select<128, 1>((t * MB + r * 8) * kW);
              esimd::simd<int32_t, 128> c0 = gv;
              gv = xmx::dpas<8, 8, int32_t, int32_t, uint8_t, uint8_t, xmx::dpas_argument_type::s4, xmx::dpas_argument_type::s8, 128, kOp, 256>(
                  c0, b[x].template select<kOp, 1>(t * kOp), a[x].template select<256, 1>(r * 256));
            }
          if (cc % (NC / SG) == NC / SG - 1) {
            const int i = cc / (NC / SG);
#pragma unroll
            for (int t = 0; t < NT; ++t)
#pragma unroll
              for (int r = 0; r < MB; ++r)
                acc.template select<kW, 1>((t * MB + r) * kW) += esimd::simd<float, kW>(gs.template select<kW, 1>((t * MB + r) * kW)) * (sv.template select<kW, 1>(t * kW) * sa[i][r]);
            if (i + 1 < SG) gs = 0;
          }
        }
        so = (so + 8.f) * sv;
#pragma unroll
        for (int t = 0; t < NT; ++t)
#pragma unroll
          for (int r = 0; r < MB; ++r) acc.template select<kW, 1>((t * MB + r) * kW) += so.template select<kW, 1>(t * kW) * su[r];
      }
#pragma unroll
      for (int j = 0; j < KB; ++j)
        if ((s + 1) * KB + j < G) {
#pragma unroll
          for (int i = 0; i < UPI; ++i) wstore(wn[j * UPI + i], buf ^ 1, j, i);
        }
      esimd::barrier();
      if (live && s + 1 < S) bload(0, buf ^ 1, 0, 0);
    }
    if (!live) return;
#pragma unroll
    for (int t = 0; t < NH; ++t) {
      if (!tile_ok(cl, t)) continue;
      const int ot = (cb * CG + cl) * NH + t;
#pragma unroll
      for (int r = 0; r < MB; ++r) {
        if (m0 + r >= m) break;
        if constexpr (GLU) {
          const esimd::simd<float, kW> gv = esimd::simd<bf16, kW>(acc.template select<kW, 1>((t * MB + r) * kW));
          const esimd::simd<float, kW> uv = esimd::simd<bf16, kW>(acc.template select<kW, 1>(((t + NH) * MB + r) * kW));
          const esimd::simd<bf16, kW> hv = gv / (esimd::exp(-gv) + 1.f) * uv;
          hv.copy_to(h + static_cast<size_t>(m0 + r) * ldh + static_cast<size_t>(ot) * kW);
        } else {
          const esimd::simd<float, kW> v = acc.template select<kW, 1>((t * MB + r) * kW);
          v.copy_to(c + static_cast<size_t>(m0 + r) * n + static_cast<size_t>(ot) * kW);
        }
      }
    }
  });
}

template <int MB, int NT, int R, int CG, bool GLU, int SG, int AL, int PB, int PD>
class GlmPfDirect;
// The weights lie in memory as the DPAS takes them (pf_pack), so nothing is staged and nobody waits: work-group = R row blocks x CG column
// groups on one core, which read the same weights and codes; an item = MB rows x NT tiles of 16 columns. A in AL register buffers of one 32-k
// call taken in turn (AL - 1 calls ahead), B in two of PB calls. Per group of 256 k: exact int32 sums (SG of them, one per scale of A), then
//   acc += float(sum (q - 8) a) x (s_w x s_a)
// The offsets' term is a product of rank k / 256, [rows][sum a s_a] x [(8 + off) s_w]: one bf16 DPAS per 16 groups, before the rest.
// PD: calls ahead the group asks the caches for its operands (0: no prefetch), each piece by one of its threads
template <int MB, int NT, int R, int CG, bool GLU, int SG, int AL, int PB, int PD = 0>
sycl::event launch_direct(sycl::queue &q, int m, int n, int k, const int8_t *codes, const float *scl, const bf16 *sb, const uint8_t *w, const sycl::half *sw,
                          const bf16 *so, float *c, bf16 *h, const bf16 *ow, const bf16 *ao, int nout, int ldh) {
  constexpr int WG = R * CG, NH = GLU ? NT / 2 : NT, NC = 8;
  static_assert(MB % 8 == 0 && NC % AL == 0 && (PB == 1 || PB == 2));
  const int tiles = n / kW, otiles = GLU ? tiles / 2 : tiles, G = k / 256, lds = pf_lds(m), rbt = lds / 8, gc = (G + 15) / 16;
  const int cbs = (otiles + CG * NH - 1) / (CG * NH), rgs = (m + R * MB - 1) / (R * MB);
  constexpr auto kA = esimd::properties{esimd::alignment<64>};
  return q.parallel_for<GlmPfDirect<MB, NT, R, CG, GLU, SG, AL, PB, PD>>(sycl::nd_range<1>(static_cast<size_t>(cbs) * rgs * WG, WG), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const int gid = static_cast<int>(it.get_group(0)), lid = static_cast<int>(it.get_local_id(0));
    const int rl = lid % R, cl = lid / R, m0 = (gid % rgs * R + rl) * MB, o0 = (gid / rgs * CG + cl) * NH;
    if (m0 >= m || o0 >= otiles) return;
    auto tile_of = [&](int t) SYCL_ESIMD_FUNCTION {
      const int o = o0 + (GLU && t >= NH ? t - NH : t), oc = o < otiles ? o : otiles - 1;
      return GLU && t >= NH ? otiles + oc : oc;
    };
    esimd::simd<uint8_t, 32 * MB> a[AL];
    esimd::simd<uint8_t, NT * PB * kOp> b[2];
    auto aload = [&](int x, int call) SYCL_ESIMD_FUNCTION {
      const uint8_t *p = reinterpret_cast<const uint8_t *>(codes) + (static_cast<size_t>(call) * rbt + m0 / 8) * 256;
#pragma unroll
      for (int i = 0; i < MB / 16; ++i) a[x].template select<512, 1>(i * 512) = esimd::block_load<uint8_t, 512>(p + i * 512, kA);
      if constexpr (MB % 16 != 0) a[x].template select<256, 1>(MB / 16 * 512) = esimd::block_load<uint8_t, 256>(p + MB / 16 * 512, kA);
    };
    auto bload = [&](int x, int g, int cc) SYCL_ESIMD_FUNCTION {  // calls cc .. cc + PB - 1 of group g
      const size_t at = static_cast<size_t>(cc / 4) * tiles * kBlk + (cc % 4) * kOp;
#pragma unroll
      for (int t = 0; t < NT; ++t) b[x].template select<PB * kOp, 1>(t * PB * kOp) = esimd::block_load<uint8_t, PB * kOp>(w + (static_cast<size_t>(g) * 2 * tiles + tile_of(t)) * kBlk + at, kA);
    };
    auto ahead = [&](int call) SYCL_ESIMD_FUNCTION {  // the operands of a 32-k call, into the caches
      constexpr auto kP = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::cached>, esimd::cache_hint_L2<esimd::cache_hint::cached>};
      if (call >= G * NC) return;
      if (call % CG == cl) {
        const uint8_t *p = reinterpret_cast<const uint8_t *>(codes) + (static_cast<size_t>(call) * rbt + m0 / 8) * 256;
#pragma unroll
        for (int i = 0; i < MB / 16; ++i) esimd::prefetch<uint64_t, 64>(reinterpret_cast<const uint64_t *>(p + i * 512), kP);
      }
      if (call % 2 == 0 && call / 2 % R == rl) {
        const size_t at = static_cast<size_t>(call / 4) * tiles * kBlk + (call % 4) * kOp;
#pragma unroll
        for (int t = 0; t < NT; ++t) esimd::prefetch<uint64_t, 64>(reinterpret_cast<const uint64_t *>(w + static_cast<size_t>(tile_of(t)) * kBlk + at), kP);
      }
    };
    if constexpr (PD > 0)
      for (int i = AL - 1; i < PD; ++i) ahead(i);
    esimd::simd<float, NT * MB * kW> acc(0.f);
    auto low_rank = [&](esimd::simd<bf16, 256> ob, esimd::simd<bf16, MB * 16> am, int t) SYCL_ESIMD_FUNCTION {
#pragma unroll
      for (int r = 0; r < MB / 8; ++r) {
        auto av = acc.template select<128, 1>((t * MB + r * 8) * kW);
        const esimd::simd<float, 128> c0 = av;
        av = xmx::dpas<8, 8, float>(c0, ob, esimd::simd<bf16, 128>(am.template select<128, 1>(r * 128)));
      }
    };
    auto rows16 = [&](const bf16 *p) SYCL_ESIMD_FUNCTION {
      esimd::simd<bf16, MB * 16> am;
#pragma unroll
      for (int r = 0; r < MB / 8; ++r) am.template select<128, 1>(r * 128) = esimd::block_load<bf16, 128>(p + r * 128, kA);
      return am;
    };
#pragma unroll
    for (int x = 0; x < AL - 1; ++x) aload(x, x);
    bload(0, 0, 0);
    for (int j = 0; j < gc; ++j) {  // the offsets
      esimd::simd<bf16, 256> ob[NT];
#pragma unroll
      for (int t = 0; t < NT; ++t) ob[t] = esimd::block_load<bf16, 256>(so + (static_cast<size_t>(tile_of(t)) * gc + j) * 256, kA);
      const esimd::simd<bf16, MB * 16> am = rows16(sb + (static_cast<size_t>(j) * rbt + m0 / 8) * 128);
#pragma unroll
      for (int t = 0; t < NT; ++t) low_rank(ob[t], am, t);
    }
    for (int z = 0; z < nout; ++z) {  // the outlier channels
      const esimd::simd<bf16, MB * 16> am = rows16(ao + (static_cast<size_t>(z) * lds + m0) * kPfOut);
#pragma unroll
      for (int t = 0; t < NT; ++t) low_rank(esimd::block_load<bf16, 256>(ow + (static_cast<size_t>(z) * tiles + tile_of(t)) * 256), am, t);
    }
    for (int g = 0; g < G; ++g) {
      esimd::simd<float, NT * kW> sv;
#pragma unroll
      for (int t = 0; t < NT; ++t) sv.template select<kW, 1>(t * kW) = esimd::block_load<sycl::half, kW>(sw + static_cast<size_t>(g) * n + tile_of(t) * kW);
      esimd::simd<float, MB> sa[SG];
#pragma unroll
      for (int i = 0; i < SG; ++i) sa[i] = esimd::block_load<float, MB>(scl + static_cast<size_t>(g * SG + i) * lds + m0);
      esimd::simd<int32_t, NT * MB * kW> gs;
#pragma unroll
      for (int cc = 0; cc < NC; ++cc) {
        const int an = cc + AL - 1, bx = cc / PB & 1;
        if constexpr (PD > 0) ahead(g * NC + cc + PD);
        if (an < NC || g + 1 < G) aload(an % AL, g * NC + an);
        if (cc % PB == 0) {
          if (cc + PB < NC) bload(bx ^ 1, g, cc + PB);
          else if (g + 1 < G) bload(bx ^ 1, g + 1, 0);
        }
#pragma unroll
        for (int t = 0; t < NT; ++t)
#pragma unroll
          for (int r = 0; r < MB / 8; ++r) {
            auto gv = gs.template select<128, 1>((t * MB + r * 8) * kW);
            const esimd::simd<uint8_t, kOp> bo = b[bx].template select<kOp, 1>((t * PB + cc % PB) * kOp);
            const esimd::simd<uint8_t, 256> ao8 = a[cc % AL].template select<256, 1>(r * 256);
            if (cc % (NC / SG) == 0) {
              gv = xmx::dpas<8, 8, int32_t, uint8_t, uint8_t, xmx::dpas_argument_type::s4, xmx::dpas_argument_type::s8, kOp, 256>(bo, ao8);
            } else {
              const esimd::simd<int32_t, 128> c0 = gv;
              gv = xmx::dpas<8, 8, int32_t, int32_t, uint8_t, uint8_t, xmx::dpas_argument_type::s4, xmx::dpas_argument_type::s8, 128, kOp, 256>(c0, bo, ao8);
            }
          }
        if (cc % (NC / SG) == NC / SG - 1) {
          const int i = cc / (NC / SG);
#pragma unroll
          for (int t = 0; t < NT; ++t)
#pragma unroll
            for (int r = 0; r < MB; ++r)
              acc.template select<kW, 1>((t * MB + r) * kW) += esimd::simd<float, kW>(gs.template select<kW, 1>((t * MB + r) * kW)) * (sv.template select<kW, 1>(t * kW) * sa[i][r]);
        }
      }
    }
    if constexpr (!GLU) {  // rows of NT tiles in one write
      if (o0 + NT <= otiles) {
#pragma unroll
        for (int r = 0; r < MB; ++r) {
          if (m0 + r >= m) break;
          const size_t at = static_cast<size_t>(m0 + r) * n + static_cast<size_t>(o0) * kW;
          esimd::simd<float, NT * kW> v;
#pragma unroll
          for (int t = 0; t < NT; ++t) v.template select<kW, 1>(t * kW) = acc.template select<kW, 1>((t * MB + r) * kW);
          esimd::block_store<float, NT * kW>(c + at, v, esimd::properties{esimd::alignment<64>});
        }
        return;
      }
    }
#pragma unroll
    for (int t = 0; t < NH; ++t) {
      const int ot = o0 + t;
      if (ot >= otiles) break;
#pragma unroll
      for (int r = 0; r < MB; ++r) {
        if (m0 + r >= m) break;
        if constexpr (GLU) {
          const esimd::simd<float, kW> gv = esimd::simd<bf16, kW>(acc.template select<kW, 1>((t * MB + r) * kW));
          const esimd::simd<float, kW> uv = esimd::simd<bf16, kW>(acc.template select<kW, 1>(((t + NH) * MB + r) * kW));
          const esimd::simd<bf16, kW> hv = gv / (esimd::exp(-gv) + 1.f) * uv;
          hv.copy_to(h + static_cast<size_t>(m0 + r) * ldh + static_cast<size_t>(ot) * kW);
        } else {
          const esimd::simd<float, kW> v = acc.template select<kW, 1>((t * MB + r) * kW);
          v.copy_to(c + static_cast<size_t>(m0 + r) * n + static_cast<size_t>(ot) * kW);
        }
      }
    }
  });
}
}  // namespace

// Packed blocks (byte (kg / 2) 16 + lane, even k in the low nibble) <-> s4 DPAS operands: per 32 k, [4][16 lanes][8 nibbles of k], q - 8
void pf_pack(const uint8_t *in, uint8_t *out, size_t bytes) {
  for (size_t b = 0; b < bytes; b += 64)
    for (int i = 0; i < 4; ++i)
      for (int l = 0; l < 16; ++l) out[b + static_cast<size_t>(l * 4 + i)] = in[b + static_cast<size_t>(i * 16 + l)] ^ 0x88;
}

// The offsets' operands: [n/16][groups / 16][8 pairs of groups][16 columns][2] = (8 + off) x s
size_t pf_so_elems(int n, int k) { return static_cast<size_t>(n / kW) * ((k / 256 + 15) / 16) * 256; }
sycl::event pf_so(sycl::queue &q, int n, int k, const sycl::half *s, const uint16_t *off, bf16 *so) {
  const int G = k / 256, gc = (G + 15) / 16;
  const auto *o = reinterpret_cast<const sycl::half *>(off);
  return q.parallel_for(sycl::range<2>(static_cast<size_t>(n), static_cast<size_t>(gc) * 16), [=](sycl::id<2> id) {
    const int col = static_cast<int>(id[0]), g = static_cast<int>(id[1]);
    const size_t at = static_cast<size_t>(g) * n + col;
    so[(static_cast<size_t>(col / kW) * gc + g / 16) * 256 + static_cast<size_t>(g % 16 / 2 * 32 + col % kW * 2 + g % 2)] =
        g < G ? bf16((8.f + static_cast<float>(o[at])) * static_cast<float>(s[at])) : bf16(0.f);
  });
}

sycl::event pf_gemm_direct(sycl::queue &q, int m, int n, int k, const int8_t *codes, const float *scl, const bf16 *sb, const uint8_t *w, const sycl::half *s,
                           const bf16 *so, float *c, bf16 *h, int sg, const bf16 *ow, const bf16 *ao, int shape, int nout, int ldh) {
  if (n % 32 || k % 256) throw std::invalid_argument("pf_gemm_direct: n % 32, k % 256");
  if (!ow) nout = 0;
  if (!ldh) ldh = n / 2;
  // rows per work-group: 256 (32 threads), or 128 / 64 (16 / 8 threads: a little slower per row) when that wastes fewer of them
  int rg = shape >> 4;
  if (!rg) {
    const float c1 = static_cast<float>((m + 255) / 256 * 256), c2 = static_cast<float>((m + 127) / 128 * 128) * 1.03f, c3 = static_cast<float>((m + 63) / 64 * 64) * 1.06f;
    rg = c1 <= c2 && c1 <= c3 ? 1 : c2 <= c3 ? 2 : 3;
  }
  const bool pre = (shape & 1) && !h;  // the caches asked ahead: B60, float outputs only (5-14 % faster; the GLU ones and the B50 lose by it)
#define GLM_PFD(R, GLU, SG, PD) launch_direct<32, 2, R, 4, GLU, SG, 2, 2, PD>(q, m, n, k, codes, scl, sb, w, s, so, c, h, ow, ao, nout, ldh)
#define GLM_PFR(R) (h ? (sg == 2 ? GLM_PFD(R, true, 2, 0) : GLM_PFD(R, true, 1, 0)) : pre ? (sg == 2 ? GLM_PFD(R, false, 2, 6) : GLM_PFD(R, false, 1, 6)) : (sg == 2 ? GLM_PFD(R, false, 2, 0) : GLM_PFD(R, false, 1, 0)))
  switch (rg) {
    case 1: return GLM_PFR(8);
    case 2: return GLM_PFR(4);
    default: return GLM_PFR(2);
  }
#undef GLM_PFR
#undef GLM_PFD
}
sycl::event pf_gemm(sycl::queue &q, int m, int n, int k, const int8_t *codes, const float *scl, const float *sums, const uint8_t *w, const sycl::half *s,
                    const uint16_t *off, float *c, bf16 *h, int sg, const bf16 *ow, const bf16 *ao, int shape) {
  if (n % 32 || k % 256) throw std::invalid_argument("pf_gemm: n % 32, k % 256");
#define GLM_PF(MB, NT, R, CG, KB)                                                                                             \
  (sg == 2 ? (h ? launch<MB, NT, R, CG, true, KB, 2>(q, m, n, k, codes, scl, sums, w, s, off, c, h, ow, ao)                   \
                : launch<MB, NT, R, CG, false, KB, 2>(q, m, n, k, codes, scl, sums, w, s, off, c, h, ow, ao))                 \
           : (h ? launch<MB, NT, R, CG, true, KB, 1>(q, m, n, k, codes, scl, sums, w, s, off, c, h, ow, ao)                   \
                : launch<MB, NT, R, CG, false, KB, 1>(q, m, n, k, codes, scl, sums, w, s, off, c, h, ow, ao)))
  switch (shape) {
    case 1: return GLM_PF(32, 2, 16, 2, 2);
    case 2: return GLM_PF(32, 2, 8, 4, 1);
    default: return GLM_PF(32, 2, 8, 4, 2);
  }
#undef GLM_PF
}
}  // namespace glimmer