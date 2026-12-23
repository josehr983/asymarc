// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Jose Herbas
// Muse Glimmer 1.5 · the plain attention kernels, 256 GRF (-doubleGRF): a prefill's rows over bf16 KV, a step's (Split-K, eight rows an item at every row
// count: a row's bits do not depend on the step's rows) over bf16 KV or the global layers' fractional_q4, and that store's own kernels.
#include "glimmer_attn.hpp"

#include <stdexcept>
#include <sycl/ext/intel/esimd.hpp>

namespace glimmer {
namespace {

namespace esimd = sycl::ext::intel::esimd;
namespace xmx = esimd::xmx;

constexpr int kNatt = 2 * kAttnQH * kAttnHD + 2 * kAttnKVH * kAttnHD;  // 8704
constexpr int kQN = kAttnQH * kAttnHD;                                 // 4096
constexpr float kEps = 1e-5f;
constexpr float kQScale = 3.87f;
constexpr float kAttScale = 0.08838834764831845f;                      // 1 / sqrt(128)
constexpr int kSubTiles = 4;                                           // 4 * 16 = 64 keys per super-tile
constexpr int kOpElems = 256;                                          // 16 * 16 bf16
constexpr int kSubElems = 8 * kOpElems;                                // 2048 bf16 = 4096 B
constexpr int kSuperElems = kSubTiles * kSubElems;                     // 8192 bf16 = 16384 B
constexpr uint32_t kKSlmOff = 0u;
constexpr uint32_t kVSlmOff = static_cast<uint32_t>(kSuperElems * sizeof(bf16));  // 16384 B
constexpr uint32_t kTotalSlmBytes = 2u * kVSlmOff;                                // 32768 B

using F16 = esimd::simd<float, 16>;
using F64 = esimd::simd<float, 64>;
using I16 = esimd::simd<int, 16>;

inline float rinv(float ms) SYCL_ESIMD_FUNCTION {
  esimd::simd<float, 8> v(ms);
  v = esimd::sqrt(v);
  return 1.f / v[0];
}

template <int RM>
inline esimd::simd<float, RM * 16> round_bf16_rm(esimd::simd<float, RM * 16> x) SYCL_ESIMD_FUNCTION {
  esimd::simd<uint32_t, RM * 16> bv = x.template bit_cast_view<uint32_t>();
  bv = (bv + 0x7FFFu + ((bv >> 16) & 1u)) & 0xFFFF0000u;
  return bv.template bit_cast_view<float>();
}

// Quantise 128 floats (4 groups of 32) using Meta's exact fractional_q4 g32 formula into group-major tile slot `cc`:
//   nibbles [g=0..3][tok=0..15][16 B], scales/offsets fp16 [g=0..3][tok=0..15]
inline void quant_q4_128_gm(F64 x0, F64 x1, uint8_t *tile, int cc) SYCL_ESIMD_FUNCTION {
  constexpr float kMinSc = 5.960464477539063e-8f;  // 2^-24
  uint16_t *sc_base = reinterpret_cast<uint16_t *>(tile + 1024);
  uint16_t *of_base = reinterpret_cast<uint16_t *>(tile + 1152);
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    const esimd::simd<float, 32> v = (g < 2) ? x0.select<32, 1>(g * 32) : x1.select<32, 1>((g - 2) * 32);
    const float lo = esimd::hmin<float>(v);
    const float hi = esimd::hmax<float>(v);
    const float span_raw = hi - lo;
    const float span = span_raw > 0.f ? span_raw : (hi < 0.f ? -hi : hi);
    const float sc_raw = span * (1.f / 15.f);
    esimd::simd<float, 8> sv_tmp(sc_raw > kMinSc ? sc_raw : kMinSc);
    esimd::simd<sycl::half, 8> sh_tmp = esimd::convert<sycl::half>(sv_tmp);
    const float sc_f = static_cast<float>(static_cast<sycl::half>(sh_tmp[0]));
    const uint16_t sb = sh_tmp.bit_cast_view<uint16_t>()[0];
    uint16_t ob = 0;
    esimd::simd<uint32_t, 32> qv(0u);
    if (sc_f > 0.f) {
      esimd::simd<float, 8> ov_tmp(lo / sc_f);
      esimd::simd<sycl::half, 8> oh_tmp = esimd::convert<sycl::half>(ov_tmp);
      const float of_f = static_cast<float>(static_cast<sycl::half>(oh_tmp[0]));
      ob = oh_tmp.bit_cast_view<uint16_t>()[0];
      esimd::simd<float, 32> qf = esimd::rnde<float, 32>(v / sc_f - of_f);
      qf = esimd::max(esimd::min(qf, 15.f), 0.f);
      qv = esimd::convert<uint32_t>(qf);
    }
    sc_base[g * 16 + cc] = sb;
    of_base[g * 16 + cc] = ob;
    const esimd::simd<uint32_t, 16> even = qv.select<16, 2>(0);
    const esimd::simd<uint32_t, 16> odd = qv.select<16, 2>(1);
    const esimd::simd<uint8_t, 16> packed = esimd::convert<uint8_t>(even | (odd << 4));
    packed.copy_to(tile + g * 256 + cc * 16);
  }
}

// Cooperatively stage one 64-key super-tile (BF16) into 32 KB SLM.
inline void stage_super_bf16(int lid, int wg, int st, int max_tile, int kvh, const bf16 *K, const bf16 *Vc) SYCL_ESIMD_FUNCTION {
  const int t0 = st * kSubTiles;
  for (int idx = lid; idx < kSubTiles * 8; idx += wg) {
    const int sub = idx >> 3;
    const int blk = idx & 7;
    const int t = t0 + sub;
    const uint32_t slm_off = static_cast<uint32_t>((sub * 8 + blk) * kOpElems * sizeof(bf16));
    if (t <= max_tile) {
      const size_t goff = (static_cast<size_t>(t) * kAttnKVH + kvh) * kAttnTileElems + blk * kOpElems;
      const esimd::simd<bf16, kOpElems> kv = esimd::block_load<bf16, kOpElems>(K + goff);
      const esimd::simd<bf16, kOpElems> vv = esimd::block_load<bf16, kOpElems>(Vc + goff);
      esimd::slm_block_store<bf16, kOpElems>(kKSlmOff + slm_off, kv);
      esimd::slm_block_store<bf16, kOpElems>(kVSlmOff + slm_off, vv);
    }
  }
}

// Cooperatively stage & dequantise one 64-key super-tile (group-major fractional_q4 g32) into the 32 KB BF16 DPAS SLM.
// 32 units = 2 (K/V) x 4 sub-tiles x 4 groups: one per work-item of 32, three contiguous loads and two 512-byte SLM stores each
inline void stage_super_q4(int lid, int wg, int st, int max_tile, int kvh, const uint8_t *K_q4, const uint8_t *V_q4) SYCL_ESIMD_FUNCTION {
  const int t0 = st * kSubTiles;
  for (int idx = lid; idx < 32; idx += wg) {
    const int is_v = idx >> 4;
    const int sub = (idx >> 2) & 3;
    const int g = idx & 3;
    const int t = t0 + sub;
    if (t > max_tile) continue;
    const uint8_t *base = (is_v ? V_q4 : K_q4) + (static_cast<size_t>(t) * kAttnKVH + kvh) * kAttnQ4TileBytes;
    esimd::simd<uint8_t, 256> pk = esimd::block_load<uint8_t, 256>(base + g * 256);
    const esimd::simd<float, 16> scv = esimd::block_load<sycl::half, 16>(reinterpret_cast<const sycl::half *>(base + 1024) + g * 16);
    const esimd::simd<float, 16> ofv = esimd::block_load<sycl::half, 16>(reinterpret_cast<const sycl::half *>(base + 1152) + g * 16);
    const uint32_t slm_base = is_v ? kVSlmOff : kKSlmOff;
#pragma unroll
    for (int hb = 0; hb < 2; ++hb) {
      const int dblk = g * 2 + hb;
      esimd::simd<bf16, 256> mat;
#pragma unroll
      for (int cc = 0; cc < 16; ++cc) {
        const esimd::simd<uint8_t, 8> pb = pk.select<8, 1>(cc * 16 + hb * 8);
        const esimd::simd<float, 8> q0 = pb & uint8_t(15);
        const esimd::simd<float, 8> q1 = pb >> uint8_t(4);
        const float sf = scv[cc], ov = ofv[cc];
        esimd::simd<float, 16> row;
        row.select<8, 2>(0) = (q0 + ov) * sf;
        row.select<8, 2>(1) = (q1 + ov) * sf;
        mat.select<16, 1>(cc * 16) = row;
      }
      const uint32_t slm_off = slm_base + static_cast<uint32_t>((sub * 8 + dblk) * kOpElems * sizeof(bf16));
      if (!is_v) {
        esimd::simd<uint32_t, 128> kd = mat.bit_cast_view<uint32_t>();
        esimd::simd<uint32_t, 128> bd;
#pragma unroll
        for (int pp = 0; pp < 8; ++pp) bd.select<16, 1>(pp * 16) = kd.select<16, 8>(pp).read();
        esimd::slm_block_store<bf16, 256>(slm_off, bd.bit_cast_view<bf16>());
      } else {
        esimd::simd<bf16, 256> bv;
#pragma unroll
        for (int qq = 0; qq < 8; ++qq) {
          bv.select<16, 2>(qq * 32) = mat.select<16, 1>((2 * qq) * 16).read();
          bv.select<16, 2>(qq * 32 + 1) = mat.select<16, 1>((2 * qq + 1) * 16).read();
        }
        esimd::slm_block_store<bf16, 256>(slm_off, bv);
      }
    }
  }
}

class GlmAttnPrefillK;

sycl::event launch_prefill(sycl::queue &q, int rows, const float *y0, int p0, int win, const bf16 *qb, const bf16 *K, const bf16 *Vc, bf16 *out0) {
  constexpr int kQB = 16;  // rows per work-group
  constexpr int kRM = 8;   // rows per work-item
  constexpr int kWG = 32;  // 16 Q heads * 2 row-blocks
  const int nblk = (rows + kQB - 1) / kQB;
  return q.parallel_for<GlmAttnPrefillK>(
      sycl::nd_range<1>(static_cast<size_t>(nblk) * kAttnKVH * kWG, kWG), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kTotalSlmBytes>();
        const int lid = static_cast<int>(it.get_local_id(0));
        const int grp = static_cast<int>(it.get_group(0));
        const int blk = grp / kAttnKVH;
        const int kvh = grp % kAttnKVH;
        const int h_local = lid & 15;
        const int rb = lid >> 4;
        const int h = kvh * kAttnG + h_local;
        const int wg_r0 = blk * kQB;
        const int wg_live = rows - wg_r0 < kQB ? rows - wg_r0 : kQB;
        const int my_r0 = wg_r0 + rb * kRM;
        const int my_live = rows - my_r0 < kRM ? (rows - my_r0 > 0 ? rows - my_r0 : 0) : kRM;

        const int wg_pf = p0 + wg_r0;
        const int wg_pl = wg_pf + wg_live - 1;
        const int wg_jlo = win > 0 && wg_pf - (win - 1) > 0 ? wg_pf - (win - 1) : 0;
        const int st_lo = wg_jlo / kAttnSuperTile;
        const int st_hi = wg_pl / kAttnSuperTile;
        const int max_tile = wg_pl / kAttnTile;

        esimd::simd<bf16, kRM * kAttnHD> qreg;
        esimd::simd<int, kRM> lov(0), hiv(-1);
        const int my_pf = p0 + my_r0;
#pragma unroll
        for (int r = 0; r < kRM; ++r) {
          const int rr = r < my_live ? my_r0 + r : wg_r0;
          const size_t qat = (static_cast<size_t>(rr) * kAttnQH + h) * kAttnHD;
          qreg.select<64, 1>(r * kAttnHD) = esimd::block_load<bf16, 64>(qb + qat);
          qreg.select<64, 1>(r * kAttnHD + 64) = esimd::block_load<bf16, 64>(qb + qat + 64);
          if (r < my_live) {
            const int p = my_pf + r;
            lov[r] = win > 0 && p - (win - 1) > 0 ? p - (win - 1) : 0;
            hiv[r] = p;
          }
        }
        const int my_jlo_min = (win > 0 && my_pf - (win - 1) > 0) ? my_pf - (win - 1) : 0;
        const int my_jhi_max = my_live > 0 ? (my_pf + my_live - 1) : -1;
        const I16 lane16(0, 1);

        esimd::simd<float, kRM> m_run(-1e30f), l_run(0.f);
        esimd::simd<float, kRM * 16> o[8];
#pragma unroll
        for (int d = 0; d < 8; ++d) o[d] = 0.f;

        const int my_st_lo = my_jlo_min / kAttnSuperTile;
        const int my_st_hi = my_jhi_max >= 0 ? my_jhi_max / kAttnSuperTile : -1;

        for (int st = st_lo; st <= st_hi; ++st) {
          esimd::barrier();
          stage_super_bf16(lid, kWG, st, max_tile, kvh, K, Vc);
          esimd::barrier();
          if (st < my_st_lo || st > my_st_hi || my_live == 0) continue;

          const int t0 = st * kSubTiles;
          for (int sub = 0; sub < kSubTiles; ++sub) {
            const int t = t0 + sub;
            if (t > max_tile) break;
            const int tok0 = t * kAttnTile;
            const int tok1 = tok0 + kAttnTile - 1;
            if (tok1 < my_jlo_min || tok0 > my_jhi_max) continue;

            const uint32_t sub_off = static_cast<uint32_t>(sub * kSubElems * sizeof(bf16));
            esimd::simd<float, kRM * 16> sc(0.f);
#pragma unroll
            for (int d = 0; d < 8; ++d) {
              const esimd::simd<bf16, kOpElems> kb = esimd::slm_block_load<bf16, kOpElems>(kKSlmOff + sub_off + d * kOpElems * 2u);
              esimd::simd<bf16, kRM * 16> a;
#pragma unroll
              for (int r = 0; r < kRM; ++r) a.select<16, 1>(r * 16) = qreg.select<16, 1>(r * kAttnHD + d * 16);
              sc = xmx::dpas<8, kRM, float, float, bf16, bf16>(sc, kb, a);
            }
            sc *= kAttScale;

            const bool need_mask = (tok0 < (win > 0 ? (my_pf + my_live - 1 - (win - 1)) : 0)) || (tok1 >= my_pf);
            esimd::simd<float, kRM * 16> wv;
            if (need_mask) {
              const I16 jv = lane16 + tok0;
#pragma unroll
              for (int r = 0; r < kRM; ++r) {
                F16 sr = sc.select<16, 1>(r * 16);
                const int lo_r = lov[r], hi_r = hiv[r];
                const auto msk = (jv < lo_r) | (jv > hi_r);
                sr.merge(F16(-1e30f), msk);
                const float ms = esimd::hmax<float>(sr);
                if (ms > -1e20f) {
                  const float mr = m_run[r];
                  const float mn = ms > mr ? ms : mr;
                  if (mn > mr) {
                    const float alpha = mr > -1e20f ? esimd::exp(esimd::simd<float, 8>(mr - mn))[0] : 0.f;
                    l_run[r] *= alpha;
#pragma unroll
                    for (int d = 0; d < 8; ++d) o[d].select<16, 1>(r * 16) *= alpha;
                    m_run[r] = mn;
                  }
                  F16 wr = esimd::exp(sr - mn);
                  wr.merge(F16(0.f), msk);
                  l_run[r] += esimd::reduce<float>(wr, std::plus<>());
                  wv.select<16, 1>(r * 16) = wr;
                } else {
                  wv.select<16, 1>(r * 16) = 0.f;
                }
              }
            } else {
#pragma unroll
              for (int r = 0; r < kRM; ++r) {
                const F16 sr = sc.select<16, 1>(r * 16);
                const float ms = esimd::hmax<float>(sr);
                const float mr = m_run[r];
                const float mn = ms > mr ? ms : mr;
                if (mn > mr) {
                  const float alpha = mr > -1e20f ? esimd::exp(esimd::simd<float, 8>(mr - mn))[0] : 0.f;
                  l_run[r] *= alpha;
#pragma unroll
                  for (int d = 0; d < 8; ++d) o[d].select<16, 1>(r * 16) *= alpha;
                  m_run[r] = mn;
                }
                const F16 wr = esimd::exp(sr - mn);
                l_run[r] += esimd::reduce<float>(wr, std::plus<>());
                wv.select<16, 1>(r * 16) = wr;
              }
            }

            const esimd::simd<bf16, kRM * 16> ph = wv;
#pragma unroll
            for (int d = 0; d < 8; ++d) {
              const esimd::simd<bf16, kOpElems> vb = esimd::slm_block_load<bf16, kOpElems>(kVSlmOff + sub_off + d * kOpElems * 2u);
              o[d] = xmx::dpas<8, kRM, float, float, bf16, bf16>(o[d], vb, ph);
            }
          }
        }

        for (int r = 0; r < my_live; ++r) {
          const float il = 1.f / l_run[r];
          const float *gp = y0 + static_cast<size_t>(my_r0 + r) * kNatt + kQN + h * kAttnHD;
          bf16 *out = out0 + static_cast<size_t>(my_r0 + r) * kQN + h * kAttnHD;
#pragma unroll
          for (int d = 0; d < 8; ++d) {
            const F16 g = esimd::block_load<float, 16>(gp + d * 16);
            const F16 ov = o[d].select<16, 1>(r * 16);
            const esimd::simd<bf16, 16> res = ov * il / (esimd::exp(-g) + 1.f);
            res.copy_to(out + d * 16);
          }
        }
      });
}

// ---- a step: NS partial sums per row and head (Split-K); PLO: the weights in two bf16 pieces, value + rest ----
template <bool Q4, int NS, bool PLO>
class GlmAttnDecodeK;

template <bool Q4, int NS, bool PLO>
sycl::event launch_decode(sycl::queue &q, int rows, int p0, int win, const bf16 *qb, const uint8_t *K, const uint8_t *Vc, float *ascr, Branch br = {}) {
  constexpr int RM = 8;
  const int span = br.t ? br.last : rows - 1;
  const int nrb = (rows + RM - 1) / RM;
  const int wg = nrb * kAttnG;
  return q.parallel_for<GlmAttnDecodeK<Q4, NS, PLO>>(
      sycl::nd_range<1>(static_cast<size_t>(kAttnKVH) * NS * wg, wg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<kTotalSlmBytes>();
        const int lid = static_cast<int>(it.get_local_id(0));
        const int grp = static_cast<int>(it.get_group(0));
        const int kvh = grp / NS;
        const int split = grp % NS;
        const int h_local = lid & 15;
        const int rb = lid >> 4;
        const int h = kvh * kAttnG + h_local;
        const int my_r0 = rb * RM;
        const int my_live = rows - my_r0 < RM ? (rows - my_r0 > 0 ? rows - my_r0 : 0) : RM;

        const int wg_pf = p0;
        const int wg_pl = p0 + span;
        const int wg_jlo = win > 0 && wg_pf - (win - 1) > 0 ? wg_pf - (win - 1) : 0;
        const int st_lo = wg_jlo / kAttnSuperTile;
        const int st_hi = wg_pl / kAttnSuperTile;
        const int max_tile = wg_pl / kAttnTile;
        const int st_start = st_lo + ((split - st_lo % NS) + NS) % NS;

        esimd::simd<bf16, RM * kAttnHD> qreg;
        esimd::simd<int, RM> lov(0), hiv(-1);
        const int my_pf = p0 + my_r0;
        esimd::simd<int, RM> dep(0);
        if (br.t) dep = esimd::block_load<int, RM>(br.t + my_r0);
        const bool side = br.t && my_r0 + my_live > br.nm;  // this item has side rows
#pragma unroll
        for (int r = 0; r < RM; ++r) {
          const int rr = r < my_live ? my_r0 + r : 0;
          const size_t qat = (static_cast<size_t>(rr) * kAttnQH + h) * kAttnHD;
          qreg.template select<64, 1>(r * kAttnHD) = esimd::block_load<bf16, 64>(qb + qat);
          qreg.template select<64, 1>(r * kAttnHD + 64) = esimd::block_load<bf16, 64>(qb + qat + 64);
          if (r < my_live) {
            int p = my_pf + r;
            if (br.t) p = p0 + dep[r];
            lov[r] = win > 0 && p - (win - 1) > 0 ? p - (win - 1) : 0;
            hiv[r] = p;
          }
        }
        const I16 lane16(0, 1);

        esimd::simd<float, RM> m_run(-1e30f), l_run(0.f);
        esimd::simd<float, RM * 16> o[8];
#pragma unroll
        for (int d = 0; d < 8; ++d) o[d] = 0.f;

        for (int st = st_start; st <= st_hi; st += NS) {
          esimd::barrier();
          if constexpr (Q4) stage_super_q4(lid, wg, st, max_tile, kvh, K, Vc);
          else stage_super_bf16(lid, wg, st, max_tile, kvh, reinterpret_cast<const bf16 *>(K), reinterpret_cast<const bf16 *>(Vc));
          esimd::barrier();

          const int t0 = st * kSubTiles;
          for (int sub = 0; sub < kSubTiles; ++sub) {
            const int t = t0 + sub;
            if (t > max_tile) break;
            const int tok0 = t * kAttnTile;
            const uint32_t sub_off = static_cast<uint32_t>(sub * kSubElems * sizeof(bf16));

            esimd::simd<float, RM * 16> sc(0.f);
#pragma unroll
            for (int d = 0; d < 8; ++d) {
              const esimd::simd<bf16, kOpElems> kb = esimd::slm_block_load<bf16, kOpElems>(kKSlmOff + sub_off + d * kOpElems * 2u);
              esimd::simd<bf16, RM * 16> a;
#pragma unroll
              for (int r = 0; r < RM; ++r) a.template select<16, 1>(r * 16) = qreg.template select<16, 1>(r * kAttnHD + d * 16);
              sc = xmx::dpas<8, RM, float, float, bf16, bf16>(sc, kb, a);
            }
            const bool tail = side && t >= p0 / kAttnTile;
            const size_t own = tail ? static_cast<size_t>((t - p0 / kAttnTile) * kAttnKVH + kvh) * kAttnTileElems : 0;  // a side row's copy of this tile
            constexpr size_t kOwn = static_cast<size_t>(kSideTiles) * kAttnKVH * kAttnTileElems;
            if (tail) {
#pragma unroll
              for (int r = 0; r < RM; ++r) {
                if (my_r0 + r < br.nm || r >= my_live) continue;
                const bf16 *kp = br.K + (my_r0 + r - br.nm) * kOwn + own;
                F16 c0(0.f);
#pragma unroll
                for (int d = 0; d < 8; ++d)
                  c0 = xmx::dpas<8, 1, float, float, bf16, bf16>(c0, esimd::block_load<bf16, kOpElems>(kp + d * kOpElems), esimd::simd<bf16, 16>(qreg.template select<16, 1>(r * kAttnHD + d * 16)));
                sc.template select<16, 1>(r * 16) = c0;
              }
            }
            sc *= kAttScale;

            const I16 jv = lane16 + tok0;
            esimd::simd<float, RM * 16> wv(0.f);
            bool any_live = false;
#pragma unroll
            for (int r = 0; r < RM; ++r) {
              if (r >= my_live) continue;
              F16 sr = sc.template select<16, 1>(r * 16);
              const int lo_r = lov[r], hi_r = hiv[r];
              const auto msk = (jv < lo_r) | (jv > hi_r);
              sr.merge(F16(-1e30f), msk);
              const float ms = esimd::hmax<float>(sr);
              if (ms > -1e20f) {
                any_live = true;
                const float mr = m_run[r];
                const float mn = ms > mr ? ms : mr;
                if (mn > mr) {
                  const float alpha = mr > -1e20f ? esimd::exp(esimd::simd<float, 8>(mr - mn))[0] : 0.f;
                  l_run[r] *= alpha;
#pragma unroll
                  for (int d = 0; d < 8; ++d) o[d].template select<16, 1>(r * 16) *= alpha;
                  m_run[r] = mn;
                }
                F16 wr = esimd::exp(sr - mn);
                wr.merge(F16(0.f), msk);
                l_run[r] += esimd::reduce<float>(wr, std::plus<>());
                wv.template select<16, 1>(r * 16) = wr;
              }
            }
            if (!any_live) continue;
            if (tail) {  // a side row's weights go to its own V below
              esimd::simd<float, RM * 16> hi = wv;
              if constexpr (PLO) hi = round_bf16_rm<RM>(wv);
              esimd::simd<bf16, RM * 16> ph = hi, pw = wv - hi;
#pragma unroll
              for (int r = 0; r < RM; ++r) {
                if (my_r0 + r < br.nm || r >= my_live) continue;
                const bf16 *vp = br.V + (my_r0 + r - br.nm) * kOwn + own;
#pragma unroll
                for (int d = 0; d < 8; ++d) {
                  const esimd::simd<bf16, kOpElems> vb = esimd::block_load<bf16, kOpElems>(vp + d * kOpElems);
                  F16 c0 = o[d].template select<16, 1>(r * 16);
                  c0 = xmx::dpas<8, 1, float, float, bf16, bf16>(c0, vb, esimd::simd<bf16, 16>(ph.template select<16, 1>(r * 16)));
                  if constexpr (PLO) c0 = xmx::dpas<8, 1, float, float, bf16, bf16>(c0, vb, esimd::simd<bf16, 16>(pw.template select<16, 1>(r * 16)));
                  o[d].template select<16, 1>(r * 16) = c0;
                }
                wv.template select<16, 1>(r * 16) = 0.f;
              }
            }

            if constexpr (PLO) {
              const esimd::simd<float, RM * 16> hi = round_bf16_rm<RM>(wv);
              const esimd::simd<bf16, RM * 16> ph = hi;
              const esimd::simd<bf16, RM * 16> pw = wv - hi;
#pragma unroll
              for (int d = 0; d < 8; ++d) {
                const esimd::simd<bf16, kOpElems> vb = esimd::slm_block_load<bf16, kOpElems>(kVSlmOff + sub_off + d * kOpElems * 2u);
                o[d] = xmx::dpas<8, RM, float, float, bf16, bf16>(o[d], vb, ph);
                o[d] = xmx::dpas<8, RM, float, float, bf16, bf16>(o[d], vb, pw);
              }
            } else {
              const esimd::simd<bf16, RM * 16> ph = wv;
#pragma unroll
              for (int d = 0; d < 8; ++d) {
                const esimd::simd<bf16, kOpElems> vb = esimd::slm_block_load<bf16, kOpElems>(kVSlmOff + sub_off + d * kOpElems * 2u);
                o[d] = xmx::dpas<8, RM, float, float, bf16, bf16>(o[d], vb, ph);
              }
            }
          }
        }

        for (int r = 0; r < my_live; ++r) {
          float *dst = ascr + (static_cast<size_t>((my_r0 + r) * kAttnQH + h) * NS + split) * kAttnPartStride;
#pragma unroll
          for (int d = 0; d < 8; ++d) {
            const F16 ov = o[d].template select<16, 1>(r * 16);
            ov.copy_to(dst + d * 16);
          }
          dst[kAttnHD] = l_run[r] > 0.f ? m_run[r] : -1e30f;
          dst[kAttnHD + 1] = l_run[r];
        }
      });
}

class GlmKvStoreQ4K;
class GlmKvqQ4K;
class GlmAttnMergeK;

}  // namespace

sycl::event kv_store_q4(sycl::queue &q, int rows, const float *y0, int p0, uint8_t *K_q4, uint8_t *V_q4) {
  return q.parallel_for<GlmKvStoreQ4K>(sycl::nd_range<1>(static_cast<size_t>(rows) * kAttnKVH, kAttnKVH), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const int h = static_cast<int>(it.get_local_id(0)), row = static_cast<int>(it.get_group(0)), p = p0 + row;
    const float *y = y0 + static_cast<size_t>(row) * kNatt;
    const float *kp = y + 2 * kQN + h * kAttnHD, *vp = y + 2 * kQN + kAttnKVH * kAttnHD + h * kAttnHD;
    F64 k0 = esimd::block_load<float, 64>(kp), k1 = esimd::block_load<float, 64>(kp + 64);
    const float r = rinv((esimd::reduce<float>(k0 * k0, std::plus<>()) + esimd::reduce<float>(k1 * k1, std::plus<>())) / kAttnHD + kEps);
    k0 *= r;
    k1 *= r;
    const F64 v0 = esimd::block_load<float, 64>(vp), v1 = esimd::block_load<float, 64>(vp + 64);
    const int cc = p % kAttnTile;
    const size_t tile_off = (static_cast<size_t>(p / kAttnTile) * kAttnKVH + h) * kAttnQ4TileBytes;
    uint8_t *kt = K_q4 + tile_off, *vt = V_q4 + tile_off;
    quant_q4_128_gm(k0, k1, kt, cc);
    quant_q4_128_gm(v0, v1, vt, cc);
  });
}

sycl::event kvq_q4(sycl::queue &q, int rows, const float *y0, int p0, uint8_t *K_q4, uint8_t *V_q4, bf16 *qb, Branch br) {
  const int nm = br.t ? br.nm : rows, ns = rows - nm, base = rows * (kAttnQH + kAttnKVH);
  // the side rows' copies: every node of a path into its place, and the positions before p0 in its tile
  return q.parallel_for<GlmKvqQ4K>(sycl::range<1>(static_cast<size_t>(base + ns * kAttnKVH * 32)), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
    const int i = static_cast<int>(id[0]), e = i - base;
    int row = i / (kAttnQH + kAttnKVH), j = i % (kAttnQH + kAttnKVH), p = p0 + row;
    uint8_t *Kd = K_q4, *Vd = V_q4;
    if (e >= 0) {
      const int s = e / (32 * kAttnKVH), h = e / 32 % kAttnKVH, x = e % 32;
      Kd = br.K4 + static_cast<size_t>(s) * kSideTiles * kAttnKVH * kAttnQ4TileBytes, Vd = br.V4 + static_cast<size_t>(s) * kSideTiles * kAttnKVH * kAttnQ4TileBytes;
      if (x >= 16) {
        const int cc = x - 16;
        if (cc >= p0 % kAttnTile) return;
        const size_t from = (static_cast<size_t>(p0 / kAttnTile) * kAttnKVH + h) * kAttnQ4TileBytes, to = static_cast<size_t>(h) * kAttnQ4TileBytes;
#pragma unroll
        for (int kv = 0; kv < 2; ++kv) {
          const uint8_t *a = (kv ? V_q4 : K_q4) + from;
          uint8_t *b = (kv ? Vd : Kd) + to;
#pragma unroll
          for (int g = 0; g < 4; ++g) {
            esimd::simd<uint8_t, 16> nb;
            nb.copy_from(a + g * 256 + cc * 16);
            nb.copy_to(b + g * 256 + cc * 16);
            reinterpret_cast<uint16_t *>(b + 1024)[g * 16 + cc] = reinterpret_cast<const uint16_t *>(a + 1024)[g * 16 + cc];
            reinterpret_cast<uint16_t *>(b + 1152)[g * 16 + cc] = reinterpret_cast<const uint16_t *>(a + 1152)[g * 16 + cc];
          }
        }
        return;
      }
      if (x > br.t[nm + s]) return;
      row = br.t[32 + s * 16 + x], j = kAttnQH + h, p = p0 % kAttnTile + x;
    } else if (row >= nm && j >= kAttnQH) {
      return;
    }
    const float *y = y0 + static_cast<size_t>(row) * kNatt;
    if (j < kAttnQH) {
      const float *qp = y + j * kAttnHD;
      F64 q0 = esimd::block_load<float, 64>(qp), q1 = esimd::block_load<float, 64>(qp + 64);
      const float r = kQScale * rinv((esimd::reduce<float>(q0 * q0, std::plus<>()) + esimd::reduce<float>(q1 * q1, std::plus<>())) / kAttnHD + kEps);
      bf16 *qd = qb + (static_cast<size_t>(row) * kAttnQH + j) * kAttnHD;
      esimd::simd<bf16, 64>(q0 * r).copy_to(qd);
      esimd::simd<bf16, 64>(q1 * r).copy_to(qd + 64);
    } else {
      const int h = j - kAttnQH;
      const float *kp = y + 2 * kQN + h * kAttnHD, *vp = y + 2 * kQN + kAttnKVH * kAttnHD + h * kAttnHD;
      F64 k0 = esimd::block_load<float, 64>(kp), k1 = esimd::block_load<float, 64>(kp + 64);
      const float r = rinv((esimd::reduce<float>(k0 * k0, std::plus<>()) + esimd::reduce<float>(k1 * k1, std::plus<>())) / kAttnHD + kEps);
      k0 *= r;
      k1 *= r;
      const F64 v0 = esimd::block_load<float, 64>(vp), v1 = esimd::block_load<float, 64>(vp + 64);
      const int cc = p % kAttnTile;
      const size_t tile_off = (static_cast<size_t>(p / kAttnTile) * kAttnKVH + h) * kAttnQ4TileBytes;
      uint8_t *kt = Kd + tile_off, *vt = Vd + tile_off;
      quant_q4_128_gm(k0, k1, kt, cc);
      quant_q4_128_gm(v0, v1, vt, cc);
    }
  });
}

sycl::event attend_prefill_bf16(sycl::queue &q, int rows, const float *y0, int p0, int win, const bf16 *qb, const bf16 *K, const bf16 *Vc, bf16 *out0) {
  return launch_prefill(q, rows, y0, p0, win, qb, K, Vc, out0);
}

sycl::event attend_decode_bf16(sycl::queue &q, int rows, int p0, int win, const bf16 *qb, const bf16 *K, const bf16 *Vc, float *ascr, Branch br) {
  if (rows < 1 || rows > 16) throw std::invalid_argument("attend_decode_bf16: rows out of [1, 16]");
  const auto *kb = reinterpret_cast<const uint8_t *>(K), *vb = reinterpret_cast<const uint8_t *>(Vc);
  return win > 0 ? launch_decode<false, kAttnSplitsLocal, true>(q, rows, p0, win, qb, kb, vb, ascr, br)
                 : launch_decode<false, kAttnSplitsGlobal, true>(q, rows, p0, win, qb, kb, vb, ascr, br);
}

sycl::event attend_decode_q4(sycl::queue &q, int rows, int p0, const bf16 *qb, const uint8_t *K_q4, const uint8_t *V_q4, float *ascr) {
  if (rows < 1 || rows > 16) throw std::invalid_argument("attend_decode_q4: rows out of [1, 16]");
  return launch_decode<true, kAttnSplitsGlobal, false>(q, rows, p0, 0, qb, K_q4, V_q4, ascr);
}

sycl::event attend_merge(sycl::queue &q, int rows, const float *y0, int ns, const float *ascr, bf16 *out0) {
  return q.parallel_for<GlmAttnMergeK>(sycl::range<1>(static_cast<size_t>(rows) * kAttnQH), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
    const int row = static_cast<int>(id[0]) / kAttnQH;
    const int h = static_cast<int>(id[0]) % kAttnQH;
    const float *base = ascr + static_cast<size_t>(row * kAttnQH + h) * ns * kAttnPartStride;

    float m_tot = -1e30f;
    for (int s = 0; s < ns; ++s) {
      const float ls = base[s * kAttnPartStride + kAttnHD + 1];
      const float ms = base[s * kAttnPartStride + kAttnHD];
      if (ls > 0.f && ms > m_tot) m_tot = ms;
    }

    float l_tot = 0.f;
    F64 o0(0.f), o1(0.f);
    for (int s = 0; s < ns; ++s) {
      const float *p = base + s * kAttnPartStride;
      const float ls = p[kAttnHD + 1];
      if (ls <= 0.f) continue;
      const float ms = p[kAttnHD];
      const float w = esimd::exp(esimd::simd<float, 8>(ms - m_tot))[0];
      l_tot += w * ls;
      o0 += esimd::block_load<float, 64>(p) * w;
      o1 += esimd::block_load<float, 64>(p + 64) * w;
    }
    const float il = l_tot > 0.f ? 1.f / l_tot : 0.f;
    const float *gp = y0 + static_cast<size_t>(row) * kNatt + kQN + h * kAttnHD;
    bf16 *out = out0 + static_cast<size_t>(row) * kQN + h * kAttnHD;
    const F64 g0 = esimd::block_load<float, 64>(gp);
    const F64 g1 = esimd::block_load<float, 64>(gp + 64);
    const esimd::simd<bf16, 64> r0 = o0 * il / (esimd::exp(-g0) + 1.f);
    const esimd::simd<bf16, 64> r1 = o1 * il / (esimd::exp(-g1) + 1.f);
    r0.copy_to(out);
    r1.copy_to(out + 64);
  });
}
}  // namespace glimmer
