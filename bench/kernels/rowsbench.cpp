// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Jose Herbas
// rowsbench: the step's GEMMs (1..32 rows) alone: xenithium's INT8 rows kernels (weights packed) against glimmer_rows' (weights in DPAS order).
// CARD, MAT="0 1 ..", ROWS="1 8 16", SHAPES="0 6 7", MS (time per measure, 40), COPIES=n (ONE=1) copies of the matrix read in turn, ASK with KBS and THS:
// ways of asking for the next weights
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "glimmer_pf.hpp"
#include "glimmer_rows.hpp"
#include "pfbench_common.hpp"
#include "xenithium/kernels/gemm/w4a16_gemm.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/kernels/gemm/mlp.hpp"
#include <sycl/ext/intel/esimd.hpp>
namespace k = xenithium::kernels;
using glimmer::bf16;

namespace esimd = sycl::ext::intel::esimd;
// ways of asking for bytes: 0 prefetch of 512 B past L1; 1 through L1; 2 loads of 512 B past L1, eight in flight; 3 2D prefetch of 2 KB; 4 prefetch of 256 B; 5 loads, 16 in flight
template <int V>
class AskK;
template <int V>
sycl::event ask(sycl::queue &q, const uint8_t *w, int runs, size_t stride, int kb, int T) {
  return q.parallel_for<AskK<V>>(sycl::range<1>(static_cast<size_t>(T)), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
    using H = esimd::cache_hint;
    constexpr int kL = V == 3 ? 2048 : V == 4 ? 256 : 512;
    const int per = kb * 1024 / kL, total = runs * per;
    auto at = [&](int l) SYCL_ESIMD_FUNCTION { const int r = l / per; return w + static_cast<size_t>(r) * stride + static_cast<size_t>(l - r * per) * kL; };
    const int i0 = static_cast<int>(id[0]);
    if constexpr (V == 0 || V == 1) {
      for (int l = i0; l < total; l += T)
        esimd::prefetch<uint64_t, 64>(reinterpret_cast<const uint64_t *>(at(l)), esimd::properties{esimd::cache_hint_L1<V ? H::cached : H::uncached>, esimd::cache_hint_L2<H::cached>});
    } else if constexpr (V == 4) {
      for (int l = i0; l < total; l += T)
        esimd::prefetch<uint64_t, 32>(reinterpret_cast<const uint64_t *>(at(l)), esimd::properties{esimd::cache_hint_L1<H::uncached>, esimd::cache_hint_L2<H::cached>});
    } else if constexpr (V == 3) {
      for (int l = i0; l < total; l += T)
        esimd::prefetch_2d<uint32_t, 16, 32>(reinterpret_cast<const uint32_t *>(at(l)), 63, 31, 63, 0, 0, esimd::properties{esimd::cache_hint_L1<H::uncached>, esimd::cache_hint_L2<H::cached>});
    } else {
      constexpr int NF = V == 2 ? 8 : 16;
      esimd::simd<uint64_t, 64> v[NF];
      esimd::simd<uint64_t, 64> acc(0);
      int l = i0;
      while (l < total) {
#pragma unroll
        for (int j = 0; j < NF; ++j)
          if (l + j * T < total) v[j] = esimd::block_load<uint64_t, 64>(reinterpret_cast<const uint64_t *>(at(l + j * T)), esimd::properties{esimd::alignment<64>, esimd::cache_hint_L1<H::uncached>, esimd::cache_hint_L2<H::cached>});
          else v[j] = 0;
#pragma unroll
        for (int j = 0; j < NF; ++j) acc ^= v[j];
        l += NF * T;
      }
      if (esimd::reduce<uint64_t>(acc, std::plus<>()) == 0x123456789abcdefull) const_cast<uint8_t *>(w)[0] = 1;
    }
  });
}

int main() {
  const auto loader = xenithium::l0::Loader::open();
  Fabric fab(loader, std::vector<size_t>{0, 1}, false);
  auto env = [](const char *n, const char *d) { const char *v = std::getenv(n); return std::string(v ? v : d); };
  auto ints = [](const std::string &s) { std::vector<int> v; std::istringstream is(s); for (int x; is >> x;) v.push_back(x); return v; };
  const int c = std::atoi(env("CARD", "0").c_str());
  const auto mat = ints(env("MAT", "0 1 2 3 4")), rows = ints(env("ROWS", "1 16")), shapes = ints(env("SHAPES", "0"));
  const double ms = std::atof(env("MS", "40").c_str());
  struct Mat { const char *name; int n, k; bool glu; };
  const Mat mats[2][5] = {{{"gate|up", 28160, 6656, true}, {"down", 6656, 14080, false}, {"qgkv", 8704, 6656, false}, {"o", 6656, 4096, false}, {"head", 134656, 6656, false}},
                          {{"gate|up", 11776, 6656, true}, {"down", 6656, 5888, false}, {"head", 67392, 6656, false}, {"", 0, 0, false}, {"", 0, 0, false}}};
  auto &q = fab.compute(static_cast<size_t>(c));
  auto al = [&](size_t b) { return fab.alloc(static_cast<size_t>(c), (b + 4095) / 4096 * 4096); };
  k::w4a8_rows_reserve(q, 19968);
  std::mt19937 rng(7);
  std::normal_distribution<float> nd(0.f, 1.f);
  const int MR = 32, KM = 19968, NM = 134656;
  std::vector<uint16_t> ha(static_cast<size_t>(MR) * KM);
  for (auto &x : ha) x = k::bf16_bits(nd(rng));
  auto *a = static_cast<bf16 *>(al(ha.size() * 2));
  q.memcpy(a, ha.data(), ha.size() * 2).wait();
  auto *silu = static_cast<float *>(al(static_cast<size_t>(k::kSiluTabSize) * 4));
  k::swiglu_table(q, silu);
  auto *cc = static_cast<float *>(al(static_cast<size_t>(MR) * NM * 4)), *cn = static_cast<float *>(al(static_cast<size_t>(MR) * NM * 4));
  for (int mi : mat) {
    const Mat &mt = mats[c][mi];
    if (!mt.n) continue;
    const int n = mt.n, kk = mt.k, G = kk / 256;
    const size_t wb = static_cast<size_t>(n) * kk / 2;
    std::vector<uint8_t> hw(wb), hw2(wb);
    uint64_t s0 = 88172645463325252ull;
    for (size_t i = 0; i + 8 <= wb; i += 8) s0 ^= s0 << 13, s0 ^= s0 >> 7, s0 ^= s0 << 17, std::memcpy(hw.data() + i, &s0, 8);
    glimmer::pf_pack(hw.data(), hw2.data(), wb);
    auto h16 = [](float f) { _Float16 x = static_cast<_Float16>(f); uint16_t b; std::memcpy(&b, &x, 2); return b; };
    std::vector<uint16_t> hs(static_cast<size_t>(G) * n), ho(hs.size()), hs128(hs.size() * 2);
    std::uniform_real_distribution<float> ud(0.f, 1.f);
    for (size_t i = 0; i < hs.size(); ++i) hs[i] = h16(0.002f + 0.004f * ud(rng)), ho[i] = h16(-8.f + 1.5f * (ud(rng) - 0.5f));
    for (int g = 0; g < 2 * G; ++g) std::memcpy(hs128.data() + static_cast<size_t>(g) * n, hs.data() + static_cast<size_t>(g / 2) * n, static_cast<size_t>(n) * 2);
    auto up = [&](const void *p, size_t b) { void *d = al(b); q.memcpy(d, p, b).wait(); return d; };
    auto *w = static_cast<uint8_t *>(up(hw.data(), wb)), *w2 = static_cast<uint8_t *>(up(hw2.data(), wb));
    auto *s = static_cast<sycl::half *>(up(hs.data(), hs.size() * 2)), *s128 = static_cast<sycl::half *>(up(hs128.data(), hs128.size() * 2));
    auto *o = static_cast<uint16_t *>(up(ho.data(), ho.size() * 2));
    auto T = [&](auto &&fn) {
      fn(), q.wait();
      double t0 = now_ms();
      fn(), q.wait();
      const int N = std::clamp(static_cast<int>(ms / std::max(0.02, now_ms() - t0)), 5, 2000);
      t0 = now_ms();
      for (int i = 0; i < N; ++i) fn();
      q.wait();
      return (now_ms() - t0) / N * 1e3;
    };
    const double gb = static_cast<double>(wb) * (1 + 4.0 / 128) / 1e3;
    // COPIES=n: the matrix n times in allocations of its own (ONE=1: in one), read in turn, as a step reads its layers
    const int cps = std::atoi(env("COPIES", "1").c_str());
    std::vector<const uint8_t *> wv{w2};
    auto *big = cps > 1 && std::getenv("ONE") ? static_cast<uint8_t *>(al(wb * static_cast<size_t>(cps - 1))) : nullptr;
    for (int i = 1; i < cps; ++i) {
      auto *x = big ? big + wb * static_cast<size_t>(i - 1) : static_cast<uint8_t *>(al(wb));
      q.memcpy(x, w2, wb).wait();
      wv.push_back(x);
    }
    size_t turn = 0;
    if (std::getenv("ASK")) {  // bytes a microsecond by each way, threads and amount, always cold ones; then the GEMM behind them
      const int nt = n / 16, runs = kk / 128;
      int8_t *qc = nullptr;
      float *as = nullptr, *rs = nullptr;
      k::w4a8_rows_quant_frac(q, 16, a, kk, &qc, &as, &rs);
      auto go = [&](int v, const uint8_t *x, int kb, int T) {
        const size_t st = static_cast<size_t>(nt) * 1024;
        v == 0 ? ask<0>(q, x, runs, st, kb, T) : v == 1 ? ask<1>(q, x, runs, st, kb, T) : v == 2 ? ask<2>(q, x, runs, st, kb, T) : v == 3 ? ask<3>(q, x, runs, st, kb, T) : v == 4 ? ask<4>(q, x, runs, st, kb, T) : ask<5>(q, x, runs, st, kb, T);
      };
      auto mmh = [&](const uint8_t *x, int hot) {
        if (mt.glu) glimmer::rows_glu(q, 16, reinterpret_cast<const uint8_t *>(qc), as, rs, x, s, o, silu, reinterpret_cast<bf16 *>(cn), n / 2, kk, 0, hot);
        else glimmer::rows_mm(q, 16, reinterpret_cast<const uint8_t *>(qc), as, rs, x, s, o, cn, n, kk, 0, hot);
      };
      const double alone = T([&] { mmh(wv[turn++ % wv.size()], 0); });
      std::printf("%s %-8s alone %.1f us\n", c ? "B50" : "B60", mt.name, alone);
      for (int kb : ints(env("KBS", "48 96"))) {
        for (int th : ints(env("THS", "256 640 1280"))) {
          std::printf("  %5.1f MB, %4d threads:", static_cast<double>(kb) * runs / 1024, th);
          for (int v = 0; v < 6; ++v) {
            const double t1 = T([&] { go(v, wv[turn++ % wv.size()], kb, th); });
            const double t2 = mt.glu ? 0 : T([&] { const uint8_t *x = wv[turn++ % wv.size()]; go(v, x, kb, th), mmh(x, kb); });
            std::printf(" | %d: %5.1f us (%3.0f), the GEMM behind it %5.1f", v, t1, static_cast<double>(kb) * 1024 * runs / 1e3 / t1, t2 - t1);
          }
          std::printf("\n");
          std::fflush(stdout);
        }
      }
      continue;
    }
    std::printf("%s %-8s n=%d k=%d (%.1f MB)\n", c ? "B50" : "B60", mt.name, n, kk, gb / 1e3);
    for (int R : rows) {
      int8_t *qc = nullptr;
      float *as = nullptr, *rs = nullptr;
      auto old = [&] {
        if (mt.glu) k::w4a8_gemm_rows_swiglu_frac(q, R, a, w, s128, o, silu, reinterpret_cast<bf16 *>(cc), n / 2, kk, 8);
        else k::w4a8_gemm_rows_frac(q, R, a, w, s128, o, cc, n, kk, 8);
      };
      const double tq = T([&] { k::w4a8_rows_quant_frac(q, R, a, kk, &qc, &as, &rs); }), told = T(old);
      std::printf("  rows %2d: quantize %4.1f | packed %7.1f us (%3.0f GB/s)", R, tq, told, gb / told);
      const size_t cb = mt.glu ? static_cast<size_t>(R) * (n / 2) * 2 : static_cast<size_t>(R) * n * 4;
      std::vector<uint8_t> r0(cb), r1(cb);
      q.memcpy(r0.data(), cc, cb).wait();
      for (int sh : shapes) {
        auto nw = [&] {
          k::w4a8_rows_quant_frac(q, R, a, kk, &qc, &as, &rs);
          const uint8_t *wx = wv[turn++ % wv.size()];
          if (mt.glu) glimmer::rows_glu(q, R, reinterpret_cast<const uint8_t *>(qc), as, rs, wx, s, o, silu, reinterpret_cast<bf16 *>(cn), n / 2, kk, sh);
          else glimmer::rows_mm(q, R, reinterpret_cast<const uint8_t *>(qc), as, rs, wx, s, o, cn, n, kk, sh);
        };
        q.memset(cn, 0, cb).wait();
        const double t = T(nw);
        turn = 0, nw(), q.wait();
        q.memcpy(r1.data(), cn, cb).wait();
        double e = 0, d = 0;
        for (size_t i = 0; i < cb / (mt.glu ? 2 : 4); ++i) {
          double x, y;
          if (mt.glu) x = k::bf16_value(reinterpret_cast<uint16_t *>(r0.data())[i]), y = k::bf16_value(reinterpret_cast<uint16_t *>(r1.data())[i]);
          else x = reinterpret_cast<float *>(r0.data())[i], y = reinterpret_cast<float *>(r1.data())[i];
          e += (x - y) * (x - y), d += x * x;
        }
        std::printf(" | %d: %7.1f (%3.0f)%s", sh, t, gb / t, e == 0 ? "" : (" err " + std::to_string(std::sqrt(e / d))).c_str());
      }
      std::printf("\n");
      std::fflush(stdout);
    }
  }
  return 0;
}