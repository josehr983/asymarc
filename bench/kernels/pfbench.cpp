// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Jose Herbas
// pfbench [peak | all | new | all2] [rows, 768] [shapes, 1]: the prefill GEMMs alone on random weights, per card. peak: the XMX ceiling; all: that
// and the path of packed weights piece by piece (xenithium's many-row GEMM, then asymarc-engine's rowsum, bias_add and swiglu); new: glimmer_pf's kernels,
// checked against sums made on the host; all2: both.
// CARD=0|1, MAT=n (one matrix), SHAPES="0 10 ..", SG=1|2 (scales per 256 or 128 k), OUT (with 16 outlier channels)
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

#include "xenithium/kernels/gemm/w4a16_gemm.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/rt/l0.hpp"
#include "glimmer_pf.hpp"

namespace k = xenithium::kernels;
namespace esimd = sycl::ext::intel::esimd;
using bf16 = sycl::ext::oneapi::bfloat16;
using F64 = esimd::simd<float, 64>;
static double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static sycl::event rowsum(sycl::queue &q, int m, const bf16 *a, int kk, float *asum) {
  const int G = kk / 256;
  return q.parallel_for<class BRowSum>(sycl::range<1>(static_cast<size_t>(m) * G), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
    const size_t i = id[0], r = i / G, g = i % G;
    F64 acc(0.f);
    for (int j = 0; j < 256; j += 64) acc += F64(esimd::block_load<bf16, 64>(a + r * kk + g * 256 + j));
    esimd::block_store<float, 16>(asum + i * 16, esimd::simd<float, 16>(esimd::reduce<float>(acc, std::plus<>())));
  });
}
static sycl::event bias_add(sycl::queue &q, int m, float *c, int n, const float *asum, int G, const sycl::half *sc, const uint16_t *off) {
  const int nb = n / 64;
  return q.parallel_for<class BBias>(sycl::range<1>(static_cast<size_t>(m) * nb), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
    const size_t i = id[0], r = i / nb, cb = i % nb;
    float *cp = c + r * n + cb * 64;
    F64 acc = esimd::block_load<float, 64>(cp);
    for (int g = 0; g < G; ++g) {
      const float s = esimd::block_load<float, 16>(asum + (r * G + g) * 16)[0];
      const size_t at = static_cast<size_t>(g) * n + cb * 64;
      const F64 sv = esimd::block_load<sycl::half, 64>(sc + at), ov = esimd::block_load<sycl::half, 64>(reinterpret_cast<const sycl::half *>(off) + at);
      acc += ((8.f + ov) * sv) * s;
    }
    acc.copy_to(cp);
  });
}
static sycl::event swiglu(sycl::queue &q, int m, const float *gu, int ic, bf16 *h) {
  const int nb = ic / 64;
  return q.parallel_for<class BGlu>(sycl::range<1>(static_cast<size_t>(m) * nb), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
    const size_t i = id[0], r = i / nb, cb = i % nb;
    const float *gp = gu + r * 2 * ic + cb * 64;
    const esimd::simd<bf16, 64> g0 = esimd::block_load<float, 64>(gp), u0 = esimd::block_load<float, 64>(gp + ic);
    const F64 g = g0, uv = u0;
    const esimd::simd<bf16, 64> o = g / (esimd::exp(-g) + 1.f) * uv;
    o.copy_to(h + r * ic + cb * 64);
  });
}

int main(int argc, char **argv) {
  const std::string what = argc > 1 ? argv[1] : "all";
  const int M = argc > 2 ? std::atoi(argv[2]) : 768;
  const auto loader = xenithium::l0::Loader::open();
  xenithium::Fabric fab(loader, {0, 1}, false);
  const int only = std::getenv("CARD") ? std::atoi(std::getenv("CARD")) : -1;
  for (int c = 0; c < 2; ++c) {
    if (only >= 0 && c != only) continue;
    auto &q = fab.compute(static_cast<size_t>(c));
    const char *nm = c ? "B50" : "B60";
    const int eus = static_cast<int>(q.get_device().get_info<sycl::info::device::max_compute_units>());
    if (c == 0 || what != "peak") std::printf("%s: %s, %d EU, %u MHz\n", nm, q.get_device().get_info<sycl::info::device::name>().c_str(), eus,
                q.get_device().get_info<sycl::info::device::max_clock_frequency>());
    auto *sink = static_cast<int *>(fab.alloc(static_cast<size_t>(c), 4096));
    if (what == "peak" || what == "all") {
      for (int kind = 0; kind < 3; ++kind) {
        for (double target : {20.0, 1500.0}) {  // ms per launch: a burst and a sustained load (in launches under the TDR)
          const int threads = eus * 4;
          int iters = 4000;
          glimmer::xmx_peak(q, threads, iters, kind, sink).wait();
          double t0 = now_ms();
          glimmer::xmx_peak(q, threads, iters, kind, sink).wait();
          const double one = now_ms() - t0;
          iters = std::max(1000, static_cast<int>(iters * 20.0 / one));
          const int reps = std::max(1, static_cast<int>(target / 20.0));
          t0 = now_ms();
          for (int i = 0; i < reps; ++i) glimmer::xmx_peak(q, threads, iters, kind, sink);
          q.wait();
          const double dt = now_ms() - t0;
          std::printf("%s peak %-7s %5.0f ms: %6.1f TOPS\n", nm, kind == 0 ? "s8xs4" : kind == 1 ? "s8xs8" : "bf16", dt,
                      static_cast<double>(threads) * iters * reps * 8 * (kind == 2 ? 4096.0 : 8192.0) / dt / 1e9);
        }
      }
      std::fflush(stdout);
    }
    if (what == "peak") continue;
    // the matrices of a layer: (name, n, k, glu)
    struct Mat {
      const char *name;
      int n, k;
      bool glu;
    };
    const Mat mats[] = {{"gate|up 14080", 28160, 6656, true}, {"down 14080", 6656, 14080 / 256 * 256, false}, {"q|gate|k|v", 8704, 6656, false}, {"o", 6656, 4096, false}, {"n6656 k6656", 6656, 6656, false}, {"n26624 k14080", 26624, 14080, false}, {"gate|up, no glu", 28160, 6656, false}, {"n6656 k14080 glu", 6656, 14080, true}};
    const int kmax = 19968, nmax = 39936;
    k::w4a16_pf_a8_reserve(q, 1536, kmax);
    k::w4a16_pf_set_a8(true);
    std::mt19937 rng(7);
    auto *a = static_cast<bf16 *>(fab.alloc(static_cast<size_t>(c), static_cast<size_t>(M) * kmax * 2));
    {
      std::vector<uint16_t> ha(static_cast<size_t>(M) * kmax);
      std::normal_distribution<float> nd(0.f, 1.f);
      std::vector<float> pool(1 << 16);
      for (auto &x : pool) x = nd(rng);
      for (size_t i = 0; i < ha.size(); ++i) ha[i] = k::bf16_bits(pool[(i * 2654435761u >> 7) & 0xFFFF]);
      q.memcpy(a, ha.data(), ha.size() * 2).wait();
    }
    auto *cc = static_cast<float *>(fab.alloc(static_cast<size_t>(c), static_cast<size_t>(M) * nmax * 4));
    auto *cn = static_cast<float *>(fab.alloc(static_cast<size_t>(c), static_cast<size_t>(M) * nmax * 4));
    auto *h = static_cast<bf16 *>(fab.alloc(static_cast<size_t>(c), static_cast<size_t>(M) * nmax));
    auto *hn = static_cast<bf16 *>(fab.alloc(static_cast<size_t>(c), static_cast<size_t>(M) * nmax));
    auto *as = static_cast<float *>(fab.alloc(static_cast<size_t>(c), static_cast<size_t>(M) * (kmax / 256) * 64));
    auto *codes = static_cast<int8_t *>(fab.alloc(static_cast<size_t>(c), static_cast<size_t>(M + 32) * kmax));
    auto *scl = static_cast<float *>(fab.alloc(static_cast<size_t>(c), static_cast<size_t>(M + 32) * (kmax / 128) * 4));
    auto *sums = static_cast<float *>(fab.alloc(static_cast<size_t>(c), static_cast<size_t>(M + 32) * (kmax / 128) * 4));
    for (const Mat &mt : mats) {
      if (std::getenv("MAT") && std::atoi(std::getenv("MAT")) != &mt - mats) continue;
      const int n = mt.n, kk = mt.k, G = kk / 256;
      const size_t wb = static_cast<size_t>(n) * kk / 2;
      std::vector<uint8_t> hw(wb);
      {
        uint64_t s0 = 88172645463325252ull;
        for (size_t i = 0; i + 8 <= wb; i += 8) s0 ^= s0 << 13, s0 ^= s0 >> 7, s0 ^= s0 << 17, std::memcpy(hw.data() + i, &s0, 8);
      }
      auto h16 = [](float f) { _Float16 x = static_cast<_Float16>(f); uint16_t b; std::memcpy(&b, &x, 2); return b; };
      std::vector<uint16_t> hs(static_cast<size_t>(G) * n), ho(hs.size()), hs128(hs.size() * 2);
      std::uniform_real_distribution<float> ud(0.f, 1.f);
      for (size_t i = 0; i < hs.size(); ++i) hs[i] = h16(0.002f + 0.004f * ud(rng)), ho[i] = h16(-8.f + 1.5f * (ud(rng) - 0.5f));
      for (int g = 0; g < 2 * G; ++g) std::memcpy(hs128.data() + static_cast<size_t>(g) * n, hs.data() + static_cast<size_t>(g / 2) * n, static_cast<size_t>(n) * 2);
      auto *w = static_cast<uint8_t *>(fab.alloc(static_cast<size_t>(c), wb));
      auto *s = static_cast<sycl::half *>(fab.alloc(static_cast<size_t>(c), hs.size() * 2));
      auto *s128 = static_cast<sycl::half *>(fab.alloc(static_cast<size_t>(c), hs128.size() * 2));
      auto *o = static_cast<uint16_t *>(fab.alloc(static_cast<size_t>(c), ho.size() * 2));
      q.memcpy(w, hw.data(), wb), q.memcpy(s, hs.data(), hs.size() * 2), q.memcpy(s128, hs128.data(), hs128.size() * 2), q.memcpy(o, ho.data(), ho.size() * 2).wait();
      const double gop = 2.0 * M * n * static_cast<double>(kk) / 1e9;
      auto T = [&](const std::string &name, auto &&fn, double ops = 0) {
        fn(), q.wait();
        double t0 = now_ms();
        fn(), q.wait();
        const int N = std::clamp(static_cast<int>(250.0 / std::max(0.05, now_ms() - t0)), 3, 400);
        t0 = now_ms();
        for (int i = 0; i < N; ++i) fn();
        q.wait();
        const double ms = (now_ms() - t0) / N;
        std::printf("  %-34s %8.3f ms", name.c_str(), ms);
        if (ops > 0) std::printf("  %6.1f TOPS", ops / ms);
        std::printf("\n");
        std::fflush(stdout);
        return ms;
      };
      std::printf("%s %s n=%d k=%d m=%d (%.1f GOP)\n", nm, mt.name, n, kk, M, gop);
      const bool newk = what == "new" || what == "all2";
      if (what != "new") {
        T("packed: int8 gemm (quantizing)", [&] { k::w4a16_gemm_pf(q, M, a, kk, w, s128, cc, n, n, kk, -1); }, gop);
        T("packed: rowsum", [&] { rowsum(q, M, a, kk, as); });
        T("packed: bias_add", [&] { bias_add(q, M, cc, n, as, G, s, o); });
        if (mt.glu) T("packed: swiglu", [&] { swiglu(q, M, cc, n / 2, h); });
        T("packed: all of it", [&] {
          rowsum(q, M, a, kk, as);
          k::w4a16_gemm_pf(q, M, a, kk, w, s128, cc, n, n, kk, -1);
          bias_add(q, M, cc, n, as, G, s, o);
          if (mt.glu) swiglu(q, M, cc, n / 2, h);
        }, gop);
        T("pf_quant", [&] { glimmer::pf_quant(q, M, kk, a, codes, scl, sums); });
        for (int sh : {0, 2, 3, 5}) {
          k::w4a16_pf_set_a8_shape(sh);
          T("packed: a8 shape " + std::to_string(sh), [&] { k::w4a16_gemm_pf(q, M, a, kk, w, s128, cc, n, n, kk, -1); }, gop);
        }
        k::w4a16_pf_set_a8_shape(-1);
        k::w4a16_pf_set_a8_body(1);
        T("packed: body without SLM", [&] { k::w4a16_gemm_pf(q, M, a, kk, w, s128, cc, n, n, kk, -1); }, gop);
        k::w4a16_pf_set_a8_body(0);
      }
      if (newk) {
        auto nbias = [&](bf16 *hh) {
          rowsum(q, M, a, kk, as);
          k::w4a16_gemm_pf(q, M, a, kk, w, s128, cc, n, n, kk, -1);
          bias_add(q, M, cc, n, as, G, s, o);
          if (mt.glu) swiglu(q, M, cc, n / 2, hh);
        };
        nbias(h);
        q.wait();
        // exact reference of a few rows on the host, from the codes
        const int sg = std::getenv("SG") ? std::atoi(std::getenv("SG")) : 1;
        // outlier channels: 16 of them, their weights as the kernel reads them
        const bool outl = std::getenv("OUT") != nullptr;
        std::vector<int> hch(16);
        std::vector<uint16_t> hm(static_cast<size_t>(kk), 0xFFFF), how(static_cast<size_t>(n) * 16);
        for (int j = 0; j < 16; ++j) hch[static_cast<size_t>(j)] = (j * 1301 + 77) % kk, hm[static_cast<size_t>(hch[static_cast<size_t>(j)])] = 0;
        auto wat = [&](int col, int ch) {
          _Float16 so, ss;
          std::memcpy(&so, &ho[static_cast<size_t>(ch / 256) * n + col], 2), std::memcpy(&ss, &hs[static_cast<size_t>(ch / 256) * n + col], 2);
          const uint8_t *bl = hw.data() + (static_cast<size_t>(ch / 128) * (n / 16) + col / 16) * 1024;
          const int kg = ch % 128;
          return (static_cast<double>((bl[(kg / 2) * 16 + col % 16] >> (4 * (kg & 1))) & 15) + static_cast<double>(so)) * static_cast<double>(ss);
        };
        for (int col = 0; col < n; ++col)
          for (int j = 0; j < 16; ++j) how[static_cast<size_t>(col / 16) * 256 + (j / 2) * 32 + (col % 16) * 2 + j % 2] = k::bf16_bits(static_cast<float>(wat(col, hch[static_cast<size_t>(j)])));
        auto *dch = static_cast<int *>(fab.alloc(static_cast<size_t>(c), 4096));
        auto *dm = static_cast<uint16_t *>(fab.alloc(static_cast<size_t>(c), hm.size() * 2));
        auto *dow = static_cast<bf16 *>(fab.alloc(static_cast<size_t>(c), how.size() * 2));
        auto *dao = static_cast<bf16 *>(fab.alloc(static_cast<size_t>(c), static_cast<size_t>(M + 32) * 32));
        q.memcpy(dch, hch.data(), 64), q.memcpy(dm, hm.data(), hm.size() * 2), q.memcpy(dow, how.data(), how.size() * 2).wait();
        auto quant = [&] {
          glimmer::pf_quant(q, M, kk, a, codes, scl, sums, sg, outl ? dm : nullptr);
          if (outl) glimmer::pf_outliers(q, M, kk, a, dch, dao);
        };
        std::vector<uint16_t> ha2(static_cast<size_t>(M) * kk);
        q.memcpy(ha2.data(), a, ha2.size() * 2).wait();
        quant();
        q.wait();
        std::vector<int8_t> hc(glimmer::pf_codes_bytes(M, kk));
        std::vector<float> hscl(static_cast<size_t>(glimmer::pf_lds(M)) * (kk / 128));
        q.memcpy(hc.data(), codes, hc.size()), q.memcpy(hscl.data(), scl, hscl.size() * 4).wait();
        auto f16v = [](uint16_t b) { _Float16 x; std::memcpy(&x, &b, 2); return static_cast<double>(x); };
        const int shapes = argc > 3 ? std::atoi(argv[3]) : 1;
        std::vector<int> shl;  // SHAPES="0 101 ...": these; else the first "shapes"
        if (const char *e = std::getenv("SHAPES")) {
          for (const char *p = e; *p;) {
            char *x;
            shl.push_back(static_cast<int>(std::strtol(p, &x, 10)));
            for (p = x; *p == ' '; ++p) {}
          }
        } else {
          for (int sh = 0; sh < shapes; ++sh) shl.push_back(sh);
        }
        // shapes 10 ..: pf_gemm_direct, on weights reordered as DPAS operands
        std::vector<uint8_t> hwv(wb);
        glimmer::pf_pack(hw.data(), hwv.data(), wb);
        auto *wv = static_cast<uint8_t *>(fab.alloc(static_cast<size_t>(c), wb));
        auto *dsb = static_cast<bf16 *>(fab.alloc(static_cast<size_t>(c), glimmer::pf_sb_bytes(M, kk) + 4096));
        auto *dso = static_cast<bf16 *>(fab.alloc(static_cast<size_t>(c), glimmer::pf_so_elems(n, kk) * 2));
        glimmer::pf_so(q, n, kk, s, o, dso);
        q.memcpy(wv, hwv.data(), wb), q.memset(dsb, 0, glimmer::pf_sb_bytes(M, kk)).wait();
        auto gemm = [&](int sh, float *cp, bf16 *hp) {
          return sh >= 10 && sh < 100 ? glimmer::pf_gemm_direct(q, M, n, kk, codes, scl, dsb, wv, s, dso, cp, hp, sg, outl ? dow : nullptr, dao, sh - 10)
                                      : glimmer::pf_gemm(q, M, n, kk, codes, scl, sums, w, s, o, cp, hp, sg, outl ? dow : nullptr, dao, sh);
        };
        for (int sh : shl) {
          if (sh == shl[0]) T("quantize alone", [&] { glimmer::pf_quant(q, M, kk, a, codes, scl, nullptr, sg, outl ? dm : nullptr, dsb); });
          glimmer::pf_quant(q, M, kk, a, codes, scl, sums, sg, outl ? dm : nullptr, dsb).wait();
          gemm(sh, cn, sh > 100 ? hn : nullptr).wait();
          double emax = 0, eold = 0, rms = 0;
          int cnt = 0;
          for (int r : {0, 5, 31, 32, M / 2 + 3, M - 1}) {
            std::vector<float> rn(static_cast<size_t>(n)), ro(static_cast<size_t>(n));
            q.memcpy(rn.data(), cn + static_cast<size_t>(r) * n, static_cast<size_t>(n) * 4), q.memcpy(ro.data(), cc + static_cast<size_t>(r) * n, static_cast<size_t>(n) * 4).wait();
            for (int col : {0, 15, 16, 777, n / 2, n - 1}) {
              const int t = col / 16, ln = col % 16, nt = n / 16;
              double acc = 0;
              for (int g = 0; g < kk / 128; ++g) {
                int64_t gs = 0, as2 = 0;
                const uint8_t *bl = hw.data() + (static_cast<size_t>(g) * nt + t) * 1024;
                for (int kg = 0; kg < 128; ++kg) {
                  const int qv = (bl[(kg / 2) * 16 + ln] >> (4 * (kg & 1))) & 15, av = hc[glimmer::pf_code_at(M, r, g * 128 + kg)];
                  gs += qv * av, as2 += av;
                }
                const size_t at = static_cast<size_t>(g / 2) * n + col;
                acc += (static_cast<double>(gs) + f16v(ho[at]) * static_cast<double>(as2)) * f16v(hs[at]) * hscl[static_cast<size_t>(sg == 2 ? g : g / 2) * glimmer::pf_lds(M) + r];
              }
              if (outl)
                for (int j = 0; j < 16; ++j) acc += wat(col, hch[static_cast<size_t>(j)]) * k::bf16_value(ha2[static_cast<size_t>(r) * kk + hch[static_cast<size_t>(j)]]);
              emax = std::max(emax, std::fabs(acc - rn[static_cast<size_t>(col)])), eold = std::max(eold, std::fabs(acc - ro[static_cast<size_t>(col)]));
              rms += acc * acc, ++cnt;
            }
          }
          std::printf("  shape %d: greatest error %.2e (the packed path %.2e), rms %.2f\n", sh, emax, eold, std::sqrt(rms / cnt));
          T("quantize + gemm, shape " + std::to_string(sh), [&] {
            if (sh >= 10 && sh < 100) {
              glimmer::pf_quant(q, M, kk, a, codes, scl, nullptr, sg, outl ? dm : nullptr, dsb);
              if (outl) glimmer::pf_outliers(q, M, kk, a, dch, dao);
            } else {
              quant();
            }
            gemm(sh, cn, mt.glu ? hn : nullptr);
          }, gop);
          if (mt.glu && sh < 100) {
            std::vector<uint16_t> x(static_cast<size_t>(M) * n / 2), y(x.size());
            q.memcpy(x.data(), h, x.size() * 2), q.memcpy(y.data(), hn, y.size() * 2).wait();
            double d = 0, d2 = 0;
            for (size_t i = 0; i < x.size(); ++i) {
              const double e = k::bf16_value(x[i]) - k::bf16_value(y[i]);
              d += e * e, d2 += static_cast<double>(k::bf16_value(x[i])) * k::bf16_value(x[i]);
            }
            std::printf("  swiglu against the packed path: relative error %.2e\n", std::sqrt(d / d2));
          }
        }
      }
    }
  }
  return 0;
}