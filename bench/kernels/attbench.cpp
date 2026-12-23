// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Jose Herbas
// attbench [N keys] [prefill rows]: the attention kernels alone on random KV, each against its reference, per card.
// CARD=0|1 (one card), DEC (a step's kernels, one by one, and their bit checks), PFONLY (no steps), OVER (keys a piece, 32768)
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "glimmer_attn.hpp"
#include "glimmer_fa.hpp"
#include "glimmer_wd.hpp"
#include "pfbench_common.hpp"

#include <sycl/ext/intel/esimd.hpp>
int main(int argc, char **argv) {
  using glimmer::bf16;
  const int N = argc > 1 ? std::atoi(argv[1]) : 200000, M = argc > 2 ? std::atoi(argv[2]) : 768;
  const auto loader = xenithium::l0::Loader::open();
  Fabric fab(loader, std::vector<size_t>{0, 1}, false);
  const int only = std::getenv("CARD") ? std::atoi(std::getenv("CARD")) : -1;
  for (int c = 0; c < 2; ++c) {
    if (only >= 0 && c != only) continue;
    auto &q = fab.compute(static_cast<size_t>(c));
    auto al = [&](size_t b) { return fab.alloc(static_cast<size_t>(c), b); };
    const int QH = 32, HD = 128, NATT = 8704, T = (N + M) / 16 + 5;
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.f, 1.f);
    // K / V through the store's own kernel: rows of random keys, repeated
    const int KR = 1536;
    std::vector<float> hy(static_cast<size_t>(KR) * NATT);
    for (auto &x : hy) x = nd(rng);
    auto *y = static_cast<float *>(al(hy.size() * 4));
    q.memcpy(y, hy.data(), hy.size() * 4).wait();
    auto *K = static_cast<uint8_t *>(al(static_cast<size_t>(T) * 2 * 1280)), *V = static_cast<uint8_t *>(al(static_cast<size_t>(T) * 2 * 1280));
    for (int p = 0; p + KR <= T * 16; p += KR) glimmer::kv_store_q4(q, KR, y, p, K, V);
    q.wait();
    // queries near some keys, so that the weights are peaked as in the model
    std::vector<uint16_t> hq(static_cast<size_t>(M) * QH * HD);
    for (int r = 0; r < M; ++r)
      for (int h = 0; h < QH; ++h) {
        const float *kp = hy.data() + static_cast<size_t>((r * 7 + h * 31) % KR) * NATT + 8192 + (h / 16) * HD;
        float v[128], ss = 0;
        for (int d = 0; d < HD; ++d) v[d] = 0.5f * kp[d] + nd(rng), ss += v[d] * v[d];
        const float s = 3.87f / std::sqrt(ss / HD);
        for (int d = 0; d < HD; ++d) {
          const bf16 b(v[d] * s);
          std::memcpy(&hq[(static_cast<size_t>(r) * QH + h) * HD + d], &b, 2);
        }
      }
    auto *qb = static_cast<bf16 *>(al(hq.size() * 2 + 65536)), *o0 = static_cast<bf16 *>(al(hq.size() * 2)), *o1 = static_cast<bf16 *>(al(hq.size() * 2));
    q.memcpy(qb, hq.data(), hq.size() * 2).wait();
    auto *scr = static_cast<float *>(al(glimmer::attn_decode_scratch_bytes(16)));
    const float *yg = y;
    auto T1 = [&](const char *name, auto &&fn, double gflop) {
      fn(), q.wait();
      double t0 = now_ms();
      fn(), q.wait();
      const int n = std::max(3, std::min(200, static_cast<int>(200.0 / (now_ms() - t0))));
      t0 = now_ms();
      for (int i = 0; i < n; ++i) fn();
      q.wait();
      const double ms = (now_ms() - t0) / n;
      std::printf("%s %-26s N %d rows %d: %8.3f ms  %6.1f TFLOPS\n", c ? "B50" : "B60", name, N, static_cast<int>(gflop), ms, 2.0 * gflop * 32 * N * 256 / 1e9 / ms);
      std::fflush(stdout);
    };
    auto cmp = [&](int rows) {
      std::vector<uint16_t> a(static_cast<size_t>(rows) * QH * HD), b(a.size());
      q.memcpy(a.data(), o0, a.size() * 2), q.memcpy(b.data(), o1, b.size() * 2).wait();
      double e = 0, s = 0;
      for (size_t i = 0; i < a.size(); ++i) {
        bf16 x, z;
        std::memcpy(&x, &a[i], 2), std::memcpy(&z, &b[i], 2);
        const double d = static_cast<float>(x) - static_cast<float>(z);
        e += d * d, s += static_cast<double>(static_cast<float>(x)) * static_cast<float>(x);
      }
      std::printf("    relative error against the reference: %.3e\n", std::sqrt(e / s));
    };
    if (std::getenv("DEC")) {  // a window layer's step: glimmer_attn's launches one by one, then glimmer_wd's; the global layers' too
      const int cap = 4096 + 64;
      const size_t nt = cap / 16, tb = nt * 2 * 4096;
      auto *Kb = static_cast<bf16 *>(al(tb)), *Vb = static_cast<bf16 *>(al(tb));
      glimmer::WdKv kv{static_cast<bf16 *>(al(tb)), static_cast<bf16 *>(al(tb)), static_cast<uint8_t *>(al(tb / 2)), static_cast<float *>(al(nt * 2 * 64))};
      glimmer::WdKv sd{static_cast<bf16 *>(al(8192)), static_cast<bf16 *>(al(16384)), static_cast<uint8_t *>(al(4096)), static_cast<float *>(al(4096))};
      q.memset(sd.K, 0, 8192), q.memset(sd.V, 0, 16384), q.memset(sd.K8, 0, 4096), q.memset(sd.Sk, 0, 4096);
      std::vector<uint16_t> hk(nt * 2 * 2048);
      for (int z = 0; z < 2; ++z) {
        for (auto &x : hk) {
          const bf16 b(nd(rng));
          std::memcpy(&x, &b, 2);
        }
        q.memcpy(z ? Vb : Kb, hk.data(), hk.size() * 2), q.memcpy(z ? kv.V : kv.K, hk.data(), hk.size() * 2).wait();
      }
      glimmer::wd_expand(q, 0, static_cast<int>(nt), kv);
      auto *q8 = static_cast<uint8_t *>(al(2 * glimmer::kWdQ8));
      auto *sq = static_cast<float *>(al(4096)), *part = static_cast<float *>(al(static_cast<size_t>(16) * 32 * glimmer::kWdSplits * glimmer::kWdPart * 4));
      auto *codes = static_cast<int8_t *>(al(32 * 4096));
      auto *as = static_cast<float *>(al(8192)), *rs = static_cast<float *>(al(8192));
      std::vector<float> hcs(32 * 128);
      for (size_t i = 0; i < hcs.size(); ++i) hcs[i] = i % 128 < 64 ? std::cos(0.01f * static_cast<float>(i)) : std::sin(0.01f * static_cast<float>(i - 64));
      auto *cs = static_cast<float *>(al(hcs.size() * 4));
      q.memcpy(cs, hcs.data(), hcs.size() * 4).wait();
      auto *bt = static_cast<int *>(al(4096));
      auto us = [&](auto &&fn) {
        fn(), q.wait();
        double t0 = now_ms();
        for (int i = 0; i < 300; ++i) fn();
        q.wait();
        return (now_ms() - t0) / 300 * 1e3;
      };
      const int p = 2291;
      for (int R : {1, 8, 16}) {
        const double a = us([&] { glimmer::attend_decode_bf16(q, R, p, 2048, qb, Kb, Vb, scr); });
        const double b = us([&] { glimmer::attend_merge(q, R, yg, 8, scr, o0); });
        const double e = us([&] { glimmer::wd_kvq(q, R, yg, p, cs, kv, q8, sq); });
        const double f = us([&] { glimmer::wd_decode(q, R, p, 2048, 0, q8, sq, kv, part); });
        const double g = us([&] { glimmer::wd_merge(q, R, yg, glimmer::wd_splits(p + R - 1), part, codes, as, rs, o1); });
        std::printf("%s window %2d rows: bf16 decode %5.1f + merge %4.1f | int8 kvq %4.1f + decode %5.1f + merge+quant %4.1f us\n", c ? "B50" : "B60", R, a, b, e, f, g);
      }
      for (int nm : {8, 5}) {  // sixteen rows, nm of them the chain; every side row a leaf under the chain
        std::vector<int> ht(glimmer::kBranchInts, 0);
        int last = 0;
        for (int r = 0; r < 16; ++r) ht[r] = r < nm ? r : 1 + (r - nm) % nm, last = std::max(last, ht[r]);
        for (int r = nm; r < 16; ++r)
          for (int x = 0; x <= ht[r]; ++x) ht[32 + (r - nm) * 16 + x] = x < ht[r] ? x : r;
        q.memcpy(bt, ht.data(), ht.size() * 4).wait();
        glimmer::Branch br;
        br.t = bt, br.nm = nm, br.last = last;
        const double e = us([&] { glimmer::wd_kvq(q, 16, yg, p, cs, kv, q8, sq, br, sd); });
        const double f = us([&] { glimmer::wd_decode(q, 16, p, 2048, 0, q8, sq, kv, part, br, sd); });
        std::printf("%s window, branches %d + %d: int8 kvq %4.1f + decode %5.1f us\n", c ? "B50" : "B60", nm, 16 - nm, e, f);
      }
      // the same rows as a chain of sixteen, one by one, and as branches: the same bits
      for (int p2 : {2291, 2300, 2304, 2298, 40, 41, 43, 46, 7}) for (int nm : {4, 5, 6, 7}) {
        const int br_at = nm - 3;  // the chain's first rows are the text's; its other three are wrong drafts, the right ones stand on a branch
        auto *y2 = static_cast<float *>(al(static_cast<size_t>(16) * NATT * 4)), *cs2 = static_cast<float *>(al(16 * 128 * 4));
        std::vector<uint16_t> A(16 * 4096), B(16 * 4096);
        std::vector<int8_t> ca(16 * 4096), cb(16 * 4096);
        auto run = [&](int R, const float *yy, const float *cc, int pp, const glimmer::Branch &b, bf16 *out) {
          glimmer::wd_kvq(q, R, yy, pp, cc, kv, q8, sq, b, sd);
          glimmer::wd_decode(q, R, pp, 2048, 0, q8, sq, kv, part, b, sd);
          glimmer::wd_merge(q, R, yy, glimmer::wd_splits(pp + (b.t ? b.last : R - 1)), part, codes, as, rs, out).wait();
        };
        auto diff = [&](int ra, int rb, int n) {
          int bad = 0;
          for (int i = 0; i < n * 4096; ++i) bad += A[static_cast<size_t>(ra) * 4096 + i] != B[static_cast<size_t>(rb) * 4096 + i];
          return bad;
        };
        run(16, yg, cs, p2, {}, o0);
        q.memcpy(A.data(), o0, A.size() * 2).wait();
        for (int r = 0; r < 16; ++r) run(1, yg + static_cast<size_t>(r) * NATT, cs + r * 128, p2 + r, {}, o1 + r * 4096);
        q.memcpy(B.data(), o1, B.size() * 2).wait();
        const int d1 = diff(0, 0, 16);
        run(8, yg, cs, p2, {}, o1), run(8, yg + static_cast<size_t>(8) * NATT, cs + 8 * 128, p2 + 8, {}, o1 + 8 * 4096);
        q.memcpy(B.data(), o1, B.size() * 2).wait();
        const int d8 = diff(0, 0, 16);
        std::vector<int> ht(glimmer::kBranchInts, 0);
        for (int r = 0; r < 16; ++r) {
          const int dep = r < nm ? r : br_at + r - nm, src = r < br_at ? r : r < nm ? 20 + r : dep;
          ht[r] = dep;
          q.memcpy(y2 + static_cast<size_t>(r) * NATT, yg + static_cast<size_t>(src) * NATT, NATT * 4), q.memcpy(cs2 + r * 128, cs + dep * 128, 512);
        }
        for (int r = nm; r < 16; ++r)
          for (int x = 0; x <= ht[r]; ++x) ht[32 + (r - nm) * 16 + x] = x < br_at ? x : nm + x - br_at;
        q.memcpy(bt, ht.data(), ht.size() * 4).wait();
        glimmer::Branch br;
        br.t = bt, br.nm = nm, br.last = br_at + 15 - nm;
        run(16, y2, cs2, p2, br, o1);
        q.memcpy(B.data(), o1, B.size() * 2).wait();
        const int dt0 = diff(0, 0, br_at), dts = diff(br_at, nm, 16 - nm), wrong = diff(br_at, br_at, nm - br_at);
        std::vector<int> ix, ps;
        for (int r = nm; r < 16; ++r) ix.push_back(r - nm), ps.push_back(p2 + ht[r]);
        glimmer::wd_commit(q, static_cast<int>(ix.size()), ix.data(), ps.data(), kv, sd);
        const int nx = br_at + 16 - nm;
        run(1, yg + static_cast<size_t>(nx) * NATT, cs + nx * 128, p2 + nx, {}, o1);
        q.memcpy(B.data(), o1, 4096 * 2).wait();
        const int dc = diff(nx, 0, 1);
        static int cases = 0, bad = 0;
        ++cases, bad += d1 + d8 + dt0 + dts + dc;
        if (d1 + d8 + dt0 + dts + dc || (p2 == 7 && nm == 7))
          std::printf("%s parity at %d (%d + %d): one by one %d, by eights %d, branches: chain %d side rows %d (wrong chain rows %d), after the branch joined %d values that differ; %d cases, %d in all\n", c ? "B50" : "B60", p2,
                      nm, 16 - nm, d1, d8, dt0, dts, wrong, dc, cases, bad);
      }
      for (int R : {1, 16}) {
        const double a = us([&] { glimmer::fa_decode_q4(q, R, p, qb, K, V, scr); }), b = us([&] { glimmer::attend_merge(q, R, yg, glimmer::fa_splits(R, p), scr, o0); });
        const double e = us([&] { glimmer::fa_merge(q, R, yg, glimmer::fa_splits(R, p), scr, codes, as, rs, o1); });
        glimmer::attend_merge(q, R, yg, glimmer::fa_splits(R, p), scr, o0), q.wait();
        std::printf("%s global %2d rows at %d: decode %5.1f + merge %4.1f (fa_merge, quantizing: %4.1f) us\n", c ? "B50" : "B60", R, p, a, b, e);
        cmp(R);
      }
      std::fflush(stdout);
      continue;
    }
    T1("prefill, plain", [&] { glimmer::fa_prefill_q4(q, M, yg, N, qb, K, V, o0); }, M);
    {
      const int piece = (std::getenv("OVER") ? std::atoi(std::getenv("OVER")) : 32768) / 16, te = (N + M - 1) / 16 + 1;
      auto *K8 = static_cast<uint8_t *>(al((static_cast<size_t>(piece) + glimmer::kFaPast) * 2 * 2048)), *V6 = static_cast<uint8_t *>(al(static_cast<size_t>(piece) * 2 * 4096));
      auto *Sk = static_cast<float *>(al((static_cast<size_t>(piece) + glimmer::kFaPast) * 2 * 64)), *acc = static_cast<float *>(al(glimmer::fa_acc_floats(M) * 4));
      T1("  expand", [&] { for (int t0 = 0; t0 < te; t0 += piece) glimmer::fa_expand_q4(q, t0, std::min(piece, te - t0), K, V, K8, Sk, reinterpret_cast<bf16 *>(V6)); }, M);
      T1("prefill, in pieces", [&] {
        for (int t0 = 0; t0 < te; t0 += piece) {
          const int n = std::min(piece, te - t0);
          glimmer::fa_expand_q4(q, t0, n, K, V, K8, Sk, reinterpret_cast<bf16 *>(V6));
          glimmer::fa_prefill_over(q, M, yg, N, t0, t0 + n, qb, K8, Sk, reinterpret_cast<bf16 *>(V6), o1, acc, t0 == 0, t0 + n == te);
        }
      }, M);
      cmp(M);
    }
    {  // a window layer: random bf16 keys and values, 2048 keys back
      const size_t nt = static_cast<size_t>(2048 + M) / 16 + 2;
      auto *Kb = static_cast<bf16 *>(al(nt * 2 * 4096)), *Vb = static_cast<bf16 *>(al(nt * 2 * 4096));
      std::vector<uint16_t> hk(nt * 2 * 2048);
      for (int z = 0; z < 2; ++z) {
        for (auto &x : hk) {
          const bf16 b(nd(rng));
          std::memcpy(&x, &b, 2);
        }
        q.memcpy(z ? Vb : Kb, hk.data(), hk.size() * 2).wait();
      }
      auto *K8 = static_cast<uint8_t *>(al((nt + glimmer::kFaPast) * 2 * 2048));
      auto *Sk = static_cast<float *>(al((nt + glimmer::kFaPast) * 2 * 64));
      const int p = 2048 + 5;
      T1("window, bf16 scores", [&] { glimmer::attend_prefill_bf16(q, M, yg, p, 2048, qb, Kb, Vb, o0); }, M);
      T1("window, int8 scores", [&] {
        glimmer::fa_expand_bf16(q, 0, static_cast<int>(nt) - 1, Kb, K8, Sk);
        glimmer::fa_prefill_win(q, M, yg, p, 2048, 0, qb, K8, Sk, Vb, o1);
      }, M);
      cmp(M);
    }
    if (!std::getenv("PFONLY")) for (int R : {1, 4, 8, 12, 16}) {
      T1("step, bf16 scores", [&] {
        glimmer::attend_decode_q4(q, R, N, qb, K, V, scr);
        glimmer::attend_merge(q, R, yg, glimmer::kAttnSplitsGlobal, scr, o0);
      }, R);
      T1("step, int8 scores", [&] {
        glimmer::fa_decode_q4(q, R, N, qb, K, V, scr);
        glimmer::attend_merge(q, R, yg, glimmer::fa_splits(R, N), scr, o1);
      }, R);
      cmp(R);
    }
  }
  return 0;
}