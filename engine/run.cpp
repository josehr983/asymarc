// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Jose Herbas
// Muse Glimmer 1.5 · the text model on two unequal Arc cards (or on one), greedy, from the official INT4 checkpoint.
//   prefill (--wave)  both cards hold the whole model and take turns with blocks of the prompt; a block's K / V crosses, layer by layer, through pinned
//                     host memory, and the blocks are sized so that the two cards end together
//   steps (--i60 N)   the B60 runs everything but the MLPs' columns past N, which the B50 takes; past ~44K tokens the B50 also takes a part of the
//                     global layers' attention
//   drafts            a DFlash 2 drafter (a tree of up to 15 nodes a step) or a passage copied from the context, verified in the same step: the text is
//                     the model's own greedy one
// Numerics: fp32 residual stream; every Linear takes INT8 activations on the checkpoint's int4 weights (fractional_q4, groups of 256), the recipe the
// model was trained for; bf16 activations remain for --a8 0 and --a8dec 0.
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <future>
#include <vector>

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

#include "xenithium/kernels/drafter/dflash.hpp"
#include "xenithium/kernels/gemm/dense.hpp"
#include "xenithium/kernels/gemm/mlp.hpp"
#include "xenithium/kernels/residual/rmsnorm.hpp"
#include "xenithium/kernels/gemm/w4a16_gemm.hpp"
#include "xenithium/kernels/pack.hpp"
#include "xenithium/model/checkpoint.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/rt/l0.hpp"
#include "glimmer_fa.hpp"
#include "glimmer_attn.hpp"
#include "glimmer_pf.hpp"
#include "glimmer_rows.hpp"
#include "glimmer_wd.hpp"
#include "glimmer_df.hpp"
#include "glimmer_da.hpp"
#include "glimmer_nx.hpp"

namespace {

static volatile sig_atomic_t g_cancel = 0;
static void on_sigusr1(int) { g_cancel = 1; }

namespace k = xenithium::kernels;
namespace esimd = sycl::ext::intel::esimd;
using bf16 = sycl::ext::oneapi::bfloat16;
using xenithium::Fabric;
using F64 = esimd::simd<float, 64>;

constexpr int kRowsMax = 32, kGroup = 256, kPf = 1536;  // kPf: the most rows of a prefill block (the many-row GEMMs)
constexpr int H = 6656, I = 19968, L = 52, QH = 32, KVH = 2, HD = 128, V = 202048, WIN = 2048;
constexpr int QN = QH * HD;  // 4096
constexpr int NATT = 2 * QN + 2 * KVH * HD;  // q | gate | k | v = 8704
constexpr float kEps = 1e-5f, kPostEps = 1e-8f, kQScale = 3.87f;

// ---------------------------------------------------------------- checkpoint
struct Maps {
  std::vector<const uint8_t *> base;
  explicit Maps(const xenithium::model::Checkpoint &ck) {
    for (const auto &s : ck.shards()) {
      const int fd = ::open(s.path.c_str(), O_RDONLY);
      if (fd < 0) throw std::runtime_error("open " + s.path);
      void *p = ::mmap(nullptr, s.file_bytes, PROT_READ, MAP_PRIVATE, fd, 0);
      ::close(fd);
      if (p == MAP_FAILED) throw std::runtime_error("mmap " + s.path);
      base.push_back(static_cast<const uint8_t *>(p));
    }
  }
};
struct Lin {
  int n = 0, kdim = 0;
  const uint8_t *packed = nullptr;
  const uint16_t *sc = nullptr, *of = nullptr;
};
const uint8_t *tensor(const xenithium::model::Checkpoint &ck, const Maps &m, const std::string &name) {
  const auto &t = ck.at(name);
  return m.base[t.shard] + t.offset;
}
Lin lin(const xenithium::model::Checkpoint &ck, const Maps &m, const std::string &mod) {
  Lin l;
  const auto &t = ck.at(mod + ".weight_packed");
  l.n = static_cast<int>(t.dim(0));
  l.kdim = static_cast<int>(t.dim(1)) * 2;
  l.packed = tensor(ck, m, mod + ".weight_packed");
  l.sc = reinterpret_cast<const uint16_t *>(tensor(ck, m, mod + ".weight_scale"));
  l.of = reinterpret_cast<const uint16_t *>(tensor(ck, m, mod + ".weight_offset"));
  if (ck.at(mod + ".weight_scale").dim(1) != l.kdim / kGroup) throw std::runtime_error(mod + ": group is not 256");
  return l;
}
float f16(uint16_t bits) {
  _Float16 h;
  std::memcpy(&h, &bits, 2);
  return static_cast<float>(h);
}

// A W4 matrix on a card: rows = the parts' rows in order, columns [k0, k1) of each.
struct DevMat {
  uint8_t *w = nullptr;
  sycl::half *s = nullptr;
  uint16_t *o = nullptr;
  sycl::half *s128 = nullptr;  // the scales per 128-k group [k/128][n]: the many-row GEMM's (codes q - 8)
  int n = 0, kk = 0;
  int *och = nullptr;         // the outlier channels of the input (glimmer_pf.hpp): [16], their mask [kk] and their weights
  uint16_t *omask = nullptr;
  bf16 *ow = nullptr;
  bf16 *so = nullptr;  // (8 + offset) x scale as DPAS operands (glimmer_pf.hpp)
  bool dpo = false;    // w holds the blocks in DPAS order: the INT8 kernels of glimmer_pf / glimmer_rows only (no s128)
  int nout = 1;        // sets of 16 outlier channels
};
struct Part {
  const Lin *l;
  int r0, r1;
};
bool g_dpo = false;  // build: matrices in DPAS order
DevMat build(Fabric &fab, int card, const std::vector<Part> &parts, int k0, int k1, const int *och = nullptr) {
  DevMat d;
  d.dpo = g_dpo;
  for (const Part &p : parts) d.n += p.r1 - p.r0;
  d.kk = k1 - k0;
  if (d.n % 16 || d.kk % kGroup || k0 % kGroup) throw std::runtime_error("build: shape");
  const int n = d.n, K = d.kk, G = K / kGroup;
  const size_t rb = static_cast<size_t>(K) / 2;
  std::vector<uint8_t> words(static_cast<size_t>(n) * rb), blocks(static_cast<size_t>(n) * rb);
  std::vector<uint16_t> sc(static_cast<size_t>(G) * n), of(static_cast<size_t>(G) * n);
  int row = 0;
  for (const Part &p : parts) {
    const size_t rb_all = static_cast<size_t>(p.l->kdim) / 2;
    const int G_all = p.l->kdim / kGroup, g0 = k0 / kGroup;
    for (int r = p.r0; r < p.r1; ++r, ++row) {
      std::memcpy(words.data() + static_cast<size_t>(row) * rb, p.l->packed + static_cast<size_t>(r) * rb_all + k0 / 2, rb);
      for (int g = 0; g < G; ++g) {
        sc[static_cast<size_t>(g) * n + row] = p.l->sc[static_cast<size_t>(r) * G_all + g0 + g];
        of[static_cast<size_t>(g) * n + row] = p.l->of[static_cast<size_t>(r) * G_all + g0 + g];
      }
    }
  }
  {
    const int T = 8;
    std::vector<std::thread> th;
    for (int t = 0; t < T; ++t) {
      const int a = n / 16 * t / T * 16, b = n / 16 * (t + 1) / T * 16;
      th.emplace_back([&, a, b] { k::pack_w4_ct_rows(reinterpret_cast<const uint32_t *>(words.data()), n, K, a, b, blocks.data()); });
    }
    for (auto &t : th) t.join();
    if (d.dpo) {
      std::vector<uint8_t> dp(blocks.size());
      std::vector<std::thread> tp;
      const size_t nb = blocks.size() / 1024;
      for (int t = 0; t < T; ++t)
        tp.emplace_back([&, t] {
          const size_t a = nb * t / T * 1024, b = nb * (t + 1) / T * 1024;
          glimmer::pf_pack(blocks.data() + a, dp.data() + a, b - a);
        });
      for (auto &t : tp) t.join();
      blocks.swap(dp);
    }
  }
  auto &q = fab.compute(static_cast<size_t>(card));
  d.w = static_cast<uint8_t *>(fab.alloc(static_cast<size_t>(card), blocks.size()));
  d.s = static_cast<sycl::half *>(fab.alloc(static_cast<size_t>(card), sc.size() * 2));
  d.o = static_cast<uint16_t *>(fab.alloc(static_cast<size_t>(card), of.size() * 2));
  q.memcpy(d.w, blocks.data(), blocks.size());
  q.memcpy(d.s, sc.data(), sc.size() * 2);
  q.memcpy(d.o, of.data(), of.size() * 2);
  std::vector<uint16_t> s128(d.dpo ? 0 : static_cast<size_t>(2 * G) * n);
  if (!d.dpo) {
    for (int g = 0; g < G; ++g)
      for (int r = 0; r < n; ++r) {
        const size_t at = static_cast<size_t>(g) * n + r;
        s128[static_cast<size_t>(2 * g) * n + r] = s128[static_cast<size_t>(2 * g + 1) * n + r] = sc[at];
      }
    d.s128 = static_cast<sycl::half *>(fab.alloc(static_cast<size_t>(card), s128.size() * 2));
    q.memcpy(d.s128, s128.data(), s128.size() * 2);
  } else if (n % 32 == 0 && n < 60000) {  // the many-row kernel's (the heads never see more than 32 rows)
    d.so = static_cast<bf16 *>(fab.alloc(static_cast<size_t>(card), glimmer::pf_so_elems(n, K) * 2));
    q.wait();
    glimmer::pf_so(q, n, K, d.s, d.o, d.so);
  }
  std::vector<uint16_t> mask, ow;
  if (och) {
    constexpr int N = glimmer::kPfOut;
    mask.assign(static_cast<size_t>(K), 0xFFFF), ow.resize(static_cast<size_t>(n) * N);
    for (int j = 0; j < N; ++j) {
      const int ch = och[j];
      if (ch < 0 || ch >= K) throw std::runtime_error("build: outlier channel");
      mask[static_cast<size_t>(ch)] = 0;
      for (int r = 0; r < n; ++r) {
        const size_t at = static_cast<size_t>(ch / kGroup) * n + r;
        const int nib = (words[static_cast<size_t>(r) * rb + ch / 2] >> (4 * (ch & 1))) & 15;
        ow[static_cast<size_t>(r / 16) * 256 + (j / 2) * 32 + (r % 16) * 2 + j % 2] = k::bf16_bits((static_cast<float>(nib) + f16(of[at])) * f16(sc[at]));
      }
    }
    d.och = static_cast<int *>(fab.alloc(static_cast<size_t>(card), 4096));
    d.omask = static_cast<uint16_t *>(fab.alloc(static_cast<size_t>(card), mask.size() * 2));
    d.ow = static_cast<bf16 *>(fab.alloc(static_cast<size_t>(card), ow.size() * 2));
    q.memcpy(d.och, och, N * sizeof(int));
    q.memcpy(d.omask, mask.data(), mask.size() * 2);
    q.memcpy(d.ow, ow.data(), ow.size() * 2);
  }
  q.wait();
  if (!d.dpo) k::w4_set_frac(d.w, d.o);
  return d;
}
// Loading for the DPAS order: the checkpoint's words go straight from the mapped file to pinned memory as the blocks lie on the cards, one copy
// for both, which take a chunk while the host fills the next.
struct Stage {
  static constexpr size_t kCap = 96ull << 20;
  Fabric &fab;
  struct Slot {
    uint8_t *p = nullptr;
    size_t used = 0;
    std::vector<sycl::event> ev;
  } s[3];
  int at = 0;
  explicit Stage(Fabric &f) : fab(f) {
    for (auto &x : s) x.p = static_cast<uint8_t *>(f.alloc_host(kCap));
  }
  ~Stage() {
    for (auto &x : s) {
      for (auto &e : x.ev) e.wait();
      fab.release(x.p);
    }
  }
  uint8_t *get(size_t n) {
    n = (n + 4095) / 4096 * 4096;
    if (n > kCap) throw std::runtime_error("Stage: too large");
    if (s[at].used + n > kCap) {
      at = (at + 1) % 3;
      for (auto &e : s[at].ev) e.wait();
      s[at].ev.clear(), s[at].used = 0;
    }
    uint8_t *p = s[at].p + s[at].used;
    s[at].used += n;
    return p;
  }
  void put(int card, void *dst, const void *src, size_t n) { s[at].ev.push_back(fab.compute(static_cast<size_t>(card)).memcpy(dst, src, n)); }  // src: from the last get
};
template <class F>
void par(int n, F &&f) {  // f(a, b) over [0, n) on the host's threads
  const int T = std::max(1, std::min(n, 12));
  auto cut = [&](int t) { return static_cast<int>(static_cast<long long>(n) * t / T); };
  std::vector<std::thread> th;
  for (int t = 1; t < T; ++t) th.emplace_back([&, t] { f(cut(t), cut(t + 1)); });
  f(0, cut(1));
  for (auto &x : th) x.join();
}
// The parts' rows, columns [k0, k1), onto the cards of `to`. och: 16 outlier channels each. so: with the many-row kernel's offsets' operands
void build_dpo(Stage &st, const std::vector<Part> &parts, int k0, int k1, const std::vector<int> &och, bool so, const std::vector<std::pair<int, DevMat *>> &to) {
  DevMat d;
  d.dpo = true;
  std::vector<std::pair<const Lin *, int>> rows;
  for (const Part &p : parts)
    for (int r = p.r0; r < p.r1; ++r) rows.emplace_back(p.l, r);
  d.n = static_cast<int>(rows.size()), d.kk = k1 - k0, d.nout = static_cast<int>(och.size()) / glimmer::kPfOut;
  if (d.n % 16 || d.kk % kGroup || k0 % kGroup) throw std::runtime_error("build_dpo: shape");
  const int n = d.n, K = d.kk, G = K / kGroup, tiles = n / 16, KB = K / 128;
  auto word_row = [&](int r) { return rows[static_cast<size_t>(r)].first->packed + static_cast<size_t>(rows[static_cast<size_t>(r)].second) * (rows[static_cast<size_t>(r)].first->kdim / 2) + k0 / 2; };
  auto al = [&](int card, size_t b) { return st.fab.alloc(static_cast<size_t>(card), b); };
  for (auto &[card, m] : to) {
    *m = d;
    m->w = static_cast<uint8_t *>(al(card, static_cast<size_t>(n) * K / 2));
    m->s = static_cast<sycl::half *>(al(card, static_cast<size_t>(G) * n * 2));
    m->o = static_cast<uint16_t *>(al(card, static_cast<size_t>(G) * n * 2));
  }
  const int chunk = std::max(1, static_cast<int>(Stage::kCap / (static_cast<size_t>(tiles) * 1024)));
  for (int b0 = 0; b0 < KB; b0 += chunk) {
    const int b1 = std::min(KB, b0 + chunk);
    const size_t off = static_cast<size_t>(b0) * tiles * 1024, len = static_cast<size_t>(b1 - b0) * tiles * 1024;
    uint8_t *p = st.get(len);
    par(tiles, [&](int a, int b) {
      for (int t = a; t < b; ++t) {
        const uint8_t *src[16];
        for (int l = 0; l < 16; ++l) src[l] = word_row(t * 16 + l);
        for (int g = b0; g < b1; ++g) {  // [8 k][lane]: a row's 8 codes q - 8, one uint32
          auto *o = reinterpret_cast<uint32_t *>(p + (static_cast<size_t>(g - b0) * tiles + t) * 1024);
          for (int l = 0; l < 16; ++l) {
            uint32_t w[16];
            std::memcpy(w, src[l] + static_cast<size_t>(g) * 64, 64);
            for (int j = 0; j < 16; ++j) o[j * 16 + l] = w[j] ^ 0x88888888u;
          }
        }
      }
    });
    for (auto &[card, m] : to) st.put(card, m->w + off, p, len);
  }
  const size_t sb = static_cast<size_t>(G) * n * 2;
  auto *sc = reinterpret_cast<uint16_t *>(st.get(2 * sb)), *of = sc + static_cast<size_t>(G) * n;
  for (int r = 0; r < n; ++r) {
    const auto &[l, lr] = rows[static_cast<size_t>(r)];
    const size_t at = static_cast<size_t>(lr) * (l->kdim / kGroup) + k0 / kGroup;
    for (int g = 0; g < G; ++g) sc[static_cast<size_t>(g) * n + r] = l->sc[at + g], of[static_cast<size_t>(g) * n + r] = l->of[at + g];
  }
  for (auto &[card, m] : to) st.put(card, m->s, sc, sb), st.put(card, m->o, of, sb);
  std::vector<uint16_t> csc, cof;  // the staging may move on below
  if (d.nout) csc.assign(sc, sc + static_cast<size_t>(G) * n), cof.assign(of, of + static_cast<size_t>(G) * n);
  if (so)
    for (auto &[card, m] : to) {
      m->so = static_cast<bf16 *>(al(card, glimmer::pf_so_elems(n, K) * 2));
      glimmer::pf_so(st.fab.compute(static_cast<size_t>(card)), n, K, m->s, m->o, m->so);
    }
  if (!d.nout) return;
  const size_t nc = och.size(), owb = nc * static_cast<size_t>(n) * 2, mb = static_cast<size_t>(K) * 2;
  auto *mask = reinterpret_cast<uint16_t *>(st.get(4096 + mb + 64 + owb));
  auto *ch = reinterpret_cast<int *>(mask) + 0;
  std::memcpy(ch, och.data(), nc * 4);
  mask += 2048;
  auto *ow = mask + (static_cast<size_t>(K) + 31) / 32 * 32;
  std::fill(mask, mask + K, uint16_t(0xFFFF));
  for (size_t j = 0; j < nc; ++j) {
    const int c = och[j];
    if (c < 0 || c >= K) throw std::runtime_error("build_dpo: outlier channel");
    mask[c] = 0;
    const size_t z = j / glimmer::kPfOut * tiles, jj = j % glimmer::kPfOut;
    for (int r = 0; r < n; ++r) {
      const size_t at = static_cast<size_t>(c / kGroup) * n + r;
      const int nib = (word_row(r)[c / 2] >> (4 * (c & 1))) & 15;
      ow[(z + r / 16) * 256 + (jj / 2) * 32 + (r % 16) * 2 + jj % 2] = k::bf16_bits((static_cast<float>(nib) + f16(cof[at])) * f16(csc[at]));
    }
  }
  for (auto &[card, m] : to) {
    m->och = static_cast<int *>(al(card, 4096));
    m->omask = static_cast<uint16_t *>(al(card, mb));
    m->ow = static_cast<bf16 *>(al(card, owb));
    st.put(card, m->och, ch, nc * 4), st.put(card, m->omask, mask, mb), st.put(card, m->ow, ow, owb);
  }
}
// GLIM_TL: the device's own timestamps of a step's launches, by name: busy time, and the gap since the launch before it on the same card
struct TlRec {
  const char *nm, *sub;
  int card;
  sycl::event e;
};
std::vector<TlRec> g_tl;
bool g_tlon = false;
const char *g_tln = "";
const sycl::queue *g_tlq0 = nullptr;
inline sycl::event tl(const sycl::queue &q, const char *sub, sycl::event e) {
  if (g_tlon) g_tl.push_back({g_tln, sub, &q == g_tlq0 ? 0 : 1, e});
  return e;
}
inline void tln(const char *nm) { g_tln = nm; }
void tl_done(int rows, bool print = false) {
  struct A {
    double busy = 0, gap = 0;
    int n = 0;
  };
  static std::map<std::string, A> m;
  static std::vector<std::string> order;
  static int steps = 0;
  static double span[2]{};
  if (!print) {
    if (rows >= 0) {
      ++steps;
      uint64_t first[2]{}, last[2]{};
      for (auto &r : g_tl) {
        const uint64_t a = r.e.get_profiling_info<sycl::info::event_profiling::command_start>(), b = r.e.get_profiling_info<sycl::info::event_profiling::command_end>();
        const std::string k = (r.card ? "B50 " : "B60 ") + std::string(r.nm) + " " + r.sub;
        if (!m.count(k)) order.push_back(k);
        A &x = m[k];
        x.busy += (b - a) / 1e3, ++x.n;
        if (last[r.card]) x.gap += (static_cast<double>(a) - static_cast<double>(last[r.card])) / 1e3;
        else first[r.card] = a;
        last[r.card] = b;
      }
      for (int c = 0; c < 2; ++c) span[c] += (last[c] - first[c]) / 1e6;
    }
    g_tl.clear();
    return;
  }
  if (!steps) return;
  std::sort(order.begin(), order.end(), [](const std::string &a, const std::string &b) { return a.substr(0, 3) > b.substr(0, 3); });
  std::printf("TL %d steps | span B60 %.2f ms, B50 %.2f ms\n", steps, span[0] / steps, span[1] / steps);
  for (auto &k : order) {
    const A &x = m[k];
    std::printf("TL %-26s x%5.1f  busy %7.2f us  gap %6.2f us  | per step %6.2f + %5.2f ms\n", k.c_str(), static_cast<double>(x.n) / steps, x.busy / x.n, x.gap / x.n, x.busy / steps / 1e3, x.gap / steps / 1e3);
  }
}
DevMat view_k(const DevMat &d, int k0, int k1) {  // the columns [k0, k1) of a matrix in DPAS order, for the step's kernels
  DevMat v;
  v.dpo = true, v.n = d.n, v.kk = k1 - k0;
  v.w = d.w + static_cast<size_t>(k0 / 128) * (d.n / 16) * 1024;
  v.s = d.s + static_cast<size_t>(k0 / kGroup) * d.n, v.o = d.o + static_cast<size_t>(k0 / kGroup) * d.n;
  return v;
}
// The first tiles of d (sides 2: gate and up) for a kernel before it to ask into the L2
glimmer::Ahead ahead_dm(const DevMat &d, int sides, int t0, int t1) { return d.dpo && t1 > t0 ? glimmer::ahead_of(d.w, d.n, d.kk, sides, t0, t1) : glimmer::Ahead{}; }
constexpr int g_shape[5] = {7, 6, 6, 0, 7};  // the GEMMs' shapes (glimmer_rows) of qgkv, down, o, the head, gate|up
// The step's INT8 GEMMs (1..32 rows): glimmer_rows' on weights in DPAS order, else xenithium's (k in 8 parts at every row count: a row's bits do not
// depend on the step's rows). A quantized (k::w4a8_rows_quant_frac) or bf16 (..a)
void r8_mm(sycl::queue &q, int R, const uint8_t *codes, const float *as, const float *rs, const DevMat &d, float *c, int hot = 0) {
  if (d.dpo) tl(q, "gemm", glimmer::rows_mm(q, R, codes, as, rs, d.w, d.s, d.o, c, d.n, d.kk, g_shape[d.kk > 8192 ? 1 : d.kk > 4096 ? (d.n > 65536 ? 3 : 0) : 2], hot));
  else k::w4a8_gemm_rows_frac_preq(q, R, codes, as, rs, d.w, d.s128, d.o, c, d.n, d.kk, 8);
}
void r8_glu(sycl::queue &q, int R, const uint8_t *codes, const float *as, const float *rs, const DevMat &d, const float *tab, bf16 *h, int hot = 0) {
  if (d.dpo) tl(q, "gemm", glimmer::rows_glu(q, R, codes, as, rs, d.w, d.s, d.o, tab, h, d.n / 2, d.kk, g_shape[4], hot));
  else k::w4a8_gemm_rows_swiglu_frac_preq(q, R, codes, as, rs, d.w, d.s128, d.o, tab, h, d.n / 2, d.kk, 8);
}
void r8_mma(sycl::queue &q, int R, const bf16 *a, const DevMat &d, float *c) {
  int8_t *cd = nullptr;
  float *as = nullptr, *rs = nullptr;
  tl(q, "quant", k::w4a8_rows_quant_frac(q, R, a, d.kk, &cd, &as, &rs));
  r8_mm(q, R, reinterpret_cast<const uint8_t *>(cd), as, rs, d, c);
}
void r8_glua(sycl::queue &q, int R, const bf16 *a, const DevMat &d, const float *tab, bf16 *h) {
  int8_t *cd = nullptr;
  float *as = nullptr, *rs = nullptr;
  tl(q, "quant", k::w4a8_rows_quant_frac(q, R, a, d.kk, &cd, &as, &rs));
  r8_glu(q, R, reinterpret_cast<const uint8_t *>(cd), as, rs, d, tab, h);
}

// ---------------------------------------------------------------- small kernels (one work-item unless said)
inline float rinv(float ms) SYCL_ESIMD_FUNCTION {  // 1 / sqrt(ms)
  esimd::simd<float, 8> v(ms);
  v = esimd::sqrt(v);
  return 1.f / v[0];
}

// ---- the many-row path's extras: fractional_q4 = (q - 8) x s [the plain many-row GEMM] + (8 + off) x s x sum(a) per 256-k group
// asum [m][G][16 floats, the value in each] = the fp32 sum of a's 256-k groups
sycl::event rowsum(sycl::queue &q, int m, const bf16 *a, int k, float *asum) {
  const int G = k / kGroup;
  return q.parallel_for<class GrRowSum>(sycl::range<1>(static_cast<size_t>(m) * G), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
    const size_t i = id[0], r = i / G, g = i % G;
    const uint16_t *p = reinterpret_cast<const uint16_t *>(a) + r * k + g * kGroup;
    F64 acc(0.f);
    for (int j = 0; j < kGroup; j += 64) {
      esimd::simd<uint32_t, 64> wv = esimd::convert<uint32_t>(esimd::block_load<uint16_t, 64>(p + j));
      wv = wv << 16;
      const F64 fv = wv.bit_cast_view<float>();
      acc += fv;
    }
    esimd::block_store<float, 16>(asum + i * 16, esimd::simd<float, 16>(esimd::reduce<float>(acc, std::plus<>())));
  });
}
// c [m][n] += sum_g asum[r][g] x (8 + off_fp16[g][n]) x sc_fp16[g][n]
sycl::event bias_add(sycl::queue &q, int m, float *c, int n, const float *asum, int G, const sycl::half *sc, const uint16_t *off) {
  const int nb = n / 64;
  return q.parallel_for<class GrBias>(sycl::range<1>(static_cast<size_t>(m) * nb), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
    const size_t i = id[0], r = i / nb, cb = i % nb;
    float *cp = c + r * n + cb * 64;
    F64 acc = esimd::block_load<float, 64>(cp);
    for (int g = 0; g < G; ++g) {
      const float s = esimd::block_load<float, 16>(asum + (r * G + g) * 16)[0];
      const size_t at = static_cast<size_t>(g) * n + cb * 64;
      const F64 sv = esimd::block_load<sycl::half, 64>(sc + at);
      const F64 ov = esimd::block_load<sycl::half, 64>(reinterpret_cast<const sycl::half *>(off) + at);
      acc += ((8.f + ov) * sv) * s;
    }
    acc.copy_to(cp);
  });
}
inline F64 round_bf16(F64 x) SYCL_ESIMD_FUNCTION {
  esimd::simd<uint32_t, 64> bv = x.bit_cast_view<uint32_t>();
  bv = (bv + 0x7FFFu + ((bv >> 16) & 1u)) & 0xFFFF0000u;
  const F64 o = bv.bit_cast_view<float>();
  return o;
}
// h [m][ic] bf16 = bf16(g sigmoid(g) u), g, u = bf16 of gu [m][ic | ic] fp32
sycl::event swiglu_rows(sycl::queue &q, int m, const float *gu, int ic, bf16 *h) {
  const int nb = ic / 64;
  return q.parallel_for<class GrSwiglu>(sycl::range<1>(static_cast<size_t>(m) * nb), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
    const size_t i = id[0], r = i / nb, cb = i % nb;
    const float *gp = gu + r * 2 * ic + cb * 64;
    const F64 g = round_bf16(esimd::block_load<float, 64>(gp)), uv = round_bf16(esimd::block_load<float, 64>(gp + ic));
    const esimd::simd<bf16, 64> o = g / (esimd::exp(-g) + 1.f) * uv;
    o.copy_to(h + r * ic + cb * 64);
  });
}

// The norms: 16 work-items, item t owns the 64-wide blocks t, t + 16, ...; partial sums meet in SLM across a barrier.
constexpr int kNT = 16;
// Work-items of a group meet here: their global stores are flushed first (a barrier alone does not order them: a step of
// many rows read stale partial sums, and two runs of one prompt could differ at a near tie).
inline void sync_group() SYCL_ESIMD_FUNCTION {
  esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::gpu>();
  esimd::barrier();
}
// the norms' partial sums cross in SLM ([2][16] slots of 64 bytes)
inline float gather_slm(uint32_t off) SYCL_ESIMD_FUNCTION {
  float s = 0.f;
  for (int i = 0; i < 16; ++i) s += esimd::slm_block_load<float, 16>(off + static_cast<uint32_t>(i * 64))[0];
  return s;
}
// dst = bf16(src x rsqrt(mean src^2 + eps) x w)
sycl::event norm_in(sycl::queue &q, int rows, const float *src0, const float *w, bf16 *dst0) {
  return q.parallel_for<class GrNormIn>(sycl::nd_range<1>(static_cast<size_t>(rows) * kNT, kNT), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const int t = static_cast<int>(it.get_local_id(0)), row = static_cast<int>(it.get_group(0));
    const float *src = src0 + static_cast<size_t>(row) * H;
    bf16 *dst = dst0 + static_cast<size_t>(row) * H;
    esimd::slm_init<2048>();
    F64 acc(0.f);
    for (int i = t * 64; i < H; i += kNT * 64) {
      const F64 v = esimd::block_load<float, 64>(src + i);
      acc += v * v;
    }
    esimd::slm_block_store<float, 16>(static_cast<uint32_t>(t * 64), esimd::simd<float, 16>(esimd::reduce<float>(acc, std::plus<>())));
    sync_group();
    const float r = rinv(gather_slm(0) / H + kEps);
    for (int i = t * 64; i < H; i += kNT * 64) {
      const F64 v = esimd::block_load<float, 64>(src + i), wv = esimd::block_load<float, 64>(w + i);
      const esimd::simd<bf16, 64> o = v * r * wv;
      o.copy_to(dst + i);
    }
  });
}
// res += t x rsqrt(mean t^2 + post_eps) x wpost; then xn = bf16(res x rsqrt(mean res^2 + eps) x wnext)
// When ab_v != nullptr, applies exact runtime projection t' = t - ab_s * (ab_v . t) * ab_v (ab_v unit-norm) before the post RMSNorm.
// An item keeps its 6 or 7 blocks of t and of the residual in registers between the passes: each is read once.
sycl::event post_res_norm(sycl::queue &q, int rows, const float *tt0, const float *wpost, float *res0, const float *wnext, bf16 *xn0,
                          const float *ab_v = nullptr, float ab_s = 0.f) {
  return q.parallel_for<class GrPost>(sycl::nd_range<1>(static_cast<size_t>(rows) * kNT, kNT), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    constexpr int NB = (H / 64 + kNT - 1) / kNT;
    const int t = static_cast<int>(it.get_local_id(0)), row = static_cast<int>(it.get_group(0));
    const float *tt = tt0 + static_cast<size_t>(row) * H;
    float *res = res0 + static_cast<size_t>(row) * H;
    bf16 *xn = xn0 + static_cast<size_t>(row) * H;
    esimd::slm_init<3072>();
    F64 tv[NB], rv[NB];
    const bool full = (t + (NB - 1) * kNT) * 64 < H;
#pragma unroll
    for (int b = 0; b < NB; ++b) {
      if (b == NB - 1 && !full) break;
      tv[b] = esimd::block_load<float, 64>(tt + (t + b * kNT) * 64), rv[b] = esimd::block_load<float, 64>(res + (t + b * kNT) * 64);
    }
    F64 acc(0.f), accd(0.f);
#pragma unroll
    for (int b = 0; b < NB; ++b) {
      if (b == NB - 1 && !full) break;
      acc += tv[b] * tv[b];
      if (ab_v) accd += tv[b] * esimd::block_load<float, 64>(ab_v + (t + b * kNT) * 64);
    }
    esimd::slm_block_store<float, 16>(static_cast<uint32_t>(t * 64), esimd::simd<float, 16>(esimd::reduce<float>(acc, std::plus<>())));
    if (ab_v)
      esimd::slm_block_store<float, 16>(static_cast<uint32_t>(1024 + t * 64), esimd::simd<float, 16>(esimd::reduce<float>(accd, std::plus<>())));
    esimd::barrier();
    const float sq0 = gather_slm(0);
    const float dot = ab_v ? gather_slm(1024) : 0.f;
    const float alpha = ab_v ? ab_s * dot : 0.f;
    const float sq_raw = ab_v ? sq0 + (ab_s * ab_s - 2.f * ab_s) * dot * dot : sq0;
    const float sq_eff = sq_raw > 0.f ? sq_raw : 0.f;
    const float r1 = rinv(sq_eff / H + kPostEps);
    F64 acc2(0.f);
#pragma unroll
    for (int b = 0; b < NB; ++b) {
      if (b == NB - 1 && !full) break;
      const int i = (t + b * kNT) * 64;
      F64 v = tv[b];
      if (ab_v) v -= alpha * esimd::block_load<float, 64>(ab_v + i);
      const F64 wv = esimd::block_load<float, 64>(wpost + i);
      const F64 nv = rv[b] + v * r1 * wv;
      nv.copy_to(res + i);
      rv[b] = nv;
      acc2 += nv * nv;
    }
    esimd::slm_block_store<float, 16>(static_cast<uint32_t>(2048 + t * 64), esimd::simd<float, 16>(esimd::reduce<float>(acc2, std::plus<>())));
    esimd::barrier();
    const float r2 = rinv(gather_slm(2048) / H + kEps);
#pragma unroll
    for (int b = 0; b < NB; ++b) {
      if (b == NB - 1 && !full) break;
      const int i = (t + b * kNT) * 64;
      const esimd::simd<bf16, 64> o = rv[b] * r2 * esimd::block_load<float, 64>(wnext + i);
      o.copy_to(xn + i);
    }
  });
}
// The embedding's rows on the card: codes [R][H / 2] (even columns in the low nibble), sf [R][26 scales | 26 offsets], r [R] = 1 / rms -> res [R][H]
sycl::event embed_rows(sycl::queue &q, int rows, const uint8_t *nib, const float *sf, const float *r, float *res) {
  constexpr int G = H / kGroup;
  return q.parallel_for<class GrEmbed>(sycl::range<1>(static_cast<size_t>(rows) * G), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
    const size_t row = id[0] / G, g = id[0] % G;
    const esimd::simd<uint8_t, 128> b = esimd::block_load<uint8_t, 128>(nib + row * (H / 2) + g * 128);
    const float s = sf[row * 2 * G + g], o = sf[row * 2 * G + G + g], rr = r[row];
    esimd::simd<uint8_t, 256> c;
    c.select<128, 2>(0) = b & uint8_t(15);
    c.select<128, 2>(1) = b >> uint8_t(4);
    esimd::simd<float, 256> v = c;
    v = (v + o) * s;
    v *= rr;
    v.copy_to(res + row * H + g * kGroup);
  });
}
// ---------------------------------------------------------------- the KV cache and the queries
// y [rows][q (32 x 128) | gate (32 x 128) | k (2 x 128) | v (2 x 128)] fp32, the rows at positions p0..
// The bf16 KV cache lies in DPAS tiles of 16 positions per kv head (4,096 bytes each):
//   K tile  8 calls of [16 dims][16 keys]  (VNNI pairs along the dims): scores of 16 keys = 8 DPAS calls on q
//   V tile  8 blocks of [16 keys][16 dims] (VNNI pairs along the keys): attn . V = one DPAS call per 16 dims on the weights
// kv_store: k = rope(k / rms(k)), v as projected. q_prep: q = bf16(rope(3.87 q / rms(q))) per q head.
// rope: cs [rows][cos (64) | sin (64)], half-split pairs (i, i + 64); null on the layers without positions.
constexpr int kTile = 16, kTileElems = 2048, kQPad = 4;  // kQPad: spare rows past the queries
using F16v = esimd::simd<float, 16>;

sycl::event kv_store(sycl::queue &q, int rows, const float *y0, int p0, const float *cs0, bf16 *K, bf16 *Vc) {
  return q.parallel_for<class GrKv>(sycl::nd_range<1>(static_cast<size_t>(rows) * KVH, KVH), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const int h = static_cast<int>(it.get_local_id(0)), row = static_cast<int>(it.get_group(0)), p = p0 + row;
    const float *y = y0 + static_cast<size_t>(row) * NATT;
    F64 c(1.f), s(0.f);
    if (cs0) {
      c = esimd::block_load<float, 64>(cs0 + row * 128);
      s = esimd::block_load<float, 64>(cs0 + row * 128 + 64);
    }
    const float *kp = y + 2 * QN + h * HD, *vp = y + 2 * QN + KVH * HD + h * HD;
    F64 k0 = esimd::block_load<float, 64>(kp), k1 = esimd::block_load<float, 64>(kp + 64);
    const float r = rinv((esimd::reduce<float>(k0 * k0, std::plus<>()) + esimd::reduce<float>(k1 * k1, std::plus<>())) / HD + kEps);
    k0 *= r;
    k1 *= r;
    const esimd::simd<bf16, 64> o0 = k0 * c - k1 * s, o1 = k1 * c + k0 * s;
    const esimd::simd<bf16, 64> v0 = esimd::block_load<float, 64>(vp), v1 = esimd::block_load<float, 64>(vp + 64);
    bf16 kt[HD], vt[HD];
    o0.copy_to(kt);
    o1.copy_to(kt + 64);
    v0.copy_to(vt);
    v1.copy_to(vt + 64);
    const int cc = p % kTile;
    bf16 *kd = K + (static_cast<size_t>(p / kTile) * KVH + h) * kTileElems, *vd = Vc + (static_cast<size_t>(p / kTile) * KVH + h) * kTileElems;
    for (int d = 0; d < HD; ++d) {
      kd[(d / 16) * 256 + ((d % 16) / 2) * 32 + cc * 2 + (d & 1)] = kt[d];
      vd[(d / 16) * 256 + (cc / 2) * 32 + (d % 16) * 2 + (cc & 1)] = vt[d];
    }
  });
}
// qb [rows][32][128] bf16
sycl::event q_prep(sycl::queue &q, int rows, const float *y0, const float *cs0, bf16 *qb) {
  return q.parallel_for<class GrQPrep>(sycl::range<1>(static_cast<size_t>(rows) * QH), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
    const size_t i = id[0], row = i / QH, h = i % QH;
    F64 c(1.f), s(0.f);
    if (cs0) {
      c = esimd::block_load<float, 64>(cs0 + row * 128);
      s = esimd::block_load<float, 64>(cs0 + row * 128 + 64);
    }
    const float *qp = y0 + row * NATT + h * HD;
    F64 q0 = esimd::block_load<float, 64>(qp), q1 = esimd::block_load<float, 64>(qp + 64);
    const float r = kQScale * rinv((esimd::reduce<float>(q0 * q0, std::plus<>()) + esimd::reduce<float>(q1 * q1, std::plus<>())) / HD + kEps);
    q0 *= r;
    q1 *= r;
    const esimd::simd<bf16, 64> qa = q0 * c - q1 * s, qc = q1 * c + q0 * s;
    qa.copy_to(qb + i * HD);
    qc.copy_to(qb + i * HD + 64);
  });
}
// ---------------------------------------------------------------- the link (pinned host memory, sequence words)
// The idea is that of xenithium's mailbox (src/kernels/comm/mailbox_esimd.hpp): the kernels of both cards write to host memory and poll it. Here a
// message has one flag, not one per word.
struct alignas(64) Mail {
  uint32_t req = 0;
  uint32_t p0[15]{};
  uint32_t done = 0;
  uint32_t p1[15]{};
  uint32_t err = 0;
  uint32_t p2[15]{};
};
constexpr auto kUc64 = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>, esimd::cache_hint_L2<esimd::cache_hint::uncached>,
                                         esimd::alignment<64>};
constexpr auto kUc256 = esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>, esimd::cache_hint_L2<esimd::cache_hint::uncached>,
                                          esimd::alignment<256>};
constexpr int kWG = 16;
constexpr uint64_t kLimit = 2800000000ull;

constexpr int kWideWords = 6656, kWidePer = 256;  // past one row's partial the link copies on every thread (16 threads cap a 16-row step)
sycl::event send_words(sycl::queue &q, const uint32_t *src, int words, uint32_t *host, uint32_t *flag, uint32_t seq) {
  if (words > kWideWords) {  // the rows first, one 256-word chunk per item; then the flag, in queue order
    tl(q, "send", q.parallel_for<class GrSendWide>(sycl::range<1>(static_cast<size_t>((words + kWidePer - 1) / kWidePer)), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
      const int w0 = static_cast<int>(id[0]) * kWidePer;
      for (int w = w0; w < w0 + kWidePer && w < words; w += 64) esimd::block_store<uint32_t, 64>(host + w, esimd::block_load<uint32_t, 64>(src + w), kUc256);
      esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::system>();
    }));
    return tl(q, "flag", q.parallel_for<class GrSendFlag>(sycl::range<1>(1), [=](sycl::id<1>) SYCL_ESIMD_KERNEL {
      esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::system>();
      esimd::block_store<uint32_t, 16>(flag, esimd::simd<uint32_t, 16>(seq), kUc64);
    }));
  }
  return q.parallel_for<class GrSend>(sycl::nd_range<1>(kWG, kWG), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const int t = static_cast<int>(it.get_local_id(0));
    for (int w = t * 64; w < words; w += kWG * 64) esimd::block_store<uint32_t, 64>(host + w, esimd::block_load<uint32_t, 64>(src + w), kUc256);
    esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::system>();
    sync_group();
    if (t == 0) esimd::block_store<uint32_t, 16>(flag, esimd::simd<uint32_t, 16>(seq), kUc64);
  });
}
// Two arrays (na, nb words, multiples of 64), one after the other in host memory
sycl::event send_two(sycl::queue &q, const uint32_t *a, int na, const uint32_t *b, int nb, uint32_t *host, uint32_t *flag, uint32_t seq) {
  const int ia = (na + kWidePer - 1) / kWidePer, ib = (nb + kWidePer - 1) / kWidePer;
  tl(q, "send", q.parallel_for<class GrSendTwo>(sycl::range<1>(static_cast<size_t>(ia + ib)), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
    const int i = static_cast<int>(id[0]);
    const bool sb = i >= ia;
    const uint32_t *src = sb ? b : a;
    uint32_t *dst = sb ? host + na : host;
    const int n = sb ? nb : na, w0 = (sb ? i - ia : i) * kWidePer;
    for (int w = w0; w < w0 + kWidePer && w < n; w += 64) esimd::block_store<uint32_t, 64>(dst + w, esimd::block_load<uint32_t, 64>(src + w), kUc256);
    esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::system>();
  }));
  return tl(q, "flag", q.parallel_for<class GrSendTwoFlag>(sycl::range<1>(1), [=](sycl::id<1>) SYCL_ESIMD_KERNEL {
    esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::system>();
    esimd::block_store<uint32_t, 16>(flag, esimd::simd<uint32_t, 16>(seq), kUc64);
  }));
}
// The B50's partial [n] fp32 crosses as IEEE half (the many-row link's format): half the bytes of the link's slow direction.
sycl::event send_half(sycl::queue &q, const float *src, int n, uint16_t *host, uint32_t *flag, uint32_t seq) {
  if (n > kWideWords) {
    tl(q, "send", q.parallel_for<class GrSendHalfWide>(sycl::range<1>(static_cast<size_t>((n + kWidePer - 1) / kWidePer)), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
      const int w0 = static_cast<int>(id[0]) * kWidePer;
      for (int w = w0; w < w0 + kWidePer && w < n; w += 64) {
        esimd::simd<sycl::half, 64> hv = esimd::convert<sycl::half>(esimd::block_load<float, 64>(src + w));
        const esimd::simd<uint16_t, 64> hb = hv.bit_cast_view<uint16_t>();
        esimd::block_store<uint16_t, 64>(host + w, hb, kUc64);
      }
      esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::system>();
    }));
    return tl(q, "flag", q.parallel_for<class GrSendHalfFlag>(sycl::range<1>(1), [=](sycl::id<1>) SYCL_ESIMD_KERNEL {
      esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::system>();
      esimd::block_store<uint32_t, 16>(flag, esimd::simd<uint32_t, 16>(seq), kUc64);
    }));
  }
  return q.parallel_for<class GrSendHalf>(sycl::nd_range<1>(kWG, kWG), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const int t = static_cast<int>(it.get_local_id(0));
    for (int w = t * 64; w < n; w += kWG * 64) {
      esimd::simd<sycl::half, 64> hv = esimd::convert<sycl::half>(esimd::block_load<float, 64>(src + w));
      const esimd::simd<uint16_t, 64> hb = hv.bit_cast_view<uint16_t>();
      esimd::block_store<uint16_t, 64>(host + w, hb, kUc64);
    }
    esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::system>();
    sync_group();
    if (t == 0) esimd::block_store<uint32_t, 16>(flag, esimd::simd<uint32_t, 16>(seq), kUc64);
  });
}
inline void wait_flag(const uint32_t *flag, uint32_t seq, uint32_t *err) SYCL_ESIMD_FUNCTION {
  const uint64_t t0 = esimd::rdtsc();
  while (true) {
    esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::system>();
    if (esimd::block_load<uint32_t, 16>(flag, kUc64)[0] >= seq) break;
    if (esimd::rdtsc() - t0 > kLimit) {
      esimd::block_store<uint32_t, 16>(err, esimd::simd<uint32_t, 16>(2u), kUc64);
      break;
    }
  }
}
sycl::event recv_words(sycl::queue &q, const uint32_t *host, int words, uint32_t *dst, const uint32_t *flag, uint32_t *err, uint32_t seq) {
  if (words > kWideWords) {
    // Wait once on a single item so 200+ items do not hammer PCIe/DMI polling the pinned flag simultaneously.
    tl(q, "wait", q.parallel_for<class GrWaitFlag>(sycl::range<1>(1), [=](sycl::id<1>) SYCL_ESIMD_KERNEL { wait_flag(flag, seq, err); }));
    return tl(q, "recv", q.parallel_for<class GrRecvWide>(sycl::range<1>(static_cast<size_t>((words + kWidePer - 1) / kWidePer)), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
      const int w0 = static_cast<int>(id[0]) * kWidePer;
      for (int w = w0; w < w0 + kWidePer && w < words; w += 64) esimd::block_store<uint32_t, 64>(dst + w, esimd::block_load<uint32_t, 64>(host + w, kUc256));
    }));
  }
  return q.parallel_for<class GrRecv>(sycl::nd_range<1>(kWG, kWG), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const int t = static_cast<int>(it.get_local_id(0));
    if (t == 0) wait_flag(flag, seq, err);
    sync_group();
    for (int w = t * 64; w < words; w += kWG * 64) esimd::block_store<uint32_t, 64>(dst + w, esimd::block_load<uint32_t, 64>(host + w, kUc256));
  });
}

// post_res_norm of the step path with the link folded in: tt += peer (host memory) once pflag >= seq; and, rows == 1 only,
// the normed row goes on to host memory and hflag = seq. Two launches fewer per layer.
sycl::event post_res_norm_link(sycl::queue &q, int rows, float *tt0, const float *wpost, float *res0, const float *wnext, bf16 *xn0,
                               const float *peer0, const uint32_t *pflag, uint32_t *err, uint32_t *host, uint32_t *hflag, uint32_t seq,
                               const float *ab_v = nullptr, float ab_s = 0.f) {
  return q.parallel_for<class GrPostLink>(sycl::nd_range<1>(static_cast<size_t>(rows) * kNT, kNT), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
    const int t = static_cast<int>(it.get_local_id(0)), row = static_cast<int>(it.get_group(0));
    float *tt = tt0 + static_cast<size_t>(row) * H;
    float *res = res0 + static_cast<size_t>(row) * H;
    bf16 *xn = xn0 + static_cast<size_t>(row) * H;
    esimd::slm_init<3072>();
    if (peer0) {
      if (t == 0) wait_flag(pflag, seq, err);
      sync_group();
    }
    F64 acc(0.f), accd(0.f);
    for (int i = t * 64; i < H; i += kNT * 64) {
      F64 v = esimd::block_load<float, 64>(tt + i);
      if (peer0) {
        esimd::simd<uint16_t, 64> pw = esimd::block_load<uint16_t, 64>(reinterpret_cast<const uint16_t *>(peer0) + static_cast<size_t>(row) * H + i, kUc64);
        const esimd::simd<sycl::half, 64> ph = pw.bit_cast_view<sycl::half>();
        v += esimd::convert<float>(ph);  // the peer's partial: IEEE half
        v.copy_to(tt + i);
      }
      acc += v * v;
      if (ab_v) accd += v * esimd::block_load<float, 64>(ab_v + i);
    }
    esimd::slm_block_store<float, 16>(static_cast<uint32_t>(t * 64), esimd::simd<float, 16>(esimd::reduce<float>(acc, std::plus<>())));
    if (ab_v)
      esimd::slm_block_store<float, 16>(static_cast<uint32_t>(1024 + t * 64), esimd::simd<float, 16>(esimd::reduce<float>(accd, std::plus<>())));
    sync_group();
    const float sq0 = gather_slm(0);
    const float dot = ab_v ? gather_slm(1024) : 0.f;
    const float alpha = ab_v ? ab_s * dot : 0.f;
    const float sq_raw = ab_v ? sq0 + (ab_s * ab_s - 2.f * ab_s) * dot * dot : sq0;
    const float sq_eff = sq_raw > 0.f ? sq_raw : 0.f;
    const float r1 = rinv(sq_eff / H + kPostEps);
    F64 acc2(0.f);
    for (int i = t * 64; i < H; i += kNT * 64) {
      F64 tv = esimd::block_load<float, 64>(tt + i);
      if (ab_v) tv -= alpha * esimd::block_load<float, 64>(ab_v + i);
      const F64 wv = esimd::block_load<float, 64>(wpost + i);
      const F64 rv = esimd::block_load<float, 64>(res + i) + tv * r1 * wv;
      rv.copy_to(res + i);
      acc2 += rv * rv;
    }
    esimd::slm_block_store<float, 16>(static_cast<uint32_t>(2048 + t * 64), esimd::simd<float, 16>(esimd::reduce<float>(acc2, std::plus<>())));
    sync_group();
    const float r2 = rinv(gather_slm(2048) / H + kEps);
    for (int i = t * 64; i < H; i += kNT * 64) {
      const F64 rv = esimd::block_load<float, 64>(res + i), wv = esimd::block_load<float, 64>(wnext + i);
      const esimd::simd<bf16, 64> o = rv * r2 * wv;
      o.copy_to(xn + i);
      if (host) esimd::block_store<uint32_t, 32>(host + i / 2, esimd::block_load<uint32_t, 32>(reinterpret_cast<const uint32_t *>(xn + i)), kUc64);
    }
    if (host) {
      esimd::fence<esimd::memory_kind::global, esimd::fence_flush_op::none, esimd::fence_scope::system>();
      sync_group();
      if (t == 0) esimd::block_store<uint32_t, 16>(hflag, esimd::simd<uint32_t, 16>(seq), kUc64);
    }
  });
}
// kv_store and q_prep in one launch (the step path)
sycl::event kvq(sycl::queue &q, int rows, const float *y0, int p0, const float *cs0, bf16 *K, bf16 *Vc, bf16 *qb, glimmer::Branch br = {}) {
  const int nm = br.t ? br.nm : rows, ns = rows - nm, base = rows * (QH + KVH);
  // the side rows' copies: every node of a path into its place, and the positions before p0 in its tile
  return q.parallel_for<class GrKvq>(sycl::range<1>(static_cast<size_t>(base + ns * KVH * 32)), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
    const int i = static_cast<int>(id[0]), x0 = i - base;
    int row = i / (QH + KVH), j = i % (QH + KVH), p = p0 + row;
    bf16 *Kd = K, *Vd = Vc;
    if (x0 >= 0) {
      const int sr = x0 / (32 * KVH), h = x0 / 32 % KVH, x = x0 % 32;
      Kd = br.K + static_cast<size_t>(sr) * glimmer::kSideTiles * KVH * kTileElems, Vd = br.V + static_cast<size_t>(sr) * glimmer::kSideTiles * KVH * kTileElems;
      if (x >= 16) {
        const int cc = x - 16;
        if (cc >= p0 % kTile) return;
        const size_t from = (static_cast<size_t>(p0 / kTile) * KVH + h) * kTileElems, to = static_cast<size_t>(h) * kTileElems;
        for (int d = 0; d < HD; ++d) {
          const int ka = (d / 16) * 256 + ((d % 16) / 2) * 32 + cc * 2 + (d & 1), va = (d / 16) * 256 + (cc / 2) * 32 + (d % 16) * 2 + (cc & 1);
          Kd[to + ka] = K[from + ka];
          Vd[to + va] = Vc[from + va];
        }
        return;
      }
      if (x > br.t[nm + sr]) return;
      row = br.t[32 + sr * 16 + x], j = QH + h, p = p0 % kTile + x;
    } else if (row >= nm && j >= QH) {
      return;
    }
    const float *y = y0 + static_cast<size_t>(row) * NATT;
    F64 c(1.f), s(0.f);
    if (cs0) {
      c = esimd::block_load<float, 64>(cs0 + row * 128);
      s = esimd::block_load<float, 64>(cs0 + row * 128 + 64);
    }
    if (j < QH) {
      const float *qp = y + j * HD;
      F64 q0 = esimd::block_load<float, 64>(qp), q1 = esimd::block_load<float, 64>(qp + 64);
      const float r = kQScale * rinv((esimd::reduce<float>(q0 * q0, std::plus<>()) + esimd::reduce<float>(q1 * q1, std::plus<>())) / HD + kEps);
      q0 *= r;
      q1 *= r;
      const esimd::simd<bf16, 64> qa = q0 * c - q1 * s, qc = q1 * c + q0 * s;
      bf16 *qd = qb + (static_cast<size_t>(row) * QH + j) * HD;
      qa.copy_to(qd);
      qc.copy_to(qd + 64);
    } else {
      const int h = j - QH;
      const float *kp = y + 2 * QN + h * HD, *vp = y + 2 * QN + KVH * HD + h * HD;
      F64 k0 = esimd::block_load<float, 64>(kp), k1 = esimd::block_load<float, 64>(kp + 64);
      const float r = rinv((esimd::reduce<float>(k0 * k0, std::plus<>()) + esimd::reduce<float>(k1 * k1, std::plus<>())) / HD + kEps);
      k0 *= r;
      k1 *= r;
      const esimd::simd<bf16, 64> o0 = k0 * c - k1 * s, o1 = k1 * c + k0 * s;
      const esimd::simd<bf16, 64> v0 = esimd::block_load<float, 64>(vp), v1 = esimd::block_load<float, 64>(vp + 64);
      bf16 kt[HD], vt[HD];
      o0.copy_to(kt);
      o1.copy_to(kt + 64);
      v0.copy_to(vt);
      v1.copy_to(vt + 64);
      const int cc = p % kTile;
      bf16 *kd = Kd + (static_cast<size_t>(p / kTile) * KVH + h) * kTileElems, *vd = Vd + (static_cast<size_t>(p / kTile) * KVH + h) * kTileElems;
      for (int d = 0; d < HD; ++d) {
        kd[(d / 16) * 256 + ((d % 16) / 2) * 32 + cc * 2 + (d & 1)] = kt[d];
        vd[(d / 16) * 256 + (cc / 2) * 32 + (d % 16) * 2 + (cc & 1)] = vt[d];
      }
    }
  });
}

// The many-row link: the B50's partial crosses as IEEE half (11-bit mantissa) through driver copies
sycl::event to_half(sycl::queue &q, size_t n, const float *src, sycl::half *dst) {
  return q.parallel_for<class GrToHalf>(sycl::range<1>(n / 64), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
    const esimd::simd<sycl::half, 64> o = esimd::convert<sycl::half>(esimd::block_load<float, 64>(src + id[0] * 64));
    o.copy_to(dst + id[0] * 64);
  });
}
sycl::event add_half(sycl::queue &q, size_t n, float *part, const sycl::half *peer) {
  return q.parallel_for<class GrAddHalf>(sycl::range<1>(n / 64), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
    const F64 o = esimd::block_load<float, 64>(part + id[0] * 64) + esimd::convert<float>(esimd::block_load<sycl::half, 64>(peer + id[0] * 64));
    o.copy_to(part + id[0] * 64);
  });
}

sycl::event add_f(sycl::queue &q, size_t n, float *part, const float *other) {
  return q.parallel_for<class GrAddF>(sycl::range<1>(n / 64), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
    const F64 o = esimd::block_load<float, 64>(part + id[0] * 64) + esimd::block_load<float, 64>(other + id[0] * 64);
    o.copy_to(part + id[0] * 64);
  });
}
// 64 chunks of x[n] (n a multiple of 16): each one's maximum and its first index
sycl::event amax(sycl::queue &q, const float *x0, int n, int rows, float *ov, int *oi) {
  return q.parallel_for<class GrAmax>(sycl::range<1>(static_cast<size_t>(rows) * 64), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
    const int c = static_cast<int>(id[0] % 64), nb = n / 16;
    const float *x = x0 + (id[0] / 64) * static_cast<size_t>(n);
    const int b0 = static_cast<int>(static_cast<int64_t>(nb) * c / 64), b1 = static_cast<int>(static_cast<int64_t>(nb) * (c + 1) / 64);
    F16v mx(-3.0e38f);
    esimd::simd<int, 16> ix(0);
    const esimd::simd<int, 16> lane(0, 1);
    for (int b = b0; b < b1; ++b) {
      const F16v v = esimd::block_load<float, 16>(x + static_cast<size_t>(b) * 16);
      const auto m = v > mx;
      ix.merge(lane + b * 16, m);
      mx.merge(v, m);
    }
    const F16v mc = mx;
    const esimd::simd<int, 16> ic = ix;
    float best = -3.0e38f;
    int bi = 0;
    for (int i = 0; i < 16; ++i) {
      const float v = mc[i];
      const int j = ic[i];
      if (v > best || (v == best && j < bi)) best = v, bi = j;
    }
    ov[id[0]] = best;
    oi[id[0]] = bi;
  });
}

// ---------------------------------------------------------------- the DFlash 2 drafter's extras
// The drafter (Muse-Glimmer-1.5-30B-INT4-assistant, `DFlash2DraftModel`): 5 Qwen3 layers over a block [anchor, mask ...],
// reading the target's residual after layers 1, 13, 25, 37, 49 of every verified position (fc -> K / V rings). Its int4
// Linears run on the target's GEMMs; the attention is glimmer_da's (xenithium's with --a8dec 0), the top-16 glimmer_df's, the convolution xenithium's.
constexpr int kDL = 5, kDKV = 8, kDRank = 256, kDPn = 1664, kFH = 5 * H / 2;  // kFH: half of the feature columns (fc along k)
// feature j of rows: f [rows][5 H] bf16, columns [j H, (j + 1) H) = bf16(res)
sycl::event feat_put(sycl::queue &q, int rows, const float *res, int j, bf16 *f) {
  const int nb = H / 64;
  return q.parallel_for<class GrFeat>(sycl::range<1>(static_cast<size_t>(rows) * nb), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
    const size_t i = id[0], r = i / nb, cb = i % nb;
    const esimd::simd<bf16, 64> o = esimd::block_load<float, 64>(res + r * H + cb * 64);
    o.copy_to(f + r * (5 * H) + static_cast<size_t>(j) * H + cb * 64);
  });
}
// f [rows][5 H] -> fa, fb [rows][kFH]: the two k halves of fc
sycl::event feat_halves(sycl::queue &q, int rows, const bf16 *f, bf16 *fa, bf16 *fb) {
  const int nb = kFH / 64;
  return q.parallel_for<class GrFeatH>(sycl::range<1>(static_cast<size_t>(rows) * nb), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
    const size_t i = id[0], r = i / nb, cb = i % nb;
    const uint16_t *s = reinterpret_cast<const uint16_t *>(f) + r * (2 * kFH) + cb * 64;
    esimd::block_load<uint16_t, 64>(s).copy_to(reinterpret_cast<uint16_t *>(fa) + r * kFH + cb * 64);
    esimd::block_load<uint16_t, 64>(s + kFH).copy_to(reinterpret_cast<uint16_t *>(fb) + r * kFH + cb * 64);
  });
}
// dst bf16 = src fp32 (n a multiple of 64)
sycl::event to_bf(sycl::queue &q, size_t n, const float *src, bf16 *dst) {
  return q.parallel_for<class GrToBf>(sycl::range<1>(n / 64), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
    const esimd::simd<bf16, 64> o = esimd::block_load<float, 64>(src + id[0] * 64);
    o.copy_to(dst + id[0] * 64);
  });
}
// dst rows j = src rows acc.r[j] ([5 H] each)
struct RowList {
  uint8_t r[16]{};
};
sycl::event feat_compact(sycl::queue &q, int nacc, RowList acc, const bf16 *src, bf16 *dst) {
  const int nb = (5 * H) / 64;
  return q.parallel_for<class GrFeatCompact>(sycl::range<1>(static_cast<size_t>(nacc) * nb), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
    const size_t i = id[0], j = i / nb, cb = i % nb;
    const size_t srow = static_cast<size_t>(acc.r[j]);
    esimd::block_load<uint16_t, 64>(reinterpret_cast<const uint16_t *>(src) + srow * (5 * H) + cb * 64)
        .copy_to(reinterpret_cast<uint16_t *>(dst) + j * (5 * H) + cb * 64);
  });
}
// the block's rows: the anchor's embedding (host memory), then the mask's (one row on the card)
sycl::event block_rows(sycl::queue &q, int rows, const bf16 *first, const bf16 *mask, bf16 *dst) {
  constexpr int nb = H / 64;
  return q.parallel_for<class GrBlockRows>(sycl::range<1>(static_cast<size_t>(rows) * nb), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
    const size_t r = id[0] / nb, cb = id[0] % nb;
    const auto *s = reinterpret_cast<const uint16_t *>(r == 0 ? first : mask) + cb * 64;
    esimd::block_load<uint16_t, 64>(s, kUc64).copy_to(reinterpret_cast<uint16_t *>(dst) + id[0] * 64);
  });
}
struct DLayer {
  DevMat q, kv, o, gu, dn, gu1, dn1;  // gu1, dn1: the B50's columns of the MLP
  k::DenseWeights aproj, mproj;
  DevMat aproj4, mproj4;  // the same as W4
  const bf16 *in_ln = nullptr, *post_ln = nullptr, *qn = nullptr, *kn = nullptr, *abase = nullptr, *mbase = nullptr;
  k::DfRing ring;
  glimmer::DaKv cx;  // its context (glimmer_da), positions modulo dring
  glimmer::DaNorm nm;
};

double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct Layer {
  DevMat qgkv, o, gu, dn;  // card 0
  DevMat gu1, dn1;         // card 1 (split)
  DevMat gub, dnb;         // the rest of the MLP on the same card (--wave with --i60)
  DevMat dnw;              // in DPAS order: down whole (dn and dnb are views of it)
};

constexpr size_t kInRow = H / 2 + (2 * (H / kGroup) + 1 + 128) * 4;  // a prompt row's codes, scales | offsets, 1 / rms and rope (WCard::hin)
// A card's whole model and scratch for the two-card prefill (--wave): each card runs its own blocks of the prompt through
// every layer; only each block's K / V crosses, per layer, through pinned host memory.
// The prefill's blocks, sized so that the two cards end together: the cards take turns, block c's layer l needs block c - 1's keys and values of
// that layer, and a card that waits is lost. A search over the cuts, position by position (the best few plans that reach each), on a model of that
// pipeline; its times (ms per block) were measured on B60 + B50: a table for everything but the global layers' attention, and that by rounds of
// work-groups and depth.
template <class F>
void plan_blocks(int p0, int n, int max0, int max1, int ctx1, F emit) {
  static constexpr int kN = 25, kKeep = 4;
  static constexpr float kT[2][kN] = {  // ms of a block of 64 i rows (GLIM_PLAN, GLIM_WPROF)
      {26, 49, 73, 87, 123, 147, 171, 202, 233, 253, 275, 313, 344, 369, 389, 416, 447, 470, 489, 530, 545, 570, 594, 625, 655},
      {52, 88, 124, 171, 228, 271, 314, 365, 424, 472, 522, 573, 635, 689, 742, 795, 848, 901, 954, 1007, 1060, 1113, 1166, 1219, 1272}};
  auto base = [&](int cd, int R) { return kT[cd][std::min((R + 63) / 64, kN - 1)]; };
  // one global layer's attention: groups of 32 rows x 2 key heads over the card's cores, round after round; the cores that a last round leaves idle save
  // only half of their share; the B60 slows down as the load grows
  auto glob = [&](int cd, int R, int p) {
    const float w = static_cast<float>(2 * ((R + 31) / 32)) / (cd ? 16.f : 20.f), whole = std::floor(w), k = static_cast<float>(p + R) * 1e-3f;
    return (whole + (w > whole ? 0.45f + 0.55f * (w - whole) : 0.f)) * (cd ? 0.077f : std::min(0.044f + 4.2e-5f * k, 0.055f)) * k;
  };
  struct St {
    float f[2], kv[L], est;
    int pos, card, prev, R;
  };
  std::vector<St> fin;                   // expanded, for the way back
  std::map<int, std::vector<St>> front;  // by position
  St s0{};
  s0.pos = p0, s0.card = -1, s0.prev = -1;
  front[p0].push_back(s0);
  float best = 1e30f;
  St bs{};
  while (!front.empty()) {
    const auto it = front.begin();
    const int pos = it->first, rem = n - pos;
    const std::vector<St> here = std::move(it->second);
    front.erase(it);
    const bool may1 = max1 > 0 && pos + std::min(max1, rem) <= ctx1;
    for (const St &b : here) {
      if (b.est >= best) continue;
      const int me = static_cast<int>(fin.size()), lc = b.card;
      fin.push_back(b);
      for (int cd = 0; cd < 2; ++cd) {
        if (cd == 1 && !may1) continue;
        if (cd == lc && (cd == 1 || may1)) continue;  // strictly in turn while the B50 has room: a card only gets the block right before its own
        const int mx = cd ? max1 : max0, lo = rem > 12288 ? (cd ? 512 : 768) : 128;
        for (int R = mx; R >= std::min(lo, mx); R -= 64) {
          const int r = std::min(R, rem);
          if (r == rem && R != mx && R - 64 >= rem) continue;  // the same block again
          if (r < rem && rem - r < 32) continue;                // no crumbs
          St s = b;
          const float nl = base(cd, r) / static_cast<float>(L), gl = glob(cd, r, pos);
          float x = s.f[cd];
          for (int l = 0; l < L; ++l) {
            x += nl * 0.11f;
            if (lc >= 0 && lc != cd) x = std::max(x, s.kv[l]);
            s.kv[l] = x + nl * 0.02f + (cd ? 0.25f : 0.12f);
            x += nl * 0.89f + (l % 4 == 3 ? gl : 0.f);
          }
          s.f[cd] = x, s.pos = pos + r, s.card = cd, s.prev = me, s.R = r;
          if (s.pos == n) {
            if (cd) x += 8.f;  // the last block's K / V to the card that decodes
            if (x < best) best = x, bs = s;
            continue;
          }
          const float r0 = 1280.f / (base(0, 1280) + 13 * glob(0, 1280, s.pos)), r1 = max1 ? 768.f / (base(1, 768) + 13 * glob(1, 768, s.pos)) : 0.f;
          s.est = (static_cast<float>(n - s.pos) + r0 * s.f[0] + r1 * std::max(s.f[1], may1 ? 0.f : s.f[0])) / (r0 + r1);
          auto &v = front[s.pos];
          if (v.size() < kKeep) v.push_back(s);
          else if (auto w = std::max_element(v.begin(), v.end(), [](const St &a, const St &c) { return a.est < c.est; }); s.est < w->est) *w = s;
        }
      }
    }
  }
  std::vector<const St *> path{&bs};
  for (int i = bs.prev; i > 0; i = fin[static_cast<size_t>(i)].prev) path.push_back(&fin[static_cast<size_t>(i)]);
  std::reverse(path.begin(), path.end());
  for (const St *s : path) emit(s->card, s->pos - s->R, s->R);
}

struct WCard {
  int id = 0;
  sycl::queue *q = nullptr;
  const std::vector<Layer> *lay = nullptr;
  float *d_nw = nullptr, *res = nullptr, *yatt = nullptr, *oo = nullptr, *part = nullptr, *gu = nullptr, *asum = nullptr, *cs = nullptr;
  const float *d_abv = nullptr;
  bf16 *xn = nullptr, *xn2 = nullptr, *ag = nullptr, *hh = nullptr, *qb = nullptr;
  float *part2 = nullptr, *silu = nullptr;
  bf16 *hhb = nullptr;
  bf16 *hk = nullptr, *hv = nullptr;  // host, [L][block tiles]: this card's last exported block per layer
  bf16 *fdev = nullptr;               // the drafter's features of the block's rows [rows][5 H]
  std::vector<float> e;
  uint8_t *hin[2] = {nullptr, nullptr}, *din = nullptr;  // a block's embedding rows and rope: pinned (one block runs, the next is filled), and the card's
  size_t cap = 0;                                         // their rows
  int hc[2] = {-1, -1};                                   // the block in each
  std::future<void> hf;
  std::atomic<int> done[L];  // the last block whose K / V of layer l is in hk / hv
};

}  // namespace

int main(int argc, char **argv) {
  std::string dir, prompt_file, dfdir, ablit_file;
  float ablit_scale = 1.0f;
  int gen = 32, i60 = 0, ctx = 4096, batch = 32, a8 = 0, wave = 0, dfB = 16, dauto = 1, a8dec = -1, kvq4 = 1, dtree = 1, cpmin = 10, cpmax = 31;
  std::string calf;
  int serve = 0, ctx1 = 65536;
  auto usage = [](const std::string &why) {
    if (!why.empty()) std::fprintf(stderr, "%s\n", why.c_str());
    std::fprintf(stderr,
                 "asymarc-engine --model DIR (--prompt FILE [--gen N] | --serve 1) [--dflash DIR] [--ctx N] [--ctx1 N] [--i60 N] [--wave N] [--batch N]\n"
                 "            [--a8 0|1] [--a8dec N] [--kvq4 0|1] [--cal FILE] [--draft N] [--dtree 0|1] [--dauto 0|1] [--copy N] [--copymax N]\n"
                 "            [--ablit FILE] [--ablit-scale X]\n");
    return 2;
  };
  if (argc % 2 == 0) return usage(argc == 2 ? "" : std::string("no value for ") + argv[argc - 1]);
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string a = argv[i], v = argv[i + 1];
    if (a == "--model") dir = v;
    else if (a == "--dflash") dfdir = v;                                  // the DFlash 2 drafter's checkpoint
    else if (a == "--ablit") ablit_file = v;                              // optional: rank-1 edits of the layers' outputs (safetensors: V.layers.N.{attn,mlp}.{V,s})
    else if (a == "--ablit-scale") ablit_scale = std::strtof(v.c_str(), nullptr);
    else if (a == "--draft") dfB = std::clamp(std::atoi(v.c_str()), 2, 16);  // block rows: the anchor + the drafts of a pass
    else if (a == "--a8dec") a8dec = std::atoi(v.c_str());  // steps of >= N rows on the INT8-activation GEMMs (the trained recipe); 0 = bf16 activations
    else if (a == "--dauto") dauto = std::atoi(v.c_str());  // 1: each step verifies the draft prefix with the best expected tokens per ms
    else if (a == "--prompt") prompt_file = v;
    else if (a == "--serve") serve = std::atoi(v.c_str());  // 1: the model stays loaded; requests on stdin ("N t0 t1 ...": tokens to write, the prompt), tokens and END on stdout
    else if (a == "--ctx1") ctx1 = std::atoi(v.c_str());  // the context the B50 holds (it joins the prefill up to there)
    else if (a == "--kvq4") kvq4 = std::atoi(v.c_str());  // the global layers' K / V: 1 fractional_q4, 0 bf16
    else if (a == "--dtree") dtree = std::atoi(v.c_str());  // the drafts may branch (0: one chain)
    else if (a == "--gen") gen = std::atoi(v.c_str());
    else if (a == "--i60") i60 = std::atoi(v.c_str());  // each MLP's columns on the B60, the rest on the B50 (0 = one card)
    else if (a == "--ctx") ctx = std::atoi(v.c_str());
    else if (a == "--a8") a8 = std::atoi(v.c_str());  // 1: the prefill on INT8 activations
    else if (a == "--cal") calf = v;  // the outlier channels
    else if (a == "--copy") cpmin = std::atoi(v.c_str());  // with the drafter: a repeat of >= N tokens goes on as copied rows, no draft pass; 0 = off
    else if (a == "--copymax") cpmax = std::clamp(std::atoi(v.c_str()), 1, kRowsMax - 1);
    else if (a == "--wave") wave = std::atoi(v.c_str()) / kTile * kTile;  // the B50's rows per block (0 = off); the B60's = --batch
    else if (a == "--batch") batch = std::clamp(std::atoi(v.c_str()), 1, kPf);
    else return usage("unknown option " + a);
  }
  if (dir.empty() || (prompt_file.empty() && !serve)) return usage("");
  if (serve) {
    struct sigaction sa {};
    sa.sa_handler = on_sigusr1;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = SA_RESTART;
    sigaction(SIGUSR1, &sa, nullptr);
  }
  try {
    std::vector<int> toks;
    if (serve) toks = {200000}, gen = 1;
    else {
      std::ifstream f(prompt_file);
      for (int t; f >> t;) toks.push_back(t);
    }
    if (toks.empty() || static_cast<int>(toks.size()) + gen > ctx) throw std::runtime_error("prompt empty or longer than the context");
    const bool split = i60 > 0;
    if (wave) batch = std::max(batch / kTile * kTile, 64), wave = std::clamp(wave, 64, kPf);
    if (split && (i60 >= I || i60 % kGroup)) throw std::runtime_error("--i60: a multiple of 256 inside (0, 19968)");
    const int ic0 = split ? i60 : I;

    const auto ck = xenithium::model::Checkpoint::open(dir, false);
    const Maps maps(ck);
    const std::string P = "model.language_model.";
    const auto loader = xenithium::l0::Loader::open();
    Fabric fab(loader, split || wave ? std::vector<size_t>{0, 1} : std::vector<size_t>{0}, std::getenv("GLIM_TL") != nullptr);
    auto &q0 = fab.compute(0);
    auto dev0 = [&](size_t bytes) { return fab.alloc(0, std::max<size_t>(bytes, 4096)); };

    if (a8dec < 0) a8dec = a8 ? 1 : 0;  // with INT8 activations in the prompt every step has them too, with and without the drafter: one numerics for 1..32 rows
    // every GEMM on INT8 activations: the weights in the order its DPAS takes them (else xenithium's packing and kernels)
    g_dpo = a8 && a8dec == 1 && !std::getenv("GLIM_DUMP");

    // ---- weights ----
    const double tl0 = now_ms();
    std::vector<Layer> layers(L), layers1(wave ? L : 0);
    std::vector<float> nw(static_cast<size_t>(4 * L + 1) * H);  // [layer][in, post_att, pre_ff, post_ff][H] (+1 folded), then the final norm
    auto norm_to = [&](const std::string &name, float shift, float *dst) {
      const uint16_t *b = reinterpret_cast<const uint16_t *>(tensor(ck, maps, name));
      for (int i = 0; i < H; ++i) dst[i] = k::bf16_value(b[i]) + shift;
    };
    constexpr int kCalCut = 14080;
    std::vector<int> cal;  // --cal: the outlier channels, int32 [layer][xn, ag, xn2, hh [0, kCalCut), hh [kCalCut, I)][16]
    if (!calf.empty()) {
      cal.resize(static_cast<size_t>(L) * 5 * glimmer::kPfOut);
      std::ifstream cf(calf, std::ios::binary);
      if (!cf.read(reinterpret_cast<char *>(cal.data()), static_cast<std::streamsize>(cal.size() * 4))) throw std::runtime_error("cannot read --cal " + calf);
      if (split && i60 != kCalCut && !g_dpo) throw std::runtime_error("--cal is for --i60 14080");  // (in DPAS order down is whole: any cut)
    }
    // the embedding table in memory (a step reads its rows on the host, and a cold page of the mapped file costs a disk read), with each row's 1 / rms
    Lin emb = lin(ck, maps, P + "embed_tokens");
    std::vector<uint8_t> emb_w(static_cast<size_t>(V) * (H / 2));
    std::vector<uint16_t> emb_s(static_cast<size_t>(V) * (H / kGroup)), emb_o(emb_s.size());
    std::vector<float> emb_r(static_cast<size_t>(V));
    std::thread emb_th([&] {
      std::memcpy(emb_s.data(), emb.sc, emb_s.size() * 2);
      std::memcpy(emb_o.data(), emb.of, emb_o.size() * 2);
      std::memcpy(emb_w.data(), emb.packed, emb_w.size());
      emb.packed = emb_w.data(), emb.sc = emb_s.data(), emb.of = emb_o.data();
      par(V, [&](int a, int b) {
        for (int t = a; t < b; ++t) {
          double ss = 0;
          for (int g = 0; g < H / kGroup; ++g) {
            const float o = f16(emb.of[static_cast<size_t>(t) * (H / kGroup) + g]), s = f16(emb.sc[static_cast<size_t>(t) * (H / kGroup) + g]);
            double q2[16];
            for (int q = 0; q < 16; ++q) {
              const float v = (static_cast<float>(q) + o) * s;
              q2[q] = static_cast<double>(v) * v;
            }
            const uint8_t *p = emb.packed + static_cast<size_t>(t) * (H / 2) + static_cast<size_t>(g) * 128;
            for (int i = 0; i < 128; ++i) ss += q2[p[i] & 15], ss += q2[p[i] >> 4];
          }
          emb_r[static_cast<size_t>(t)] = 1.f / std::sqrt(static_cast<float>(ss / H) + kEps);
        }
      });
    });
    std::unique_ptr<Stage> stg;
    std::atomic<int> cur_l{0};
    std::thread rd_th;
    if (g_dpo) {
      stg = std::make_unique<Stage>(fab);
      rd_th = std::thread([&] {  // the file read ahead of the packing
        for (int l = 0; l < L; ++l) {
          while (l > cur_l.load() + 3) std::this_thread::sleep_for(std::chrono::milliseconds(1));
          for (const char *m : {"self_attn.q_proj", "self_attn.gate_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"}) {
            const Lin w = lin(ck, maps, P + "layers." + std::to_string(l) + "." + m);
            const uintptr_t a = reinterpret_cast<uintptr_t>(w.packed) & ~uintptr_t(4095), e = reinterpret_cast<uintptr_t>(w.packed) + static_cast<size_t>(w.n) * w.kdim / 2;
            ::madvise(reinterpret_cast<void *>(a), e - a, MADV_WILLNEED);
          }
        }
      });
    }
    for (int l = 0; l < L; ++l) {
      cur_l = l;
      auto oc = [&](int kind) -> const int * { return cal.empty() ? nullptr : cal.data() + (static_cast<size_t>(l) * 5 + kind) * glimmer::kPfOut; };
      const std::string B = P + "layers." + std::to_string(l) + ".";
      const Lin qp = lin(ck, maps, B + "self_attn.q_proj"), gp = lin(ck, maps, B + "self_attn.gate_proj"), kp = lin(ck, maps, B + "self_attn.k_proj"),
                vp = lin(ck, maps, B + "self_attn.v_proj"), op = lin(ck, maps, B + "self_attn.o_proj"), ga = lin(ck, maps, B + "mlp.gate_proj"),
                up = lin(ck, maps, B + "mlp.up_proj"), dn = lin(ck, maps, B + "mlp.down_proj");
      Layer &y = layers[static_cast<size_t>(l)];
      if (g_dpo) {
        Layer *z = wave ? &layers1[static_cast<size_t>(l)] : nullptr;
        auto ch = [&](int kind, int base = 0) {
          std::vector<int> v;
          if (const int *o = oc(kind))
            for (int j = 0; j < glimmer::kPfOut; ++j) v.push_back(base + o[j]);
          return v;
        };
        auto both = [&](const std::vector<Part> &ps, int k0, int k1, const std::vector<int> &och, DevMat Layer::*m) {
          std::vector<std::pair<int, DevMat *>> to = {{0, &(y.*m)}};
          if (z) to.emplace_back(1, &(z->*m));
          build_dpo(*stg, ps, k0, k1, och, true, to);
        };
        both({{&qp, 0, qp.n}, {&gp, 0, gp.n}, {&kp, 0, kp.n}, {&vp, 0, vp.n}}, 0, H, ch(0), &Layer::qgkv);
        both({{&op, 0, op.n}}, 0, QN, ch(1), &Layer::o);
        both({{&ga, 0, ic0}, {&up, 0, ic0}}, 0, H, ch(2), &Layer::gu);
        if (split) {
          both({{&ga, i60, I}, {&up, i60, I}}, 0, H, ch(2), &Layer::gub);
          auto c34 = ch(3);
          for (int c : ch(4, kCalCut)) c34.push_back(c);
          both({{&dn, 0, dn.n}}, 0, I, c34, &Layer::dnw);
          y.dn = view_k(y.dnw, 0, i60), y.dnb = view_k(y.dnw, i60, I);
          if (z) {
            z->dn = view_k(z->dnw, 0, i60), z->dnb = view_k(z->dnw, i60, I);
            y.gu1 = z->gub, y.dn1 = z->dnb;
          } else {  // card 1 takes part in the steps only: its columns, no more
            build_dpo(*stg, {{&ga, i60, I}, {&up, i60, I}}, 0, H, {}, false, {{1, &y.gu1}});
            build_dpo(*stg, {{&dn, 0, dn.n}}, i60, I, {}, false, {{1, &y.dn1}});
          }
        } else {
          both({{&dn, 0, dn.n}}, 0, I, ch(3), &Layer::dn);
        }
      } else {
      y.qgkv = build(fab, 0, {{&qp, 0, qp.n}, {&gp, 0, gp.n}, {&kp, 0, kp.n}, {&vp, 0, vp.n}}, 0, H, oc(0));
      y.o = build(fab, 0, {{&op, 0, op.n}}, 0, QN, oc(1));
      y.gu = build(fab, 0, {{&ga, 0, ic0}, {&up, 0, ic0}}, 0, H, oc(2));
      y.dn = build(fab, 0, {{&dn, 0, dn.n}}, 0, ic0, oc(3));
      if (wave) {
        Layer &z = layers1[static_cast<size_t>(l)];
        z.qgkv = build(fab, 1, {{&qp, 0, qp.n}, {&gp, 0, gp.n}, {&kp, 0, kp.n}, {&vp, 0, vp.n}}, 0, H, oc(0));
        z.o = build(fab, 1, {{&op, 0, op.n}}, 0, QN, oc(1));
        z.gu = build(fab, 1, {{&ga, 0, ic0}, {&up, 0, ic0}}, 0, H, oc(2));
        z.dn = build(fab, 1, {{&dn, 0, dn.n}}, 0, ic0, oc(3));
        if (split) {  // the rest, in the pieces the decode split reads
          z.gub = build(fab, 1, {{&ga, i60, I}, {&up, i60, I}}, 0, H, oc(2));
          z.dnb = build(fab, 1, {{&dn, 0, dn.n}}, i60, I, oc(4));
          y.gub = build(fab, 0, {{&ga, i60, I}, {&up, i60, I}}, 0, H, oc(2));
          y.dnb = build(fab, 0, {{&dn, 0, dn.n}}, i60, I, oc(4));
          y.gu1 = z.gub, y.dn1 = z.dnb;
        }
      }
      if (split && !wave) {
        y.gu1 = build(fab, 1, {{&ga, i60, I}, {&up, i60, I}}, 0, H);
        y.dn1 = build(fab, 1, {{&dn, 0, dn.n}}, i60, I);
      }
      }
      float *w = nw.data() + static_cast<size_t>(4 * l) * H;
      norm_to(B + "input_layernorm.weight", 1.f, w);
      norm_to(B + "post_attention_layernorm.weight", 1.f, w + H);
      norm_to(B + "pre_feedforward_layernorm.weight", 1.f, w + 2 * H);
      norm_to(B + "post_feedforward_layernorm.weight", 1.f, w + 3 * H);
      if (l % 13 == 12) std::fprintf(stderr, "  layers %d / %d loaded (%.0f s)\n", l + 1, L, (now_ms() - tl0) / 1e3);
    }
    norm_to(P + "norm.weight", 0.f, nw.data() + static_cast<size_t>(4 * L) * H);
    const Lin head = lin(ck, maps, "lm_head");
    const int V0 = split ? 134656 : V;  // the head rows on the B60 (2 : 1)
    const bool dpo_all = g_dpo;
    if (std::getenv("GLIM_EVAL") || std::getenv("GLIM_HEAD_BF16")) g_dpo = false;  // the loss' head runs on bf16
    const bool dfar = split && !std::getenv("GLIM_NOB50") && g_dpo;  // the B50 scores its rows of the vocabulary for the drafter too
    DevMat hd, hd1, hd2;  // hd2: the B50's rows on the B60 too, when the drafter's head runs whole there
    if (rd_th.joinable()) rd_th.join();
    if (g_dpo) {
      build_dpo(*stg, {{&head, 0, V0}}, 0, H, {}, false, {{0, &hd}});
      std::vector<std::pair<int, DevMat *>> to;
      if (split) to.emplace_back(1, &hd1);
      if (split && !dfdir.empty() && !dfar) to.emplace_back(0, &hd2);
      if (split) build_dpo(*stg, {{&head, V0, V}}, 0, H, {}, false, to);
    } else {
      hd = build(fab, 0, {{&head, 0, V0}}, 0, H);
      if (split) hd1 = build(fab, 1, {{&head, V0, V}}, 0, H);
    }
    g_dpo = dpo_all;
    if (split && !dfdir.empty() && !dfar && !hd2.w) hd2 = build(fab, 0, {{&head, V0, V}}, 0, H);
    emb_th.join();
    stg.reset();
    std::fprintf(stderr, "weights on the cards in %.0f s\n", (now_ms() - tl0) / 1e3);

    // ---- buffers ----
    auto *d_nw = static_cast<float *>(dev0(nw.size() * 4));
    std::vector<float> ab_v, ab_s(static_cast<size_t>(2 * L), 0.f);
    float *d_abv0 = nullptr, *d_abv1 = nullptr;
    if (!ablit_file.empty()) {
      std::ifstream af(ablit_file, std::ios::binary | std::ios::ate);
      if (!af) throw std::runtime_error("cannot open --ablit " + ablit_file);
      const size_t fsz = static_cast<size_t>(af.tellg());
      af.seekg(0);
      uint64_t hlen = 0;
      af.read(reinterpret_cast<char *>(&hlen), 8);
      if (!af || hlen == 0 || 8 + hlen > fsz) throw std::runtime_error("bad safetensors header in " + ablit_file);
      std::string hdr(static_cast<size_t>(hlen), '\0');
      af.read(&hdr[0], static_cast<std::streamsize>(hlen));
      const size_t dbase = 8 + static_cast<size_t>(hlen);
      auto find_f32_offsets = [&](const std::string &key, size_t expected_bytes) -> size_t {
        const std::string pat = "\"" + key + "\":";
        const size_t p0 = hdr.find(pat);
        if (p0 == std::string::npos) throw std::runtime_error("missing key in --ablit: " + key);
        const size_t pd = hdr.find("\"data_offsets\":[", p0);
        const size_t pt = hdr.find("\"F32\"", p0);
        if (pd == std::string::npos || pt == std::string::npos || pt > pd)
          throw std::runtime_error("expected F32 data_offsets for --ablit key: " + key);
        const char *nump = hdr.c_str() + pd + 16;
        char *endp = nullptr;
        const unsigned long long o0 = std::strtoull(nump, &endp, 10);
        if (!endp || *endp != ',') throw std::runtime_error("bad data_offsets start for " + key);
        const unsigned long long o1 = std::strtoull(endp + 1, &endp, 10);
        if (o1 - o0 != expected_bytes || dbase + o1 > fsz) throw std::runtime_error("bad byte length for " + key);
        return static_cast<size_t>(dbase + o0);
      };
      ab_v.resize(static_cast<size_t>(2 * L) * H, 0.f);
      int loaded = 0;
      for (int l = 0; l < L; ++l) {
        for (int knd = 0; knd < 2; ++knd) {
          const std::string pref = "V.layers." + std::to_string(l) + (knd == 0 ? ".attn" : ".mlp");
          const size_t idx = static_cast<size_t>(2 * l + knd);
          const size_t vo = find_f32_offsets(pref + ".V", static_cast<size_t>(H) * 4);
          const size_t so = find_f32_offsets(pref + ".s", 4);
          float *vp = ab_v.data() + idx * H;
          af.seekg(static_cast<std::streamoff>(vo));
          af.read(reinterpret_cast<char *>(vp), static_cast<std::streamsize>(H) * 4);
          double sq = 0.0;
          for (int i = 0; i < H; ++i) sq += static_cast<double>(vp[i]) * vp[i];
          const float invn = sq > 0.0 ? static_cast<float>(1.0 / std::sqrt(sq)) : 0.f;
          for (int i = 0; i < H; ++i) vp[i] *= invn;
          float sv = 0.f;
          af.seekg(static_cast<std::streamoff>(so));
          af.read(reinterpret_cast<char *>(&sv), 4);
          ab_s[idx] = sv * ablit_scale;
          ++loaded;
        }
      }
      d_abv0 = static_cast<float *>(dev0(ab_v.size() * 4));
      q0.memcpy(d_abv0, ab_v.data(), ab_v.size() * 4).wait();
      std::fprintf(stderr, "abliteration loaded: %s (%d vectors, scale=%.3f)\n", ablit_file.c_str(), loaded, ablit_scale);
    }
    auto *res = static_cast<float *>(dev0(static_cast<size_t>(kPf) * H * 4));
    auto *xn = static_cast<bf16 *>(dev0(static_cast<size_t>(kPf) * H * 2));
    auto *xn2 = static_cast<bf16 *>(dev0(static_cast<size_t>(kPf) * H * 2));
    auto *yatt = static_cast<float *>(dev0(static_cast<size_t>(kPf) * NATT * 4));
    auto *ag = static_cast<bf16 *>(dev0(static_cast<size_t>(kPf) * QN * 2));
    auto *oo = static_cast<float *>(dev0(static_cast<size_t>(kPf) * H * 4));
    // in DPAS order the prefill's down is one GEMM: its input whole, [rows][I]; the B50's columns of a step of up to kRowsMax rows lie past the B60's
    const bool dnw = g_dpo && split;
    const size_t hhb_at = static_cast<size_t>(kRowsMax) * ic0;
    auto *hh = static_cast<bf16 *>(dev0(static_cast<size_t>(kPf) * (dnw ? I : ic0) * 2));
    auto *part = static_cast<float *>(dev0(static_cast<size_t>(kPf) * H * 4));
    auto *logits = static_cast<float *>(dev0(static_cast<size_t>(kRowsMax) * V * 4));
    uint8_t *k8w[2] = {nullptr, nullptr};  // a window layer's keys as int8, a block's worth, and their scales
    float *s8w[2] = {nullptr, nullptr};
    auto k8_alloc = [&](int c, int rows) {
      const size_t nt = static_cast<size_t>((WIN + rows) / kTile + 2 + glimmer::kFaPast) * KVH;
      k8w[c] = static_cast<uint8_t *>(fab.alloc(static_cast<size_t>(c), nt * kTile * HD));
      s8w[c] = static_cast<float *>(fab.alloc(static_cast<size_t>(c), nt * kTile * 4));
    };
    k8_alloc(0, kPf);
    auto win_prefill = [&](sycl::queue &q, int c, int R, const float *ya, int pk, const bf16 *qbx, const bf16 *Kl, const bf16 *Vl, bf16 *agx) {
      const int t0 = std::max(0, pk - (WIN - 1)) / kTile, t1 = (pk + R - 1) / kTile;
      glimmer::fa_expand_bf16(q, t0, t1 - t0 + 1, Kl, k8w[c], s8w[c]);
      return glimmer::fa_prefill_win(q, R, ya, pk, WIN, t0 * kTile, qbx, k8w[c], s8w[c], Vl + static_cast<size_t>(t0) * KVH * kTileElems, agx);
    };
    // A global layer's block: the store expanded a piece at a time (K int8, V bf16), once for all its rows, and the rows over it
    struct Over {
      uint8_t *K8 = nullptr;
      float *Sk = nullptr, *acc = nullptr;
      bf16 *V = nullptr;
      int tiles = 0;
    } over[2];
    auto over_alloc = [&](int c, int rows, int keys) {
      if (!kvq4) return;
      Over &v = over[c];
      v.tiles = std::min(32768, (keys + 63) / 64 * 64) / kTile;  // a longer piece is no faster
      auto al = [&](size_t bytes) { return fab.alloc(static_cast<size_t>(c), bytes); };
      const size_t nt = static_cast<size_t>(v.tiles) * KVH, np = static_cast<size_t>(v.tiles + glimmer::kFaPast) * KVH;
      v.K8 = static_cast<uint8_t *>(al(np * kTile * HD)), v.Sk = static_cast<float *>(al(np * kTile * 4)), v.V = static_cast<bf16 *>(al(nt * kTile * HD * 2));
      v.acc = static_cast<float *>(al(glimmer::fa_acc_floats(rows) * 4));
    };
    auto glob_prefill = [&](sycl::queue &q, int c, int R, const float *ya, int pk, const bf16 *qbx, const uint8_t *Kq, const uint8_t *Vq, bf16 *agx) {
      const Over &v = over[c];
      const int te = (pk + R - 1) / kTile + 1;
      for (int t0 = 0; t0 < te; t0 += v.tiles) {
        const int t1 = std::min(te, t0 + v.tiles);
        glimmer::fa_expand_q4(q, t0, t1 - t0, Kq, Vq, v.K8, v.Sk, v.V);
        glimmer::fa_prefill_over(q, R, ya, pk, t0, t1, qbx, v.K8, v.Sk, v.V, agx, v.acc, t0 == 0, t1 == te);
      }
    };
    auto *ascr = static_cast<float *>(dev0(glimmer::attn_decode_scratch_bytes(kRowsMax)));
    const int gmax = std::max(ic0, I - ic0);
    auto *gu = static_cast<float *>(dev0(static_cast<size_t>(g_dpo ? kRowsMax : kPf) * 2 * gmax * 4));
    auto *hhb0 = dnw ? hh + hhb_at : wave && split ? static_cast<bf16 *>(dev0(static_cast<size_t>(kPf) * (I - ic0) * 2)) : nullptr;
    auto *part2_0 = wave && split ? static_cast<float *>(dev0(static_cast<size_t>(dnw ? kRowsMax : kPf) * H * 4)) : nullptr;
    auto *amv = static_cast<float *>(dev0(8192));
    auto *ami = static_cast<int *>(dev0(8192));
    auto *asum = static_cast<float *>(dev0(static_cast<size_t>(kPf) * (I / kGroup) * 16 * 4));
    auto *peer0 = static_cast<sycl::half *>(dev0(static_cast<size_t>(kPf) * H * 2));
    auto *silu = static_cast<float *>(dev0(static_cast<size_t>(k::kSiluTabSize) * 4));
    auto *cs = static_cast<float *>(dev0(static_cast<size_t>(kPf) * 128 * 4));
    ctx = (ctx + 255) / 256 * 256;
    over_alloc(0, kPf, ctx);
    // KV: the 39 window layers keep a sliding buffer of CL positions (slot = position - kbase; kbase is a multiple of 256, so the tiles group as they
    // would from 0: the same bits); the 13 global layers keep the whole context. Per card: the B50 may hold less of it (--ctx1) and joins the prefill
    // up to there.
    int ctxc[2] = {ctx, std::min(ctx, std::max(ctx1, 4096) / 256 * 256)}, CLc[2], keepc[2], kbase[2] = {0, 0};
    auto tile_bytes = [&](int l) -> size_t {
      return (l % 4 != 3 || !kvq4) ? static_cast<size_t>(glimmer::kAttnBf16TileBytes) : static_cast<size_t>(glimmer::kAttnQ4TileBytes);
    };
    CLc[0] = std::min(ctx, std::clamp(std::getenv("GLIM_CL") ? std::atoi(std::getenv("GLIM_CL")) : 16384, 3072, 65536) / 256 * 256);
    CLc[1] = std::min(ctxc[1], std::clamp(std::getenv("GLIM_CL1") ? std::atoi(std::getenv("GLIM_CL1")) : 3072, 3072, 65536) / 256 * 256);
    keepc[0] = WIN + std::clamp(CLc[0] - WIN - 2048, 0, 4096) / 256 * 256, keepc[1] = WIN;
    // one allocation per layer and card (a single one of more than ~1 GB is refused here)
    std::vector<bf16 *> KL[2], VL[2];
    auto kv_alloc = [&](int c, sycl::queue &q, auto &&al) {
      KL[c].resize(static_cast<size_t>(L)), VL[c].resize(static_cast<size_t>(L));
      for (int l = 0; l < L; ++l) {
        const size_t n = static_cast<size_t>(l % 4 != 3 ? CLc[c] : ctxc[c]) / kTile * KVH * tile_bytes(l);
        KL[c][static_cast<size_t>(l)] = static_cast<bf16 *>(al(n)), VL[c][static_cast<size_t>(l)] = static_cast<bf16 *>(al(n));
        q.memset(KL[c][static_cast<size_t>(l)], 0, n);
        q.memset(VL[c][static_cast<size_t>(l)], 0, n);
      }
    };
    auto ktmp_bytes = [&](int c) { return static_cast<size_t>(keepc[c] + 1024) / kTile * KVH * kTileElems * 2; };
    bf16 *ktmp[2] = {static_cast<bf16 *>(dev0(ktmp_bytes(0))), nullptr};
    kv_alloc(0, q0, dev0);
    // the step's attention over the window layers (glimmer_wd) also has their keys as int8, next to K on the B60: current for the positions before
    // k8hi (a step adds its own; -1: a prefill, a move of the buffer or another context came between, and the next step takes the window's from K)
    std::vector<glimmer::WdKv> wkv(static_cast<size_t>(L));
    int k8hi = -1;
    for (int l = 0; l < L; ++l) {
      if (l % 4 == 3) continue;
      const size_t i = static_cast<size_t>(l), nt = static_cast<size_t>(CLc[0]) / kTile * KVH;
      wkv[i] = {KL[0][i], VL[0][i], static_cast<uint8_t *>(dev0(nt * kTile * HD)), static_cast<float *>(dev0(nt * kTile * 4))};
      q0.memset(wkv[i].K8, 0, nt * kTile * HD), q0.memset(wkv[i].Sk, 0, nt * kTile * 4);
    }
    auto *wq8 = static_cast<uint8_t *>(dev0(kRowsMax / 16 * glimmer::kWdQ8));  // the rows' queries, [16 rows]
    auto *wsq = static_cast<float *>(dev0(static_cast<size_t>(kRowsMax) * QH * 4));
    auto *wac = static_cast<int8_t *>(dev0(static_cast<size_t>(kRowsMax) * QN));  // o's input as int8, its scales and sums
    auto *was = static_cast<float *>(dev0(static_cast<size_t>(2 * (QH + 1) * 32) * 4)), *wrs = was + (QH + 1) * 32;
    // room for rows p0.. in card c's window buffers: the last keepc positions move to the front
    auto make_room = [&](int c, sycl::queue &q, int p0, int R) {
      if (p0 + R - kbase[c] <= CLc[c]) return;
      const int nb = std::max(kbase[c], (p0 - keepc[c]) / 256 * 256);
      if (p0 + R - nb > CLc[c]) throw std::runtime_error("the window layers' KV buffer is too small");
      const size_t off = static_cast<size_t>(nb - kbase[c]) / kTile * KVH * kTileElems, n = static_cast<size_t>(std::max(0, std::min(p0, kbase[c] + CLc[c]) - nb) + kTile - 1) / kTile * KVH * kTileElems * 2;  // what the buffer holds: the other card's last block comes after
      for (int l = 0; l < L; ++l) {
        if (l % 4 == 3) continue;
        for (bf16 *b : {KL[c][static_cast<size_t>(l)], VL[c][static_cast<size_t>(l)]}) {
          if (!n) break;
          q.memcpy(ktmp[c], b + off, n);
          q.memcpy(b, ktmp[c], n);
        }
      }
      kbase[c] = nb;
      if (c == 0) k8hi = -1;
    };
    auto *qb = static_cast<bf16 *>(dev0(static_cast<size_t>(kPf + kQPad) * QH * HD * 2));
    q0.memset(qb, 0, static_cast<size_t>(kPf + kQPad) * QH * HD * 2);
    q0.memcpy(d_nw, nw.data(), nw.size() * 4);
    for (void *p : {(void *)xn, (void *)xn2}) q0.memset(p, 0, static_cast<size_t>(kPf) * H * 2);
    q0.memset(ag, 0, static_cast<size_t>(kPf) * QN * 2);
    q0.memset(hh, 0, static_cast<size_t>(kPf) * (dnw ? I : ic0) * 2);
    if (hhb0 && !dnw) q0.memset(hhb0, 0, static_cast<size_t>(kPf) * (I - ic0) * 2);
    k::swiglu_table(q0, silu);
    q0.wait();
    // card 1
    bf16 *x1 = nullptr, *h1 = nullptr;
    float *part1 = nullptr, *silu1 = nullptr, *yh = nullptr, *gu1 = nullptr, *asum1 = nullptr;
    sycl::half *ph1 = nullptr;
    uint32_t *xh = nullptr;
    float *lg1 = nullptr, *amv1 = nullptr;
    int *ami1 = nullptr;
    const size_t SR = wave || g_dpo ? kRowsMax : kPf;
    Mail *mail = nullptr;
    if (split) {
      auto &q1 = fab.compute(1);
      auto dev1 = [&](size_t bytes) { return fab.alloc(1, std::max<size_t>(bytes, 4096)); };
      if (!wave) {  // with --wave, card 1's split scratch reuses wc[1]'s wave buffers (never live together)
        x1 = static_cast<bf16 *>(dev1(SR * H * 2));
        h1 = static_cast<bf16 *>(dev1(SR * (I - i60) * 2));
        part1 = static_cast<float *>(dev1(SR * H * 4));
        gu1 = static_cast<float *>(dev1(SR * 2 * (I - i60) * 4));
        asum1 = static_cast<float *>(dev1(SR * (I / kGroup) * 16 * 4));
        silu1 = static_cast<float *>(dev1(static_cast<size_t>(k::kSiluTabSize) * 4));
        q1.memset(x1, 0, SR * H * 2);
        q1.memset(h1, 0, SR * (I - i60) * 2);
        k::swiglu_table(q1, silu1);
      }
      ph1 = static_cast<sycl::half *>(dev1(SR * H * 2));
      lg1 = static_cast<float *>(dev1(static_cast<size_t>(kRowsMax) * (V - V0) * 4));
      amv1 = static_cast<float *>(dev1(8192));
      ami1 = static_cast<int *>(dev1(8192));
      q1.wait();
      mail = static_cast<Mail *>(fab.alloc_host(4096));
      xh = static_cast<uint32_t *>(fab.alloc_host(static_cast<size_t>(kPf) * H * 2));
      yh = static_cast<float *>(fab.alloc_host(static_cast<size_t>(kPf) * H * 4));
      std::memset(mail, 0, 4096);
    }

    // ---- the DFlash 2 drafter (card 0; with the split, the B50 scores its third of the vocabulary) ----
    const bool df = !dfdir.empty();
    std::unique_ptr<const xenithium::model::Checkpoint> dck;
    std::unique_ptr<const Maps> dmaps;
    std::vector<DLayer> dl(df ? kDL : 0);
    DevMat fca, fcb;
    k::DenseWeights dsel{};
    const bf16 *d_hnorm = nullptr, *d_fnorm = nullptr;
    bf16 *d_cos = nullptr, *d_sin = nullptr, *fdev = nullptr, *fa = nullptr, *fb = nullptr, *dt = nullptr, *dtn = nullptr, *dres = nullptr, *dxn = nullptr,
         *dxc = nullptr, *dmix = nullptr, *dmlp = nullptr, *dhout = nullptr, *dqb = nullptr, *dkb = nullptr, *dvb = nullptr, *dattn = nullptr, *dh = nullptr;
    float *dpart = nullptr, *dpart2 = nullptr, *dykv = nullptr, *dyq = nullptr, *ddyn = nullptr, *dapart = nullptr;
    void *tks0 = nullptr, *tks1 = nullptr;
    int32_t *drec = nullptr;
    const uint16_t *cb_pred = nullptr, *cb_succ = nullptr;
    std::vector<uint16_t> cbp, cbs;  // the selector's codebooks in memory (the walk reads 17 rows of them per draft)
    uint16_t *hembp = nullptr;       // pinned: the block's first input row, the anchor's (the rest are the mask's)
    // the pass on both cards: the MLPs by columns like the target's, the B50 its rows of the head
    const bool dsplit = split && !std::getenv("GLIM_NOB50") && g_dpo;
    const int dic = dsplit ? i60 : I;
    const bool dfatt = a8dec > 0;  // glimmer_da's attention
    int dring = 0;                    // its context's positions
    uint8_t *dq8 = nullptr;           // the block's queries, own keys and values, and o's input as int8
    float *dsq = nullptr, *das = nullptr, *drs = nullptr;
    int8_t *dac = nullptr;
    glimmer::DaKv dblk;
    std::vector<uint16_t> mask_emb(H), hemb(static_cast<size_t>(kRowsMax) * H);
    std::vector<int32_t> hrec(k::kSegRec, 0);
    uint64_t *hkeys = nullptr;  // pinned: the rows' best candidates [B60's, B50's][kRowsMax][16], and the selector's projections [kRowsMax][kDRank]
    float *hhp = nullptr;
    bf16 *dmask = nullptr;      // the mask token's embedding row on the card
    int dcap = 0;
    auto raw_embed = [&](int tok, uint16_t *dst) {  // the target's embedding row as stored (the drafter takes it unnormed)
      const int G = H / kGroup;
      const uint8_t *row = emb.packed + static_cast<size_t>(tok) * (H / 2);
      for (int c = 0; c < H; ++c) {
        const size_t at = static_cast<size_t>(tok) * G + c / kGroup;
        dst[c] = k::bf16_bits((static_cast<float>((row[c / 2] >> (4 * (c & 1))) & 15) + f16(emb.of[at])) * f16(emb.sc[at]));
      }
    };
    if (df) {
      const double td0 = now_ms();
      dck.reset(new xenithium::model::Checkpoint(xenithium::model::Checkpoint::open(dfdir, false)));
      dmaps.reset(new Maps(*dck));
      const auto &dc = *dck;
      const Maps &dm = *dmaps;
      auto dvec = [&](const std::string &name, size_t n) -> const bf16 * {
        auto *p = static_cast<bf16 *>(dev0(n * 2));
        q0.memcpy(p, tensor(dc, dm, name), n * 2).wait();
        return p;
      };
      auto ddense = [&](const std::string &name, int n, int kk) {
        if (dc.at(name).dim(0) != n || dc.at(name).dim(1) != kk) throw std::runtime_error(name + ": shape");
        std::vector<uint16_t> packed(k::dense_packed_elems(n, kk));
        k::pack_dense_bf16(reinterpret_cast<const uint16_t *>(tensor(dc, dm, name)), n, kk, packed.data());
        void *p = dev0(packed.size() * 2);
        q0.memcpy(p, packed.data(), packed.size() * 2).wait();
        k::DenseWeights w;
        w.w = p, w.kind = k::DenseKind::bf16, w.n = n, w.k = kk;
        return w;
      };
      auto ddense8 = [&](const std::string &name, int n, int kk) {  // the same as INT8, a scale per row: half the bytes (only the drafts see it)
        if (dc.at(name).dim(0) != n || dc.at(name).dim(1) != kk) throw std::runtime_error(name + ": shape");
        const uint16_t *b = reinterpret_cast<const uint16_t *>(tensor(dc, dm, name));
        std::vector<int8_t> codes(static_cast<size_t>(n) * kk), packed(k::dense_packed_elems(n, kk));
        std::vector<float> sc(static_cast<size_t>(n));
        par(n, [&](int r0, int r1) {
          std::vector<float> v(static_cast<size_t>(kk));
          for (int r = r0; r < r1; ++r) {
            float mx = 0;
            for (int c = 0; c < kk; ++c) v[static_cast<size_t>(c)] = k::bf16_value(b[static_cast<size_t>(r) * kk + c]), mx = std::max(mx, std::fabs(v[static_cast<size_t>(c)]));
            const float s = mx > 0 ? mx / 127.f : 1.f;
            for (int c = 0; c < kk; ++c) codes[static_cast<size_t>(r) * kk + c] = static_cast<int8_t>(std::lrintf(v[static_cast<size_t>(c)] / s));
            sc[static_cast<size_t>(r)] = s;
          }
        });
        k::pack_dense_i8(codes.data(), n, kk, packed.data());
        void *p = dev0(packed.size()), *ps = dev0(sc.size() * 4);
        q0.memcpy(p, packed.data(), packed.size()), q0.memcpy(ps, sc.data(), sc.size() * 4).wait();
        k::DenseWeights w;
        w.w = p, w.scale = static_cast<const float *>(ps), w.kind = k::DenseKind::i8, w.n = n, w.k = kk;
        return w;
      };
      const bool dense4 = a8dec > 0;
      auto ddense4 = [&](const std::string &name, int n, int kk) {  // the same as W4, a scale and an offset per row and 256 columns: a quarter of the bytes
        if (dc.at(name).dim(0) != n || dc.at(name).dim(1) != kk) throw std::runtime_error(name + ": shape");
        const uint16_t *b = reinterpret_cast<const uint16_t *>(tensor(dc, dm, name));
        const int G = kk / kGroup;
        std::vector<uint8_t> pk(static_cast<size_t>(n) * kk / 2, 0);
        std::vector<uint16_t> sc(static_cast<size_t>(n) * G), of(sc.size());
        auto h16 = [](float x) {
          const _Float16 h = static_cast<_Float16>(x);
          uint16_t bits;
          std::memcpy(&bits, &h, 2);
          return bits;
        };
        par(n, [&](int r0, int r1) {
          float v[kGroup];
          for (int r = r0; r < r1; ++r)
            for (int g = 0; g < G; ++g) {
              float lo = 1e30f, hi = -1e30f;
              for (int c = 0; c < kGroup; ++c) v[c] = k::bf16_value(b[static_cast<size_t>(r) * kk + g * kGroup + c]), lo = std::min(lo, v[c]), hi = std::max(hi, v[c]);
              const size_t at = static_cast<size_t>(r) * G + g;
              double best = 1e300;
              for (int z = 0; z < 9; ++z) {  // the clip of the range with the least squared error
                const float mid = 0.5f * (lo + hi), half = std::max(0.5f * (hi - lo) * (1.f - 0.06f * static_cast<float>(z)), 1e-3f);
                const uint16_t sb = h16(half / 7.5f), ob = h16((mid - half) / f16(sb));
                const float s = f16(sb), o = f16(ob);
                double e = 0;
                for (int c = 0; c < kGroup; ++c) {
                  const float d = (std::clamp(std::rint(v[c] / s - o), 0.f, 15.f) + o) * s - v[c];
                  e += static_cast<double>(d) * d;
                }
                if (e < best) best = e, sc[at] = sb, of[at] = ob;
              }
              const float s = f16(sc[at]), o = f16(of[at]);
              uint8_t *to = pk.data() + static_cast<size_t>(r) * kk / 2 + g * kGroup / 2;
              for (int c = 0; c < kGroup; ++c) to[c / 2] |= static_cast<uint8_t>(static_cast<int>(std::clamp(std::rint(v[c] / s - o), 0.f, 15.f)) << (4 * (c & 1)));
            }
        });
        Lin m;
        m.n = n, m.kdim = kk, m.packed = pk.data(), m.sc = sc.data(), m.of = of.data();
        return build(fab, 0, {{&m, 0, n}}, 0, kk);
      };
      const Lin fc = lin(dc, dm, "fc");
      if (fc.n != H || fc.kdim != 2 * kFH) throw std::runtime_error("dflash: fc shape");
      fca = build(fab, 0, {{&fc, 0, H}}, 0, kFH);
      fcb = build(fab, 0, {{&fc, 0, H}}, kFH, 2 * kFH);
      dsel = ddense("candidate_selector.hidden_projection.weight", kDRank, H);
      d_hnorm = dvec("hidden_norm.weight", H);
      d_fnorm = dvec("norm.weight", H);
      {
        const size_t cbn = static_cast<size_t>(V) * kDRank;
        cbp.resize(cbn), cbs.resize(cbn);
        std::thread t1([&] { std::memcpy(cbp.data(), tensor(dc, dm, "candidate_selector.predecessor_codebook"), cbn * 2); });
        std::memcpy(cbs.data(), tensor(dc, dm, "candidate_selector.successor_codebook"), cbn * 2);
        t1.join();
        cb_pred = cbp.data(), cb_succ = cbs.data();
      }
      const int ring = dring = (WIN + 2 * k::kMaxRows + 127) / 128 * 128;
      const size_t rbytes = static_cast<size_t>(ring) * kDKV * HD * 2;
      for (int l = 0; l < kDL; ++l) {
        const std::string B = "layers." + std::to_string(l) + ".";
        const Lin qp = lin(dc, dm, B + "self_attn.q_proj"), kp = lin(dc, dm, B + "self_attn.k_proj"), vp = lin(dc, dm, B + "self_attn.v_proj"),
                  op = lin(dc, dm, B + "self_attn.o_proj"), ga = lin(dc, dm, B + "mlp.gate_proj"), up = lin(dc, dm, B + "mlp.up_proj"),
                  dn = lin(dc, dm, B + "mlp.down_proj");
        if (qp.n != QN || kp.n != kDKV * HD || vp.n != kDKV * HD || op.kdim != QN || ga.n != I || dn.kdim != I) throw std::runtime_error("dflash: layer shapes");
        DLayer &y = dl[static_cast<size_t>(l)];
        y.q = build(fab, 0, {{&qp, 0, qp.n}}, 0, H);
        y.kv = build(fab, 0, {{&kp, 0, kp.n}, {&vp, 0, vp.n}}, 0, H);
        y.o = build(fab, 0, {{&op, 0, op.n}}, 0, QN);
        y.gu = build(fab, 0, {{&ga, 0, dic}, {&up, 0, dic}}, 0, H);
        y.dn = build(fab, 0, {{&dn, 0, dn.n}}, 0, dic);
        if (dsplit) y.gu1 = build(fab, 1, {{&ga, dic, I}, {&up, dic, I}}, 0, H), y.dn1 = build(fab, 1, {{&dn, 0, dn.n}}, dic, I);
        if (dense4) y.aproj4 = ddense4(B + "attention_conv.kernel_projection.weight", kDPn, H), y.mproj4 = ddense4(B + "mlp_conv.kernel_projection.weight", kDPn, H);
        else y.aproj = ddense8(B + "attention_conv.kernel_projection.weight", kDPn, H), y.mproj = ddense8(B + "mlp_conv.kernel_projection.weight", kDPn, H);
        y.in_ln = dvec(B + "input_layernorm.weight", H);
        y.post_ln = dvec(B + "post_attention_layernorm.weight", H);
        y.qn = dvec(B + "self_attn.q_norm.weight", HD);
        y.kn = dvec(B + "self_attn.k_norm.weight", HD);
        y.abase = dvec(B + "attention_conv.base_kernel", static_cast<size_t>(4) * H);
        y.mbase = dvec(B + "mlp_conv.base_kernel", static_cast<size_t>(4) * H);
        if (dfatt) {
          const size_t nt = static_cast<size_t>(ring) / kTile * kDKV;
          y.cx = {static_cast<uint8_t *>(dev0(nt * 2048)), static_cast<bf16 *>(dev0(nt * 4096)), static_cast<float *>(dev0(nt * 64))};
          q0.memset(y.cx.K8, 0, nt * 2048), q0.memset(y.cx.V, 0, nt * 4096), q0.memset(y.cx.Sk, 0, nt * 64);
          continue;
        }
        y.ring.k = static_cast<bf16 *>(dev0(rbytes));
        y.ring.v = static_cast<bf16 *>(dev0(rbytes));
        y.ring.ring = ring, y.ring.hkv = kDKV;
        q0.memset(y.ring.k, 0, rbytes);
        q0.memset(y.ring.v, 0, rbytes);
      }
      // rope (Qwen3): inv_freq_i = theta^(-2i / 128) in fp32, angle = fp32(pos x inv_freq_i), bf16 cos / sin [positions][64]
      dcap = ctx + 64;
      {
        std::vector<uint16_t> cs2(static_cast<size_t>(dcap) * 64), sn2(cs2.size());
        float inv[64];
        for (int i = 0; i < 64; ++i) inv[i] = static_cast<float>(1.0 / std::pow(500000.0, static_cast<double>(2 * i) / HD));
        for (int p = 0; p < dcap; ++p)
          for (int i = 0; i < 64; ++i) {
            const float a = static_cast<float>(p) * inv[i];
            cs2[static_cast<size_t>(p) * 64 + i] = k::bf16_bits(static_cast<float>(std::cos(static_cast<double>(a))));
            sn2[static_cast<size_t>(p) * 64 + i] = k::bf16_bits(static_cast<float>(std::sin(static_cast<double>(a))));
          }
        d_cos = static_cast<bf16 *>(dev0(cs2.size() * 2));
        d_sin = static_cast<bf16 *>(dev0(sn2.size() * 2));
        for (auto &y : dl) y.nm = {y.qn, y.kn, d_cos, d_sin};
        q0.memcpy(d_cos, cs2.data(), cs2.size() * 2);
        q0.memcpy(d_sin, sn2.data(), sn2.size() * 2).wait();
      }
      const size_t R = 64, P = kPf;
      auto zb = [&](size_t elems) {
        auto *p = static_cast<bf16 *>(dev0(elems * 2));
        q0.memset(p, 0, elems * 2);
        return p;
      };
      auto zf = [&](size_t elems) { return static_cast<float *>(dev0(elems * 4)); };
      fdev = zb(P * 5 * H), fa = zb(P * kFH), fb = zb(P * kFH), dt = zb(P * H), dtn = zb(P * H);
      dres = zb(R * H), dxn = zb(R * H), dxc = zb(R * H), dmix = zb(R * H), dmlp = zb(R * H), dhout = zb(R * H);
      dqb = zb(R * QN), dkb = zb(R * kDKV * HD), dvb = zb(R * kDKV * HD), dattn = zb(R * QN), dh = zb(R * I);
      dpart = zf(P * H), dpart2 = zf(P * H), dykv = zf(P * 2 * kDKV * HD), dyq = zf(R * QN), ddyn = zf(R * kDPn);
      if (dfatt) {
        dapart = zf(glimmer::da_part_floats());
        dq8 = static_cast<uint8_t *>(dev0(glimmer::kDaQ8)), dsq = zf(QH * 16);
        dblk = {static_cast<uint8_t *>(dev0(kDKV * 2048)), static_cast<bf16 *>(dev0(kDKV * 4096)), zf(kDKV * 16)};
        dac = static_cast<int8_t *>(dev0(static_cast<size_t>(16) * QN)), das = zf(2 * (QH + 1) * 32), drs = das + (QH + 1) * 32;
      } else {
        dapart = zf(k::df_attn_part_floats(static_cast<int>(R), 1, QH, WIN));
      }
      hkeys = static_cast<uint64_t *>(fab.alloc_host(static_cast<size_t>(2) * kRowsMax * k::kDfTopK * 8));
      hhp = static_cast<float *>(fab.alloc_host(static_cast<size_t>(kRowsMax) * kDRank * 4));
      dmask = zb(H);
      tks0 = dev0(k::df_topk_scratch_bytes(V0));
      drec = static_cast<int32_t *>(dev0(static_cast<size_t>(k::kMaxSegs) * k::kSegRec * 4));
      q0.memset(drec, 0, static_cast<size_t>(k::kMaxSegs) * k::kSegRec * 4);
      if (split) tks1 = fab.alloc(1, k::df_topk_scratch_bytes(V - V0));
      q0.wait();
      raw_embed(201818, mask_emb.data());  // dflash_config.mask_token_id
      hembp = static_cast<uint16_t *>(fab.alloc_host(static_cast<size_t>(H) * 2));
      q0.memcpy(dmask, mask_emb.data(), static_cast<size_t>(H) * 2).wait();
      std::fprintf(stderr, "drafter on the B60 in %.0f s (block %d rows)\n", (now_ms() - td0) / 1e3, dfB);
    }

    std::vector<bf16 *> Kt(df && dtree > 0 ? L : 0, nullptr), Vt(df && dtree > 0 ? L : 0, nullptr);
    bf16 *ftmp = df && dtree > 0 ? static_cast<bf16 *>(dev0(static_cast<size_t>(16) * 5 * H * 2)) : nullptr;
    if (df && dtree > 0) {
      const size_t tb_tree = static_cast<size_t>(glimmer::kSideRows) * glimmer::kSideTiles * KVH * kTileElems * 2;
      for (int l = 0; l < L; ++l) {
        Kt[static_cast<size_t>(l)] = static_cast<bf16 *>(dev0(tb_tree));
        Vt[static_cast<size_t>(l)] = static_cast<bf16 *>(dev0(tb_tree));
      }
    }
    // the drafter's context is the last WIN positions: a fixed circular ring in host RAM kept current across prefill AND decode
    int nP = static_cast<int>(toks.size()), fbase = std::max(0, nP - WIN);
    int fvalid = fbase, pstart = 0, have1 = 0, hf_lo = 0, hf_hi = 0;  // the drafter's first context position; prefill start; B50 coverage; ring range [hf_lo, hf_hi)
    bool b50ok = true, pv_ok = false;
    std::vector<int> prev;
    std::vector<uint8_t> xbuf;
    std::vector<uint16_t> hfeat(df ? static_cast<size_t>(WIN) * 5 * H : 0);
    std::atomic<int> hf_hi_a{0};
    auto stash = [&](sycl::queue &q, const bf16 *f, int p0, int R, int min_pos) {
      const int a = std::max(p0, min_pos), b = p0 + R;
      if (!df || b <= a) return;
      int cur = a;
      while (cur < b) {
        const int slot = cur % WIN;
        const int take = std::min(b - cur, WIN - slot);
        q.memcpy(hfeat.data() + static_cast<size_t>(slot) * 5 * H, f + static_cast<size_t>(cur - p0) * 5 * H, static_cast<size_t>(take) * 5 * H * 2).wait();
        cur += take;
      }
      int prev_hi = hf_hi_a.load(std::memory_order_relaxed);
      while (b > prev_hi && !hf_hi_a.compare_exchange_weak(prev_hi, b, std::memory_order_relaxed)) {}
    };

    std::fprintf(stderr, "ctx B60=%d (local %d) | B50=%d (local %d) | global KV=%s\n", ctxc[0], CLc[0], ctxc[1], CLc[1], kvq4 ? "fractional_q4 g32" : "bf16");
    if (a8dec > 0) {
      k::w4a8_rows_reserve(q0, I);
      if (split || wave) k::w4a8_rows_reserve(fab.compute(1), I);
    }
    // ---- one step ----
    std::vector<float> e(static_cast<size_t>(kPf) * H), csh(static_cast<size_t>(kPf) * 128);
    uint32_t seq = 0;
    const bool prof = std::getenv("GLIM_PROF") != nullptr;
    const bool head16 = std::getenv("GLIM_HEAD_BF16") != nullptr;  // the target's head on bf16 activations
    const bool nob50 = std::getenv("GLIM_NOB50") != nullptr;  // bench: the B60's share alone (wrong text, its timing)
    double pt[8]{}, pb[5]{};
    double pl = 0;
    auto PF = [&](int i) {
      if (!prof) return;
      q0.wait();
      const double n = now_ms();
      if (pl > 0) pt[i] += n - pl;
      pl = n;
    };
    // INT8 activations on the step's GEMMs, the target's and the drafter's (--a8dec N: steps of >= N rows)
    auto a8step = [&](int R) { return a8dec > 0 && R >= a8dec && R <= kRowsMax; };
    // The prefill's own GEMMs: quantize once, then offsets and swiglu inside the GEMM's one launch.
    struct PfScratch {
      int8_t *codes = nullptr;
      float *scl = nullptr, *sums = nullptr;
      bf16 *ao = nullptr, *sb = nullptr;
    } pfs[2];
    auto pf_ok = [&](int R, const DevMat &d) { return a8 && R > kRowsMax && d.kk % 256 == 0 && d.n % 32 == 0; };
    if (a8 && batch > kRowsMax)  // both here: the two cards' threads must not allocate at once
      for (int c = 0; c < (wave ? 2 : 1); ++c) {
        auto &s = pfs[c];
        const size_t rows = static_cast<size_t>(glimmer::pf_lds(c ? std::max(wave, 64) : kPf)), km = static_cast<size_t>(std::max(I, H));
        s.codes = static_cast<int8_t *>(fab.alloc(static_cast<size_t>(c), rows * km));
        s.scl = static_cast<float *>(fab.alloc(static_cast<size_t>(c), rows * (km / 128) * 4));
        s.ao = static_cast<bf16 *>(fab.alloc(static_cast<size_t>(c), rows * glimmer::kPfOut * 2 * 2));
        s.sums = static_cast<float *>(fab.alloc(static_cast<size_t>(c), rows * (km / 256) * 4));
        const size_t sbb = glimmer::pf_sb_bytes(static_cast<int>(rows), static_cast<int>(km + 255) / 256 * 256);
        s.sb = static_cast<bf16 *>(fab.alloc(static_cast<size_t>(c), sbb));
        fab.compute(static_cast<size_t>(c)).memset(s.sb, 0, sbb);  // groups past a matrix' last one: finite, their weights are 0
      }
    // scales of A per 256 k; down (its input has no fixed outliers) and the drafter's fc: per 128
    auto pf_sg = [](const DevMat &d) { return d.kk != QN && d.kk != H ? 2 : 1; };
    auto pf_q = [&](sycl::queue &q, int R, const bf16 *a, const DevMat &d) {
      const auto &s = pfs[&q == &q0 ? 0 : 1];
      const bool o = d.ow != nullptr;
      glimmer::pf_quant(q, R, d.kk, a, s.codes, s.scl, d.so ? nullptr : s.sums, pf_sg(d), o ? d.omask : nullptr, d.so ? s.sb : nullptr);
      for (int z = 0; o && z < d.nout; ++z) glimmer::pf_outliers(q, R, d.kk, a, d.och + z * glimmer::kPfOut, s.ao + static_cast<size_t>(z) * glimmer::pf_lds(R) * glimmer::kPfOut);
    };
    auto pf_g = [&](sycl::queue &q, int R, const DevMat &d, float *c, bf16 *h, int ldh = 0) {
      const auto &s = pfs[&q == &q0 ? 0 : 1];
      if (d.dpo && !d.so) throw std::runtime_error("pf_g: a view");
      if (d.dpo) glimmer::pf_gemm_direct(q, R, d.n, d.kk, s.codes, s.scl, s.sb, d.w, d.s, d.so, c, h, pf_sg(d), d.ow, s.ao, &q == &q0 ? 1 : 0, d.nout, ldh);
      else glimmer::pf_gemm(q, R, d.n, d.kk, s.codes, s.scl, s.sums, d.w, d.s, d.o, c, h, pf_sg(d), d.ow, s.ao);
    };
    // one Linear on R rows: the step GEMMs to 32 rows, else the many-row GEMM + the offsets' term
    auto mm = [&](sycl::queue &q, int R, const bf16 *a, const DevMat &d, float *c, float *as) {
      if (pf_ok(R, d)) {
        pf_q(q, R, a, d);
        pf_g(q, R, d, c, nullptr);
        return;
      }
      if (a8step(R)) {
        r8_mma(q, R, a, d, c);
        return;
      }
      if (R <= kRowsMax) {
        k::w4a16_gemm_rows(q, R, a, d.w, d.s, c, d.n, d.kk);
        return;
      }
      if (d.dpo) throw std::runtime_error("a matrix in DPAS order outside the INT8 kernels");
      rowsum(q, R, a, d.kk, as);
      k::w4a16_gemm_pf(q, R, a, d.kk, d.w, d.s128, c, d.n, d.n, d.kk, -1);
      bias_add(q, R, c, d.n, as, d.kk / kGroup, d.s, d.o);
    };
    auto glu = [&](sycl::queue &q, int R, const bf16 *a, const DevMat &d, const float *tab, float *g2, bf16 *h, float *as) {
      if (pf_ok(R, d)) {
        pf_q(q, R, a, d);
        pf_g(q, R, d, nullptr, h);
        return;
      }
      if (a8step(R)) {
        r8_glua(q, R, a, d, tab, h);
        return;
      }
      if (R <= kRowsMax) {
        k::w4a16_gemm_rows_swiglu(q, R, a, d.w, d.s, tab, h, d.n / 2, d.kk);
        return;
      }
      mm(q, R, a, d, g2, as);
      swiglu_rows(q, R, g2, d.n / 2, h);
    };
    // The request's images: n positions from pos on whose vectors (n x H) come from the image encoder instead of the embedding table.
    // In toks they have ids >= V made of the image's hash and the row, so the kept context is reused only under the same image.
    struct Img {
      int pos, n;
      uint64_t hash;
      std::vector<float> rows;
    };
    std::vector<Img> imgs;
    auto img_id = [&](uint64_t h, int i) {
      uint64_t x = h + 0x9E3779B97F4A7C15ull * static_cast<uint64_t>(i + 1);
      x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull, x = (x ^ (x >> 27)) * 0x94D049BB133111EBull, x ^= x >> 31;
      return V + static_cast<int>(x % static_cast<uint64_t>(0x7FFFFFFF - V));
    };
    auto img_row = [&](int p) -> const float * {
      for (const Img &g : imgs)
        if (p >= g.pos && p < g.pos + g.n && !g.rows.empty()) return g.rows.data() + static_cast<size_t>(p - g.pos) * H;
      throw std::runtime_error("an image position without its vectors");
    };
    double rope_f[64];
    for (int i = 0; i < 64; ++i) rope_f[i] = std::pow(500000.0, -static_cast<double>(i) / 64.0);
    auto rope_row = [&](int p, float *o) {
      for (int i = 0; i < 64; ++i) {
        const double a = p * rope_f[i];
        o[i] = static_cast<float>(std::cos(a)), o[64 + i] = static_cast<float>(std::sin(a));
      }
    };
    auto img_embed = [&](int p, float *er) {  // an image position's vector, normalised as the table's rows
      std::copy_n(img_row(p), H, er);
      double ss = 0;
      for (int c = 0; c < H; ++c) ss += static_cast<double>(er[c]) * er[c];
      const float r = 1.f / std::sqrt(static_cast<float>(ss / H) + kEps);
      for (int c = 0; c < H; ++c) er[c] *= r;
    };
    auto embed = [&](const int *tk, int R, int p0, std::vector<float> &e, std::vector<float> &csh, const int *depth = nullptr) {
      const int G = H / kGroup;
      for (int rr = 0; rr < R; ++rr) {
        const int tok = tk[rr];
        float *er = e.data() + static_cast<size_t>(rr) * H;
        if (tok >= V) {
          img_embed(p0 + rr, er);
        } else {
          const float r = emb_r[static_cast<size_t>(tok)];
          for (int g = 0; g < G; ++g) {
            const uint8_t *row = emb.packed + static_cast<size_t>(tok) * (H / 2) + static_cast<size_t>(g) * 128;
            const float o = f16(emb.of[static_cast<size_t>(tok) * G + g]), s = f16(emb.sc[static_cast<size_t>(tok) * G + g]);
            float *d = er + g * kGroup, tv[16];
            for (int q = 0; q < 16; ++q) tv[q] = (static_cast<float>(q) + o) * s, tv[q] *= r;
            for (int i = 0; i < 128; ++i) d[2 * i] = tv[row[i] & 15], d[2 * i + 1] = tv[row[i] >> 4];
          }
        }
        rope_row(p0 + (depth ? depth[rr] : rr), csh.data() + static_cast<size_t>(rr) * 128);
      }
    };
    // glimmer_nx's norms: a step's int8 rows on each card, and what crosses in host memory
    const bool nxon = a8dec > 0;
    struct NxRows {
      uint8_t *c = nullptr;
      float *a = nullptr, *r = nullptr;
      uint32_t *count = nullptr;
    } nxr[2];
    uint8_t *nin = nullptr;
    uint32_t *hbest = nullptr;
    int *brh = nullptr;
    if (nxon) {
      for (int c = 0; c < (split && !nob50 ? 2 : 1); ++c) {
        constexpr size_t ns = static_cast<size_t>(glimmer::kNxG + 1) * 32;
        nxr[c].c = static_cast<uint8_t *>(fab.alloc(static_cast<size_t>(c), static_cast<size_t>(kRowsMax) * H));
        nxr[c].a = static_cast<float *>(fab.alloc(static_cast<size_t>(c), 2 * ns * 4)), nxr[c].r = nxr[c].a + ns;
        nxr[c].count = static_cast<uint32_t *>(fab.alloc(static_cast<size_t>(c), 64));
        fab.compute(static_cast<size_t>(c)).memset(nxr[c].count, 0, 64).wait();
      }
      nin = static_cast<uint8_t *>(fab.alloc_host(static_cast<size_t>(kRowsMax) * glimmer::kNxIn));
      hbest = static_cast<uint32_t *>(fab.alloc_host(static_cast<size_t>(2 * kRowsMax) * 64));
      brh = static_cast<int *>(fab.alloc_host(sizeof(int) * glimmer::kBranchInts));
    }
    std::vector<float> hmv(4096);
    std::vector<int> hmi(4096);
    // The tiles each small kernel asks into the L2 for the GEMM after it: o's by kvq, decode and merge, gate|up's by norm1, the next qgkv's by norm2;
    // the B50's gate|up's while it waits
    struct L2Ask {
      int kvq, dec, mrg, n1, n2, b50, wait, pace;
    } l2big{0, 0, 0, 0, 50, 150, 0, 0}, l2few{0, 60, 40, 20, 50, 150, 0, 800}, l2 = l2big;  // the step's: with few rows the small kernels leave the memory free
    auto late = [&](glimmer::Ahead a) { a.wait = static_cast<uint32_t>(l2.wait), a.pace = static_cast<uint32_t>(l2.pace); return a; };
    // the argmax of R rows, on the cards; with the split, the B50 takes a third of the head rows
    auto head_of = [&](const bf16 *rowp, int R, int *preds, bool nxd = false) {
      sycl::event e1;
      if (nxd) {  // the last norm left the rows as int8 here and sent them
        if (split) {
          auto &q1 = fab.compute(1);
          tl(q1, "recv", glimmer::nx_recv(q1, R, reinterpret_cast<const uint8_t *>(xh), nxr[1].c, nxr[1].a, nxr[1].r, &mail->req, &mail->err, seq));
          r8_mm(q1, R, nxr[1].c, nxr[1].a, nxr[1].r, hd1, lg1);
          e1 = tl(q1, "argmax", glimmer::nx_argmax(q1, lg1, V - V0, R, V - V0, V0, hbest + kRowsMax * 16));
        }
        r8_mm(q0, R, nxr[0].c, nxr[0].a, nxr[0].r, hd, logits, l2.n2);
        tl(q0, "argmax", glimmer::nx_argmax(q0, logits, V0, R, V0, 0, hbest)).wait();
        if (split) e1.wait();
        for (int r = 0; r < R; ++r) {
          const uint32_t *a = hbest + r * 16, *b = a + kRowsMax * 16;
          const float av = sycl::bit_cast<float>(a[0]), bv = sycl::bit_cast<float>(b[0]);
          const int ai = static_cast<int>(a[1]), bi = split ? static_cast<int>(b[1]) : -1;
          preds[r] = bi >= 0 && (ai < 0 || bv > av) ? bi : ai;
          if (preds[r] < 0) {
            std::fprintf(stderr, "ERROR: head_of returned -1 (NaN logits) row=%d R=%d\n", r, R);
            std::_Exit(4);
          }
        }
        return;
      }
      const size_t nb = static_cast<size_t>(R) * 64 * 4;
      const bool h_a8 = a8step(R) && !head16;
      if (split) {
        auto &q1 = fab.compute(1);
        ++seq;
        send_words(q0, reinterpret_cast<const uint32_t *>(rowp), R * H / 2, xh, &mail->req, seq);
        recv_words(q1, xh, R * H / 2, reinterpret_cast<uint32_t *>(x1), &mail->req, &mail->err, seq);
        if (h_a8) r8_mma(q1, R, x1, hd1, lg1);
        else k::w4a16_gemm_rows(q1, R, x1, hd1.w, hd1.s, lg1, V - V0, H);
        amax(q1, lg1, V - V0, R, amv1, ami1);
        q1.memcpy(hmv.data() + 2048, amv1, nb);
        e1 = q1.memcpy(hmi.data() + 2048, ami1, nb);
      }
      if (h_a8) r8_mma(q0, R, rowp, hd, logits);
      else k::w4a16_gemm_rows(q0, R, rowp, hd.w, hd.s, logits, V0, H);
      PF(6);
      amax(q0, logits, V0, R, amv, ami);
      q0.memcpy(hmv.data(), amv, nb);
      q0.memcpy(hmi.data(), ami, nb).wait();
      if (split) e1.wait();
      for (int r = 0; r < R; ++r) {
        int best = -1;
        float bv = -3.0e38f;
        for (int i = 0; i < (split ? 128 : 64); ++i) {
          const size_t at = (i >= 64 ? 2048 - 64 : 0) + static_cast<size_t>(r) * 64 + i;
          const int j = hmi[at] + (i >= 64 ? V0 : 0);
          const float v = hmv[at];
          if (v > bv || (v == bv && j < best)) bv = v, best = j;
        }
        preds[r] = best;
        if (best < 0) {
          std::fprintf(stderr, "ERROR: head_of returned -1 (NaN logits) row=%d R=%d\n", r, R);
          std::_Exit(4);
        }
      }
    };
    auto head1 = [&](const bf16 *rowp) {
      int b = 0;
      head_of(rowp, 1, &b);
      return b;
    };
    // ---- the drafter's passes ----
    double df_ms = 0, dsub_ms = 0;  // dsub: the host's part of a pass (the launches submitted)
    int df_passes = 0;
    const k::DfRope drope{d_cos, d_sin, dcap};
    auto bfr = [](float v) { return k::bf16_value(k::bf16_bits(v)); };
    constexpr int kSclWords = 2 * (H / 128 + 1) * 32;  // [k / 128 + 1][32] scales, then the sums (w4a8_rows_quant_frac's layout), a multiple of 64
    uint32_t *cl1 = split && !nob50 ? static_cast<uint32_t *>(fab.alloc(1, (static_cast<size_t>(kRowsMax) * H / 4 + kSclWords + 64) * 4)) : nullptr;  // int8 rows that crossed
    // rc verified rows (their features in fdev rows 0..) into the rings, at the record's context position
    auto df_ctx = [&](int rc) {
      tln("Dctx");
      tl(q0, "halves", feat_halves(q0, rc, fdev, fa, fb));
      mm(q0, rc, fa, fca, dpart, asum);
      mm(q0, rc, fb, fcb, dpart2, asum);
      tl(q0, "add", add_f(q0, static_cast<size_t>(rc) * H, dpart, dpart2));
      tl(q0, "to_bf", to_bf(q0, static_cast<size_t>(rc) * H, dpart, dt));
      tl(q0, "norm", k::rms_norm_plain(q0, rc, H, dt, nullptr, d_hnorm, kEps, dtn));
      for (int l = 0; l < kDL; ++l) {
        const DLayer &y = dl[static_cast<size_t>(l)];
        mm(q0, rc, dtn, y.kv, dykv, asum);
        if (dfatt) tl(q0, "prep", glimmer::da_put(q0, rc, dykv, hrec[k::kDfRecCtx], dring, y.nm, y.cx));
        else tl(q0, "prep", k::df_prep(q0, rc, rc, drec, QH, kDKV, nullptr, dykv, y.qn, y.kn, kEps, drope, nullptr, nullptr, nullptr, y.ring));
      }
    };
    // A block [anchor, mask x (B - 1)] at positions s..: its drafts (returned count; conf = each one's probability among its
    // row's 16 candidates). rc > 0: the last step's verified rows (first at position cp0) join the context first. B < 2:
    // context only.
    double dpf[10]{};
    double dpl = 0;
    auto DP = [&](int i) {
      if (!prof) return;
      q0.wait();
      const double n = now_ms();
      dpf[i] += n - dpl;
      dpl = n;
    };
    // The nodes of a draft tree, the most probable first (a node after its parent; 0 = the anchor)
    struct Picks {
      int n = 0, tok[16]{}, parent[16]{}, depth[16]{};
      double p[16]{};
    };
    const double dtemp = std::getenv("GLIM_DTEMP") ? std::atof(std::getenv("GLIM_DTEMP")) : 0.6;  // the drafter is a little too sure of itself
    auto df_draft = [&](int anchor, int s, int B, int rc, int cp0, int *drafts, float *conf,
                        Picks *tr = nullptr) {
      const double td = now_ms();
      dpl = td;
      hrec[k::kDfRecStart] = s, hrec[k::kDfRecCtx] = cp0, hrec[k::kDfRecSlot] = 0;
      q0.memcpy(drec, hrec.data(), static_cast<size_t>(k::kSegRec) * 4);
      if (rc > 0) df_ctx(rc);
      DP(0);
      if (B < 2) {
        q0.wait();
        df_ms += now_ms() - td;
        return 0;
      }
      raw_embed(anchor, hembp);
      block_rows(q0, B, reinterpret_cast<const bf16 *>(hembp), dmask, dres);
      DP(1);
      const size_t bh = static_cast<size_t>(B) * H;
      auto dense = [&](const k::DenseWeights &w, const DevMat &w4) {  // dxn -> the convolutions' kernels
        if (!w4.w) {
          tl(q0, "dense", k::dense_gemm(q0, B, dxn, w, ddyn));
          return;
        }
        int8_t *qc = nullptr;
        float *qas = nullptr, *qrs = nullptr;
        tl(q0, "quant", k::w4a8_rows_quant_frac(q0, B, dxn, H, &qc, &qas, &qrs));
        r8_mm(q0, B, reinterpret_cast<const uint8_t *>(qc), qas, qrs, w4, ddyn);
      };
      auto *hx = reinterpret_cast<uint8_t *>(xh), *hy = reinterpret_cast<uint8_t *>(yh);
      for (int l = 0; l < kDL; ++l) {
        const DLayer &y = dl[static_cast<size_t>(l)];
        // attention sublayer: norm, the convolution's first side, q | k | v, the block over [ring | block], o, the second side
        tln("D");
        tl(q0, "norm", k::rms_norm_plain(q0, B, H, dres, l > 0 ? dmlp : nullptr, y.in_ln, kEps, dxn));
        dense(y.aproj, y.aproj4);
        tl(q0, "conv0", k::df_conv(q0, B, B, H, 16, dxn, ddyn, kDPn, 0, y.abase, dxc));
        DP(2);
        if (a8step(B)) {
          int8_t *qc = nullptr;
          float *qas = nullptr, *qrs = nullptr;
          tln("Dqkv");
          tl(q0, "quant", k::w4a8_rows_quant_frac(q0, B, dxc, H, &qc, &qas, &qrs));
          r8_mm(q0, B, reinterpret_cast<const uint8_t *>(qc), qas, qrs, y.q, dyq);
          r8_mm(q0, B, reinterpret_cast<const uint8_t *>(qc), qas, qrs, y.kv, dykv);
        } else {
          mm(q0, B, dxc, y.q, dyq, asum);
          mm(q0, B, dxc, y.kv, dykv, asum);
        }
        DP(3);
        tln("D");
        if (dfatt) {
          tl(q0, "prep", glimmer::da_kvq(q0, B, dyq, dykv, s, y.nm, dq8, dsq, dblk));
          tl(q0, "attn", glimmer::da_decode(q0, B, s, WIN, dring, dq8, dsq, y.cx, dblk, dapart));
          tl(q0, "merge", glimmer::da_merge(q0, B, glimmer::da_splits(q0, s, WIN), dapart, dac, das, drs));
          DP(4);
          tln("Do");
          r8_mm(q0, B, reinterpret_cast<const uint8_t *>(dac), das, drs, y.o, dpart);
        } else {
          tl(q0, "prep", k::df_prep(q0, B, B, drec, QH, kDKV, dyq, dykv, y.qn, y.kn, kEps, drope, dqb, dkb, dvb, y.ring));
          tl(q0, "attn", k::df_attn(q0, B, B, drec, QH, kDKV, dqb, dkb, dvb, y.ring, WIN, dapart, dattn, false));
          DP(4);
          tln("Do");
          mm(q0, B, dattn, y.o, dpart, asum);
        }
        DP(3);
        tln("D");
        tl(q0, "to_bf", to_bf(q0, bh, dpart, dmix));
        tl(q0, "conv1", k::df_conv(q0, B, B, H, 16, dmix, ddyn, kDPn, 1, y.abase + 2 * H, dxc));
        DP(2);
        // MLP sublayer
        tl(q0, "norm", k::rms_norm_plain(q0, B, H, dres, dxc, y.post_ln, kEps, dxn));
        dense(y.mproj, y.mproj4);
        tl(q0, "conv0", k::df_conv(q0, B, B, H, 16, dxn, ddyn, kDPn, 0, y.mbase, dxc));
        DP(2);
        tln("Dglu");
        if (dsplit) {  // by columns on both cards, as the target's
          auto &q1 = fab.compute(1);
          ++seq;
          tl(q0, "quant+send", glimmer::nx_quant(q0, B, dxc, nxr[0].c, nxr[0].a, nxr[0].r, {hx, &mail->req, nxr[0].count, seq}));
          if (l2.b50) tl(q1, "ahead", glimmer::nx_ahead(q1, ahead_dm(y.gu1, 2, 0, l2.b50)));
          tl(q1, "recv", glimmer::nx_recv(q1, B, hx, nxr[1].c, nxr[1].a, nxr[1].r, &mail->req, &mail->err, seq));
          r8_glu(q1, B, nxr[1].c, nxr[1].a, nxr[1].r, y.gu1, silu1, h1, l2.b50);
          tln("Ddown");
          int8_t *cd = nullptr;
          float *as = nullptr, *rs = nullptr;
          tl(q1, "quant", k::w4a8_rows_quant_frac(q1, B, h1, y.dn1.kk, &cd, &as, &rs));
          tl(q1, "gemm+send", glimmer::rows_mm_host8(q1, B, reinterpret_cast<const uint8_t *>(cd), as, rs, y.dn1.w, y.dn1.s, y.dn1.o, hy, glimmer::kNxPart, &mail->done, seq, nxr[1].count, y.dn1.n, y.dn1.kk));
          tln("Dglu");
          r8_glu(q0, B, nxr[0].c, nxr[0].a, nxr[0].r, y.gu, silu, dh);
        } else {
          glu(q0, B, dxc, y.gu, silu, gu, dh, asum);
        }
        tln("Ddown");
        mm(q0, B, dh, y.dn, dpart, asum);
        tln("D");
        DP(5);
        if (dsplit) tl(q0, "sum", glimmer::nx_sum(q0, B, dpart, dmix, {hy, &mail->done, &mail->err, seq}));
        else tl(q0, "to_bf", to_bf(q0, bh, dpart, dmix));
        tl(q0, "conv1", k::df_conv(q0, B, B, H, 16, dmix, ddyn, kDPn, 1, y.mbase + 2 * H, dmlp));
        DP(2);
      }
      tl(q0, "norm", k::rms_norm_plain(q0, B, H, dres, dmlp, d_fnorm, kEps, dhout));
      tln("Dhead");
      // the target's lm_head on the block, the 16 best per row (each card its rows of the vocabulary), the selector's projection
      sycl::event e1;
      int8_t *dqc = nullptr;
      float *dqas = nullptr, *dqrs = nullptr;
      tl(q0, "quant", k::w4a8_rows_quant_frac(q0, B, dhout, H, &dqc, &dqas, &dqrs));
      auto hmm = [&](const DevMat &d, float *c) { r8_mm(q0, B, reinterpret_cast<const uint8_t *>(dqc), dqas, dqrs, d, c); };
      auto top = [&](sycl::queue &q, const float *lg, int n, int base, void *scr, uint64_t *to) {
        return tl(q, "topk", glimmer::df_top16(q, lg, n, B, n, base, static_cast<uint16_t *>(scr), to));
      };
      uint64_t *hk1 = hkeys + static_cast<size_t>(kRowsMax) * k::kDfTopK;
      if (dfar) {
        auto &q1 = fab.compute(1);
        const int nc = B * H / 4;
        ++seq;
        send_two(q0, reinterpret_cast<const uint32_t *>(dqc), nc, reinterpret_cast<const uint32_t *>(dqas), kSclWords, xh, &mail->req, seq);
        recv_words(q1, xh, nc + kSclWords, cl1, &mail->req, &mail->err, seq);
        const float *s1 = reinterpret_cast<const float *>(cl1 + nc);
        r8_mm(q1, B, reinterpret_cast<const uint8_t *>(cl1), s1, s1 + (dqrs - dqas), hd1, lg1);
        e1 = top(q1, lg1, V - V0, V0, tks1, hk1);
      } else if (split) {  // the head's other rows, here
        float *lg2 = logits + static_cast<size_t>(kRowsMax) * V0;
        hmm(hd2, lg2);
        e1 = top(q0, lg2, V - V0, V0, tks0, hk1);
      }
      hmm(hd, logits);
      DP(6);
      top(q0, logits, V0, 0, tks0, hkeys);
      DP(7);
      auto e0 = tl(q0, "sel", k::dense_gemm(q0, B, dhout, dsel, hhp));
      tln("");
      dsub_ms += now_ms() - td;
      e0.wait();
      if (split) e1.wait();
      static const bool tld = g_tlon && std::atoi(std::getenv("GLIM_TL")) < 0;  // GLIM_TL=-1: the drafter's passes
      if (tld) tl_done(B);
      DP(8);
      auto tok_of = [](uint64_t key) { return static_cast<int>(k::df_key_index(key)); };
      auto bfv = [](uint16_t b) {
        const uint32_t u32 = static_cast<uint32_t>(b) << 16;
        float fv;
        std::memcpy(&fv, &u32, 4);
        return fv;
      };
      if (tr) {  // best first over the selector: every node's continuations wait in one queue by their path's probability
        struct Cand {
          int parent, tok, j;
          double lp;
        };
        std::vector<Cand> open;
        open.reserve(80);
        auto expand = [&](int slot, int ptok, int j, double plp) {
          uint64_t ks[2 * k::kDfTopK];
          std::copy_n(hkeys + static_cast<size_t>(j) * k::kDfTopK, k::kDfTopK, ks);
          if (split) {
            std::copy_n(hkeys + static_cast<size_t>(kRowsMax + j) * k::kDfTopK, k::kDfTopK, ks + k::kDfTopK);
            std::sort(ks, ks + 2 * k::kDfTopK, std::greater<uint64_t>());
          }
          const float *hr = hhp + static_cast<size_t>(j) * kDRank;
          const uint16_t *pp = cb_pred + static_cast<size_t>(ptok) * kDRank;
          float g[kDRank];
          for (int i = 0; i < kDRank; ++i) g[i] = bfr(bfv(pp[i]) * bfr(hr[i]));
          double sc[k::kDfTopK], best = -1e300, sum = 0;
          int ord[k::kDfTopK];
          for (int b = 0; b < k::kDfTopK; ++b) {
            const uint16_t *sp = cb_succ + static_cast<size_t>(tok_of(ks[b])) * kDRank;
            double a = 0;
            for (int i = 0; i < kDRank; ++i) a += static_cast<double>(g[i]) * bfv(sp[i]);
            sc[b] = (k::df_key_value(ks[b]) + a) * dtemp, best = std::max(best, sc[b]), ord[b] = b;
          }
          for (int b = 0; b < k::kDfTopK; ++b) sum += std::exp(sc[b] - best);
          constexpr int kFan = 4;
          std::partial_sort(ord, ord + kFan, ord + k::kDfTopK, [&](int a, int b) { return sc[a] > sc[b]; });
          for (int i = 0; i < kFan; ++i) open.push_back({slot, tok_of(ks[ord[i]]), j, plp + sc[ord[i]] - best - std::log(sum)});
        };
        expand(0, anchor, 1, 0.0);
        while (tr->n < std::min(B, 16) - 1 && !open.empty()) {
          const auto it = std::max_element(open.begin(), open.end(), [](const Cand &a, const Cand &b) { return a.lp < b.lp; });
          const Cand c = *it;
          *it = open.back(), open.pop_back();
          const int r = ++tr->n;
          tr->tok[r] = c.tok, tr->parent[r] = c.parent, tr->depth[r] = c.j, tr->p[r] = std::exp(c.lp);
          if (c.j + 1 < B) expand(r, c.tok, c.j + 1, c.lp);
        }
        if (prof) dpf[9] += now_ms() - dpl;
        df_ms += now_ms() - td;
        ++df_passes;
        return tr->n;
      }
      // the selector's walk from the anchor (host): score(b) = logit(b) + sum_r bf16(P[pred][r] bf16(h[r])) S[b][r]
      int pred = anchor, nd = 0;
      for (int j = 1; j < B; ++j) {
        uint64_t ks[2 * k::kDfTopK];
        std::copy_n(hkeys + static_cast<size_t>(j) * k::kDfTopK, k::kDfTopK, ks);
        if (split) {
          std::copy_n(hkeys + static_cast<size_t>(kRowsMax + j) * k::kDfTopK, k::kDfTopK, ks + k::kDfTopK);
          std::sort(ks, ks + 2 * k::kDfTopK, std::greater<uint64_t>());
        }
        const float *hr = hhp + static_cast<size_t>(j) * kDRank;
        const uint16_t *pp = cb_pred + static_cast<size_t>(pred) * kDRank;
        float g[kDRank];
        for (int i = 0; i < kDRank; ++i) g[i] = bfr(bfv(pp[i]) * bfr(hr[i]));
        double sc[k::kDfTopK], best = -1e300;
        int bi = 0;
        for (int b = 0; b < k::kDfTopK; ++b) {
          const uint16_t *sp = cb_succ + static_cast<size_t>(tok_of(ks[b])) * kDRank;
          double a = 0;
          for (int i = 0; i < kDRank; ++i) a += static_cast<double>(g[i]) * bfv(sp[i]);
          sc[b] = k::df_key_value(ks[b]) + a;
          if (sc[b] > best) best = sc[b], bi = b;
        }
        double sum = 0;
        for (int b = 0; b < k::kDfTopK; ++b) sum += std::exp(sc[b] - best);
        pred = tok_of(ks[bi]);
        drafts[nd] = pred, conf[nd] = static_cast<float>(1.0 / sum), ++nd;
      }
      if (prof) dpf[9] += now_ms() - dpl;
      df_ms += now_ms() - td;
      ++df_passes;
      return nd;
    };
    // The global attention of a deep context's steps across the cards (GLIM_B50ATT=a: the B50 on about a of the keys, 0 = off).
    WCard wc[2];
    float b50att = std::getenv("GLIM_B50ATT") ? static_cast<float>(std::atof(std::getenv("GLIM_B50ATT"))) : 0.5f;
    float *ascr1 = nullptr, *share0 = nullptr, *share1 = nullptr;
    int b50st = 0;  // its keys in this reply, in stages of 64 (fixed: a row's bits do not depend on its step)
    if (split && wave && kvq4 && b50att > 0) {
      ascr1 = static_cast<float *>(fab.alloc(1, glimmer::attn_decode_scratch_bytes(16)));
      share0 = static_cast<float *>(dev0(static_cast<size_t>(glimmer::fa_share_words(16) + 64) * 4));
      share1 = static_cast<float *>(fab.alloc(1, static_cast<size_t>(glimmer::fa_share_words(16) + 64) * 4));
    }
    g_tlon = std::getenv("GLIM_TL") != nullptr, g_tlq0 = &q0;
    const int tlrows = g_tlon ? std::atoi(std::getenv("GLIM_TL")) : 0;  // the steps of that many rows (0: all)
    double st_ms = 0, emb_ms = 0, sub_ms = 0;  // sub: the host's part of a step (the launches submitted)
    // A step whose drafts branch (glimmer::Branch's table)
    struct Forks {
      int t[glimmer::kBranchInts]{}, nm = 0, last = 0;
      // the depths and the paths of R rows from each one's parent row (a parent before its children)
      void fill(const int *up, int R) {
        last = 0;
        for (int r = 1; r < R; ++r) t[r] = t[up[r]] + 1, last = std::max(last, t[r]);
        for (int r = nm; r < R; ++r)
          for (int x = r, j = t[r]; j >= 0; --j, x = up[x]) t[32 + (r - nm) * 16 + j] = x;
      }
    };
    int *brd = static_cast<int *>(dev0(sizeof(int) * glimmer::kBranchInts));
    auto side_kv = [&](int l) {  // a window layer's side rows, in Kt / Vt
      auto *b = reinterpret_cast<uint8_t *>(Kt[static_cast<size_t>(l)]);
      return glimmer::WdKv{Kt[static_cast<size_t>(l)], Vt[static_cast<size_t>(l)], b + 2 * 4096, reinterpret_cast<float *>(b + 3 * 4096)};
    };
    auto *side_st = df && dtree ? static_cast<uint8_t *>(dev0(static_cast<size_t>(glimmer::kSideRows) * glimmer::kSideTiles * KVH * glimmer::kFaSideTile)) : nullptr;
    auto *side_ln = df && dtree ? static_cast<float *>(dev0(static_cast<size_t>(16) * glimmer::kAttnQH * glimmer::kFaSplits * 16 * 4)) : nullptr;
    // GLIM_ROWCHK: a row's bits after each stage, to find the stage whose result depends on the number of rows in the step
    std::vector<uint64_t> *chk = nullptr;
    std::vector<uint8_t> chkb(static_cast<size_t>(I) * 4);
    int chrow = 0;
    auto CH = [&](const void *p0v, size_t bytes, size_t stride = 0) {
      if (!chk) return;
      const void *p = static_cast<const uint8_t *>(p0v) + static_cast<size_t>(chrow) * (stride ? stride : bytes);
      q0.wait();
      if (split) fab.compute(1).wait();
      q0.memcpy(chkb.data(), p, bytes).wait();
      uint64_t hsh = 1469598103934665603ull;
      for (size_t i = 0; i < bytes; ++i) hsh = (hsh ^ chkb[i]) * 1099511628211ull;
      chk->push_back(hsh);
    };
    // R tokens at positions p0..; returns the argmax after the last one (-1 unless want). all: every row's; fk: how they branch
    auto step = [&](const int *tk, int R, int p0, bool want, int *all = nullptr,
                    const Forks *fk = nullptr) {
      const double ts0 = now_ms();
      make_room(0, q0, p0, R);
      const bool nx = nxon && a8step(R) && (!split || (!nob50 && layers[0].dn1.dpo));
      const bool nxh = nx && all && !head16;  // the head too
      l2 = R <= 8 ? l2few : l2big;
      bool nq = nx;                          // qgkv's input is there as int8
      for (int r = 0; r < R; ++r) nq = nq && tk[r] < V;
      if (nq) {
        for (int r = 0; r < R; ++r) {
          const size_t tok = static_cast<size_t>(tk[r]);
          constexpr int G = H / kGroup;
          uint8_t *to = nin + static_cast<size_t>(r) * glimmer::kNxIn;
          auto *hd = reinterpret_cast<float *>(to + glimmer::kNxInScl);
          std::memcpy(to, emb.packed + tok * (H / 2), H / 2);
          for (int g = 0; g < G; ++g) hd[g] = f16(emb.sc[tok * G + g]), hd[G + g] = f16(emb.of[tok * G + g]);
          hd[2 * G] = emb_r[tok];
          rope_row(p0 + (fk ? fk->t[r] : r), reinterpret_cast<float *>(to + glimmer::kNxInRope));
        }
      } else {
        embed(tk, R, p0, e, csh, fk ? fk->t : nullptr);
      }
      glimmer::Branch br;
      if (fk) {
        if (brh) std::memcpy(brh, fk->t, sizeof fk->t);
        q0.memcpy(brd, brh ? brh : fk->t, sizeof fk->t), br.t = brd, br.nm = fk->nm, br.last = fk->last;
      }
      emb_ms += now_ms() - ts0;
      if (prof) pl = now_ms();
      if (nq) {
        tln("");
        tl(q0, "first", glimmer::nx_first(q0, R, nin, d_nw, res, cs, nxr[0].c, nxr[0].a, nxr[0].r, chk ? xn : nullptr));
      } else {
        q0.memcpy(res, e.data(), static_cast<size_t>(R) * H * 4);
        q0.memcpy(cs, csh.data(), static_cast<size_t>(R) * 128 * 4);
        norm_in(q0, R, res, d_nw, xn);
      }
      const bool ws = R <= kRowsMax && kvq4, wsq8 = ws && a8step(R);  // (wsq8: o reads the merges' int8, which only these kernels write)
      if (ws) {
        if (p0 > k8hi) {
          const int pk = p0 - kbase[0], t0 = std::max(0, pk - (WIN - 1)) / kTile, t1 = (pk + kTile - 1) / kTile;
          for (int l = 0; l < L && t1 > t0; ++l)
            if (l % 4 != 3) glimmer::wd_expand(q0, t0, t1 - t0, wkv[static_cast<size_t>(l)]);
        }
        k8hi = p0 + (fk ? fk->nm : R);
      } else {
        k8hi = -1;
      }
      auto o_mm = [&](const DevMat &o, int hot = 0) {
        if (wsq8) r8_mm(q0, R, reinterpret_cast<const uint8_t *>(wac), was, wrs, o, oo, hot);
        else mm(q0, R, ag, o, oo, asum);
      };
      for (int l = 0; l < L; ++l) {
        const Layer &y = layers[static_cast<size_t>(l)];
        const float *w = d_nw + static_cast<size_t>(4 * l) * H;
        const bool local = l % 4 != 3;
        bf16 *Kl = KL[0][static_cast<size_t>(l)], *Vl = VL[0][static_cast<size_t>(l)];
        const int pk = local ? p0 - kbase[0] : p0;
        CH(xn, static_cast<size_t>(H) * 2);
        tln("qgkv");
        const int lk = nx && wsq8 ? l2.kvq : 0, ld = nx && wsq8 ? lk + (local ? l2.dec : 0) : 0, lm = nx && wsq8 ? ld + l2.mrg : 0;  // o's tiles asked for
        if (nq) r8_mm(q0, R, nxr[0].c, nxr[0].a, nxr[0].r, y.qgkv, yatt, l ? l2.n2 : 0);
        else mm(q0, R, xn, y.qgkv, yatt, asum);
        tln("att");
        CH(yatt, static_cast<size_t>(4096) * 4, static_cast<size_t>(y.qgkv.n) * 4);
        PF(0);
        if (fk) {
          br.K = Kt[static_cast<size_t>(l)], br.V = Vt[static_cast<size_t>(l)];
          br.K4 = reinterpret_cast<uint8_t *>(br.K), br.V4 = reinterpret_cast<uint8_t *>(br.V), br.st = side_st, br.ln = side_ln;
        }
        if (!local && kvq4) {
          auto *Kq = reinterpret_cast<uint8_t *>(Kl), *Vq = reinterpret_cast<uint8_t *>(Vl);
          if (R <= kRowsMax) {
            tl(q0, "kvq4", glimmer::kvq_q4(q0, R, yatt, pk, Kq, Vq, qb, br));
            if (fk) tl(q0, "side", glimmer::fa_side(q0, R, br));
            for (int r0 = 0; r0 < R; r0 += 16) {  // sixteen rows a launch: the later ones see the earlier ones' keys, already in place
              const int Rc = std::min(16, R - r0), pc = pk + r0;
              const bf16 *qr0 = qb + static_cast<size_t>(r0) * QN;
              const float *yr0 = yatt + static_cast<size_t>(r0) * NATT;
              bf16 *ar0 = ag + static_cast<size_t>(r0) * QN;
              if (b50st > 0) {  // the B50 takes the context's first keys, which it holds since the prompt was read, and sends its sums back
                auto &q1 = fab.compute(1);
                ++seq;
                const int nq = Rc * QN / 2, ns = glimmer::fa_share_words(Rc);
                send_words(q0, reinterpret_cast<const uint32_t *>(qr0), nq, xh, &mail->req, seq);
                recv_words(q1, xh, nq, reinterpret_cast<uint32_t *>(wc[1].qb), &mail->req, &mail->err, seq);
                glimmer::fa_decode_q4(q1, Rc, pc, wc[1].qb, reinterpret_cast<uint8_t *>(KL[1][static_cast<size_t>(l)]), reinterpret_cast<uint8_t *>(VL[1][static_cast<size_t>(l)]), ascr1, 0, b50st, {}, glimmer::kFaSplits1);
                glimmer::fa_share(q1, Rc, ascr1, share1, glimmer::kFaSplits1);
                send_words(q1, reinterpret_cast<const uint32_t *>(share1), ns, reinterpret_cast<uint32_t *>(yh), &mail->done, seq);
                glimmer::fa_decode_q4(q0, Rc, pc, qr0, Kq, Vq, ascr, b50st, 0, br);
                recv_words(q0, reinterpret_cast<const uint32_t *>(yh), ns, reinterpret_cast<uint32_t *>(share0), &mail->done, &mail->err, seq);
                glimmer::fa_share_add(q0, Rc, share0, ascr);
              } else {
                tl(q0, "decode4", glimmer::fa_decode_q4(q0, Rc, pc, qr0, Kq, Vq, ascr, 0, 0, br));
              }
              tl(q0, "merge4", glimmer::fa_merge(q0, Rc, yr0, glimmer::fa_splits(Rc, pc), ascr, wac + static_cast<size_t>(r0) * QN, was + r0, wrs + r0, chk || !wsq8 ? ar0 : nullptr, r0 + 16 >= R ? late(ahead_dm(y.o, 1, 0, lm)) : glimmer::Ahead{}));
            }
          } else {
            glimmer::kv_store_q4(q0, R, yatt, pk, Kq, Vq);
            q_prep(q0, R, yatt, nullptr, qb);
            glob_prefill(q0, 0, R, yatt, pk, qb, Kq, Vq, ag);
          }
        } else if (ws && local) {
          const glimmer::WdKv &kv = wkv[static_cast<size_t>(l)], sd = fk ? side_kv(l) : glimmer::WdKv{};
          tl(q0, "kvq", glimmer::wd_kvq(q0, R, yatt, pk, cs, kv, wq8, wsq, br, sd, late(ahead_dm(y.o, 1, 0, lk))));
          for (int r0 = 0; r0 < R; r0 += 16) {
            const int Rc = std::min(16, R - r0), pc = pk + r0;
            const size_t b = static_cast<size_t>(r0 / 16);
            tl(q0, "decode", glimmer::wd_decode(q0, Rc, pc, WIN, kbase[0] / kTile, wq8 + b * glimmer::kWdQ8, wsq + b * QH * 16, kv, ascr, br, sd, r0 + 16 >= R ? ahead_dm(y.o, 1, lk, ld) : glimmer::Ahead{}));
            tl(q0, "merge", glimmer::wd_merge(q0, Rc, yatt + static_cast<size_t>(r0) * NATT, glimmer::wd_splits(pc + (fk ? fk->last : Rc - 1)), ascr, wac + static_cast<size_t>(r0) * QN, was + r0, wrs + r0,
                                              chk || !wsq8 ? ag + static_cast<size_t>(r0) * QN : nullptr, r0 + 16 >= R ? late(ahead_dm(y.o, 1, ld, lm)) : glimmer::Ahead{}));
          }
        } else {
          if (R <= kRowsMax) {
            tl(q0, "kvq", kvq(q0, R, yatt, pk, local ? cs : nullptr, Kl, Vl, qb, br));
          } else {
            kv_store(q0, R, yatt, pk, local ? cs : nullptr, Kl, Vl);
            q_prep(q0, R, yatt, local ? cs : nullptr, qb);
          }
          if (R <= kRowsMax) {
            for (int r0 = 0; r0 < R; r0 += 16) {  // sixteen rows a launch: a group of more threads than a core has (256 GRF) never starts
              const int Rc = std::min(16, R - r0), pc = pk + r0;
              const bf16 *qr0 = qb + static_cast<size_t>(r0) * QN;
              const float *yr0 = yatt + static_cast<size_t>(r0) * NATT;
              bf16 *ar0 = ag + static_cast<size_t>(r0) * QN;
              tl(q0, "decode", glimmer::attend_decode_bf16(q0, Rc, pc, local ? WIN : 0, qr0, Kl, Vl, ascr, br));
              tl(q0, "merge", glimmer::attend_merge(q0, Rc, yr0, glimmer::attn_splits(local ? WIN : 0), ascr, ar0));
            }
          } else if (local) {
            win_prefill(q0, 0, R, yatt, pk, qb, Kl, Vl, ag);
          } else {
            glimmer::attend_prefill_bf16(q0, R, yatt, pk, 0, qb, Kl, Vl, ag);
          }
        }
        CH(ag, static_cast<size_t>(4096) * 2);
        PF(1);
        tln("o");
        o_mm(y.o, lm);
        tln("");
        CH(oo, static_cast<size_t>(H) * 4);
        PF(2);
        const bool big = split && R > kRowsMax, lnk = split && !big && !nob50, fsend = lnk && R == 1;
        const bool here = big && y.dnw.w;  // a prompt block without --wave: card 0 has the whole MLP and reads alone
        if (lnk) ++seq;
        const float *ab_va = d_abv0 ? d_abv0 + static_cast<size_t>(2 * l) * H : nullptr;
        const float ab_sa = ab_s[static_cast<size_t>(2 * l)];
        const float *ab_vm = d_abv0 ? d_abv0 + static_cast<size_t>(2 * l + 1) * H : nullptr;
        const float ab_sm = ab_s[static_cast<size_t>(2 * l + 1)];
        if (nx) {
          auto &q1 = fab.compute(split ? 1 : 0);
          auto *hx = reinterpret_cast<uint8_t *>(xh), *hy = reinterpret_cast<uint8_t *>(yh);
          glimmer::NxTo to;
          glimmer::NxFrom from;
          if (split) to = {hx, &mail->req, nxr[0].count, seq}, from = {hy, &mail->done, &mail->err, seq};
          tl(q0, "norm1", glimmer::nx_norm(q0, R, oo, w + H, res, w + 2 * H, ab_va, ab_sa, nxr[0].c, nxr[0].a, nxr[0].r, chk ? xn2 : nullptr, {}, to, late(ahead_dm(y.gu, 2, 0, l2.n1))));
          CH(xn2, static_cast<size_t>(H) * 2);
          if (split) {
            tln("glu");
            if (l2.b50) tl(q1, "ahead", glimmer::nx_ahead(q1, ahead_dm(y.gu1, 2, 0, l2.b50)));
            tl(q1, "recv", glimmer::nx_recv(q1, R, hx, nxr[1].c, nxr[1].a, nxr[1].r, &mail->req, &mail->err, seq));
            r8_glu(q1, R, nxr[1].c, nxr[1].a, nxr[1].r, y.gu1, silu1, h1, l2.b50);
            tln("down");
            int8_t *cd = nullptr;
            float *as = nullptr, *rs = nullptr;
            tl(q1, "quant", k::w4a8_rows_quant_frac(q1, R, h1, y.dn1.kk, &cd, &as, &rs));
            tl(q1, "gemm+send", glimmer::rows_mm_host8(q1, R, reinterpret_cast<const uint8_t *>(cd), as, rs, y.dn1.w, y.dn1.s, y.dn1.o, hy, glimmer::kNxPart, &mail->done, seq, nxr[1].count, y.dn1.n, y.dn1.kk));
          }
          tln("glu");
          r8_glu(q0, R, nxr[0].c, nxr[0].a, nxr[0].r, y.gu, silu, hh, l2.n1);
          CH(hh, 4096 * 2, static_cast<size_t>(y.gu.n / 2) * 2);
          tln("down");
          mm(q0, R, hh, y.dn, part, asum);
          CH(part, static_cast<size_t>(H) * 4);
          tln("");
          glimmer::NxTo last;
          if (nxh && split && l == L - 1) last = {hx, &mail->req, nxr[0].count, ++seq};  // the head's rows for the B50
          tl(q0, "norm2", glimmer::nx_norm(q0, R, part, w + 3 * H, res, w + 4 * H, ab_vm, ab_sm, nxr[0].c, nxr[0].a, nxr[0].r, chk || (l == L - 1 && !nxh) ? xn : nullptr, from, last, late(ahead_dm(l + 1 < L ? layers[static_cast<size_t>(l + 1)].qgkv : hd, 1, 0, l2.n2))));
          nq = true;
          CH(res, static_cast<size_t>(H) * 4);
          if (df && l % 12 == 1 && p0 + R > fbase) tl(q0, "feat", feat_put(q0, R, res, l / 12, fdev));
          continue;
        }
        if (fsend) tl(q0, "norm1+send", post_res_norm_link(q0, R, oo, w + H, res, w + 2 * H, xn2, nullptr, nullptr, nullptr, xh, &mail->req, seq, ab_va, ab_sa));
        else tl(q0, "norm1", post_res_norm(q0, R, oo, w + H, res, w + 2 * H, xn2, ab_va, ab_sa));
        CH(xn2, static_cast<size_t>(H) * 2);
        PF(3);
        sycl::event back;
        int8_t *clc = nullptr;
        float *cls = nullptr, *clr = nullptr;
        if (here) {
          pf_q(q0, R, xn2, y.gu);
          pf_g(q0, R, y.gu, nullptr, hh, I);
          pf_g(q0, R, y.gub, nullptr, hh + ic0, I);
          pf_q(q0, R, hh, y.dnw);
          pf_g(q0, R, y.dnw, part, nullptr);
        } else if (big) {  // many rows: driver copies through the pinned buffers, the host orders them
          auto &q1 = fab.compute(1);
          const double b0 = now_ms();
          q0.memcpy(xh, xn2, static_cast<size_t>(R) * H * 2).wait();
          const double b1 = now_ms();
          q1.memcpy(x1, xh, static_cast<size_t>(R) * H * 2);
          if (prof) q1.wait();
          const double b2 = now_ms();
          glu(q1, R, x1, y.gu1, silu1, gu1, h1, asum1);
          if (prof) q1.wait();
          const double b3 = now_ms();
          mm(q1, R, h1, y.dn1, part1, asum1);
          to_half(q1, static_cast<size_t>(R) * H, part1, ph1);
          if (prof) q1.wait();
          const double b4 = now_ms();
          back = q1.memcpy(yh, ph1, static_cast<size_t>(R) * H * 2);
          if (prof) {
            back.wait();
            const double b5 = now_ms();
            pb[0] += b1 - b0, pb[1] += b2 - b1, pb[2] += b3 - b2, pb[3] += b4 - b3, pb[4] += b5 - b4;
            pl = b5;
          }
        } else if (lnk && !fsend && a8step(R)) {  // the INT8 codes and scales cross (the B50 would make the same ones): half the bytes, one launch less there
          auto &q1 = fab.compute(1);
          const int nc = R * H / 4;
          tln("glu");
          tl(q0, "quant", k::w4a8_rows_quant_frac(q0, R, xn2, H, &clc, &cls, &clr));
          send_two(q0, reinterpret_cast<const uint32_t *>(clc), nc, reinterpret_cast<const uint32_t *>(cls), kSclWords, xh, &mail->req, seq);
          recv_words(q1, xh, nc + kSclWords, cl1, &mail->req, &mail->err, seq);
          const float *s1 = reinterpret_cast<const float *>(cl1 + nc);
          r8_glu(q1, R, reinterpret_cast<const uint8_t *>(cl1), s1, s1 + (clr - cls), y.gu1, silu1, h1);
          tln("down");
          mm(q1, R, h1, y.dn1, part1, asum1);
          send_half(q1, part1, R * H, reinterpret_cast<uint16_t *>(yh), &mail->done, seq);
        } else if (split && !nob50) {
          auto &q1 = fab.compute(1);
          if (!fsend) send_words(q0, reinterpret_cast<const uint32_t *>(xn2), R * H / 2, xh, &mail->req, seq);
          recv_words(q1, xh, R * H / 2, reinterpret_cast<uint32_t *>(x1), &mail->req, &mail->err, seq);
          glu(q1, R, x1, y.gu1, silu1, gu1, h1, asum1);
          mm(q1, R, h1, y.dn1, part1, asum1);
          send_half(q1, part1, R * H, reinterpret_cast<uint16_t *>(yh), &mail->done, seq);
        }
        tln("glu");
        if (clc) r8_glu(q0, R, reinterpret_cast<const uint8_t *>(clc), cls, clr, y.gu, silu, hh);
        else if (!here) glu(q0, R, xn2, y.gu, silu, gu, hh, asum);
        CH(hh, 4096 * 2, static_cast<size_t>(y.gu.n / 2) * 2);
        PF(4);
        tln("down");
        if (!here) mm(q0, R, hh, y.dn, part, asum);
        tln("");
        CH(part, static_cast<size_t>(H) * 4);
        PF(5);
        if (big && !here) {
          back.wait();
          q0.memcpy(peer0, yh, static_cast<size_t>(R) * H * 2);
          add_half(q0, static_cast<size_t>(R) * H, part, peer0);
        }
        // the next layer's input norm, or the final norm
        if (lnk) tl(q0, "norm2+wait", post_res_norm_link(q0, R, part, w + 3 * H, res, w + 4 * H, xn, yh, &mail->done, &mail->err, nullptr, nullptr, seq, ab_vm, ab_sm));
        else post_res_norm(q0, R, part, w + 3 * H, res, w + 4 * H, xn, ab_vm, ab_sm);
        CH(res, static_cast<size_t>(H) * 4);
        if (df && l % 12 == 1 && p0 + R > fbase) feat_put(q0, R, res, l / 12, fdev);  // the drafter's features: layers 1, 13, 25, 37, 49
        PF(3);
      }
      sub_ms += now_ms() - ts0;
      if (all) {  // every row's argmax
        tln("head");
        head_of(xn, R, all, nxh);
        if (g_tlon) tl_done(tlrows >= 0 && (R == tlrows || !tlrows) ? R : -1);
        PF(7);
        st_ms += now_ms() - ts0;
        return all[0];
      }
      if (!want) {
        q0.wait();
        return -1;
      }
      const int best = head1(xn + static_cast<size_t>(R - 1) * H);
      PF(7);
      return best;
    };

    // ---- the two-card prefill ----
    const bool evalm = std::getenv("GLIM_EVAL") != nullptr;
    std::vector<uint16_t> evh;
    const int ev0 = evalm && std::getenv("GLIM_EVAL_FROM") ? std::atoi(std::getenv("GLIM_EVAL_FROM")) / 16 * 16 : 0;  // the first position that is measured
    struct Blk {
      int card, p0, R;
    };
    std::vector<Blk> plan;
    auto make_plan = [&] {  // blocks from pstart on, the cards in turn while the B50 has room (and the context before them)
      plan.clear();
      int card = 0;
      if (const char *gp = std::getenv("GLIM_PLAN"); gp && *gp) {  // bench: "card:rows,card:rows,...", over and over
        std::vector<std::pair<int, int>> pt;
        for (const char *s = gp; *s;) {
          pt.push_back({s[0] - '0', std::atoi(s + 2)});
          while (*s && *s != ',') ++s;
          if (*s) ++s;
        }
        size_t z = 0;
        for (int i = pstart, n = static_cast<int>(toks.size()); i < n; ++z) {
          const auto [cd, r] = pt[z % pt.size()];
          const int R = std::min({r, cd ? wave : batch, n - i});
          plan.push_back({cd, i, R});
          i += R;
        }
        return;
      }
      if (const char *pz = std::getenv("GLIM_PLANNER"); pz == nullptr || std::atoi(pz) != 0) {
        const int n = static_cast<int>(toks.size());
        plan_blocks(pstart, n, batch, b50ok ? std::min(wave, kPf) : 0, ctxc[1], [&](int cd, int i, int R) { plan.push_back({cd, i, R}); });
        return;
      }
      for (int i = pstart, n = static_cast<int>(toks.size()); i < n;) {
        if (card == 1 && (!b50ok || i + std::min(wave, n - i) > ctxc[1])) card = 0;
        const int R = std::min(card ? wave : batch, n - i);
        plan.push_back({card, i, R});
        i += R, card = 1 - card;
      }
    };
    if (wave) {
      make_plan();
      const size_t tb = static_cast<size_t>(kPf / kTile + 1) * KVH * kTileElems;  // bf16 per layer and block
      for (int c = 0; c < 2; ++c) {
        WCard &x = wc[c];
        x.id = c;
        x.q = &fab.compute(static_cast<size_t>(c));
        x.hk = static_cast<bf16 *>(fab.alloc_host(static_cast<size_t>(L) * tb * 2));
        x.hv = static_cast<bf16 *>(fab.alloc_host(static_cast<size_t>(L) * tb * 2));
        x.e.resize(static_cast<size_t>(kPf) * H);
        x.cap = static_cast<size_t>(c ? wave : kPf);
        for (auto &h : x.hin) h = static_cast<uint8_t *>(fab.alloc_host(x.cap * kInRow));
        x.din = static_cast<uint8_t *>(fab.alloc(static_cast<size_t>(c), x.cap * kInRow));
        for (auto &d : x.done) d.store(-1);
      }
      WCard &a = wc[0], &b = wc[1];
      a.lay = &layers, a.d_nw = d_nw, a.d_abv = d_abv0, a.res = res, a.yatt = yatt, a.oo = oo, a.part = part, a.gu = gu, a.asum = asum, a.cs = cs;
      a.xn = xn, a.xn2 = xn2, a.ag = ag, a.hh = hh, a.qb = qb;
      auto &q1 = *b.q;
      const size_t M = static_cast<size_t>(wave);
      auto d1 = [&](size_t bytes) { return fab.alloc(1, std::max<size_t>(bytes, 4096)); };
      b.lay = &layers1;
      b.d_nw = static_cast<float *>(d1(nw.size() * 4));
      if (!ab_v.empty()) {
        d_abv1 = static_cast<float *>(d1(ab_v.size() * 4));
        q1.memcpy(d_abv1, ab_v.data(), ab_v.size() * 4);
      }
      b.d_abv = d_abv1;
      b.res = static_cast<float *>(d1(M * H * 4));
      b.xn = static_cast<bf16 *>(d1(M * H * 2));
      b.xn2 = static_cast<bf16 *>(d1(M * H * 2));
      b.yatt = static_cast<float *>(d1(M * NATT * 4));
      b.ag = static_cast<bf16 *>(d1(M * QN * 2));
      b.oo = static_cast<float *>(d1(M * H * 4));
      b.hh = static_cast<bf16 *>(d1(M * (dnw ? I : ic0) * 2));
      b.part = static_cast<float *>(d1(M * H * 4));
      b.gu = static_cast<float *>(d1((g_dpo ? kRowsMax : M) * 2 * gmax * 4));
      b.silu = static_cast<float *>(d1(static_cast<size_t>(k::kSiluTabSize) * 4));
      k::swiglu_table(q1, b.silu);
      a.silu = silu;
      if (split) {
        b.hhb = dnw ? b.hh + hhb_at : static_cast<bf16 *>(d1(M * (I - ic0) * 2));
        b.part2 = static_cast<float *>(d1((dnw ? kRowsMax : M) * H * 4));
        if (dnw) q1.memset(b.hh, 0, M * I * 2);
        else q1.memset(b.hhb, 0, M * (I - ic0) * 2);
        a.hhb = hhb0, a.part2 = part2_0;
        // Reuse wave buffers for decode split scratch on card 1 (never live together).
        x1 = b.xn, h1 = b.hhb, part1 = b.part, gu1 = b.gu, silu1 = b.silu;
      }
      b.asum = static_cast<float *>(d1(M * (I / kGroup) * 16 * 4));
      if (split) asum1 = b.asum;
      b.cs = static_cast<float *>(d1(M * 128 * 4));
      kv_alloc(1, q1, d1);
      k8_alloc(1, wave);
      over_alloc(1, wave, ctxc[1]);
      ktmp[1] = static_cast<bf16 *>(d1(ktmp_bytes(1)));
      b.qb = static_cast<bf16 *>(d1((M + kQPad) * QH * HD * 2));
      a.fdev = fdev;
      if (df) b.fdev = static_cast<bf16 *>(d1(M * 5 * H * 2));
      q1.memcpy(b.d_nw, nw.data(), nw.size() * 4);
      q1.memset(b.qb, 0, (M + kQPad) * QH * HD * 2);
      q1.wait();
    }
    auto tiles_of = [&](const Blk &bk, size_t *t0, size_t *nt) {
      *t0 = static_cast<size_t>(bk.p0 / kTile) * KVH;
      *nt = static_cast<size_t>((bk.p0 + bk.R + kTile - 1) / kTile - bk.p0 / kTile) * KVH;
    };
    std::mutex pf_mu;
    std::atomic<int> pf_done{0};
    double pf_t0 = 0.0;
    auto emit_pf = [&](int add_rows) {
      if (!serve) return;
      const int done = pf_done.fetch_add(add_rows) + add_rows;
      const double ms = now_ms() - pf_t0;
      std::lock_guard<std::mutex> lk(pf_mu);
      std::printf("PF %d %d %d %.1f\n", done, nP, pstart, ms);
      std::fflush(stdout);
    };
    const size_t wtb = static_cast<size_t>(kPf / kTile + 1) * KVH * kTileElems;
    // GLIM_WPROF=1: the prefill's stages one by one, each waited for (GPU time per card; the overlap of the cards is off)
    bool wprof = false;
    double wpt[2][16]{}, wwait[2]{};
    auto host_in = [&](WCard &x, int s, int c) {  // block c's rows into the pinned buffer s
      const Blk &bk = plan[static_cast<size_t>(c)];
      constexpr int G = H / kGroup;
      uint8_t *nib = x.hin[s];
      auto *sf = reinterpret_cast<float *>(nib + x.cap * (H / 2)), *r = sf + x.cap * 2 * G, *cs = r + x.cap;
      for (size_t rr = 0; rr < static_cast<size_t>(bk.R); ++rr) {
        const int p = bk.p0 + static_cast<int>(rr), tok = toks[static_cast<size_t>(p)] < V ? toks[static_cast<size_t>(p)] : 0;  // an image row is written over
        std::memcpy(nib + rr * (H / 2), emb.packed + static_cast<size_t>(tok) * (H / 2), H / 2);
        for (int g = 0; g < G; ++g) sf[rr * 2 * G + g] = f16(emb.sc[static_cast<size_t>(tok) * G + g]), sf[rr * 2 * G + G + g] = f16(emb.of[static_cast<size_t>(tok) * G + g]);
        r[rr] = emb_r[static_cast<size_t>(tok)];
        rope_row(p, cs + rr * 128);
      }
    };
    auto wave_block = [&](WCard &x, int c) {
      double wl = now_ms();
      auto WP = [&](int i) {
        if (!wprof) return;
        x.q->wait();
        const double n = now_ms();
        wpt[x.id][i] += n - wl, wl = n;
      };
      if (serve && g_cancel) return;
      const Blk &bk = plan[static_cast<size_t>(c)];
      WCard &o = wc[1 - x.id];
      sycl::queue &q = *x.q;
      const int R = bk.R, p0 = bk.p0;
      make_room(x.id, q, p0, R);
      const bool from_other = c > 0 && plan[static_cast<size_t>(c - 1)].card != x.id;
      const bool to_other = static_cast<size_t>(c + 1) < plan.size() ? plan[static_cast<size_t>(c + 1)].card != x.id : x.id == 1;
      {
        if (x.hf.valid()) x.hf.get();
        int s = x.hc[0] == c ? 0 : x.hc[1] == c ? 1 : -1;
        if (s < 0) host_in(x, s = 0, c);
        x.hc[0] = x.hc[1] = -1;
        for (int nx = c + 1; nx < static_cast<int>(plan.size()); ++nx)
          if (plan[static_cast<size_t>(nx)].card == x.id) {
            x.hc[s ^ 1] = nx;
            x.hf = std::async(std::launch::async, [&host_in, &x, s, nx] { host_in(x, s ^ 1, nx); });
            break;
          }
        constexpr size_t G2 = 2 * (H / kGroup);
        const size_t n = static_cast<size_t>(R);
        const auto *hf = reinterpret_cast<const float *>(x.hin[s] + x.cap * (H / 2));
        auto *dv = reinterpret_cast<float *>(x.din + x.cap * (H / 2));
        q.memcpy(x.din, x.hin[s], n * (H / 2));
        q.memcpy(dv, hf, n * G2 * 4);
        q.memcpy(dv + x.cap * G2, hf + x.cap * G2, n * 4);
        q.memcpy(x.cs, hf + x.cap * (G2 + 1), n * 128 * 4);
        embed_rows(q, R, x.din, dv, dv + x.cap * G2, x.res);
        for (int a = 0; a < R;) {  // the images' rows
          if (toks[static_cast<size_t>(p0 + a)] < V) {
            ++a;
            continue;
          }
          int b = a;
          for (; b < R && toks[static_cast<size_t>(p0 + b)] >= V; ++b) img_embed(p0 + b, x.e.data() + static_cast<size_t>(b) * H);
          q.memcpy(x.res + static_cast<size_t>(a) * H, x.e.data() + static_cast<size_t>(a) * H, static_cast<size_t>(b - a) * H * 4);
          a = b;
        }
      }
      norm_in(q, R, x.res, x.d_nw, x.xn);
      WP(0);
      size_t off_t = 0, nt_b = 0, poff_t = 0, pnt_b = 0;
      tiles_of(bk, &off_t, &nt_b);
      if (c > 0) tiles_of(plan[static_cast<size_t>(c - 1)], &poff_t, &pnt_b);
      for (int l = 0; l < L; ++l) {
        if (serve && g_cancel) {
          q.wait();
          return;
        }
        const Layer &y = (*x.lay)[static_cast<size_t>(l)];
        const float *w = x.d_nw + static_cast<size_t>(4 * l) * H;
        const bool local = l % 4 != 3;
        const size_t tb_l = tile_bytes(l);
        const size_t off_b = off_t * tb_l, bytes = nt_b * tb_l;
        const size_t poff_b = poff_t * tb_l, pbytes = pnt_b * tb_l;
        bf16 *Kl = KL[x.id][static_cast<size_t>(l)], *Vl = VL[x.id][static_cast<size_t>(l)];
        uint8_t *Kb = reinterpret_cast<uint8_t *>(Kl), *Vb = reinterpret_cast<uint8_t *>(Vl);
        const size_t lb_b = local ? static_cast<size_t>(kbase[x.id]) / kTile * KVH * tb_l : 0;
        const int pk = local ? p0 - kbase[x.id] : p0;
        mm(q, R, x.xn, y.qgkv, x.yatt, x.asum);
        WP(1);
        const double tw0 = now_ms();
        if (from_other) {  // the block before this one is the other card's: its K / V of this layer
          while (o.done[l].load(std::memory_order_acquire) < c - 1) {
            if (serve && g_cancel) {
              q.wait();
              return;
            }
            std::this_thread::yield();
          }
          wwait[x.id] += now_ms() - tw0;
          WP(2);
          fab.copy(static_cast<size_t>(x.id)).copy_batch({{Kb + poff_b - lb_b, o.hk + static_cast<size_t>(l) * wtb, pbytes}, {Vb + poff_b - lb_b, o.hv + static_cast<size_t>(l) * wtb, pbytes}}, false);
          WP(3);
        }
        const sycl::event ekv = !local && kvq4 ? glimmer::kv_store_q4(q, R, x.yatt, pk, Kb, Vb) : kv_store(q, R, x.yatt, pk, local ? x.cs : nullptr, Kl, Vl);
        WP(4);
        auto send_kv = [&] {  // this block's K / V of the layer to the host, for the other card
          if (to_other) {
            sycl::event(ekv).wait();
            fab.copy(static_cast<size_t>(x.id)).copy_batch({{x.hk + static_cast<size_t>(l) * wtb, Kb + off_b - lb_b, bytes}, {x.hv + static_cast<size_t>(l) * wtb, Vb + off_b - lb_b, bytes}}, true);
          }
          x.done[l].store(c, std::memory_order_release);
        };
        if (l == L - 1 && static_cast<size_t>(c + 1) < plan.size() && !evalm) {  // the blocks after this one need nothing else of the last layer
          if (from_other) fab.copy(static_cast<size_t>(x.id)).wait();
          send_kv();
          break;
        }
        q_prep(q, R, x.yatt, local ? x.cs : nullptr, x.qb);
        if (from_other) fab.copy(static_cast<size_t>(x.id)).wait();  // before the attention reads them
        WP(6);
        if (!local && kvq4) {
          glob_prefill(q, x.id, R, x.yatt, pk, x.qb, Kb, Vb, x.ag);
        } else if (local) {
          win_prefill(q, x.id, R, x.yatt, pk, x.qb, Kl, Vl, x.ag);
        } else {
          glimmer::attend_prefill_bf16(q, R, x.yatt, pk, 0, x.qb, Kl, Vl, x.ag);
        }
        WP(local ? 7 : 8);
        mm(q, R, x.ag, y.o, x.oo, x.asum);
        WP(9);
        const float *ab_va = x.d_abv ? x.d_abv + static_cast<size_t>(2 * l) * H : nullptr;
        const float ab_sa = ab_s[static_cast<size_t>(2 * l)];
        const float *ab_vm = x.d_abv ? x.d_abv + static_cast<size_t>(2 * l + 1) * H : nullptr;
        const float ab_sm = ab_s[static_cast<size_t>(2 * l + 1)];
        post_res_norm(q, R, x.oo, w + H, x.res, w + 2 * H, x.xn2, ab_va, ab_sa);
        WP(10);
        const bool whole = y.dnw.w && pf_ok(R, y.dnw);
        if (whole) {  // one quantization for gate|up's two pieces, their outputs side by side, and down in one launch
          pf_q(q, R, x.xn2, y.gu);
          pf_g(q, R, y.gu, nullptr, x.hh, I);
          WP(11);
          pf_g(q, R, y.gub, nullptr, x.hh + ic0, I);
          WP(13);
          pf_q(q, R, x.hh, y.dnw);
          pf_g(q, R, y.dnw, x.part, nullptr);
          WP(12);
        } else {
          glu(q, R, x.xn2, y.gu, x.silu, x.gu, x.hh, x.asum);
          WP(11);
          mm(q, R, x.hh, y.dn, x.part, x.asum);
          WP(12);
        }
        if (split && !whole) {
          glu(q, R, x.xn2, y.gub, x.silu, x.gu, x.hhb, x.asum);
          WP(13);
          mm(q, R, x.hhb, y.dnb, x.part2, x.asum);
          add_f(q, static_cast<size_t>(R) * H, x.part, x.part2);
          WP(14);
        }
        if (static const char *df = std::getenv("GLIM_DUMP"); df && split && x.id == 0 && R >= 64) {  // calibration: 64 rows of a block's xn, ag, xn2, hh, hhb
          static std::FILE *fo = std::fopen(df, "wb");
          std::vector<uint16_t> v(static_cast<size_t>(64) * (2 * H + QN + I));
          const size_t r0 = static_cast<size_t>(R - 64);
          size_t at = 0;
          for (auto [p, n] : {std::pair<const bf16 *, int>{x.xn, H}, {x.ag, QN}, {x.xn2, H}, {x.hh, ic0}, {x.hhb, I - ic0}})
            q.memcpy(v.data() + at, p + r0 * n, 64ull * n * 2), at += 64ull * n;
          q.wait();
          std::fwrite(v.data(), 2, v.size(), fo), std::fflush(fo);
        }
        post_res_norm(q, R, x.part, w + 3 * H, x.res, w + 4 * H, x.xn, ab_vm, ab_sm);
        if (df && l % 12 == 1 && p0 + R > fbase) feat_put(q, R, x.res, l / 12, x.fdev);
        send_kv();
        WP(15);
      }
      q.wait();
      if (evalm && p0 + R > ev0) {
        const int a = std::max(ev0 - p0, 0);
        q.memcpy(evh.data() + static_cast<size_t>(p0 + a - ev0) * H, x.xn + static_cast<size_t>(a) * H, static_cast<size_t>(R - a) * H * 2).wait();
      }
      stash(q, x.fdev, p0, R, fbase);
      if (!(serve && g_cancel)) emit_pf(R);
    };
    if (evalm) evh.resize((toks.size() - static_cast<size_t>(ev0)) * static_cast<size_t>(H));
    // GLIM_EVAL=file: the prompt's own next-token loss from the prefill's hidden rows, the head on bf16; one line per position
    auto eval_nll = [&](const std::string &file) {
      const int n = static_cast<int>(toks.size()) - 1 - ev0, B = 16, V1 = V - V0;
      std::vector<float> l0(static_cast<size_t>(B) * V0), l1(static_cast<size_t>(B) * std::max(V1, 1));
      std::FILE *f = std::fopen(file.c_str(), "w");
      double sum = 0;
      int hit = 0;
      for (int p = 0; p < n; p += B) {
        const int R = std::min(B, n - p);
        const bf16 *hp = reinterpret_cast<const bf16 *>(evh.data() + static_cast<size_t>(p) * H);
        q0.memcpy(xn, hp, static_cast<size_t>(R) * H * 2).wait();
        k::w4a16_gemm_rows(q0, R, xn, hd.w, hd.s, logits, V0, H);
        if (split) {
          auto &q1 = fab.compute(1);
          q1.memcpy(x1, hp, static_cast<size_t>(R) * H * 2).wait();
          k::w4a16_gemm_rows(q1, R, x1, hd1.w, hd1.s, lg1, V1, H);
          q1.memcpy(l1.data(), lg1, static_cast<size_t>(R) * V1 * 4).wait();
        }
        q0.memcpy(l0.data(), logits, static_cast<size_t>(R) * V0 * 4).wait();
        double nl[B];
        int bs[B];
        auto one = [&](int r) {
          const float *a = l0.data() + static_cast<size_t>(r) * V0, *b = l1.data() + static_cast<size_t>(r) * V1;
          auto at = [&](int j) { return 20.f * std::tanh((j < V0 ? a[j] : b[j - V0]) * (0.19611613513818404f / 20.f)); };  // output_multiplier, softcap
          float mx = -1e30f;
          int best = 0;
          for (int j = 0; j < V; ++j)
            if (const float v = at(j); v > mx) mx = v, best = j;
          double z = 0;
          for (int j = 0; j < V; ++j) z += std::exp(static_cast<double>(at(j) - mx));
          const int tk = toks[static_cast<size_t>(ev0 + p + r + 1)];
          nl[r] = std::log(z) - (at(tk) - mx), bs[r] = best;
        };
        std::vector<std::thread> th;
        for (int w = 0; w < 8; ++w)
          th.emplace_back([&, w] {
            for (int r = w; r < R; r += 8) one(r);
          });
        for (auto &x : th) x.join();
        for (int r = 0; r < R; ++r) {
          sum += nl[r], hit += bs[r] == toks[static_cast<size_t>(ev0 + p + r + 1)];
          if (f) std::fprintf(f, "%.5f %d\n", nl[r], bs[r]);
        }
      }
      if (f) std::fclose(f);
      std::printf("eval: %d positions, mean loss %.5f, top-1 %.4f\n", n, sum / n, static_cast<double>(hit) / n);
    };
    auto wave_prefill = [&]() {
      wprof = std::getenv("GLIM_WPROF") && std::atoi(std::getenv("GLIM_WPROF"));
      std::thread tb([&] {
        for (size_t c = 0; c < plan.size(); ++c) {
          if (serve && g_cancel) break;
          if (plan[c].card == 1) wave_block(wc[1], static_cast<int>(c));
        }
      });
      for (size_t c = 0; c < plan.size(); ++c) {
        if (serve && g_cancel) break;
        if (plan[c].card == 0) wave_block(wc[0], static_cast<int>(c));
      }
      tb.join();
      for (WCard &x : wc) {  // nothing reads the plan or the tokens past this point
        if (x.hf.valid()) x.hf.get();
        x.hc[0] = x.hc[1] = -1;
      }
      if (wprof) {
        static const char *nm[16] = {"embed", "qgkv", "wait", "copy-in", "kv", nullptr, "q", "att-window", "att-global", "o", "norm1", "glu60", "down60", "glu-rest", "down-rest", "norm2"};
        for (int cd = 0; cd < 2; ++cd) {
          int nb = 0, nr = 0;
          for (const Blk &b : plan) if (b.card == cd) ++nb, nr += b.R;
          if (!nb) continue;
          double s = 0;
          for (double v : wpt[cd]) s += v;
          std::fprintf(stderr, "wave %s: %d blocks %d rows, host wait %.1f ms, stages %.1f ms (%.1f tok/s) |", cd ? "B50" : "B60", nb, nr, wwait[cd], s, s > 0 ? nr * 1e3 / s : 0.0);
          for (int i = 0; i < 16; ++i)
            if (nm[i]) std::fprintf(stderr, " %s %.1f", nm[i], wpt[cd][i] / nb);
          std::fprintf(stderr, " ms per block\n");
          std::fill(wpt[cd], wpt[cd] + 16, 0.0), wwait[cd] = 0;
        }
      }
      if (serve && g_cancel) return 0;
      for (const Blk &bk : plan)
        if (bk.card == 1) have1 = bk.p0 + bk.R;
      const Blk &last = plan.back();
      if (last.card == 1) {  // the B60 decodes: the last block's K / V and its last hidden row come over
        size_t off_t = 0, nt_b = 0;
        tiles_of(last, &off_t, &nt_b);
        make_room(0, q0, last.p0, last.R);
        for (int l = 0; l < L; ++l) {
          const size_t tb_l = tile_bytes(l);
          const size_t lb_b = l % 4 != 3 ? static_cast<size_t>(kbase[0]) / kTile * KVH * tb_l : 0;
          const size_t off_b = off_t * tb_l, bytes = nt_b * tb_l;
          q0.memcpy(reinterpret_cast<uint8_t *>(KL[0][static_cast<size_t>(l)]) + off_b - lb_b, wc[1].hk + static_cast<size_t>(l) * wtb, bytes);
          q0.memcpy(reinterpret_cast<uint8_t *>(VL[0][static_cast<size_t>(l)]) + off_b - lb_b, wc[1].hv + static_cast<size_t>(l) * wtb, bytes);
        }
        wc[1].q->memcpy(wc[1].hk, wc[1].xn + static_cast<size_t>(last.R - 1) * H, H * 2).wait();
        q0.memcpy(xn, wc[1].hk, H * 2);
        return head1(xn);
      }
      return head1(xn + static_cast<size_t>(last.R - 1) * H);
    };
    // --serve: WDDM takes an idle card's VRAM away after ~2 min and the next request would run past the 2 s TDR (Windows
    // resets the GPU); an empty kernel on each card every 10 s keeps it resident
    struct KeepAlive {
      std::atomic<bool> stop{false};
      std::thread th;
      ~KeepAlive() {
        stop = true;
        if (th.joinable()) th.join();
      }
    } ka;
    if ((serve || split || wave) && !std::getenv("GLIM_NOKA"))
      ka.th = std::thread([&] {
        for (int i = 0; !ka.stop; ++i) {
          std::this_thread::sleep_for(std::chrono::milliseconds(100));
          if (i % 100 != 99) continue;
          q0.parallel_for(sycl::range<1>(1), [=](sycl::id<1>) SYCL_ESIMD_KERNEL {});
          if (split || wave) fab.compute(1).parallel_for(sycl::range<1>(1), [=](sycl::id<1>) SYCL_ESIMD_KERNEL {});
        }
      });
    // The kept context as a file: the KV of positions [0, P) (P = nP down to a multiple of 256; the window layers from P - WIN on)
    // and the drafter's feature ring. A loaded file is what the last request would have left.
    struct SnapHead {
      char magic[8];
      int32_t P, lo, hf_lo, kvq4, layers, win;
    };
    auto snap_io = [&](std::FILE *f, bool save, int P, int lo) {
      std::vector<uint8_t> buf;
      for (int l = 0; l < L; ++l) {
        const bool local = l % 4 != 3;
        const size_t tb_l = tile_bytes(l) * KVH;
        const int a = local ? lo : 0;
        for (int kv = 0; kv < 2; ++kv) {
          for (int p = a; p < P;) {  // 64K positions at a time
            const int e = std::min(P, p + 65536);
            const size_t n = static_cast<size_t>(e - p) / kTile * tb_l;
            buf.resize(n);
            auto at = [&](int c) { return reinterpret_cast<uint8_t *>((kv ? VL : KL)[c][static_cast<size_t>(l)]) + static_cast<size_t>(p - (local ? kbase[c] : 0)) / kTile * tb_l; };
            if (save) {
              q0.memcpy(buf.data(), at(0), n).wait();
              if (std::fwrite(buf.data(), 1, n, f) != n) throw std::runtime_error("write failed (disk full?)");
            } else {
              if (std::fread(buf.data(), 1, n, f) != n) throw std::runtime_error("short file");
              q0.memcpy(at(0), buf.data(), n).wait();
              if (wave && e <= ctxc[1]) wc[1].q->memcpy(at(1), buf.data(), n).wait();
            }
            p = e;
          }
        }
      }
      if (df) {
        const size_t n = hfeat.size() * 2;
        if ((save ? std::fwrite(hfeat.data(), 1, n, f) : std::fread(hfeat.data(), 1, n, f)) != n) throw std::runtime_error("the drafter's ring: short file or full disk");
      }
    };
    auto kv_save = [&](const std::string &path) {
      const int P = pv_ok ? nP / 256 * 256 : 0, lo = std::max(0, P - WIN);
      if (P < 256 || kbase[0] > lo) throw std::runtime_error("no context to save");
      std::FILE *f = std::fopen(path.c_str(), "wb");
      if (!f) throw std::runtime_error("cannot open " + path);
      std::unique_ptr<std::FILE, int (*)(std::FILE *)> own(f, std::fclose);
      const SnapHead h{{'G', 'L', 'M', 'K', 'V', '0', '1', 0}, P, lo, std::max(lo, hf_hi - WIN), kvq4, L, WIN};
      std::fwrite(&h, sizeof h, 1, f);
      std::fwrite(prev.data(), 4, static_cast<size_t>(P), f);
      snap_io(f, true, P, lo);
    };
    auto kv_load = [&](const std::string &path) {
      std::FILE *f = std::fopen(path.c_str(), "rb");
      if (!f) throw std::runtime_error("cannot open " + path);
      std::unique_ptr<std::FILE, int (*)(std::FILE *)> own(f, std::fclose);
      SnapHead h{};
      if (std::fread(&h, sizeof h, 1, f) != 1 || std::memcmp(h.magic, "GLMKV01", 8) || h.kvq4 != kvq4 || h.layers != L || h.win != WIN || h.P < 256 || h.P % 256 || h.P + 512 > ctx)
        throw std::runtime_error("not a context of this model and settings");
      pv_ok = false;
      prev.resize(static_cast<size_t>(h.P));
      if (std::fread(prev.data(), 4, prev.size(), f) != prev.size()) throw std::runtime_error("short file");
      k8hi = -1, kbase[0] = kbase[1] = h.lo;
      snap_io(f, false, h.P, h.lo);
      nP = h.P, have1 = wave ? std::min(h.P, ctxc[1]) / 65536 * 65536 : 0;
      if (wave && h.P <= ctxc[1]) have1 = h.P;
      hf_hi = h.P, hf_lo = h.hf_lo, hf_hi_a.store(hf_hi);
      pv_ok = true;
    };
    const bool nostop = std::getenv("GLIM_NOSTOP") != nullptr;  // bench: requests run to their token count
    std::vector<Img> next_imgs;
    for (bool first = true;; first = false) {  // one pass, or one per request (--serve)
    if (serve) {
      g_cancel = 0;
      if (first) std::printf("READY\n"), std::fflush(stdout);
      std::string line;
      if (!std::getline(std::cin, line)) return 0;
      if (line.rfind("SAVE ", 0) == 0 || line.rfind("LOAD ", 0) == 0) {  // the kept context to / from a file
        std::string err;
        try {
          line[0] == 'S' ? kv_save(line.substr(5)) : kv_load(line.substr(5));
        } catch (const std::exception &e) {
          err = e.what();
        }
        if (err.empty()) std::printf("OK %d\n", nP);
        else std::printf("ERR %s\n", err.c_str());
        std::fflush(stdout);
        continue;
      }
      if (line.rfind("ATT ", 0) == 0) {  // bench: the B50's part of a deep context's attention, from the next request on
        b50att = static_cast<float>(std::atof(line.c_str() + 4));
        std::printf("OK\n"), std::fflush(stdout);
        continue;
      }
      if (line.rfind("ENV ", 0) == 0 || line.rfind("BLK ", 0) == 0) {  // bench: a switch read per request | the cards' rows per block (within the start's)
        static const int b0 = batch, w0 = wave;
        const size_t eq = line.find('=');
        if (line[0] == 'E' && eq != std::string::npos) setenv(line.substr(4, eq - 4).c_str(), line.c_str() + eq + 1, 1);
        if (int b = 0, w = 0; line[0] == 'B' && std::sscanf(line.c_str(), "BLK %d %d", &b, &w) == 2)
          batch = std::clamp(b / kTile * kTile, 64, b0), wave = std::clamp(w / kTile * kTile, 64, w0);
        std::printf("OK\n"), std::fflush(stdout);
        continue;
      }
      if (line.rfind("IMG ", 0) == 0) {  // IMG pos n hash(hex): an image of the next request; its vectors are asked for with NEED
        std::istringstream iq(line.substr(4));
        Img g{-1, 0, 0, {}};
        iq >> g.pos >> g.n >> std::hex >> g.hash;
        next_imgs.push_back(std::move(g));
        continue;
      }
      std::istringstream rq(line);
      int g = 0;
      rq >> g;
      toks.clear();
      for (int tk; rq >> tk;) toks.push_back(tk);
      imgs = std::move(next_imgs), next_imgs.clear();
      bool bad = toks.empty() || static_cast<int>(toks.size()) + 2 > ctx;
      for (const int tk : toks) bad = bad || tk < 0 || tk >= V;
      for (const Img &im : imgs) bad = bad || im.pos < 0 || im.n < 1 || static_cast<size_t>(im.pos) + static_cast<size_t>(im.n) >= toks.size();
      if (bad) {
        std::printf("ERR prompt empty, out of range or longer than the context (%d)\n", ctx), std::fflush(stdout);
        continue;
      }
      for (const Img &im : imgs)
        for (int i = 0; i < im.n; ++i) toks[static_cast<size_t>(im.pos + i)] = img_id(im.hash, i);
      gen = std::clamp(g, 1, ctx - static_cast<int>(toks.size()));
      // Reuse the common prefix from the previous turn including its generated tokens (kept in the circular hfeat ring).
      int P = 0;
      if (pv_ok && !std::getenv("GLIM_NOREUSE")) {
        const int n = static_cast<int>(std::min(toks.size(), prev.size()));
        while (P < n && toks[static_cast<size_t>(P)] == prev[static_cast<size_t>(P)]) ++P;
        P = std::min({P, nP, static_cast<int>(toks.size()) - 1}) / 256 * 256;  // the blocks start on a tile, as they do from 0
        // Keep the full target KV cache whenever the sliding local window still covers P - WIN.
        if (P < 256 || kbase[0] > std::max(0, P - WIN)) P = 0;
      }
      // The vectors of the images that are not in the kept context: NEED k -> a file of n x H float32 ("-": there is none). Nothing of the
      // context has changed yet, so a failure leaves it as it was.
      std::string ierr;
      for (size_t k = 0; k < imgs.size() && ierr.empty(); ++k) {
        Img &im = imgs[k];
        if (im.pos + im.n <= P) continue;
        std::printf("NEED %zu\n", k), std::fflush(stdout);
        if (!std::getline(std::cin, line)) return 0;
        im.rows.resize(static_cast<size_t>(im.n) * H);
        std::unique_ptr<std::FILE, int (*)(std::FILE *)> f(line == "-" ? nullptr : std::fopen(line.c_str(), "rb"), std::fclose);
        if (!f || std::fread(im.rows.data(), 4, im.rows.size(), f.get()) != im.rows.size() || std::fgetc(f.get()) != EOF) ierr = "image " + std::to_string(k) + ": no vectors";
        for (const float x : im.rows)
          if (!std::isfinite(x)) ierr = "image " + std::to_string(k) + ": not finite";
      }
      if (!ierr.empty()) {
        std::printf("ERR %s\n", ierr.c_str()), std::fflush(stdout);
        continue;
      }
      pv_ok = false;
      if (P == 0) k8hi = -1, kbase[0] = kbase[1] = 0, have1 = 0, hf_lo = 0, hf_hi = 0, hf_hi_a.store(0);
      pstart = P, k8hi = -1;
      nP = static_cast<int>(toks.size()), fbase = std::max(0, nP - WIN);
      if (P > 0 && df) {
        // Use all contiguous kept drafter features ending at P; never drop the target KV cache just because the ring slid by a few tokens.
        fvalid = (hf_hi >= P && hf_lo < P) ? std::max(fbase, hf_lo) : P;
        hf_hi = std::min(hf_hi, P);
        hf_hi_a.store(hf_hi);
      } else {
        fvalid = fbase;
      }
      if (wave) {
        // the B50 joins when the new part is more than a block and fits its context; the positions it lacks come from the B60
        b50ok = P == 0 || (nP - P > batch && P + batch + wave <= ctxc[1]);
        if (P > 0 && b50ok) {
          auto &q1 = *wc[1].q;
          const int lo = std::max(0, (P - WIN) / 256 * 256);
          auto xfer = [&](int l, int a, int b, int b0, int b1) {
            if (b <= a) return;
            const size_t tb_l = tile_bytes(l);
            const size_t t0 = static_cast<size_t>(a) / kTile, t1 = static_cast<size_t>(b + kTile - 1) / kTile, n = (t1 - t0) * KVH * tb_l;
            xbuf.resize(n);
            for (int kv = 0; kv < 2; ++kv) {
              const uint8_t *s = reinterpret_cast<const uint8_t *>((kv ? VL[0] : KL[0])[static_cast<size_t>(l)]) + (t0 - static_cast<size_t>(b0) / kTile) * KVH * tb_l;
              uint8_t *d = reinterpret_cast<uint8_t *>((kv ? VL[1] : KL[1])[static_cast<size_t>(l)]) + (t0 - static_cast<size_t>(b1) / kTile) * KVH * tb_l;
              q0.memcpy(xbuf.data(), s, n).wait();
              q1.memcpy(d, xbuf.data(), n).wait();
            }
          };
          const int h1 = std::min(have1, P);
          for (int l = 0; l < L; ++l) {
            if (l % 4 != 3) xfer(l, lo, P, kbase[0], lo);
            else xfer(l, h1, P, 0, 0);
          }
          kbase[1] = lo, have1 = P;
        }
        if (P > 0 && !b50ok) have1 = std::min(have1, P);
        make_plan();
        for (auto &x : wc)
          for (auto &d : x.done) d.store(-1);
      }
    }
    auto is_stop = [&](int tk) { return !nostop && (tk == 200001 || tk == 200008); };  // <|end_of_text|>, <|eot|>
    auto emit = [&](int tk) {
      if (serve) std::printf("T %d\n", tk), std::fflush(stdout);
    };
    const double t0 = now_ms();
    pf_t0 = t0;
    pf_done.store(pstart);
    if (serve) {
      std::lock_guard<std::mutex> lk(pf_mu);
      std::printf("PF %d %d %d 0.0\n", pstart, nP, pstart);
      std::fflush(stdout);
    }
    int next = 0;
    b50st = 0;
    if (wave) next = wave_prefill();
    auto b50_share = [&] {
      const float part = b50att * static_cast<float>(toks.size());  // the link costs it about 14K keys; a deep context ends together at 0.355 of them
      const int want = std::min(static_cast<int>(std::min(part - 14000.f, 0.71f * part)), have1);
      b50st = ascr1 && want >= 8192 ? want / 64 : 0;
    };
    b50_share();
    for (int i = pstart, n = static_cast<int>(toks.size()); i < n && !wave;) {
      if (serve && g_cancel) break;
      const int R = std::min(batch, n - i);
      next = step(toks.data() + i, R, i, i + R == n);
      stash(q0, fdev, i, R, fbase);
      emit_pf(R);
      i += R;
    }
    imgs.clear();
    if (serve && g_cancel) {
      k8hi = -1, kbase[0] = kbase[1] = 0, have1 = 0, hf_lo = 0, hf_hi = 0, hf_hi_a.store(0), pv_ok = false;
      std::printf("END %zu 0 %.1f 0.0 0 %d\n", toks.size(), now_ms() - t0, pstart), std::fflush(stdout);
      continue;
    }
    if (df) {
      hf_hi = std::max(hf_hi_a.load(), nP);
      hf_lo = std::max(0, hf_hi - WIN);
      hf_hi_a.store(hf_hi);
      // the prompt's last WIN positions from the circular ring into the drafter's rings
      for (int a = fvalid; a < nP;) {
        const int slot = a % WIN;
        const int R = std::min({kPf, nP - a, WIN - slot});
        q0.memcpy(fdev, hfeat.data() + static_cast<size_t>(slot) * 5 * H, static_cast<size_t>(R) * 5 * H * 2);
        hrec[k::kDfRecCtx] = a, hrec[k::kDfRecSlot] = 0;
        q0.memcpy(drec, hrec.data(), static_cast<size_t>(k::kSegRec) * 4);
        df_ctx(R);
        q0.wait();
        a += R;
      }
    }
    if (std::getenv("GLIM_ROWCHK")) {
      static const char *nm[8] = {"xn (layer input)", "q|gate|k|v", "attend", "o", "xn2 (post-attn norm)", "gate-up swiglu", "down (B60 part)", "res (after MLP)"};
      const auto &nmz = nm;
      int rw[kRowsMax], pr2[kRowsMax];
      rw[0] = next;
      for (int i = 1; i < kRowsMax; ++i) rw[i] = toks[static_cast<size_t>(i) % toks.size()];
      const int pos = static_cast<int>(toks.size());
      std::vector<uint64_t> ref, cur;
      chk = &ref;
      step(rw, 1, pos, false, pr2);
      std::printf("rowchk: 1 row -> token %d\n", pr2[0]);
      for (int R : {1, 2, 4, 8, 12, 16}) {
        if (R > kRowsMax) break;
        cur.clear();
        chk = &cur;
        step(rw, R, pos, false, pr2);
        size_t d = 0;
        while (d < ref.size() && d < cur.size() && ref[d] == cur[d]) ++d;
        if (d == ref.size()) std::printf("rowchk: %2d rows: row 0 identical at every stage (token %d)\n", R, pr2[0]);
        else std::printf("rowchk: %2d rows: first difference at layer %zu, stage %s (token %d)\n", R, d / 8, nm[d % 8], pr2[0]);
      }
      // every step size: its first, middle and last rows against the same tokens going one by one
      std::vector<std::vector<uint64_t>> refs(kRowsMax);
      for (int j = 0; j < kRowsMax; ++j) {
        chk = &refs[static_cast<size_t>(j)], chrow = 0;
        step(rw + j, 1, pos + j, false, pr2);
      }
      for (int R = 1; R <= kRowsMax; R += R < 17 ? 1 : 5)
        for (int j : {0, R / 2, R - 1}) {
          int rg[kRowsMax];
          for (int i = 0; i < kRowsMax; ++i) rg[i] = rw[kRowsMax - 1 - i] + 7;
          chk = nullptr;
          step(rg, kRowsMax, pos, false, pr2);  // other tokens' K / V left past the position, as a rejected draft leaves them
          cur.clear(), chk = &cur, chrow = j;
          step(rw, R, pos, false, pr2);
          chrow = 0;
          const auto &rf = refs[static_cast<size_t>(j)];
          size_t d = 0;
          while (d < rf.size() && d < cur.size() && rf[d] == cur[d]) ++d;
          if (d != rf.size()) std::printf("rowchk: %2d rows, row %2d: first difference at layer %zu, stage %s\n", R, j, d / 8, nm[d % 8]);
        }
      std::printf("rowchk: sizes 1..32 done\n");
      if (df && dtree) {  // a step with branches: every row against its own path going one token by one
        constexpr int par[16] = {-1, 0, 1, 2, 3, 1, 5, 0, 4, 6, 7, 9, 3, 12, 8, 14}, nm = 5;
        int bad = 0;
        for (int s : {0, 2, 5, 9, 12, 15}) {
          const int p = pos - s;
          Forks fk;
          fk.nm = nm;
          int tk[16];
          for (int r = 0; r < 16; ++r) {
            tk[r] = toks[static_cast<size_t>(37 * r + 11 * s + 5) % toks.size()];
          }
          fk.fill(par, 16);
          for (int r = 0; r < 16; ++r) {
            int path[16], n = 0;
            for (int x = r; x >= 0; x = par[x]) path[n++] = tk[x];
            std::reverse(path, path + n);
            chk = nullptr, chrow = 0;
            for (int i = 0; i + 1 < n; ++i) step(path + i, 1, p + i, false, pr2);
            ref.clear(), chk = &ref;
            const int want1 = step(path + n - 1, 1, p + n - 1, false, pr2);
            cur.clear(), chk = &cur, chrow = r;
            step(tk, 16, p, false, pr2, &fk);
            size_t d = 0;
            while (d < ref.size() && d < cur.size() && ref[d] == cur[d]) ++d;
            if (d != ref.size() || pr2[r] != want1) ++bad, std::printf("rowchk: branches at %d, row %d: first difference at layer %zu, stage %s\n", p, r, d / 8, nmz[d % 8]);
          }
        }
        std::printf("rowchk: branches done, %d rows differ of 96\n", bad);
      }
      return 0;
    }
    const double t1 = now_ms();
    if (evalm) {
      std::printf("prefill %zu tokens %.1f tok/s\n", toks.size(), toks.size() / ((t1 - t0) / 1e3));
      eval_nll(std::getenv("GLIM_EVAL"));
      return 0;
    }
    st_ms = emb_ms = sub_ms = dsub_ms = 0;
    // Decode. The drafts (the drafter's, or a passage copied from the context) ride in the step as extra rows; the model's own argmax of each row decides
    // how many stand, so the text is the greedy one. Rejected rows leave K / V past the accepted position: masked, then overwritten.
    std::vector<int> out, seen = toks;
    int nsteps = 0, ndraft = 0, nacc = 0, nlk = 0, nside = 0;
    double ebase = 24.0, ecal = 1.0, epred = 0, epe = 0, eae = 0, spred = 0, sacc = 0;
    int prc = 0, pcp0 = 0;  // the last step's verified rows (their features are fdev's rows 0..) and the first one's position
    // The latest of the longest earlier occurrences of the text's end (cpmin tokens or more, compared up to 24): what followed it
    auto copy_long = [&](int K, int *d) {
      const int n = static_cast<int>(seen.size()), last = seen.back();
      int best = -1, bl = 0;
      for (int i = n - 2; i >= cpmin - 1 && bl < 24; --i) {
        if (seen[static_cast<size_t>(i)] != last) continue;
        int g = 1;
        while (g < 24 && i - g >= 0 && seen[static_cast<size_t>(i - g)] == seen[static_cast<size_t>(n - 1 - g)]) ++g;
        if (g > bl) best = i, bl = g;
      }
      if (bl < cpmin) return 0;
      const int cnt = std::min(K, n - 1 - best);
      std::copy_n(seen.begin() + best + 1, cnt, d);
      return static_cast<int>(std::find_if(d, d + cnt, [&](int x) { return x >= V; }) - d);  // no image positions
    };
    while (static_cast<int>(out.size()) < gen) {
      out.push_back(next);
      seen.push_back(next);
      emit(next);
      if (serve && is_stop(next)) break;
      const int left = gen - static_cast<int>(out.size());
      if (left <= 0 || (serve && g_cancel)) break;
      int rows[kRowsMax], pr[kRowsMax], up[16]{};  // up: a row's parent, in a step with branches
      float cf[kRowsMax];
      Forks fk;
      const bool use_tree = df && dtree > 0;
      // ms of R rows over a step of one, as measured (GLIM_STEPS=1): the ninth row is a second DPAS over all of the context's keys, the
      // seventeenth a second launch of the attention, the 25th a third one of the MLP's; a side row brings its own copies
      const double kctx = static_cast<double>(seen.size()) * 1e-3;
      auto ecost = [&](int R, bool side = false) {
        return std::min(0.125 + 0.00127 * kctx, 0.27) * (std::min(R, 16) - 1) + (R > 8 ? 0.5 + 0.0068 * kctx : 0.0) + (R > 16 ? 1.6 + 0.02 * kctx + 0.3 * (R - 16) : 0.0) +
               (R > 24 ? 1.6 + 0.012 * kctx : 0.0) + (side ? std::max(0.6 - 0.003 * kctx, 0.2) : 0.0);
      };
      rows[0] = next;
      const int pos = static_cast<int>(seen.size()) - 1;
      int d = df && cpmin > 0 && left > 1 ? copy_long(std::min(cpmax, left - 1), rows + 1) : 0;
      bool step_is_tree = false;
      if (df) {  // the last step's verified rows join the drafter's context; without copied drafts, a block from `next`
        const bool want_tree = use_tree && d == 0 && left > 1;
        Picks tr;
        const int nd = df_draft(next, pos, d > 0 ? 0 : std::min(dfB, left), prc, pcp0, rows + 1, cf,
                                want_tree ? &tr : nullptr);
        if (d > 0) nlk += d;
        else {
          d = nd;
          if (want_tree) {
            // the nodes to verify: as many as give the most expected tokens per ms. The likeliest path becomes the main chain (rows 1..),
            // the others follow as side rows.
            const double dms = df_ms / std::max(df_passes, 1);
            double et = 1, best = 0;
            int bn = 0, trunk = 0;
            bool side = false;
            for (int n = 0; n <= nd; ++n) {
              if (n > 0) {
                et += tr.p[n];
                if (tr.parent[n] == trunk) trunk = n;
                else side = true;
              }
              const double rate = et / (ebase + dms + ecost(1 + n, side));
              if (rate > best) best = rate, bn = n;
            }
            d = bn;
            int at[16]{};  // node -> row
            int cur = 0;
            fk.nm = 1;
            for (int n = 1; n <= d; ++n)
              if (tr.parent[n] == cur) cur = n, at[n] = fk.nm++;
            int r = fk.nm;
            for (int n = 1; n <= d; ++n)
              if (!at[n]) at[n] = r++;
            for (int n = 1; n <= d; ++n) {
              const int a = at[n], b = at[tr.parent[n]];
              rows[a] = tr.tok[n], up[a] = b;
            }
            fk.fill(up, 1 + d);
            step_is_tree = d >= fk.nm;  // without side rows: a chain, as ever
          }
          if (!want_tree && dauto && nd > 0) {
            // The prefix to verify: draft j stands with probability cp_j = prod conf (x the running calibration); a step
            // of R rows costs base + slope(R) R (measured as it runs). The n with the most expected tokens per ms.
            const double dms = df_ms / std::max(df_passes, 1);
            double cpj = 1, et = 1, best = 0;
            int bn = 0;
            for (int n = 0; n <= nd; ++n) {
              if (n > 0) cpj *= std::min(1.0, cf[n - 1] * ecal), et += cpj;
              const int R = 1 + n;
              const double rate = et / (ebase + dms + ecost(R));
              if (rate > best) best = rate, bn = n;
            }
            d = bn;
            double c2 = 1;
            epred = 0;
            for (int j = 0; j < d; ++j) c2 *= std::min(1.0, static_cast<double>(cf[j])), epred += c2;
          }
        }
      }
      const double tst = now_ms();
      step(rows, 1 + d, pos, false, pr, step_is_tree ? &fk : nullptr);
      {
        const int R = 1 + d;
        const double ms = now_ms() - tst, b = ms - ecost(R, step_is_tree);
        static const bool plog = std::getenv("GLIM_STEPS");
        if (plog) std::fprintf(stderr, "STEP %d %d %d %.3f\n", pos, R, step_is_tree ? fk.nm : R, ms);
        ebase = nsteps < 2 ? ebase : 0.9 * ebase + 0.1 * b;
      }
      int m = 0;
      bool stopped = false;
      if (step_is_tree) {
        RowList acc;
        int cur = 0;
        while (!stopped) {
          int c = 1;
          while (c <= d && !(up[c] == cur && rows[c] == pr[cur])) ++c;
          if (c > d) break;
          cur = c;
          acc.r[++m] = static_cast<uint8_t>(c);
          out.push_back(rows[c]), seen.push_back(rows[c]);
          emit(rows[c]);
          stopped = serve && is_stop(rows[c]);
        }
        next = pr[cur];
        if (cur >= fk.nm) {  // the accepted path ends on a side row: its copy of the last tiles is the context's now, its features the accepted rows
          ++nside;
          int sx[16], sp[16], sn = 0;  // the path's side rows and their places
          for (int i = 1; i <= m; ++i)
            if (acc.r[i] >= fk.nm) sx[sn] = acc.r[i] - fk.nm, sp[sn++] = pos - kbase[0] + i;
          k8hi = pos + m + 1;
          for (int l = 0; l < L; ++l) {
            const size_t i = static_cast<size_t>(l);
            const bool local = l % 4 != 3;
            if (local && kvq4) {
              glimmer::wd_commit(q0, sn, sx, sp, wkv[i], side_kv(l));
              continue;
            }
            const int pk = local ? pos - kbase[0] : pos, nt = (pk + m) / kTile - pk / kTile + 1;
            const size_t tb = static_cast<size_t>(KVH) * (!local && kvq4 ? glimmer::kAttnQ4TileBytes : glimmer::kAttnBf16TileBytes), from = (cur - fk.nm) * tb * glimmer::kSideTiles;
            q0.memcpy(reinterpret_cast<uint8_t *>(KL[0][i]) + pk / kTile * tb, reinterpret_cast<uint8_t *>(Kt[i]) + from, nt * tb);
            q0.memcpy(reinterpret_cast<uint8_t *>(VL[0][i]) + pk / kTile * tb, reinterpret_cast<uint8_t *>(Vt[i]) + from, nt * tb);
          }
          feat_compact(q0, m + 1, acc, fdev, ftmp);
          q0.memcpy(fdev, ftmp, static_cast<size_t>(m + 1) * 5 * H * 2);
        }
      } else {
        while (m < d && rows[1 + m] == pr[m]) ++m;
        for (int i = 0; i < m && !stopped; ++i) {
          out.push_back(rows[1 + i]), seen.push_back(rows[1 + i]);
          emit(rows[1 + i]);
          stopped = serve && is_stop(rows[1 + i]);
        }
        next = pr[m];
      }
      ++nsteps, ndraft += d, nacc += m;
      if (df && dauto && d > 0 && !use_tree) {  // calibration: accepted against predicted, a slow average
        spred += epred, sacc += m;
        epe = 0.95 * epe + 0.05 * epred, eae = 0.95 * eae + 0.05 * m;
        if (dauto > 1) ecal = std::clamp((eae + 0.3) / (epe + 0.3), 0.7, 1.4);
      }
      prc = m + 1, pcp0 = pos;
      if (serve && df) {
        stash(q0, fdev, pos, prc, 0);
        hf_hi = hf_hi_a.load();
        hf_lo = std::max(0, hf_hi - WIN);
      }
      if (stopped || (serve && g_cancel)) break;
    }
    const double t2 = now_ms();
    if (serve) {
      prev = seen, pv_ok = true;
      nP = std::max(0, static_cast<int>(seen.size()) - 1);  // seen.back() broke out before step()
      std::printf("END %zu %zu %.1f %.1f %d %d\n", toks.size(), out.size(), t1 - t0, t2 - t1, nsteps, pstart), std::fflush(stdout);
      continue;
    }
    std::printf("GEN:");
    for (const int t : out) std::printf(" %d", t);
    std::printf("\nprefill %zu tokens %.1f tok/s | decode %d tokens %.2f tok/s (%.2f ms per token) | %s | batch %d\n", toks.size(), toks.size() / ((t1 - t0) / 1e3), gen - 1,
                (gen - 1) / ((t2 - t1) / 1e3), (t2 - t1) / (gen - 1), split && wave ? "B60 | B50 blocks, decode split" : split ? "B60 + B50" : wave ? "B60 | B50 blocks" : "B60", batch);
    std::printf("target step %.2f ms (host embedding %.2f ms, launches submitted by %.2f ms; the drafter's by %.2f ms), %d steps, %.2f rows per step\n", st_ms / std::max(nsteps, 1), emb_ms / std::max(nsteps, 1),
                sub_ms / std::max(nsteps, 1), dsub_ms / std::max(df_passes, 1), nsteps, 1.0 + static_cast<double>(ndraft) / std::max(nsteps, 1));
    if (df)
      std::printf("dflash block %d: %d steps for %d tokens (%.2f per step), %d draft rows (%d copied), %d accepted | %d passes, %.2f ms of drafter per step\n", dfB,
                  nsteps, gen - 1, (gen - 1.0) / std::max(nsteps, 1), ndraft, nlk, nacc, df_passes, df_ms / std::max(nsteps, 1));
    if (df && cpmin) std::printf("copies: %d rows\n", nlk);
    if (df && dtree) std::printf("tree: %d of %d steps took a side branch | step base %.1f ms\n", nside, nsteps, ebase);
    else if (df && dauto) std::printf("auto block: predicted %.1f accepted, got %.0f | step base %.1f ms | calibration %.2f\n", spred, sacc, ebase, ecal);
    if (g_tlon) tl_done(0, true);
    if (prof && df) {
      const double n = std::max(df_passes, 1);
      std::printf("drafter ms per pass: context %.2f | embed %.2f | norm+conv %.2f | q,kv,o %.2f | prep+attn %.2f | mlp %.2f | head %.2f | top-16 %.2f | proj+copies %.2f | walk %.2f\n",
                  dpf[0] / n, dpf[1] / n, dpf[2] / n, dpf[3] / n, dpf[4] / n, dpf[5] / n, dpf[6] / n, dpf[7] / n, dpf[8] / n, dpf[9] / n);
    }
    if (prof) {
      const double n = static_cast<double>(toks.size()) + gen - 1;
      std::printf("ms per token: qgkv %.2f | attend %.2f | o %.2f | norms %.2f | gate-up %.2f | down(+peer) %.2f | head %.2f | logits+argmax %.2f\n", pt[0] / n, pt[1] / n,
                  pt[2] / n, pt[3] / n, pt[4] / n, pt[5] / n, pt[6] / n, pt[7] / n);
    }
    if (prof && split)
      std::printf("B50 path, ms per layer-block: x off the B60 %.2f | x onto the B50 %.2f | gate-up %.2f | down %.2f | partial back %.2f\n", pb[0] / (L * 3.0),
                  pb[1] / (L * 3.0), pb[2] / (L * 3.0), pb[3] / (L * 3.0), pb[4] / (L * 3.0));
    if (mail && mail->err) std::printf("link timeout (err %u)\n", mail->err);
    break;
    }
  } catch (const std::exception &e) {
    std::fprintf(stderr, "asymarc-engine: %s\n", e.what());
    return 1;
  }
  return 0;
}
