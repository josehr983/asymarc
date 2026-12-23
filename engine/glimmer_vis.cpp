// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Jose Herbas
// asymarc-vision: Muse Glimmer 1.5's image encoder on the B60, a process of its own beside asymarc-engine.
//   asymarc-vision --model DIR [--max-tokens N]
// It prints READY and answers requests on stdin, one per line:
//   ENC <rgb file> <width> <height> <out file>   ->   OK <tokens> <columns> <rows> <ms>   |   ERR <text>
// The input is raw RGB8 already at the encoder's size (width and height multiples of 28); the output is tokens x 6656 float32, the
// vectors that take the image's place in the prompt.
//
// The tower: 14 x 14 patches (two temporal slabs, both the same picture), a learned 32 x 32 position grid sampled bilinearly, 50
// pre-norm blocks (hidden 1536, 16 heads, 2-D rope, GELU erf MLP), attention inside windows of 32 x 32 patches except in every
// fourth block and the last (the whole image), then 2 x 2 patches merged, the adapter's two layers and the projection.
// The card holds the checkpoint's own codes (4 bits with a minimum per 32, or int8; 1.5 GB); each block's matrices are widened to
// fp16 in one scratch as the block runs, so the tower never takes its 3.7 GB. The hidden state stays in fp32 and the matrices run on
// fp16 (bf16 hidden states lose the small patches' detail over 50 blocks: 0.985 mean cosine against the fp32 result, not 0.9999).
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include <oneapi/dnnl/dnnl.hpp>
#include <oneapi/dnnl/dnnl_graph.hpp>
#include <oneapi/dnnl/dnnl_graph_sycl.hpp>
#include <oneapi/dnnl/dnnl_sycl.hpp>
#include <sycl/sycl.hpp>

#include "xenithium/model/checkpoint.hpp"
#include "xenithium/rt/fabric.hpp"
#include "xenithium/rt/l0.hpp"

namespace {

using sycl::half;
using xenithium::model::Checkpoint;

constexpr int kH = 1536, kHeads = 16, kHd = kH / kHeads, kI = 8960, kL = 50, kPs = 14, kWin = 32, kPatch = 3 * kPs * kPs, kM = 4 * kH, kA = 4096, kOut = 6656;
constexpr int kBig = 1024, kSmall = 256;  // the linears' row counts: two shapes per matrix whatever the image (the last rows are padding)
constexpr float kEps = 1e-5f;

double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct Maps {
  std::vector<const uint8_t *> base;
  std::vector<size_t> size;
  explicit Maps(const Checkpoint &ck) {
    for (const auto &s : ck.shards()) {
      const int fd = ::open(s.path.c_str(), O_RDONLY);
      if (fd < 0) throw std::runtime_error("open " + s.path);
      void *p = ::mmap(nullptr, s.file_bytes, PROT_READ, MAP_PRIVATE, fd, 0);
      ::close(fd);
      if (p == MAP_FAILED) throw std::runtime_error("mmap " + s.path);
      base.push_back(static_cast<const uint8_t *>(p)), size.push_back(s.file_bytes);
    }
  }
  void close() {
    for (size_t i = 0; i < base.size(); ++i) ::munmap(const_cast<uint8_t *>(base[i]), size[i]);
    base.clear();
  }
};

// oneDNN on the card's queue: matrix products (fp16 in, fp16 or fp32 out) and the fused attention. Both are compiled once per shape.
class Ops {
 public:
  explicit Ops(sycl::queue &q) : q_(q), eng_(dnnl::sycl_interop::make_engine(q.get_device(), q.get_context())), st_(dnnl::sycl_interop::make_stream(eng_, q)) {
    static dnnl::graph::allocator alloc = dnnl::graph::sycl_interop::make_allocator(
        [](size_t n, size_t al, const void *d, const void *c) -> void * {
          return sycl::aligned_alloc_device(std::max<size_t>(al, 64), n, *static_cast<const sycl::device *>(d), *static_cast<const sycl::context *>(c));
        },
        [](void *p, const void *, const void *c, void *e) {
          if (e) static_cast<sycl::event *>(e)->wait();
          sycl::free(p, *static_cast<const sycl::context *>(c));
        });
    geng_ = dnnl::graph::sycl_interop::make_engine_with_allocator(q.get_device(), q.get_context(), alloc);
    gst_ = dnnl::sycl_interop::make_stream(geng_, q);
  }

  // out[m][n] = gelu?(a[m][k] . w[n][k]^T + bias) + res
  template <class O>
  void linear(int m, int n, int k, const half *a, const half *w, const half *bias, bool gelu, const float *res, O *out) {
    using dt = dnnl::memory::data_type;
    using tag = dnnl::memory::format_tag;
    const dt od = std::is_same_v<O, float> ? dt::f32 : dt::f16;
    const dnnl::memory::desc am({m, k}, dt::f16, tag::ab), wm({k, n}, dt::f16, tag::ba), bm({1, n}, dt::f16, tag::ab), om({m, n}, od, tag::ab), rm({m, n}, dt::f32, tag::ab);
    auto [it, fresh] = mm_.try_emplace({m, n, k, (bias ? 1 : 0) | (gelu ? 2 : 0) | (res ? 4 : 0) | (od == dt::f32 ? 8 : 0)});
    if (fresh) {
      dnnl::primitive_attr attr;
      attr.set_deterministic(true);
      dnnl::post_ops po;
      if (gelu) po.append_eltwise(dnnl::algorithm::eltwise_gelu_erf, 0.f, 0.f);
      if (res) po.append_binary(dnnl::algorithm::binary_add, rm);
      attr.set_post_ops(po);
      const dnnl::matmul::primitive_desc pd = bias ? dnnl::matmul::primitive_desc(eng_, am, wm, bm, om, attr) : dnnl::matmul::primitive_desc(eng_, am, wm, om, attr);
      it->second = dnnl::matmul(pd);
    }
    auto mem = [&](const dnnl::memory::desc &d, const void *p) { return dnnl::sycl_interop::make_memory(d, eng_, dnnl::sycl_interop::memory_kind::usm, const_cast<void *>(p)); };
    std::unordered_map<int, dnnl::memory> args = {{DNNL_ARG_SRC, mem(am, a)}, {DNNL_ARG_WEIGHTS, mem(wm, w)}, {DNNL_ARG_DST, mem(om, out)}};
    if (bias) args[DNNL_ARG_BIAS] = mem(bm, bias);
    if (res) args[DNNL_ARG_ATTR_MULTIPLE_POST_OP(gelu ? 1 : 0) | DNNL_ARG_SRC_1] = mem(rm, res);
    dnnl::sycl_interop::execute(it->second, st_, args);
  }

  // every row attends to every row: qkv [n][3][heads][hd] -> o [n][heads][hd]; scale: hd^-0.5 on the card
  void attention(int n, int heads, int hd, const half *qkv, const float *scale, half *o) {
    namespace g = dnnl::graph;
    using lt = g::logical_tensor;
    auto [it, fresh] = at_.try_emplace(n);
    Attn &a = it->second;
    if (fresh) {
      const int64_t row = int64_t(3) * heads * hd;
      const lt::dims sz = {1, heads, n, hd}, st = {n * row, hd, row, 1}, ost = {int64_t(n) * heads * hd, hd, int64_t(heads) * hd, 1}, ssz = {1, heads, n, n};
      a.q = lt(0, lt::data_type::f16, sz, st), a.k = lt(1, lt::data_type::f16, sz, st), a.v = lt(2, lt::data_type::f16, sz, st);
      a.s = lt(3, lt::data_type::f32, lt::dims{1}, lt::layout_type::strided), a.o = lt(4, lt::data_type::f16, sz, ost);
      const lt sc(5, lt::data_type::f32, ssz, lt::layout_type::strided), sd(6, lt::data_type::f32, ssz, lt::layout_type::strided), pr(7, lt::data_type::f16, ssz, lt::layout_type::strided);
      g::op m1(10, g::op::kind::MatMul, "qk"), mu(11, g::op::kind::Multiply, "scale"), sm(12, g::op::kind::SoftMax, "softmax"), m2(13, g::op::kind::MatMul, "pv");
      m1.set_attr<bool>(g::op::attr::transpose_b, true);
      sm.set_attr<int64_t>(g::op::attr::axis, -1);
      m1.add_inputs({a.q, a.k}), m1.add_outputs({sc}), mu.add_inputs({sc, a.s}), mu.add_outputs({sd}), sm.add_inputs({sd}), sm.add_outputs({pr}), m2.add_inputs({pr, a.v}), m2.add_outputs({a.o});
      g::graph gr(dnnl::engine::kind::gpu);
      for (const auto *op : {&m1, &mu, &sm, &m2}) gr.add_op(*op);
      gr.finalize();
      const auto ps = gr.get_partitions();
      if (ps.size() != 1 || !ps[0].is_supported()) throw std::runtime_error("oneDNN did not fuse the attention");
      a.cp = ps[0].compile({a.q, a.k, a.s, a.v}, {a.o}, geng_);
    }
    half *b = const_cast<half *>(qkv);
    const std::vector<g::tensor> in = {g::tensor(a.q, geng_, b), g::tensor(a.k, geng_, b + heads * hd), g::tensor(a.s, geng_, const_cast<float *>(scale)), g::tensor(a.v, geng_, b + 2 * heads * hd)};
    std::vector<g::tensor> out = {g::tensor(a.o, geng_, o)};
    g::sycl_interop::execute(a.cp, gst_, in, out);
  }

  // y = (x - mean) / sqrt(var + eps) x gamma + beta per row
  template <class O>
  void layer_norm(int m, int n, const float *x, const float *gamma, const float *beta, float eps, O *y) {
    q_.parallel_for(sycl::nd_range<1>(static_cast<size_t>(m) * 32, 32), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
      const float *r = x + it.get_group(0) * n;
      O *o = y + it.get_group(0) * n;
      const int l = static_cast<int>(it.get_local_id(0));
      const auto sg = it.get_sub_group();
      float s = 0.f;
      for (int c = l; c < n; c += 32) s += r[c];
      const float mean = sycl::reduce_over_group(sg, s, sycl::plus<float>()) / static_cast<float>(n);
      s = 0.f;
      for (int c = l; c < n; c += 32) s += (r[c] - mean) * (r[c] - mean);
      const float k = sycl::rsqrt(sycl::reduce_over_group(sg, s, sycl::plus<float>()) / static_cast<float>(n) + eps);
      for (int c = l; c < n; c += 32) o[c] = static_cast<O>((r[c] - mean) * k * gamma[c] + beta[c]);
    });
  }

  // q and k of qkv turned in place, halves over the whole head; cs / sn [n][hd / 2]
  void rope(int n, int heads, int hd, const float *cs, const float *sn, half *qkv) {
    const int hf = hd / 2;
    q_.parallel_for(sycl::range<2>(static_cast<size_t>(n), static_cast<size_t>(2 * heads * hf)), [=](sycl::id<2> id) {
      const size_t p = id[0], h = id[1] / hf, i = id[1] % hf;
      half *b = qkv + p * 3 * heads * hd + h * hd;
      const float a = b[i], d = b[i + hf], c = cs[p * hf + i], s = sn[p * hf + i];
      b[i] = static_cast<half>(a * c - d * s), b[i + hf] = static_cast<half>(d * c + a * s);
    });
  }

 private:
  struct Attn {
    dnnl::graph::compiled_partition cp;
    dnnl::graph::logical_tensor q, k, v, s, o;
  };
  sycl::queue &q_;
  dnnl::engine eng_, geng_;
  dnnl::stream st_, gst_;
  std::map<std::array<int, 4>, dnnl::matmul> mm_;
  std::map<int, Attn> at_;
};
// A quantised matrix on the card: w[n][k] = lo[n][k / 32] + scale[n][k / 32] x code (lo null: int8 codes, symmetric)
struct Quant {
  int n = 0, kd = 0;
  const uint8_t *code = nullptr;
  const half *scale = nullptr, *lo = nullptr;
};

class Tower {
 public:
  Tower(const std::string &dir, int max_patches) : ck_(Checkpoint::open(dir, false)), maps_(ck_), loader_(xenithium::l0::Loader::open()), fab_(loader_, {0}, false), q_(fab_.compute(0)), op_(q_) {
    cap_ = (max_patches + 4 * kSmall - 1) / (4 * kSmall) * 4 * kSmall;
    const size_t N = static_cast<size_t>(cap_);
    const auto *pe = reinterpret_cast<const uint16_t *>(raw(V + "patch_embedder.patch_embedding.weight", {kH, 2 * kPatch}));
    std::vector<half> pw(static_cast<size_t>(kH) * kPatch);  // both slabs see the same picture: their sum
    for (size_t r = 0; r < kH; ++r)
      for (size_t c = 0; c < kPatch; ++c) pw[r * kPatch + c] = static_cast<half>(f32(pe[r * 2 * kPatch + c]) + f32(pe[r * 2 * kPatch + kPatch + c]));
    patch_w_ = up<half>(pw.data(), pw.size() * 2);
    const auto *pos = reinterpret_cast<const uint16_t *>(raw(V + "patch_embedder.position_embedding_table.weight", {kWin * kWin, kH}));
    pos_.resize(static_cast<size_t>(kWin) * kWin * kH);
    for (size_t i = 0; i < pos_.size(); ++i) pos_[i] = f32(pos[i]);
    norm(V + "ln_pre", pre_);
    norm(V + "ln_post", post_);
    for (int l = 0; l < kL; ++l) {
      const std::string b = V + "layers." + std::to_string(l) + ".";
      Block &y = blk_[l];
      norm(b + "norm1", y.n1), norm(b + "norm2", y.n2);
      y.qm = quant(b + "attn.q_proj", kH, kH), y.km = quant(b + "attn.k_proj", kH, kH), y.vm = quant(b + "attn.v_proj", kH, kH);
      y.om = quant(b + "attn.proj", kH, kH), y.f1 = quant(b + "mlp.fc1", kI, kH), y.f2 = quant(b + "mlp.fc2", kH, kI);
      y.qkvb = dev<half>(3 * kH);
      int at = 0;
      for (const char *m : {"q_proj", "k_proj", "v_proj"}) at += full(b + "attn." + m + ".bias", {kH}, y.qkvb + at);
      y.ob = full(b + "attn.proj.bias", {kH}), y.f1b = full(b + "mlp.fc1.bias", {kI}), y.f2b = full(b + "mlp.fc2.bias", {kH});
    }
    a1_ = full("model.vision_adapter.fc1.weight", {kA, kM}), a2_ = full("model.vision_adapter.fc2.weight", {kA, kA}), a3_ = full("model.vision_projection.weight", {kOut, kA});
    wqkv_ = dev<half>(static_cast<size_t>(3) * kH * kH), wo_ = dev<half>(static_cast<size_t>(kH) * kH), wf1_ = dev<half>(static_cast<size_t>(kI) * kH), wf2_ = dev<half>(static_cast<size_t>(kH) * kI);
    px_ = dev<half>(N * kPatch), x_ = dev<float>(N * kH), y_ = dev<float>(N * kH), xn_ = dev<half>(N * kH), o_ = dev<half>(N * kH), qkv_ = dev<half>(N * 3 * kH);
    hid_ = dev<half>(static_cast<size_t>(kBig) * std::max(kI, 2 * kA)), out_ = dev<float>((N / 4 + kSmall) * kOut);
    cs_ = dev<float>(N * kHd / 2), sn_ = dev<float>(N * kHd / 2), scale_ = dev<float>(1);
    const float s = 1.f / std::sqrt(static_cast<float>(kHd));
    q_.memcpy(scale_, &s, 4).wait();
    maps_.close();  // all of it is on the card
  }

  int cap() const { return cap_; }
  double gib() const { return static_cast<double>(bytes_) / (1 << 30); }

  // rgb [h][w][3] -> tokens x kOut
  std::vector<float> encode(const uint8_t *rgb, int w, int h) {
    const int gw = w / kPs, gh = h / kPs, N = gw * gh;
    // the windows' patches one after the other: order[i] = the raster patch at place i
    std::vector<int> order;
    std::vector<std::pair<int, int>> wins;  // (first, count)
    for (int wy = 0; wy < gh; wy += kWin)
      for (int wx = 0; wx < gw; wx += kWin) {
        const int from = static_cast<int>(order.size());
        for (int y = wy; y < std::min(gh, wy + kWin); ++y)
          for (int x = wx; x < std::min(gw, wx + kWin); ++x) order.push_back(y * gw + x);
        wins.emplace_back(from, static_cast<int>(order.size()) - from);
      }
    std::vector<half> px(static_cast<size_t>(N) * kPatch);
    std::vector<float> cs(static_cast<size_t>(N) * kHd / 2), sn(cs.size()), pe(static_cast<size_t>(N) * kH);
    half lut[256];
    for (int v = 0; v < 256; ++v) lut[v] = static_cast<half>((static_cast<float>(v) / 255.f - 0.5f) / 0.5f);
    float inv[kHd / 4];
    for (int i = 0; i < kHd / 4; ++i) inv[i] = static_cast<float>(std::pow(10000.0, -2.0 * i / (kHd / 2)));
#pragma omp parallel for
    for (int i = 0; i < N; ++i) {
      const int gy = order[static_cast<size_t>(i)] / gw, gx = order[static_cast<size_t>(i)] % gw;
      half *d = px.data() + static_cast<size_t>(i) * kPatch;
      for (int c = 0; c < 3; ++c)
        for (int y = 0; y < kPs; ++y)
          for (int x = 0; x < kPs; ++x) *d++ = lut[rgb[(static_cast<size_t>(gy * kPs + y) * w + gx * kPs + x) * 3 + c]];
      for (int j = 0; j < kHd / 4; ++j) {
        const float ax = static_cast<float>(gx + 1) * inv[j], ay = static_cast<float>(gy + 1) * inv[j];
        const size_t at = static_cast<size_t>(i) * kHd / 2;
        cs[at + j] = std::cos(ax), sn[at + j] = std::sin(ax), cs[at + kHd / 4 + j] = std::cos(ay), sn[at + kHd / 4 + j] = std::sin(ay);
      }
      auto axis = [](int g, int n, int *a, int *b, float *t) {  // bilinear, half-pixel centres, the edges held
        const float p = (static_cast<float>(g) + 0.5f) * (static_cast<float>(kWin) / static_cast<float>(n)) - 0.5f;
        const int f = static_cast<int>(std::floor(p));
        *a = std::clamp(f, 0, kWin - 1), *b = std::clamp(f + 1, 0, kWin - 1), *t = std::clamp(p - static_cast<float>(*a), 0.f, 1.f);
      };
      int x0, x1, y0, y1;
      float tx, ty;
      axis(gx, gw, &x0, &x1, &tx), axis(gy, gh, &y0, &y1, &ty);
      const float *p00 = &pos_[static_cast<size_t>(y0 * kWin + x0) * kH], *p01 = &pos_[static_cast<size_t>(y0 * kWin + x1) * kH], *p10 = &pos_[static_cast<size_t>(y1 * kWin + x0) * kH],
                  *p11 = &pos_[static_cast<size_t>(y1 * kWin + x1) * kH];
      float *e = pe.data() + static_cast<size_t>(i) * kH;
      for (int c = 0; c < kH; ++c) e[c] = (p00[c] * (1 - tx) + p01[c] * tx) * (1 - ty) + (p10[c] * (1 - tx) + p11[c] * tx) * ty;
    }
    q_.memcpy(px_, px.data(), px.size() * 2);
    q_.memcpy(cs_, cs.data(), cs.size() * 4);
    q_.memcpy(sn_, sn.data(), sn.size() * 4);
    auto *pd = reinterpret_cast<float *>(qkv_);  // the position rows ride in a scratch the first block has not used yet
    q_.memcpy(pd, pe.data(), pe.size() * 4);
    rows(N, [&](int r, int m) { op_.linear(m, kH, kPatch, px_ + S(r) * kPatch, patch_w_, nullptr, false, nullptr, x_ + S(r) * kH); });
    float *x = x_, *y = y_;
    q_.parallel_for(sycl::range<1>(S(N) * kH), [=](sycl::id<1> i) { x[i] += pd[i]; });
    op_.layer_norm(N, kH, x, pre_.g, pre_.b, kEps, y);
    std::swap(x, y);
    for (int l = 0; l < kL; ++l) {
      const Block &b = blk_[l];
      widen(b.qm, wqkv_), widen(b.km, wqkv_ + S(kH) * kH), widen(b.vm, wqkv_ + S(2) * kH * kH);
      widen(b.om, wo_), widen(b.f1, wf1_), widen(b.f2, wf2_);
      op_.layer_norm(N, kH, x, b.n1.g, b.n1.b, kEps, xn_);
      rows(N, [&](int r, int m) { op_.linear(m, 3 * kH, kH, xn_ + S(r) * kH, wqkv_, b.qkvb, false, nullptr, qkv_ + S(r) * 3 * kH); });
      op_.rope(N, kHeads, kHd, cs_, sn_, qkv_);
      if ((l + 1) % 4 == 0 || l == kL - 1) op_.attention(N, kHeads, kHd, qkv_, scale_, o_);
      else
        for (const auto &[from, n] : wins) op_.attention(n, kHeads, kHd, qkv_ + S(from) * 3 * kH, scale_, o_ + S(from) * kH);
      rows(N, [&](int r, int m) { op_.linear(m, kH, kH, o_ + S(r) * kH, wo_, b.ob, false, x + S(r) * kH, y + S(r) * kH); });
      op_.layer_norm(N, kH, y, b.n2.g, b.n2.b, kEps, xn_);
      rows(N, [&](int r, int m) {
        op_.linear(m, kI, kH, xn_ + S(r) * kH, wf1_, b.f1b, true, nullptr, hid_);
        op_.linear(m, kH, kI, hid_, wf2_, b.f2b, false, y + S(r) * kH, x + S(r) * kH);
      });
      if (l % 8 == 7) q_.wait_and_throw();  // short queues: the text engine shares the card
    }
    op_.layer_norm(N, kH, x, post_.g, post_.b, kEps, o_);
    // back to the raster and 2 x 2 patches side by side: m[o][c * 4 + s] = post[place of patch s of cell o][c]
    const int T = N / 4;
    std::vector<int> place(static_cast<size_t>(N)), gather(static_cast<size_t>(N));
    for (int i = 0; i < N; ++i) place[static_cast<size_t>(order[static_cast<size_t>(i)])] = i;
    for (int o = 0; o < T; ++o)
      for (int s = 0; s < 4; ++s) gather[S(o) * 4 + s] = place[S(o / (gw / 2) * 2 + s / 2) * gw + o % (gw / 2) * 2 + s % 2];
    auto *gd = reinterpret_cast<int *>(cs_);
    q_.memcpy(gd, gather.data(), gather.size() * 4);
    half *mg = xn_;
    const half *po = o_;
    q_.parallel_for(sycl::range<2>(S(T), S(kM)), [=](sycl::id<2> id) { mg[id[0] * kM + id[1]] = po[static_cast<size_t>(gd[id[0] * 4 + id[1] % 4]) * kH + id[1] / 4]; });
    rows(T, [&](int r, int m) {
      op_.linear(m, kA, kM, mg + S(r) * kM, a1_, nullptr, true, nullptr, hid_);
      op_.linear(m, kA, kA, hid_, a2_, nullptr, true, nullptr, hid_ + S(kBig) * kA);
      op_.linear(m, kOut, kA, hid_ + S(kBig) * kA, a3_, nullptr, false, nullptr, out_ + S(r) * kOut);
    });
    std::vector<float> res(S(T) * kOut);
    q_.memcpy(res.data(), out_, res.size() * 4).wait_and_throw();
    for (const float &v : res) {
      uint32_t e;
      std::memcpy(&e, &v, 4);
      if ((e & 0x7f800000u) == 0x7f800000u) throw std::runtime_error("the result is not finite");
    }
    return res;
  }

 private:
  struct Norm {
    float *g = nullptr, *b = nullptr;
  };
  struct Block {
    Norm n1, n2;
    Quant qm, km, vm, om, f1, f2;
    half *qkvb = nullptr, *ob = nullptr, *f1b = nullptr, *f2b = nullptr;
  };
  static size_t S(int v) { return static_cast<size_t>(v); }
  static float f32(uint16_t b) {
    const uint32_t v = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &v, 4);
    return f;
  }
  template <class F>
  void rows(int n, F &&f) const {  // [0, n) in calls of kBig rows, then kSmall ones (the last reaches into the padding)
    int r = 0;
    for (; n - r >= kBig; r += kBig) f(r, kBig);
    for (; r < n; r += kSmall) f(r, kSmall);
  }
  const uint8_t *raw(const std::string &name, const std::vector<int> &dims) const {
    const auto &t = ck_.at(name);
    for (size_t i = 0; i < dims.size(); ++i)
      if (static_cast<int>(t.dim(i)) != dims[i]) throw std::runtime_error(name + ": unexpected shape");
    return maps_.base[t.shard] + t.offset;
  }
  template <class T>
  T *dev(size_t n) {
    bytes_ += n * sizeof(T);
    auto *p = static_cast<T *>(fab_.alloc(0, n * sizeof(T) + 64));
    if (!p) throw std::runtime_error("no memory on the card for the image encoder");
    return p;
  }
  template <class T>
  T *up(const void *p, size_t bytes) {
    T *d = dev<T>(bytes / sizeof(T));
    q_.memcpy(d, p, bytes).wait();
    return d;
  }
  int full(const std::string &name, const std::vector<int> &dims, half *to) {  // a bf16 tensor as fp16 (nothing to lose but values under 6e-8)
    size_t n = 1;
    for (const int d : dims) n *= S(d);
    const auto *p = reinterpret_cast<const uint16_t *>(raw(name, dims));
    std::vector<half> h(n);
    for (size_t i = 0; i < n; ++i) h[i] = static_cast<half>(f32(p[i]));
    q_.memcpy(to, h.data(), n * 2).wait();
    return static_cast<int>(n);
  }
  half *full(const std::string &name, const std::vector<int> &dims) {
    size_t n = 1;
    for (const int d : dims) n *= S(d);
    half *to = dev<half>(n);
    full(name, dims, to);
    return to;
  }
  void norm(const std::string &name, Norm &n) {
    std::vector<float> f(kH);
    for (int which = 0; which < 2; ++which) {
      const auto *p = reinterpret_cast<const uint16_t *>(raw(name + (which ? ".bias" : ".weight"), {kH}));
      for (int i = 0; i < kH; ++i) f[S(i)] = f32(p[i]);
      (which ? n.b : n.g) = up<float>(f.data(), f.size() * 4);
    }
  }
  Quant quant(const std::string &name, int n, int kd) {
    Quant m;
    m.n = n, m.kd = kd;
    const bool four = ck_.find(name + ".weight_packed") != nullptr;
    m.code = four ? up<uint8_t>(raw(name + ".weight_packed", {n, kd / 2}), S(n) * kd / 2) : up<uint8_t>(raw(name + ".weight", {n, kd}), S(n) * kd);
    m.scale = up<half>(raw(name + ".weight_scale", {n, kd / 32}), S(n) * kd / 16);
    if (four) m.lo = up<half>(raw(name + ".weight_min", {n, kd / 32}), S(n) * kd / 16);
    return m;
  }
  void widen(const Quant &m, half *w) {
    const int kd = m.kd;
    const uint8_t *code = m.code;
    const half *scale = m.scale, *lo = m.lo;
    q_.parallel_for(sycl::range<2>(S(m.n), S(kd)), [=](sycl::id<2> id) {
      const size_t r = id[0], c = id[1], g = r * (kd / 32) + c / 32;
      const float s = static_cast<float>(scale[g]);
      float v;
      if (lo) v = static_cast<float>((code[(r * kd + c) / 2] >> (4 * (c & 1))) & 15) * s + static_cast<float>(lo[g]);
      else v = static_cast<float>(static_cast<int8_t>(code[r * kd + c])) * s;
      w[r * kd + c] = static_cast<half>(v);
    });
  }

  const std::string V = "model.vision_tower.";
  Checkpoint ck_;
  Maps maps_;
  decltype(xenithium::l0::Loader::open()) loader_;
  xenithium::Fabric fab_;
  sycl::queue &q_;
  Ops op_;
  size_t bytes_ = 0;
  int cap_ = 0;
  std::vector<float> pos_;
  Norm pre_, post_;
  Block blk_[kL];
  half *patch_w_, *a1_, *a2_, *a3_, *wqkv_, *wo_, *wf1_, *wf2_, *px_, *xn_, *o_, *qkv_, *hid_;
  float *x_, *y_, *out_, *cs_, *sn_, *scale_;
};

}  // namespace

int main(int argc, char **argv) {
  std::string dir;
  int max_tokens = 4096;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string a = argv[i], v = argv[i + 1];
    if (a == "--model") dir = v;
    else if (a == "--max-tokens") max_tokens = std::clamp(std::atoi(v.c_str()), 64, 4096);
  }
  if (dir.empty()) return std::fprintf(stderr, "asymarc-vision --model DIR [--max-tokens N]\n"), 2;
  try {
    const double t0 = now_ms();
    Tower tower(dir, max_tokens * 4);
    std::fprintf(stderr, "image encoder: %.2f GiB on the card, loaded in %.0f ms\n", tower.gib(), now_ms() - t0);
    std::printf("READY\n"), std::fflush(stdout);
    for (std::string line; std::getline(std::cin, line);) {
      std::istringstream rq(line);
      std::string cmd, in, out, err;
      int w = 0, h = 0;
      rq >> cmd >> in >> w >> h >> out;
      try {
        if (cmd != "ENC" || out.empty() || w < 28 || h < 28 || w % 28 || h % 28 || static_cast<long>(w) / kPs * (h / kPs) > tower.cap()) throw std::runtime_error("bad request");
        const double t1 = now_ms();
        std::vector<uint8_t> rgb(static_cast<size_t>(w) * h * 3);
        std::unique_ptr<std::FILE, int (*)(std::FILE *)> f(std::fopen(in.c_str(), "rb"), std::fclose);
        if (!f || std::fread(rgb.data(), 1, rgb.size(), f.get()) != rgb.size()) throw std::runtime_error("cannot read the image");
        const std::vector<float> e = tower.encode(rgb.data(), w, h);
        std::unique_ptr<std::FILE, int (*)(std::FILE *)> g(std::fopen(out.c_str(), "wb"), std::fclose);
        if (!g || std::fwrite(e.data(), 4, e.size(), g.get()) != e.size() || std::fflush(g.get())) throw std::runtime_error("cannot write the result");
        std::printf("OK %zu %d %d %.1f\n", e.size() / kOut, w / 28, h / 28, now_ms() - t1);
      } catch (const std::exception &x) {
        std::printf("ERR %s\n", x.what());
      }
      std::fflush(stdout);
    }
  } catch (const std::exception &x) {
    std::printf("ERR %s\n", x.what());
    return 1;
  }
  return 0;
}