// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Jose Herbas
// Muse Glimmer 1.5 · the memory's idle time: while a small kernel runs, the first tiles of the next GEMM's weights are asked into the card's L2.
#pragma once
#include <cstddef>
#include <cstdint>
#include <sycl/ext/intel/esimd.hpp>

namespace glimmer {
// Tiles [t0, t1) of a matrix in DPAS order (blocks of 1 KB [k / 128][n / 16]). sides 2: [gate | up], a tile is its pair.
struct Ahead {
  const uint8_t *w = nullptr;
  int runs = 0, ht = 0, t0 = 0, t1 = 0;  // stretches of (t1 - t0) KB, ht KB apart
  uint32_t wait = 0, pace = 0;           // cycles before a thread's first line, and between its lines
  bool any() const { return t1 > t0; }
  int lines() const { return any() ? runs * 2 * (t1 - t0) : 0; }  // of 512 B
};
inline Ahead ahead_of(const uint8_t *w, int n, int k, int sides, int t0, int t1) {
  const int ht = n / 16 / sides;
  return {w, k / 128 * sides, ht, t0 < ht ? t0 : ht, t1 < ht ? t1 : ht};
}
struct AheadAt {  // a thread's place: every step-th line
  int r = 0, at = 0, dr = 0, da = 0, run = 1;
};
inline AheadAt ahead_start(const Ahead &a, int i, int step) SYCL_ESIMD_FUNCTION {
  AheadAt s;
  s.run = 2 * (a.t1 - a.t0);
  s.r = i / s.run, s.at = i - s.r * s.run, s.dr = step / s.run, s.da = step - s.dr * s.run;
  return s;
}
inline bool ahead_one(const Ahead &a, AheadAt &s) SYCL_ESIMD_FUNCTION {  // false: none left
  namespace esimd = sycl::ext::intel::esimd;
  if (s.r >= a.runs) return false;
  const uint8_t *p = a.w + (static_cast<size_t>(s.r) * static_cast<size_t>(a.ht) + static_cast<size_t>(a.t0)) * 1024 + static_cast<size_t>(s.at) * 512;
  esimd::prefetch<uint64_t, 64>(reinterpret_cast<const uint64_t *>(p),
                                esimd::properties{esimd::cache_hint_L1<esimd::cache_hint::uncached>, esimd::cache_hint_L2<esimd::cache_hint::cached>});
  s.r += s.dr, s.at += s.da;
  if (s.at >= s.run) s.at -= s.run, ++s.r;
  return true;
}
inline void ahead_all(const Ahead &a, int i, int step) SYCL_ESIMD_FUNCTION {
  AheadAt s = ahead_start(a, i, step);
  if (!a.wait && !a.pace) {
    while (ahead_one(a, s)) {}
    return;
  }
  namespace esimd = sycl::ext::intel::esimd;
  uint64_t due = esimd::rdtsc() + a.wait;
  while (true) {
    while (esimd::rdtsc() < due) {}
    if (!ahead_one(a, s)) return;
    due += a.pace;
  }
}
constexpr int kAheadItems = 256;  // threads a kernel adds for it
}  // namespace glimmer