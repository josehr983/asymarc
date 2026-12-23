// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Jose Herbas
#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <vector>

#include "xenithium/rt/fabric.hpp"
#include "xenithium/rt/l0.hpp"
using xenithium::Fabric;
static double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }