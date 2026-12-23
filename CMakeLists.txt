# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.28)
project(asymarc VERSION 1.0.0 LANGUAGES CXX)

if(NOT CMAKE_CXX_COMPILER_ID MATCHES "IntelLLVM")
  message(FATAL_ERROR "asymarc needs Intel's icpx (oneAPI DPC++ 2026.2); this is ${CMAKE_CXX_COMPILER_ID}. Use scripts/build.sh")
endif()
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
# Under -fsycl the linker records temporary device objects as dependencies and then deletes them, so every target would
# look out of date and be linked (and compiled for the device) again at every build.
set(CMAKE_LINK_DEPENDS_USE_LINKER OFF)
# Everything lands in build/: the programs find the kernel libraries beside them.
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR})
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR})

set(ASYMARC_SYCL_TARGET spir64_gen CACHE STRING "SYCL ahead-of-time target")
set(ASYMARC_SYCL_DEVICE bmg CACHE STRING "Device to compile for: bmg is Battlemage (Arc Pro B-series)")
set(ASYMARC_LINK_JOBS 4 CACHE STRING "Device compilations in parallel per link; each one takes 1 to 2 GB of RAM")
# One link at a time: each one already runs ASYMARC_LINK_JOBS device compilations.
set_property(GLOBAL PROPERTY JOB_POOLS link=1)
set(CMAKE_JOB_POOL_LINK link)
option(ASYMARC_BENCH "Build the kernel benchmarks (bench/kernels)" OFF)
option(ASYMARC_DEVICE_NOTES "Show the device compiler's remarks at link time (register spills, for example)" OFF)
if(NOT ASYMARC_DEVICE_NOTES)
  set(CMAKE_CXX_LINKER_LAUNCHER ${PROJECT_SOURCE_DIR}/third_party/xenithium/scripts/quiet-device-link.sh)
endif()

find_package(Threads REQUIRED)
include(cmake/Sycl.cmake)
add_subdirectory(third_party)
add_subdirectory(engine)
if(ASYMARC_BENCH)
  add_subdirectory(bench/kernels)
endif()
