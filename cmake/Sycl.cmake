# SPDX-License-Identifier: MIT
# The three kinds of targets of the project. Kernels are compiled ahead of time: nothing is compiled when the engine starts.

set(ASYMARC_SYCL_FLAGS
    -fsycl
    "-fsycl-targets=${ASYMARC_SYCL_TARGET}"
    "-Xsycl-target-backend=${ASYMARC_SYCL_TARGET}"
    "-device ${ASYMARC_SYCL_DEVICE}"
    -Wall -Wextra -Wno-unused-parameter)

# A target that includes a SYCL or Level Zero header. Linking a SYCL library does not pass these flags on.
function(asymarc_sycl target)
  target_compile_options(${target} PRIVATE ${ASYMARC_SYCL_FLAGS})
  target_link_options(${target} PRIVATE ${ASYMARC_SYCL_FLAGS} -fsycl-max-parallel-link-jobs=${ASYMARC_LINK_JOBS})
  target_link_libraries(${target} PRIVATE ze_loader)
endfunction()

# Host code. icpx defaults to fast math there too; these files need IEEE rounding.
function(asymarc_host target)
  target_compile_options(${target} PRIVATE -O2 -Wall -Wextra -fp-model=precise)
endfunction()

# asymarc_kernels(NAME [GRF256] [PRECISE] SOURCES f.cpp ...): a shared library of kernels with its own device image.
#   GRF256   256 registers per thread instead of 128 (half the threads): for kernels that would spill. It is an option
#            of the device image, not of a kernel, hence one library per setting.
#   PRECISE  floating-point operations stay in the order they are written: two kernels that must give the same bits do.
function(asymarc_kernels name)
  cmake_parse_arguments(K "GRF256;PRECISE" "" "SOURCES" ${ARGN})
  set(device "-device ${ASYMARC_SYCL_DEVICE}")
  if(K_GRF256)
    string(APPEND device " -options -doubleGRF")
  endif()
  add_library(${name} SHARED ${K_SOURCES})
  target_compile_options(${name} PRIVATE ${ASYMARC_SYCL_FLAGS} $<$<BOOL:${K_PRECISE}>:-fp-model=precise>)
  target_link_options(${name} PRIVATE -fsycl -fsycl-max-parallel-link-jobs=${ASYMARC_LINK_JOBS}
                      "-fsycl-targets=${ASYMARC_SYCL_TARGET}" "-Xsycl-target-backend=${ASYMARC_SYCL_TARGET}" "${device}")
endfunction()
