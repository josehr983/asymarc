# SPDX-License-Identifier: MIT
# Kernel libraries, one per device-image setting (cmake/Sycl.cmake), and the two programs.
asymarc_kernels(glimmer_pf   GRF256         SOURCES glimmer_pf.cpp)                                    # prompt: 4-bit weights x INT8, 64 to 1,536 rows
asymarc_kernels(glimmer_rows                SOURCES glimmer_rows.cpp glimmer_df.cpp glimmer_nx.cpp)    # step: the same product, 1 to 32 rows; the drafter's; the residual
asymarc_kernels(glimmer_attn GRF256         SOURCES glimmer_attn.cpp)                                  # attention: windowed layers of the prompt, KV cache
asymarc_kernels(glimmer_fa   GRF256         SOURCES glimmer_fa.cpp)                                    # attention: global layers of the prompt on 4-bit KV
asymarc_kernels(glimmer_fd   GRF256 PRECISE SOURCES glimmer_fd.cpp glimmer_wd.cpp glimmer_da.cpp)      # attention of the step: global, windowed, drafter
target_link_libraries(glimmer_fa PUBLIC glimmer_fd)
foreach(lib glimmer_pf glimmer_rows glimmer_attn glimmer_fa glimmer_fd)
  target_include_directories(${lib} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} PRIVATE ${PROJECT_SOURCE_DIR}/third_party/xenithium/include)
endforeach()

add_executable(asymarc-engine run.cpp)
asymarc_sycl(asymarc-engine)
target_link_libraries(asymarc-engine PRIVATE xen_kernels glimmer_pf glimmer_rows glimmer_attn glimmer_fa)

# The image encoder: a process of its own, so that its memory exists only while images are being used.
add_executable(asymarc-vision glimmer_vis.cpp)
asymarc_sycl(asymarc-vision)
target_include_directories(asymarc-vision BEFORE PRIVATE ${DNNL_INCLUDE_DIR} ${DNNL_INCLUDE_DIR}/oneapi/dnnl)
target_link_libraries(asymarc-vision PRIVATE xen_rt xen_host ${DNNL_LIBRARY})
