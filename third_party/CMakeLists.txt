# SPDX-License-Identifier: MIT
# The parts of Xenithium the engine is built on (Apache-2.0; third_party/xenithium/README.md lists them and the changes).
set(X ${CMAKE_CURRENT_SOURCE_DIR}/xenithium)

# Host side: safetensors reader, JSON, card data, weight packers.
add_library(xen_host STATIC ${X}/src/util/json.cpp ${X}/src/util/cards.cpp ${X}/src/model/checkpoint.cpp ${X}/src/kernels/pack.cpp)
asymarc_host(xen_host)
target_include_directories(xen_host PUBLIC ${X}/include)
target_link_libraries(xen_host PUBLIC Threads::Threads ${CMAKE_DL_LIBS})

# Level Zero devices, memory and queues; the two cards as one fabric.
add_library(xen_rt STATIC ${X}/src/rt/l0.cpp ${X}/src/rt/device.cpp ${X}/src/rt/fabric.cpp ${X}/src/rt/card.cpp)
asymarc_sycl(xen_rt)
target_link_libraries(xen_rt PUBLIC xen_host)

# 256-GRF kernels, and the GEMMs that run on oneDNN.
asymarc_kernels(xen_kernels_xl GRF256 SOURCES ${X}/src/kernels/gemm/w4a16_rows.cpp ${X}/src/kernels/gemm/onednn_pf.cpp)
target_include_directories(xen_kernels_xl PUBLIC ${X}/include PRIVATE ${X}/src/kernels)
find_library(DNNL_LIBRARY dnnl HINTS $ENV{DNNLROOT}/lib /opt/intel/oneapi/dnnl/latest/lib REQUIRED)
get_filename_component(DNNL_LIBRARY_DIR ${DNNL_LIBRARY} DIRECTORY)
find_path(DNNL_INCLUDE_DIR oneapi/dnnl/dnnl.hpp HINTS ${DNNL_LIBRARY_DIR}/../include NO_DEFAULT_PATH REQUIRED)
target_link_libraries(xen_kernels_xl PUBLIC ${DNNL_LIBRARY})
# BEFORE: the headers must belong to the library that is linked, not to another copy on CPATH
target_include_directories(xen_kernels_xl BEFORE PRIVATE ${DNNL_INCLUDE_DIR} ${DNNL_INCLUDE_DIR}/oneapi/dnnl)

# 128-GRF kernels.
add_library(xen_kernels STATIC ${X}/src/kernels/gemm/w4a16_gemm.cpp ${X}/src/kernels/gemm/dense.cpp ${X}/src/kernels/gemm/mlp.cpp
            ${X}/src/kernels/residual/rmsnorm.cpp ${X}/src/kernels/drafter/dflash.cpp)
asymarc_sycl(xen_kernels)
target_include_directories(xen_kernels PRIVATE ${X}/src/kernels)
target_link_libraries(xen_kernels PUBLIC xen_rt xen_host xen_kernels_xl)
