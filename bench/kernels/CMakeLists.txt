# SPDX-License-Identifier: MIT
# One kernel at a time on one card, with random data: -DASYMARC_BENCH=ON
foreach(b pfbench rowsbench attbench)
  add_executable(${b} ${b}.cpp)
  asymarc_sycl(${b})
  target_link_libraries(${b} PRIVATE xen_kernels glimmer_pf glimmer_rows glimmer_attn glimmer_fa)
endforeach()
