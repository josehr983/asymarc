# Third-party software

The code of asymarc is under the [MIT license](LICENSE), except for what is listed here. The source files of asymarc name their license in their first lines; the files that come from Xenithium are listed in the README of their folder.

## Included in this repository

### Xenithium, `third_party/xenithium/`: Apache License 2.0

asymarc is built on parts of [Xenithium](https://github.com/Niluthon/Xenithium), Copyright 2026 Niluthon, as modified in [B-Line](https://github.com/nxtlvlyt/b-line), Copyright 2026 nxtlvltech. Its [LICENSE](third_party/xenithium/LICENSE) and [NOTICE](third_party/xenithium/NOTICE) are kept whole, and [its README](third_party/xenithium/README.md) lists the files, the exact revision they come from and the five that were changed here.

What asymarc takes from it: the Level Zero and SYCL runtime for two cards, the checkpoint reader, the 1 to 32 row GEMM kernels for 4-bit weights and their packing, the drafter's convolution, block attention scaffolding and selector kernels, and the build scripts for Intel's compiler and driver.

Two files of `engine/` are new code that follows the structure of Xenithium kernels closely enough to say so. They carry both licenses (`MIT AND Apache-2.0`) and name their origin:

- `engine/glimmer_rows.cpp`, after `src/kernels/gemm/w4a16_c32.hpp` and `moe_aff_rows.cpp`
- `engine/glimmer_pf.cpp`, after `src/kernels/gemm/w4a16_rows.cpp`

The link between the cards in `engine/run.cpp` follows the idea of Xenithium's mailbox (`src/kernels/comm/mailbox_esimd.hpp`: kernels of both cards writing to and polling pinned host memory), written anew with one flag per message.

Neither Niluthon nor nxtlvltech has reviewed or endorsed this project.

## Downloaded by the scripts, not included

| What | From | License |
|---|---|---|
| Muse Glimmer 1.5 30B INT4 and its DFlash-2 drafter | [meta-models on Hugging Face](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) | Apache 2.0, with Meta's usage policy |
| oneAPI DPC++ compiler and oneDNN | Intel's apt repository | Intel's end user license; oneDNN: Apache 2.0 |
| The system's GPU packages (Level Zero, OpenCL, graphics compiler) | the kobuk-team `intel-graphics` PPA | MIT |
| Compute runtime and graphics compiler 26.44 | [intel/compute-runtime](https://github.com/intel/compute-runtime) | MIT |
| Level Zero loader 1.34 | [oneapi-src/level-zero](https://github.com/oneapi-src/level-zero) | MIT |
| `d3dkmthk.h`, only on WSL2 | [microsoft/WSL2-Linux-Kernel](https://github.com/microsoft/WSL2-Linux-Kernel) | GPL-2.0 WITH Linux-syscall-note |
| `tokenizers`, `jinja2`, `pillow`, `numpy` | PyPI | Apache 2.0, BSD, MIT-CMU, BSD |

`data/muse-glimmer-1.5-30b-int4.cal` was made here, by the method of `tools/calibrate.py`. It holds channel numbers (16 for each of 260 matrices) and no weights.

## Ideas

No code was taken from these. They are where the ideas come from:

- **Drafter:** DFlash ([arXiv:2602.06036](https://arxiv.org/abs/2602.06036)) and [DFlash 2](https://www.lmsys.org/blog/2026-06-15-next-generation-speculative-decoding-dflash-v2/). The weights of the drafter are Meta's.
- **Draft trees over a block drafter:** DDTree, Liran Ringel and Yaniv Romano ([arXiv:2604.12989](https://arxiv.org/abs/2604.12989)).
- **B-Line's notes on two equal Arc cards:** INT8 activations for the drafter's own passes, sending the partial results between cards as INT8 with a scale for every 32 columns, and letting a single thread wait for the other card.
- **How well the hardware can do:** Intel's oneAPI GPU optimization guide and the oneDNN sources, for the systolic arrays' operand layouts.
