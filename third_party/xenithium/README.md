# The parts of Xenithium that asymarc uses

[Xenithium](https://github.com/Niluthon/Xenithium) is an inference engine for Intel Arc GPUs, Copyright 2026 Niluthon, Apache License 2.0. These files come from [B-Line](https://github.com/nxtlvlyt/b-line), a modified copy of it by nxtlvltech under the same license:

| | Revision |
|---|---|
| B-Line | `1b749a3ef26821c3d5e024cd4ae7c8ca752e9b25` |
| based on Xenithium | `ab8e45b8573b8d1155edec48ec83b89f03974639` |

`LICENSE` and `NOTICE` are the originals, whole. `NOTICE` also speaks of models, tests and documents that are not included here.

## Changed files

Five files differ from that revision. Each one says so in its first line, as section 4(b) of the license asks. All the changes serve one purpose: the weights of Muse Glimmer 1.5 carry a fractional offset for every group of 256 (`fractional_q4`), which the original kernels do not know.

| File | Change |
|---|---|
| `include/xenithium/kernels/gemm/w4a16_gemm.hpp` | declarations of the calls below |
| `include/xenithium/kernels/tile/w4_tile.hpp` | `block_dot_frac` |
| `src/kernels/gemm/w4a16_gemm.cpp` | fractional offsets in the 1 to 16 row kernels, and their INT8-activation entry points |
| `src/kernels/gemm/w4a16_rows.cpp` | the registry of fractional offsets |
| `src/kernels/gemm/w4a8_rows.hpp` | fractional offsets and the group sums they need |

Every other file is byte for byte the one of that revision. To check, with a clone of B-Line at that revision beside this repository:

```bash
diff -r ../b-line/src src | grep -v '^Only in ../b-line'
diff -r ../b-line/include include | grep -v '^Only in ../b-line'
```

`CMakeLists.txt` one folder up builds them. The original build system is not included.
