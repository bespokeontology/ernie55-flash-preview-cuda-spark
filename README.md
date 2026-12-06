# `ernie55-flash-preview-cuda-spark` (`v1.0.0-cuda-sm120-sm121a-tp2`)

Pure-C++17 and NVIDIA Blackwell CUDA (`sm_120` & `sm_121a`) inference engine for **`baidu/ERNIE-5.5-Flash-Preview`** (`300B` MoE = `43L` backbone + `3L` bundled MoE `DSpark`, `1,048,576`-token context) locked strictly to the immutable **Wave-17 [`kapitoshkina-ai/ERNIE-5.5-Flash-Preview-WHT128-HLUT4`](https://huggingface.co/kapitoshkina-ai/ERNIE-5.5-Flash-Preview-WHT128-HLUT4)** (`157.65 GiB`, `4.125 bpw`, `Apache-2.0`) checkpoint.

- **Zero Python anywhere** (`0` `.py` files across the entire repository).
- **Apache-2.0** licensed ([`LICENSE`](./LICENSE), [`NOTICE`](./NOTICE), [`CITATION.cff`](./CITATION.cff)).
- **Dual-architecture host portability** (`src/platform_simd.hpp`): compiles cleanly with `-std=c++17 -O3 -Wall -Wextra -Werror` on both `x86_64` (`AVX2` + `SSE4.2` `_mm_crc32_u64`) and `aarch64` (`-march=armv8.2-a+crc+fp16` `NEON` + `__crc32cd`).
- **Pre-built Blackwell Fatbin Release Binaries (`sm_120` + `sm_121a`, CUDA `13.0`, `0` register spills across `76/76` kernels per arch)**:
  - `ernie55_cuda_spark_linux_x86_64` — `2x NVIDIA RTX PRO 6000 Blackwell` (`sm_120`, `2 x 96 GiB` GDDR7) or `1x RTX 5090` (`--tp 1`)
  - `ernie55_cuda_spark_linux_aarch64` — `2x NVIDIA DGX Spark` (`GB10` Superchip, `aarch64` Grace 20-core ARM + `sm_121a` Blackwell GPU, `2 x 128 GB` unified LPDDR5X over `ConnectX-7` `200GbE`) or `1x DGX Spark` (`--tp 1`)
- **Technical Monograph & Pure-Vector Figures**: [4-Page Technical Monograph PDF](./docs/ernie55_cuda_spark_monograph.pdf) (`0` raster embeds, metadata scrubbed) and `4/4` pure-vector `.svg` plates under [`docs/figures/`](./docs/figures/).

## 1. Official Wave-17 `WHT128-HLUT4` (`157.65 GiB`) Runtime Ecosystem

All three official runtimes from `bespoke ontology` (`the kitchen`) load the exact same unsplit `157.65 GiB` `WHT128-HLUT4` (`4.125 bpw`, `0.012301 nats` post-header median KLD, `0.999066` cosine vs `BF16`) checkpoint:

| Runtime Repository | Release Tag | Target Hardware | Stack |
| :--- | :--- | :--- | :--- |
| [`bespokeontology/ernie55-flash-preview-wht128-hlut4`](https://github.com/bespokeontology/ernie55-flash-preview-wht128-hlut4) | `v1.9.0-wave17-sram-512g-overnight` | `5x AMD Instinct MI50` (`128 GiB`) + `2x Tenstorrent Blackhole P150A` (`64 GiB`) + `512 GiB` DDR4 (`AMD EPYC 7542`) | Pure C++17 / `gfx906` HIP + TT-Metal (`0` `.py`) |
| [`bespokeontology/ernie55-flash-preview-tpu`](https://github.com/bespokeontology/ernie55-flash-preview-tpu) | `v1.2.0-tpu-v6e8-all-hbm` | Cloud `TPU v6e-8` (`249.94 GiB` All-HBM) / `TPU v6e-1` / `TPU v5e-1` (incl. Colab) | JAX / Pallas `128 MiB VMEM` + C++17 `AVX-512` |
| [`bespokeontology/ernie55-flash-preview-cuda-spark`](https://github.com/bespokeontology/ernie55-flash-preview-cuda-spark) | `v1.0.0-cuda-sm120-sm121a-tp2` | `2x NVIDIA RTX PRO 6000 Blackwell` (`sm_120`, `x86_64`) & `2x NVIDIA DGX Spark GB10` (`sm_121a`, `aarch64`) | Pure C++17 / CUDA `13.0` + NCCL (`0` `.py`) |

## 2. Exact `TP2 + EP2 + CP2` Memory Geometry (`85.15 GiB` Actual / `93.30 GiB` Cap per Rank)

| Component | Total (Wave-17 `HLUT4`) | Per-Rank Allocation (`TP2 + EP2 + CP2`) | Notes |
| :--- | ---: | ---: | :--- |
| Spine & DSA Indexer (`BF16`/`F32`) | `18.43 GiB` | `9.22 GiB` | `TP2` sharded `embed_tokens`/`lm_head`, `attn`, dense `L00`; replicated `mHC`/norms/routers |
| Routed MoE Experts (`45L x 512`, `HLUT4` `4.125 bpw`) | `139.22 GiB` | `69.61 GiB` | `EP2` (`256` experts/layer/rank x `6,488,064 B`) |
| `1,048,576`-Token Lossless `BF16` KV | `8.59 GiB` actual (`25.15 GiB` cap) | `4.42 GiB` actual (`12.58 GiB` cap) | `CP2` striped `64`-token DSA KV (`4.125 GiB`/rank) + `0.30 GiB`/rank HCA compressed KV; online-softmax LSE `ncclAllGather` combine |
| RoPE `FP32` 2D Tables + NCCL/Scratch | `3.80 GiB` | `1.90 GiB` | `Suite 64` `FP64->FP32` `Rope2DTableGpu` + NCCL buffers + scratch |
| **Total** | **`170.06 GiB` actual (`186.60 GiB` cap)** | **`85.15 GiB` actual (`93.30 GiB` cap)** | `+10.85 GiB` actual margin on `96 GiB` RTX PRO 6000; `+42.85 GiB` on `128 GB` DGX Spark |

![Plate 1: TP2+EP2+CP2 Memory Geometry](./docs/figures/plate1_cuda_memory_geometry.svg)

## 3. Verified Live Receipts (`v1.0.0-cuda-sm120-sm121a-tp2`)

| Verification Gate | Hardware / Toolchain | Measured Outcome | Receipt |
| :--- | :--- | :--- | :--- |
| **`audit-ptx` (`INV-CS-04`)** | CUDA `13.0` `nvcc` + `cuobjdump --dump-resource-usage` (`aarch64` & `x86_64`) | **PASS** — `76/76` `sm_120` + `76/76` `sm_121a` kernels (`152/152` fatbin entries), **`STACK:0 LOCAL:0`**, `0` device `sinf`/`cosf` | [`arm64_audit_ptx.log`](./artifacts/arm64_audit_ptx.log), [`x86_audit_ptx.log`](./artifacts/x86_audit_ptx.log) |
| **Native `aarch64` Host Suites** | ARMv8.2-A Neoverse-V2 (`-march=armv8.2-a+crc+fp16`, `NEON` + `__crc32cd`) | **`10/10 PASS`** — `crc32c = 0xe7bfbfbe`, `Suite 64 max_abs_err = 1.382e-07`, `pair0_chord = 0.95885` | [`arm64_unit_receipt.txt`](./artifacts/arm64_unit_receipt.txt) |
| **Native `x86_64` Host Suites** | `x86_64` (`AVX2` + `SSE4.2 _mm_crc32_u64`) | **`10/10 PASS`** — bit-exact `crc32c = 0xe7bfbfbe` & `Suite 64` match vs `aarch64` | [`x86_unit_receipt.txt`](./artifacts/x86_unit_receipt.txt) |
| **Live Blackwell `Gate-0` (`3/3`)** | `NVIDIA RTX PRO 6000 Blackwell` (`97,887 MiB`, driver `580.126.20`, CUDA `13.0`) | **`3/3` consecutive `16/16 PASS`** — `gemm_diff = 0.000000`, `hlut4_diff = 0.000000`, `CP2 LSE cos = 1.000000`, `C11 FlashIndexer Top2048 cnt0=cnt1=2176`, `Suite 64` device RoPE PASS | [`cloudrun_gate0_rtx_pro_6000.txt`](./artifacts/cloudrun_gate0_rtx_pro_6000.txt) |
| **Dry Ledger (`1M` KV, `TP2`)** | `45L x 512` Wave-17 `HLUT4` + `1,048,576` `BF16` KV | **`85.15 GiB/rank`** (`fits_94g_limit = true`) | [`cuda_gates_receipt.json`](./artifacts/cuda_gates_receipt.json) |
| **10-Layer Zero-PII Gate** | Pure-C++17 `sanitize_verifier` (`-ffile-prefix-map`) | **`10/10 PASS`** (`0` `.py`, `0` secrets, `0` leaked ELF paths, Wave-17 lock verified) | [`arm64_sanitize.txt`](./artifacts/arm64_sanitize.txt), [`x86_sanitize.txt`](./artifacts/x86_sanitize.txt) |

> **Scope note on 2-rank end-to-end execution:** Serverless 2-task Cloud Run GPU probe ([`cloudrun_tp2_probe_rtx_pro_6000.txt`](./artifacts/cloudrun_tp2_probe_rtx_pro_6000.txt)) confirmed dual `NVIDIA RTX PRO 6000 Blackwell Server Edition` allocation, while container ephemeral disk (`120 GiB` total / `59 GiB` `/dev/shm`) and isolated `169.254.*` link-local networking prevent staging the full `157.65 GiB` checkpoint inside serverless jobs. Full `300B` `TP2 + EP2 + CP2` serving targets multi-GPU `x86_64` hosts (`2x RTX PRO 6000`) or paired `2x DGX Spark` (`GB10` `aarch64` over `ConnectX-7` `200GbE`).

## 4. Key Architectural Highlights

1. **In-Register 32-Lane Warp `WHT128` + `HLUT4` `__shfl_sync` Kernels (`cuda/wht128_hlut4_kernels.cu`)**:
   - `2` in-lane radix-2 stages + `5` `__shfl_xor_sync` stages (`0` shared memory, `0` barriers, `kInvSqrt128 = 0.08838834764831845f`).
   - 1-cycle `__shfl_sync` 16-centroid `HLUT4` lookup across warp lanes `0..15`.
   - `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` tensor-core path for `M >= 8` prefill + vectorized `uint4` warp GEMV for `M = 1..4` decode with deterministic row-invariant reduction (`row0_bit_exact_vs_M1 == 1`).
2. **`CP2` Striped 64-Token MLA KV + `Suite 64` `1M` RoPE Anti-Aliasing (`cuda/mla_dsa_kernels.cu`)**:
   - Token `tok` lives on rank `(tok >> 6) & 1` at local slot `((tok >> 7) << 6) | (tok & 63)`.
   - Rank 0 and Rank 1 exchange `(O_r, m_r, l_r)` via `ncclAllGather` and merge with exact online-softmax LSE weighting (`m = max(m_0, m_1)`, `alpha_r = exp(m_r - m)`).
   - `Rope2DTableGpu` precomputes `inv_freq` and `(cos, sin)` in IEEE-754 `double` on host across `hi = pos >> 10`, `lo = pos & 1023` (`pos = 0..1,048,575`), eliminating all device `sinf`/`cosf` calls (`max_abs_err = 1.382e-07` across `524,288..1,048,575`).
3. **`DGX Spark` UMA-Direct Chunked Loader (`src/safetensors_direct.cpp`)**:
   - Auto-detects `cudaDevAttrIntegrated` (`--uma-direct auto|on|off`), streams tensors via `64 MiB` `pread()` + pinned staging + `posix_fadvise(..., POSIX_FADV_DONTNEED)` so Linux page cache never duplicates unified LPDDR5X.
4. **Wave-17 `Cut W17.5` `M=8` Speculative Decoding (`src/ernie55_tree_spec.hpp`, `src/ernie55_dspark.hpp`)**:
   - `3L` MoE `DSpark` probabilistic block draft + low-rank Markov head + post-Markov `MultiMax` + `M=8` 2-branch `5+3` tree verification + `16 MiB` `O(1)` `8-gram`/`6-gram` suffix cascade (`1M` horizon) + generated-only `repetition_penalty`.

![Plate 2: Warp-Register WHT128-HLUT4](./docs/figures/plate2_warp_wht128_hlut4.svg)
![Plate 3: CP2 64-Token Striped LSE Combine](./docs/figures/plate3_cp2_striped_lse.svg)
![Plate 4: Suite 64 1M RoPE Anti-Aliasing](./docs/figures/plate4_suite64_rope_1m.svg)

## 5. Build & Turnkey Quick Start

```bash
# Option A: Use pre-built CUDA 13.0 release binary (verify against SHA256SUMS.txt)
#   x86_64 (RTX PRO 6000 / RTX 5090): ernie55_cuda_spark_linux_x86_64
#   aarch64 (DGX Spark GB10):         ernie55_cuda_spark_linux_aarch64

# Option B: Build from source (CUDA 13.0+ with sm_120 and sm_121a)
make -j cuda
make audit-ptx

# CPU-only host tools & unit checks (x86_64 or aarch64)
make -j host
./bin/ernie55_cuda_verify_unit
./bin/sanitize_verifier --mode workspace --no-aer

# Pull unmodified Wave-17 HLUT4 checkpoint (157.65 GiB, unsplit)
./bin/hf_pull --repo kapitoshkina-ai/ERNIE-5.5-Flash-Preview-WHT128-HLUT4 \
  --out-dir ./checkpoints/active --workers 16 --verify-sha256

# Launch TP2 across 2x RTX PRO 6000 or 2x DGX Spark (auto-detects ConnectX-7 mlx5_*)
./scripts/start_spark_tp2.sh --weight-root ./checkpoints/active --port 8052 --prefill-chunk 2048
```

## 6. License & Attribution

Licensed under the **Apache License, Version 2.0** ([`LICENSE`](./LICENSE)). See [`NOTICE`](./NOTICE) and [`CITATION.cff`](./CITATION.cff) for `bespoke ontology` (`the kitchen`), Baidu `ERNIE-5.5-Flash-Preview` / `vLLM-ERNIE` upstream attribution, and Google DeepMind / Gemini (`Gemini Carbon` & `Gemini Neon` & `Antigravity`) co-authorship.
