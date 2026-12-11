# PS5LM Long-Context Memory Engine — Technical Audit, Memory Feasibility & Isolated Prototype Report

> [!IMPORTANT]
> **Strict Safety Compliance:** No code was executed on the PS5 or any GPU, no experimental Vulkan buffers were allocated, `PPSA99577` / `PPSA99578` / `PPSA99579` were not touched or queried, the three SHA-256-verified `unsloth-UD-IQ4_XS` GGUF shards and partial `PPSA99580` PKG were left untouched, and all prototype builds/tests ran as unprivileged Linux user `ctxeng` under `/home/ctxeng/ps5lm-ctxengine/` on CPU only.

---

## 1. Executive Verdict

1. **Pure Tier-2 Host-RAM KV Offloading (`Tsukabe-Admin/llama.cpp` `feat/qsa-ram-kv`) is `NO-GO` on PS5 Native.**
   On PS5 Native (`ps5vk_physical_device.c:328-365`, `patches/sdk/0005-platform-heap-flexible-tier.patch`, `docs/CONSOLE.md:122`), the console exposes **a single `12,480 MiB` (`12.1875 GiB`) Direct Memory Pool** shared by both Vulkan GPU allocations and the application's CPU `malloc`/`posix_memalign` heap (`flexibleMemorySize = 256 MiB`, leaving only ~60–80 MiB spare above libc/stacks). Allocating QSA KV via `posix_memalign` frees **0 MiB** of Direct Pool and adds **~108 MiB** of GPU-LRU/staging overhead.
2. **Tier-3 NVMe Sector-Aligned QSA Block-LRU + Bounded Direct-Pool GPU-LRU (`78.00 MiB` working set) is `CONDITIONAL GO`.**
   - Because `Qwen3.8-Flash-Next` (`qwen4exp`) selects at most `top_k / kpool = 512` 4-token blocks (`+1` incomplete tail block = `2,051` rows) per QSA layer, and each `q8_0/q4_0` 4-token block (`4 × (544 + 288) = 3,328 bytes`) + 64-byte CRC32C header fits inside **one 4,096-byte NVMe sector**, keeping only an `8,192`-slot (`2,048`-block) GPU-LRU cache in Direct Pool (**`78.00 MiB`** across all 12 QSA layers, plus `~30 MiB` map/staging) while storing cold blocks on writable `/data/...` NVMe turns QSA KV from linear `O(ctx)` Direct-Pool growth into **`O(1)` (`~108 MiB`)**!
   - **Estimated Direct Pool savings:** `+531 MiB` free headroom even at `64K`, **`+1,799 MiB` free at `256K`** (turning `-641 MiB` OOM into `~1,799 MiB` estimated free), and **`+1,745 MiB` free at `512K`** (requiring `3.00 GiB` NVMe at `256K` / `6.00 GiB` NVMe at `512K`).
   - **Why `CONDITIONAL GO` (what remains unverified on hardware):**
     1. Backporting upstream `#33172` (`c17655bce`, Vulkan FA `kv_rows`) + `#33007` (`d521ac526`, `qwen4exp` indirect `kv_rows`) to PS5LM's `d2bceda3d` pin (515 commits behind `d521ac526`), OR resolving the 15 overlapping PS5LM patches cleanly.
     2. Measuring real `/data` POSIX writable NVMe random `4 KiB` multi-thread `pread` latency/throughput on PS5 Firmware `10.60` (hardware `libSceAmpr.prx` APR applies to `/app0/` package files, NOT writable `/data` KV storage).
     3. Live end-to-end PS5 stability and `ledgerflow` coding-agent recall once deployment is explicitly authorized.

---

## 2. Exact `feat/qsa-ram-kv` Branch Commit & Source Analysis

- **Repository:** `https://github.com/Tsukabe-Admin/llama.cpp`
- **Branch:** `feat/qsa-ram-kv` (cloned under `/home/ctxeng/ps5lm-ctxengine/src/llama-qsa`)
- **Branch HEAD:** `205c9ac27a836e7781d426f9a248d0a58dc718c3` (`2026-12-08`, *"qwen4exp : sort top-k pools ascending for deterministic RAM-KV decode"*)
- **Merge-base with `ggml-org/llama.cpp` `master`:** `d521ac526c4ab4e6669b1ef66a8903282e026e21` (`2026-12-10`, *"qwen4exp : attend to the QSA selection through K/V row lists (#33007)"*)
- **Distance from PS5LM pinned `llama.cpp` (`d2bceda3de6d61429b885f4f012bc983c6dcfd50`):** `515` upstream commits (`d2bceda3d` is a strict ancestor of `d521ac526`). *(Note: discussion #34013's compare link mentions `4066b9d`, which is an earlier master commit from `2026-12-05`; actual branch merge-base is `d521ac526`.)*
- **Diff size (`d521ac526..205c9ac27`):** `29 files changed, 3660 insertions(+), 51 deletions(-)` (`qsa-ram-kv.full.diff`, `4,409` lines, SHA-256 `2c1e21863ef1cda7be8657e5290d6bdd195132beef84ed929426da71a03d26ae`).
- **Commits on branch (10 commits):**
  1. `ead8cb225` — opt-in host-RAM sparse KV gather (`LLAMA_QSA_RAM_KV`)
  2. `ddee3fb1b` — asymmetric QSA indexer type (`LLAMA_QSA_IDX_TYPE`) & CPU-managed GPU-LRU
  3. `d9687dd38` — indirect `kv_rows` FA + trimmed prefill uploads (`LLAMA_QSA_RAM_KV_MAX_U`)
  4. `0ca3f61ed` — `FA_GPU=auto`, partial RAM-KV layers, decode profiler
  5. `667acecc5` — zero-split Vulkan GPU-LRU via `VK_EXT_external_memory_host` + `GGML_OP_QSA_KV_CACHE`
  6. `744b1e456` — `docs/qsa-ram-kv.md` + 16-byte row stride guard
  7. `787986348` — CUDA zero-split GPU-LRU & `cudaHostRegisterMapped`
  8. `20c298cba` — CPU reference, 7 `test-backend-ops` cases, cleanup
  9. `c67d3e017` — `ggml-vulkan : guard generic host pointer import on AMD`
  10. `205c9ac27` — sort `top-k` pools ascending for deterministic RAM-KV decode

### New GGML Operations (`ggml/include/ggml.h`, `ggml/src/ggml.c`)
- `GGML_OP_QSA_KV_CACHE` (mode `0`): plans active tokens/misses on a single workgroup (`256` threads) using second-chance CLOCK eviction, and copies missed rows from host-imported `ram_k`/`ram_v` into GPU-LRU `k_gpu`/`v_gpu`.
- `GGML_OP_QSA_KV_MASK` / Mode `1`: writes compact `F16` (`0x0000` / `0xFC00` = `-inf`) mask over `n_rows` padded slots.

### Architecture Assumptions in `feat/qsa-ram-kv`
- Allocates `mem_attn` via `posix_memalign(4096)` in `llama-kv-cache.cpp` (`is_host() = true`, `offload_rot = true` so `~2.66 MiB` Hadamard matrices remain on GPU).
- Single sequence only (`-np 1`), `-fa on`, row stride multiple of `16 B` (`544 B` and `288 B` satisfy this).
- Prefill (`n_tokens > 1`) falls back to CPU gather (`qsa_ram_kv_stage_op` → shared GPU-0 `gpu_prefill_k/v`), which causes `-40%` short-context prefill penalty (`1,692` vs `1,008 tok/s` at 11K reported on desktop CUDA).
- **No-MTP support:** QSA attention selection (`build_attn_qsa_ram_kv`) uses `inp_kpool` (`top_k`, `pool_idxs`, `tail_idxs`) and **does not depend on MTP `blk.48`** (`qwen4exp.cpp:1811-2075`).

---

## 3. Source-to-Source Compatibility Matrix (`feat/qsa-ram-kv` vs Pinned PS5LM)

15 of PS5LM's 33 patches in `/root/ps5lm-qwen4/patches/` touch files also modified by `feat/qsa-ram-kv`:

| Category / File | Upstream `feat/qsa-ram-kv` (`205c9ac27`) | Pinned PS5LM (`95dc512fc` / `d2bceda3d`) | Overlap / Patch Conflict |
|---|---|---|---|
| `src/models/qwen4exp.cpp` | Uses `#33007` indirect `kv_rows` FA (`build_attn_qsa_ram_kv`) | Dense F16 QSA mask (`#33007` absent); `0040`, `0042` touch Qwen4 MoE/PLE streaming | **High** — requires backporting `#33007` (`d521ac526`) + preserving `TENSOR_READ_STREAM` on PLE/experts |
| `src/llama-memory-hybrid-idx.*` | Adds `ram_kv`, `gpu_kv_by_layer`, `mem_idx_stale` sync | Already has `compact_kpool` (`COMPACT_RAW_RING=4096`, `COMPACT_POOL_DUMP=512`); `0042`, `0091` modify it | **High** — `compact_kpool` + `0091` MTP fix must be preserved |
| `ggml/src/ggml-vulkan/ggml-vulkan.cpp` | Requires `#33172` (`c17655bce` `kv_rows` FA) + 3 `qsa_kv_cache_*.comp` pipelines + AMD host-import guard `c67d3e017` | Already has `0030` (`get_host_ptr`), `0031` (RDNA2 matvec), `0032` (IQ mmvid), `0033` (IQ2/IQ3/Q8_1), `0042` | **High** — must port `#33172` cleanly alongside `0030–0042` |
| `src/llama-kv-cache.*` | Adds `host_ram_ptrs`, `offload_rot`, `filter_offload` | `0012` (KQ mask on device), `0015` (state in parts on device) | **Medium** |
| `src/llama-context.cpp` & `src/llama-model.cpp` | `LLAMA_QSA_RAM_KV*` wiring | `0015`, `0018`, `0020` (SSD spillover), `0030`, `0034–0036`, `0040`, `0042` | **Medium** — mechanical rebase |
| `ggml/src/ggml-cpu/ops.*`, `ggml.h`, `ggml.c` | Adds `GGML_OP_QSA_KV_CACHE` & `qsa_kv_cache_mask` | Stock `d2bceda3d` (`0002` only in `ggml-cpu.c`) | **Low** — self-contained |

---

## 4. Vulkan Implementation & Offline Shader Validation

We inspected all 3 upstream Vulkan compute shaders in `llama-qsa` and designed & validated a 4th block-level mask shader (`qsa_block_mask.comp`). All 4 compiled cleanly offline with `glslc --target-env=vulkan1.2 -O` and passed `spirv-val --target-env vulkan1.2` (**compile/validation only — not executed on GPU**):

| Shader | Local Size | Workgroup / Capabilities | `.spv` Size | SHA-256 (`proto/spv/`) |
|---|---|---|---:|---|
| `qsa_kv_cache_plan.comp` | `256×1×1` | `Shader`; `33,804 B` LDS (`s_kv[4096]`, `s_miss_list[4096]`, `s_scan[256]`) | `12,780 B` | `7d5c75981e8d0ee59bfd32730419e1c99bc83dd0ebeb261d93ed69a4779aacbf` |
| `qsa_kv_cache_copy.comp` | `64×1×1` | `Shader`; 2 warps (`uvec4` 128-bit K & V miss copy, requires `nb[1] % 16 == 0`) | `3,664 B` | `c8489bcef06e1666255c86337b2491d7a904fe58bc4bf60dc366c2dce359b842` |
| `qsa_kv_cache_mask.comp` | `256×1×1` | `Shader`, `Int16`, `StorageBuffer16BitAccess` | `1,440 B` | `0e26d089d66c3fefe6cd46bd1968f065e2d70a85c444653ab3f04d7e5306dda1` |
| `qsa_block_mask.comp` (new) | `256×1×1` | `Shader`, `Int16`, `StorageBuffer16BitAccess` (4-tok block-LRU mask) | `1,516 B` | `2be0427daad1781fe527ef95dadc6839cbac26d59293bbb7417f2b31c55947bc` |

*Upstream `test-backend-ops test -o QSA_KV_CACHE` (`build-qsa-cpu` with `-DGGML_VULKAN=OFF`):* built cleanly (`RC=0`), and reported `Testing 1 devices / Backend 1/1: CPU / Skipping CPU backend / 1/1 backends passed` because `test-backend-ops` compares non-CPU backends against the CPU reference itself (`ops.cpp` CPU reference cannot be exercised standalone via `test-backend-ops` without a GPU device). Therefore, **GPU shader parity remains UNVERIFIED on PS5 Vulkan hardware** (as required by Section 13 safety rules).

---

## 5. AMD RADV vs PS5 Native Vulkan (`VK_EXT_external_memory_host`) Risk Assessment

1. **Upstream Linux AMD RADV:**
   `ggml/src/ggml-vulkan/ggml-vulkan.cpp:4912-4915` disables generic host pointer import on all AMD devices:
   ```cpp
   static bool ggml_vk_host_buffer_import_usable(uint32_t vendor_id) {
       // amdgpu re-faults all pages of every imported host allocation on each submission
       return vendor_id != VK_VENDOR_ID_AMD;
   }
   ```
   Commit `c67d3e017fd536cadd344a8abb4162d818c051d1` wraps `buffer_from_host_ptr` in `ggml_backend_vk_device_buffer_from_host_ptr_checked`, returning `nullptr` on `VK_VENDOR_ID_AMD`. On desktop Linux RADV (`amdgpu`), zero-split host-import GPU-LRU is **automatically disabled** and falls back to CPU-managed LRU (`qsa_ram_kv_gpu_cache_op` at `qwen4exp.cpp:1466`).
2. **PS5 Native (`PS5_Vulkan` + `0030-vk-tensor-host-ptr.patch`):**
   - `radv_ps5_winsys.c:409` sets `info->has_userptr = true` and `radv_ps5_platform.c:758-765` grants GPU R/W permissions via `sceKernelMprotect(address, bytes, CPU_RW | GPU_RW)` directly on the virtual address (not Linux `amdgpu` userptr HMM re-faulting).
   - **Crucially, PS5LM does NOT even need `VK_EXT_external_memory_host`!** Every Vulkan buffer allocated via PS5's `HOST_VISIBLE | HOST_COHERENT` Direct Pool type (`PS5VK_MEMORY_TYPE_HOST`) already has a persistent CPU-mapped pointer exposed via `ggml_backend_tensor_host_ptr()` (`patches/0030-vk-tensor-host-ptr.patch:ggml-vulkan.cpp:14135`). Cold KV blocks read from NVMe via `parallel_pread_pool` can be written **directly into the GPU-LRU slab's `host_ptr`** with zero intermediate staging copy or `vkCreateBuffer` host-import!

---

## 6. PS5 Native Host-Memory Feasibility & 7. Unified-Memory Accounting

**Central Question:** *Does moving QSA KV from Vulkan VRAM to CPU Host RAM free Direct Pool headroom on PS5 Native?*

**Answer: NO (`0 MiB` saved, `-108 MiB` net loss).** Evidence from PS5LM source:
- `ps5/app/sce_sys/param.json:23` sets `"flexibleMemorySize": 268435456` (`256 MiB`).
- `ps5vk_physical_device.c:328-365` exposes `memoryHeapCount == 1` (`VK_MEMORY_HEAP_DEVICE_LOCAL_BIT`), whose size is `sceKernelGetDirectMemorySize()` = **`12,480 MiB`** (`12.1875 GiB`, verified on PS5 via `probes.cpp` / `docs/CONSOLE.md:122`).
- `patches/sdk/0005-platform-heap-flexible-tier.patch:50-67` draws 2 MiB CPU heap segments from unused flexible memory first *while keeping a `64 MiB` reserve* for `libc`/stacks (which consumes `~110–148 MiB`, leaving only `~60–80 MiB` spare flexible RAM). Any CPU allocation (`posix_memalign` / `malloc` / `std::vector`) beyond that tiny flexible spare **calls `sceKernelAllocateDirectMemory` out of the exact same `12,480 MiB` pool** used by Vulkan!
- Therefore, only **Tier-3 NVMe storage** under writable `/data/...` actually removes historical KV bytes from the `12,480 MiB` unified pool.

---

## 8. Qwen3.8 QSA / Gated DeltaNet Compatibility & 9. No-MTP Behavior

Inspecting the downloaded `Qwen3.8-Flash-Next-UD-IQ4_XS` GGUF headers (zero-weight metadata read via `gguf_meta.py`) confirms:
- **Architecture:** `general.architecture = qwen4exp`, `block_count = 48` (`max_blk = 47`, **0 MTP layers**), `context_length = 262144` (256K native RoPE).
- **QSA Layers (`12` layers):** `full_attention_interval = 4` (blocks `3, 7, 11, ..., 47`), `head_count = 24`, `head_count_kv = 2`, `key_length = 256`, `value_length = 256`, `indexer.head_count = 4`, `indexer.key_length = 128`, `indexer.top_k = 2048`, `compress_ratios = 4` on QSA layers.
  - Main KV footprint (`q8_0`/`q4_0`): `544 + 288 = 832 B / token / layer` × `12` layers = **`9,984 B / token`** (`9.52 MiB` per `1K` tokens).
  - Compact indexer (`compact_kpool` in PS5LM `llama-memory-hybrid-idx.cpp:85-135`): `raw_ring = 4,096` + `pool_rows = ctx/4 + 513`. At `256K`, `12` layers × `136 B` (`q8_0`) = **`109.2 MiB`**, or at `q4_0` (`72 B`, same `LLAMA_QSA_IDX_TYPE` principle) = **`57.8 MiB`**.
- **Gated DeltaNet Layers (`36` layers):** `conv_kernel = 4`, `state_size = 128`, `group_count = 16`, `inner_size = 6144`.
  - Exact `llama-hparams.cpp:229,266` formulas:
    - `n_embd_r() = (4 - 1) × (6144 + 2 × 16 × 128) = 30,720` (`F32` = `122,880 B/row`)
    - `n_embd_s() = 128 × 6144 = 786,432` (`F32` = `3,145,728 B/row`)
  - Across 36 GDN layers: **`112.22 MiB`** per state row (`224.44 MiB` for 2 rows `rs_size=2`). This is **fixed `O(1)`** with context length and stays resident in Direct Pool — **do not offload GDN state**.
- **No-MTP Compatibility:** The checkpoint has `max_blk = 47` (`0` MTP tensors). Both `feat/qsa-ram-kv` and our Tier-3 NVMe Block-LRU operate purely on QSA `top_k` block IDs (`no-MTP` native). Optional previous-step lookahead prefetch can warm blocks predicted across consecutive decode steps (verified in Prototype Tests 3 & 9).

---

## 10. Comparison: `feat/qsa-ram-kv` vs BasinKV & Alternative Projects

All 5 public repositories were shallow-cloned (`ctxeng`), license/commit pinned, and audited alongside `OasisKV` ([arXiv:2608.08097](https://arxiv.org/abs/2608.08097), v2 `2026-10-25`):

| Project (Commit / License) | Architecture & Tiers | Native QSA (`qwen4exp`) | Vulkan / PS5 Support | Why Selected / Rejected for PS5LM |
|---|---|---|---|---|
| **Tsukabe `feat/qsa-ram-kv`** (`205c9ac27`, MIT) | GPU-LRU + Host RAM + `#33007` `kv_rows` FA | **Yes (exact)** | Vulkan shaders exist; AMD blocked from `buffer_from_host_ptr` | **Partial reuse:** Host RAM saves `0 MiB` on PS5 UMA, but its `kv_rows` FA + indirect mask (`#33007`/`#33172`) & second-chance CLOCK LRU are directly reusable |
| **BasinKV** (`f5262a7d9`, Apache-2.0) | GPU hot slab + Host RAM + **4 KB NVMe `ssd_tier.py`** + Quest/`SphereIndex` + `wht_int4_kv` | Yes (SGLang `qsa_sglang_cuda.py`; `llamacpp` wiring `15dd330d5` is CUDA/HIP/Metal) | **Rejected at init** (`README`: Vulkan explicitly unsupported) | **Best algorithmic template for Tier 3:** 4 KiB sector-aligned NVMe `pread`/`pwrite` block store (`ssd_tier.py`) + bounded per-layer CLOCK GPU slab, without CUDA/Python/SGLang deps |
| **PolyStrata** (`1d2484d82`, MIT) | Strata engine + `Qwen3.8-Flash-Next` + `STRATA_QSA_ROWS=1` | Yes | CUDA/HIP focus (`engine/src/kernels/cuda/qsa_select.cu`), host GPU-VRAM split | Reusable micro-optimization ideas (register QSA scoring), not a unified-pool PS5 KV offload |
| **OasisKV** (arXiv:2608.08097v2) | Speculative lookahead prefetch + `W=2,048` HBM resident + remote/host KV | General attention (`2,048` tok resident within `0.61` pts LongBench v2) | vLLM conceptual framework (Python/CUDA) | Validates accuracy of `W=2,048..8,192` hot resident KV; speculative lookahead N/A without MTP (`max_blk=47`) |
| **LMCache** (`f961b0f98`, Apache-2.0) | Prefix/cross-request reuse across serving requests (vLLM/SGLang) | No | Python/PyTorch/CUDA | Solves **cross-turn prefix reuse** (already served by PS5LM `0020` SSD prompt spillover), NOT active-session decode KV Direct-Pool exhaustion |
| **DiskLLM** (`6942cab64`, MIT) | Full-attention KV on SSD via `mmap` | No (full dense scan over mmap'd KV!) | Windows/Linux `llama.cpp` | Dense scan collapses decode (`0.1–2.5 tok/s`), and PS5 Native sandbox/page-fault latency on large writable mmap is unsafe |
| **Tutti** (`12210b0d2`, Apache-2.0) | GPU-direct NVMe via custom Linux `snvme.ko` + `libnvm` + `FIEMAP` + CUDA `cuda_like` | No | **Zero** (requires Linux kernel module `snvme.ko` & BAR0 mmap) | Physically impossible on closed PS5 Firmware `10.60` GameOS |

**Independent Architecture Decision:** Build a **pure C++/Vulkan Tier-3 NVMe QSA Block-LRU engine** combining:
1. Upstream `feat/qsa-ram-kv` (`#33007` + `#33172`) indirect `kv_rows` FlashAttention + compact F16 mask,
2. BasinKV `ssd_tier.py`'s **4,096-byte sector-aligned NVMe block store**, aligned naturally to Qwen3.8's `kpool = 4` (`3,328 B` K+V + `64 B` CRC32C header = **1 sector per QSA block!**),
3. PS5LM's existing **`parallel_pread_pool`** (`0042`) + **`ggml_backend_tensor_host_ptr()`** (`0030`) so missed blocks bypass `VK_EXT_external_memory_host` and copy straight into Direct-Pool GPU-LRU slots!

---

## 11. Proposed GPU / Host / NVMe Tiered Architecture

- **Tier 1 (GPU Direct Pool — Bounded `O(1)`):**
  - `12` × `2,048` block slots (`8,192` token rows/layer) × `4` tokens × `(544 + 288) B` = **`78.00 MiB`** total GPU-LRU KV (`HOST_VISIBLE | HOST_COHERENT` Direct Pool buffers, `host_ptr` exposed).
  - Block map + CLOCK state + compact `F16` mask: **`~4.0 MiB`**.
  - Shared 1-layer prefill staging (`-ub 256`): **`~26.0 MiB`** (`~108 MiB` total vs `624–9,984 MiB` stock KV).
  - Compact `compact_kpool` indexer (`q4_0` asymmetric quantization): **`17.3–111.8 MiB`** (`64K–512K`).
  - Resident 36-layer GDN state (`rs_size=1`): **`112.22 MiB`** fixed.
- **Tier 2 (Host RAM Warm Ring — Default `0` on PS5 Native):**
  - Disabled (`warm_ram_blocks = 0`) on PS5 Native because Host RAM shares the same `12,480 MiB` Direct Pool. Configurable (`> 0`) for non-UMA Linux testing or future `flexibleMemorySize` tuning if needed.
- **Tier 3 (Writable `/data/` NVMe Cold Block Store):**
  - One contiguous pre-allocated/sparse file under `/data/PS5LM-Qwen38-Flash-Next-APR/kv_cold.bin`.
  - Address `(layer, block_id)` → exact byte offset `(layer × max_blocks + block_id) × 4096`.
  - Every `4,096 B` sector holds a 64-byte CRC32C-verified `QsaBlockSectorHeader` (`magic`, `version`, `layer_id`, `block_id`, `valid_mask`, `seq_gen`, `k_bytes`, `v_bytes`, `payload_crc`, `header_crc`) + `3,328 B` K/V payload.
  - **APR vs `/data` separation (CRITICAL):** Model weights inside `/app0/models/` stay read-only hardware APR DMA (`4–6 GiB/s`). Cold KV under `/data/` uses POSIX `parallel_pread` / `pwrite` — **never mix or assume APR speeds for `/data` KV**.

---

## 12. Context-by-Context Memory & Storage Calculations (`Qwen3.8-Flash-Next unsloth-UD-IQ4_XS`)

Fixed non-KV Direct Pool baseline (`10,515.7 MiB` of `12,480.0 MiB`, leaving `1,964.3 MiB` before KV/idx):
- Resident dense weights (`[ESTIMATED]` from prior header/loader audit): `4,044.0 MiB`
- Shared experts (`[SOURCE-DERIVED]` from GGUF tensor scan): `239.53 MiB`
- Routed MoE cache (`[ESTIMATED]` `--moe-cache-mib` target for 3-group water-fill min `4,375 MiB`): `5,120.0 MiB`
- PLE `per_layer_token_embd.weight` (`26.822 GiB` in GGUF): `0 MiB` resident (`[SOURCE-DERIVED]` `TENSOR_READ_LAZY | TENSOR_READ_STREAM` in `qwen4exp.cpp`)
- 36 GDN layers recurrent state (`[SOURCE-DERIVED]`, `llama-hparams.cpp`): `112.22 MiB` (1 row; `+112.22 MiB` if `rs_size=2`)
- Compute scratch, APR ring buffers, `eboot` heap (`[ESTIMATED]`): `~1,000.0 MiB`

| Context | Stock KV (`q8_0/q4_0`) | Stock Idx (`q8_0`) | Stock Direct Pool Total / Free | Tier-3 GPU-LRU + Stage | Tier-3 Idx (`q4_0`) | Tier-3 Direct Pool Total / Free | NVMe Cold KV (`/data`) | Physical PS5 Verdict |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **64K** (`65,536`) | `624.0 MiB` `[SRC]` | `32.7 MiB` `[SRC]` | `11,172.4 / +1,307.6 MiB` `[EST]` | `108.0 MiB` `[SRC+EST]` | `17.3 MiB` `[SRC]` | `10,641.0 / +1,839.0 MiB` `[EST]` | `0.75 GiB` `[SRC]` | **Use Stock KV** (`>1.3 GiB` free; avoids stage penalty) |
| **96K** (`98,304`) | `936.0 MiB` `[SRC]` | `45.4 MiB` `[SRC]` | `11,497.2 / +982.8 MiB` `[EST]` | `108.0 MiB` `[SRC+EST]` | `24.0 MiB` `[SRC]` | `10,647.8 / +1,832.2 MiB` `[EST]` | `1.13 GiB` `[SRC]` | **Tier-3 Recommended** (doubles headroom to `~1.83 GiB`) |
| **128K** (`131,072`) | `1,248.0 MiB` `[SRC]` | `58.2 MiB` `[SRC]` | `11,821.9 / +658.1 MiB` `[EST]` | `108.0 MiB` `[SRC+EST]` | `30.8 MiB` `[SRC]` | `10,654.5 / +1,825.5 MiB` `[EST]` | `1.50 GiB` `[SRC]` | **Tier-3 Required** (stock `<768 MiB` danger zone) |
| **256K** (`262,144`) | `2,496.0 MiB` `[SRC]` | `109.2 MiB` `[SRC]` | `13,120.9 / -640.9 MiB` (**OOM**) | `108.0 MiB` `[SRC+EST]` | `57.8 MiB` `[SRC]` | `10,681.5 / +1,798.5 MiB` `[EST]` | `3.00 GiB` `[SRC]` | **Primary Target (`CONDITIONAL GO`)** |
| **512K** (`524,288`) | `4,992.0 MiB` `[SRC]` | `211.2 MiB` `[SRC]` | `15,718.9 / -3,238.9 MiB` (**OOM**) | `108.0 MiB` `[SRC+EST]` | `111.8 MiB` `[SRC]` | `10,735.5 / +1,744.5 MiB` `[EST]` | `6.00 GiB` `[SRC]` | Stretch target (`>262K` requires RoPE/YaRN verification `[UNVERIFIED]`) |
| **1M** (`1,048,576`) | `9,984.0 MiB` `[SRC]` | `415.2 MiB` `[SRC]` | `20,914.9 / -8,434.9 MiB` (**OOM**) | `108.0 MiB` `[SRC+EST]` | `219.8 MiB` `[SRC]` | `10,843.5 / +1,636.5 MiB` `[EST]` | `12.00 GiB` `[SRC]` | Out-of-distribution RoPE (`context_length = 262,144`) + indexer scaling `[UNVERIFIED]` |

*(Note: `[SRC]` = Source-derived from GGUF headers & llama.cpp allocator code; `[EST]` = Estimated total including unmeasured Qwen3.8 runtime/MoE-cache heap; all runtime Direct Pool figures on `PPSA99580` are `[UNVERIFIED]` until live launch.)*

---

## 13. Prefill & Decode Performance Model

- **Per-Token NVMe Decode Traffic:**
  With `gpu_block_slots = 2048` (`8,192` token rows, `4×` the active `2,051` QSA top-k window), `feat/qsa-ram-kv` measured **`~96.0%`** GPU-LRU cache hit rate on Cyber-Frost-35B @ 256K.
  - Expected misses per layer-step (`4%` of `512` blocks): `~20.5` blocks × `12` QSA layers = **`~246` `4 KiB` sectors = `~0.96 MiB / token`** read via 4–8 parallel `pread` threads (`+48 KiB` write for appending the new token across 12 layers = `~1.0 MiB / token`).
  - Even on worst-case `20%` miss rate (sudden topic jump in coding agent): `~1,229` sectors = **`4.80 MiB / token`** read.
  - **PS5 writable `/data` random-4KiB `pread` speed:** **`UNVERIFIED`** (must be microbenchmarked on console before deploying 256K).
    - If `/data` multi-thread QD=8 `4 KiB` `pread` achieves `>= 1.5–2.5 GiB/s` (realistic PCIe Gen4 internal SSD via FreeBSD kernel): `0.96 MiB` takes **`~0.4–0.65 ms`** (`+4.80 MiB` worst-case **`~2–3 ms`**), vs baseline `40–100 ms/token` MoE decode time (`< 5%` overhead!).
    - If `/data` random `4 KiB` `pread` stalls below `200 MiB/s` due to PS5 sandbox/filesystem lock contention (`4.80 MiB` = `24+ ms`), decode throughput drops significantly and would require batching adjacent blocks or an asymmetric warm RAM ring (only if Direct Pool allows).
- **256K Prefill Usability Bottleneck (CRITICAL):**
  - On `PPSA99579` (`96K` baseline), prompt processing measured **`83.9–95.0 tok/s`**. `Qwen3.8-Flash-Next` has smaller MoE cache headroom and **512 experts** (`unsloth-UD-IQ4_XS` vs `AD-IQ4_XS`). Even assuming `~80–120 tok/s` cold prefill, a fresh `256K` prefill takes **`~35–55 minutes`!**
  - **Coding-Agent Implication:** Tier-3 NVMe KV is practical for **growing multi-turn Pi Agent sessions** (`0 → 256K` incrementally over 50–150 turns, paired with PS5LM's `0020` disk prompt spillover for fast cold reloads), NOT one-shot cold `256K` single-turn prompts.

---

## 14. Coding-Agent Correctness Strategy (`ledgerflow` 12-Point Test Matrix)

Our offline prototype validates structural invariants, while live coding correctness will target the existing 6-subsystem `ledgerflow` suite (`19` tests, `15` planted initial bugs) plus 12 long-context integrity checks:
1. Early-context symbol/type definition recall (`0–4K`) at `256K` depth (`block_id = 0` vs `65000+`).
2. Cross-file signature consistency across 6 `ledgerflow` modules separated by >`128K` tokens of tool logs.
3. Spec override handling (old requirement superseded by newer user correction — must not confuse CLOCK hit with stale rank).
4. Multi-turn JSON / tool-call schema adherence at `192K–256K`.
5. Sequence truncation (`seq_rm`) + stale generation rejection (`seq_gen` monotonic guard).
6. Mid-prefill request cancellation leaving zero partial corrupt sectors (`cancel_flag` abort verified).
7. Recovery after GPU-LRU eviction & NVMe reinsertion.
8. Corrupt-sector fail-closed behavior (CRC32C catch).
9. `15/15` defect resolution pass rate on `ledgerflow` at `128K` and `256K` (`T=0`, deterministic sorted top-k blocks).
10. Partial tail-block boundary transitions (`pos % 4 = 1, 2, 3 -> 0`) during streamed tool outputs.
11. Slot save/restore state coherence (`0015` / `0020` integration).
12. `llama-qsa` `n_rs_seq` recurrent GDN consistency under chunked ubatch splits.

---

## 15. Security, Source Manifest & Hardware Safety Assessment

All external repos were audited read-only before any compilation; no upstream installer scripts (`curl | bash`, `apply_wiring.py`, `setup.py`) were executed.

| Repo / Artifact | Pinned Commit / Hash | License | Security / Safety Finding |
|---|---|---|---|
| `Tsukabe-Admin/llama.cpp` (`feat/qsa-ram-kv`) | `205c9ac27a836e7781d426f9a248d0a58dc718c3` | MIT | Clean C++/CUDA/Vulkan diff (`qsa-ram-kv.full.diff` `2c1e2186...`); zero network/exec hooks |
| `zellige-ai/basinkv` | `f5262a7d978e392f50db947af8769dd1ac7e10c1` | Apache-2.0 | Audited `ssd_tier.py` & `qsa_sglang_cuda.py`; pure reference inspection only |
| `simplexai-labs/PolyStrata` | `1d2484d82edfb16e72ebb29613f87ce3af5ddbb4` | MIT | Audited `docs/QSAROWS.md` & `README.md`; pure reference inspection only |
| `LMCache/LMCache` | `f961b0f98740149507406aa8abb7fd642264f982` | Apache-2.0 | Prefix-cache server only; not used |
| `shivnathtathe/diskllm` | `6942cab647f868c581bddce5fe73ff23def5e036` | MIT | Audited `ssd_kv_bench.py` & `README.md`; mmap bottleneck rejected |
| `xPU-IO/Tutti` | `12210b0d2885c5eff4409630588d305ab904d49f` | Apache-2.0 | Requires kernel `snvme.ko` + CUDA; incompatible with PS5 |
| `ps5lm-qwen4` (`PPSA99577` base) | `95dc512fc3b469341e8f42e72203ec0df78b08b1` + `llama.cpp` `d2bceda3d` | GPL-3.0 / MIT | Completely untouched; all 33 patches SHA-256 cataloged |

**Hardware Failure Modes Explicitly Mitigated in Prototype:**
- Invalid buffer lifetime / out-of-bounds GPU slot index → bounds-checked `max_blocks_per_layer` + `std::unique_ptr` RAII cleanup before `::close(fd)`.
- Unaligned sector / Vulkan `uvec4` stride → constructor asserts `k_row_bytes % 16 == 0`, `v_row_bytes % 16 == 0`, `posix_memalign(4096)` slabs, sector <= `4096 B`.
- Stale KV / corrupt disk read → fail-closed slot unbind + dual CRC32C (`header_crc` + `payload_crc`) + monotonic `seq_gen` + `layer_id`/`block_id` header checks.

---

## 16. Isolated Implementation Status & 17. Prototype Hashes

Implemented and built cleanly as `ctxeng` under `/home/ctxeng/ps5lm-ctxengine/proto/` with `g++ -std=c++20 -O2 -g -Wall -Wextra -Werror -fsanitize=address,undefined -pthread`:

**CPU-Only + Sanitizer Test Results (`logs/test_qsa_nvme_kv.log` — `RC=0`, zero ASan/UBSan findings):**
1. `[PASS] Test 1:` Exact Qwen3.8 geometry (`12` QSA layers, `2,048` blocks = `8,192` token rows = `78.00 MiB` GPU-LRU, `0 MiB` Warm RAM, `16 B` aligned K/V slabs).
2. `[PASS] Test 2 & 4:` Arbitrary prefill chunk splits (`7, 13, 19, 60`) + partial-block completion at `pos=99` + CPU sparse attention parity vs un-offloaded reference (`max_diff = 0.00e+00`).
3. `[PASS] Test 3, 9 & 10:` 256K addressing (`blk 0` & `blk 65000`), second-chance CLOCK wrap eviction & NVMe reinsertion, optional Tier-2 Warm Ring parity (`0` vs `16`), and no-MTP previous-step lookahead prefetch tracking.
4. `[PASS] Test 5 & 6:` Partial sequence truncation (`truncate_seq(6)` masking `0x3`), `clear()`, stale-generation rejection, and mid-prefill cancellation safety (`Canceled`).
5. `[PASS] Test 8:` Fault injection — single-bit payload flip (`CorruptCrc`), header tamper (`CorruptCrc`), and file truncation (`ShortRead`) all fail closed cleanly.
6. `[PASS] Test 11:` Full 12-layer parallel `pread` stress (`384` NVMe sector reads on cold miss, `384` GPU-LRU hits / `0` NVMe reads on repeat step).

**Prototype Artifact SHA-256 Checksums (`/home/ctxeng/ps5lm-ctxengine/proto/SHA256SUMS.txt`):**
- `qsa_nvme_kv.hpp`: `9b715f74801c50b437509716fd0c0bcc85e0b095e6f5832306cd85f2279291bb`
- `qsa_nvme_kv.cpp`: `8ea0d1a58daf374f13d95705d97e78ee522082928e8b4eb3be2635c18644c1fb`
- `test_qsa_nvme_kv.cpp`: `2a8675edcf3a09845030421bc976e17681d3d48f00f6dd0c1a6e38541feb9a88`
- `qsa_block_mask.comp`: `c081f472b52b56e03e7c076bc1a4d6e9d4c92def4af098b220294f06cdff8f42`

---

## 18. Explicit Unknowns (`UNVERIFIED` Until Authorized PS5 Hardware Testing)

1. **PS5 `/data` Writable NVMe Random `4 KiB` `pread` Latency:** Throughput and FreeBSD kernel mutex contention under `parallel_pread_pool` on FW `10.60` when running concurrently with `/app0/` APR MoE expert DMA.
2. **Actual `Qwen3.8-Flash-Next unsloth-UD-IQ4_XS` Live Direct Pool Consumption:** Exact resident dense weight size (`~4,044 MiB` est.) and MoE water-fill slot allocation at `5,120 MiB` (`4,375 MiB` min) on PS5 `10.60`.
3. **`qsa_kv_cache_plan.comp` Workgroup LDS (`33,804 B`) on Oberon RADV:** Passes `spirv-val` (`1.2`), but actual RADV shader compilation/dispatch occupancy on AMD Oberon needs hardware verification (and note our Tier-3 NVMe path only needs CPU block-LRU planning + `qsa_block_mask.comp`!).
4. **Prefill Speed at 256K:** Actual `llama.cpp` `d2bceda3d` + `#33172` + `#33007` prefill tok/s on Qwen3.8 at `128K–256K`.
5. **`> 256K` Contexts (`512K`, `1M`):** Model metadata declares `qwen4exp.context_length = 262144`; RoPE/YaRN behavior and accuracy past `256K` are unverified.

---

## Phase 6 — Future Isolated Deployment Proposal (NOT EXECUTED)

- **Identity:** Continue with isolated **`PPSA99580`** (`PS5LM Qwen3.8 FN APR`, port `8084`) or fork `PPSA99582` for experimental context-engine builds, keeping `PPSA99577`, `PPSA99578`, and `PPSA99579` completely untouched.
- **Storage Split:**
  - Read-only APR model shards (`87.25 GiB`): packaged inside `/app0/models/` via `pprpack` (requires `~175–180 GiB` free console SSD during PKG install, or `~262 GiB` peak if staged in `/data/pkg_tmp/`).
  - Writable cold QSA KV store: `/data/PS5LM-Qwen38-Flash-Next-APR/kv_cold.bin` (`3.00 GiB` reserved for `256K`, `6.00 GiB` for `512K`, using `fsync`/atomic generation tags; never shares storage with `/app0/`).
- **Direct Pool Safety Gate:** Refuse startup if initial post-load largest contiguous free Direct Pool block `< 1,024 MiB` (to safely cover Vulkan prefill scratch and `rs` state); stop progression immediately if free block drops `< 512 MiB`.
- **Mandatory Pre-Launch Gates (Before Any 256K PS5 Test):**
  1. Port `#33172` + `#33007` cleanly onto an isolated PS5LM worktree and build `PPSA99580` with `Tier-3 NVMe QSA Block-LRU` opt-in (`LLAMA_QSA_NVME_KV=1`).
  2. Run a tiny **read-only `/data` random `4 KiB` `pread` latency microbenchmark** on PS5 (`< 5 ms` per 300-block batch required).
  3. Validate `Qwen3.8` stock `64K` baseline first (`load`, Direct Pool free, `ledgerflow` `15/15`, tok/s).
  4. Step progressively **`96K` → `128K` → `192K` → `256K`** with `LLAMA_QSA_NVME_KV=1` and `LLAMA_QSA_IDX_TYPE=q4_0`, checking Direct Pool + `ledgerflow` pass rate + zero CRC errors at every milestone.

---

## 19. Final Decision

**Verdict: `CONDITIONAL GO` for Tier-3 NVMe Sector-Aligned QSA Block-LRU (`78.00 MiB` GPU-LRU) targeting `256K` on PS5 Native; `NO-GO` for Pure Tier-2 Host-RAM KV Offloading.**

The offline Tier-3 NVMe prototype (`qsa_nvme_kv`) and all 4 Vulkan compute shaders (`spirv-val` validated) are ready in `/home/ctxeng/ps5lm-ctxengine/proto/`, and **0 production files or PS5 applications were modified**.
