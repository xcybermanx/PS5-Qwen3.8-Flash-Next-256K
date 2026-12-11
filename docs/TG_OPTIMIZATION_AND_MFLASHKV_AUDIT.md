# TG-First Optimization & MFlashKV Transferability Audit

This document summarizes two deep, read-only engineering audits performed on our PS5 Native `Qwen3.8-Flash-Next` (`UD-IQ4_XS`) deployment:

1. **MFlashKV Transferability Audit** — evaluating what ideas from [MiniMax-AI/MFlashKV](https://github.com/MiniMax-AI/MFlashKV) transfer to PlayStation 5 Native (Vulkan + FreeBSD-derived UFS/NVMe).
2. **15–20 tok/s TG Feasibility Verdict** — determining the realistic hardware ceiling for token generation (TG) of a 177B-A4.6B MoE model on a single PS5.

---

## 1. Root Cause of the 256K Regression

Comparing the measured 192K and 256K runs:

| Metric | 192K (15.5K prompt) | 256K (23.1K prompt) |
|---|---:|---:|
| Prefill | 30.43 tok/s | 19.01 tok/s |
| Decode (TG) | 4.82 tok/s | 2.62 tok/s |
| NVMe Random Reads | 397.8 MiB/s | 426.5 MiB/s |
| NVMe Writes (`pwrite`) | 4.0 MiB/s (46.0 s) | **0.5 MiB/s (518.8 s)** |
| Decode QSA LRU Hit Rate | 98.8% | 98.0% |

- **Why writes collapsed to 0.5 MiB/s:** `kv_cold.bin` was written via synchronous, single-threaded, uncoalesced 4 KiB `pwrite()` calls scattered across 12 sparse 256 MiB layer strides, triggering heavy UFS indirect-block and metadata serialization (~7.32 ms average per 4 KiB write).
- **Immediate software fixes inspired by MFlashKV:**
  1. **Preallocate `kv_cold.bin` extents** up front (eliminating sparse indirect-block allocation during inference).
  2. **Coalesce contiguous 4 KiB writes** per layer into larger sequential flushes (e.g., 64–256 KiB).
  3. **Asynchronous write-behind thread / ring buffer** so decode never stalls waiting on cold KV persistence.

> Note: MFlashKV's GPU-initiated NVMe I/O (`DOCA GPUNetIO` / custom SSD target kernel module / CUDA Graphs) does **not** transfer to PS5 Native Vulkan, because PS5 applications cannot take direct controller ownership of the NVMe submission/completion queues. However, its **batched submit/finish queue model, extent preallocation, and coalesced I/O** transfer cleanly to CPU-side POSIX/FreeBSD I/O threads.

---

## 2. Recommended Context Profiles (TG-First)

| Profile | Context (`-c`) | Measured TG | Free Direct Pool | Best Use Case |
|---|---:|---:|---:|---|
| **Speed / Daily Coding** | `98,304` or `131,072` | **4.85 tok/s** | 2,273–2,304 MiB | Pi Agent / OpenCode multi-file coding |
| **Balanced Long-Context** | `196,608` | **4.82 tok/s** | 2,232 MiB | Full-repo audits & architecture review |
| **Maximum Context** | `262,144` | 2.62 tok/s *(~4.8+ tok/s est. after write coalescing)* | 2,079 MiB | Ultra-long documents / full codebase dumps |

---

## 3. Can Qwen3.8-Flash-Next Hit 10, 15, or 20 tok/s on One PS5?

### Hardware Roofline Breakdown (per generated token)

Every decode step of `Qwen3.8-Flash-Next` (`UD-IQ4_XS`, 177B total / 4.6B active) must:
1. Read active resident weights + shared experts from GDDR6.
2. Stream cache-missed routed experts across the 512-expert MoE layers from `/app0` via Sony APR DMA (`~6.88 GiB/s` measured sustained).
3. Run Vulkan compute (Gated DeltaNet + QSA + MoE FFN) and occasional NVMe QSA block fetches.

Even with **zero** NVMe write stalls and **zero** QSA misses, the **routed-expert APR DMA miss volume** dominates per-token latency because 512 routed experts across an 87.25 GiB model cannot all fit in the ~6 GiB MoE VRAM cache.

### Verdict Summary

| Target TG | Verdict | Reasoning |
|---|---|---|
| **~6 tok/s** | **ACHIEVABLE (Software Only)** | Eliminating synchronous 4 KiB `pwrite` stalls + write coalescing + minor CPU/Vulkan sync cleanup recovers the ~20–25% I/O overhead on the current `UD-IQ4_XS` model. |
| **10 tok/s** | **CONDITIONAL (Requires Model/Quant or MTP Change)** | Not achievable on `UD-IQ4_XS` without MTP due to APR expert-miss bandwidth. Potentially reachable only with a smaller quantization (`IQ2_XS` / `IQ3_XXS`, trading quality for higher VRAM cache hit rate) **or** a future checkpoint that includes compatible **MTP (`n=1`/`n=2`)** speculative draft weights. |
| **15 tok/s** | **NOT REALISTIC on Current Checkpoint** | Would require simultaneously: (a) compatible MTP2+ draft weights (~2× effective token acceptance) **and** (b) ~2× reduction in expert miss bytes per step (heavy quantization drop). |
| **20 tok/s** | **NO-GO on Single PS5 for 177B MoE** | Exceeds the combined APR DMA + GDDR6 bandwidth budget for 4.6B active parameters with 512 routed experts on one PS5. For 23–25+ tok/s interactive coding on PS5 Native, use **Qwen4-35B-A3B (`AD-IQ4_XS` + MTP `n=1`)**. |
