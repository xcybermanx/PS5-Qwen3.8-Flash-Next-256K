# PS5 Native: Qwen3.8-Flash-Next (177B MoE) at 256K Context via Tier-3 NVMe QSA Block-LRU

> Running an **87.25 GiB, 177B-parameter (4.6B active) sparse MoE LLM** natively on a single **PlayStation 5** (12.1875 GiB GPU Direct Pool) up to **262,144 tokens of context** using **Sony APR hardware DMA** (`~6.88 GiB/s`) and a custom **Tier-3 NVMe QSA Block-LRU KV engine**.

---

## Highlights (Measured on Real PS5 Hardware)

- **Model:** `Qwen3.8-Flash-Next` (`Huihui-Qwen3.8-Flash-Next-abliterated-v2-GGUF`, `unsloth-UD-IQ4_XS`, 87.25 GiB across 3 GGUF shards)
- **Platform:** PlayStation 5 Native GameOS (FW 10.60, AMD Zen 2 16T, AMD Oberon Vulkan, 12.1875 GiB Direct Pool) — **not PS5 Linux**
- **Hardware APR DMA Throughput:** **6,863–6,893 MiB/s** (`~6.7 GiB/s`, zero `pread` fallback)
- **Model Load Time:** **13.38–13.71 seconds** across all context sizes (64K → 256K)
- **Memory Safety:** **2,078.7 MiB free Direct Pool** (`2,074 MiB` largest contiguous block) remaining **even at 262,144 context**
- **Correctness:** **100% pass (5/5 unit tests + exact needle retrieval)** across all 5 progressive context stages (`64K`, `96K`, `128K`, `192K`, `256K`)
- **Thermals:** Cool and silent throughout (`39–46 °C` CPU, `37–42 °C` SoC, `36–42 °C` M.2 NVMe)

---

## Measured Progressive Context Benchmarks (64K → 256K)

All runs executed on a single PlayStation 5 Native console (`PPSA99580`) with `-b 256 -ub 256`, `LLAMA_QSA_NVME_KV=1`, QSA index `q4_0`, and hardware APR streaming.

| Stage | Live `n_ctx` | Boot Time | Prompt Tokens | Prefill (PP) | Decode (TG) | APR DMA | NVMe Read | QSA LRU Hit | Free Direct Pool (Post) | Largest Block | Needle + 5/5 Code Tests |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| **64K** | 65,536 | 13.71 s | 15,461 | **30.44 tok/s** | **4.88 tok/s** | 6,883 MiB/s | 396.5 MiB/s | 83.8% | 2,324.5 MiB | 2,320 MiB | PASS (5/5) |
| **96K** | 98,304 | 13.38 s | 15,461 | **30.48 tok/s** | **4.85 tok/s** | 6,870 MiB/s | 395.7 MiB/s | 83.8% | 2,304.0 MiB | 2,304 MiB | PASS (5/5) |
| **128K** | 131,072 | 13.58 s | 15,462 | **30.44 tok/s** | **4.85 tok/s** | 6,863 MiB/s | 397.5 MiB/s | 83.8% | 2,273.3 MiB | 2,272 MiB | PASS (5/5) |
| **192K** | 196,608 | 13.49 s | 15,462 | **30.43 tok/s** | **4.82 tok/s** | 6,865 MiB/s | 397.8 MiB/s | 83.8% | 2,232.3 MiB | 2,234 MiB | PASS (5/5) |
| **256K** | 262,144 | 13.38 s | 23,142 | **19.01 tok/s** | **2.62 tok/s** | 6,893 MiB/s | 426.5 MiB/s | 66.4% | 2,078.7 MiB | 2,074 MiB | PASS (5/5) |

> **Why did 256K slow down from 4.82 to 2.62 tok/s?**
> Telemetry isolated the exact culprit: synchronous, single-threaded, uncoalesced 4 KiB `pwrite` calls across 12 sparse 256 MiB layer strides in `kv_cold.bin` (`70,896` writes at `0.5 MiB/s` = `518.8 s` cumulative UFS write time), while random NVMe reads remained fast at `426.5 MiB/s` and decode LRU hit rate stayed at `98.0%`. See [docs/TG_OPTIMIZATION_AND_MFLASHKV_AUDIT.md](docs/TG_OPTIMIZATION_AND_MFLASHKV_AUDIT.md) for the full root-cause breakdown and concrete fixes.

---

## Architecture: How an 87 GiB Model + 256K Context Fits in 12.19 GiB

```text
┌─────────────────────────────────────────────────────────────────────────┐
│                     PlayStation 5 Native (GameOS)                       │
├──────────────────────────────┬──────────────────────────────────────────┤
│  GPU Direct Pool (12.19 GiB) │  PS5 Internal NVMe SSD                   │
│                              │                                          │
│  • Resident non-expert       │  [Read-Only /app0/models/ via APR DMA]   │
│    weights & shared experts  │  • 3× GGUF shards (87.25 GiB total)      │
│  • Water-filled MoE Expert   │  • Streamed at ~6.88 GiB/s hardware DMA  │
│    Cache (VRAM LRU)          │                                          │
│  • QSA Block-LRU Hot Cache   │  [Writable /data/.../kv_cold.bin]        │
│    (fixed GPU budget)        │  • Cold QSA KV blocks (4 KiB aligned)    │
│  • QSA q4_0 Indexer          │  • Parallel pread pool (~400 MiB/s)      │
│  • >2.0 GiB Free Headroom    │  • CRC / generation integrity checks     │
└──────────────────────────────┴──────────────────────────────────────────┘
```

1. **MoE Weight Streaming via Hardware APR:** Routed experts live inside `/app0/models/` and stream directly via PS5 `libSceAmpr.prx` hardware DMA at ~6.88 GiB/s with zero `pread` fallback.
2. **Tier-3 NVMe QSA Block-LRU (`llama-qsa-nvme-kv`):** Instead of holding the entire 256K KV cache inside the 12.19 GiB Direct Pool, Qwen Sparse Attention (QSA) selects only the top-K relevant KV blocks per step. Hot blocks stay resident in a fixed-size GPU LRU cache; cold blocks live on NVMe in `kv_cold.bin` and are fetched on demand with CRC and generation validation.

---

## Comparison: Qwen3.8-Flash-Next (177B) vs. Qwen4-35B-A3B on the Same PS5

| Metric | Qwen4-35B-A3B Uncensored (`AD-IQ4_XS`) | Qwen3.8-Flash-Next (`UD-IQ4_XS`) |
|---|---:|---:|
| Total Model Size | ~35.4 GiB (Backbone + Q8_0 PLE) | 87.25 GiB (3 shards, embedded PLE) |
| Active / Total Params | ~3B / 35B MoE | ~4.6B / 177B MoE |
| MTP Speculative Decoding | Yes (`n=1` enabled) | No (checkpoint has no MTP weights) |
| Max Verified Safe Context | 96K (`602 MiB` largest free block) | **256K (`2,074 MiB` largest free block)** |
| Decode Speed (TG) | **~23–25 tok/s** | **4.82–4.88 tok/s** (64K–192K) / 2.62 tok/s (256K) |
| Best Daily Role | Fast interactive coding & reasoning | Ultra-long-context (128K–256K) deep analysis |

---

## Repository Contents

- [`patches/0096-qsa-nvme-kv-block-lru.patch`](patches/0096-qsa-nvme-kv-block-lru.patch) — Complete 11-file applyable patch rebased onto `cobanov/PS5LM` (`0001`–`0042`, v2 with write-back LRU + SSE4.2 HW CRC32C + PR `#161` review fixes), also available directly on the buildable fork branch [`xcybermanx/PS5LM` (`feat/qsa-nvme-kv-256k`)](https://github.com/xcybermanx/PS5LM/tree/feat/qsa-nvme-kv-256k).
- [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) — Complete measured telemetry across 64K, 96K, 128K, 192K, and 256K context stages.
- [`docs/LONG_CONTEXT_MEMORY_ENGINE.md`](docs/LONG_CONTEXT_MEMORY_ENGINE.md) — Architecture design report for the Tier-3 NVMe QSA Block-LRU memory engine.
- [`docs/TG_OPTIMIZATION_AND_MFLASHKV_AUDIT.md`](docs/TG_OPTIMIZATION_AND_MFLASHKV_AUDIT.md) — Deep audit of MFlashKV transferability, the 256K write bottleneck, and realistic TG speed limits (10 / 15 / 20 tok/s verdict).
- [`docs/HARDWARE_FEASIBILITY_AUDIT.md`](docs/HARDWARE_FEASIBILITY_AUDIT.md) — Hardware-first audit comparing candidate MoE models for a single PS5.
- [`docs/DEEPSEEK_V41_FLASH_NO_GO.md`](docs/DEEPSEEK_V41_FLASH_NO_GO.md) — Why DeepSeek V4.1 Flash-1017 was classified NO-GO for a single PS5.
- [`patches/llama-qsa-nvme-kv/`](patches/llama-qsa-nvme-kv/) — Clean, standalone C++ implementation (`llama-qsa-nvme-kv.h`, `llama-qsa-nvme-kv.cpp`) and unit test (`test_qsa_nvme_kv.cpp`) for Tier-3 NVMe QSA Block-LRU.

### Buildable PS5LM Fork

Looking to build it directly with `scripts/build-app.sh`? Use the synced fork branch:
- **Fork Branch:** https://github.com/xcybermanx/PS5LM/tree/feat/qsa-nvme-kv-256k

---

## Legal & Clean-Room Notice

This repository contains **only** original documentation, measured benchmark telemetry, and clean open-source C++ patches for `llama.cpp`. It contains **no** proprietary Sony SDK files, PRXs, firmware, compiled PS5 binaries/PKGs, or GGUF model weights.

Built on top of the incredible work by [cobanov/PS5LM](https://github.com/cobanov/PS5LM) and [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp).

## License

MIT — see [LICENSE](LICENSE).
