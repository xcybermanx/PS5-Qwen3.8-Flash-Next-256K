# Measured PS5 Native Benchmarks — Qwen3.8-Flash-Next (`UD-IQ4_XS`)

All measurements below were captured directly from a single **PlayStation 5 (FW 10.60)** running **PS5LM Native** with hardware **APR DMA** (`libSceAmpr.prx`) and the **Tier-3 NVMe QSA Block-LRU** KV engine (`LLAMA_QSA_NVME_KV=1`).

## Test Hardware & Model Configuration

| Component | Value |
|---|---|
| Console | PlayStation 5 (Native GameOS, FW 10.60) |
| CPU / GPU | AMD Zen 2 (16 threads) / AMD Oberon (Vulkan) |
| GPU Direct Pool | `12,480 MiB` (`12.1875 GiB`) |
| Model | `huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated-v2-GGUF` (`unsloth-UD-IQ4_XS`) |
| Total Model Size | `93,682,584,224` bytes (`87.25 GiB`) across 3 SHA-256-verified GGUF shards |
| Batch / Ubatch | `-b 256 -ub 256` |
| QSA Index Quantization | `q4_0` |
| MTP Speculative Decoding | OFF (no MTP weights in checkpoint) |
| Model Storage | `/app0/models/` (read-only PPR package, hardware APR DMA) |
| Cold KV Storage | `/data/PS5LM-Qwen38-Flash-Next-APR/kv_cold.bin` (writable PS5 NVMe) |

---

## Progressive Context Scaling (64K → 256K)

Each stage performed a clean restart, verified `/health`, `/v1/models`, `/props`, and ran a long-context prompt containing an embedded needle token plus a Python coding task (`compute_net` with exact banker's rounding) validated against 5 automated unit tests.

| Metric | 64K | 96K | 128K | 192K | 256K |
|---|---:|---:|---:|---:|---:|
| Live `n_ctx` | 65,536 | 98,304 | 131,072 | 196,608 | 262,144 |
| Boot & Load Wall Time | 13.71 s | 13.38 s | 13.58 s | 13.49 s | 13.38 s |
| Prompt Tokens | 15,461 | 15,461 | 15,462 | 15,462 | 23,142 |
| Completion Tokens | 116 | 116 | 116 | 116 | 128 |
| **Prefill Speed (PP)** | **30.44 tok/s** | **30.48 tok/s** | **30.44 tok/s** | **30.43 tok/s** | **19.01 tok/s** |
| **Decode Speed (TG)** | **4.88 tok/s** | **4.85 tok/s** | **4.85 tok/s** | **4.82 tok/s** | **2.62 tok/s** |
| Direct Pool Free (Load) | 2,345.0 MiB | 2,324.5 MiB | 2,293.8 MiB | 2,263.0 MiB | 2,211.8 MiB |
| Largest Block (Load) | 2,344 MiB | 2,328 MiB | 2,296 MiB | 2,258 MiB | 2,212 MiB |
| Direct Pool Free (Post) | 2,324.5 MiB | 2,304.0 MiB | 2,273.3 MiB | 2,232.3 MiB | 2,078.7 MiB |
| Largest Block (Post) | 2,320 MiB | 2,304 MiB | 2,272 MiB | 2,234 MiB | 2,074 MiB |
| CPU Heap (Post) | 0.33 GiB | 0.33 GiB | 0.33 GiB | 0.34 GiB | 0.41 GiB |
| Needle Retrieval | PASS | PASS | PASS | PASS | PASS |
| Python Unit Tests | 5/5 PASS | 5/5 PASS | 5/5 PASS | 5/5 PASS | 5/5 PASS |
| Temps (CPU / SoC / M.2) | 44 / 42 / 41 °C | 46 / 42 / 42 °C | 46 / 42 / 42 °C | 45 / 41 / 42 °C | 39 / 37 / 36 °C |

---

## APR Hardware DMA & NVMe QSA Telemetry

| Metric | 64K | 96K | 128K | 192K | 256K |
|---|---:|---:|---:|---:|---:|
| APR `apr_sync` Throughput | 6,883 MiB/s | 6,870 MiB/s | 6,863 MiB/s | 6,865 MiB/s | 6,893 MiB/s |
| `pread` Fallback Count | 0 | 0 | 0 | 0 | 0 |
| QSA Overall LRU Hit Rate | 83.8% | 83.8% | 83.8% | 83.8% | 66.4% |
| QSA Decode LRU Hit Rate | 98.8% | 98.8% | 98.8% | 98.8% | 98.0% |
| NVMe Random Reads | 321,618 (1,256.3 MiB) | 322,364 (1,259.2 MiB) | 321,826 (1,257.1 MiB) | 321,992 (1,257.8 MiB) | 1,252,503 (4,892.6 MiB) |
| NVMe Read Throughput | 396.5 MiB/s | 395.7 MiB/s | 397.5 MiB/s | 397.8 MiB/s | 426.5 MiB/s |
| NVMe Writes (4 KiB `pwrite`) | 47,616 (186.0 MiB) | 47,616 (186.0 MiB) | 47,616 (186.0 MiB) | 47,616 (186.0 MiB) | 70,896 (276.9 MiB) |
| NVMe Write Time | 45.8 s | 45.8 s | 45.8 s | 46.0 s | 518.8 s |
| NVMe Write Throughput | 4.1 MiB/s | 4.1 MiB/s | 4.1 MiB/s | 4.0 MiB/s | **0.5 MiB/s** |
| CRC / Integrity Errors | 0 | 0 | 0 | 0 | 0 |

---

## Key Observations

1. **Flat Direct Pool Scaling:** Increasing `n_ctx` 4× from `65,536` to `262,144` only consumed **~246 MiB** of additional Direct Pool memory (`2,324.5 MiB` → `2,078.7 MiB`), leaving over **2.0 GiB** of contiguous GPU memory free.
2. **Zero Thermal Throttling:** Even under sustained 20-minute 256K workloads, CPU/SoC/M.2 temperatures stayed below `46 °C`.
3. **Bottleneck Isolation:** Hardware APR DMA sustained `~6.88 GiB/s` and NVMe random reads sustained `~400–426 MiB/s`. The entire 256K slowdown came from synchronous, single-threaded 4 KiB UFS `pwrite` calls (`0.5 MiB/s`) across sparse file extents.
