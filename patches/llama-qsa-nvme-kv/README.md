# Tier-3 NVMe QSA Block-LRU (`llama-qsa-nvme-kv`)

Standalone C++ implementation and unit test for **Tier-3 NVMe-backed Qwen Sparse Attention (QSA) Block-LRU KV caching** in `llama.cpp` / `PS5LM`.

## Files

- `llama-qsa-nvme-kv.h` — Public interface, block descriptor layout, and telemetry structs.
- `llama-qsa-nvme-kv.cpp` — Fixed-budget GPU Block-LRU cache, parallel `pread` pool for cold NVMe block fetches, CRC/generation validation, and `kv_cold.bin` backing store management.
- `test_qsa_nvme_kv.cpp` — Host-side unit test verifying block eviction, reload integrity, generation counters, and CRC checks.

## How It Works

1. Enables when `LLAMA_QSA_NVME_KV=1` is set in the runtime environment.
2. Maintains a fixed-size GPU-resident hot block pool inside the Vulkan Direct Pool so VRAM usage stays flat as `n_ctx` scales from `64K` to `256K`.
3. Evicts cold QSA KV blocks to a writable NVMe file (e.g., `/data/PS5LM-Qwen38-Flash-Next-APR/kv_cold.bin`).
4. Fetches only the QSA-selected top-K blocks on cache miss using a parallel `pread` pool (`~396–426 MiB/s` measured on PS5 internal NVMe) while validating block generation and CRC.

## Known Bottleneck & Next Optimizations

- Current cold-block persistence uses synchronous 4 KiB `pwrite()` calls across sparse layer strides, which degrades to `0.5 MiB/s` at 256K on UFS.
- Planned v2 improvements (see [`../../docs/TG_OPTIMIZATION_AND_MFLASHKV_AUDIT.md`](../../docs/TG_OPTIMIZATION_AND_MFLASHKV_AUDIT.md)):
  - Preallocate `kv_cold.bin` extents at startup.
  - Coalesce contiguous 4 KiB dirty blocks per layer into 64–256 KiB sequential writes.
  - Move cold persistence to an asynchronous background writer thread.
