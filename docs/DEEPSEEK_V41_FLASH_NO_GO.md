# DeepSeek-V4.1-Flash-1017 Abliterated — PS5 Native Feasibility Mini-Report

**Verdict:** `NO-GO` on a single PlayStation 5 (`12.1875 GiB` Direct Pool)  
**Repository:** [`orcarouter/DeepSeek-V4.1-Flash-1017-abliterated-GGUF`](https://huggingface.co/orcarouter/DeepSeek-V4.1-Flash-1017-abliterated-GGUF) (`main` @ `322384b8013a3e79baf1858ee7c759e1f5c8fbeb`)  
**Action Taken:** Stopped before download — `0` bytes downloaded, `PPSA99579` not created, `PPSA99577` / `PPSA99578` untouched.

---

## 1. `Mix-256G` vs. `Mix-128G` Header Audit Summary

| Metric | `Mix-256G` (7 Shards) | `Mix-128G` (5 Shards) |
|---|---:|---:|
| **Total Download** | `322.63 GiB` (`346.38 GB`) | `209.15 GiB` (`224.57 GB`) |
| **Engram Table (`Shard 2`, `IQ4_NL`, lazy disk)** | `103.00 GiB` (`110.595 GB`) | `103.00 GiB` (`110.595 GB`) |
| **Non-Engram Model Weights** | `219.63 GiB` (`235.78 GB`) | `106.15 GiB` (`113.98 GB`) |
| **`token_embd.weight` (lazy streamable)** | `517.8 MiB` (`Q6_K`) | `355.1 MiB` (`Q4_K`) |
| **`output.weight` + `blk.0-39` Non-Expert (Resident VRAM)** | **`6,885.5 MiB` (`6.72 GiB`)** | **`5,060.3 MiB` (`4.94 GiB`)** |
| **`blk.0-39` Routed Experts (`384` × `40L`, `top-6`)** | `212.35 GiB` (`217,451 MiB`) | `100.85 GiB` (`103,275 MiB`) |
| **MoE Cache Groups (`0093`) & Per-Expert Size** | `8` groups (`11.8–18.4 MiB/exp`) | `5` groups (`6.75–8.01 MiB/exp`) |
| **Pass-1 Floor (`384` slots/group)** | **`44,178.8 MiB` (`43.14 GiB`)** | **`13,702.5 MiB` (`13.38 GiB`)** |
| **Est. MoE Cache Hit Coverage on PS5** | `~2.1%` (`@ ~4.1 GiB` budget) | `~5.5%` (`@ ~5.6 GiB` budget) |
| **Est. Expert SSD `pread` per Generated Token** | `~3.55 GiB / token` | `~1.54 GiB / token` |
| **Author Eval vs. Lossless BF16 (`32 × 2k`)** | KLD `0.0507`, Top-1 `93.74%`, PPL `+2.4%` | **KLD `0.5202`, Top-1 `78.50%`, PPL `+54.7%`** |

---

## 2. What PS5LM *Does* Support vs. Hard Blockers

### Supported in `PS5LM@95dc512fc` / `llama.cpp@d2bceda3d`
- `deepseek41.cpp` (`LLM_ARCH_DEEPSEEK41`) and `joyai-llm` pre-tokenizer are implemented.
- On-demand Engram streaming (`llm_graph_input_dsv41::set_input`) reads only `48 × 144 B ≈ 6.9 KiB/token` from the `103.00 GiB` `IQ4_NL` Shard 2 (`per_layer_token_embd.weight` `[256, 768022850]`).
- All shard quant types (`IQ1_S`–`MXFP4`, `Q4_K`–`Q8_0`, `BF16`, `F32`) have Vulkan shaders, and `LLAMA_SPLIT_FALLBACK_DIR` (`0038`) handles external shard discovery.

### Four Hard Blockers on a Single PS5
1. **Direct Pool Exhaustion (`12,480 MiB` Total):** Resident dense/attention/`output.weight` alone consume `5,060.3 MiB` (`Mix-128G`) or `6,885.5 MiB` (`Mix-256G`). After KV/indexed-KV (`dsv4`), compute buffers, RADV overhead, and dashboard (~`1.5–2.0 GiB`), only `~5.5–6.0 GiB` (`Mix-128G`) or `~3.8–4.2 GiB` (`Mix-256G`) remain for the MoE cache.
2. **MoE Cache Floor Failure & Startup/Prefill Crash (`llama-moe-cache.cpp:705-824, 1411-1424`):**
   - Pass-1 water-fill (`13.38 GiB` for `Mix-128G`, `43.14 GiB` for `Mix-256G`) exceeds the entire `12.19 GiB` Direct Pool.
   - Proportional fallback leaves 1-layer expert groups with only `~16–19` slots (`Mix-128G` @ `5,632 MiB`) or `~5–6` slots (`Mix-256G`), causing `check_stream()` to throw a fatal `std::runtime_error` (`"the MoE cache is too small..."`) for any `-ub > 2..3`.
3. **Unusable `pread` Storage Bottleneck + Quality Collapse:**
   - Folder-mounted external shards under `/data/` cannot use Sony APR DMA and fall back to POSIX `pread`. At `2.1–5.5%` cache coverage, nearly every `6 × 40 = 240` expert reads per token misses cache, forcing `~1.54–3.55 GiB` of random SSD reads **per output token** (`~0.1–1.0 tok/s`).
   - Meanwhile, `Mix-128G` at `1.59 bpw` is explicitly flagged by OrcaRouter as *"heavily degraded"* (`+54.7%` PPL, `78.5%` Top-1).
4. **Disk Space (`Mix-256G`):** PS5 `/user` has `280.74 GiB` (`301.46 GB`) available after Project 1, which cannot fit `Mix-256G` (`322.63 GiB` / `346.38 GB`).

---

## 3. What Would Make It Viable
- **Multi-console PS5 Fleet RPC** (`patches/fleet/`, `docs/FLEET.md`) pooling VRAM across multiple PS5s so resident + MoE cache fit comfortably, **or** choosing a **much smaller sparse MoE model** (similar in footprint to `Qwen4-35B-A3B`) whose resident weights stay around `~1.8–2.5 GiB` and whose routed experts fit cleanly in `10–25 GiB`.
