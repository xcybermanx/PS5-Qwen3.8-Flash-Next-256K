# PS5 Native `PS5LM` — Hardware-First Next Model Selection & Feasibility Audit

> **Audit Mode:** Strictly read-only (`0` full model weights downloaded, `0` files modified, `PPSA99577`, `PPSA99578`, and `/data/PS5LM/models/Qwen4-35B-A3B-ngram-Q8_0.gguf` completely untouched).  
> All tensor counts, resident VRAM totals, expert byte sizes, quantization types, and `0093` MoE cache water-fill floors below are **verified directly from live GGUF headers (HTTP `Range` inspection) and the local `PS5LM@95dc512fc` + `llama.cpp@d2bceda3d` source tree**. All throughput (`tok/s`) and cache hit-rate numbers are explicitly labeled as **hardware-derived estimates**.

---

## 1. Real PS5 Hardware & `PS5LM` Runtime Budget (Verified Baseline)

Every candidate is scored against the actual PS5 Native hardware limits—not advertised file sizes:

| Constraint | Verified Value | Impact on Model Selection |
|---|---|---|
| **PS5 Direct Pool (Vulkan VRAM)** | **`12.1875 GiB` (`12,480 MiB`)** | Hard ceiling for `Resident Weights + MoE Cache + KV Cache + Compute Buffers + RADV/UI Overhead`. |
| **Non-Weight Overhead (`8K` `Q4_0` KV + Compute + RADV/UI)** | **`~0.9–1.3 GiB`** *(scales with context & architecture)* | Leaves **`~10.9–11.3 GiB`** total for `Resident Weights + MoE Cache`, or **`~9.5–10.0 GiB`** while keeping a safe `~1.5–2.0 GiB` stability margin. |
| **Token Embedding Residency (`llama.cpp@d2bceda3d`)** | Streamed **only** on `qwen4exp` & `deepseek41` | On `qwen35moe`, `gemma4`, `nemotron_h_moe`, `deepseek2`, and `glm5-next`, **`token_embd.weight` stays resident in Direct Pool VRAM** (included in every resident total below). |
| **`--moe-stream` Support (`llama-moe-cache.cpp`)** | Supports **both** unfused (`gate`/`up`/`down`) and fused (`gate_up`/`down`) 3D expert tensors | Confirmed compatible with `qwen4exp`, `qwen35moe`, `gemma4`, `nemotron_h_moe`, `deepseek2`, and `glm5-next`. |
| **`0093` Water-Fill Pass-1 Floor & `check_stream(512)`** | Pass-1 reserves `1` full layer of experts **per distinct `(expert_size_bytes)` group** | Non-uniform quantizations with many mixed layer sizes multiply the mandatory Pass-1 floor and can OOM before the first token. |
| **Vulkan `q8_1` Decode & Direct `matmul_id` Prefill** | Fast `q8_1` decode: `Q2_0, Q4_0, Q4_K, Q5_K, Q6_K, Q8_0, IQ1_S..IQ2_S, IQ3_XXS, IQ4_XS, MXFP4` | **`IQ3_S`** lacks `mul_mat_vec_id_iq3_s_q8_1_f32` (FP32 fallback). `IQ1_S..IQ3_S` hit `no_direct_mm_id` prefill restriction (`ggml-vulkan.cpp:9093-9098`). **`IQ4_XS` and `Q4_K` avoid both penalties.** |
| **Storage I/O Path (ShadowMountPlus Folder vs PPR PKG)** | Folder under `/data/homebrew/` uses **`pread` (`~1.0–1.5 GiB/s` effective random reads)**; hardware APR DMA (`4.0–4.7 GiB/s`) requires a packed PPR PKG under `/app0` | Under folder-based ShadowMountPlus deployment, **high MoE cache coverage (`>=45%`) and small per-expert byte size (`~1.5–2.0 MiB`)** are what keep generation fast. |
| **PS5 `/user` Free Storage** | **`280.74 GiB`** | Plenty for any `10–22 GiB` single-file model; tight if installing multi-shard `60+ GiB` models or PPR PKGs (`~2×` install reserve). |

---

## 2. Master Ranked Shortlist (Hardware-First)

Ranked by: **(1) Actual inference feasibility → (2) Intelligence & quality → (3) Generation speed → (4) Memory safety → (5) Cache efficiency → (6) Vulkan compatibility → (7) Reliability.**

| Rank | Candidate & Recommended Variant | Arch (`llama.cpp`) | Total Download | Resident VRAM *(actual)* | Experts Total | `0093` Groups / Pass-1 Floor | Recommended Cache & Coverage | Est. Warm Disk Reads / tok | Vulkan `q8_1` | Aux / PLE | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **#1** | **`Ornith-1.5-35B-A3B` (Abliterated, imatrix)**<br>`i1-IQ4_XS` *(or `i1-Q4_K_M` / Official MTP `Q4_K_M`)* | `qwen35moe`<br>`34.7B` / `3B` active | **`17.44 GiB`**<br>*(1 file)* | **`1,530.7 MiB`**<br>(`1.49 GiB`) | `16,320 MiB`<br>(`1.59 MiB/exp`) | **1 group**<br>**`408.0 MiB`** | **`8,192 MiB`**<br>**`50.2%`** | `~75–130 MiB`<br>*(est.)* | **100% `q8_1`**<br>No `no_direct_mm_id` | **NONE** | **GO — #1 PICK** |
| **#2** | **`Qwen3.6-35B-A3B` (Uncensored)**<br>HauhauCS `IQ4_XS` *(or SC117 Heretic `APEX-I-Compact` w/ MTP)* | `qwen35moe`<br>`34.7B` / `3B` active | **`17.44 GiB`**<br>*(or `15.85 GiB`)* | **`1,530.7 MiB`**<br>(`1.49 GiB`) | `16,320 MiB`<br>(`1.59 MiB/exp`) | **1 group**<br>**`408.0 MiB`** | **`8,192 MiB`**<br>**`50.2%`** *(or `57.6%`)* | `~75–130 MiB`<br>*(est.)* | **100% `q8_1`**<br>No `no_direct_mm_id` | **NONE** | **GO — Strong #2** |
| **#3** | **`Gemma-4-26B-A4B-it`**<br>Unsloth `UD-IQ3_S` *(zero-stream!)* or SuperGemma4 `Q4_K_M` | `gemma4`<br>`25.2B` / `4B` active | **`10.51 GiB`** *(or `15.64 GiB`)* | `1,964 MiB` *(or `1,574 MiB`)* | `8,788 MiB` *(or `14,429 MiB`)* | `2` groups<br>`635–968 MiB` | **`100% VRAM`** (`UD-IQ3_S`) or **`56.8%`** (`Q4_K_M`) | **`0 MiB`** (`UD-IQ3_S`) or `~140–230 MiB` | `Q4_K_M`: **100% `q8_1`**;<br>`UD-IQ3_S`: FP32 fallback | **NONE** | **GO — Speed Wildcard** |
| **#4** | **`Qwen3.8-Flash-Next` SC117 Abliterated**<br>**ONLY** `Q2_0` *(or `IQ2_XS`)* — `IQ3_XXS+` is `NO-GO` | `qwen4exp`<br>`176.9B` / `~6.5B` active | **`62.23 GiB`**<br>(`35.41 + 26.82`) | `3,596 MiB`<br>(`3.51 GiB`) | `36,000 MiB`<br>(`1.46 MiB/exp`) | **1 group** (`Q2_0`)<br>`750 MiB` | `6,144 MiB`<br>**`17.1%`** | **`~350–550 MiB`**<br>*(est. — heavy!)* | **100% `q8_1`** (`Q2_0`) | **NEW `26.82 GiB` PLE** | **CONDITIONAL / SLOW** |
| **#5** | **`GLM-4.7-Flash`**<br>Unsloth `IQ4_XS` *(MLA tiny KV)* | `deepseek2`<br>`29.9B` / `3B` active | **`15.15 GiB`**<br>*(1 file)* | **`1,432.5 MiB`**<br>(`1.40 GiB`) | `14,076 MiB`<br>(`4.78 MiB/exp`) | **1 group**<br>**`306.0 MiB`** | **`8,192 MiB`**<br>**`58.2%`** | `~140–250 MiB`<br>*(est.)* | **100% `q8_1`** | **NONE** | **GO — Niche MLA** |
| **#6** | **`NVIDIA-Nemotron-3.5-Lightning-30B-A3B`**<br>`ggml-org` `Q4_0` *(Mamba-2 hybrid)* | `nemotron_h_moe`<br>`31.6B` / `3B` active | **`17.60 GiB`**<br>*(1 file)* | `2,257.2 MiB`<br>(`2.20 GiB`) | `15,758 MiB`<br>(`5.35 MiB/exp`) | **1 group**<br>`685.1 MiB` | `7,680 MiB`<br>`48.7%` | `~140–240 MiB`<br>*(est.)* | **100% `q8_1`** | **NONE** | **GO — Viable** |
| **—** | **`Qwen3.8-Flash-Next` SC117 `IQ3_XXS` / `IQ3_S`** | `qwen4exp` (`176.9B`) | `70.91–78.10 GiB` | `3,953+ MiB` | `41,675+ MiB` | **10 groups**<br>**`8,875 MiB`!!** | **OOM** (`12,828 > 12,480 MiB`) | N/A | `IQ3_S` FP32 fallback | `26.82 GiB` PLE | **HARD NO-GO** |
| **—** | **`GLM-5.3-Flash` (`321B`) `UD-IQ2_XXS`** | `glm5-next` (`320.8B`) | `~96 GiB` (4 shards) | **`6,205.0 MiB`** | `88,254 MiB` | `3` groups<br>**`7,182 MiB`!!** | **OOM** (`13,387 > 12,480 MiB`) | `~2,300 MiB` | `q8_1` | NONE | **HARD NO-GO** |

---

## 3. Detailed Candidate-by-Candidate Feasibility Audit

### Rank #1 — `Ornith-1.5-35B-A3B` (`qwen35moe`) — **TOP RECOMMENDATION**

* **Repositories & Verified Revisions:**
  * **Primary (Uncensored + imatrix):** `mradermacher/Ornith-1.5-35B-A3B-abliterated-i1-GGUF` (rev `4a23f7e1daf3`)
  * **Alternative (Official w/ native MTP):** `ornith-ai/Ornith-1.5-35B-A3B-GGUF` (rev `12393612fd4f`)
* **Recommended Exact Variant:**
  * **`Ornith-1.5-35B-A3B-abliterated.i1-IQ4_XS.gguf`** — **`17.44 GiB`** (`18,728,778,656 B`, single file)
  * *(Runner-up option in same repo: `Ornith-1.5-35B-A3B-abliterated.i1-Q4_K_M.gguf` — `19.71 GiB`, `2` groups, `930 MiB` Pass-1 floor, `44.0%` cache @ `8 GiB`; or official `Ornith-1.5-35B-A3B-Q4_K_M.gguf` — `20.22 GiB` with built-in `blk.40` MTP speculative decoding instead of abliteration.)*
* **Architecture & `PS5LM` Compatibility:**
  * `qwen35moe` — `40` layers, `256` experts/layer, `top-8` active (`320` experts/token), `262,144` native context, `733` tensors.
  * Natively supported in existing `llama.cpp@d2bceda3d` (`src/models/qwen35moe.cpp`) with full `--moe-stream` support and **zero code changes required**.
* **Exact Memory & MoE Cache Math (`i1-IQ4_XS`):**
  * **Resident VRAM:** **`1,530.7 MiB` (`1.49 GiB`)** *(includes `257.7 MiB` `token_embd.weight` + `output.weight` `Q6_K` + all attention/GatedDeltaNet/router/norm weights)* — **`888 MiB` lighter than `Qwen4-35B-A3B AD-IQ4_XS` (`2,419 MiB`).**
  * **Routed Experts:** **`16,320.0 MiB` (`15.94 GiB`)** — every single one of the `120` expert tensors is uniform `IQ4_XS` (`1,632.0 KiB` / `1.59 MiB` per expert across all `40` layers).
  * **`0093` Water-Fill Pass-1 Floor:** **1 uniform group → `408.0 MiB`** (`check_stream(512)` passes with over `10 GiB` to spare and zero multi-group fragmentation).
  * **Safe MoE Cache Allocation (`-c 8192 -ctk q4_0 -ctv q4_0 -fa on`):** **`--moe-cache-mib 8192`** (`8.00 GiB`) → total Direct Pool ~`10.4–10.6 GiB` (`~1.6–1.8 GiB` free safety headroom) → **`50.2%` of the entire routed expert table cached hot in VRAM.** *(Even at `16K–32K` context, Qwen3.5 hybrid DeltaNet+Attention uses minimal KV cache because only 10 of 40 layers are full softmax attention.)*
* **Aux / PLE Requirement:** **ZERO.** No 20–27 GiB external PLE shard, no `LLAMA_SPLIT_LAST_FILE` hack, no split-file fragility.
* **Vulkan Support:** **100% native `q8_1` decode shaders** (`IQ4_XS`, `Q5_K`, `Q6_K`, `F32`) and unrestricted direct `matmul_id` prefill (no `no_direct_mm_id` penalty).
* **Intelligence (Author 5-Run Published Benchmarks):**
  * Substantially outperforms `Qwen3.6-35B-A3B`, `Gemma-4-31B`, and even `Qwen3.5-397B` on coding, agentic tool-use, and reasoning:
    * **SWE-bench Verified:** **`79.0`** *(vs `Qwen3.6-35B-A3B = 73.4`, `Qwen3.5-397B = 76.4`, `Gemma-4-31B = 52.0`)*
    * **SWE-bench Pro:** **`59.6`** *(vs `Qwen3.6-35B-A3B = 49.5`, `Qwen3.5-397B = 51.6`)*
    * **Terminal-Bench 2.1 (Terminus-2 / Claude Code):** **`67.8 / 68.5`** *(vs `Qwen3.6-35B-A3B = 52.5 / 49.2`)*
    * **GPQA Diamond:** **`89.2`** *(vs `Qwen3.6-35B-A3B = 86.0`, `Gemma-4-31B = 84.3`)*
    * **HLE (no tools / tools):** **`25.6 / 33.4`** *(vs `Qwen3.6-35B-A3B = 21.4 / 28.9`)*
    * **MCP-Atlas / Toolathlon / ClawEval:** **`70.2 / 48.7 / 72.5`** *(vs `Qwen3.6-35B-A3B = 62.8 / 41.7 / 68.7`)*
* **Estimated Disk Reads & Performance (Hardware-Derived Estimate):**
  * Active expert payload/token: `320 × 1.59 MiB = 510 MiB` gross.
  * With **`50.2%` static cache capacity** + ClassLRU Zipf locality, warm miss rate is typically `~15–25%` → **`~75–130 MiB/tok` SSD reads**.
  * **Estimated warm generation under ShadowMountPlus `pread` (`1.0–1.5 GiB/s`):** **`~8–16 tok/s`** *(cold first-turn `~5–8 tok/s`)*. If later packed in a PPR PKG with hardware APR (`4.0+ GiB/s`), **`~22–32+ tok/s`**.
* **Main Risks:**
  1. `mradermacher/Ornith-1.5-35B-A3B-abliterated-i1-GGUF` is a community abliteration (6 likes so far, newer release) — refusal removal / coherence should be sanity-checked on launch (fallback: official `ornith-ai` `Q4_K_M` is also available).
  2. Like all folder-based ShadowMountPlus deployments, it runs over `pread` (not hardware APR DMA) unless later packaged as a PPR PKG.

---

### Rank #2 — `Qwen3.6-35B-A3B` (`qwen35moe`) — **STRONG RUNNER-UP**

* **Repositories & Verified Revisions:**
  * **Option A (Battle-tested uncensored):** `HauhauCS/Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive` (rev `f12a584fecbe`, `4,212` likes, `0/465` refusals)
    * Variant: `Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive-IQ4_XS.gguf` — **`17.44 GiB`** (`1` group, `408 MiB` Pass-1 floor, `1,530.7 MiB` resident, `16,320 MiB` experts → **`50.2%` cache @ `8,192 MiB`**).
  * **Option B (Compact + Native MTP):** `SC117/Qwen3.6-35B-A3B-uncensored-heretic-Native-MTP-Preserved-APEX-GGUF` (rev `313e55f61a04`)
    * Variant: `APEX-I-Compact` — **`15.85 GiB`** (`2` groups, `762 MiB` Pass-1 floor, `1,542.2 MiB` resident, `14,220 MiB` experts → **`57.6%` cache @ `8,192 MiB`** + native `blk.40` MTP).
* **Hardware, Vulkan & Speed Profile:** Identical `qwen35moe` memory footprint, `0 B` PLE, 100% `q8_1` Vulkan shaders, and same **`~8–16 tok/s`** estimated warm `pread` speed (`~10–18 tok/s` on `APEX-I-Compact`).
* **Why Ranked #2 instead of #1:** Same hardware efficiency as `Ornith-1.5-35B-A3B`, but `Ornith-1.5-35B-A3B` beats it meaningfully across SWE-bench (`79.0` vs `73.4`), Terminal-Bench (`68.5` vs `49.2`), and GPQA (`89.2` vs `86.0`). Choose `Qwen3.6` #2 only if prioritizing `HauhauCS`'s battle-tested `0/465` aggressive uncensoring or optional vision (`mmproj` `0.84 GiB`).
* **Main Risks:** Slightly lower coding/agentic ceiling than `Ornith-1.5-35B-A3B`; `Q4_K_P` (`21.82 GiB`, `4` groups, `2,124 MiB` floor) has lower cache coverage (`39.6%`) and should be avoided in favor of `IQ4_XS` or `APEX-I-Compact`.

---

### Rank #3 — `Gemma-4-26B-A4B-it` (`gemma4`) — **SPEED / ZERO-STREAMING WILDCARD**

* **Repositories & Verified Revisions:**
  * **Zero-Streaming Option:** `unsloth/gemma-4-26B-A4B-it-GGUF` (rev `c099eb48e663`) → `gemma-4-26B-A4B-it-UD-IQ3_S.gguf` (**`10.51 GiB`**)
  * **Higher-Quality Uncensored Option:** `Jiunsong/supergemma4-26b-uncensored-gguf-v2` (rev `3ea8c452a2b1`) → `Q4_K_M` (**`15.64 GiB`**)
* **Architecture & Exact Memory Math:**
  * `gemma4` (`30` layers, `128` experts, `top-8` → `240` experts/tok, `262K` ctx, **ZERO PLE** on the 26B-A4B variant; supported in `llama.cpp@d2bceda3d`).
  * **`UD-IQ3_S` (`10.51 GiB`):** `1,964 MiB` resident + `8,788 MiB` experts = **`10,752 MiB` (`10.50 GiB`) TOTAL.** With `-c 4096–8192 -ctk q4_0 -ctv q4_0`, **100% of the model fits in PS5 Direct Pool VRAM with ZERO SSD streaming.**
  * **`SuperGemma4 Q4_K_M` (`15.64 GiB`):** `1,573.6 MiB` resident + `14,429 MiB` experts (`2` groups, `968 MiB` Pass-1 floor, **100% `q8_1` shaders**). At `--moe-cache-mib 8192`: **`56.8%` cache coverage**, though each expert is `3.85 MiB` (`2.4×` larger per miss than `qwen35moe`).
* **Estimated Performance (Hardware-Derived Estimate):**
  * `UD-IQ3_S` (100% VRAM-resident): **`0 MiB/tok` disk reads → estimated `~35–55+ tok/s`** pure GPU bandwidth (caveat: `IQ3_S` uses FP32 decode fallback and `no_direct_mm_id`, which trims some of that GPU speed).
  * `SuperGemma4 Q4_K_M` (streaming): `~140–230 MiB/tok` warm reads → estimated **`~6–10 tok/s`** on `pread`.
* **Why Ranked #3:** Fastest possible pure-VRAM option (`UD-IQ3_S`), zero PLE, very safe memory profile—but `Gemma-4-26B-A4B` has a noticeably lower coding, agentic, and reasoning ceiling than `Ornith-1.5-35B-A3B` and `Qwen3.6-35B-A3B`.

---

### Rank #4 — `Qwen3.8-Flash-Next` SC117 Abliterated (`qwen4exp`, `176.94B`) — **CONDITIONAL / SLOW**

* **Repository & Verified Revision:** `SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF` (rev `90a3350cd800`) *(uses byte-level tensor transplant from `orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF` onto `ISTA-DASLab` GSQ-RCO)*.
* **Critical Split-Verdict by Quantization (Verified from GGUF Headers):**
  * **`IQ3_XXS` (`44.09 + 26.82 = 70.91 GiB`) & `IQ3_S` (`51.28 + 26.82 = 78.10 GiB`): HARD `NO-GO`.**
    * `IQ3_XXS` has **`10` heterogeneous MoE layer groups** → `0093` Pass-1 floor = **`8,875 MiB`**.
    * `3,953 MiB` resident + `8,875 MiB` Pass-1 floor = **`12,828 MiB > 12,480 MiB` Direct Pool** → fails `check_stream()` / OOMs immediately.
  * **`Q2_0` (`35.41 + 26.82 = 62.23 GiB`) & `IQ2_XS` (`36.94 + 26.82 = 63.76 GiB`): TECHNICALLY LOADABLE (CONDITIONAL):**
    * **`Q2_0`** is the only clean PS5 variant: `3,596 MiB` resident (excl. streamed `token_embd`), `36,000 MiB` experts, **1 uniform MoE group → Pass-1 floor = `750 MiB`**, **100% `q8_1` Vulkan shaders** (no `no_direct_mm_id`).
    * **`IQ2_XS`**: `3,682 MiB` resident, `35,013 MiB` experts, `3` groups → Pass-1 floor = `2,025 MiB` (hits `no_direct_mm_id` on prefill).
    * With `--moe-cache-mib 6144` (`~1.5–1.8 GiB` headroom at `8K Q4_0 KV`), both pass `check_stream(512)` and load cleanly on `qwen4exp`.
* **Aux / PLE Requirement (BLOCKING COST):**
  * Requires downloading a **brand-new `26.82 GiB` `IQ4_NL` PLE shard** (`per_layer_token_embd.weight` shape `[160, 320001536]`).
  * **100% INCOMPATIBLE** with existing Qwen4-35B PLE (`[128, 160003584]`). Total download = **`62.23 GiB`** (`Q2_0`).
* **Why Ranked #4 (The SSD I/O Wall):**
  * Cache coverage is only **`17.1%`** (`6,144 / 36,000 MiB`) across **`480` active experts per token** (`48` layers × `top-10`, `1.46 MiB/exp` = `703 MiB` gross/token).
  * Even with ClassLRU Zipf locality, warm miss rates stay `~50–78%` → **`~350–550 MiB` of random SSD reads per generated token.**
  * **Estimated Generation Speed (Hardware-Derived Estimate):**
    * Under ShadowMountPlus folder `pread` (`1.0–1.5 GiB/s`): **`~2–4 tok/s`** (sluggish for interactive/coding workflows).
    * Even if packed into a **`36 GiB` PPR PKG** (which requires `~75 GiB` temporary install space) for hardware APR DMA (`4.0–4.7 GiB/s`): **`~7–11 tok/s`**.
  * At `Q2_0` (~2.5 bpw), you trade away quantization fidelity on a 177B model vs an imatrix `4-bit` (`i1-IQ4_XS`) `35B` model that runs `3–5×` faster with zero PLE overhead.
* **Main Risks:** Heavy `62.23 GiB` download, very slow `pread` speed (`~2–4 tok/s`), `2-bit` quantization degradation on `Q2_0`, high resident VRAM (`3.51 GiB`) squeezing context headroom.

---

### Rank #5 — `GLM-4.7-Flash` (`deepseek2`, MLA) — **VIABLE (LONG-CONTEXT NICHE)**

* **Repository & Revision:** `unsloth/GLM-4.7-Flash-GGUF` (rev `0d32489ecb9d`) → `GLM-4.7-Flash-IQ4_XS.gguf` (**`15.15 GiB`**).
* **Exact Memory & Cache Math:** `1,432.5 MiB` resident (`1.40 GiB`), `14,076 MiB` experts (`46` MoE layers, `64` experts, `top-4` → only `184` experts/tok), **1 uniform group (`306.0 MiB` Pass-1 floor)**, **100% `q8_1` Vulkan shaders**, **ZERO PLE**.
* **Strength:** Multi-Head Latent Attention (MLA) keeps KV cache tiny for very long context, and `--moe-cache-mib 8192` covers **`58.2%`** of all experts.
* **Why Ranked #5:** Each expert is **`4.78 MiB`** (`3×` larger per miss than `qwen35moe`), yielding `~140–250 MiB/tok` warm reads (**estimated `~5–9 tok/s`** on `pread`), and its general/coding quality lags `Ornith-1.5-35B-A3B` and `Qwen3.6-35B-A3B`.

---

### Rank #6 — `NVIDIA-Nemotron-3.5-Lightning-30B-A3B` (`nemotron_h_moe`) — **VIABLE**

* **Repository & Revision:** `ggml-org/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF` (rev `75d8aba6a80e`) → `Q4_0` (**`17.60 GiB`**).
* **Exact Memory & Cache Math:** `2,257.2 MiB` resident (`2.20 GiB`), `15,758 MiB` experts (`23` MoE layers, `128` exp, `top-6` → `138` exp/tok), **1 uniform group (`685.1 MiB` Pass-1 floor)**, **100% `q8_1` Vulkan shaders**, **ZERO PLE**.
* **Why Ranked #6:** Higher resident VRAM (`2.20 GiB`), largest per-expert miss cost (`5.35 MiB/exp` → `~140–240 MiB/tok`, **estimated `~5–9 tok/s`** on `pread`), lower `48.7%` cache coverage (`7,680 MiB`), and censored official weights with weaker coding/tool benchmarks than `Ornith-1.5-35B-A3B`.

---

## 4. Explicit `NO-GO` Disqualifications

1. **`Qwen3.8-Flash-Next` SC117 `IQ3_XXS` & `IQ3_S` (`NO-GO`):** `IQ3_XXS` has `10` MoE layer groups whose `0093` Pass-1 floor (`8,875 MiB`) + resident weights (`3,953 MiB`) = **`12,828 MiB > 12,480 MiB` Direct Pool**. Guaranteed crash/OOM on PS5.
2. **`GLM-5.3-Flash` (`320.76B`, `glm5-next`) (`HARD NO-GO`):** Verified on `huihui-ai/Huihui-GLM-5.3-Flash-abliterated-GGUF` (rev `c43a994637c1`) `UD-IQ2_XXS` (`~96 GiB`): `6,205 MiB` resident + `7,182 MiB` Pass-1 floor (`3` groups) = **`13,387 MiB > 12,480 MiB` Direct Pool** (`~2.3 GiB/tok` SSD reads even if it could fit). Additionally, `orcarouter/GLM-5.3-Flash-Uncensored-GGUF` writes `"glm5next"` (missing hyphen) which does not match `llama-arch.cpp`'s `"glm5-next"`.
3. **`DeepSeek V4.1 Flash-1017` (`763B`) (`HARD NO-GO`):** Already documented in `<USER_HOME>\Desktop\DeepSeek-V4.1-Flash-PS5-NO-GO-Report.md`.

---

## 5. Final Recommendation — Candidate Selected for Download & Test

### **Recommended Winner: `Ornith-1.5-35B-A3B` (`i1-IQ4_XS`)**

* **Repository:** `https://huggingface.co/mradermacher/Ornith-1.5-35B-A3B-abliterated-i1-GGUF` (rev `4a23f7e1daf3`)
* **Exact File:** `Ornith-1.5-35B-A3B-abliterated.i1-IQ4_XS.gguf` (**`17.44 GiB`**, single file, **zero PLE**)
* **Why it wins on PS5:**
  1. **Strongest practical intelligence per byte on PS5:** Beats `Qwen3.6-35B-A3B`, `Gemma-4-31B`, and `Qwen3.5-397B` on SWE-bench (`79.0`), Terminal-Bench (`68.5`), and GPQA (`89.2`)—at crisp imatrix `4-bit` (`i1-IQ4_XS`) instead of degraded `2-bit`.
  2. **Best-in-class `PS5LM` hardware fit:** Only `1.49 GiB` resident VRAM, **1 single uniform MoE group (`408 MiB` Pass-1 floor)**, **100% `q8_1` Vulkan shaders**, **zero external PLE shard**, and **`50.2%` MoE cache coverage (`--moe-cache-mib 8192`)** with `~1.7 GiB` Direct Pool safety margin.
  3. **Ideal for ShadowMountPlus folder deployment:** Single `17.44 GiB` file fits easily in `280.74 GiB` free storage and keeps `pread` disk reads low (`~75–130 MiB/tok` est. → **`~8–16 tok/s`** warm est., dramatically faster than `Qwen3.8-Flash-Next Q2_0`'s `~2–4 tok/s`).
  4. **Zero `PS5LM` code patches required:** Runs out of the box on existing `PS5LM@95dc512fc` + `llama.cpp@d2bceda3d` as an independent `/data/homebrew/PPSA99579/` app (e.g., port `8083`).

*(Optional quick alternatives before downloading:*
* ***Official w/ Native MTP (censored):*** `ornith-ai/Ornith-1.5-35B-A3B-GGUF` → `Ornith-1.5-35B-A3B-Q4_K_M.gguf` (`20.22 GiB`, `44.0%` cache + `blk.40` MTP).
* ***Battle-tested Aggressive Uncensored (`0/465` refusals):*** `HauhauCS/Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive` → `IQ4_XS` (`17.44 GiB`).
* ***Maximum Speed (100% VRAM, Zero SSD Streaming):*** `unsloth/gemma-4-26B-A4B-it-GGUF` → `UD-IQ3_S` (`10.51 GiB`).*)*
