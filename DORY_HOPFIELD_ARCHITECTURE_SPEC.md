# Dory1.0-4B + Dual-Channel Modern Hopfield Memory: Target Architecture & Preflight-Gated Implementation Specification (v2.2)

**Target Audience:** ML Engineers / Autonomous Coding Agents  
**Goal:** Build a compact, high-speed, code-and-knowledge-augmented Looped LLM combining **NVIDIA `Dory1.0-4B`** (elastic latent reasoning + LoRA fine-tuning on code) with an external **Two-Stage Hybrid Modern Hopfield Memory** delivering **both exact lexical snippets and compressed Hopfield latent vectors**, targeting **at most 160 of the available 200 Google Colab Compute Units (CCU), with 40 CCU held in reserve** (subject to live-rate and throughput checks), and deployable on **6 GB VRAM / 16 GB RAM Windows 11 laptops**.

> **Audit Provenance (v2):** The llama.cpp code audit snapshot was PR `#30306` revision `ea9494b8`; the runtime plan below is pinned separately to PR revision `e5fa3cd9ce450f30e70b18b4a2add2d348145ca0` (2026-12-08). Re-run Gate 2 before changing the runtime pin. Other audit sources: `NVIDIA-NeMo/Automodel` (`dory/model.py`, `dory/config.py`, `_peft/lora.py`, `optim/hypersphere.py`), `NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16` & `-Q5_K_M.gguf` tensor headers, `arXiv:2611.03998`, and PyTorch runtime checks.

---

## 0. Executive Summary & Core Architecture

Rather than compressing encyclopedic knowledge or large repositories into 4B weights—or altering `Dory1.0-4B`'s fragile internal recurrent-fnGPT loop—this design decouples **parametric reasoning** from **non-parametric associative memory**:

1. **Backbone (Parametric Looped Reasoning):** `NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16` (`3,975,229,440` params / `7.95 GB` BF16), a pretrained **Normalized-GPT (fnGPT) Looped LLM** with **elastic depth** (`num_loops = 1, 2, 4`) and **`last_loop` KV caching** (constant $1\times$ KV footprint in inference).
2. **External Knowledge Store (CPU + 16 GB RAM + NVMe SSD, 0 MB VRAM):** A **Two-Stage Hybrid Modern Hopfield Engine**:
   - **Stage 1 (RAM-Bounded, Zero `mlock`):** Mean-centered ITQ/BBQ **1-bit Binary** index + IVF coarse centroids + **Tantivy (`mmap`) Code-Aware BM25** (`camelCase`/`snake_case` split + multilingual handling), fused via RRF.
   - **Stage 2 (NVMe Async `FILE_FLAG_NO_BUFFERING` + CPU FP32):** Batched asynchronous I/O (`QD=32–64`) reads compact `SQ8` vector/text records for the top-$M$ ($M=150$) candidates through sector-aligned I/O windows (not 4 KB padding per record), deduplicates near-clones, and runs **Query-Anchored Continuous Modern Hopfield** updates.
3. **Dual-Channel Memory Injection (`Hopfield -> Dory`):**
   - **Channel A (Exact Lexical Text):** Top $K_{\text{text}} = 1\text{–}3$ short chunks (capped at $\le 350\text{–}450$ tokens); pin the Top-1 BM25 identifier hit when IDF coverage is at least `0.55`, preserving verbatim API names, symbols, and numbers.
   - **Channel B (Latent Hopfield Vectors):** Top $N_{\text{cand}} = 30$ (or `16–30`) Hopfield-ranked vectors compressed by a lean **1-Block Hopfield Perceiver Resampler** (`~6.04M` params at `d_res=512`) into **$N_{\text{mem}} = 16$ (configurable `16–30`) unit-hypersphere latent tokens** (`[16, 2560]`, or `18` total KV tokens with boundary embeddings), delivering broad associative context.
4. **Two-Phase Co-Adaptation + RLVR Protection (`NeMo AutoModel`):**
   - **Phase 1 (Warmup):** `Dory` 100% frozen; train the Resampler with **Self-Distillation (Self-KD KL loss)** against uncompressed text teacher logits + `5–10%` empty rows.
   - **Phase 2 (Joint SFT + RLVR Replay):** Attach **axis-normalized LoRA (`r=16`, ~32.4M params)** to `Dory` and co-train `Resampler + LoRA` on curated code + retrieval triplets using asymmetric channel dropout (`25%` vec-only + Self-KD, `35%` dual-channel, `15%` null/distractor, **`25%` pure text RLVR/coding replay**).
5. **Laptop Deployment (`<= 4.7 GB` VRAM / `<= 3.0 GB` Retriever RAM):**
   - Merge LoRA with exact `DoryForCausalLM.weight_specs()` axis normalization, generate `imatrix` on representative code+text, and quantize to **`Q5_K_M` (`~3.42 GiB`, keeping `token_embd`, `output.weight`, and 1D scales in `BF16`!)**—or `Q4_K_M` (`~3.05 GiB` with BF16 emb/out) only if Gate 6 passes without loop collapse.
   - Gate serving on **`ggml-org/llama.cpp#30306`**, using candidate revision **`e5fa3cd9ce450f30e70b18b4a2add2d348145ca0`** (PR head as of 2026-12-08; validate with Gate 2 before treating it as the runtime pin), `dory.recurrent_kv_cache_mode=last_loop`, `Q8_0` KV cache, `n_ubatch >= 1024`, and `llama_batch_ext` (or 3 sequential `llama_decode` calls) + **Tail-Eviction Multi-Turn KV Protocol**.

---

## 1. Verified Backbone Specifications (`Dory1.0-4B`)

Every implementing agent must conform to the verified tensor layout of `NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16`:

| Property | Exact Verified Value | Engineering Impact |
| :--- | :--- | :--- |
| **Model Class** | `DoryForCausalLM` (`DoryConfig`) | Implemented in `NVIDIA-NeMo/Automodel` (`nemo_automodel/components/models/dory/model.py`). No `trust_remote_code` fallback needed inside NeMo. |
| **Parameter Count** | **`3,975,229,440` (~3.975B)** | BF16 checkpoint = **`7.95 GB` (`7.40 GiB`)**. Note: NeMo's example Dory YAML defaults to `dtype: float32` (`14.81 GiB`), which **OOMs 24 GB L4**—must override to `dtype: bfloat16`. |
| **Block Structure** | **72 physical single-mixer blocks**: `16` Input (`8 attn + 8 mlp`) + `40` Shared Recurrent (`20 attn + 20 mlp`) + `16` Output (`8 attn + 8 mlp`) | Total `36` `DoryAttention` + `36` `DoryMLP` blocks. At `num_loops = 1 / 2 / 4`: `72 / 112 / 192` block evaluations per token. |
| **Hidden & MLP Width** | `hidden_size = 2560`, `intermediate_size = 7168` | All injected latent tokens **must** have shape `[N_mem, 2560]` and strict L2 unit norm ($\|\mathbf{z}\|_2 = 1$). |
| **Attention Layout** | Interleaved `3:1` **SWA (`window=1024`) : Full Attention** (`27` SWA + `9` Full) | **SWA Blind Spot:** 75% of attention layers cannot see tokens >1,024 positions behind cursor! Place retrieval blocks inside the final `< 700` tokens before generation. |
| **Attention Heads** | `num_attention_heads = 16`, `num_key_value_heads = 4`, `head_dim = 256` (`q_dim = 4096`, `kv_dim = 1024`) | **Crucial:** `DoryAttention` includes **`g_proj` `[4096, 2560]`** (sigmoid attention output gate) alongside `q_proj`, `k_proj`, `v_proj`, `o_proj`. |
| **Vocabulary** | `vocab_size = 131,072`, untied embeddings (`335.54M` each) | **Never** resize the vocab table. Use trainable embedding parameters inside the projector for `<|mem_start|>`/`<|mem_end|>` boundaries. |
| **KV Cache Modes** | `per_loop` (training & NeMo only) vs `last_loop` (`llama.cpp#30306` / `vLLM#60149`) | `NeMo AutoModel`'s `@strict DoryConfig` rejects `"last_loop"`. Training is always `per_loop`; `last_loop` is tested via `llama.cpp#30306`. |
| **Context Shifting** | Disabled (`get_can_shift() == false` in `dory.cpp`) | `llama.cpp` cannot auto-shift KV when full; multi-turn runtime must explicitly manage KV via `seq_rm` / reset. |

### 1.1 Exact `fnGPT` Hypersphere Math & Normalization Axes (CRITICAL)

`Dory1.0-4B` uses NVIDIA's **fnGPT** with gated attention (`model.py:705-706, 981`):

1. **Input Embeddings & `inputs_embeds` Path:**
   `DoryBackbone.forward` passes `inputs_embeds` directly into block 0's `DoryAttention` without pre-normalizing at entry (`slerp_with_alpha` normalizes only during residual merge). Therefore, **`mem_emb` passed via `inputs_embeds` or `batch.embd` MUST be unit-normalized (`||z||_2 = 1`) and explicitly cast to `pre_emb.dtype` (`bfloat16`)**—otherwise an FP32 projector forces `torch.cat` to silently promote the entire `inputs_embeds` tensor to FP32, halving/quartering Tensor Core speed and doubling VRAM!
2. **Block Residual Updates (`slerp_with_alpha`):**
   $$\mathbf{h}_{\text{out}} = \operatorname{Norm}\big(\mathbf{h} + |\boldsymbol{\alpha} \cdot \tfrac{0.05}{0.0177}| \odot (\mathbf{h}_{\text{sub}} - \mathbf{h})\big)$$
   Inside `DoryAttention`, $Q, K$ are scaled by $(s_{qk} \cdot \tfrac{16}{0.0177})^2$, $g_{\text{proj}}$ is scaled by $(s_{\text{gate}} \cdot \tfrac{\sqrt{\sqrt{2560}}}{0.0177})^2$ inside `sigmoid`, and attention output is L2-normalized (`gated_l2norm`) before `o_proj`. Inside `DoryMLP`, SwiGLU activation is L2-normalized (`justnorm`) before `down_proj`. Final logits multiply by `logit_scale / 0.0177`.
3. **MANDATORY WEIGHT NORMALIZATION AXES FOR LORA & MERGING:**
   `NeMo AutoModel`'s `LinearLoRA` computes `W_0 x + scale * B A x` **without** normalizing `W_eff`, and `export_merged_peft_checkpoint` copies `W_0 + scale * B A` with zero renormalization. **Warning: normalizing all merged weights along `dim=-1` destroys `o_proj` and `down_proj`!**
   Verified axes from `DoryForCausalLM.weight_specs()`:
   - **`axis = 1` (`dim = -1`, row-norm):** `q_proj`, `k_proj`, `v_proj`, `g_proj`, `gate_proj`, `up_proj`, `embeddings`, `lm_head`
   - **`axis = 0` (`dim = 0`, column-norm):** **`o_proj` (`[2560, 4096]`)** and **`down_proj` (`[2560, 7168]`)**
   **Required Fix:** Wrap `LinearLoRA` with forward-time axis-aware weight normalization (`F.linear(x, normalize_axis(W_0 + scale * (B @ A), axis))`)—or normalize merged weights strictly via `DoryForCausalLM.weight_specs()` (`normalize_hypersphere_weight_`) and verify Gate 5 merge parity!

---

## 2. End-to-End Architecture & Multilingual / 16 GB RAM Plan

### 2.1 Fixing the Two Major Product Gaps: Ukrainian Queries & 16 GB Windows 11 RAM

All latency and working-set figures in this section are planning estimates until measured on the target laptop. Record CPU/GPU/NVMe details, p50/p95 query latency, and peak retriever working set before claiming the stated targets.

1. **Multilingual (Ukrainian + English) + Code Embedder Selection:**
   - English-only `bge-small-en-v1.5` and `nomic-embed-text-v1.5` fail on Ukrainian queries against English Wikipedia/code (Cyrillic fragments + zero BM25 lexical overlap).
   - **Recommended Config A (Single Multilingual+Code Embedder):** **`Qwen3-Embedding-0.6B` (ONNX INT8, Matryoshka truncated to `d_enc = 384`)**: supports 100+ languages including Ukrainian, strong code retrieval, 32K context, keeps index vector width at `384d` (`~0.9–1.2 GB` RAM, `~12–25 ms` CPU per query). *(Verify lighter `EmbeddingGemma-300M` INT8 `~0.5–0.8 GB` RAM / `~8–15 ms` during Phase 0 if RAM is tight.)*
   - **Recommended Config B (Zero-RAM-Penalty Cross-Lingual Query Normalization):** Keep a lightweight ~137M code embedder (`CodeRankEmbed`) **AND** whenever Cyrillic characters are detected in the user query, run a fast `1`-loop query normalization/translation pass (`Dory` itself at `num_loops=1` or tiny 150M CPU NLLB/Marian model) converting Ukrainian prose into English search terms **while preserving verbatim ASCII identifiers/backticks** for Code-BM25!
2. **Realistic Windows 11 16 GB RAM Budget (Capping Working Set, Dropping `mlock`):**
   - Windows 11 + IDE + browser + `llama.cpp` CUDA staging buffers consume **`8–12 GB`**, leaving **`~3–6 GB`** safely available for the retriever without swapping.
   - **NEVER call `mlock` / `VirtualLock` on Windows:** Fails without `SeLockMemoryPrivilege` (unavailable out-of-the-box on Windows 11 Home) and causes severe OS pagefile thrashing on 16 GB.
    - **Sized for 16 GB Laptops:** Default the active laptop knowledge pack to **`N = 10M–15M` high-signal chunks** (e.g., curated Wikipedia summaries + core language/framework docs + local repos). Keep a `35M` pack as an NVMe archive unless measured residency proves it fits the retriever's `<= 3.0 GB` RAM cap:
     - **At `N = 12M` chunks (`d = 384`):**
        - Stage 1A (Mean-Centered ITQ 1-bit Binary + IVF `nlist = 8192` + `uint32` doc IDs + `uint64` record-offset map): `12M * 48 B = 576 MB` + `12 MB` centroids + `48 MB` IDs + `96 MB` offsets = **`~732 MB` RAM** (`~0.6–1.2 ms` search target; benchmark on the target CPU).
       - Stage 1B (Tantivy `mmap` Code-BM25): `~1.2–1.8 GB` on disk; hot working set **`~0.4–0.9 GB` RAM**.
        - Stage 2 (`chunks.pack` compact `SQ8` + `zstd` records): `12M * (392 B + ~450 B) = ~10.1 GB` SSD, plus about `96 MB` for the docID-to-offset map. Records stay compact; only reads are sector-aligned.
      - **At `N = 35M` chunks (`d = 384`):** Binary + IVF (`nlist = 16384`, `25 MB` centroids + `140 MB` IDs + `280 MB` offsets) = **`~2.13 GB` RAM**, Tantivy `mmap` (`~4.5–6.5 GB` disk, **`~1.0–1.5 GB`** hot working set), and the recommended Qwen embedder adds **`~0.9–1.2 GB` RAM**. That is already **`~4.03–4.83 GB`** for the retriever, before other overhead, so this configuration **does not meet** the `<= 3.0 GB` cap as written. Treat `35M` as archive-only until residency is reduced and measured. `chunks.pack` SQ8 + text is **`~31–45 GB` SSD**; with offsets, BM25, and ITQ metadata, total storage is roughly **`~38–54 GB` SSD**.
   - **Standby Cache Prevention:** On Windows, read `chunks.pack` via `FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING` using **4 KB-aligned offsets and buffers** so Stage 2 reads do not flood the Windows Standby List. Realistic NVMe random latency for 150 `QD=32` reads is **`1.5–6 ms`** (acceptable because retrieval runs once per turn/pause, NOT per token).

---

## 3. Mathematical & Retrieval Specification (Preflight Validation Required)

### 3.1 Stage 1: Mean-Centered ITQ Binary + Code-Aware BM25 + RRF

1. **Mean-Centered ITQ Binarization:**
   Fit corpus mean $\boldsymbol{\mu} \in \mathbb{R}^d$ and orthogonal rotation $\mathbf{R} \in \mathbb{R}^{d \times d}$ ($\mathbf{R}^\top\mathbf{R} = \mathbf{I}$) on 500k corpus vectors to prevent anisotropic narrow-cone bias:
   $$\mathbf{b}_i = \mathbb{I}\!\left(\mathbf{R}(\tilde{\mathbf{k}}_i - \boldsymbol{\mu}) \ge \mathbf{0}\right) \in \{0, 1\}^d$$
   Use IVF coarse partitioning (`nlist = 8192` for 12M, `16384` for 35M; `nprobe = 32–64`) + SIMD `popcount` so scan latency stays **`1–2.5 ms`** (brute-force scanning 1.68 GB takes `34–42 ms`!).
2. **Code-Aware BM25 (`Tantivy` Custom Tokenizer):**
   Split identifiers on `camelCase`, `PascalCase`, `snake_case`, `::`, `.`, `/`, and digit transitions while keeping the lowercased full identifier token (e.g. `getUserID_v2` $\to$ `["get", "user", "id", "v", "2", "getuserid_v2"]`).
3. **Strict RRF Fusion (Missing Terms = `0.0`):**
   Let $S_D$ be Top-256 dense IDs and $S_B$ be Top-128 BM25 IDs. Use 1-based ranks and default `w_D = w_B = 1.0` unless train-side validation selects other weights. For each $i \in S_D \cup S_B$:
   $$\text{RRF}(i) = \mathbf{1}_{i \in S_D}\frac{w_D}{60 + \text{rank}_D(i)} + \mathbf{1}_{i \in S_B}\frac{w_B}{60 + \text{rank}_B(i)}$$
   Select top $M = 150$ unique candidates.

### 3.2 Stage 2: Query-Anchored, Deduplicated Continuous Modern Hopfield

Fetch `SQ8` vectors and compressed text for the $M$ candidates (valid mask `valid_mask[i]` handles $M < 150$). Dequantize (`k_i = scale_i * k_q_i + offset_i`) and compute $\tilde{\mathbf{k}}_i = \operatorname{Norm}_{\text{fp32}}(\mathbf{k}_i)$, $\tilde{\mathbf{q}} = \operatorname{Norm}_{\text{fp32}}(\mathbf{q}_{\text{enc}})$.

**Failure modes addressed by the proposed update:**
1. **Deduplicate near-identical boilerplate (`cos > 0.92`)** before Hopfield iterations—otherwise 25 duplicate low-relevance chunks (`cos=0.50`) collectively steal `>75%` softmax mass and eject a single unique `cos=0.72` answer to rank 25 (`p -> 0`).
2. **Anchor every step to $\tilde{\mathbf{q}}$ (`alpha = 0.35`)**—unanchored `l2_norm(probs @ keys)` amplifies pure noise (`max_cos = 0.10`) into a fake `p = 1.0` attractor within 3 iterations!
3. **Recompute `probs` AFTER the final `xi` update** (and mask padded/zero rows with `-inf`).

$$\boldsymbol{\xi}^{(0)} = \tilde{\mathbf{q}}$$
For $t = 0, \dots, T_{\text{hop}}-1$ with annealed $\boldsymbol{\beta} = [8.0, 16.0, 32.0]$ (calibrated for cosine similarities in $[-1, 1]$, **never** $1/\sqrt{d}$!):
$$\mathbf{p}^{(t)} = \operatorname{softmax}\!\left(\beta_t \tilde{\mathbf{K}} \boldsymbol{\xi}^{(t)} + \mathbf{m}_{\text{valid}}\right), \qquad \mathbf{m}_{\text{valid}}[i] = \begin{cases}0 & \text{valid}\\ -\infty & \text{pad}\end{cases}$$
$$\mathbf{m}^{(t)} = \tilde{\mathbf{K}}^\top \mathbf{p}^{(t)}, \qquad \boldsymbol{\xi}^{(t+1)} = \begin{cases}\tilde{\mathbf{q}} & \text{if } \|\mathbf{m}^{(t)}\|_2 < 10^{-6}\\ \operatorname{Norm}\!\left((1-\alpha_{\text{hop}})\mathbf{m}^{(t)} + \alpha_{\text{hop}}\tilde{\mathbf{q}}\right) & \text{otherwise}\end{cases}$$
**Final Hopfield Scores (after loop):**
$$\mathbf{p}_{\text{hop}} = \operatorname{softmax}\!\left(\beta_{\text{final}} \, \tilde{\mathbf{K}} \boldsymbol{\xi}^{(T_{\text{hop}})} + \mathbf{m}_{\text{valid}}\right)$$
**Log-Space RRF Fusion & Exact Lexical Preservation:**
$$\mathbf{p}_{\text{final}} = \operatorname{softmax}\!\left(\log(\mathbf{p}_{\text{hop}} + 10^{-8}) + \lambda_{\text{rrf}} \operatorname{zscore}(\text{RRF}) + \mathbf{m}_{\text{valid}}\right) \quad (\lambda_{\text{rrf}} \approx 0.35)$$
- **Channel A (Exact Text, $K_{\text{text}} = 1\text{–}3$, $\le 350\text{–}450$ tokens):** If the Top-1 BM25 chunk has length-normalized IDF coverage $\frac{\sum_{w \in q \cap d} \text{IDF}(w)}{\sum_{w \in q} \text{IDF}(w)} \ge 0.55$, **pin it as slot 0 of Channel A**, filling remaining budget with top $\mathbf{p}_{\text{final}}$ chunks.
- **Channel B (Latent Candidate Matrix):** Slice top $N_{\text{cand}} = 30$ (or `16–30`) deduplicated candidates by $\mathbf{p}_{\text{final}}$ and **renormalize their probabilities to sum to 1**:
  $$\mathbf{p}_{30} = \frac{\mathbf{p}_{\text{final}}[I_{30}]}{\sum_{j=1}^{30} \mathbf{p}_{\text{final}}[I_{30}[j]] + 10^{-8}}$$

### 3.3 Stage 3: Lean `1`-Block Hopfield Perceiver Resampler (`~6.04M` Params)

Audit Finding (`xRAG` comparison): A `21.51M`-param 2-layer Resampler (`CrossAttn + SelfAttn + SwiGLU`) under-converges in `15M` Phase-1 tokens (`~150–450` steps) and suffered a **0.99 cosine slot-collapse bug** caused by `q_bias = 0.0` dominating `log(p) <= -3.4`, L2-vs-RMS scale mismatch (`L2=1.0` gives `RMS=1/sqrt(d_res)`, causing `RMSNorm`-scaled outputs to swamp slots by `22.6x`), and `0 * -inf = NaN` gradient bugs on masked candidates.

**Corrected Lean Design (`n_layers = 1`, `d_res = 512` $\implies$ `6,035,976` (`~6.04M`) params / `~12.1 MB` BF16; or `d_res = 768` $\implies$ `~12.1M` params):**
1. **Remove query token from softmax competition & fix `0 * -inf` NaN:** Instead of putting `q_proj` at index 0 with `bias = 0.0`, condition `slot_queries` via bounded query projection (`slots = slot_queries + 0.25 * rms_match(l2_norm(query_cond(qv)))`), **zero-center** valid candidate log-biases (`cand_bias_centered`), multiply by **per-head** learnable `hopfield_bias_scale` (`[n_heads]`), and apply `-inf` padding mask **after** scaling (preventing `0 * -inf = NaN` gradients!).
2. **Prevent Slot Collapse (`L2` vs `RMS` Scale Match):**
   - Initialize `slot_queries` with `nn.init.orthogonal_` at **Transformer `RMS = 1.0` scale** (`L2 norm = sqrt(d_res)`), NOT `L2 = 1.0` (`RMS = 0.044`), and keep `c_proj` at `RMS = 1.0` (`* math.sqrt(d_res)` after unit norm) so Block 0 residual updates do not swamp orthogonal slot identities!
   - Add an auxiliary **hyperspherical slot diversity loss** during training (on `~is_empty_mask` rows):
     $$\mathcal{L}_{\text{div}} = \frac{\lambda_{\text{div}}}{N_{\text{mem}}(N_{\text{mem}}-1)} \left\| \mathbf{Z}_{\text{dory}}\mathbf{Z}_{\text{dory}}^\top - \mathbf{I}_{N_{\text{mem}}} \right\|_F^2 \quad (\lambda_{\text{div}} \approx 0.05\text{–}0.10)$$
3. **Trainable Boundary Embeddings (Replacing Frozen Reserved Tokens):**
   Add two unit-norm learnable tokens `mem_start_emb` and `mem_end_emb` (`[1, 1, 2560]`, `5,120` params) directly inside the projector rather than relying on potentially zero-initialized unused vocab rows in `Dory`'s `131,072` embedding matrix.
4. **Precision & Gauge Hygiene:**
   - Compute `l2_norm` in **FP32** (`F.normalize(x.float(), p=2, dim=-1, eps=1e-6).to(x.dtype)`) to eliminate BF16 norm drift (`0.997–1.002`) and `eps` shrinkage.
   - Use `F.scaled_dot_product_attention` (runs softmax in FP32 and avoids `FP32 @ BF16` mismatches).
   - Exclude `RMSNorm`, `rank_emb`, `slot_queries`, `null_mem_tokens`, `mem_start_emb`, `mem_end_emb`, and bias scalars from AdamW `weight_decay` (preventing radial gauge shrink).
   - Export projector in **`BF16` or `FP32` (`~12.1 MB` / `~24.1 MB` at `d_res=512`; `~24.2 MB` BF16 if `d_res=768`), NEVER `FP16`** (`1e-7` clamp is subnormal in `FP16`).

---

## 4. Critical Placement, Multi-Turn KV, and Training Traps

### 4.1 SWA-Safe Placement & Tail-Eviction Multi-Turn Protocol

`Dory1.0-4B` has `27` SWA (`window=1024`) layers, `9` Full Attention layers, **`last_loop` KV overwrite**, and **disabled context shifting** (`get_can_shift() == false`). Keeping prior turns' Hopfield blocks in history quickly exhausts `4K` VRAM and causes SWA (`window=1024`) vs Full Attention split-brain; stripping prefix tokens invalidates the entire KV cache.

**Mandatory Sequence Layout (Turn $t$):**
```text
[CACHED PREFIX: System Prompt + Condensed Turns 1..t-1 Q/A (NO Hopfield vectors, NO huge ctx)]
[EPHEMERAL RETRIEVAL TAIL (starts at pos_ephem):
    <|ctx_text|> Top 1-3 exact code/wiki chunks (<= 350 tokens) <|/ctx_text|>
    <mem_start_emb> Z_0..Z_{N_mem-1} <mem_end_emb>]   (<= 18 tokens, placed AFTER <|ctx_text|> & immediately before <|user|>)
[ACTIVE TURN: <|user|> query_t <|assistant|> response_t]
```
*Why `<|ctx_text|>` precedes `[mem_start, Z_0..Z_{15}, mem_end]`:* Keeping the 18 continuous tokens immediately before `<|user|> query_t` minimizes distance to generation outputs within the 1,024-token SWA horizon (`~18 + len(query_t)` tokens instead of `350 + 18 + len(query_t)`), while letting `[Z_0..Z_{15}]` cross-attend to `<|ctx_text|>` during causal prefill.

**Multi-Turn Cache Update Protocol (`t -> t+1`):**
1. At Turn `t+1`, drop **only** `[Ephemeral Retrieval_t + user_t + assistant_t]` via `llama_memory_seq_rm(llama_get_memory(ctx), 0, pos_ephem, -1)` (or `llama_kv_cache_seq_rm` depending on exact `#30306` header).
2. Re-prefill **only** the clean condensed `user_t + assistant_t` (`~150–350` tokens) onto the stable cached prefix (`pos_ephem` advances), keeping **100% of Turns `1..t-1` KV cache intact**!
3. Append new `[Ephemeral Retrieval_{t+1} + user_{t+1}]` and generate.
4. **Pin `num_loops` per KV session** (default `2`) so cached recurrent-block KVs never mix `loop=1` with `loop=4`; only clear/re-prefill explicitly on `/deep` (`num_loops=4`) commands.
5. **Force `n_ubatch >= 1024` in `llama.cpp#30306`:** Ensures `[Ephemeral Retrieval + user_t]` executes in a single `ubatch` so `last_loop` does not mix cross-ubatch loop planes mid-prompt.
6. **Bound long conversations explicitly:** Before each turn, assert `system + retained history + Channel A + 18 memory tokens + query + max generation <= n_ctx`. Since context shifting is disabled, when the retained-history budget is reached, summarize older turns, clear the sequence, and re-prefill the system prompt plus summary. Do not rely on automatic KV shifting.

### 4.2 Fixing `xRAG` Under-Training & Protecting `Dory`'s `RLVR` Policy

1. **Phase 1 Optimization (Step Count & Aligned Chunked Self-KD):**
   - This Colab plan assumes one GPU. Use **`seq_len = 1024`** and **`16,384–32,768 nonpadding student input tokens per optimizer step** (`15M` = **`~460–915` optimizer steps**). For microbatch `B=1`, set gradient accumulation to `16–32`; for `B=2`, use `8–16`. Report supervised target-token counts separately; measure Phase 1 throughput end-to-end, including the no-grad teacher pass.
   - Bucket rows by `num_loops_target` and issue separate forward calls at `num_loops = 1`, `2`, or `4`, unless per-sample loop routing is implemented and verified. For gradient accumulation over variable-length batches, weight each microbatch loss by its valid target-token count and normalize once over the full optimizer step.
   - Freeze `Dory` 100%, keeping `checkpoint_group_size=1` active: gradients still propagate through `Dory` to `inputs_embeds` to train `HopfieldResamplerProjector`, so with the `no_grad` teacher pass step time is `~1.0–1.1x` of Phase 2. Include `5–10%` empty rows so `null_mem_tokens` gets gradients in Phase 1 (preventing DDP unused-param errors).
   - Add **`xRAG` Self-Distillation (Self-KD) KL Loss:** Run teacher pass with uncompressed ground-truth passage text in Channel A (`torch.no_grad()`); for the student pass, **omit Channel A and provide the passage through `[Z_0..Z_15]` only**. Extract only aligned `assistant_target` positions from both passes (`labels != -100`) and train with chunked CE + KL (`chunk_tokens = 256`):
     $$\mathcal{L}_{\text{Phase1}} = 0.5\,\mathcal{L}_{\text{CE}} + 0.5\,\mathcal{L}_{\text{KL}}\big(P_{\text{teacher}}(\cdot \mid \text{raw text}) \,\|\, P_{\text{student}}(\cdot \mid \mathbf{Z}_{\text{dory}})\big) + \mathcal{L}_{\text{div}}$$
2. **Phase 2 Optimization (`RLVR` Preservation):**
   - Use **LoRA `r=16`, `alpha=32`** (`~32.4M` params w/ `g_proj`, or `~28.6M` w/o) with **axis-aware normalized LoRA forward**, plus a **0.25× LR multiplier** on the 20-layer shared recurrent block to preserve `Dory`'s RLVR latent reasoning trajectory.
    - Start Phase 2 at **`seq_len = 1024`** and use the same nonpadding student-input token accounting as Phase 1. Re-measure the full step and recompute CCU cost before increasing sequence length.
   - Training slice mix: **25% pure RLVR/text coding replay** (`include_mem=False`: **0** Hopfield/boundary tokens at all, standard code/math reasoning), **35% Dual-Channel** (requiring info from BOTH Channel A & Channel B), **25% Vectors-Only + Self-KD**, **15% Null/Adversarial Distractor** (`include_mem=True` with `null_mem_tokens` or hard negatives).
   - Sample `num_loops` from `{1, 2, 4}` (`[0.20, 0.50, 0.30]`), and explicitly test `truncation_depth=None` vs `1` vs `2` in Gate 0/4 (note: `truncation_depth=1` cuts `k=4` training FLOPs by ~42%!).

---

## 5. Corrected Colab 200-CCU Compute, VRAM & Throughput Plan

### 5.1 Hardware Verification (Choose by Measured CCU per Token)

| Accelerator | Usable VRAM | Dense BF16 | Planning Throughput for `Dory1.0-4B` (`avg k=2.4`, `B=1–2`, AC=1, Chunked CE) | CCU Estimate |
| :--- | :--- | :--- | :--- | :--- |
| **T4** | 16 GB | FP16 only | Unstable (no BF16/FA2) | **NO-GO** |
| **L4** | **22.5 GiB** | 121 TFLOPS (72W) | **`~11.5–15.5 GiB` VRAM** (`~600–900 tok/s` full BPTT; `~850–1,250` TBPTL=1) | `measured hours × live CCU/hr` |
| **A100 40GB** | **40.0 GiB** | 312 TFLOPS | **`~13–17 GiB` VRAM** (`~2,200–2,900 tok/s` full BPTT; `~3,000–4,000` TBPTL=1) | `measured hours × live CCU/hr` |

Colab does not guarantee a fixed GPU rate; resource availability and limits fluctuate ([Colab FAQ](https://research.google.com/colaboratory/faq.html)). Recent user reports show that rates can change materially, including an A100 report of `13.1 CCU/hr` on 2026-12-03 ([Colab issue #6379](https://github.com/googlecolab/colabtools/issues/6379)); treat this as a warning, not a rate to assume for this account. The rates above are **not fixed inputs**. Read the actual rate from the Colab resource monitor immediately before each paid run and measure end-to-end training throughput during Gate 0.

For measured throughput `v` tokens/s and live rate `r` CCU/hr, estimate `CCU per 1M tokens = r × 1,000,000 / (v × 3,600)`. Select L4 or A100 by the measured `CCU per 1M tokens`, not peak TFLOPS or an assumed hourly-rate ratio. Count validation, checkpointing, warm-up, export, and connected idle time too.

### 5.2 Mandatory L4/A100 Memory & 200-CCU Guards (Prevent OOM & Credit Burn)
1. Force `dtype: bfloat16` (overrides NeMo's `float32` default) and keep `HopfieldResamplerProjector` parameters in `bfloat16` (using FP32 only inside `l2_norm_fp32`, `hopfield_probs`, and `div_loss`).
2. Force `checkpoint_group_size = 1` in both Phase 1 (since input-grad BPTT through `Dory` is active) and Phase 2.
3. **Chunked Cross-Entropy & Chunked Self-KD KL:** Never call `DoryForCausalLM(..., labels=labels)` directly (allocates `[B, 2048, 131072]` FP32 logits + grads = **`2.5 GiB * B`**!). Pass `compute_logits=False`, align student/teacher hidden states via `labels != -100`, and run checkpointed chunked CE + KL (`chunk_tokens=256`) using `DoryLMHead.logits_weight()` (which incorporates `logit_scale / 0.0177`!).
4. Use `backend.attn = "te"` (Transformer Engine) if supported on Colab, or `mem_efficient` SDPA (never use two-sided padding, which forces `math` fallback or leaks pad tokens).
5. **Adapter-Only Google Drive Checkpoints:** Save **only** trainable parameters (`HopfieldResamplerProjector + LoRA`) + AdamW states (`~450 MB`) every 20 min—**never** re-save the frozen `7.95 GB` base weights.
6. **CPU Staging & Live CCU Verification:** Run repo cloning, `llama.cpp#30306` compilation, dataset tokenization, and JSONL prep on a free/local CPU runtime where available (cache outputs on Drive). A paid CPU runtime may also consume CCU. Check the actual GPU rate and end-to-end tokens/s during the first **10 min or 2 CCU, whichever comes first**, of Gate 0; disconnect the GPU whenever it is not actively needed.

### 5.3 Revised 200-CCU Allocation Table

**Hard budget:** plan to spend at most **160 CCU** and keep **40 CCU untouched** for recovery and final evaluation. The old fixed hourly rates and `86–199 CCU` total were not safe: Colab rates vary, and the 199-CCU ceiling left no room for a retry. Recalculate from live rates and measured throughput before every GPU phase. If the projection exceeds 160 CCU, reduce the token target or stop before starting that phase.

| Phase | Action | GPU / CCU rule | Gate |
| :--- | :--- | :--- | :--- |
| **0. Pre-Flight** | Compile **`llama.cpp#30306`** on CPU; verify `NeMo AutoModel` BF16, `inputs_embeds`, Ukrainian token fertility, and chunked CE/KL (`s_z`) on Colab; test `llama_batch_ext` / `embd+token` with `last_loop` locally. Pin the llama.cpp revision only after Gate 2 passes. | Use CPU runtime where available; Colab GPU only for Gate 0/1. **Stop at 8 CCU** if Gates 0–2 are not passing. | Gates 0, 1 & 2 pass |
| **1. Train Pool Prep** | **DO NOT embed 35M chunks in Colab!** Prepare **`250k–500k` training + hard-negative pool** (`Qwen3-Emb-0.6B` / `CodeRankEmbed`), mine hard negatives, and cache triplets on Drive. Build the laptop `12M–35M` index offline. | Free/local CPU preferred; count any paid-runtime use against 160 CCU. Expand to `1M` only after recomputing the budget. | Triplets cached on Drive |
| **2. Phase 1 Warmup** | Freeze `Dory`; train the `~6.04M` projector for **`15M` tokens** (`seq=1024`, aligned chunked Self-KD KL + `5–10%` empty rows). Gate 4 is evaluated from this run; it is not an extra 1,000-step job. | Estimate with the measured CCU/1M-token rate; **plan cap 25 CCU**. Stop early if the cap or 160-CCU overall forecast is exceeded. | Gate 4 passes |
| **3. Phase 2 Co-Train** | Enable axis-norm LoRA (`r=16`) + `0.25x` recurrent LR at `seq_len=1024`. Start with **`45M` nonpadding student-input tokens** (`25%` RLVR replay, `35%` dual, `25%` vec+KD, `15%` null/distractor; `loops in {1,2,4}`). Expand toward `65M` only if the measured forecast still fits the 160-CCU ceiling. Save adapter-only Drive checkpoints (`~450 MB`) every 20 min. | Estimate with measured CCU/1M-token rate before starting; **plan cap 100 CCU, including Gate 7 and all validation/checkpoint overhead**. | Gate 7 & Gate 4 pass |
| **4. Merge, `imatrix`, Export** | Axis-norm LoRA merge parity check (`|delta| < 0.02`), `llama-imatrix` on representative text+code (text-only, as stock `llama-imatrix` rejects `embd`), export **`Q5_K_M`** (`--output-tensor-type bf16 --token-embedding-type bf16`, `~3.42 GiB`), test `loops=1,2,4`. | Budget **up to 15 CCU**, counted in the 160-CCU cap; use CPU for steps that do not need a GPU. | Gates 5 & 6 pass |
| **5. Reserve** | Recovery, reruns, and final evaluation. Do not schedule planned ablations against this reserve. | **40 CCU held back**; total planned spend including phases 0–4 must remain `<= 160 CCU`. | — |

The table's phase caps are guardrails, not promises that every target fits. Before Phase 2, calculate projected spend as `spent_CCU + (remaining_tokens / 1,000,000) × measured_CCU_per_1M_tokens + export/eval allowance`; proceed only if it is `<= 160`.

---

## 6. Data, Index, & PyTorch Reference Contracts (Preflight Required)

### 6.1 Training Triplet JSONL Schema
Every line in `train_triplets.jsonl` / `val_triplets.jsonl` must obey:
```jsonc
{
  "id": "code_py_004821",
  "mode": "dual",                  // "vec_only" | "dual" | "null_distractor" | "text_replay"
  "num_loops_target": 2,           // sampled from [1, 2, 4]
  "lang": "uk",                    // "en" | "uk"
  "prefix_text": "<|im_start|>system\n...<|im_end|>\n",
  "channel_a_text": "<|ctx_text|>\n# file: src/kv.py\ndef evict_tail(...): ...\n<|/ctx_text|>\n",
  "user_query": "<|im_start|>user\nЯк безпечно очистити хвіст KV кешу?<|im_end|>\n<|im_start|>assistant\n",
  "assistant_target": "...",
  "teacher_full_text": "...",      // uncompressed gold passage (used only for Phase 1/2 Self-KD KL loss)
  "cand_vectors_idx": [1042, 8831, ...], // 30 uint32 IDs in mmap mem-pool (.npy/.f16)
  "cand_mask": [true, true, ...],     // 30 bools; false for padding or invalid candidates
  "hopfield_probs": [0.31, 0.14, ...],   // 30 floats summing to 1.0 (renormalized!)
  "query_vec_idx": 99120,
  "is_empty": false,
  "include_mem": true
}
```
This is a JSONC schema sketch; `...` values are placeholders and must not be copied as literal JSONL.
Derive `include_mem` from `mode` and validate it at load time: `dual` and `vec_only` include Channel B; `text_replay` excludes both channels; `null_distractor` includes a null or hard-negative Channel B. `vec_only` and `text_replay` rows must have empty `channel_a_text`. For Phase 1 Self-KD, only the no-grad teacher receives `teacher_full_text`; the student `prefix_ids` must not contain it. The batch assembler's `include_mem_mask` gates Channel B only—it does not remove Channel A from `prefix_ids`.

For all rows, `cand_mask` identifies valid candidates and `hopfield_probs` must sum to 1 over valid entries only (or be all zero when `is_empty=true`). `is_empty` maps to the projector's `is_empty_mask` and must also be true when no candidate is valid.

*Rule for `null_distractor` (15%):* `cand_vectors_idx` must contain **hard negatives** (high semantic similarity from other files/topics) verified **not** to contain the target answer's source chunk ID, OR `is_empty = true`. Split train/validation by source repository or document before chunking/mining; do not allow sibling chunks or near-clones across splits. Fit the embedder-side mean/rotation and IVF centroids using training data only.

### 6.2 On-Disk Index Contract (Laptop Runtime)
 - **`chunks.pack`:** Compact offset-indexed records `[uint32 text_len, uint16 sq8_scale_f16, uint16 sq8_offset_f16, int8 sq8_vec[d_enc], bytes zstd_text]`; do **not** pad every record to 4 KB. For `FILE_FLAG_NO_BUFFERING`, align each read's file offset, buffer address, and length to the device sector size (use 4 KB as the conservative alignment), read the enclosing span, then slice the record from the aligned buffer. Pad only the final file extent/read as needed.
- **`binary_itq.bin` + `itq_meta.npz` + `chunks.offsets.u64`:** `itq_meta.npz` stores `mean_vec` ($\boldsymbol{\mu}$, `[d_enc]` FP32) and `R_mat` ($\mathbf{R}$, `[d_enc, d_enc]` FP32); `binary_itq.bin` stores IVF-bucketed packed `uint64` bitvectors (`[N, d_enc // 64]`) + `uint32` doc IDs + `centroids` (`[nlist, d_enc]`). `chunks.offsets.u64` maps each `doc_id` to its compact-record offset in `chunks.pack`, costs `8N` bytes (`96 MB` at 12M; `280 MB` at 35M), and counts toward resident RAM.
- **`tantivy_bm25/`:** Tantivy directory with custom regex code analyzer; queried via `tantivy-py` without `mlock`.

### 6.3 PyTorch Reference Implementation (Candidate; Gates 0–1 Required)

```python
# language: Python, target: PyTorch 2.x + NeMo AutoModel (A100/L4 BF16)
# Candidate v2.2: Anchored Hopfield, Deduplication, Zero-Centered Per-Head Bias,
# Slot Diversity Loss, FP32-Safe L2 Norm, Right-Only-Padded Assembly,
# Zero-Mem text_replay Branch, Checkpointed Chunked CE + Self-KD KL.

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def l2_norm_fp32(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Strict unit-hypersphere projection in FP32 to prevent BF16 norm drift."""
    return F.normalize(x.float(), p=2, dim=-1, eps=eps).to(x.dtype)


def hopfield_refine(
    query: torch.Tensor,                    # [d_enc] unit-normalized FP32
    keys: torch.Tensor,                     # [M, d_enc] unit-normalized FP32
    valid_mask: torch.Tensor | None = None, # [M] bool (True = valid, False = pad/dup)
    rrf_scores: torch.Tensor | None = None, # [M] FP32 from Stage 1 RRF
    betas: tuple[float, ...] = (8.0, 16.0, 32.0),
    anchor_alpha: float = 0.35,
    rrf_lambda: float = 0.35,
    dedup_cos_thresh: float = 0.92,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Query-anchored, deduplicated Continuous Modern Hopfield update.
    Returns:
      xi: final attractor vector [d_enc]
      p_final: final probability distribution [M] (recomputed AFTER final xi update!)
    """
    q = F.normalize(query.float(), p=2, dim=-1, eps=1e-6)
    k = F.normalize(keys.float(), p=2, dim=-1, eps=1e-6)
    m_len = k.shape[0]
    mask = (
        valid_mask.to(device=k.device, dtype=torch.bool).clone()
        if valid_mask is not None
        else torch.ones(m_len, dtype=torch.bool, device=k.device)
    )

    # Greedy cosine deduplication (in rank order) to stop boilerplate clusters hijacking softmax
    if m_len > 1:
        sim = k @ k.T
        idx = torch.arange(m_len, device=k.device)
        for i in range(m_len):
            if not mask[i]:
                continue
            dup = (sim[i] > dedup_cos_thresh) & (idx > i)
            mask[dup] = False

    if not mask.any():
        return q, torch.zeros(m_len, device=k.device, dtype=torch.float32)

    attn_mask = torch.full((m_len,), float("-inf"), device=k.device, dtype=torch.float32).masked_fill(mask, 0.0)
    xi = q
    for beta in betas:
        logits = beta * (k @ xi) + attn_mask
        probs = F.softmax(logits, dim=-1)
        m_vec = probs @ k
        if m_vec.norm() < 1e-6:
            xi = q
        else:
            xi = F.normalize((1.0 - anchor_alpha) * m_vec + anchor_alpha * q, p=2, dim=-1, eps=1e-6)

    # Recompute final scores AFTER the last xi update (fixes stale probs bug!)
    p_hop = F.softmax(betas[-1] * (k @ xi) + attn_mask, dim=-1)

    if rrf_scores is not None:
        rrf_f = rrf_scores.to(device=k.device, dtype=torch.float32)
        valid_vals = rrf_f[mask]
        std = valid_vals.std(unbiased=False).clamp_min(1e-6)
        z_rrf = torch.where(mask, (rrf_f - valid_vals.mean()) / std, torch.zeros_like(rrf_f))
        p_final = F.softmax(torch.log(p_hop.clamp_min(1e-8)) + rrf_lambda * z_rrf + attn_mask, dim=-1)
    else:
        p_final = p_hop

    return xi, p_final


class LeanResamplerBlock(nn.Module):
    """Single Pre-RMSNorm CrossAttn + Slot SelfAttn + SwiGLU block with per-head Hopfield bias."""
    def __init__(self, d_res: int = 512, n_heads: int = 8):
        super().__init__()
        assert d_res % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_res // n_heads

        self.norm_q = nn.RMSNorm(d_res)
        self.norm_kv = nn.RMSNorm(d_res)
        self.q_proj = nn.Linear(d_res, d_res, bias=False)
        self.k_proj = nn.Linear(d_res, d_res, bias=False)
        self.v_proj = nn.Linear(d_res, d_res, bias=False)
        self.out_proj = nn.Linear(d_res, d_res, bias=False)

        self.norm_sa = nn.RMSNorm(d_res)
        self.sa_qkv = nn.Linear(d_res, 3 * d_res, bias=False)
        self.sa_out = nn.Linear(d_res, d_res, bias=False)

        hidden_mlp = ((int(d_res * 8 / 3) + 63) // 64) * 64  # 64-aligned: 1408 for 512, 2048 for 768
        self.norm_mlp = nn.RMSNorm(d_res)
        self.w_gate = nn.Linear(d_res, hidden_mlp, bias=False)
        self.w_up = nn.Linear(d_res, hidden_mlp, bias=False)
        self.w_down = nn.Linear(hidden_mlp, d_res, bias=False)

        self.hopfield_bias_scale = nn.Parameter(torch.ones(n_heads))

    def forward(
        self,
        slots: torch.Tensor,            # [B, N_mem, d_res]
        memory_bank: torch.Tensor,      # [B, N_cand, d_res] (NO query token competing in softmax!)
        cand_bias: torch.Tensor | None, # [B, N_cand] zero-centered log probs + -inf mask
    ) -> torch.Tensor:
        b, lm, d = slots.shape
        lc = memory_bank.shape[1]

        qn = self.norm_q(slots)
        kvn = self.norm_kv(memory_bank)
        q = self.q_proj(qn).view(b, lm, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(kvn).view(b, lc, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kvn).view(b, lc, self.n_heads, self.head_dim).transpose(1, 2)

        attn_bias = None
        if cand_bias is not None:
            # Split finite log-prob centering from -inf mask BEFORE multiplying by hopfield_bias_scale
            # to avoid autograd 0.0 * (-inf) = NaN on hopfield_bias_scale!
            valid = torch.isfinite(cand_bias)
            safe_bias = torch.where(valid, cand_bias, 0.0).to(q.dtype)
            scaled = self.hopfield_bias_scale.to(q.dtype)[None, :, None, None] * safe_bias[:, None, None, :]
            attn_bias = torch.where(valid[:, None, None, :], scaled, float("-inf"))

        ca_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
        slots = slots + self.out_proj(ca_out.transpose(1, 2).contiguous().view(b, lm, d))

        h = self.norm_sa(slots)
        qkv = self.sa_qkv(h).view(b, lm, 3, self.n_heads, self.head_dim)
        sq, sk, sv = [t.transpose(1, 2) for t in qkv.unbind(dim=2)]
        sa_out = F.scaled_dot_product_attention(sq, sk, sv)
        slots = slots + self.sa_out(sa_out.transpose(1, 2).contiguous().view(b, lm, d))

        hm = self.norm_mlp(slots)
        slots = slots + self.w_down(F.silu(self.w_gate(hm)) * self.w_up(hm))
        return slots


class HopfieldResamplerProjector(nn.Module):
    """
    Lean 1-block (~6.04M params at d_res=512) bridge compressing Top-30 Hopfield candidates
    into N_mem (default 16; 16..30 supported) unit-hypersphere vectors + learned boundary tokens.
    """
    def __init__(self, d_enc: int = 384, d_res: int = 512, d_dory: int = 2560, n_cand: int = 30, n_mem: int = 16):
        super().__init__()
        self.n_cand = n_cand
        self.n_mem = n_mem
        self.d_res = d_res
        self.cand_in = nn.Linear(d_enc, d_res, bias=False)
        self.query_cond = nn.Linear(d_enc, d_res, bias=False)
        self.rank_emb = nn.Parameter(torch.randn(1, n_cand, d_res) * 0.1)

        # Orthogonal init at Transformer RMS = 1.0 (L2 norm = sqrt(d_res)) to prevent RMSNorm swamping!
        slots_init = torch.empty(n_mem, d_res)
        nn.init.orthogonal_(slots_init)
        self.slot_queries = nn.Parameter((F.normalize(slots_init, dim=-1) * math.sqrt(d_res)).unsqueeze(0))

        self.block = LeanResamplerBlock(d_res=d_res, n_heads=8)
        self.final_norm = nn.RMSNorm(d_res)
        self.to_dory = nn.Linear(d_res, d_dory, bias=False)

        self.null_mem_tokens = nn.Parameter(l2_norm_fp32(torch.randn(1, n_mem, d_dory)))
        self.mem_start_emb = nn.Parameter(l2_norm_fp32(torch.randn(1, 1, d_dory)))
        self.mem_end_emb = nn.Parameter(l2_norm_fp32(torch.randn(1, 1, d_dory)))

    def forward(
        self,
        hopfield_vecs: torch.Tensor,   # [B, <=n_cand, d_enc]
        hopfield_probs: torch.Tensor,  # [B, <=n_cand], renormalized over top-N_cand
        query_vec: torch.Tensor,       # [B, d_enc]
        is_empty_mask: torch.Tensor,   # [B] bool
        cand_mask: torch.Tensor | None = None, # [B, <=n_cand] bool (True = valid)
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (wrapped_mem_tokens [B, N_mem+2, 2560], diversity_loss scalar)."""
        b, nc, _ = hopfield_vecs.shape
        assert nc <= self.n_cand
        w_dtype = self.to_dory.weight.dtype
        out = l2_norm_fp32(self.null_mem_tokens).to(w_dtype).expand(b, -1, -1).clone()
        div_loss = out.new_zeros((), dtype=torch.float32)

        effective_empty = is_empty_mask.bool()
        if cand_mask is not None:
            effective_empty = effective_empty | (cand_mask.sum(dim=-1) == 0)

        active = ~effective_empty
        if active.any():
            hv = l2_norm_fp32(hopfield_vecs[active]).to(w_dtype)
            hp = hopfield_probs[active].float()
            qv = l2_norm_fp32(query_vec[active]).to(w_dtype)
            cm = cand_mask[active].bool() if cand_mask is not None else torch.ones_like(hp, dtype=torch.bool)

            # Renormalize top-N_cand probs safely and zero-center log-bias
            hp = hp * cm.float()
            hp = hp / hp.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            log_p = torch.log(hp.clamp_min(1e-7))
            valid_cnt = cm.sum(dim=-1, keepdim=True).clamp_min(1)
            mean_log = (log_p * cm.float()).sum(dim=-1, keepdim=True) / valid_cnt
            cand_bias = torch.where(cm, log_p - mean_log, float("-inf"))

            rms_scale = math.sqrt(self.d_res)
            cand_proj = l2_norm_fp32(self.cand_in(hv))
            c_proj = cand_proj * rms_scale + self.rank_emb[:, :nc].to(cand_proj.dtype)
            q_cond = l2_norm_fp32(self.query_cond(qv)).unsqueeze(1) * (0.25 * rms_scale)
            slots = self.slot_queries.to(q_cond.dtype).expand(hv.shape[0], -1, -1) + q_cond
            slots = self.block(slots, c_proj, cand_bias)

            z_dory = l2_norm_fp32(self.to_dory(self.final_norm(slots)))  # [B_act, N_mem, 2560]
            out[active] = z_dory.to(out.dtype)

            # Hyperspherical slot diversity regularization (prevents slot collapse)
            gram = z_dory.float() @ z_dory.float().transpose(-1, -2)
            eye = torch.eye(self.n_mem, device=gram.device).unsqueeze(0)
            div_loss = ((gram - eye) ** 2).sum(dim=(-1, -2)).mean() / (self.n_mem * (self.n_mem - 1))

        start = l2_norm_fp32(self.mem_start_emb).to(w_dtype).expand(b, -1, -1)
        end = l2_norm_fp32(self.mem_end_emb).to(w_dtype).expand(b, -1, -1)
        return torch.cat([start, out, end], dim=1), div_loss


def assemble_dual_channel_batch(
    dory_model,
    projector: HopfieldResamplerProjector,
    prefix_ids: torch.Tensor,          # [B, L_pre] RIGHT-padded (System + History + optional Channel A, per mode)
    prefix_mask: torch.Tensor,         # [B, L_pre] bool/0-1
    suffix_ids: torch.Tensor,          # [B, L_suf] RIGHT-padded (<|user|> + Target)
    suffix_mask: torch.Tensor,         # [B, L_suf] bool/0-1
    suffix_labels: torch.Tensor,       # [B, L_suf] (-100 masked prompt/pad, IDs for target)
    hopfield_vecs: torch.Tensor,
    hopfield_probs: torch.Tensor,
    query_vec: torch.Tensor,
    is_empty_mask: torch.Tensor,       # [B] bool (True -> null_mem_tokens when include_mem=True)
    include_mem_mask: torch.Tensor,    # [B] bool (False -> 0 memory tokens for pure text_replay!)
    cand_mask: torch.Tensor | None = None,
):
    """
    Assembles SWA-safe inputs_embeds, attention_mask, position_ids, labels:
    - Places Channel A (when present in prefix_ids) BEFORE [mem_start, Z, mem_end] (matches Section 4.1 & Gate 3).
    - Concatenates per-sample [prefix_i, (mem_i if include_mem_mask[i]), suffix_i] with RIGHT-ONLY padding
      (eliminating two-sided padding that breaks FA2/TE causal attention).
    - Supports zero-memory-token RLVR text_replay rows cleanly alongside dual/vec_only/null_distractor rows.
    - Caller must omit Channel A from vec_only/text_replay prefix_ids; include_mem_mask gates Channel B only.
    """
    embed_layer = dory_model.get_input_embeddings()
    # VERIFY_NEMO_API (Gate 1): confirm whether embed_layer(ids) is already unit-norm or needs l2_norm_fp32
    pre_emb = l2_norm_fp32(embed_layer(prefix_ids))
    suf_emb = l2_norm_fp32(embed_layer(suffix_ids))

    b, _, d_dory = pre_emb.shape
    device = pre_emb.device
    div_loss = pre_emb.new_zeros((), dtype=torch.float32)

    mem_wrapped = None
    if include_mem_mask.any():
        mem_wrapped_act, div_loss = projector(
            hopfield_vecs[include_mem_mask],
            hopfield_probs[include_mem_mask],
            query_vec[include_mem_mask],
            is_empty_mask[include_mem_mask],
            cand_mask[include_mem_mask] if cand_mask is not None else None,
        )
        mem_wrapped = mem_wrapped_act.to(pre_emb.dtype)  # Prevents silent FP32 promotion of Dory!

    seq_embeds, seq_labels, seq_lens = [], [], []
    mem_ptr = 0
    for i in range(b):
        pre_len = int(prefix_mask[i].sum().item())
        suf_len = int(suffix_mask[i].sum().item())
        parts_emb = [pre_emb[i, :pre_len]]
        parts_lbl = [torch.full((pre_len,), -100, dtype=suffix_labels.dtype, device=device)]

        if bool(include_mem_mask[i].item()):
            assert mem_wrapped is not None
            m_tok = mem_wrapped[mem_ptr]
            mem_ptr += 1
            parts_emb.append(m_tok)
            parts_lbl.append(torch.full((m_tok.shape[0],), -100, dtype=suffix_labels.dtype, device=device))

        parts_emb.append(suf_emb[i, :suf_len])
        parts_lbl.append(suffix_labels[i, :suf_len])

        cat_emb = torch.cat(parts_emb, dim=0)
        cat_lbl = torch.cat(parts_lbl, dim=0)
        seq_embeds.append(cat_emb)
        seq_labels.append(cat_lbl)
        seq_lens.append(cat_emb.shape[0])

    max_len = max(seq_lens)
    inputs_embeds = pre_emb.new_zeros((b, max_len, d_dory))
    attention_mask = torch.zeros((b, max_len), dtype=torch.bool, device=device)
    labels = torch.full((b, max_len), -100, dtype=suffix_labels.dtype, device=device)

    for i, slen in enumerate(seq_lens):
        inputs_embeds[i, :slen] = seq_embeds[i]
        attention_mask[i, :slen] = True
        labels[i, :slen] = seq_labels[i]

    position_ids = torch.arange(max_len, dtype=torch.long, device=device).unsqueeze(0).expand(b, -1)
    return inputs_embeds, attention_mask, position_ids, labels, div_loss


def chunked_ce_and_kd_loss(
    student_hidden: torch.Tensor,          # [B, L_s, D] from Dory(..., compute_logits=False)
    student_labels: torch.Tensor,          # [B, L_s] (-100 masked prompt/pad, IDs for assistant_target)
    lm_weight: torch.Tensor,               # [V, D] from dory_model.lm_head.logits_weight()
    teacher_hidden: torch.Tensor | None = None,  # [B, L_t, D] detached teacher hidden (Self-KD)
    teacher_labels: torch.Tensor | None = None,  # [B, L_t] aligned assistant_target IDs
    chunk_tokens: int = 256,
    kd_weight: float = 0.5,
    loss_normalizer: int | None = None, # step-wide valid target count for gradient accumulation
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Memory-bounded CE + aligned Self-KD KL loss over vocab=131,072.
    Uses gradient checkpointing per chunk so peak logit VRAM stays O(chunk_tokens * V) (~128-256 MB).
    For accumulated variable-length microbatches, pass the same step-wide loss_normalizer
    to each call so summed gradients form a target-token-weighted mean.
    """
    s_shift_h = student_hidden[:, :-1, :]
    s_shift_lbl = student_labels[:, 1:]
    s_valid = s_shift_lbl != -100
    s_h = s_shift_h[s_valid]
    tgt = s_shift_lbl[s_valid]
    n_tok = int(tgt.numel())

    if n_tok == 0:
        z = student_hidden.sum() * 0.0
        return z, z.detach(), z.detach()
    denom = n_tok if loss_normalizer is None else int(loss_normalizer)
    if denom <= 0:
        raise ValueError("loss_normalizer must be positive")

    t_h = None
    if teacher_hidden is not None and teacher_labels is not None:
        t_shift_h = teacher_hidden[:, :-1, :]
        t_shift_lbl = teacher_labels[:, 1:]
        t_valid = t_shift_lbl != -100
        t_h = t_shift_h[t_valid].detach()
        assert t_h.shape[0] == n_tok, f"Aligned target token mismatch: student={n_tok}, teacher={t_h.shape[0]}"

    def _chunk_fn(sh_c: torch.Tensor, tgt_c: torch.Tensor, th_c: torch.Tensor | None):
        s_logits = F.linear(sh_c.to(lm_weight.dtype), lm_weight).float()
        ce_c = F.cross_entropy(s_logits, tgt_c, reduction="sum")
        if th_c is not None:
            with torch.no_grad():
                t_logits = F.linear(th_c.to(lm_weight.dtype), lm_weight).float()
                t_log_p = F.log_softmax(t_logits, dim=-1)
            s_log_p = F.log_softmax(s_logits, dim=-1)
            kl_c = F.kl_div(s_log_p, t_log_p, log_target=True, reduction="sum")
        else:
            kl_c = ce_c.new_zeros(())
        return ce_c, kl_c

    ce_sum = student_hidden.new_zeros((), dtype=torch.float32)
    kl_sum = student_hidden.new_zeros((), dtype=torch.float32)
    for start in range(0, n_tok, chunk_tokens):
        end = min(start + chunk_tokens, n_tok)
        sh_c = s_h[start:end]
        tgt_c = tgt[start:end]
        th_c = t_h[start:end] if t_h is not None else None
        if sh_c.requires_grad or lm_weight.requires_grad:
            ce_c, kl_c = checkpoint(_chunk_fn, sh_c, tgt_c, th_c, use_reentrant=False)
        else:
            ce_c, kl_c = _chunk_fn(sh_c, tgt_c, th_c)
        ce_sum = ce_sum + ce_c
        kl_sum = kl_sum + kl_c

    ce_loss = ce_sum / denom
    kl_loss = kl_sum / denom
    total = (1.0 - kd_weight) * ce_loss + kd_weight * kl_loss if t_h is not None else ce_loss
    return total, ce_loss.detach(), kl_loss.detach()
```

---

## 7. Estimated Laptop Deployment Budget (`llama.cpp#30306` + Hybrid Runtime)

### 7.1 Planning `Q5_K_M` Budget on Windows 11 (6 GB VRAM / 16 GB RAM)
- **GPU VRAM (usable amount varies with display/driver load; measure on the target laptop):**
  - `Dory1.0-4B-Q5_K_M` (`token_embd`, `output`, `217` 1D scales kept `BF16`!): **`3.42 GiB`**
  - `last_loop` + `Q8_0` KV (`4K–8K` ctx, `--flash-attn on` on pinned `#30306` revision `e5fa3cd9ce450f30e70b18b4a2add2d348145ca0`): **`0.16–0.60 GiB`**
  - CUDA runtime + compute scratch: **`~0.60–0.75 GiB`**
  - **Estimated total GPU VRAM:** **`~4.2–4.8 GiB`**. This is a fit target, not a guarantee; confirm with Gate 6 under the actual Windows display load. *(Do NOT run `per_loop` at `k=4`, which consumes `1.5–3.0 GiB` KV and may spill to RAM.)*
- **System RAM (`16 GB` laptop; `<= 3.0 GB` hard cap for retriever):**
  - Windows 11 + IDE/browser + `llama.cpp` CUDA staging: `~8–11 GB`
  - Retriever (`<= 3.0 GB` total): the embedder, resident binary/IVF index, Tantivy hot working set, and projector **must be measured together**. The `35M` upper estimates exceed 3 GB; use the `12M`-scale pack or trim residency before claiming the cap.

### 7.2 `llama.cpp#30306` Injection Contract (Fixing Legacy `llama_batch` Bug)
Never mix `.token` and `.embd` inside one legacy `llama_batch` (`llama_batch_init(n, n_embd, 1)` sets `.token = nullptr`, and `llama_batch_compat::init` drops `.embd` if `.token` is present).
- **Use `llama_batch_ext`** (`llama_batch_ext_add_token` + `llama_batch_ext_add_embd`), **OR** execute **3 sequential `llama_decode` calls** (`prefix` tokens $\to$ `18` embedding rows of `2560` floats each $\to$ `suffix` tokens) advancing `pos` monotonically, keeping `[mem_wrapped + suffix]` inside a single `n_ubatch >= 1024`.

---

## 8. Gates 0–8 & Deterministic Pivot/Rollback Matrix

| Gate | Exact Verification Criterion | Pass Threshold | Action if Gate Fails |
| :--- | :--- | :--- | :--- |
| **Gate 0** *(0–2 CCU)* | `Dory` Ukrainian tokenization fertility + `Qwen3-Emb`/`CodeRankEmbed` + `bfloat16` `cut_cross_entropy` + `s_z` match; establish a fixed held-out retrieval baseline with BM25, dense, and RRF `Recall@30` plus identifier `Hit@1`, split by Ukrainian, English, and code queries. | Loss matches `NeMo` CE to `< 1e-4`; VRAM `< 17 GiB` on L4 (`B=2, k=4`). Record retrieval metrics and set explicit acceptance thresholds before Phase 1. | Lower `B=1` / use `truncation_depth=1` or A100; enable CPU EN-query translation if needed. Fix retrieval before paying for training if the baseline is inadequate. |
| **Gate 1** *(1 CCU)* | `Dory(input_ids).logits` vs `Dory(inputs_embeds=l2_norm(embed(input_ids))).logits`; verify `weight_specs()` LoRA axis norm. | Max logit diff `< 1e-3`. | Match exact `embed_tokens` normalization/scaling inside `assemble_dual_channel_batch`. |
| **Gate 2** *(CPU/local; no Colab GPU allocation)* | Build the pinned **`llama.cpp#30306` revision `e5fa3cd9ce450f30e70b18b4a2add2d348145ca0`** on CPU; test `llama_batch_ext` / 3-call `embd+token` with `last_loop` & `Q8_0` KV on the target Windows laptop. Pin `n_ubatch` and check chunk-boundary behavior because `last_loop` can change predictions and depends on prefill chunk size. Re-run this gate if changing the revision; the PR is not merged upstream yet. | Clean decode, coherent output, zero `GGML_ABORT`, `< 5.0 GiB` VRAM. | Time-box to `<= 4 wall-clock hrs` on local CPU/laptop; **if blocked, cancel Channel B vector training immediately** and pivot 100% CCU to **Pure Channel A + Coding LoRA**. |
| **Gate 3** *(Static)* | Assert prompt template distance from `mem_start_emb` to generation cursor (up to `+256` gen tokens) `< 1024`. | Max SWA distance `< 1024`. | Shorten `channel_a_text` budget (`<= 300` tok) and place `[mem]` after `<|ctx_text|>`. |
| **Gate 4** *(included in Phase 1; no separate 1,000-step run)* | After the **`15M`-token Phase 1 warmup** (about `460–915` optimizer steps at the specified global batch), compare validation NLL with real `Z_dory` vs `null_mem_tokens` and check `Z_dory` pairwise cosine `< 0.50`. | `delta_NLL <= -0.10`, mean off-diag cos `< 0.50`. | Adjust `hopfield_bias_scale` / Self-KD weight / `truncation_depth` once; **if still failing, abort Channel B** and pivot to Pure Channel A. |
| **Gate 5** *(Export)* | Compare unmerged LoRA BF16 vs `weight_specs()`-normalized merged BF16 validation NLL. | `|delta_NLL| < 0.02`. | Enforce forward-time axis-normalized `LinearLoRA` and re-train short recovery, or keep runtime LoRA. |
| **Gate 6** *(Quant)* | Compare merged `Q5_K_M` (`BF16` emb/out/scales) with BF16 using the **same `last_loop` cache mode, `n_ubatch`, prompts, and Q8_0 KV settings** on code + retrieval at `loops = 1, 2, 4`. | Relative held-out NLL increase `< 2%`; `loops=4` score is no worse than `loops=2` on the same metric. | Try `Q6_K` or keep `loops=2` pinned; verify `Q4_K_M` only if `Q5_K_M` overflows VRAM. |
| **Gate 7** *(RLVR Anchor)* | Compare `Dory + LoRA` with `include_mem=False` against raw `Dory1.0-4B` on identical `HumanEval+` / 100-item coding+math prompts (`loops = 1, 2, 4`), decoding settings, and seeds. Keep retrieval and boundary tokens off in both arms. | Absolute pass-rate drop `<= 1.5` percentage points. | Increase Phase 2 pure `RLVR` replay (`25% -> 40%`), cut recurrent-block LoRA LR `0.25x -> 0.1x`. |
| **Gate 8** *(Held-out retrieval ablation; included in final eval)* | On examples whose answer needs complementary evidence, compare dual-channel against Channel A-only, Channel B-only, and no-memory runs with identical prompts/decoding. Use a paired bootstrap over examples. | Dual-channel beats the best single channel; report the 95% confidence interval and fail the gate if it includes zero. | Revise the data construction or disable the channel that does not add measurable value; do not claim dual-channel benefit without this check. |

## 9. Colab Starter Kit

The repository includes a ready-to-open Colab preflight notebook at `DORY_COLAB_PREFLIGHT.ipynb` and supporting files under `colab/`:

- `colab/README.md` gives the no-code-in-Colab launch steps.
- `colab/config.json` keeps the 200-CCU budget, 40-CCU reserve, 160-CCU spend ceiling, and initial training targets in one place.
- `colab/requirements-preflight.txt` pins `transformers>=5.24.0,<6` (first series supporting `dory`) without replacing Colab's PyTorch.
- `colab/dory_hopfield.py` packages the Section 6.3 reference PyTorch modules for Colab import, paired with CPU unit tests in `colab/tests/test_dory_hopfield.py`.
- `colab/schemas/triplet.schema.json` and `colab/scripts/validate_triplets.py` define and check row-level triplet contracts.
- `colab/scripts/forecast_ccu.py` checks Phase 1/Phase 2 spend projections against the 160-CCU cap from measured throughput and live CCU/hr rates.

The notebook runs two manual stages: CPU download/tokenizer inspection, then BF16 GPU verification of `inputs_embeds` parity and a short generation. It records a JSON report on Drive and guards each stage against the 8-CCU preflight allowance and 40-CCU reserve using the live balance/rate supplied from Colab Resources. Since Colab rates can change during a session, this is a projection guard, not an automatic billing cutoff; keep Resources visible and disconnect the runtime after each stage.

This starter kit does not implement training, dataset preparation, retrieval, NeMo AutoModel chunked CE/KL, or laptop export. Those gates remain required before spending on Phase 1 or Phase 2. Run Gates 0–2 first; only begin training after the missing code/data are ready and a fresh throughput-based budget forecast fits within the 160-CCU ceiling.
