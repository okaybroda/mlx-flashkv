# Architecture & Internals

`mlx-flashkv` implements a split-phase NVMe SSD KV-cache offloading engine for Apple Silicon + MLX (`mflashkv_mac`), inspired by MiniMax's MFlashKV architecture. Using Rust, C ABI bindings, Apple Metal Unified Memory (`MTLBuffer`), and zero-copy MLX wrappers, it keeps long-context inference bounded in RAM while running sparse-attention models like **Qwen4-35B-A3B** (hybrid DeltaNet + Qwen Sparse Attention).

## Core Storage & GPU Pipeline

1. **Zero-Copy Metal Unified Pool ([`src/lib.rs`](../src/lib.rs), [`src/metal_shim.mm`](../src/metal_shim.mm))**:
   - Allocates the KV hot pool directly inside an MLX-backed Metal Unified Memory buffer (`open_mlx_zero_copy_engine`), so NVMe `F_NOCACHE` pread misses land in GPU-accessible memory with **0 CPU→GPU copies**.
2. **Write-Through Warm Pool + S3-FIFO Eviction (`warm_writes=True`, [`src/cache.rs`](../src/cache.rs))**:
   - Completed 16 KiB KV pages (8 tokens in `bf16`, 16 tokens in `int8`, 32 tokens in `int4`) populate the hot pool immediately and flush asynchronously via E-core `BackgroundWritePool` with writeback slot pinning (`write_blocks_warm`).
   - Frequency-aware S3-FIFO / second-chance eviction keeps recurring hot blocks resident ahead of one-hit scans (`2.2×–2.9×` fewer misses under 32K SSD spill).
3. **Configurable Quantization & Fast-Path Dispatch (`MFlashSsdConfig`, [`python/mlx_qwen4_ssd.py`](../python/mlx_qwen4_ssd.py))**:
   - **`quant_bits=16` (`MFlashSsdConfig.exact`)**: Bit-exact `bfloat16` SSD pages matching native `QSAKVCache` with fused exact `bfloat16` Metal indexer (`_qsa_index_score_fused_bf16_kernel`), `gpu_direct_hit=True`, `async_prefetch=True`, and `compact_indexer=True` enabled by default (`diff=0.0`, `33.6–38.7 tok/s` at `32K`).
   - **`quant_bits=8` (`MFlashSsdConfig.int8_fast`)**: Configurable group-wise asymmetric `uint8` (`kv_group_size=32` default in `int8_fast`) SSD pages + vectorized `uchar4`/`uint4` Metal dequant-gather kernels, halving SSD usage and doubling hot-pool capacity (`42.07–43.44 tok/s`, `62/64` exact match vs `bf16` at `32K`).
   - **`quant_bits=4` (`MFlashSsdConfig.int4_turbo`)**: Configurable asymmetric group-wise 4-bit SSD pages (`kv_group_size=32|64|128|256`, default `64`) + vectorized `uint4` Metal dequant-gather kernels and zero-pad direct tail gather, cutting SSD footprint `4×` vs `bf16` (`2×` vs `int8`) so `32K` fits inside `256 MiB` and **`100K` (`488.4 MiB`) fits inside `512 MiB` with `0` evictions**.
   - **`compact_indexer=True, index_quant_bits=16|8`**: Evicts summarized raw `index_keys`/`index_position_ids` (keeping `<= 64` tail tokens for `trim()`); `index_quant_bits=16` (exact fused `bf16` Metal kernel) is the default across all presets, while `index_quant_bits=8` remains opt-in (`mx.quantized_matmul`, `24×` QSA RAM reduction at `100K`: `94.45 MiB` vs `2,263.52 MiB`).
   - **`gpu_direct_hit=True`**: Skips CPU/Rust FFI sync on the GPU when `eviction_count() == 0` (zero per-layer `mx.eval()` barriers). Once evictions begin (`eviction_count() > 0`), decode seamlessly transitions to a Rust-maintained unified-memory `block_to_slot` LUT (`mlx_block_to_slot`), O(1) `ensure_qsa_resident` residency checks overlapped with GPU QKV+RoPE execution, dynamic Metal gather kernels, and whole-token adaptive optimistic zero-sync decode with rollback protection.
   - **`async_prefetch=True`**: Zero-NumPy next-layer SSD block prefetch (`prefetch_qsa_raw`) overlapped asynchronously with current-layer Metal gather and DeltaNet execution under SSD spill.
   - **`ple_cache_rows=65536`**: Caches hot mmap'd Qwen4 Per-Layer Embedding (PLE) rows in RAM across prefill and decode.
   - **`sparse_prefill=True`**: Multi-wave sparse prefill compaction fetching only QSA-selected prior blocks on SSD rather than full prefix history.
4. **1:1 Lossless Speculative Decoding & Cross-Turn Persistence ([`src/kv_store.rs`](../src/kv_store.rs))**:
   - Deferred-flush `SpeculativeCacheTransaction` hooks (`start_speculation`, `commit_speculation`, `abort_speculation`) on `MFlashSsdQsaCache` keep temporary draft KV purely in GPU memory until commit, paired with dynamic `mlx_block_to_slot` spill verification inside `attend_sparse_qsa_verify`.
   - `PromptLookupDrafter` + `generate_qwen4_speculative_ssd(mode="prompt_lookup")` use zero extra RAM (`3–6`-gram suffix index + MoE-aware cooldown) to reach **`85.62 tok/s`** (`exact` `bf16`) and **`88.42 tok/s`** (`u8_g32`) at `32K` with **`96/96` exact greedy parity**, while `load_qwen4_mtp_drafter()` / `generate_qwen4_mtp_ssd()` support native batched MTP.
   - `engine.checkpoint()` and `export_metadata()` / `restore_metadata()` persist SSD KV state across turns.

## Multimodal Vision & mRoPE Pipeline

- **Chunked Vision Prefill & 3D mRoPE:** When `pixel_values` are passed into `generate_qwen4_speculative_ssd(..., vlm_model=..., image_grid_thw=...)`, it invokes `vlm_model.get_input_embeddings(...)`, slices `inputs_embeds` and 3D `position_ids` across `chunk_size` prefill steps, and retains `_position_ids` / `_rope_deltas` on `language_model` across follow-up turns (`past_offset > 0`), clearing them cleanly on fresh text-only sessions (`past_offset == 0`). Verified at **`32/32` exact greedy parity** against native `mlx_vlm` RAM `make_prompt_cache`.
- **ViT Memory Reclamation & Feature Cache (`VisionFeatureCache`):** Runs `mx.clear_cache()` immediately after vision encoding and prefill to release peak ViT scratch activations on 24 GiB unified memory, and caches evaluated vision hidden states by SHA-256 hash + pixel budget.
- **Pre-`<think>` Session Snapshot / Restore:** `snapshot_qwen4_session_state()` and `restore_qwen4_session_state()` snapshot the compact SSD QSA offsets, tail metadata, DeltaNet `ArraysCache` tensors, and mRoPE state right before `<think>`. Because Qwen4's chat template strips earlier `<think>` blocks on subsequent user turns, rewinding to that checkpoint lets follow-up image turns hit `prefix_reused=True` and skip re-encoding the image (`vision_s=0.0s`, `6×` fewer prefill tokens).

## Repository Structure

```text
mlx-flashkv/
├── src/                  # Rust core (store, F_NOCACHE I/O, KV cache, FFI) & Metal C++ shim
├── include/              # C ABI header (mflashkv_mac.h)
├── python/               # Python ctypes bridge, MLX QSA adapter, OpenAI server, tests & benchmarks
├── sandbox/              # macOS Seatbelt agent sandbox profile, launcher, verifier & coding agent harness
├── docs/                 # Architecture, configuration/server guide, sandbox docs & full benchmarks
├── .github/workflows/    # macOS Apple Silicon CI (Rust build/tests + Python bridge)
├── CONTRIBUTING.md       # Build instructions and 24 GiB Mac benchmarking guidelines
├── Cargo.toml            # Rust library & benchmark binary manifest
└── pyproject.toml        # Python packaging metadata
```
