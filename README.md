# mlx-flashkv

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Platform: Apple Silicon](https://img.shields.io/badge/Platform-Apple%20Silicon%20%7C%20Metal-black.svg)](README.md)
[![Stack: Rust + MLX](https://img.shields.io/badge/Stack-Rust%20%2B%20Python%20%2F%20MLX-orange.svg)](pyproject.toml)

A Mac-native split-phase NVMe SSD KV-cache offloading engine for **Apple Silicon + MLX** (native Rust & Metal core `mflashkv_mac`), inspired by MiniMax's MFlashKV architecture. Uses Rust, C ABI, Metal Unified Memory (`MTLBuffer` with zero-copy MLX integration), and Python bindings to run long-context sparse-attention models such as **Qwen4-35B-A3B** (hybrid DeltaNet + Qwen Sparse Attention) on a 24 GiB Apple Silicon Mac with bounded RAM.

## Architecture

1. **Zero-Copy Metal Unified Pool (`src/lib.rs`, `src/metal_shim.mm`)**:
   - Allocates the KV hot pool directly inside an MLX-backed Metal Unified Memory buffer (`open_mlx_zero_copy_engine`), so NVMe `F_NOCACHE` pread misses land in GPU-accessible memory with **0 CPU→GPU copies**.
2. **Write-Through Warm Pool + S3-FIFO Eviction (`warm_writes=True`, `src/cache.rs`)**:
   - Completed 16 KiB KV pages (8 tokens in `bf16`, 16 tokens in `int8`, 32 tokens in `int4`) populate the hot pool immediately and flush asynchronously via E-core `BackgroundWritePool` with writeback slot pinning (`write_blocks_warm`).
   - Frequency-aware S3-FIFO / second-chance eviction keeps recurring hot blocks resident ahead of one-hit scans (`2.2×–2.9×` fewer misses under 32K SSD spill).
3. **Configurable Quantization & Fast-Path Dispatch (`MFlashSsdConfig`)**:
   - **`quant_bits=16` (`MFlashSsdConfig.exact`)**: Bit-exact `bfloat16` SSD pages matching native `QSAKVCache` with fused exact `bfloat16` Metal indexer (`_qsa_index_score_fused_bf16_kernel`), `gpu_direct_hit=True`, `async_prefetch=True`, and `compact_indexer=True` enabled by default (`diff=0.0`, `33.6–38.7 tok/s` at `32K`).
   - **`quant_bits=8` (`MFlashSsdConfig.int8_fast`)**: Configurable group-wise asymmetric `uint8` (`kv_group_size=32` default in `int8_fast`) SSD pages + vectorized `uchar4`/`uint4` Metal dequant-gather kernels, halving SSD usage and doubling hot-pool capacity (`42.07–43.44 tok/s`, `62/64` exact match vs `bf16` at `32K`).
   - **`quant_bits=4` (`MFlashSsdConfig.int4_turbo`)**: Configurable asymmetric group-wise 4-bit SSD pages (`kv_group_size=32|64|128|256`, default `64`) + vectorized `uint4` Metal dequant-gather kernels and zero-pad direct tail gather, cutting SSD footprint `4×` vs `bf16` (`2×` vs `int8`) so `32K` fits inside `256 MiB` and **`100K` (`488.4 MiB`) fits inside `512 MiB` with `0` evictions**.
   - **`compact_indexer=True, index_quant_bits=16|8`**: Evicts summarized raw `index_keys`/`index_position_ids` (keeping `<= 64` tail tokens for `trim()`); `index_quant_bits=16` (exact fused `bf16` Metal kernel) is now the default across all presets, while `index_quant_bits=8` remains opt-in (`mx.quantized_matmul`, `24×` QSA RAM reduction at `100K`: `94.45 MiB` vs `2,263.52 MiB`).
   - **`gpu_direct_hit=True`**: Skips CPU/Rust FFI sync on the GPU when `eviction_count() == 0` (zero per-layer `mx.eval()` barriers). Once evictions begin (`eviction_count() > 0`), decode seamlessly transitions to a Rust-maintained unified-memory `block_to_slot` LUT (`mlx_block_to_slot`), O(1) `ensure_qsa_resident` residency checks overlapped with GPU QKV+RoPE execution, dynamic Metal gather kernels, and whole-token adaptive optimistic zero-sync decode with rollback protection.
   - **`async_prefetch=True`**: Zero-NumPy next-layer SSD block prefetch (`prefetch_qsa_raw`) overlapped asynchronously with current-layer Metal gather and DeltaNet execution under SSD spill.
   - **`ple_cache_rows=65536`**: Caches hot mmap'd Qwen4 Per-Layer Embedding (PLE) rows in RAM across prefill and decode.
   - **`sparse_prefill=True`**: Multi-wave sparse prefill compaction fetching only QSA-selected prior blocks on SSD rather than full prefix history.
4. **1:1 Lossless Speculative Decoding (`generate_qwen4_speculative_ssd`, `PromptLookupDrafter`, Native MTP) & Cross-Turn Persistence (`src/kv_store.rs`)**:
   - Deferred-flush `SpeculativeCacheTransaction` hooks (`start_speculation`, `commit_speculation`, `abort_speculation`) on `MFlashSsdQsaCache` keep temporary draft KV purely in GPU memory until commit, paired with dynamic `mlx_block_to_slot` spill verification inside `attend_sparse_qsa_verify` (`880 → 180` dynamic verify calls under `32K` spill).
   - `PromptLookupDrafter` + `generate_qwen4_speculative_ssd(mode="prompt_lookup")` use zero extra RAM (`3–6`-gram suffix index + MoE-aware cooldown) to reach **`85.62 tok/s`** (`exact` `bf16`) and **`88.42 tok/s`** (`u8_g32`) at `32K` with **`96/96` exact greedy parity**, while `load_qwen4_mtp_drafter()` / `generate_qwen4_mtp_ssd()` support native batched MTP. `engine.checkpoint()` and `export_metadata()` / `restore_metadata()` persist SSD KV state across turns.

## Building & Testing

Prerequisites: macOS on Apple Silicon (`clang++`, Rust toolchain via `cargo`, Python `>=3.10`, and `mlx` / `mlx-vlm` for Qwen4 tests).

```bash
git clone https://github.com/okaybroda/mlx-flashkv.git && cd mlx-flashkv

# Build native dylib (release) and run Rust unit tests
cargo build --release
cargo test --release

# Create a virtual environment and install Python bindings (+ MLX extras for Qwen4)
python3 -m venv .venv
.venv/bin/pip install -e ".[mlx]"
# Or without editable install: PYTHONPATH=python python3 python/test_bridge.py

# Verify Python ctypes bridge
.venv/bin/python python/test_bridge.py

# Verify Qwen4-35B-A3B MLX + Metal SSD unit tests
.venv/bin/python python/test_qwen4_ssd.py
```

## Quickstart (`MFlashSsdConfig`)

```python
import mlx.core as mx
import mlx_vlm
from mlx_qwen4_ssd import (
    MFlashSsdConfig,
    create_qwen4_ssd_session,
    enable_qwen4_extended_ple_layouts,
    prepare_qwen4_external_ple_view,
)

# Prevent macOS RAM compressor thrashing on 24 GiB Macs (<= max_recommended_working_set_size)
max_rec = int(mx.device_info().get("max_recommended_working_set_size", 16 * (1024**3)))
mx.set_wired_limit(min(int(16.5 * (1024**3)), max_rec))

# Official mlx-community Qwen4-35B-A3B checkpoint with zero-copy hard-linked external PLE mmap view
enable_qwen4_extended_ple_layouts()
model_view = prepare_qwen4_external_ple_view(
    "/path/to/huggingface/hub/models--mlx-community--Qwen4-35B-A3B-oQ2.5e-mtp/snapshots/<rev>",
    "/path/to/cache/Qwen4-35B-A3B-oQ2.5e-mtp-extple",
)
model, processor = mlx_vlm.load(str(model_view))
lm = model.language_model

# Choose bit-exact bf16, 2x-capacity int8, or 4x-capacity int4 preset:
# Use hot_pool_mib=128 (or 256/512 with wired_limit=16.5 GiB) for intact oQ2.5e-mtp VLM on 24 GiB Macs
# cfg = MFlashSsdConfig.exact("/tmp/qwen4_kv.mflashkv", hot_pool_mib=512)
# cfg = MFlashSsdConfig.int8_fast("/tmp/qwen4_kv.mflashkv", hot_pool_mib=512)
cfg = MFlashSsdConfig.int4_turbo("/tmp/qwen4_kv.mflashkv", hot_pool_mib=256, kv_group_size=64)

engine, caches = create_qwen4_ssd_session(lm, cfg)
try:
    # Single-token decode: pass `caches` directly to `lm(tokens, cache=caches)`
    ...
    # Zero-RAM 1:1 lossless prompt-lookup speculative decode over SSD KV:
    # from mlx_qwen4_ssd import generate_qwen4_speculative_ssd
    # tokens, stats = generate_qwen4_speculative_ssd(lm, caches, prompt_ids, max_new_tokens=96, mode="prompt_lookup")
    #
    # Optional native Qwen4 MTP speculative decode over the same SSD caches:
    # from mlx_qwen4_ssd import generate_qwen4_mtp_ssd, load_qwen4_mtp_drafter
    # draft_model = load_qwen4_mtp_drafter(model_view)
    # tokens, stats = generate_qwen4_mtp_ssd(lm, draft_model, caches, prompt_ids, max_new_tokens=64)
finally:
    engine.close()
```

### Configurable Options (`MFlashSsdConfig`)

| Option | Default | Description |
|---|---:|---|
| `quant_bits` | `16` | `16` (`bfloat16`, bit-exact), `8` (group-wise asymmetric `uint8`, `2×` capacity), or `4` (asymmetric group-wise `int4`, `4×` capacity) |
| `kv_group_size` | `64` | Group size for `quant_bits=8` (default `32` in `int8_fast`) and `quant_bits=4` (default `64` in `int4_turbo`), power of 2 `>= 8` dividing `head_dim` |
| `compact_indexer` | `True` | Evict summarized raw indexer keys/positions, keeping only a `<= 64`-token rollback tail |
| `index_quant_bits` | `16` | Index summary precision: `16` (default across all presets; fused exact `bf16` Metal kernel) or `8` (opt-in `mx.quantized_matmul`, `24×` total QSA RAM reduction at `100K`) |
| `warm_writes` | `True` | Populate hot LRU pool directly when flushing new pages to SSD |
| `gpu_direct_hit` | `False` | Bypass CPU/Rust FFI sync via direct GPU page-to-slot table while `eviction_count == 0` |
| `sparse_prefill` | `True` | Compact prior SSD KV blocks during chunked prefill (`< 90%` selected blocks) |
| `async_prefetch` | `False` | Asynchronously prefetch predicted next-layer QSA pages during decode under SSD spill |
| `ple_cache_rows` | `65536` | In-RAM LRU row cache size for mmap'd external PLE shards (`0` disables caching) |
| `hot_pool_mib` | `128` | Size of zero-copy Metal hot pool in MiB (`128 MiB` for SSD spill on 24 GiB Macs; `512 MiB` keeps `32K` `int8` GPU-direct at `0` evictions under `16.5 GiB` wired limit) |
| `max_disk_bytes` | `8 GiB` | Maximum size cap for `.mflashkv` backing store |

## Headline Benchmarks (Qwen4-35B-A3B on 24 GiB M4 Pro)

| Benchmark | Model / Config | Context | Prefill / Steady Decode | QSA Cache RAM vs Full-RAM | Peak MLX Mem | Accuracy / Recall |
|---|---|---:|---:|---|---|---|
| Exact `bf16` + GPU-Direct | `oQ2.5e-mtp` (`128M`, `quant_bits=16, gpu_direct_hit=True`) | `4,096` | `505.7` / **`42.1 tok/s` (`112.3%` RAM)** | `12.89 MiB` vs `97.75 MiB` | `15.84 GiB` | `32/32` exact greedy tokens (`diff=0.00000`) |
| Compact `int8` + GPU-Direct | `oQ2.5e-mtp` (`128M`, `quant_bits=8, gpu_direct_hit=True`) | `8,192` | `504.4–546.9` / **`41.41–43.0 tok/s`** (`92.6%` mean GPU) | `26.33 MiB` vs `190.41 MiB` (`7.2×`) | `15.85 GiB` | `needle_ok=True` (`"copper-falcon-492"`, `"418 Hz"`) |
| **8K Exact `bf16` vs RAM** | `oQ2.5e-mtp` intact VLM (`exact`, `256M`, `idx16`) | `8,192` | **`550.9` / `33.78–34.10 tok/s`** *(vs `31.65` RAM)* | **`5.33 MiB` vs `190.51 MiB` (`35.7×`)** | `15.97 GiB` | **`diff=0.0`** *(exact answer + EOS, `needle_ok=True`)* |
| **32K Exact `bf16`** | `oQ2.5e-mtp` intact VLM (`exact`, `672M` / `512M` spill) | **`32,768`** | `504.1` / **`36.55–38.74 tok/s`** (`95.9%` P95 GPU) · `482.0` / **`33.24–33.62`** (`512M`) | `20.33 MiB` QSA (`0` evict @ `672M`, `641.09M` SSD) | `16.58–16.96 GiB` | **`64/64` exact (`diff=0.0`)** |
| **32K `u8_g32` GPU-Direct (`512M`)** | `oQ2.5e-mtp` intact VLM (`int8_fast`, `gs=32, idx=16`) | **`32,768`** | **`504.6` / `42.07–43.44 tok/s` (`91.7%` mean / `95.0%` P95 GPU)** | `60.55 MiB` QSA (`0` misses/evict, `320.47M` SSD) | `16.84 GiB` | **`62/64` exact vs `bf16`** (`diff=1.5625`) |
| **32K Prompt-Lookup Speculative (`exact` / `u8_g32`)** | `oQ2.5e-mtp` intact VLM (`mode="prompt_lookup"`, `bf16 672M` / `512M` spill / `u8_g32 512M`) | **`32,768`** | `464.8` / **`85.62 tok/s`** (`bf16 672M`) · **`72.98`** (`512M` spill) · **`88.42`** (`u8_g32`) | `20.35 MiB` (`bf16`) / `60.61 MiB` (`u8_g32`) QSA (`0` extra draft RAM) | `16.80–17.11 GiB` | **`96/96` exact greedy (`2.08×–2.58×`, `87.4%` accept)** |
| **32K SSD Spill (`128M`)** | `oQ2.5e-mtp` intact VLM (`int8_fast, async_prefetch=True`) | **`32,768`** | `463.8` / **`26.30 tok/s`** (`66.0%` mean / `91%` max GPU) | `545K` misses / `557K` evictions (`320 MiB` SSD) | **`16.34 GiB`** | `64/64` exact greedy match (`needle_ok=True` in Round 8) |
| **32K Moderate Spill (`256M`)** | `oQ2.5e-mtp` intact VLM (`int8_fast`, dynamic `mlx_b2s`) | **`32,768`** | `483.7` / **`31.38–31.45 tok/s`** (`73.4%` mean / `90%` max GPU) | `206K` misses / `210K` evictions (`630` dynamic calls) | **`16.71 GiB`** | `64/64` exact greedy match vs `512M` reference |
| **32K GPU-Direct (`512M`)** | `oQ2.5e-mtp` intact VLM (`int8_fast`, wired `16.5G`) | **`32,768`** | **`516.5` / `40.79–41.43 tok/s` (`93.3%` mean GPU)** | `0` misses (`646,980` hits, `320 MiB` in `512M` pool) | **`15.60–16.35 GiB`** | `64/64` exact greedy match; `29.1 tok/s` (`88.0%` GPU) w/ MTP |
| **32K `int4_turbo` GPU-Direct (`256M`)** | `oQ2.5e-mtp` intact VLM (`quant_bits=4, index_quant_bits=8`) | **`32,768`** | **`517.3–519.6` / `38.46–40.65 tok/s` (`95.0%` p95 / `96%` max GPU)** | **`31.45 MiB`** *(w/ `idx8`)* / `122.07M` (`0` misses/evict, `160.16M` SSD) | **`15.28–15.37 GiB`** | **`needle_ok=True`** (`"amber-lynx-731"`, `"418 Hz"`) |
| **32K `int4_turbo` Spill (`128M`)** | `oQ2.5e-mtp` intact VLM (`quant_bits=4, kv_group_size=64`) | **`32,768`** | **`515.7` / `31.63–31.73 tok/s` (`91.4%` hit, `92%` max GPU)** | **`40.7K` misses / `42.8K` evictions** (`2.89×` fewer vs LRU; `160.16 MiB` SSD) | `16.37 GiB` | **`needle_ok=True`** (`64/64` exact parity vs `256M`) |
| **100K Zero-Eviction Needle (`512M`)** | `oQ2.5e-mtp` intact VLM (`int4_turbo, idx8`, wired `16.5G`) | **`99,999`** | **`419.5 tok/s` (`3.97 min`) / `32.85 tok/s` (`93.0%` p95 GPU)** | **`94.45 MiB` vs `2,263.52 MiB`** (**`2.12 GiB` saved, `24.0×`**, **`0` evict**) | **`16.66 GiB`** *(flat 10K→100K)* | **`needle_ok=True`** (`"amber-lynx-731"`, `"418 Hz"`) |
| **100K `int8` Spill Needle (`512M`)** | `oQ2.5e-mtp` intact VLM (`int8_fast`, Round 8 baseline) | **`99,999`** | `163.5–442.3` (`10.82 min`) / `17.7 tok/s` (`98.6%` hit) | `316.91 MiB` vs `2,262.09 MiB` (`1.90 GiB` saved) | `15.70 GiB` *(flat 60K→100K)* | **`needle_ok=True`** *(exact sentence recalled)* |
| **140K+ Context Push** | 2-bit Qwen4 (`512M` pool, `int8_fast`, sparse prefill) | **`140,071`** | `128.6–458.6 tok/s` prefill / `23.8 tok/s` (`100K`) | **`443.6 MiB` vs `~3,168 MiB`** | **`15.76 GiB`** *(flat 50K→140K)* | 100% sparse compacted prefill beyond `60K` |

Detailed round-by-round benchmarks—including the full ablation table, `100K → 140K+` scaling, `mx.set_wired_limit` tuning, and the macOS `16.0 GiB` Metal wired-limit findings—are in [BENCHMARKS.md](BENCHMARKS.md).

## Running Benchmarks & Model Selection

- **24 GiB Apple Silicon Macs (recommended):** [`mlx-community/Qwen4-35B-A3B-oQ2.5e-mtp`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ2.5e-mtp) prepared with `prepare_qwen4_external_ple_view()` (`13.52 GiB` full intact VLM resident; pair with `hot_pool_mib=128`).
- **32 GiB+ Macs:** [`mlx-community/Qwen4-35B-A3B-oQ3e-mtp`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ3e-mtp) (`16.36 GiB` intact VLM) or [`mlx-community/Qwen4-35B-A3B-4bit`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit) with `hot_pool_mib=512`–`1024`.

All benchmark scripts accept `--model` or `MFLASHKV_MODEL`:

```bash
.venv/bin/python python/bench_ablation.py --model /path/to/Qwen4-35B-A3B-oQ2.5e-mtp-extple
.venv/bin/python python/bench_long_context.py --model /path/to/Qwen4-35B-A3B-oQ2.5e-mtp-extple --quant-bits 8 --gpu-direct --hot-pool-mib 512 --wired-limit-gib 16.5 --chat-template --milestones 100000
```

## Repository Structure

```text
mlx-flashkv/
├── src/                  # Rust core (store, F_NOCACHE I/O, KV cache, FFI) & Metal C++ shim
├── include/              # C ABI header (mflashkv_mac.h)
├── python/               # Python ctypes bridge, MLX QSA adapter, tests & benchmarks
├── .github/workflows/    # macOS Apple Silicon CI (Rust build/tests + Python bridge)
├── BENCHMARKS.md         # Round-by-round ablations, 32K/100K/140K+ results & tuning notes
├── CONTRIBUTING.md       # Build instructions and 24 GiB Mac benchmarking guidelines
├── Cargo.toml            # Rust library & benchmark binary manifest
└── pyproject.toml        # Python packaging metadata
```

## Acknowledgments & Prior Art

- **MiniMax MFlashKV** for the split-phase NVMe KV-cache architecture that inspired this Apple Silicon + MLX implementation.
- **Apple MLX**, **`mlx-vlm`**, and **`mlx-community`** for Unified Memory GPU kernels, Qwen4 sparse attention (`qwen4_exp`), and quantized checkpoints.

## License

[MIT](LICENSE)
