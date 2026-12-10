# Building, Configuration & Server Guide

## Prerequisites & Building

Requires macOS on Apple Silicon (`clang++`, Rust toolchain via `cargo`, Python `>=3.10`, and `mlx` / `mlx-vlm` for Qwen4 inference and tests).

```bash
git clone https://github.com/okaybroda/mlx-flashkv.git && cd mlx-flashkv

# Build native dylib (release) and run Rust unit tests
cargo build --release
cargo test --release

# Create a virtual environment and install Python bindings (+ MLX/server extras)
python3 -m venv .venv
.venv/bin/pip install -e ".[mlx]"
# Or without editable install: PYTHONPATH=python python3 python/test_bridge.py

# Verify Python ctypes bridge
.venv/bin/python python/test_bridge.py

# Verify Qwen4-35B-A3B MLX + Metal SSD unit tests (28 suites)
.venv/bin/python python/test_qwen4_ssd.py
```

## Model Selection

- **24 GiB Apple Silicon Macs (recommended):** [`mlx-community/Qwen4-35B-A3B-oQ2.5e-mtp`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ2.5e-mtp) prepared with `prepare_qwen4_external_ple_view()` (`13.52 GiB` intact VLM resident in RAM; pair with `hot_pool_mib=128–512`).
- **32 GiB+ Macs:** [`mlx-community/Qwen4-35B-A3B-oQ3e-mtp`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ3e-mtp) (`16.36 GiB` intact VLM) or [`mlx-community/Qwen4-35B-A3B-4bit`](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit) with `hot_pool_mib=512–1024`.

## Python Quickstart (`MFlashSsdConfig`)

```python
import mlx.core as mx
import mlx_vlm
from mlx_qwen4_ssd import (
    MFlashSsdConfig,
    create_qwen4_ssd_session,
    enable_qwen4_extended_ple_layouts,
    generate_qwen4_speculative_ssd,
    prepare_qwen4_external_ple_view,
)

# Prevent macOS RAM compressor thrashing on 24 GiB Macs (<= max_recommended_working_set_size)
max_rec = int(mx.device_info().get("max_recommended_working_set_size", 16 * (1024**3)))
mx.set_wired_limit(min(int(16.5 * (1024**3)), max_rec))

# Zero-copy hard-linked external PLE mmap view
enable_qwen4_extended_ple_layouts()
model_view = prepare_qwen4_external_ple_view(
    "/path/to/huggingface/hub/models--mlx-community--Qwen4-35B-A3B-oQ2.5e-mtp/snapshots/<rev>",
    "/path/to/cache/Qwen4-35B-A3B-oQ2.5e-mtp-extple",
)
model, processor = mlx_vlm.load(str(model_view))
lm = model.language_model

# Choose bit-exact bf16, 2x-capacity int8, or 4x-capacity int4 preset:
# cfg = MFlashSsdConfig.exact("/tmp/qwen4_kv.mflashkv", hot_pool_mib=512)
# cfg = MFlashSsdConfig.int8_fast("/tmp/qwen4_kv.mflashkv", hot_pool_mib=512)
cfg = MFlashSsdConfig.int4_turbo("/tmp/qwen4_kv.mflashkv", hot_pool_mib=256, kv_group_size=64)

engine, caches = create_qwen4_ssd_session(lm, cfg)
try:
    # Zero-RAM 1:1 lossless prompt-lookup speculative decode over SSD KV:
    tokens, stats = generate_qwen4_speculative_ssd(
        lm, caches, prompt_ids, max_new_tokens=96, mode="prompt_lookup"
    )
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
| `hot_pool_mib` | `128` | Size of zero-copy Metal hot pool in MiB (`128 MiB` for SSD spill on 24 GiB Macs; `512 MiB` keeps `32K` `int8` GPU-direct at `0` evictions) |
| `max_disk_bytes` | `8 GiB` | Maximum size cap for `.mflashkv` backing store |

## OpenAI-Compatible Local Server ([`python/mlx_flashkv_server.py`](../python/mlx_flashkv_server.py))

Launch a local OpenAI-compatible HTTP server supporting text, vision (`image_url` / base64 / local file / URL), tool calling, streaming (`stream=True`), thinking budgets, and multi-turn KV prefix reuse:

```bash
.venv/bin/python python/mlx_flashkv_server.py \
  --model /path/to/Qwen4-35B-A3B-oQ2.5e-mtp-extple \
  --preset exact \
  --mode prompt_lookup \
  --reasoning-effort low \
  --thinking-budget 1024 \
  --wired-limit-gib 14.5 \
  --port 8080
```

### Endpoints

- `GET /health`: Returns active model, preset, decode mode, reasoning settings, `max_image_pixels`, and `wired_limit_gib`.
- `GET /v1/models`: Returns served model metadata.
- `POST /v1/chat/completions`: Supports OpenAI `messages`, `tools` (Qwen4 XML tool-call parsing), `stream`, `reasoning_effort` (`off` | `low` | `high` | `xhigh`), `thinking_budget`, `thinking_budget_message`, `temperature`, `top_p`, `top_k`, and `presence_penalty`, plus multimodal content parts (`{"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}` or local path).

### Server CLI Flags

| Flag | Default | Description |
|---|---:|---|
| `--model` | `$MFLASHKV_MODEL` | Path to local Qwen4 MLX model directory |
| `--preset` | `exact` | `exact` (`bf16`), `int8_fast` (`uint8`), or `int4_turbo` (`uint4`) |
| `--hot-pool-mib` | Preset default | Override Metal hot-pool size (`512` for `exact`/`int8_fast`, `256` for `int4_turbo`) |
| `--wired-limit-gib` | `14.5` | Metal wired working set cap (`<= max_recommended_working_set_size`) |
| `--mode` | `prompt_lookup` | `prompt_lookup` (zero-RAM lossless speculative decode) or `single` |
| `--reasoning-effort` | `off` | `off`, `low`, `high`, or `xhigh` |
| `--thinking-budget` | `None` | Hard `<think>` token cap via `ThinkingBudgetCriteria`; forces wrap-up + `</think>` once reached |
| `--thinking-budget-message` | `"\nOkay, I've thought enough. Let me act now.\n"` | Wrap-up text injected before `</think>` when `--thinking-budget` triggers |
| `--default-temperature` | `0.0` | Default sampling temperature when omitted by caller (`0.6`, `top_p=0.95`, `top_k=20` avoids greedy `<think>` loops) |
| `--max-image-pixels` | `786432` | Maximum image pixel budget (`0` uses model config default) |
| `--no-warmup` | `False` | Skip startup Metal kernel JIT warmup |

## Running Standalone Benchmarks

All benchmark scripts accept `--model` or `MFLASHKV_MODEL`:

```bash
.venv/bin/python python/bench_ablation.py --model /path/to/Qwen4-35B-A3B-oQ2.5e-mtp-extple
.venv/bin/python python/bench_long_context.py --model /path/to/Qwen4-35B-A3B-oQ2.5e-mtp-extple --quant-bits 8 --gpu-direct --hot-pool-mib 512 --wired-limit-gib 16.5 --chat-template --milestones 100000
```
