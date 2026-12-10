# mlx-flashkv

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Platform: Apple Silicon](https://img.shields.io/badge/Platform-Apple%20Silicon%20%7C%20Metal-black.svg)](README.md)
[![Stack: Rust + MLX](https://img.shields.io/badge/Stack-Rust%20%2B%20Python%20%2F%20MLX-orange.svg)](pyproject.toml)

Run large, long-context AI models locally on Apple Silicon Macs without running out of memory.

`mlx-flashkv` extends your Mac's unified memory onto its fast internal NVMe SSD so sparse-attention models like **Qwen4-35B-A3B** can hold massive conversations, read codebases, and process images on a **24 GiB Mac** while keeping memory flat and output quality intact.

## What It Can Do

- **Long context on a normal Mac:** Scales past **100K–140K tokens** on a **24 GiB Apple Silicon Mac** by offloading older conversation memory to SSD and pulling back only what matters directly into GPU memory.
- **Fast local generation:** Reaches up to **85.6–88.4 tok/s** at 32K context using built-in lossless speculative decoding, with exact bit-for-bit parity (`exact`) or memory-saving `int8` / `int4` modes.
- **Drop-in local OpenAI API server:** Includes [`python/mlx_flashkv_server.py`](python/mlx_flashkv_server.py) supporting chat completions, tool calling, **image / screenshot inputs**, streaming, multi-turn prefix reuse, and hard thinking budgets to stop reasoning models from rambling.
- **Locked-down coding agent sandbox:** Includes an optional macOS Seatbelt sandbox in [`sandbox/`](sandbox/) so a local coding agent can read, edit, and run tests inside one folder without access to your personal files or the internet.

## Quick Start

### 1. Build & Verify

```bash
git clone https://github.com/okaybroda/mlx-flashkv.git && cd mlx-flashkv

cargo build --release
python3 -m venv .venv
.venv/bin/pip install -e ".[mlx]"

# Run Rust & Python verification suites
cargo test --release
.venv/bin/python python/test_bridge.py
.venv/bin/python python/test_qwen4_ssd.py
```

### 2. Start the Local Server

```bash
.venv/bin/python python/mlx_flashkv_server.py \
  --model /path/to/Qwen4-35B-A3B-oQ2.5e-mtp-extple \
  --preset exact \
  --reasoning-effort low \
  --thinking-budget 1024 \
  --port 8080
```

You can now point any OpenAI-compatible client (text, tools, or `image_url` screenshots) to `http://127.0.0.1:8080/v1`.

### 3. (Optional) Run a Sandboxed Coding Agent

```bash
mkdir -p /tmp/agent-work
./sandbox/run_sandboxed.sh --workspace /tmp/agent-work --port 8080 -- \
  .venv/bin/python sandbox/coding_agent_harness.py \
  --task "Fix the bugs in this project and run all tests." \
  --reasoning-effort low \
  --thinking-budget 1536
```

## At-a-Glance Performance (24 GiB M4 Pro, Qwen4-35B-A3B)

| Workload | Speed | Memory / Quality |
|---|---|---|
| **32K context (`exact`, speculative)** | `464.8 tok/s` prefill · **`85.6 tok/s`** decode | **`96/96` exact match** vs. full RAM (`0` draft RAM added) |
| **32K context (`int8_fast`, speculative)** | `504.6 tok/s` prefill · **`88.4 tok/s`** decode | `62/64` exact tokens vs. `bf16` (`2×` smaller KV pages) |
| **100K context (`int4_turbo`, 24 GiB Mac)** | `419.5 tok/s` prefill · **`32.9 tok/s`** decode | Flat **`16.66 GiB`** peak MLX RAM (**`2.12 GiB` QSA saved**) |
| **Images & screenshots (HTTP Vision)** | `111–405 tok/s` prefill · `27.1 tok/s` follow-up | **`32/32` exact match** vs. native RAM · `0.0s` Turn-2 image reload |

See [docs/benchmarks.md](docs/benchmarks.md) for the complete round-by-round benchmark tables and tuning notes.

## Documentation

- **[Architecture & Internals](docs/architecture.md)** — Zero-copy Metal memory pool, S3-FIFO SSD cache, quantization kernels, speculative decoding, and vision mRoPE pipeline.
- **[Configuration & Server Guide](docs/configuration.md)** — Model selection, `MFlashSsdConfig` options, OpenAI server CLI flags, vision/sampling settings, and standalone benchmark commands.
- **[Sandboxed Agent Harness](docs/sandbox.md)** — macOS Seatbelt profile, launcher, 14-point kernel verification suite, and coding harness usage.
- **[Full Benchmarks](docs/benchmarks.md)** — Complete 32K / 100K / 140K+ ablations and Apple Silicon memory measurements.
- **[Contributing](CONTRIBUTING.md)** — Development setup and 24 GiB benchmarking guidelines.

## Acknowledgments & License

Inspired by **MiniMax MFlashKV** and built on **Apple MLX**, **`mlx-vlm`**, and **`mlx-community`** quantized models. Released under the [MIT License](LICENSE).
