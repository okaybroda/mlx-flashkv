# Contributing to mlx-flashkv

Thank you for your interest in contributing! This project targets **Apple Silicon Macs** (Unified Memory + Metal + APFS/NVMe).

## Prerequisites

- Apple Silicon Mac (`M1` / `M2` / `M3` / `M4` family) running macOS 14+
- Xcode Command Line Tools (`xcode-select --install`) for `clang++` and Metal/Foundation frameworks
- Rust toolchain (`rustup` / `cargo`)
- Python `>= 3.10` with `numpy>=1.26` (plus `mlx>=0.24` and `mlx-vlm` for Qwen4 integration tests and benchmarks)

## Build & Verify

```bash
# Build native dylib and binaries
cargo build --release

# Run Rust engine, F_NOCACHE I/O, and zero-copy Metal tests
cargo test --release

# Verify Python ctypes bridge
python3 python/test_bridge.py

# Verify Qwen4 MLX + Metal SSD unit tests (requires mlx and mlx-vlm)
.venv/bin/python python/test_qwen4_ssd.py
```

## Benchmarking Notes (24 GiB Macs)

- Never prefill 8K–100K prompts in a single forward call on 24 GiB machines; use chunked prefill (`chunk_size=512` or adaptive `256`/`128` beyond 65K) so activation buffers stay bounded.
- Use `--wired-limit-gib 16.0` (calling `mx.set_wired_limit(...)`) to prevent the macOS RAM compressor from paging out pageable MLX weights during long prefills.
- Always clean up temporary `.mflashkv` stores in `/tmp` on exit (`try...finally` + `engine.close()`).

## Code Style & Hygiene

- Keep public functions small and documented; keep `#pragma` / Objective-C++ Metal shim code warning-free under `-Wall -Wextra`.
- Do not commit `*_results.json` files, model caches, `.mflashkv` stores, or user-specific paths (`/Users/...`).
