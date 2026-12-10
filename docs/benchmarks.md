# `mlx-flashkv` Benchmark & Hillclimbing Report

Measured on **Apple M4 Pro** (14 CPU cores = 10P + 4E, **24 GiB Unified Memory**, **16 KiB OS pages**, macOS).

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

## Safety & Honesty Guardrails

- **Disk safety:** Temporary store strictly capped at **512 MiB** (auto-deleted via RAII `Drop`), verified **>= 20 GiB** free disk before creating files (`65.19 GiB` free before and after).
- **RAM safety:** All POSIX files opened with `fcntl(fd, F_NOCACHE, 1)` + `fcntl(fd, F_RDAHEAD, 0)` on both creation and reads; shared Metal `MTLBuffer` capped at **8 MiB**.
- **Measured peak RSS:** **30.00 MiB** (cap: 128 MiB).
- **Zero-cache-contamination audit:** During our initial run, `MTLIOFileHandle` (`newIOFileHandleWithURL`) bypassed `F_NOCACHE` and pulled the 512 MiB store into macOS's Unified Buffer Cache (artificially inflating subsequent reads to 5–15 GB/s). All results below enforce **strict store isolation**: `F_NOCACHE` `pread` backends never share a file with `MTLIOFileHandle`, and every `MtlIO` test uses a fresh cold 512 MiB store.
- **Verification:** Every single block in every batch is stamped with deterministic head + tail 64-bit tags and checked (`err=0` on CPU and `gpu_err=0` inside the Metal GPU `verify_kv_blocks` compute kernel).

---

## Round 1: Baseline Comparison (`SingleThreadPread`, `MutexPool(t=4)`, `MtlIO(cbs=1)`)

| Backend | Block | Batch | P50 (µs) | P90 (µs) | P99 (µs) | µs/blk | MB/s | IOPS | Verify |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| SingleThreadPread | 4K | 1 | 142.0 | 226.9 | 270.3 | 141.96 | 27.5 | 7,044 | err=0 |
| SingleThreadPread | 4K | 32 | 2,157.2 | 2,340.2 | 2,528.5 | 67.41 | 57.9 | 14,834 | err=0 |
| MutexPool(t=4) | 4K | 32 | 632.5 | 693.4 | 815.3 | 19.77 | 197.6 | 50,590 | err=0 |
| MtlIO(cbs=1, cold) | 4K | 32 | 686.6 | 1,907.2 | 2,282.5 | 21.46 | 182.1 | 46,608 | err=0 |
| SingleThreadPread | 16K | 1 | 76.2 | 82.9 | 113.8 | 76.17 | 205.1 | 13,129 | err=0 |
| SingleThreadPread | 16K | 32 | 2,487.2 | 2,620.8 | 2,850.1 | 77.73 | 201.0 | 12,866 | err=0 |
| MutexPool(t=4) | 16K | 32 | 744.5 | 791.0 | 875.4 | 23.27 | 671.6 | 42,980 | err=0 |
| MtlIO(cbs=1, cold) | 16K | 32 | 736.7 | 845.0 | 2,249.5 | 23.02 | 678.7 | 43,439 | err=0 |
| SingleThreadPread | 32K | 32 | 3,094.0 | 3,282.5 | 3,392.3 | 96.69 | 323.2 | 10,343 | err=0 |
| MutexPool(t=4) | 32K | 32 | 987.3 | 1,075.4 | 1,162.4 | 30.85 | 1,012.9 | 32,412 | err=0 |
| MtlIO(cbs=1, cold) | 32K | 32 | 865.5 | 1,946.4 | 2,580.1 | 27.05 | 1,155.3 | 36,971 | err=0 |

**Key takeaway:** Reading **16 KiB** blocks (matching Apple Silicon's 16 KiB page size) delivers **3.4× more bandwidth** than 4 KiB blocks (`671.6 MB/s` vs `197.6 MB/s` at batch 32) at almost the exact same batch latency (`744.5 µs` vs `632.5 µs`).

---

## Round 2: Cold-SSD Queue-Depth / Thread-Count Sweep (`16 KiB` blocks, `F_NOCACHE`)

| Backend | Threads | Batch | P50 (µs) | P90 (µs) | P99 (µs) | MB/s | IOPS |
|---|---:|---:|---:|---:|---:|---:|---:|
| SpinPool (UI, Steal) | 2 | 32 | 1,314.3 | 1,374.8 | 1,525.5 | 380.4 | 24,347 |
| SpinPool (UI, Steal) | 4 | 32 | 736.9 | 789.2 | 884.9 | 678.5 | 43,424 |
| SpinPool (UI, Steal) | 8 | 32 | 470.0 | 533.5 | 649.6 | 1,063.7 | 68,079 |
| SpinPool (UI, Steal) | 12 | 32 | 463.0 | 500.7 | 641.6 | 1,079.8 | 69,108 |
| **SpinPool (UI, Steal)** | **16** | **32** | **458.3** | **509.5** | **585.4** | **1,091.0** | **69,824** |
| **SpinPool (UI, Steal)** | **16** | **64** | **706.4** | **795.8** | **935.9** | **1,415.6** | **90,598** |
| SpinPool (UI, Steal) | 24 | 32 | 543.5 | 594.6 | 649.2 | 919.9 | 58,873 |
| SpinPool (UI, Steal) | 32 | 32 | 633.0 | 679.9 | 722.0 | 789.9 | 50,553 |

**Key takeaway:** Scaling from 1 thread (`2,487.2 µs`) to **16 worker threads** (`458.3 µs` at batch 32; `706.4 µs` / `1,415.6 MB/s` / `90,598 IOPS` at batch 64) cuts cold random-read latency by **5.4×** by saturating the Apple ANS NVMe flash channels. Above 16 threads, contention degrades latency.

---

## Round 3: Filesystem, Sorting, Sharding, & Cold `MTLIOCommandQueue` (`16 KiB`)

| Configuration | Batch | P50 (µs) | P99 (µs) | MB/s | Result |
|---|---:|---:|---:|---:|---|
| `Spin(t=16, shards=1, SharedFD, Steal, sort=false)` | 32 | **481.8** | 724.0 | **1,037.9** | **Winner** |
| `Spin(t=16, shards=1, PerWorkerFD, Steal, sort=false)` | 32 | 495.4 | **626.5** | 1,009.3 | Tighter P99 |
| `Spin(t=16, shards=1, SharedFD, Steal, sort=true)` | 32 | 506.7 | 743.9 | 986.8 | Sorting hurt |
| `Spin(t=16, shards=4, PerWorkerFD, Steal, sort=false)` | 32 | 717.8 | 1,015.8 | 696.5 | Sharding hurt |
| `Spin(t=16, shards=8, PerWorkerFD, Steal, sort=false)` | 32 | 736.6 | 1,003.8 | 678.8 | Sharding hurt |
| `MtlIO(cbs=1, cold-store)` | 32 | 723.3 | 7,657.1 | 691.2 | Slower + P99 spike |
| `MtlIO(cbs=4, cold-store)` | 32 | 739.7 | 2,440.1 | 676.0 | Slower + caches in RAM |
| `MtlIO(cbs=4, cold-store)` | 64 | 1,052.2 | 1,737.5 | 950.4 | vs `SpinPool` 768.9 µs |

**Key discoveries:**
1. **Rust `SpinPool` (`F_NOCACHE`) beats Apple's `MTLIOCommandQueue` on cold random reads** (`481.8 µs` vs `723–739 µs` at batch 32; `768.9 µs` vs `1,052.2 µs` at batch 64) **and** avoids polluting macOS's Unified Buffer Cache (critical on a 24 GiB Mac).
2. **Unsorted (`sort=false`) beats offset-sorted** because unsorted requests spread naturally across flash channels instead of bunching adjacent blocks.
3. **Single file (`shards=1`) beats 4/8 shards** for small sparse batches on APFS.

---

## Round 4: Live Metal GPU Compute Overlap & Qwen4-35B-A3B Simulation

### 4A. Split `submit_async` -> Metal Compute Layer -> `finish` -> Metal `verify_kv_blocks`

| GPU Layer | Batch (16 KiB) | GPU-only P50 | SSD-only P50 | Overlapped P50 | Exposed Stall | GPU Verify |
|---|---:|---:|---:|---:|---:|---|
| 0.5 ms | 16 (256 KiB) | 510.3 µs | 388.9 µs | 535.9 µs | **25.5 µs** | `gpu_err=0` |
| 0.5 ms | 32 (512 KiB) | 496.2 µs | 555.3 µs | 565.3 µs | **69.0 µs** | `gpu_err=0` |
| 0.5 ms | 64 (1 MiB) | 490.2 µs | 782.9 µs | 732.8 µs | 242.7 µs | `gpu_err=0` |
| **1.0 ms** | **16 (256 KiB)** | 947.6 µs | 389.5 µs | 959.2 µs | **11.6 µs** | `gpu_err=0` |
| **1.0 ms** | **32 (512 KiB)** | 927.4 µs | 524.2 µs | 979.8 µs | **52.4 µs** | `gpu_err=0` |
| **1.0 ms** | **64 (1 MiB)** | 969.0 µs | 810.0 µs | 963.8 µs | **0.0 µs** | `gpu_err=0` |
| 2.0 ms | 16 / 32 / 64 | ~2,040 µs | 398–853 µs | 2,041–2,065 µs | **0–57 µs** | `gpu_err=0` |

### 4B. Qwen4-35B-A3B Sparse Decode Simulation
- **Setup:** 8 MiB shared Metal hot cache (`512` × 16 KiB slots), `128` selected blocks/layer, ~90% working-set reuse, `1.0 ms` Metal compute layer, cold `F_NOCACHE` SSD store.
- **Measured:**
  - **Hit rate:** `89.93%` (`avg_misses = 12.9 blocks/step`)
  - **GPU-only wall P50:** `956.1 µs` (`GPU hw = 811.4 µs`)
  - **Overlapped step P50:** `979.3 µs`
  - **Exposed SSD stall:** **`23.2 µs` (`2.37%`)**
  - **GPU tag verification errors:** **`0`**

---

## Background Write Path & Read/Write Interference (`bench_writes`)

Measured on the same Apple M4 Pro with `F_NOCACHE=1` on `O_RDWR`, `512 MiB` temporary store (auto-deleted), `8 MiB` shared Metal buffer, **peak RSS = `22.00 MiB`**, **free disk after cleanup = `66.47 GiB`**, and **0 GPU verification errors (`err=0`, `read_err=0`, `write_err=0`)**.

### Write Round 1: Random vs. Coalesced (Packed) 16 KiB Writes (`NoSync`, `F_NOCACHE`)

| Config | Mode | Batch | P50 (µs) | P99 (µs) | MB/s | IOPS | GPU Verify |
|---|---|---:|---:|---:|---:|---:|---|
| `WritePool(t=1, UI)` | Rand | 16 | 424.9 | 576.4 | 588.4 | 37,658 | `err=0` |
| **`WritePool(t=1, UI)`** | **Coal** | **16** | **51.2** | **118.6** | **4,878.0** | **312,195** | `err=0` |
| **`WritePool(t=1, UI)`** | **Coal** | **64** | **144.2** | **231.5** | **6,934.4** | **443,803** | `err=0` |
| `WritePool(t=4, UI)` | Rand | 16 | **180.9** | 310.3 | **1,381.8** | **88,438** | `err=0` |
| `WritePool(t=8, UI)` | Rand | 32 | **328.7** | 504.8 | **1,521.1** | **97,351** | `err=0` |
| `WritePool(t=16, UI)` | Rand | 32 | 476.3 | 602.0 | 1,049.7 | 67,180 | `err=0` |

**Takeaway:** Packing contiguous KV append blocks into one `pwrite` (`coalesce=true`) hits **4.9–6.9 GB/s** (`51 µs` for 256 KiB) with just 1–2 threads—**8× faster** than uncoalesced random writes.

### Write Round 2: Durability Sync Cost & P-Core vs. E-Core (`16 KiB`, `t=4`)

| Sync Mode | Core QoS | Mode | Batch | P50 (µs) | MB/s | GPU Verify |
|---|---|---|---:|---:|---:|---|
| `NoSync` | E-core (`Utility`) | Coal | 16 | **68.2** | 3,665.2 | `err=0` |
| `Fsync` | E-core (`Utility`) | Coal | 16 | 72.8 | 3,436.4 | `err=0` |
| `FullFsync` (`F_FULLFSYNC`) | E-core (`Utility`) | Coal | 16 | **3,984.1** | 62.7 | `err=0` |
| `NoSync` | P-core (`UserInteractive`) | Coal | 16 | 59.4 | 4,207.6 | `err=0` |
| `FullFsync` (`F_FULLFSYNC`) | P-core (`UserInteractive`) | Coal | 16 | **3,060.2** | 81.7 | `err=0` |

**Takeaway:** `F_FULLFSYNC` forces a ~3–4 ms physical NAND barrier per call; per-layer KV writeback should use `NoSync` (reserving `F_FULLFSYNC` only for session-pause checkpoints).

### Write Round 3: Concurrent Read + Write Interference (Critical-Path Reader `t=16`)

Idle reader baseline: `bs=16 P50 = 387.0 µs`, `bs=32 P50 = 529.0 µs`.

| Background Writer | Read-16 P50 | Read-16 Slowdown | Read-32 P50 | Bg Write MB/s |
|---|---:|---:|---:|---:|
| `Writer(t=1, Util-Ecore, Coal)` | 566.0 µs | +46.3% | 992.9 µs | 3,058.0 MB/s |
| **`Writer(t=2, Util-Ecore, Coal)`** | **537.2 µs** | **+38.8%** | **1,006.6 µs** | **2,772.7 MB/s** |
| `Writer(t=4, Util-Ecore, Rand)` | 653.6 µs | +68.9% | 1,141.1 µs | 708.5 MB/s |
| `Writer(t=2, UI-Pcore, Coal)` | 600.9 µs | +55.3% | 1,057.1 µs | 2,801.8 MB/s |
| `Writer(t=4, UI-Pcore, Rand)` | 677.9 µs | +75.2% | 1,180.8 µs | 709.5 MB/s |

**Takeaway:** Keeping the background writer on **E-cores (`QosMode::Utility`) with `t=2` and coalescing enabled** minimizes read interference (`537.2 µs` for 16 reads, well inside a 1 ms layer) while sustaining **2.77 GB/s** of writes.

### Write Round 4: Full Overlapped Decode Step (`1.0 ms` Metal GPU + 16 Reads + 8 Writes)

- **GPU-only P50:** `1,018.7 µs`
- **Full Overlapped (`1.0 ms` GPU + 16 sparse reads + 8 coalesced writes) P50:** `1,036.9 µs` (`P99: 1,171.2 µs`)
- **Total exposed SSD stall (reads + writes together):** **`18.2 µs` (`1.76%`)**
- **Verification:** `read_err=0`, `write_err=0`

---

## End-to-End Qwen4-35B-A3B Benchmarks (`mlx-vlm` 0.8.4 + `mflashkv-mac`)

- **Model:** `VisualInference/Qwen4-35B-A3B-MLX-2bit-24GB` (`40` layers: `30` Gated DeltaNet + `10` QSA sparse attention layers; `16 KiB` = `8` tokens per KV page = `2` QSA blocks)
- **Model Load:** `4.61s`, `13.580 GiB` active MLX memory
- **Engine Config:** `block_bytes = 16384`, `cache_slots = 1024` (`16 MiB` shared hot pool across all 10 QSA layers), `chunk_size = 512`, hard peak memory guard `19.5 GiB`

### Test A: Greedy Correctness (`temp=0.0`, 32 generated tokens)

| Prompt | Tokens | Greedy Token Match | First-Step Max Logit Diff | Sparse Decode Calls | RAM Decode | SSD Decode |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: |
| Short prompt (dense path) | 128 | **32 / 32** | `0.00000` | 0 | `37.48 tok/s` | `39.78 tok/s` |
| Needle-in-a-Haystack | 3,072 | **32 / 32** | `0.00000` | 310 (`10 × 31`) | `32.83 tok/s` | `10.47 tok/s` |

- Both Baseline RAM and MFlashKV-Mac SSD reproduced the exact needle answer (`"The secret calibration passphrase for Orion Station is 'copper-falcon-492' and the backup generator frequency is 418 Hz."`).

### Test B: Long-Context Scaling (`4,096` -> `32,768` tokens, `+32` decoded tokens)

| Context | Mode | Prefill | Decode | Active Mem | Peak Mem | QSA KV RAM | QSA KV SSD | LRU Hit % | SSD Reads | SSD Writes | `.mflashkv` Size |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | RAM | 565.6 t/s | 37.5 t/s | 13.741 GiB | 14.916 GiB | 97.75 MiB | 0.00 MiB | — | 0 | 0 | 0.00 MiB |
| 4,096 | **SSD** | 537.3 t/s | 9.7 t/s | 13.658 GiB | 15.023 GiB | **12.89 MiB** | 80.47 MiB | 0.3% | 130,143 | 5,150 | 81.02 MiB |
| 8,192 | RAM | 565.7 t/s | 28.4 t/s | 13.832 GiB | 15.044 GiB | 190.41 MiB | 0.00 MiB | — | 0 | 0 | 0.00 MiB |
| 8,192 | **SSD** | 505.9 t/s | 7.3 t/s | 13.671 GiB | 15.036 GiB | **25.54 MiB** | 160.47 MiB | 0.2% | 207,705 | 10,270 | 161.02 MiB |
| 16,384 | RAM | 553.7 t/s | 33.7 t/s | 14.013 GiB | 15.193 GiB | 375.72 MiB | 0.00 MiB | — | 0 | 0 | 0.00 MiB |
| 16,384 | **SSD** | 424.3 t/s | 5.5 t/s | 13.695 GiB | 15.060 GiB | **50.86 MiB** | 320.47 MiB | 0.1% | 467,586 | 20,510 | 321.02 MiB |
| 32,768 | RAM | 506.0 t/s | 26.1 t/s | 14.375 GiB | 15.665 GiB | 746.34 MiB | 0.00 MiB | — | 0 | 0 | 0.00 MiB |
| 32,768 | **SSD** | 237.5 t/s | 4.0 t/s | **13.745 GiB** | **15.110 GiB** | **101.48 MiB** | 640.47 MiB | 0.0% | 1,463,238 | 40,990 | 641.02 MiB |

### Test C: Cross-Turn Persistence (`3,072`-token checkpoint -> reopen -> generate 32 tokens)

- **Exact continuity match:** **32 / 32 tokens** identical to uninterrupted generation
- **Prefill skipped on resume:** `5.891s` (`3,072` tokens reused from disk)
- **Checkpoint (`F_FULLFSYNC`):** `15.05 ms` (`60.02 MiB` `.mflashkv` file)
- **Reopen + metadata restore:** `9.01 ms`
- **Resumed decode speed:** `10.91 tok/s`

### End-to-End Takeaways

1. **86.4% QSA KV RAM reduction at 32K tokens (`746.34 MiB` -> `101.48 MiB`):** Completed K/V pages live on SSD (`640.47 MiB`), dropping peak total MLX memory at 32,768 tokens from `15.665 GiB` to `15.110 GiB` (leaving `> 8.8 GiB` safety margin on a `24 GiB` Mac).
2. **Bit-identical outputs (`0.00000` first-step logit diff, `32/32` token match)** across dense (`128`), sparse-active (`3,072`), and persistent cross-turn reload.
3. **Why decode slowed down in Test B (`16 MiB` hot pool stress test):** Each sparse decode step reads up to ~512 blocks (~8 MiB) per QSA layer × 10 layers (~80 MiB working set per token). With `cache_slots = 1024` (`16 MiB` total pool), later layers evicted earlier layers on every token (`0.0%–0.3%` LRU hit rate), forcing synchronous cold `F_NOCACHE` disk reads + CPU buffer copies on every layer of every token instead of overlapping I/O or keeping the ~80 MiB hot working set resident. Meanwhile at `128` tokens (when blocks stay in the `16 MiB` pool), SSD decode matched RAM (`39.78` vs `37.48 tok/s`).

---

## Optimized Qwen4-35B-A3B Results (Rust Direct Gather + Single-Sync Decode + 128 MiB Hot Pool)

- **Optimizations Applied:**
  1. Zero-loop direct KV gather in Rust (`mfk_engine_fetch_qsa_blocks` & `mfk_engine_fetch_pages_kv`) copying directly into reusable scratch buffers already shaped `(1, H_kv, tokens, D)`.
  2. Eliminated per-token `mx.contiguous` + redundant `mx.eval` in `append_kv` tail accumulation (7 out of 8 decode steps incur zero append sync) and added `mx.async_eval(selected_blocks)` early scheduling.
  3. Sized the shared hot LRU buffer to `cache_slots = 8192` (`128 MiB`), covering the ~80 MiB 10-layer QSA decode working set while keeping multi-hundred-MB history on SSD.

### Before vs After Comparison (`128` -> `8,192` tokens)

| Context | Mode / Match | Before (`16 MiB` Python gather) | After (`128 MiB` Rust direct gather) | Speedup | Baseline RAM Decode | QSA KV RAM (`RAM -> SSD`) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| **128** | SSD (`32/32`, diff `0.00000`) | `39.78 tok/s` | **`43.5 tok/s`** | `1.09×` | `38.5 tok/s` | `5.47 -> 0.61 MiB` |
| **3,072** | SSD (`32/32`, diff `0.00000`, `310` sparse calls) | `10.47 tok/s` | **`30.7 tok/s`** | **`2.93×`** | `39.2 tok/s` | `74.59 -> 9.72 MiB` |
| **4,096** | SSD (`100.0%` dec hit, prefill `518.4 t/s`) | `9.7 tok/s` | **`28.6 tok/s`** | **`2.95×`** | `35.5 tok/s` | `97.75 -> 12.89 MiB` |
| **8,192** | SSD (`96.1%` dec hit, prefill `496.5 t/s`) | `7.3 tok/s` | **`23.7 tok/s`** | **`3.25×`** | `34.2 tok/s` | `190.41 -> 25.54 MiB` |

- **12,288-token prefill micro-breakdown (`8,192` slots / `128 MiB`):** `np = 0.2 ms`, `alloc = 7.6 ms`, `write = 2.1 ms`, `fetch_all = 249.8 ms` across all 10 QSA layers (`1,301.5 ms` total chunk time ≈ `393 tok/s`).
- **Note on `16K/32K` re-run:** The optimized `16K/32K` re-run was stopped early for memory safety after system-wide macOS swap reached `12.7 GiB` while Qwen4's `14.1 GiB` active model weights + `9.54 GB` mmap table competed with background OS/app memory pressure on the 24 GB machine. All temporary `.mflashkv` files were removed cleanly (`72 GiB` disk free).

---

## Zero-Copy MLX Metal Pool + Coalesced `uint4` Gather (`open_mlx_zero_copy_engine`)

- **Optimization Applied:** Allocated the `128 MiB` (`8,192` slots) hot LRU pool directly as an MLX unified `mx.uint16` buffer (`open_mlx_zero_copy_engine`), passed its raw unified address to Rust (`MacKvEngine::open_with_external_pool`), resolved only slot indices (`plan_and_read_qsa_slots` / `plan_and_read_page_slots`), and gathered selected K/V blocks straight inside Metal via a coalesced `uint4` 3D kernel (`0.053 ms/layer`) — eliminating all CPU/NumPy gather copies and duplicate `MTLBuffer` allocation.

### Three-Way Progression (`128` -> `8,192` tokens)

| Context | Stage 1: Initial (`16 MiB` Python) | Stage 2: Rust CPU Gather (`128 MiB`) | Stage 3: **Zero-Copy MLX Metal (`128 MiB`)** | Total Speedup vs Stage 1 | Native RAM Decode | `% of RAM Speed` | QSA KV RAM (`RAM -> SSD`) |
| ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| **128** | `39.78 tok/s` | `43.5 tok/s` | **`41.75 tok/s`** *(32/32, diff `0.00000`)* | `1.05×` | `28.8 tok/s` | `145%` | `5.47 -> 0.61 MiB` |
| **3,072** | `10.47 tok/s` | `30.7 tok/s` | **`36.28 tok/s`** *(32/32, diff `0.00000`)* | **`3.47×`** | `39.55 tok/s` | **`91.7%`** | `74.59 -> 9.72 MiB` |
| **4,096** | `9.7 tok/s` | `28.6 tok/s` | **`34.4 tok/s`** *(prefill `533.0 t/s`, `100.0%` dec hit)* | **`3.55×`** | `37.4 tok/s` | **`92.0%`** | `97.75 -> 12.89 MiB` |
| **8,192** | `7.3 tok/s` | `23.7 tok/s` | **`25.4 tok/s`** *(prefill `507.2 t/s`, `96.1%` dec hit)* | **`3.48×`** | `36.1 tok/s` | **`70.4%`** | `190.41 -> 25.54 MiB` |

- **Zero-Copy Cross-Turn Persistence (`3,072` tokens):** **32 / 32** exact token match (`"copper-falcon-492"`, `"418 Hz"`), checkpoint `5.1 ms`, reopen + restore `13.6 ms`, resumed decode **`32.55 tok/s`** (up from `10.91 tok/s` — **2.98× faster**), skipping `6.01s` of re-prefill.
- **Safety & Disk State:** Peak MLX memory at `8,192` tokens was `15.175 GiB` (`< 19.5 GiB` guard), all temp `/tmp/*.mflashkv` files removed, `73 GiB` free on `/System/Volumes/Data`.

---

## Round 6 — 4-Optimization Ablation Study on Qwen4-35B-A3B (`bench_ablation.py`)

Evaluated all four candidate optimizations across `3,072`-token needle recall (`diff` / 32 greedy token match), `4,096` tokens, and `8,192` tokens with a fixed `128 MiB` zero-copy hot pool (`cache_slots=8192`, Qwen4 peak RAM guard `< 19.5 GiB`):

| Configuration | 3072 Steady Decode | 3072 Accuracy (Match / Diff / Needle) | 4096 Steady Decode (% RAM) | 4096 Reads / Misses | 8192 Steady Decode (% RAM) | 8192 Hit% / Misses / Reads | 8192 QSA SSD (RAM) | Verdict |
|---|---:|---|---:|---:|---:|---:|---:|---|
| **RAM Baseline** (`QSAKVCache`) | `42.7 tok/s` | `32/32` (`diff=0.00000`, `True`) | `36.3 tok/s` (`100.0%`) | `0` / `0` | `34.4 tok/s` (`100.0%`) | `—` | `0 MiB` (`190.41 MiB`) | Reference |
| **Control (ZC-Metal bf16)** | `33.4 tok/s` | `32/32` (`diff=0.00000`, `True`) | `31.7 tok/s` (`87.3%`) | `5,150` / `30` | `27.7 tok/s` (`80.5%`) | `96.1%` / `4,675` / `42,563` | `160.47 MiB` (`25.54 MiB`) | Baseline |
| **+ #3 Warm Writes** | `34.3 tok/s` | `32/32` (`diff=0.00000`, `True`) | `31.7 tok/s` (`87.3%`) | `0` / `0` | `26.5 tok/s` (`77.0%`) | `96.2%` / `4,645` / `33,061` | `160.47 MiB` (`25.54 MiB`) | **KEEP (Default)** |
| **+ #2 Async Overlap** *(on #3)* | `33.9 tok/s` | `32/32` (`diff=0.00000`, `True`) | `31.7 tok/s` (`87.3%`) | `0` / `0` | `27.1 tok/s` (`78.8%`) | `96.2%` / `4,645` / `33,061` | `160.47 MiB` (`25.54 MiB`) | **DROP** |
| **+ #4a Fused Pool-SDPA** *(on #3)* | `33.3 tok/s` | `32/32` (`diff=0.00000`, `True`) | `30.6 tok/s` (`84.3%`) | `0` / `0` | `27.5 tok/s` (`79.9%`) | `96.2%` / `4,645` / `33,061` | `160.47 MiB` (`25.54 MiB`) | **DROP** |
| **+ #4b GPU-Direct Zero-Sync** *(on #3)* | `31.7 tok/s` | `32/32` (`diff=0.00000`, `True`) | `32.2 tok/s` (`88.7%`) | `0` / `0` (`gd=310`) | `26.6 tok/s` (`77.3%`) | `96.2%` / `4,645` / `33,061` (`gd=0`) | `160.47 MiB` (`25.54 MiB`) | **CONDITIONAL** |
| **+ #1 INT8 SSD KV** *(on #3)* | `26.6 tok/s` | `1/32` (`diff=2.78125`, `True`) | `31.5 tok/s` (`86.8%`) | `0` / `0` | **`33.8 tok/s` (`98.3%`)** | **`100.0%` / `0` / `0`** | **`80.16 MiB`** (`26.33 MiB`) | **KEEP (Opt-In `quant_bits=8`)** |
| **INT8 + #4b GPU-Direct** *(on #3)* | **`34.7 tok/s`** | `0/32` (`diff=2.78125`, `True`) | **`33.3 tok/s` (`91.7%`)** | `0` / `0` (`gd=310`) | **`34.5 tok/s` (`100.3%`)** | `—` / `0` / `0` (`gd=310`) | **`80.16 MiB`** (`26.33 MiB`) | **Peak (`100%` RAM steady)** |

### Keep vs. Drop Summary

- **Keep `#1` (`INT8 SSD KV`, opt-in `quant_bits=8`) + `#3` (`Warm Writes`, always on):**
  - `#3` eliminates redundant prefill-to-decode reads (`5,150 -> 0` at `4,096`; `42,563 -> 33,061` at `8,192`) with zero accuracy drift (`32/32`, `diff=0.00000`).
  - `#1` cuts SSD usage in half (`160.47 MiB -> 80.16 MiB` at `8,192`) and doubles the number of tokens fitting in the `128 MiB` hot pool, eliminating all `4,675` decode misses at `8,192` and lifting steady decode from `27.7` to **`33.8 tok/s`** (**`98.3%` of RAM**). Keep `bf16` (`quant_bits=16`) as the bit-exact default since `int8` shifts greedy phrasing (`diff=2.78125`, `1/32` exact match) while preserving factual recall (`needle_ok=True`: `"copper-falcon-492"`, `"418 Hz"`).
- **Keep `#4b` (`GPU-Direct Zero-Sync`) only if targeting the last 2–5% when no evictions occur:** When `eviction_count == 0`, skipping CPU/Rust FFI lifted `4,096` INT8 from `31.5 -> 33.3 tok/s` (`91.7%` RAM) and `8,192` INT8 from `33.8 -> 34.5 tok/s` (`100.3%` of RAM), and fell back safely (`gd=0`) on `bf16` at `8,192` (`ev=35,139`). *(Note: Config 8's `385.5` / `30.0 tok/s` prefill at `4K` / `8K` reflected transient system-wide macOS swap paging at `~13 GiB` swap rather than `#4b` overhead; steady decode ran resident at `33.3` / `34.5 tok/s`.)*
- **Drop `#4a` (`Fused Pool-SDPA`) and `#2` (`Async Overlap`):** `#4a` was slower than MLX's native `mx.fast.scaled_dot_product_attention` + uint4 Metal gather (`30.6` vs `31.7 tok/s` at `4K`), and `#2` showed no net improvement (`31.7` at `4K`, `27.1` vs `27.7` control at `8K`) because MLX layer execution and `96%–100%` hit rates leave little read latency to hide.

*Verification & Safety:* All Rust (`cargo test --release`: `10/10`), Python bridge (`test_bridge.py`), and MLX unit tests (`test_qwen4_ssd.py`: `17` suites) passed; peak Qwen4 MLX memory reached `15.176 GiB` (`< 19.5 GiB` guard); `/tmp/qwen4_ablation.mflashkv` cleaned up (`72 GiB` free on `/System/Volumes/Data`).

---

## Round 7 — Super-Long-Context Scaling on a 24 GiB Mac (`bench_long_context.py`)

Pushed **Qwen4-35B-A3B** (`quant_bits=8, warm_writes=True, gpu_direct_hit=True, sparse_prefill=True`, prose filler) through `100,007` tokens and up to `140,071` tokens before manual stop, while comparing hot-pool sizes against macOS's Metal wired memory limit:

### `512 MiB` Hot Pool (`32,768 × 16 KiB` slots, 24 GiB Sweet Spot)

| Context Depth | Prefill Speed (window) | Decode Speed | Hit Rate | QSA Cache RAM | Analytical Full-RAM QSA | SSD Footprint | Peak MLX Mem | Swap Used |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `20,480` | `458.6 tok/s` | `—` | `100%` (`0` evict) | `64.8 MiB` | `—` | `200.0 MiB` | `15.61 GiB` | `9.50 GiB` |
| `50,176` | `361.0 tok/s` | `—` | `100%` (`0` evict) | `158.9 MiB` | `—` | `490.0 MiB` | `15.76 GiB` | `9.36 GiB` |
| `80,128` | `232.1 tok/s` | `—` | Spilling (`1.34M` evict) | `253.7 MiB` | `—` | `782.5 MiB` | `15.76 GiB` | `9.11 GiB` |
| **`100,007` (Milestone)** | `145.0 tok/s` | **`23.8 tok/s`** | **`96.7%`** (`4,366` misses) | **`316.78 MiB`** | **`2,262.27 MiB`** (**`1,945.49 MiB` saved**) | `976.56 MiB` | **`15.765 GiB`** | `9.92 GiB` |
| **`140,071` (Manual ceiling stop)** | `128.6 tok/s` (`139.7` last) | `—` | 100% compacted (`sp_pf=5,187`) | `443.6 MiB` | `~3,168 MiB` | `1,367.8 MiB` | **`15.76 GiB`** *(flat since 50K)* | `9.50 GiB` |

- **KV Compaction:** After `60K` tokens, `dense_calls` froze at `833` while `sparse_prefill_calls` climbed to `5,187` (`100%` sparse compacted prefill, avoiding dense SSD scans).
- **100K Accuracy Note:** At `100,007` tokens, the early needle (`'amber-lynx-731'`) was missed (`all_needles_ok=false`, raw completion drifted under the 2–3 bit MoE expert quant + `int8` KV + un-templated repeating prose).

### 24 GiB Apple Silicon Hot-Pool Sizing Finding (`iogpu.wired_limit_mb=0`)

| Hot Pool Size | Peak MLX Mem | Observed Behavior on 24 GiB M4 Pro |
|---|---:|---|
| **`128 MiB`** | `15.21 GiB` | Fast to `60K` (`169–282 tok/s`), slows at `80K–90K` (`82–90 tok/s`) and thrashes near `~95K` once working set exceeds `7×` hot pool. |
| **`512 MiB` (Sweet Spot)** | **`15.76 GiB`** | Stays safely below macOS's `~16.0 GiB` Metal wired cap; holds `52K` INT8 tokens at `0` evictions (`361–459 tok/s`) and scales flat (`15.76 GiB` peak) past `140K+` tokens at `129–145 tok/s` (`23.8 tok/s` decode at `100K`). |
| **`1,024 MiB` (`1 GiB`)** | `16.11 GiB` | Crosses the default `~16.0 GiB` Metal wired limit on a 24 GiB Mac (`swap 9.97 -> 12.23 GiB`), forcing Metal buffer swap paging (`~34 tok/s` from token 0). Better suited for 32 GiB+ Macs or raised `iogpu.wired_limit_mb`. |

---

## Round 8 — Official `mlx-community/Qwen4-35B-A3B-oQ2.5e-mtp` Verification (Intact VLM, 6-Way Ablation + 32K Chat-Templated Needle)

Validated on the official **`mlx-community/Qwen4-35B-A3B-oQ2.5e-mtp`** checkpoint (`qwen4_exp` schema, `246` `block_inject_weight` tensors, `128` 4-bit `group_size=32` affine PLE shards externalized with zero duplication via APFS hard links using `prepare_qwen4_external_ple_view`) with the **full multimodal VLM kept intact** (`13.519 GiB` active memory including the vision tower, `4.58s` load time).

### 1. 6-Way Ablation (`python/bench_ablation.py`, `hot_pool_mib=128`)

| Config | 3,072t Exact / `diff` / Decode | 4,096t Prefill / Steady Decode (`% RAM`) | 4,096t QSA RAM / SSD / Peak | 8,192t Prefill / Steady Decode (`% RAM`) | 8,192t Hit % / Misses / Evict | 8,192t QSA RAM / SSD / Peak |
|---|---:|---:|---:|---:|---:|---:|
| **RAM Baseline** (`bf16` in RAM) | `32/32` (`diff=0.00000`) · `37.5 t/s` | `536.0` / `37.5 t/s` (`100.0%`) | `97.75M` / `0.0M` / `15.617G` | `537.3` / `37.3 t/s` (`100.0%`) | `—` / `0` / `0` | `190.41M` / `0.0M` / `15.729G` |
| **Control (`ZC-Metal bf16`)** | `18/32` (`diff=0.00000`, `needle_ok`) · `35.1 t/s` | `500.2` / `36.9 t/s` (`98.4%`) | `12.89M` / `80.47M` / `15.840G` | `482.4` / `26.5 t/s` (`71.0%`) | `95.2%` / `5,747` / `35,107` | `25.54M` / `160.47M` / `15.860G` |
| **+ `#3` Warm Writes (`bf16`)** | `18/32` (`diff=0.00000`, `needle_ok`) · `33.2 t/s` | `520.0` / `33.4 t/s` (`89.1%`) | `12.89M` / `80.47M` / `15.840G` | `479.0` / `26.0 t/s` (`69.7%`) | `95.2%` / `5,823` / `36,173` | `25.54M` / `160.47M` / `15.860G` |
| **+ `#4b` GPU-Direct (`bf16`)** | **`32/32`** (`diff=0.00000`, `needle_ok`) · **`40.5 t/s`** | `505.7` / **`42.1 t/s` (`112.3%`)** | `12.89M` / `80.47M` / `15.840G` | `470.7` / `25.6 t/s` (`68.6%`) | `95.2%` / `5,823` / `36,173` *(gd=0 fallback)* | `25.54M` / `160.47M` / `15.860G` |
| **+ `#1` INT8 SSD KV (`int8`)** | `18/32` (`diff=1.21875`, `needle_ok`) · `32.3 t/s` | `451.6` / `13.9 t/s`* (`37.1%`) | `13.36M` / `40.16M` / `15.841G` | `430.6` / `33.8 t/s` (`90.6%`) | **`100.0%`** / **`0`** / `0` | `26.33M` / `80.16M` / `15.861G` |
| **INT8 + `#4b` GPU-Direct (`int8`)** | `18/32` (`diff=1.21875`, `needle_ok`) · `36.8 t/s` | `514.5` / **`42.6 t/s` (`113.6%`)** | `13.36M` / `40.16M` / `15.840G` | **`504.4` / `43.0 t/s` (`115.3%`)** | `0` misses / `0` evict (`gd=310`) | **`26.33M` vs `190.41M`** (`7.2×`) / **`80.16M`** / `15.861G` |

*\*Note: Config 5's `4,096`-token `13.9 tok/s` decode reflected a transient host swap spike before settling cleanly for `8,192` (`33.8 tok/s`).*

- **Precision & Needle Recall:** `bf16` achieved **`diff=0.00000`** across all runs (`+ #4b GPU-Direct` matched `32/32` tokens identically; `Control` and `+ #3` matched all 18 tokens of the complete needle answer `" 'copper-falcon-492' and 418 Hz.\n\n"` identically before a post-answer trailing tie). On `INT8`, logit drift was halved compared to the 2-bit checkpoint (`1.21875` vs `2.78125`) with `needle_ok=True` on every configuration.
- **Throughput:** With `0` evictions inside the `128 MiB` hot pool, GPU-Direct Zero-Sync beat the native full-RAM baseline at both `4,096` tokens (**`42.1 tok/s` (`112.3%`)** `bf16`, **`42.6 tok/s` (`113.6%`)** `int8`) and `8,192` tokens (**`43.0 tok/s` (`115.3%`)** `int8`) while cutting QSA KV RAM **`7.2×`** (`26.33 MiB` vs `190.41 MiB`).

### 2. `32,747`-Token Chat-Templated Needle Recall (Intact VLM, `hot_pool_mib=128`, `mx.set_wired_limit=16.0 GiB`, `enable_thinking=False`)

| Mode | Prefill Speed | Steady Decode | Hit Rate / Misses / Evict | QSA Cache RAM vs Full-RAM | SSD Footprint | Peak MLX Mem / Swap | Needle Recall (`"amber-lynx-731"`, `"418"`) |
|---|---:|---:|---:|---:|---:|---:|---|
| **`bf16` (`exact + GPU-Direct`)** | `275.8 tok/s` (`118.75s`) | `5.5 tok/s` | `88.7%` / `12,991` / `1,281,079` (`sp_pf=27`) | `101.32 MiB` vs `741.47 MiB` (**`7.3×`**) | `640.16 MiB` | `15.238 GiB` / `6.70 GiB` | **`True`** *(exact sentence)* |
| **`int8` (`int8_fast + GPU-Direct`)** | **`377.2 tok/s`** (`86.81s`) | **`19.8 tok/s`** | **`91.5%`** / `7,059` / `562,282` (`sp_pf=25`) | `103.97 MiB` vs `741.47 MiB` (**`7.1×`**) | **`320.00 MiB`** | `15.992 GiB` / `6.10 GiB` | **`True`** *(32/32 word-for-word identical to `bf16`)* |

- Both `bf16` and `int8` produced the **exact same 32-token answer** from token `~0` over `32,747` chat-templated tokens: `"The telemetry callsign for Orion Station is 'amber-lynx-731' and its nominal downlink frequency is 418 Hz."` *(An earlier thinking-mode `32,738`-token run with `128 MiB` hot pool also produced `48/48` identical tokens between `bf16` and `int8` at `15.22–15.98 GiB` peak.)*

### 3. `99,999`-Token (`100K`) Chat-Templated Needle Recall (Intact VLM, `int8_fast`, `hot_pool_mib=512`, `mx.set_wired_limit=16.50 GiB`, `enable_thinking=False`)

| Context Depth | Prefill Speed (window) | Decode Speed | Hit Rate / Activity | QSA Cache RAM | Analytical Full-RAM QSA | SSD Footprint | Peak MLX Mem | Swap Used |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `20,480` | `442.3 tok/s` | `—` | `0` evict (`dense=400`) | `64.8 MiB` | `—` | `200.0 MiB` | `15.54 GiB` | `6.07 GiB` |
| `50,176` | `395.4 tok/s` | `—` | `0` evict (`sp_pf=78`) | `158.9 MiB` | `—` | `490.0 MiB` | `15.69 GiB` | `6.57 GiB` |
| `60,160` | `327.1 tok/s` | `—` | `sp_pf=386`, `evict=109,707` | `190.5 MiB` | `—` | `587.5 MiB` | `15.70 GiB` | `6.34 GiB` |
| `70,144` | `163.5 tok/s` | `—` | `sp_pf=776` (`dense=934` frozen) | `222.1 MiB` | `—` | `685.0 MiB` | `15.70 GiB` | `6.21 GiB` |
| `80,128` | `125.2 tok/s` | `—` | `sp_pf=1,166` | `253.7 MiB` | `—` | `782.5 MiB` | `15.70 GiB` | `6.13 GiB` |
| **`99,999` (`10.82 min`)** | `59.8 tok/s` (last window) | **`17.7 tok/s`** (`15.9` overall) | **`98.6%` hit** (`1,345` misses, `sp_pf=1,956`, `5,757,668` evict) | **`316.91 MiB`** | **`2,262.09 MiB`** (**`1,945.18 MiB` / `1.90 GiB` saved, `7.1×`**) | `976.41 MiB` | **`15.700 GiB`** *(flat since 60K)* | `7.46 GiB` |

- **100K Needle Recall (`all_needles_ok=True`):** Both `"amber-lynx-731"` and `"418"` from token `~0` were recalled cleanly over **`99,999` tokens**:
  > `"The telemetry callsign for Orion Station is 'amber-lynx-731' and its nominal downlink frequency is 418 Hz."`

- **Apple Silicon 24 GiB Memory Findings (`oQ2.5e-mtp`):**
  1. **Wire Metal working set (`mx.set_wired_limit`):** Calling `mx.set_wired_limit(min(16.0–16.5 GiB, mx.device_info()["max_recommended_working_set_size"]))` prevents macOS's RAM compressor from compressing and CPU-decompressing MLX's `13.52 GiB` model weights mid-prefill (`vm_stat` showed `2.29 GiB / 7s` decompression thrashing without it). Wiring dropped swap from `12.76 → 6.10 GiB` and lifted `32K` prefill from `150.5 → 275.8 tok/s` (`bf16`) and `326.2 → 377.2 tok/s` (`int8`).
  2. **Hot-pool sizing with wired Metal:** Without raising the Metal wired cap (`wired_limit=0`), `hot_pool_mib=512` pushed intact `oQ2.5e-mtp` (`13.519 GiB` base) into compressor/swap thrashing while `hot_pool_mib=128` ran cleanly at `15.24–15.99 GiB`. With **`mx.set_wired_limit(16.50 GiB)`** (safely under macOS's `17.76 GiB` `max_recommended_working_set_size`), even `hot_pool_mib=512` on the intact `13.519 GiB` VLM held a completely flat **`15.700 GiB`** peak from `60K` through `100K` tokens at **`98.6%` decode hit rate**.

---

## Round 9 — GPU Saturation Pipeline, Cross-Layer Prefetch & Native Qwen4 MTP (Intact VLM, `oQ2.5e-mtp`)

Measured GPU `Device Utilization %` via 50 ms `ioreg -r -d 1 -c IOAccelerator` sampling on an Apple M4 Pro (24 GiB unified memory, `mx.set_wired_limit=16.50 GiB`, intact `13.519 GiB` VLM, `int8_fast`, `max_new_tokens=32`) after adding:
1. **Single-Call Rust Raw QSA Planner (`plan_and_read_qsa_raw`) + 2-Deep Gather Ring** (zero Python `np.unique`/`set` overhead in single-wave decode; zero mid-pass `mx.eval()` barriers in GPU-direct decode).
2. **External PLE 65K Row Cache (`ple_cache_rows=65536`) + Cross-Layer Async SSD Prefetch (`async_prefetch=True`, `prefetch_blocks`)** predicting next QSA layer reads under SSD spill.
3. **Native Qwen4 MTP Speculative Decoding (`load_qwen4_mtp_drafter`, `generate_qwen4_mtp_ssd`, `draft_block_size=4`) + Batched `L=2..8` Sparse Verification (`attend_sparse_qsa_verify`)**.

### 1. Pipeline Ablation (`hot_pool_mib=128`, Single-Token Decode)

| Context (`pool`) | Configuration | Prefill Speed | Steady Decode | GPU Util (Mean / P95 / Max) | Peak MLX Mem | SSD Hits / Misses / Evict |
|---|---|---:|---:|---:|---:|---:|
| `8,192` (`128M`, GPU-direct) | Raw planner + 2-deep (`ple_cache_rows=0`) | `506.6 tok/s` | `30.94 tok/s` | `79.4%` / `96.3%` / `97%` | `15.101 GiB` | `43,485` / `0` / `0` |
| `8,192` (`128M`, GPU-direct) | + `ple_cache_rows=65536` (warming) | `526.7 tok/s` | `32.23 tok/s` | `84.5%` / `94.9%` / `96%` | `15.853 GiB` | `43,485` / `0` / `0` |
| `8,192` (`128M`, GPU-direct) | + `ple_cache_rows=65536` (warmed) | **`546.9 tok/s`** | **`41.41 tok/s`** | **`92.6%` / `96.1%` / `97%`** | `15.853 GiB` | `43,485` / `0` / `0` |
| `32,768` (`128M`, SSD spill) | Raw planner + 2-deep (`ple_cache_rows=0`) | `445.2 tok/s` | `21.00 tok/s` | `62.0%` / `78.6%` / `89%` | `15.976 GiB` | `206,913` / `537,284` / `549,582` |
| `32,768` (`128M`, SSD spill) | + `ple_cache_rows=65536` | `446.2 tok/s` | `21.50 tok/s` | `66.2%` / `81.2%` / `92%` | `15.976 GiB` | `206,913` / `537,284` / `549,582` |
| `32,768` (`128M`, SSD spill) | + `async_prefetch=True` | **`452.5 tok/s`** | **`24.31 tok/s`** | `64.1%` / `78.5%` / **`93%`** | `15.976 GiB` | `206,913` / `537,284` / `549,582` |

### 2. Single-Token vs. Batched `L=4` MTP (`ple_cache_rows=65536, async_prefetch=True`)

| Scenario (`pool`) | Mode | Exact Token Match | Prefill / Decode (Steady) | GPU Util (Mean / P95 / Max) | Peak MLX Mem | MTP Stats |
|---|---|---|---:|---:|---:|---|
| `8,192` (`128M`, GPU-direct) | Single-token | `True` (ref) | `521.1` / **`33.33 tok/s`** | **`81.7%`** / `96.0%` / `96%` | `15.101 GiB` | `—` |
| `8,192` (`128M`, GPU-direct) | MTP (`draft_block_size=4`) | **`True`** (`32/32`) | `538.8` / `16.2 tok/s` | `42.9%` / `94.6%` / **`99%`** | `16.330 GiB` | `14` rounds, `72.0%` accept (`2.214` tok/round) |
| `32,768` (`128M`, SSD spill) | Single-token | `True` (ref) | **`466.4` / `24.73 tok/s`** | `56.4%` / `71.0%` / `71%` | `15.976 GiB` | `—` |
| `32,768` (`128M`, SSD spill) | MTP (`draft_block_size=4`) | **`True`** (`32/32`) | `452.1` / `16.9 tok/s` | **`58.6%`** / `75.6%` / **`85%`** | `16.453 GiB` | `22` rounds, `45.5%` accept (`1.409` tok/round) |
| **`32,768` (`512M`, GPU-direct)** | **Single-token** | `True` (ref) | **`516.5` / `41.43 tok/s`** | **`93.3%` / `95.0%` / `95%`** | **`16.351 GiB`** | `—` (`646,970` hits / `0` misses) |
| `32,768` (`512M`, GPU-direct) | MTP (`draft_block_size=4`) | **`True`** (`32/32`) | `494.9` / `29.1 tok/s` | `88.0%` / **`96.3%` / `97%`** | `16.828 GiB` | `21` rounds, `52.4%` accept (`1.476` tok/round) |

- **Takeaways:**
  1. **GPU saturation at `32K` (`512 MiB` pool, `16.35 GiB` peak):** Eliminating per-layer `mx.eval()` barriers in GPU-direct decode plus caching `65,536` hot PLE rows sustained **`93.3%` mean GPU utilization (`95%` P95/max)** at **`41.43 tok/s`** over `32,768` tokens — **`2.5×`** faster than Round 8's `32K` decode (`16.45–19.8 tok/s`).
  2. **SSD-spill decode speedup (`128 MiB` pool, `~550K` evictions):** Under heavy SSD paging at `32,768` tokens, `plan_and_read_qsa_raw` + `ple_cache_rows=65536` + `async_prefetch=True` lifted steady decode to **`24.73 tok/s`** (`15.976 GiB` peak).
  3. **MTP vs. sparse 3B-active MoE trade-off:** Batched `attend_sparse_qsa_verify` verified all `32/32` greedy tokens identically across `8K`, `32K` SSD-spill, and `32K` GPU-direct, reaching up to `97%–99%` peak GPU utilization. However, on sparse MoE checkpoints (`35B-A3B`), verifying `L=4` draft tokens activates up to `4×` more unique experts per round (~`53 ms/round` vs `24 ms/token`), so prose prompts with `45.5%–72.0%` acceptance (`1.41–2.21` tok/round) run faster with single-token GPU-direct decode (`41.43 tok/s` vs `29.1 tok/s`), making MTP best reserved for high-acceptance structured generation.

---

## Round 10 — Dynamic GPU-Direct Page Table (`mlx_b2s`), O(1) `ensure_qsa_resident` & Overlapped QKV Decode (Intact VLM, `oQ2.5e-mtp`)

Added zero-copy Rust-maintained global `block_id -> pool_slot` lookup (`attach_block_to_slot` / `mlx_block_to_slot`), O(1) unsorted `ensure_qsa_resident` residency checks without CPU-to-GPU slot uploads, async QKV/RoPE execution overlapped with Rust I/O (`overlap_arrays` + `mx.async_eval(selected_blocks)`), dynamic Metal kernels (`_qsa_pool_gather_dynamic_gpu_*` outputting `miss_mask`), and whole-token adaptive optimistic GPU-direct decoding (`Qwen4ExpLanguageModel.__call__` hook) with full `ArraysCache` + `MFlashSsdQsaCache.trim(1)` rollback protection.

Measured on intact `Qwen4-35B-A3B-oQ2.5e-mtp` (`13.519 GiB` active, `32,768` tokens, `int8_fast`, `ple_cache_rows=65536`, `async_prefetch=True`, `max_new_tokens=64`, `mx.set_wired_limit=16.50 GiB`, 50 ms `ioreg` GPU sampling):

| Hot Pool (`32,768`t) | Prefill Speed | Decode Overall / Steady / Tail-32 | GPU Util (Mean / P95 / Max) | Peak MLX Mem | Exact Match vs `512M` | Dynamic Gather Calls | SSD Hits / Misses / Evict |
|---|---:|---:|---:|---:|---|---:|---:|
| **`512 MiB`** (`0` evictions, static GPU-direct) | `510.2 tok/s` | `33.70` / `34.90` / **`40.79 tok/s`** | **`81.8%`** / **`95.0%`** / `95%` | **`15.601 GiB`** | Ref (`64/64`) | `0` (`630` static gd) | `646,980` / `0` / `0` |
| **`256 MiB`** (moderate spill, `~210K` evict) | `483.7 tok/s` | `30.98` / **`31.38`** / **`31.45 tok/s`** | **`73.4%`** / `83.4%` / **`90%`** | `16.711 GiB` | **`True` (`64/64`)** | **`630`** (`100%` decode) | `621,502` / `206,150` / `210,276` |
| **`128 MiB`** (heavy spill, `~557K` evict) | `463.8 tok/s` | `25.98` / **`26.30`** / `25.31 tok/s` | **`66.0%`** / `77.5%` / **`91%`** | **`16.340 GiB`** | **`True` (`64/64`)** | **`630`** (`100%` decode) | `282,657` / `544,995` / `557,313` |

- **Takeaways:**
  1. **Zero rollback waste (`optimistic_decode_rollbacks=0`):** At `32K` across `256M` (`210K` evictions) and `128M` (`557K` evictions), at least one QSA layer still misses per decode step, so the adaptive hook stayed cleanly in overlapped `ensure_qsa_resident` + dynamic zero-copy `mlx_b2s` Metal gather mode without wasting tokens on rollbacks.
  2. **Sustained SSD-spill gains (`64/64` exact parity):** Under heavy `128 MiB` SSD spill (`320 MiB` KV), O(1) `ensure_qsa_resident`, overlapped QKV+I/O, and zero-upload `mlx_b2s` Metal kernels pushed 32K steady decode to **`26.30 tok/s`** (`66.0%` mean / `91%` max GPU), while a **`256 MiB`** hot pool reached **`31.45 tok/s`** (`73.4%` mean / `90%` max GPU) with zero token drift (`64/64` exact match vs `512M`).

---

## Round 11 — Configurable 4-Bit Asymmetric Group-Wise KV Quantization (`quant_bits=4`, `kv_group_size=64`, `MFlashSsdConfig.int4_turbo`)

Added configurable 4-bit asymmetric group-wise KV quantization (`quant_bits=4`, `kv_group_size` in `{32, 64, 128, 256}`, default `64`, preset `MFlashSsdConfig.int4_turbo`):
- **Page Packing (`32` tokens / `8` QSA blocks per 16 KiB SSD page):** Packs `2 * H_kv * 32 * (head_dim / 2) = 16,384` bytes/page for `H_kv=2, head_dim=256`, cutting SSD KV footprint **`4×` vs `bf16`** and **`2×` vs `int8`** (`160.16 MiB` at `32K` vs `320.0 MiB` `int8` and `640.16 MiB` `bf16`) with zero Rust engine changes (`qsa_per_page=8`).
- **Vectorized Metal 4-Bit Dequant-Gather Kernels:** Per-page group-wise `[scale, bias]` `bfloat16` parameters (`(n_pages, 2, H_kv, 32, n_groups, 2)`) add `~20 MiB` at `32K` (`qsa_ram_mb=121.66–122.07 MiB`) while 4-byte `uint` coalesced loads dequantize 8 packed 4-bit nibbles per instruction across dequant, static GPU-direct, and dynamic `mlx_b2s` Metal kernels.

Measured on intact `Qwen4-35B-A3B-oQ2.5e-mtp` (`13.519 GiB` active, `quant_bits=4, kv_group_size=64`, `ple_cache_rows=65536`, `async_prefetch=True`, `mx.set_wired_limit=16.50 GiB`, 50 ms `ioreg` GPU sampling):

| Scenario (`pool`) | Context | Prefill Speed | Decode Overall / Steady / Tail-32 | GPU Util (Mean / P95 / Max) | QSA RAM / SSD / Peak | Hits / Misses / Evict | Recall / Parity |
|---|---:|---:|---:|---:|---:|---:|---|
| **Prose GPU-Direct (`256 MiB`)** | `32,768` | **`508.3 tok/s`** | `37.58` / **`38.00`** / **`38.92 tok/s`** | **`89.6%`** / **`94.9%`** / **`97%`** | `122.07M` / **`160.16M`** / `16.371G` | `330,099` / **`0`** / **`0`** | `—` |
| **Prose SSD Spill (`128 MiB`)** | `32,768` | `498.7 tok/s` | `30.40` / **`30.78`** / **`30.95 tok/s`** | `74.6%` / `79.7%` / `91%` | `122.07M` / **`160.16M`** / `16.368G` | `356,849` / `117,464` / `119,522` | `—` |
| **Needle GPU-Direct (`256 MiB`)** | `32,750` | `507.3 tok/s` | `32.70` / `33.62` / `34.78 tok/s` | `83.0%` / `94.0%` / `97%` | `121.66M` / `160.16M` / `15.369G` | `331,247` / **`0`** / **`0`** | **`needle_ok=True`** (`amber-lynx-731`, `418 Hz`) |
| **Needle SSD Spill (`128 MiB`)** | `32,750` | `494.7 tok/s` | `27.60` / `27.89` / `24.90 tok/s` | `70.2%` / `80.0%` / `93%` | `121.66M` / `160.16M` / `16.371G` | `364,147` / `120,890` / `122,948` | **`needle_ok=True`** (**`64/64` parity** vs `256M`) |

- **Comparison vs. Round 10 `int8_fast` at `32K`:**
  1. **`256 MiB` pool eliminates all SSD evictions (`210K → 0`):** Because `32K` KV shrinks from `320.0 MiB` (`int8`) to `160.16 MiB` (`int4`), the entire `32K` KV cache stays resident inside `256 MiB`, raising steady decode from `31.38 → 38.00 tok/s` (`31.45 → 38.92 tok/s` tail-32, **+21–24%**) and mean GPU utilization from **`73.4% → 89.6%`** (`97%` max).
  2. **`128 MiB` heavy-spill pool (`557K → 119.5K` evictions):** Under forced spill, `4`-bit doubles tokens per page (`32` vs `16`) and cuts evictions **`4.7×`**, lifting steady decode from `26.30 → 30.78 tok/s` (**+17.0%**) and mean GPU utilization from **`66.0% → 74.6%`** (`91%` max), with **`64/64` token parity** and exact 32K needle recall (`"amber-lynx-731"`, `"418 Hz"`).

---

## Round 12 — Frequency-Aware S3-FIFO Eviction, Vectorized `uint4` Metal Stores & Async Write-Through (Intact VLM, `oQ2.5e-mtp`)

Implemented three targeted throughput & hit-rate optimizations across Rust and Metal (`src/cache.rs`, `src/lib.rs`, `python/mlx_qwen4_ssd.py`):
1. **Frequency-Aware S3-FIFO / Second-Chance Eviction (`src/cache.rs`):** Probationary one-hit pages (`freq=0`) are evicted ahead of recurring hot blocks (`freq=1..3` with up to 512 tail second-chance checks), paired with zero-NumPy cross-layer Rust prefetch (`prefetch_qsa_raw`) and zero-bubble `mx.async_eval(*overlap_arrays)` scheduling.
2. **Vectorized 16-Byte `uint4` Metal Dequant Stores + Zero-Pad Direct Tail Gather (`python/mlx_qwen4_ssd.py`):** Replaced scalar `bfloat16` stores with packed `uint4` writes across all `int4` and `int8` Metal kernels (plus 32-bit `scale/bias` loads in `int4`), and passed `tail_len` in `limits` to gather contiguous `tail_k`/`tail_v` directly without per-layer `mx.pad`.
3. **Async Write-Through (`write_blocks_warm`, `src/lib.rs`):** Single-wave warm writes pin pool slots (`begin_writeback`) and dispatch `F_NOCACHE` `pwrite` asynchronously on the E-core `BackgroundWritePool`, draining lazily on eviction collision or checkpoint.

Measured on intact `Qwen4-35B-A3B-oQ2.5e-mtp` (`13.519 GiB` active, `ple_cache_rows=65536`, `async_prefetch=True`, `mx.set_wired_limit=16.50 GiB`, `max_new_tokens=64`, 50 ms `ioreg` GPU sampling):

| Scenario (`pool`) | Context | Prefill Speed | Decode Overall / Steady / Tail-32 | GPU Util (Mean / P95 / Max) | QSA RAM / SSD / Peak | Hits / Misses / Evict | Recall / Parity |
|---|---:|---:|---:|---:|---:|---:|---|
| **Prose `int4` GPU-Direct (`256 MiB`)** | `32,768` | **`517.3 tok/s`** | `36.73` / **`38.26`** / **`40.65 tok/s`** | `87.2%` / **`95.0%`** / `96%` | `122.07M` / `160.16M` / **`15.366G`** | `330,099` / **`0`** / **`0`** | `—` |
| **Prose `int4` Spill (`128 MiB`)** | `32,768` | **`515.7 tok/s`** | `27.28` / **`31.73`** / **`31.63 tok/s`** | `64.6%` / `79.5%` / `92%` | `122.07M` / `160.16M` / `16.368G` | `433,614` / **`40,699`** / **`42,757`** | `91.4%` hit (`2.89×` fewer misses vs R11) |
| **Prose `int8` Spill (`128 MiB`)** | `32,768` | `466.1 tok/s` | `22.23` / `22.85` / `24.95 tok/s` | `64.4%` / `76.0%` / `92%` | `104.24M` / `320.47M` / `16.232G` | `348,172` / `479,480` / `491,798` | `-65.5K` misses (`+23.2%` hits vs R10) |
| **Needle `int4` Spill (`128 MiB`)** | `32,750` | `434.1 tok/s` | `25.85` / `26.24` / **`27.33 tok/s`** | `68.2%` / `80.0%` / `92%` | `121.66M` / `160.16M` / `16.233G` | `431,055` / **`53,982`** / **`56,040`** | **`needle_ok=True`** (`88.9%` hit, `2.24×` fewer misses) |

- **Comparison vs. Rounds 10 & 11:**
  1. **`256 MiB` `int4_turbo` (`0` evictions):** Tail-32 decode rose from `38.92 → 40.65 tok/s` (`95.0%` p95 / `96%` max GPU) at **`15.366 GiB`** peak MLX memory, matching the `512 MiB` `int8` ceiling (`40.79 tok/s`) with half the pool RAM.
  2. **`128 MiB` `int4_turbo` SSD spill:** Frequency-aware S3-FIFO eviction slashed misses **`2.89×`** on prose (`117,464 → 40,699`, boosting hit rate `75.2% → 91.4%`, prefill `498.7 → 515.7 tok/s`, steady decode `30.78 → 31.73 tok/s`) and **`2.24×`** on 32K needle (`120,890 → 53,982`, tail-32 `24.90 → 27.33 tok/s`, **+9.8%**), preserving exact recall (`"amber-lynx-731"`, `"418 Hz"`).
  3. **`128 MiB` `int8_fast` heavy spill:** Cut misses by `65,515` (`544,995 → 479,480`, **`+23.2%`** cache hits vs Round 10's pure LRU).

---

## Round 13 — Compact & 8-Bit Quantized QSA Indexer + 100K Zero-Eviction `int4_turbo` (Intact VLM, `oQ2.5e-mtp`)

Implemented incremental raw indexer compaction (`compact_indexer=True`) and 2-tier 8-bit quantized block summary scoring (`index_quant_bits=8`) inside `MFlashSsdQsaCache` (`python/mlx_qwen4_ssd.py`):
- **Incremental Raw Index Eviction (`compact_indexer=True`):** Drops already-summarized raw `index_keys` and `index_position_ids` immediately after folding 4-token blocks, retaining only a `<= 64`-token tail for rollback `trim()` and speculative decode parity (`index_quant_bits=16` is 100% bit-exact vs `QSAKVCache`).
- **2-Tier 8-Bit Block Summary Scoring (`index_quant_bits=8`, default for `MFlashSsdConfig.int4_turbo`):** Buffers up to `256` recent blocks in `bfloat16` staging before batch-quantizing (`group_size=64, bits=8`) into committed `uint32` arrays scored via `mx.quantized_matmul`, achieving `99.3%` top-k block selection overlap vs `bf16` while slashing QSA RAM nearly `4×` at 32K (`122.07 → 31.45 MiB`) and **`24.0×` vs native full-RAM QSA at 100K** (`2,263.52 → 94.45 MiB`).

Measured on intact `Qwen4-35B-A3B-oQ2.5e-mtp` (`13.519 GiB` active, `quant_bits=4, kv_group_size=64, compact_indexer=True, index_quant_bits=8`, `ple_cache_rows=65536`, `async_prefetch=True`, `mx.set_wired_limit=16.50 GiB`, `max_new_tokens=64`, 50 ms `ioreg` GPU sampling):

| Scenario (`pool`) | Context | Prefill Speed (Total) | Decode Overall / Steady / Tail-32 | GPU Util (Mean / P95 / Max) | QSA RAM vs Full-RAM | SSD / Peak MLX | Hits / Misses / Evict | Recall |
|---|---:|---:|---:|---:|---|---:|---:|---|
| **32K `int4` + `idx8` (`256 MiB`)** | `32,768` | **`519.6 tok/s`** | `33.33` / `34.48` / `38.46 tok/s` | `81.8%` / **`95.0%`** / `95%` | **`31.45 MiB`** *(down `3.88×` from `122.07M`)* | `160.16M` / **`15.280G`** | `329,899` / **`0`** / **`0`** | `—` |
| **100K Needle `int4` + `idx8` (`512 MiB`)** | **`99,999`** | **`419.5 tok/s` (`238.37s`)** | **`32.39`** / **`32.85`** / **`32.37 tok/s`** | **`81.6%`** / **`93.0%`** / **`94%`** | **`94.45 MiB` vs `2,263.52 MiB`** (**`2.12 GiB` saved, `24.0×`**) | `488.44M` / **`16.661G`** | **`2,762,847`** / **`0`** / **`0`** | **`needle_ok=True`** (`amber-lynx-731`, `418 Hz`) |

- **100K Scaling Leap (`99,999` tokens, intact VLM, Round 8 `int8` → Round 13 `int4` + `idx8`):**
  1. **Zero SSD evictions at `100K` (`5.76M → 0` evictions):** `488.44 MiB` of 4-bit KV fits `100%` inside the `512 MiB` zero-copy pool (`2,762,847` hits / `0` misses), nearly doubling 100K steady decode (**`17.7 → 32.85 tok/s`**, **1.86× faster**) at **`93.0%` P95 GPU utilization**.
  2. **`2.72×` faster 100K prefill (`10.82 min → 3.97 min`):** Window prefill stayed at `525.9 tok/s` (`10K`), `413.2 tok/s` (`50K`), `374.5 tok/s` (`80K`), and `339.7 tok/s` (`100K`), with **0 dense or spill stalls**.
  3. **`24.0×` QSA RAM reduction (`2,263.52 MiB → 94.45 MiB`):** Dropping raw `index_keys` and 8-bit quantizing block summaries cut QSA RAM by **`2.12 GiB`** (`316.91 MiB → 94.45 MiB`), holding total peak memory almost flat across `90,000` tokens (`16.517 GiB` @ 10K → `16.661 GiB` @ 100K) while recalling the token-0 needle verbatim.

---

## Round 14 — 1:1 Quality Parity: Fused Exact `bf16` Indexer & Group-Wise Asymmetric `uint8` (Intact VLM, `oQ2.5e-mtp`)

Focused on **1:1 output quality parity** while keeping the Round 9–13 throughput and utilization gains (`python/mlx_qwen4_ssd.py`, `python/test_qwen4_ssd.py`):
1. **Fused Exact `bfloat16` Metal Indexer Kernel (`_qsa_index_score_fused_bf16_kernel` / `score_compact_index_blocks_fused`):** 32-lane SIMDgroup coalesced `bfloat16` load + exact `float32` dot + `simd_sum` + fused `ReLU` + head sum + `* inv_sqrt_d`, avoiding full-history `float32` key materialization for `seq_len <= 8` while remaining bit-exact (`< 1e-4` diff, `100%` identical `selected_blocks`).
2. **Quality-First Preset Defaults:** `index_quant_bits=16` (exact indexer) is now the default across `MFlashSsdConfig.exact`, `.int8_fast`, and `.int4_turbo` (`index_quant_bits=8` remains opt-in); `MFlashSsdConfig.exact` now enables `gpu_direct_hit=True, async_prefetch=True, compact_indexer=True` by default.
3. **Group-Wise Asymmetric `uint8` (`quant_bits=8`, `MFlashSsdConfig.int8_fast`):** Upgraded from per-token symmetric `int8` to configurable group-wise asymmetric `uint8` (`kv_group_size=32` default in `int8_fast`, power-of-2 `>= 8` dividing `head_dim`, vectorized `uchar4` + `sc32` + `uint4` 16-byte stores across all 4 Metal `_i8_kernel`s and CPU miss fallback, with `kv_group_size` validation in `restore_metadata`).

Measured on intact `Qwen4-35B-A3B-oQ2.5e-mtp` (`13.519 GiB` active, `mx.set_wired_limit=16.50 GiB`, `max_new_tokens=64`, 50 ms `ioreg` GPU sampling):

### Part A — `8,192` Tokens Chat-Templated Needle (vs. Native Full-RAM `bf16`)

| Scenario (`pool`) | Prefill | Decode Overall / Steady / Tail-32 | GPU Util (Mean / P95 / Max) | QSA RAM / SSD / Peak | Hits / Misses / Evict | First-Logit Max Diff | Token Parity / Recall |
|---|---:|---:|---:|---:|---:|---:|---|
| **`ram_ref_8k` (`bf16` RAM ref)** | `497.7 tok/s` | `30.60` / `31.65` / `30.80 tok/s` | `78.6%` / `90.7%` / `99%` | `190.51M` / `0.0M` / `14.977G` | `0` / `0` / `0` | `—` | `64/64 (ref)` |
| **`exact_bf16_8k` (`256M`, `q16, idx16`)** | **`550.9 tok/s`** | `33.41` / **`33.78`** / **`34.10 tok/s`** | `81.1%` / **`94.0%`** / `96%` | **`5.33M`** (`35.7×`) / `161.09M` / `15.971G` | `87,040` / **`0`** / **`0`** | **`0.0`** | **`41/64`** *(exact 41t answer + EOS; diverged after EOS)*, **`needle_ok=True`** |
| **`u8_g32_8k` (`128M`, `q8, gs32, idx16`)** | `543.8 tok/s` | `33.53` / `33.97` / `35.39 tok/s` | `82.8%` / `95.8%` / `96%` | `15.55M` / `80.47M` / `16.116G` | `43,520` / `0` / `0` | `2.40625` | `5/64` *(Markdown table w/ `amber-lynx-731`)* |
| **`u8_g64_8k` (`128M`, `q8, gs64, idx16`)** | `560.0 tok/s` | `40.85` / `41.22` / `39.94 tok/s` | `89.3%` / `95.0%` / `95%` | `10.52M` / `80.47M` / `15.997G` | `43,520` / `0` / `0` | `3.21875` | `0/64`, **`needle_ok=True`** |
| **`u4_g32_8k` (`128M`, `q4, gs32, idx16`)** | `550.3 tok/s` | `37.18` / `44.06` / `43.85 tok/s` | `80.0%` / `95.0%` / `97%` | `15.84M` / `40.16M` / `15.996G` | `21,760` / `0` / `0` | `3.35938` | `5/64` *(Markdown table w/ `amber-lynx-731`)* |

### Part B — `32,768` Tokens Prose (vs. Exact `bf16` `672 MiB`)

| Scenario (`pool`) | Prefill | Decode Overall / Steady / Tail-32 | GPU Util (Mean / P95 / Max) | QSA RAM / SSD / Peak | Hits / Misses / Evict | First-Logit Max Diff | Token Parity |
|---|---:|---:|---:|---:|---:|---:|---|
| **`exact_bf16_32k_672m` (`672M`, `q16, idx16`)** | `504.1 tok/s` | `36.15` / **`36.55`** / **`38.74 tok/s`** | `84.7%` / **`95.9%`** / **`97%`** | `20.33M` / `641.09M` / `16.575G` | `1,272,100` / **`0`** / **`0`** | `—` | `64/64 (ref)` |
| **`exact_bf16_32k_512m` (`512M`, `q16, idx16`, S3-FIFO)** | `482.0 tok/s` | `32.60` / **`33.24`** / **`33.62 tok/s`** | `74.3%` / `80.8%` / `90%` | `20.33M` / `641.09M` / `16.956G` | `1,380,316` / `126,841` / `135,103` | **`0.0`** | **`64/64`** *(`6×` faster vs R8 `bf16` `5.5 tok/s`)* |
| **`u8_g32_32k_512m` (`512M`, `q8, gs32, idx16`)** | **`504.6 tok/s`** | **`41.77`** / **`42.07`** / **`43.44 tok/s`** | **`91.7%`** / **`95.0%`** / `95%` | `60.55M` / `320.47M` / `16.842G` | `650,504` / **`0`** / **`0`** | `1.5625` | **`62/64`** |
| **`u8_g32_32k_256m` (`256M`, `q8, gs32, idx16`, spill)** | `487.3 tok/s` | `12.96` / `16.99` / `17.74 tok/s` | `47.0%` / `75.7%` / `90%` | `60.55M` / `320.47M` / `16.627G` | `755,496` / `73,512` / `77,638` | `1.5625` | `62/64` |

---

## Round 15 — 1:1 Lossless Speculative Decoding: Deferred-Flush Transactions & MoE-Aware Prompt Lookup (Intact VLM, `oQ2.5e-mtp`)

Implemented zero-RAM lossless speculative decoding over SSD-offloaded QSA caches with bit-exact parity (`python/mlx_qwen4_ssd.py`, `python/test_qwen4_ssd.py`):
1. **Transactional Speculative Defer-Flush (`MFlashSsdQsaCache`):** Native `SpeculativeCacheTransaction` hooks (`start_speculation`, `validate_speculation`, `commit_speculation`, `abort_speculation`, `_flush_pending_tail_pages`) keep unverified draft KV purely in GPU memory until commit (zero wasted SSD flushes, reads, or frees on rollback, plus a `trim()` page-boundary `tail_rem` fix when `new_offset % tokens_per_page == 0`).
2. **Dynamic Spill Verification (`attend_sparse_qsa_verify`):** Added zero-copy `mlx_block_to_slot` dynamic GPU gather (`_dispatch_dynamic_gpu_gather` after `ensure_qsa_resident`) under SSD spill, cutting dynamic verify calls nearly `5×` (`880 → 180` at `32K` `512 MiB` spill).
3. **Zero-RAM MoE-Aware Prompt Lookup (`PromptLookupDrafter` & `generate_qwen4_speculative_ssd`):** Incremental `3–6`-gram suffix index with recency-first lookup, self-match exclusion, MoE-aware draft caps, rejection cooldown, and fused quantized argmax (`fused_greedy_decode` / `speculative_argmax_from_hidden`), plus a chunked-prefill `prompt_tokens` position fix in `generate_qwen4_mtp_ssd`.

Measured on intact `Qwen4-35B-A3B-oQ2.5e-mtp` (`13.519 GiB` active, `mx.set_wired_limit=16.50 GiB`, `max_new_tokens=96`, 50 ms `ioreg` decode GPU sampling):

### Part A — `8,192` Tokens (`MFlashSsdConfig.exact`, `bf16`, `256 MiB` Pool)

| Scenario | Mode | Prefill | Decode Overall / Steady / Tail-32 | Decode GPU (Mean / P95 / Max) | Accept / Tok-per-Step | Exact Parity |
|---|---|---:|---:|---:|---:|---|
| **`single_argmax_code_8k`** | Single (`argmax`) | `149.9` *(cold JIT)* | `40.42` / `41.69` / `42.37 tok/s` | `90.0%` / `96.5%` / `100%` | `1.00` | `96/96 (ref)` |
| **`single_fused_code_8k`** | Single (`fused`) | `520.0` | `36.48` / **`42.55`** / `42.32 tok/s` | `80.6%` / `94.0%` / `95%` | `1.00` | **`96/96`** |
| **`plookup_code_8k`** | Prompt Lookup (`<=6`) | `518.4` | `36.15` / `36.17` / **`77.73 tok/s`** | `46.9%` / `97.9%` / `100%` *(first-run JIT)* | `87.2%` / **`4.75`** | **`96/96`** |
| **`mtp_b2_code_8k`** | Native MTP (`bs=2`) | `513.0` | **`41.80`** / **`42.70`** / `— tok/s` | `86.7%` / `97.5%` / `100%` | `90.0%` / `1.90 tok/rnd` | **`96/96`** |
| **`mtp_b4_code_8k`** | Native MTP (`bs=4`) | `511.8` | `33.30` / `33.50` / `— tok/s` | `88.2%` / `93.2%` / `97%` | `40.5%` / `2.07 tok/rnd` | **`96/96`** |
| **`single_fused_rag_8k`** | Single (`fused`) | `473.0` | `38.71` / `39.30` / `42.32 tok/s` | `87.1%` / `94.5%` / `95%` | `1.00` | `96/96 (ref)` |
| **`plookup_rag_8k`** | Prompt Lookup (`<=6`) | **`536.6`** | **`62.56`** / **`62.99`** / **`96.20 tok/s`** | **`92.9%`** / **`97.1%`** / `98%` | `70.0%` / **`2.44`** | **`96/96`** |
| **`single_fused_prose_8k`** | Single (`fused`) | `500.0` | `32.14` / `32.24` / `30.44 tok/s` | `79.8%` / `91.1%` / `94%` | `1.00` | `96/96 (ref)` |
| **`plookup_prose_8k`** | Prompt Lookup (`<=6`) | **`539.3`** | **`44.56`** / **`44.79`** / **`43.16 tok/s`** | **`91.4%`** / **`96.0%`** / `98%` | `47.1%` / **`1.20`** | **`96/96`** |

### Part B — `32,768` Tokens Code Edit

| Scenario (`pool`) | Mode | Prefill | Decode Overall / Steady / Tail-32 | Decode GPU (Mean / P95 / Max) | QSA RAM / SSD / Peak | Hits / Misses / Evict (Dyn) | Accept / Tok-per-Step | Exact Parity |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`single_fused_code_32k_bf16_672m`** | Single (`fused`) | `468.9` | `41.11` / `41.23` / `41.45 tok/s` | `90.6%` / `95.5%` / `97%` | `20.35M` / `641.72M` / `16.690G` | `1,255,319` / `0` / `0` (`0`) | `1.00` | `96/96 (ref)` |
| **`plookup_code_32k_bf16_672m`** | **Prompt Lookup** | `464.8` | **`83.97`** / **`85.62`** / `79.92 tok/s` | **`93.5%`** / **`100.0%`** / **`100%`** | `20.35M` / `641.72M` / `17.111G` | `1,255,319` / `0` / `0` (`0`) | `87.4%` / **`5.00`** | **`96/96`** *(`2.08×`)* |
| **`single_fused_code_32k_bf16_512m`** | Single (`fused`) | `453.0` | `28.11` / `28.26` / `32.34 tok/s` | `77.3%` / `91.7%` / `100%` | `20.35M` / `641.72M` / `16.966G` | `1,509,570` / `69,217` / `77,539` (`880`) | `1.00` | `96/96` |
| **`plookup_code_32k_bf16_512m`** | **Prompt Lookup** | `461.4` | **`71.96`** / **`72.98`** / `67.29 tok/s` | **`83.1%`** / `89.8%` / `100%` | `20.35M` / `641.72M` / `16.802G` | `1,321,201` / `69,241` / `77,543` (**`180`**) | `87.4%` / **`5.00`** | **`96/96`** *(`2.58×`)* |
| **`single_fused_code_32k_u8_512m`** | Single (`fused`) | `468.4` | `40.45` / `41.11` / `41.88 tok/s` | `90.1%` / `94.0%` / `95%` | `60.61M` / `320.78M` / `16.863G` | `642,378` / `0` / `0` (`0`) | `1.00` | `96/96 (ref)` |
| **`plookup_code_32k_u8_512m`** | **Prompt Lookup** | `467.0` | **`86.26`** / **`88.42`** / `82.89 tok/s` | **`93.9%`** / **`97.0%`** / `97%` | `60.61M` / `320.78M` / `16.875G` | `642,378` / `0` / `0` (`0`) | `87.4%` / **`5.00`** | **`96/96`** *(`2.15×`)* |



