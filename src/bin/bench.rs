use mflashkv_mac::cache::LruCachePlanner;
use mflashkv_mac::store::{
    block_head_tail_tags, DispatchMode, FdMode, MetalContext, MtlIoBackend, MutexThreadPoolPread,
    QosMode, ReadBackend, ReadReq, SharedMetalBuffer, SingleThreadPread, SpinLockFreePoolPread,
    SpinPoolConfig, TempStore, MAX_STORE_BYTES,
};
use mflashkv_mac::sys;
use std::path::PathBuf;
use std::time::Instant;

const PEAK_RSS_CAP_BYTES: u64 = 128 * 1024 * 1024; // 128 MiB hard RSS safety limit
const STORE_BYTES: u64 = MAX_STORE_BYTES; // 512 MiB
const SHARED_BUF_BYTES: usize = 8 * 1024 * 1024; // 8 MiB shared Metal buffer

struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
}

struct BenchStats {
    p50_us: f64,
    p90_us: f64,
    p99_us: f64,
    us_per_blk: f64,
    mb_s: f64,
    iops: f64,
    errors: u64,
}

fn check_safety(label: &str) {
    let rss = sys::peak_rss_bytes();
    assert!(
        rss <= PEAK_RSS_CAP_BYTES,
        "SAFETY STOP at {label}: peak RSS {:.2} MiB > 128 MiB cap",
        rss as f64 / (1024.0 * 1024.0)
    );
}

fn verify_cpu_tags(reqs: &[ReadReq], block_bytes: usize) -> u64 {
    let mut errs = 0u64;
    for r in reqs {
        let (exp_head, exp_tail) = block_head_tail_tags(r.block_id, block_bytes);
        let head = unsafe { (r.dst_ptr as *const u64).read_unaligned() };
        let tail = unsafe { (r.dst_ptr.add(block_bytes - 8) as *const u64).read_unaligned() };
        if head != exp_head || tail != exp_tail {
            errs += 1;
        }
    }
    errs
}

fn make_non_repeating_schedule(num_blocks: u64, total_needed: usize, seed: u64) -> Vec<u64> {
    let mut all: Vec<u64> = (0..num_blocks).collect();
    let mut rng = Rng(seed);
    let n = all.len();
    for i in (1..n).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        all.swap(i, j);
    }
    all.into_iter().take(total_needed).collect()
}

fn run_sync_bench<B: ReadBackend>(
    backend: &mut B,
    buf: &SharedMetalBuffer,
    num_blocks: u64,
    block_bytes: usize,
    batch_size: usize,
    warmup: usize,
    iters: usize,
    seed: u64,
    enforce_cold_ssd_cap: bool,
) -> BenchStats {
    assert!(batch_size * block_bytes <= buf.bytes);
    let total_needed = (warmup + iters) * batch_size;
    let schedule = if total_needed as u64 <= num_blocks {
        make_non_repeating_schedule(num_blocks, total_needed, seed)
    } else {
        let mut v = Vec::with_capacity(total_needed);
        let mut s = seed;
        while v.len() < total_needed {
            let chunk = make_non_repeating_schedule(
                num_blocks,
                (total_needed - v.len()).min(num_blocks as usize),
                s,
            );
            v.extend(chunk);
            s = s.wrapping_add(1);
        }
        v
    };

    let mut reqs = Vec::with_capacity(batch_size);
    let mut latencies_us = Vec::with_capacity(iters);
    let mut errors = 0u64;

    for iter in 0..(warmup + iters) {
        reqs.clear();
        let base = iter * batch_size;
        for k in 0..batch_size {
            let blk = schedule[base + k];
            let dst_off = (k * block_bytes) as u64;
            reqs.push(ReadReq {
                block_id: blk,
                dst_ptr: unsafe { buf.ptr.add(dst_off as usize) },
                dst_offset: dst_off,
            });
        }
        let t0 = Instant::now();
        backend.read_batch_sync(&reqs, block_bytes).expect("read_batch_sync failed");
        let dt_us = t0.elapsed().as_secs_f64() * 1e6;
        errors += verify_cpu_tags(&reqs, block_bytes);
        if iter >= warmup {
            latencies_us.push(dt_us);
        }
    }

    latencies_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p50 = latencies_us[latencies_us.len() / 2];
    let p90 = latencies_us[(latencies_us.len() * 90) / 100];
    let p99 = latencies_us[((latencies_us.len() * 99) / 100).min(latencies_us.len() - 1)];
    let us_per_blk = p50 / batch_size as f64;
    let bytes_per_batch = (batch_size * block_bytes) as f64;
    let mb_s = (bytes_per_batch / (1024.0 * 1024.0)) / (p50 / 1e6);
    let iops = (batch_size as f64) / (p50 / 1e6);

    if enforce_cold_ssd_cap && block_bytes <= 16384 {
        assert!(
            mb_s < 7500.0,
            "HONESTY AUDIT FAILED on {}: {:.1} MB/s > 7500 MB/s ceiling (unexpected page cache hit!)",
            backend.name(),
            mb_s
        );
    }

    BenchStats {
        p50_us: p50,
        p90_us: p90,
        p99_us: p99,
        us_per_blk,
        mb_s,
        iops,
        errors,
    }
}

fn print_row(label: &str, blk_kb: usize, batch: usize, s: &BenchStats) {
    println!(
        "{:<44} | {:>3}K | {:>3} | {:>8.1} | {:>8.1} | {:>8.1} | {:>7.2} | {:>8.1} | {:>8.0} | err={}",
        label, blk_kb, batch, s.p50_us, s.p90_us, s.p99_us, s.us_per_blk, s.mb_s, s.iops, s.errors
    );
}

fn header() {
    println!(
        "{:<44} | {:>4} | {:>3} | {:>8} | {:>8} | {:>8} | {:>7} | {:>8} | {:>8} | {}",
        "Backend", "Blk", "Bs", "P50(us)", "P90(us)", "P99(us)", "us/blk", "MB/s", "IOPS", "Verify"
    );
    println!("{}", "-".repeat(126));
}

fn calibrate_gpu_iters(metal: &MetalContext, target_us: f64) -> u32 {
    let mut lo = 100u32;
    let mut hi = 500_000u32;
    for _ in 0..5 {
        let tok = metal.submit_dummy_compute(5000).unwrap();
        let _ = metal.wait_dummy_compute(tok).unwrap();
    }
    let measure = |iters: u32| -> f64 {
        let mut samples = Vec::with_capacity(15);
        for _ in 0..15 {
            let t0 = Instant::now();
            let tok = metal.submit_dummy_compute(iters).unwrap();
            let _ = metal.wait_dummy_compute(tok).unwrap();
            samples.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
        samples[samples.len() / 2]
    };

    while measure(hi) < target_us && hi < 20_000_000 {
        hi *= 2;
    }
    for _ in 0..14 {
        let mid = lo + (hi - lo) / 2;
        if measure(mid) < target_us {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    hi
}

fn main() {
    let bench_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let free_gib = sys::free_disk_bytes(&bench_dir).unwrap() as f64 / (1024.0 * 1024.0 * 1024.0);
    println!("=== mflashkv-mac Cold-SSD Hillclimbing Benchmark ===");
    println!("Free disk: {:.2} GiB (safety floor: 20.00 GiB)", free_gib);
    println!(
        "Store cap: {:.0} MiB | Shared Metal buffer: {:.0} MiB | Peak RSS cap: 128 MiB",
        STORE_BYTES as f64 / (1024.0 * 1024.0),
        SHARED_BUF_BYTES as f64 / (1024.0 * 1024.0),
    );

    let metal = MetalContext::new().expect("MetalContext failed");
    println!("Metal GPU: {}", metal.device_name());
    let shared_buf = metal.alloc_shared(SHARED_BUF_BYTES).expect("alloc_shared failed");
    check_safety("init");

    // ========================================================================
    // ROUND 1: Baseline Comparison (Isolated Cold Stores)
    // ========================================================================
    println!("\n=== ROUND 1: Baseline Comparison (F_NOCACHE isolated from MTLIO) ===");
    header();
    {
        let store_nocache = TempStore::create_sharded(&bench_dir, "r1_nocache", STORE_BYTES, 1, 16384)
            .expect("TempStore creation failed");
        let mut b_single = SingleThreadPread::new(&store_nocache).unwrap();
        let mut b_mutex4 = MutexThreadPoolPread::new(&store_nocache, 4).unwrap();

        for &blk_bytes in &[4096usize, 16384, 32768] {
            let num_blks = store_nocache.num_blocks(blk_bytes);
            for &bs in &[1usize, 16, 32, 64] {
                let s1 = run_sync_bench(
                    &mut b_single, &shared_buf, num_blks, blk_bytes, bs, 20, 200, 101 + blk_bytes as u64, true,
                );
                print_row(&b_single.name(), blk_bytes / 1024, bs, &s1);
                assert_eq!(s1.errors, 0);

                let s2 = run_sync_bench(
                    &mut b_mutex4, &shared_buf, num_blks, blk_bytes, bs, 20, 200, 202 + blk_bytes as u64, true,
                );
                print_row(&b_mutex4.name(), blk_bytes / 1024, bs, &s2);
                assert_eq!(s2.errors, 0);
            }
            println!();
        }
    } // drop store_nocache before creating MTLIO store

    // Measure MTLIO(cbs=1) on its own fresh store per block size so each starts cold
    for &blk_bytes in &[4096usize, 16384, 32768] {
        let store_mio = TempStore::create_sharded(&bench_dir, "r1_mtlio", STORE_BYTES, 1, 16384).unwrap();
        let num_blks = store_mio.num_blocks(blk_bytes);
        let mut b_mtlio1 = MtlIoBackend::new(&metal, &store_mio, &shared_buf, 1).unwrap();
        for &bs in &[1usize, 16, 32, 64] {
            let s3 = run_sync_bench(
                &mut b_mtlio1, &shared_buf, num_blks, blk_bytes, bs, 20, 200, 303 + bs as u64, false,
            );
            print_row("MtlIO(cbs=1,cold-per-blk)", blk_bytes / 1024, bs, &s3);
            assert_eq!(s3.errors, 0);
        }
    }
    check_safety("round 1");

    // ========================================================================
    // ROUND 2: Cold-SSD Threading & Dispatch Latency Sweep (16 KiB)
    // ========================================================================
    println!("\n=== ROUND 2: Cold-SSD Thread Count & Spin-Wait Sweep (16 KiB, F_NOCACHE only) ===");
    header();
    let blk16 = 16384usize;
    let mut best_threads = 8usize;
    let mut best_p50_bs32 = f64::MAX;

    {
        let store_r2 = TempStore::create_sharded(&bench_dir, "r2_nocache", STORE_BYTES, 1, 16384).unwrap();
        let num16 = store_r2.num_blocks(blk16);

        for &t in &[2usize, 4, 8, 12, 16, 24, 32] {
            let mut mpool = MutexThreadPoolPread::new(&store_r2, t).unwrap();
            let sm = run_sync_bench(&mut mpool, &shared_buf, num16, blk16, 32, 20, 200, 400 + t as u64, true);
            print_row(&mpool.name(), 16, 32, &sm);
            assert_eq!(sm.errors, 0);
            drop(mpool);

            let mut spool = SpinLockFreePoolPread::new(
                &store_r2,
                SpinPoolConfig {
                    num_threads: t,
                    qos: QosMode::UserInteractive,
                    fd_mode: FdMode::SharedFd,
                    dispatch: DispatchMode::WorkStealing,
                    sort_by_offset: false,
                    spin_iters: 20_000,
                },
            )
            .unwrap();
            let ss32 = run_sync_bench(&mut spool, &shared_buf, num16, blk16, 32, 20, 200, 500 + t as u64, true);
            print_row(&format!("SpinPool(t={t},UI,Steal)"), 16, 32, &ss32);
            assert_eq!(ss32.errors, 0);
            if ss32.p50_us < best_p50_bs32 {
                best_p50_bs32 = ss32.p50_us;
                best_threads = t;
            }
            let ss64 = run_sync_bench(&mut spool, &shared_buf, num16, blk16, 64, 20, 200, 600 + t as u64, true);
            print_row(&format!("SpinPool(t={t},UI,Steal)"), 16, 64, &ss64);
            assert_eq!(ss64.errors, 0);
        }
        println!(
            "-> Cold-SSD winner thread count: t={} (P50={:.1} us at bs=32)",
            best_threads, best_p50_bs32
        );
    }
    check_safety("round 2");

    // ========================================================================
    // ROUND 3: QoS, Dispatch, FD Mode, Sorting, Sharding, & Cold MTLIO CBs
    // ========================================================================
    println!("\n=== ROUND 3: QoS, Dispatch, FD Mode, Sorting, Sharding, & Cold MTLIO (16 KiB) ===");
    header();

    let mut best_fd = FdMode::PerWorkerFd;
    let mut best_sort = false;
    let mut best_shards = 1usize;
    let mut best_r3_p50 = f64::MAX;

    {
        let store_r3 = TempStore::create_sharded(&bench_dir, "r3_nocache", STORE_BYTES, 1, 16384).unwrap();
        let num16 = store_r3.num_blocks(blk16);

        for &(qos, qname) in &[
            (QosMode::UserInteractive, "UI-Pcore"),
            (QosMode::Utility, "Util-Ecore"),
        ] {
            for &(disp, dname) in &[
                (DispatchMode::StaticChunks, "Static"),
                (DispatchMode::WorkStealing, "Steal"),
            ] {
                let mut p = SpinLockFreePoolPread::new(
                    &store_r3,
                    SpinPoolConfig {
                        num_threads: best_threads,
                        qos,
                        fd_mode: FdMode::SharedFd,
                        dispatch: disp,
                        sort_by_offset: false,
                        spin_iters: 20_000,
                    },
                )
                .unwrap();
                let s = run_sync_bench(&mut p, &shared_buf, num16, blk16, 32, 20, 200, 777, true);
                print_row(&format!("Spin(t={best_threads},{qname},{dname})"), 16, 32, &s);
                assert_eq!(s.errors, 0);
            }
        }

        for &(fd_mode, fname) in &[
            (FdMode::SharedFd, "SharedFD"),
            (FdMode::PerWorkerFd, "PerWorkerFD"),
        ] {
            for &sort_on in &[false, true] {
                let mut p = SpinLockFreePoolPread::new(
                    &store_r3,
                    SpinPoolConfig {
                        num_threads: best_threads,
                        qos: QosMode::UserInteractive,
                        fd_mode,
                        dispatch: DispatchMode::WorkStealing,
                        sort_by_offset: sort_on,
                        spin_iters: 20_000,
                    },
                )
                .unwrap();
                for &bs in &[16usize, 32, 64] {
                    let s = run_sync_bench(&mut p, &shared_buf, num16, blk16, bs, 20, 200, 888 + bs as u64, true);
                    print_row(&format!("Spin(t={best_threads},{fname},sort={sort_on})"), 16, bs, &s);
                    assert_eq!(s.errors, 0);
                    if bs == 32 && s.p50_us < best_r3_p50 {
                        best_r3_p50 = s.p50_us;
                        best_fd = fd_mode;
                        best_sort = sort_on;
                        best_shards = 1;
                    }
                }
            }
        }
    } // drop 1-file store before creating sharded stores

    for &shards in &[4usize, 8] {
        let sharded_store =
            TempStore::create_sharded(&bench_dir, "r3_shard", STORE_BYTES, shards, blk16)
                .expect("sharded TempStore creation failed");
        let mut p = SpinLockFreePoolPread::new(
            &sharded_store,
            SpinPoolConfig {
                num_threads: best_threads,
                qos: QosMode::UserInteractive,
                fd_mode: best_fd,
                dispatch: DispatchMode::WorkStealing,
                sort_by_offset: best_sort,
                spin_iters: 20_000,
            },
        )
        .unwrap();
        for &bs in &[16usize, 32, 64] {
            let s = run_sync_bench(
                &mut p,
                &shared_buf,
                sharded_store.num_blocks(blk16),
                blk16,
                bs,
                20,
                200,
                1100 + shards as u64 + bs as u64,
                true,
            );
            print_row(
                &format!("Spin(t={best_threads},shards={shards},sort={best_sort})"),
                16,
                bs,
                &s,
            );
            assert_eq!(s.errors, 0);
            if bs == 32 && s.p50_us < best_r3_p50 {
                best_r3_p50 = s.p50_us;
                best_shards = shards;
            }
        }
    }

    // Cold MTLIO(cbs=1,2,4,8) each on its own fresh 512 MiB store (to avoid OS page-cache carry-over)
    for &cbs in &[1u32, 2, 4, 8] {
        let store_mio = TempStore::create_sharded(&bench_dir, "r3_mtlio", STORE_BYTES, 1, 16384).unwrap();
        let num16 = store_mio.num_blocks(blk16);
        let mut mio = MtlIoBackend::new(&metal, &store_mio, &shared_buf, cbs).unwrap();
        for &bs in &[16usize, 32, 64] {
            let s = run_sync_bench(&mut mio, &shared_buf, num16, blk16, bs, 20, 200, 1200 + cbs as u64 + bs as u64, false);
            print_row(&format!("MtlIO(cbs={cbs},cold-store)"), 16, bs, &s);
            assert_eq!(s.errors, 0);
        }
    }

    println!(
        "-> Round 3 Winner: SpinPool(t={}, shards={}, {:?}, WorkStealing, sort={}) [P50={:.1} us at bs=32]",
        best_threads, best_shards, best_fd, best_sort, best_r3_p50
    );
    check_safety("round 3");

    // ========================================================================
    // ROUND 4: Live Metal GPU Compute Overlap & Qwen4 Sparse-Decode Simulation
    // ========================================================================
    println!("\n=== ROUND 4: Live Metal GPU Compute Overlap & Qwen4 Simulation (Cold F_NOCACHE) ===");
    let store_r4 =
        TempStore::create_sharded(&bench_dir, "r4_nocache", STORE_BYTES, best_shards, blk16).unwrap();
    let num16 = store_r4.num_blocks(blk16);

    let iters_500 = calibrate_gpu_iters(&metal, 500.0);
    let iters_1000 = calibrate_gpu_iters(&metal, 1000.0);
    let iters_2000 = calibrate_gpu_iters(&metal, 2000.0);
    println!(
        "Calibrated GPU compute kernels: 0.5ms={}, 1.0ms={}, 2.0ms={} FMA iters",
        iters_500, iters_1000, iters_2000
    );

    let mut winner = SpinLockFreePoolPread::new(
        &store_r4,
        SpinPoolConfig {
            num_threads: best_threads,
            qos: QosMode::UserInteractive,
            fd_mode: best_fd,
            dispatch: DispatchMode::WorkStealing,
            sort_by_offset: best_sort,
            spin_iters: 20_000,
        },
    )
    .unwrap();

    println!(
        "\n{:<20} | {:>5} | {:>9} | {:>9} | {:>9} | {:>9} | {:>8}",
        "Overlap Config", "Batch", "GPU-only", "SSD-only", "Combined", "Exposed", "Verify"
    );
    println!("{}", "-".repeat(86));

    for &(label, work_iters) in &[
        ("0.5ms Layer", iters_500),
        ("1.0ms Layer", iters_1000),
        ("2.0ms Layer", iters_2000),
    ] {
        for &bs in &[16usize, 32, 64] {
            let sched = make_non_repeating_schedule(num16, 120 * bs, 2026 + bs as u64);

            let mut gpu_only_samples = Vec::with_capacity(50);
            for _ in 0..50 {
                let t0 = Instant::now();
                let gtok = metal.submit_dummy_compute(work_iters).unwrap();
                let _ = metal.wait_dummy_compute(gtok).unwrap();
                gpu_only_samples.push(t0.elapsed().as_secs_f64() * 1e6);
            }
            gpu_only_samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let gpu_p50 = gpu_only_samples[gpu_only_samples.len() / 2];

            let mut combined_samples = Vec::with_capacity(100);
            let mut ssd_only_samples = Vec::with_capacity(100);
            let mut gpu_errs_total = 0u32;

            let mut reqs = Vec::with_capacity(bs);
            let mut dst_offs = Vec::with_capacity(bs);
            let mut exp_tags = Vec::with_capacity(bs * 2);

            for iter in 0..120usize {
                reqs.clear();
                dst_offs.clear();
                exp_tags.clear();
                for k in 0..bs {
                    let blk = sched[iter * bs + k];
                    let dst_off = (k * blk16) as u64;
                    reqs.push(ReadReq {
                        block_id: blk,
                        dst_ptr: unsafe { shared_buf.ptr.add(dst_off as usize) },
                        dst_offset: dst_off,
                    });
                    dst_offs.push(dst_off);
                    let (h, t) = block_head_tail_tags(blk, blk16);
                    exp_tags.push(h);
                    exp_tags.push(t);
                }

                let t_comb = Instant::now();
                let ssd_tok = winner.submit_async(&reqs, blk16);
                let g_tok = metal.submit_dummy_compute(work_iters).unwrap();
                let _ = metal.wait_dummy_compute(g_tok).unwrap();
                winner.finish(ssd_tok).unwrap();
                let comb_us = t_comb.elapsed().as_secs_f64() * 1e6;

                let errs = metal
                    .verify_kv_blocks_on_gpu(&shared_buf, &dst_offs, &exp_tags, blk16)
                    .unwrap();
                gpu_errs_total += errs;

                let t_ssd = Instant::now();
                winner.read_batch_sync(&reqs, blk16).unwrap();
                let ssd_us = t_ssd.elapsed().as_secs_f64() * 1e6;

                if iter >= 20 {
                    combined_samples.push(comb_us);
                    ssd_only_samples.push(ssd_us);
                }
            }

            combined_samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
            ssd_only_samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let comb_p50 = combined_samples[combined_samples.len() / 2];
            let ssd_p50 = ssd_only_samples[ssd_only_samples.len() / 2];
            let exposed_us = (comb_p50 - gpu_p50).max(0.0);
            println!(
                "{:<20} | {:>5} | {:>7.1}us | {:>7.1}us | {:>7.1}us | {:>7.1}us | gpu_err={}",
                label, bs, gpu_p50, ssd_p50, comb_p50, exposed_us, gpu_errs_total
            );
            assert_eq!(gpu_errs_total, 0);
        }
    }

    // 4B. Qwen4-35B-A3B Sparse Decode Simulation (512-slot = 8 MiB hot pool, 128 picks/step, ~90% reuse)
    println!("\n=== 4B. Qwen4-35B-A3B Sparse Decode Simulation (8 MiB hot pool, 128 picks/step, ~90% reuse) ===");
    let cache_slots = SHARED_BUF_BYTES / blk16; // 512 slots = 8 MiB
    let mut planner = LruCachePlanner::new(cache_slots);
    let mut rng = Rng(424242);

    let mut working_set: Vec<u64> = make_non_repeating_schedule(num16, 128, 7777);
    let warmup_plan = planner.plan_layer(&working_set).unwrap();
    let warm_reqs: Vec<ReadReq> = warmup_plan
        .misses
        .iter()
        .map(|&(blk, slot)| ReadReq {
            block_id: blk,
            dst_ptr: unsafe { shared_buf.ptr.add(slot as usize * blk16) },
            dst_offset: slot as u64 * blk16 as u64,
        })
        .collect();
    winner.read_batch_sync(&warm_reqs, blk16).unwrap();

    let sim_steps = 100usize;
    let mut total_hits = 0usize;
    let mut total_misses = 0usize;
    let mut step_comb_us = Vec::with_capacity(sim_steps);
    let mut step_gpu_wall_us = Vec::with_capacity(sim_steps);
    let mut step_gpu_hw_us = Vec::with_capacity(sim_steps);
    let mut gpu_sim_errs = 0u32;

    // Measure GPU-only wall-clock baseline for the 1.0ms layer
    for _ in 0..50 {
        let t0 = Instant::now();
        let g_tok = metal.submit_dummy_compute(iters_1000).unwrap();
        let gpu_ns = metal.wait_dummy_compute(g_tok).unwrap();
        step_gpu_wall_us.push(t0.elapsed().as_secs_f64() * 1e6);
        step_gpu_hw_us.push(gpu_ns as f64 / 1e3);
    }

    for _step in 0..sim_steps {
        for slot_ref in working_set.iter_mut() {
            if (rng.next_u64() % 100) < 10 {
                *slot_ref = rng.next_u64() % num16;
            }
        }
        let plan = planner.plan_layer(&working_set).unwrap();
        total_hits += plan.hits;
        total_misses += plan.misses.len();

        let mut reqs = Vec::with_capacity(plan.misses.len());
        let mut dst_offs = Vec::with_capacity(plan.misses.len());
        let mut exp_tags = Vec::with_capacity(plan.misses.len() * 2);
        for &(blk, slot) in &plan.misses {
            let dst_off = slot as u64 * blk16 as u64;
            reqs.push(ReadReq {
                block_id: blk,
                dst_ptr: unsafe { shared_buf.ptr.add(dst_off as usize) },
                dst_offset: dst_off,
            });
            dst_offs.push(dst_off);
            let (h, t) = block_head_tail_tags(blk, blk16);
            exp_tags.push(h);
            exp_tags.push(t);
        }

        let t0 = Instant::now();
        let ssd_tok = if !reqs.is_empty() {
            Some(winner.submit_async(&reqs, blk16))
        } else {
            None
        };
        let g_tok = metal.submit_dummy_compute(iters_1000).unwrap();
        let _gpu_ns = metal.wait_dummy_compute(g_tok).unwrap();
        if let Some(tok) = ssd_tok {
            winner.finish(tok).unwrap();
        }
        let dt_us = t0.elapsed().as_secs_f64() * 1e6;
        step_comb_us.push(dt_us);

        if !dst_offs.is_empty() {
            gpu_sim_errs += metal
                .verify_kv_blocks_on_gpu(&shared_buf, &dst_offs, &exp_tags, blk16)
                .unwrap();
        }
    }

    step_comb_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
    step_gpu_wall_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
    step_gpu_hw_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med_comb = step_comb_us[step_comb_us.len() / 2];
    let med_gpu_wall = step_gpu_wall_us[step_gpu_wall_us.len() / 2];
    let med_gpu_hw = step_gpu_hw_us[step_gpu_hw_us.len() / 2];
    let hit_rate = (total_hits as f64) / ((total_hits + total_misses) as f64) * 100.0;
    let avg_misses = total_misses as f64 / sim_steps as f64;
    let exposed_us = (med_comb - med_gpu_wall).max(0.0);
    let exposed_pct = (exposed_us / med_comb) * 100.0;

    println!(
        "Simulated 100 steps: hit_rate={:.2}% avg_misses={:.1}/step | GPU_wall_P50={:.1}us (GPU_hw={:.1}us) | Overlapped_step_P50={:.1}us | Exposed={:.1}us ({:.2}%) | gpu_err={}",
        hit_rate, avg_misses, med_gpu_wall, med_gpu_hw, med_comb, exposed_us, exposed_pct, gpu_sim_errs
    );
    assert_eq!(gpu_sim_errs, 0);

    drop(winner);
    drop(store_r4);
    check_safety("final");
    println!(
        "\n=== Safety Summary ===\nPeak process RSS: {:.2} MiB (cap: 128 MiB)\nFree disk after cleanup: {:.2} GiB",
        sys::peak_rss_bytes() as f64 / (1024.0 * 1024.0),
        sys::free_disk_bytes(&bench_dir).unwrap() as f64 / (1024.0 * 1024.0 * 1024.0),
    );
}
