use mflashkv_mac::store::{
    BackgroundWritePool, DispatchMode, FdMode, MetalContext, QosMode, ReadBackend, ReadReq,
    SharedMetalBuffer, SpinLockFreePoolPread, SpinPoolConfig, TempStore, WritePoolConfig,
    WriteReq, WriteSyncMode, MAX_STORE_BYTES,
};
use mflashkv_mac::sys;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

const PEAK_RSS_CAP_BYTES: u64 = 128 * 1024 * 1024;
const STORE_BYTES: u64 = MAX_STORE_BYTES; // 512 MiB
const SHARED_BUF_BYTES: usize = 8 * 1024 * 1024; // 8 MiB
const BLK_BYTES: usize = 16384; // 16 KiB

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

struct WriteStats {
    p50_us: f64,
    p90_us: f64,
    p99_us: f64,
    us_per_blk: f64,
    mb_s: f64,
    iops: f64,
}

fn check_safety(label: &str) {
    let rss = sys::peak_rss_bytes();
    assert!(
        rss <= PEAK_RSS_CAP_BYTES,
        "SAFETY STOP at {label}: peak RSS {:.2} MiB > 128 MiB cap",
        rss as f64 / (1024.0 * 1024.0)
    );
}

#[inline]
fn custom_write_tags(seed: u64, blk: u64) -> (u64, u64) {
    let h = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ blk.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let t = h ^ 0xCAFE_BABE_DEAD_BEEF;
    (h | 1, t | 1)
}

fn stamp_write_slots(buf: &SharedMetalBuffer, base_slot: usize, blks: &[u64], seed: u64) {
    for (i, &blk) in blks.iter().enumerate() {
        let off = (base_slot + i) * BLK_BYTES;
        let (h, t) = custom_write_tags(seed, blk);
        unsafe {
            let p = buf.ptr.add(off);
            (p as *mut u64).write_unaligned(h);
            (p.add(BLK_BYTES - 8) as *mut u64).write_unaligned(t);
        }
    }
}

fn verify_written_on_gpu(
    metal: &MetalContext,
    reader: &mut SpinLockFreePoolPread,
    buf: &SharedMetalBuffer,
    read_base_slot: usize,
    blks: &[u64],
    seed: u64,
) -> u32 {
    let mut rreqs = Vec::with_capacity(blks.len());
    let mut dst_offs = Vec::with_capacity(blks.len());
    let mut exp_tags = Vec::with_capacity(blks.len() * 2);
    for (i, &blk) in blks.iter().enumerate() {
        let off = ((read_base_slot + i) * BLK_BYTES) as u64;
        rreqs.push(ReadReq {
            block_id: blk,
            dst_ptr: unsafe { buf.ptr.add(off as usize) },
            dst_offset: off,
        });
        dst_offs.push(off);
        let (h, t) = custom_write_tags(seed, blk);
        exp_tags.push(h);
        exp_tags.push(t);
    }
    reader.read_batch_sync(&rreqs, BLK_BYTES).unwrap();
    metal
        .verify_kv_blocks_on_gpu(buf, &dst_offs, &exp_tags, BLK_BYTES)
        .unwrap()
}

fn bench_write_config(
    writer: &mut BackgroundWritePool,
    verifier_reader: &mut SpinLockFreePoolPread,
    metal: &MetalContext,
    buf: &SharedMetalBuffer,
    write_base: u64,
    write_span: u64,
    batch_size: usize,
    coalesced: bool,
    warmup: usize,
    iters: usize,
    seed: u64,
) -> (WriteStats, u32) {
    let mut rng = Rng(seed);
    let mut blks = vec![0u64; batch_size];
    let mut wreqs = Vec::with_capacity(batch_size);
    let mut latencies_us = Vec::with_capacity(iters);

    // Pre-fill write slots 0..batch_size with non-zero bytes
    unsafe {
        std::ptr::write_bytes(buf.ptr, 0xA5u8, batch_size * BLK_BYTES);
    }

    let mut last_seed = seed;
    for iter in 0..(warmup + iters) {
        let iter_seed = seed.wrapping_add(iter as u64 * 17 + 1);
        if coalesced {
            let max_start = write_span - batch_size as u64;
            let start = write_base + (rng.next_u64() % max_start);
            for k in 0..batch_size {
                blks[k] = start + k as u64;
            }
        } else {
            for k in 0..batch_size {
                blks[k] = write_base + (rng.next_u64() % write_span);
            }
        }
        stamp_write_slots(buf, 0, &blks, iter_seed);
        wreqs.clear();
        for (k, &blk) in blks.iter().enumerate() {
            wreqs.push(WriteReq {
                block_id: blk,
                src_ptr: unsafe { buf.ptr.add(k * BLK_BYTES) as *const u8 },
            });
        }

        let t0 = Instant::now();
        writer.write_batch_sync(&wreqs, BLK_BYTES).unwrap();
        let dt_us = t0.elapsed().as_secs_f64() * 1e6;
        if iter >= warmup {
            latencies_us.push(dt_us);
        }
        last_seed = iter_seed;
    }

    let gpu_errs = if coalesced {
        verify_written_on_gpu(metal, verifier_reader, buf, 128, &blks, last_seed)
    } else {
        let mut uniq_blks = Vec::with_capacity(batch_size);
        for k in 0..batch_size {
            uniq_blks.push(write_base + ((seed + k as u64 * 97) % write_span));
        }
        stamp_write_slots(buf, 0, &uniq_blks, last_seed + 999);
        wreqs.clear();
        for (k, &blk) in uniq_blks.iter().enumerate() {
            wreqs.push(WriteReq {
                block_id: blk,
                src_ptr: unsafe { buf.ptr.add(k * BLK_BYTES) as *const u8 },
            });
        }
        writer.write_batch_sync(&wreqs, BLK_BYTES).unwrap();
        verify_written_on_gpu(metal, verifier_reader, buf, 128, &uniq_blks, last_seed + 999)
    };

    latencies_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p50 = latencies_us[latencies_us.len() / 2];
    let p90 = latencies_us[(latencies_us.len() * 90) / 100];
    let p99 = latencies_us[((latencies_us.len() * 99) / 100).min(latencies_us.len() - 1)];
    let us_per_blk = p50 / batch_size as f64;
    let bytes = (batch_size * BLK_BYTES) as f64;
    let mb_s = (bytes / (1024.0 * 1024.0)) / (p50 / 1e6);
    let iops = (batch_size as f64) / (p50 / 1e6);

    (
        WriteStats {
            p50_us: p50,
            p90_us: p90,
            p99_us: p99,
            us_per_blk,
            mb_s,
            iops,
        },
        gpu_errs,
    )
}

fn measure_reader_latencies(
    reader: &mut SpinLockFreePoolPread,
    buf: &SharedMetalBuffer,
    read_slot_base: usize,
    read_blk_limit: u64,
    bs: usize,
    iters: usize,
    seed: u64,
) -> (f64, f64, f64) {
    let mut rng = Rng(seed);
    let mut reqs = Vec::with_capacity(bs);
    let mut lats = Vec::with_capacity(iters);

    for iter in 0..(20 + iters) {
        reqs.clear();
        for k in 0..bs {
            let blk = rng.next_u64() % read_blk_limit;
            let off = ((read_slot_base + k) * BLK_BYTES) as u64;
            reqs.push(ReadReq {
                block_id: blk,
                dst_ptr: unsafe { buf.ptr.add(off as usize) },
                dst_offset: off,
            });
        }
        let t0 = Instant::now();
        reader.read_batch_sync(&reqs, BLK_BYTES).unwrap();
        let dt = t0.elapsed().as_secs_f64() * 1e6;
        if iter >= 20 {
            lats.push(dt);
        }
    }
    lats.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p50 = lats[lats.len() / 2];
    let p90 = lats[(lats.len() * 90) / 100];
    let p99 = lats[((lats.len() * 99) / 100).min(lats.len() - 1)];
    (p50, p90, p99)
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
    println!("=== mflashkv-mac Background Write Hillclimbing Benchmark ===");
    println!("Free disk: {:.2} GiB (safety floor: 20.00 GiB)", free_gib);

    let metal = MetalContext::new().expect("MetalContext failed");
    let shared_buf = metal.alloc_shared(SHARED_BUF_BYTES).expect("alloc_shared failed");
    check_safety("init");

    let store = TempStore::create_sharded(&bench_dir, "wbench_store", STORE_BYTES, 1, BLK_BYTES)
        .expect("TempStore creation failed");
    let num16 = store.num_blocks(BLK_BYTES);
    let read_limit = num16 / 2;
    let write_base = num16 / 2;
    let write_span = num16 - write_base;

    let mut reader = SpinLockFreePoolPread::new(
        &store,
        SpinPoolConfig {
            num_threads: 16,
            qos: QosMode::UserInteractive,
            fd_mode: FdMode::PerWorkerFd,
            dispatch: DispatchMode::WorkStealing,
            sort_by_offset: false,
            spin_iters: 20_000,
        },
    )
    .unwrap();

    // ========================================================================
    // ROUND 1: Write Throughput & Latency Sweep (Random vs Coalesced, t=1..16)
    // ========================================================================
    println!("\n=== ROUND 1: Write Throughput & Latency (16 KiB, NoSync, F_NOCACHE) ===");
    println!(
        "{:<36} | {:>4} | {:>3} | {:>8} | {:>8} | {:>8} | {:>7} | {:>8} | {:>8} | {}",
        "Write Config", "Mode", "Bs", "P50(us)", "P90(us)", "P99(us)", "us/blk", "MB/s", "IOPS", "GPU"
    );
    println!("{}", "-".repeat(118));

    for &t in &[1usize, 2, 4, 8, 16] {
        for &coalesced in &[false, true] {
            let mut w = BackgroundWritePool::new(
                &store,
                WritePoolConfig {
                    num_threads: t,
                    qos: QosMode::UserInteractive,
                    sync_mode: WriteSyncMode::NoSync,
                    coalesce_contiguous: coalesced,
                    spin_iters: 10_000,
                },
            )
            .unwrap();
            let mode = if coalesced { "Coal" } else { "Rand" };
            for &bs in &[1usize, 16, 32, 64] {
                if coalesced && bs == 1 {
                    continue;
                }
                let (s, errs) = bench_write_config(
                    &mut w,
                    &mut reader,
                    &metal,
                    &shared_buf,
                    write_base,
                    write_span,
                    bs,
                    coalesced,
                    20,
                    200,
                    1000 + t as u64 * 100 + bs as u64,
                );
                println!(
                    "{:<36} | {:>4} | {:>3} | {:>8.1} | {:>8.1} | {:>8.1} | {:>7.2} | {:>8.1} | {:>8.0} | err={}",
                    format!("WritePool(t={t},UI,NoSync)"),
                    mode,
                    bs,
                    s.p50_us,
                    s.p90_us,
                    s.p99_us,
                    s.us_per_blk,
                    s.mb_s,
                    s.iops,
                    errs
                );
                assert_eq!(errs, 0);
            }
        }
    }
    check_safety("round 1");

    // ========================================================================
    // ROUND 2: Durability Cost (NoSync vs Fsync vs FullFsync) & QoS (P vs E)
    // ========================================================================
    println!("\n=== ROUND 2: Sync Durability Cost & P-Core vs E-Core (16 KiB, t=4) ===");
    println!(
        "{:<42} | {:>4} | {:>3} | {:>8} | {:>8} | {:>8} | {:>8} | {}",
        "Write Config", "Mode", "Bs", "P50(us)", "P90(us)", "P99(us)", "MB/s", "GPU"
    );
    println!("{}", "-".repeat(106));

    for &(qos, qname) in &[
        (QosMode::Utility, "Util-Ecore"),
        (QosMode::UserInteractive, "UI-Pcore"),
    ] {
        for &(sync_mode, sname, iters) in &[
            (WriteSyncMode::NoSync, "NoSync", 200usize),
            (WriteSyncMode::FsyncPerBatch, "Fsync", 100usize),
            (WriteSyncMode::FullFsync, "FullFsync", 40usize),
        ] {
            for &coalesced in &[false, true] {
                let mut w = BackgroundWritePool::new(
                    &store,
                    WritePoolConfig {
                        num_threads: 4,
                        qos,
                        sync_mode,
                        coalesce_contiguous: coalesced,
                        spin_iters: 10_000,
                    },
                )
                .unwrap();
                for &bs in &[16usize, 32] {
                    let (s, errs) = bench_write_config(
                        &mut w,
                        &mut reader,
                        &metal,
                        &shared_buf,
                        write_base,
                        write_span,
                        bs,
                        coalesced,
                        10,
                        iters,
                        2000 + bs as u64,
                    );
                    let m = if coalesced { "Coal" } else { "Rand" };
                    println!(
                        "{:<42} | {:>4} | {:>3} | {:>8.1} | {:>8.1} | {:>8.1} | {:>8.1} | err={}",
                        format!("Write(t=4,{qname},{sname})"),
                        m,
                        bs,
                        s.p50_us,
                        s.p90_us,
                        s.p99_us,
                        s.mb_s,
                        errs
                    );
                    assert_eq!(errs, 0);
                }
            }
        }
    }
    check_safety("round 2");

    // ========================================================================
    // ROUND 3: Concurrent Read + Write Interference Hillclimbing
    // ========================================================================
    // Reads use lower half [0 .. num16/2); background writes use upper half [num16/2 .. num16)
    println!("\n=== ROUND 3: Concurrent Read + Write Interference (Reader t=16, 16 KiB) ===");

    let (idle16_p50, _, idle16_p99) =
        measure_reader_latencies(&mut reader, &shared_buf, 0, read_limit, 16, 200, 3001);
    let (idle32_p50, _, idle32_p99) =
        measure_reader_latencies(&mut reader, &shared_buf, 0, read_limit, 32, 200, 3002);
    println!(
        "Idle Reader Baseline: bs=16 P50={:.1}us P99={:.1}us | bs=32 P50={:.1}us P99={:.1}us",
        idle16_p50, idle16_p99, idle32_p50, idle32_p99
    );
    println!(
        "{:<40} | {:>10} | {:>10} | {:>10} | {:>10} | {:>9}",
        "Background Writer", "R16 P50", "R16 Slow%", "R32 P50", "R32 Slow%", "BgWrite"
    );
    println!("{}", "-".repeat(104));

    // Reserve slots 256..320 for background writer source buffer
    let bg_buf = metal.alloc_shared(64 * BLK_BYTES).unwrap();
    unsafe {
        std::ptr::write_bytes(bg_buf.ptr, 0x7Cu8, 64 * BLK_BYTES);
    }

    let mut best_write_threads = 2usize;
    let mut best_write_qos = QosMode::Utility;
    let mut best_write_coal = true;
    let mut best_r16_slow = f64::MAX;

    for &(qos, qname) in &[
        (QosMode::Utility, "Util-Ecore"),
        (QosMode::UserInteractive, "UI-Pcore"),
    ] {
        for &wt in &[1usize, 2, 4] {
            for &coalesced in &[true, false] {
                let stop = Arc::new(AtomicBool::new(false));
                let written_bytes = Arc::new(AtomicU64::new(0));

                let mut bg_writer = BackgroundWritePool::new(
                    &store,
                    WritePoolConfig {
                        num_threads: wt,
                        qos,
                        sync_mode: WriteSyncMode::NoSync,
                        coalesce_contiguous: coalesced,
                        spin_iters: 2_000,
                    },
                )
                .unwrap();

                let stop_c = Arc::clone(&stop);
                let wb_c = Arc::clone(&written_bytes);
                let bg_ptr_addr = bg_buf.ptr as usize;
                let handle = std::thread::spawn(move || {
                    let mut rng = Rng(8888 + wt as u64);
                    let mut wreqs = Vec::with_capacity(16);
                    let base_ptr = bg_ptr_addr as *const u8;
                    while !stop_c.load(Ordering::Relaxed) {
                        wreqs.clear();
                        if coalesced {
                            let start = write_base + (rng.next_u64() % (write_span - 16));
                            for k in 0..16usize {
                                wreqs.push(WriteReq {
                                    block_id: start + k as u64,
                                    src_ptr: unsafe { base_ptr.add(k * BLK_BYTES) },
                                });
                            }
                        } else {
                            for k in 0..16usize {
                                let blk = write_base + (rng.next_u64() % write_span);
                                wreqs.push(WriteReq {
                                    block_id: blk,
                                    src_ptr: unsafe { base_ptr.add(k * BLK_BYTES) },
                                });
                            }
                        }
                        bg_writer.write_batch_sync(&wreqs, BLK_BYTES).unwrap();
                        wb_c.fetch_add((16 * BLK_BYTES) as u64, Ordering::Relaxed);
                    }
                });

                // Small settle so background writer is actively issuing SSD writes
                std::thread::sleep(std::time::Duration::from_millis(15));
                let t_bg = Instant::now();
                let (r16_p50, _, _) =
                    measure_reader_latencies(&mut reader, &shared_buf, 0, read_limit, 16, 150, 3100);
                let (r32_p50, _, _) =
                    measure_reader_latencies(&mut reader, &shared_buf, 0, read_limit, 32, 150, 3200);
                let elapsed_s = t_bg.elapsed().as_secs_f64();
                stop.store(true, Ordering::Release);
                handle.join().unwrap();

                let bg_mbs = (written_bytes.load(Ordering::Relaxed) as f64 / (1024.0 * 1024.0))
                    / elapsed_s;
                let slow16 = ((r16_p50 - idle16_p50) / idle16_p50) * 100.0;
                let slow32 = ((r32_p50 - idle32_p50) / idle32_p50) * 100.0;
                let m = if coalesced { "Coal" } else { "Rand" };
                println!(
                    "{:<40} | {:>8.1}us | {:>+8.1}% | {:>8.1}us | {:>+8.1}% | {:>6.1} MB/s",
                    format!("Writer(t={wt},{qname},{m})"),
                    r16_p50,
                    slow16,
                    r32_p50,
                    slow32,
                    bg_mbs
                );
                if coalesced && slow16 < best_r16_slow {
                    best_r16_slow = slow16;
                    best_write_threads = wt;
                    best_write_qos = qos;
                    best_write_coal = coalesced;
                }
            }
        }
    }
    drop(bg_buf);
    println!(
        "-> Best low-interference writer: t={}, {:?}, coalesce={}",
        best_write_threads, best_write_qos, best_write_coal
    );
    check_safety("round 3");

    // ========================================================================
    // ROUND 4: Full Overlapped Decode Step (Reads + Writes + 1.0 ms Metal GPU)
    // ========================================================================
    println!("\n=== ROUND 4: Full Decode Step (16 Sparse Reads + 8 Coalesced Writes + 1.0 ms GPU) ===");
    let iters_1000 = calibrate_gpu_iters(&metal, 1000.0);

    let mut gpu_wall_samples = Vec::with_capacity(50);
    for _ in 0..50 {
        let t0 = Instant::now();
        let gtok = metal.submit_dummy_compute(iters_1000).unwrap();
        let _ = metal.wait_dummy_compute(gtok).unwrap();
        gpu_wall_samples.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    gpu_wall_samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let gpu_only_p50 = gpu_wall_samples[gpu_wall_samples.len() / 2];

    let mut full_writer = BackgroundWritePool::new(
        &store,
        WritePoolConfig {
            num_threads: best_write_threads,
            qos: best_write_qos,
            sync_mode: WriteSyncMode::NoSync,
            coalesce_contiguous: best_write_coal,
            spin_iters: 5_000,
        },
    )
    .unwrap();

    let mut rng = Rng(99999);
    let mut comb_samples = Vec::with_capacity(100);
    let mut read_gpu_errs = 0u32;
    let mut write_gpu_errs = 0u32;

    // Pre-stamp clean read targets in slots 0..16, write source blocks in slots 100..108
    let mut rreqs = Vec::with_capacity(16);
    let mut wreqs = Vec::with_capacity(8);
    let mut r_dst_offs = Vec::with_capacity(16);
    let mut r_exp_tags = Vec::with_capacity(32);

    for iter in 0..120usize {
        rreqs.clear();
        r_dst_offs.clear();
        r_exp_tags.clear();
        for k in 0..16usize {
            let blk = rng.next_u64() % read_limit;
            let off = (k * BLK_BYTES) as u64;
            rreqs.push(ReadReq {
                block_id: blk,
                dst_ptr: unsafe { shared_buf.ptr.add(off as usize) },
                dst_offset: off,
            });
            r_dst_offs.push(off);
            let (h, t) = mflashkv_mac::store::block_head_tail_tags(blk, BLK_BYTES);
            r_exp_tags.push(h);
            r_exp_tags.push(t);
        }

        let w_start = write_base + (rng.next_u64() % (write_span - 8));
        let mut w_blks = [0u64; 8];
        for k in 0..8usize {
            w_blks[k] = w_start + k as u64;
        }
        let w_seed = 50000 + iter as u64;
        stamp_write_slots(&shared_buf, 100, &w_blks, w_seed);
        wreqs.clear();
        for k in 0..8usize {
            wreqs.push(WriteReq {
                block_id: w_blks[k],
                src_ptr: unsafe { shared_buf.ptr.add((100 + k) * BLK_BYTES) as *const u8 },
            });
        }

        let t0 = Instant::now();
        let rtok = reader.submit_async(&rreqs, BLK_BYTES);
        let wtok = full_writer.submit_async(&wreqs, BLK_BYTES);
        let gtok = metal.submit_dummy_compute(iters_1000).unwrap();
        let _ = metal.wait_dummy_compute(gtok).unwrap();
        reader.finish(rtok).unwrap();
        full_writer.finish(wtok).unwrap();
        let dt = t0.elapsed().as_secs_f64() * 1e6;

        read_gpu_errs += metal
            .verify_kv_blocks_on_gpu(&shared_buf, &r_dst_offs, &r_exp_tags, BLK_BYTES)
            .unwrap();
        write_gpu_errs +=
            verify_written_on_gpu(&metal, &mut reader, &shared_buf, 128, &w_blks, w_seed);

        if iter >= 20 {
            comb_samples.push(dt);
        }
    }

    comb_samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let comb_p50 = comb_samples[comb_samples.len() / 2];
    let comb_p99 = comb_samples[(comb_samples.len() * 99) / 100];
    let exposed_us = (comb_p50 - gpu_only_p50).max(0.0);
    let exposed_pct = (exposed_us / comb_p50) * 100.0;

    println!(
        "GPU-only P50: {:.1}us | Full Overlapped (GPU + 16 Reads + 8 Writes) P50: {:.1}us (P99: {:.1}us) | Exposed: {:.1}us ({:.2}%) | read_err={} write_err={}",
        gpu_only_p50, comb_p50, comb_p99, exposed_us, exposed_pct, read_gpu_errs, write_gpu_errs
    );
    assert_eq!(read_gpu_errs, 0);
    assert_eq!(write_gpu_errs, 0);

    drop(full_writer);
    drop(reader);
    drop(store);
    check_safety("final");
    println!(
        "\n=== Safety Summary ===\nPeak process RSS: {:.2} MiB (cap: 128 MiB)\nFree disk after cleanup: {:.2} GiB",
        sys::peak_rss_bytes() as f64 / (1024.0 * 1024.0),
        sys::free_disk_bytes(&bench_dir).unwrap() as f64 / (1024.0 * 1024.0 * 1024.0),
    );
}
