use crate::sys;
use std::collections::VecDeque;
use std::ffi::CString;
use std::os::raw::{c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

pub const SUB_BLOCK_BYTES: usize = 4096;
pub const MIN_FREE_DISK_BYTES: u64 = 20 * 1024 * 1024 * 1024; // 20 GiB safety floor
pub const MAX_STORE_BYTES: u64 = 512 * 1024 * 1024; // 512 MiB hard disk cap

/// Enforce the 20 GiB free-disk floor by default; allow CI/low-disk overrides
/// only when `MFLASHKV_ALLOW_LOW_DISK=1`, while still requiring `free >= required_bytes`.
pub fn check_free_disk_space(free_disk: u64, required_bytes: u64) -> Result<(), String> {
    let allow_low_disk = std::env::var("MFLASHKV_ALLOW_LOW_DISK")
        .ok()
        .as_deref()
        == Some("1");
    if !allow_low_disk && free_disk < MIN_FREE_DISK_BYTES {
        return Err(format!(
            "free disk {:.2} GiB < 20.00 GiB safety floor",
            free_disk as f64 / (1024.0 * 1024.0 * 1024.0)
        ));
    }
    if free_disk < required_bytes {
        return Err(format!(
            "free disk {:.2} MiB < required {:.2} MiB",
            free_disk as f64 / (1024.0 * 1024.0),
            required_bytes as f64 / (1024.0 * 1024.0)
        ));
    }
    Ok(())
}

extern "C" {
    pub fn mfk_metal_ctx_create() -> *mut c_void;
    pub fn mfk_metal_ctx_destroy(ctx: *mut c_void);
    pub fn mfk_metal_device_name(ctx: *mut c_void, out_buf: *mut c_char, cap: usize) -> i32;
    pub fn mfk_buf_alloc_shared(ctx: *mut c_void, bytes: usize) -> *mut c_void;
    pub fn mfk_buf_free(buf: *mut c_void);
    pub fn mfk_buf_ptr(buf: *mut c_void) -> *mut u8;
    pub fn mfk_io_file_open(ctx: *mut c_void, path_cstr: *const c_char) -> *mut c_void;
    pub fn mfk_io_file_close(fh: *mut c_void);
    pub fn mfk_mtlio_submit_async(
        ctx: *mut c_void,
        fh: *mut c_void,
        dst_buf: *mut c_void,
        file_offsets: *const u64,
        dst_offsets: *const u64,
        block_bytes: u32,
        count: u32,
        num_cbs: u32,
    ) -> *mut c_void;
    pub fn mfk_mtlio_wait(token: *mut c_void) -> i32;
    pub fn mfk_gpu_dummy_submit(ctx: *mut c_void, work_iters: u32) -> *mut c_void;
    pub fn mfk_gpu_dummy_wait(token: *mut c_void, out_gpu_ns: *mut u64) -> i32;
    pub fn mfk_gpu_verify_kv_blocks(
        ctx: *mut c_void,
        kv_buf: *mut c_void,
        dst_offsets: *const u64,
        expected_tags: *const u64,
        block_bytes: u32,
        count: u32,
        out_errors: *mut u32,
    ) -> i32;
}

#[inline]
pub fn sub_block_tag(sub_block_id: u64) -> u64 {
    sub_block_id
        .wrapping_mul(0x9E3779B97F4A7C15)
        .wrapping_add(0xBF58476D1CE4E5B9)
        ^ 0xA5A55A5AF0F00F0F
}

#[inline]
pub fn block_head_tail_tags(global_block_id: u64, block_bytes: usize) -> (u64, u64) {
    let subs_per_blk = (block_bytes / SUB_BLOCK_BYTES) as u64;
    let first_sub = global_block_id * subs_per_blk;
    let last_sub = first_sub + subs_per_blk - 1;
    (sub_block_tag(first_sub), sub_block_tag(last_sub))
}

/// Safe Metal context wrapper.
pub struct MetalContext {
    pub raw: *mut c_void,
}

unsafe impl Send for MetalContext {}
unsafe impl Sync for MetalContext {}

impl MetalContext {
    pub fn new() -> Result<Self, String> {
        let raw = unsafe { mfk_metal_ctx_create() };
        if raw.is_null() {
            return Err("failed to initialize Metal context".to_string());
        }
        Ok(Self { raw })
    }

    pub fn device_name(&self) -> String {
        let mut buf = [0i8; 256];
        let rc = unsafe { mfk_metal_device_name(self.raw, buf.as_mut_ptr(), buf.len()) };
        if rc != 0 {
            return "Unknown Metal GPU".to_string();
        }
        let cstr = unsafe { std::ffi::CStr::from_ptr(buf.as_ptr()) };
        cstr.to_string_lossy().into_owned()
    }

    pub fn alloc_shared(&self, bytes: usize) -> Result<SharedMetalBuffer, String> {
        let raw = unsafe { mfk_buf_alloc_shared(self.raw, bytes) };
        if raw.is_null() {
            return Err(format!("mfk_buf_alloc_shared({bytes}) failed"));
        }
        let ptr = unsafe { mfk_buf_ptr(raw) };
        if ptr.is_null() {
            unsafe { mfk_buf_free(raw) };
            return Err("mfk_buf_ptr returned null".to_string());
        }
        Ok(SharedMetalBuffer { raw, ptr, bytes })
    }

    pub fn submit_dummy_compute(&self, work_iters: u32) -> Result<*mut c_void, String> {
        let tok = unsafe { mfk_gpu_dummy_submit(self.raw, work_iters) };
        if tok.is_null() {
            return Err("mfk_gpu_dummy_submit failed".to_string());
        }
        Ok(tok)
    }

    pub fn wait_dummy_compute(&self, tok: *mut c_void) -> Result<u64, String> {
        let mut gpu_ns: u64 = 0;
        let rc = unsafe { mfk_gpu_dummy_wait(tok, &mut gpu_ns) };
        if rc != 0 {
            return Err(format!("mfk_gpu_dummy_wait failed with code {rc}"));
        }
        Ok(gpu_ns)
    }

    pub fn verify_kv_blocks_on_gpu(
        &self,
        kv_buf: &SharedMetalBuffer,
        dst_offsets: &[u64],
        expected_tags: &[u64],
        block_bytes: usize,
    ) -> Result<u32, String> {
        assert_eq!(expected_tags.len(), dst_offsets.len() * 2);
        let mut errors: u32 = 0;
        let rc = unsafe {
            mfk_gpu_verify_kv_blocks(
                self.raw,
                kv_buf.raw,
                dst_offsets.as_ptr(),
                expected_tags.as_ptr(),
                block_bytes as u32,
                dst_offsets.len() as u32,
                &mut errors,
            )
        };
        if rc != 0 {
            return Err(format!("mfk_gpu_verify_kv_blocks failed with code {rc}"));
        }
        Ok(errors)
    }
}

impl Drop for MetalContext {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { mfk_metal_ctx_destroy(self.raw) };
            self.raw = std::ptr::null_mut();
        }
    }
}

pub struct SharedMetalBuffer {
    pub raw: *mut c_void,
    pub ptr: *mut u8,
    pub bytes: usize,
}

unsafe impl Send for SharedMetalBuffer {}
unsafe impl Sync for SharedMetalBuffer {}

impl Drop for SharedMetalBuffer {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { mfk_buf_free(self.raw) };
            self.raw = std::ptr::null_mut();
            self.ptr = std::ptr::null_mut();
        }
    }
}

/// RAII-guarded temporary store (1 or N shard files, total <= MAX_STORE_BYTES).
/// Automatically removes every file on Drop.
pub struct TempStore {
    pub paths: Vec<PathBuf>,
    pub total_bytes: u64,
    pub shard_bytes: u64,
}

impl TempStore {
    pub fn create_sharded(
        dir: &Path,
        prefix: &str,
        total_bytes: u64,
        shards: usize,
        stripe_bytes: usize,
    ) -> Result<Self, String> {
        assert!(shards >= 1);
        assert!(stripe_bytes >= SUB_BLOCK_BYTES && stripe_bytes % SUB_BLOCK_BYTES == 0);
        assert!(total_bytes <= MAX_STORE_BYTES, "refusing to allocate > 512 MiB on disk");
        assert!(total_bytes % (shards as u64 * stripe_bytes as u64) == 0);

        let free = sys::free_disk_bytes(dir)?;
        check_free_disk_space(free, total_bytes)?;

        let shard_bytes = total_bytes / shards as u64;
        let mut paths = Vec::with_capacity(shards);

        // Allocate a single reused 4 MiB chunk buffer to keep RAM tiny during creation.
        const CHUNK_BYTES: usize = 4 * 1024 * 1024;
        let mut buf = vec![0u8; CHUNK_BYTES];

        for s in 0..shards {
            let p = dir.join(format!("{prefix}_s{s}_of_{shards}.bin"));
            paths.push(p);
        }

        let store = Self {
            paths,
            total_bytes,
            shard_bytes,
        };

        let subs_per_stripe = stripe_bytes / SUB_BLOCK_BYTES;
        let subs_per_shard = (shard_bytes / SUB_BLOCK_BYTES as u64) as usize;
        for (s, path) in store.paths.iter().enumerate() {
            let fd = sys::open_direct_create(path)?;
            let mut sub_local = 0usize;
            while sub_local < subs_per_shard {
                let subs_this_chunk = (subs_per_shard - sub_local).min(CHUNK_BYTES / SUB_BLOCK_BYTES);
                for k in 0..subs_this_chunk {
                    let local_sub = sub_local + k;
                    let local_stripe = local_sub / subs_per_stripe;
                    let sub_in_stripe = local_sub % subs_per_stripe;
                    let global_sub =
                        ((local_stripe * shards + s) * subs_per_stripe + sub_in_stripe) as u64;
                    let tag = sub_block_tag(global_sub);
                    let off = k * SUB_BLOCK_BYTES;
                    // Fill with deterministic non-zero pattern so APFS never optimizes sparse zeros.
                    let pattern = tag | 0x0101_0101_0101_0101;
                    let mut w = 0usize;
                    while w < SUB_BLOCK_BYTES {
                        buf[off + w..off + w + 8].copy_from_slice(&pattern.to_le_bytes());
                        w += 64;
                    }
                    buf[off..off + 8].copy_from_slice(&tag.to_le_bytes());
                    buf[off + SUB_BLOCK_BYTES - 8..off + SUB_BLOCK_BYTES]
                        .copy_from_slice(&tag.to_le_bytes());
                }
                let write_len = subs_this_chunk * SUB_BLOCK_BYTES;
                let file_off = (sub_local * SUB_BLOCK_BYTES) as u64;
                if let Err(e) = sys::pwrite_exact(fd, buf.as_ptr(), write_len, file_off) {
                    unsafe { sys::close(fd) };
                    return Err(format!("pwrite_exact failed: errno {e}"));
                }
                sub_local += subs_this_chunk;
            }
            if unsafe { sys::fsync(fd) } != 0 {
                let err = std::io::Error::last_os_error();
                unsafe { sys::close(fd) };
                return Err(format!("fsync failed: {err}"));
            }
            unsafe { sys::close(fd) };
        }

        Ok(store)
    }

    pub fn num_blocks(&self, block_bytes: usize) -> u64 {
        self.total_bytes / block_bytes as u64
    }

    #[inline]
    pub fn locate(&self, global_block_id: u64, block_bytes: usize) -> (usize, u64) {
        let shards = self.paths.len() as u64;
        let shard = (global_block_id % shards) as usize;
        let local_block = global_block_id / shards;
        (shard, local_block * block_bytes as u64)
    }
}

impl Drop for TempStore {
    fn drop(&mut self) {
        for p in &self.paths {
            let _ = std::fs::remove_file(p);
        }
    }
}

#[derive(Clone, Copy)]
pub struct ReadReq {
    pub block_id: u64,
    pub dst_ptr: *mut u8,
    pub dst_offset: u64,
}

unsafe impl Send for ReadReq {}
unsafe impl Sync for ReadReq {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DispatchMode {
    StaticChunks,
    WorkStealing,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FdMode {
    SharedFd,
    PerWorkerFd,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QosMode {
    Default,
    UserInteractive,
    Utility,
}

pub trait ReadBackend {
    fn name(&self) -> String;
    fn read_batch_sync(&mut self, reqs: &[ReadReq], block_bytes: usize) -> Result<(), i32>;
}

// ============================================================================
// 1. Single-threaded F_NOCACHE pread baseline
// ============================================================================

pub struct SingleThreadPread {
    fds: Vec<c_int>,
    shards: usize,
}

impl SingleThreadPread {
    pub fn new(store: &TempStore) -> Result<Self, String> {
        let mut fds = Vec::with_capacity(store.paths.len());
        for p in &store.paths {
            fds.push(sys::open_direct_readonly(p)?);
        }
        Ok(Self {
            shards: fds.len(),
            fds,
        })
    }
}

impl Drop for SingleThreadPread {
    fn drop(&mut self) {
        for &fd in &self.fds {
            unsafe { sys::close(fd) };
        }
    }
}

impl ReadBackend for SingleThreadPread {
    fn name(&self) -> String {
        format!("SingleThreadPread(shards={})", self.shards)
    }

    fn read_batch_sync(&mut self, reqs: &[ReadReq], block_bytes: usize) -> Result<(), i32> {
        let shards = self.shards as u64;
        for r in reqs {
            let shard = (r.block_id % shards) as usize;
            let file_off = (r.block_id / shards) * block_bytes as u64;
            sys::pread_exact(self.fds[shard], r.dst_ptr, block_bytes, file_off)?;
        }
        Ok(())
    }
}

// ============================================================================
// 2. Standard Mutex + Condvar ThreadPool Pread
// ============================================================================

struct MutexJob {
    reqs_ptr: *const ReadReq,
    len: usize,
    block_bytes: usize,
    shards: usize,
    next_idx: AtomicUsize,
    done_count: AtomicUsize,
    err: Mutex<Option<i32>>,
}

unsafe impl Send for MutexJob {}
unsafe impl Sync for MutexJob {}

struct MutexShared {
    queue: Mutex<VecDeque<Arc<MutexJob>>>,
    cv_work: Condvar,
    cv_done: Condvar,
    shutdown: AtomicBool,
}

pub struct MutexThreadPoolPread {
    shared: Arc<MutexShared>,
    fds: Arc<Vec<c_int>>,
    threads: Vec<JoinHandle<()>>,
    num_threads: usize,
}

impl MutexThreadPoolPread {
    pub fn new(store: &TempStore, num_threads: usize) -> Result<Self, String> {
        let mut raw_fds = Vec::with_capacity(store.paths.len());
        for p in &store.paths {
            raw_fds.push(sys::open_direct_readonly(p)?);
        }
        let fds = Arc::new(raw_fds);
        let shared = Arc::new(MutexShared {
            queue: Mutex::new(VecDeque::new()),
            cv_work: Condvar::new(),
            cv_done: Condvar::new(),
            shutdown: AtomicBool::new(false),
        });
        let mut threads = Vec::with_capacity(num_threads);
        for _ in 0..num_threads {
            let s = Arc::clone(&shared);
            let f = Arc::clone(&fds);
            threads.push(std::thread::spawn(move || loop {
                let job = {
                    let mut guard = s.queue.lock().unwrap();
                    while guard.is_empty() && !s.shutdown.load(Ordering::Acquire) {
                        guard = s.cv_work.wait(guard).unwrap();
                    }
                    if s.shutdown.load(Ordering::Acquire) {
                        return;
                    }
                    guard.front().cloned()
                };
                if let Some(job) = job {
                    let reqs = unsafe { std::slice::from_raw_parts(job.reqs_ptr, job.len) };
                    loop {
                        let i = job.next_idx.fetch_add(1, Ordering::Relaxed);
                        if i >= job.len {
                            break;
                        }
                        let r = reqs[i];
                        let shard = (r.block_id % job.shards as u64) as usize;
                        let file_off = (r.block_id / job.shards as u64) * job.block_bytes as u64;
                        if let Err(e) = sys::pread_exact(f[shard], r.dst_ptr, job.block_bytes, file_off) {
                            *job.err.lock().unwrap() = Some(e);
                        }
                        let prev = job.done_count.fetch_add(1, Ordering::AcqRel);
                        if prev + 1 == job.len {
                            let mut q = s.queue.lock().unwrap();
                            q.pop_front();
                            s.cv_done.notify_all();
                        }
                    }
                    // Yield briefly until queue item pops so we don't spin on front().
                    std::thread::yield_now();
                }
            }));
        }
        Ok(Self {
            shared,
            fds,
            threads,
            num_threads,
        })
    }
}

impl Drop for MutexThreadPoolPread {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::Release);
        self.shared.cv_work.notify_all();
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
        for &fd in self.fds.iter() {
            unsafe { sys::close(fd) };
        }
    }
}

impl ReadBackend for MutexThreadPoolPread {
    fn name(&self) -> String {
        format!("MutexPool(t={})", self.num_threads)
    }

    fn read_batch_sync(&mut self, reqs: &[ReadReq], block_bytes: usize) -> Result<(), i32> {
        if reqs.is_empty() {
            return Ok(());
        }
        let job = Arc::new(MutexJob {
            reqs_ptr: reqs.as_ptr(),
            len: reqs.len(),
            block_bytes,
            shards: self.fds.len(),
            next_idx: AtomicUsize::new(0),
            done_count: AtomicUsize::new(0),
            err: Mutex::new(None),
        });
        {
            let mut q = self.shared.queue.lock().unwrap();
            q.push_back(Arc::clone(&job));
            self.shared.cv_work.notify_all();
            while job.done_count.load(Ordering::Acquire) < job.len {
                q = self.shared.cv_done.wait(q).unwrap();
            }
        }
        if let Some(e) = *job.err.lock().unwrap() {
            return Err(e);
        }
        Ok(())
    }
}

// ============================================================================
// 3. Tuned Lock-Free Spin-Then-Park Pool (supports QoS, per-worker FD, sorting,
//    work-stealing vs static chunking, and split submit/finish)
// ============================================================================

#[derive(Clone, Copy)]
pub struct SpinPoolConfig {
    pub num_threads: usize,
    pub qos: QosMode,
    pub fd_mode: FdMode,
    pub dispatch: DispatchMode,
    pub sort_by_offset: bool,
    pub spin_iters: u32,
}

struct SpinDispatchState {
    epoch: AtomicU64,
    shutdown: AtomicBool,
    reqs_ptr: AtomicUsize,
    len: AtomicUsize,
    block_bytes: AtomicUsize,
    shards: usize,
    base_offset: u64,
    cursor: AtomicUsize,
    done_workers: AtomicUsize,
    first_err: std::sync::atomic::AtomicI32,
    park_lock: Mutex<()>,
    park_cv: Condvar,
    done_lock: Mutex<()>,
    done_cv: Condvar,
    num_threads: usize,
}

pub struct SpinPoolToken {
    expected_done: usize,
}

pub struct SpinLockFreePoolPread {
    state: Arc<SpinDispatchState>,
    shared_fds: Vec<c_int>,
    worker_fds: Vec<Vec<c_int>>,
    threads: Vec<JoinHandle<()>>,
    cfg: SpinPoolConfig,
    sorted_scratch: Vec<ReadReq>,
    in_flight: bool,
}

impl SpinLockFreePoolPread {
    pub fn new(store: &TempStore, cfg: SpinPoolConfig) -> Result<Self, String> {
        Self::new_from_paths(&store.paths, 0, cfg)
    }

    pub fn new_from_paths(
        paths: &[PathBuf],
        base_offset: u64,
        cfg: SpinPoolConfig,
    ) -> Result<Self, String> {
        let shards = paths.len();
        assert!(shards >= 1);
        let mut shared_fds = Vec::new();
        let mut worker_fds = Vec::new();

        match cfg.fd_mode {
            FdMode::SharedFd => {
                for p in paths {
                    shared_fds.push(sys::open_direct_readonly(p)?);
                }
            }
            FdMode::PerWorkerFd => {
                for _ in 0..cfg.num_threads {
                    let mut wf = Vec::with_capacity(shards);
                    for p in paths {
                        wf.push(sys::open_direct_readonly(p)?);
                    }
                    worker_fds.push(wf);
                }
            }
        }

        let state = Arc::new(SpinDispatchState {
            epoch: AtomicU64::new(0),
            shutdown: AtomicBool::new(false),
            reqs_ptr: AtomicUsize::new(0),
            len: AtomicUsize::new(0),
            block_bytes: AtomicUsize::new(0),
            shards,
            base_offset,
            cursor: AtomicUsize::new(0),
            done_workers: AtomicUsize::new(0),
            first_err: std::sync::atomic::AtomicI32::new(0),
            park_lock: Mutex::new(()),
            park_cv: Condvar::new(),
            done_lock: Mutex::new(()),
            done_cv: Condvar::new(),
            num_threads: cfg.num_threads,
        });

        let mut threads = Vec::with_capacity(cfg.num_threads);
        for tid in 0..cfg.num_threads {
            let st = Arc::clone(&state);
            let fds_for_worker: Vec<c_int> = match cfg.fd_mode {
                FdMode::SharedFd => shared_fds.clone(),
                FdMode::PerWorkerFd => worker_fds[tid].clone(),
            };
            let dispatch = cfg.dispatch;
            let qos = cfg.qos;
            let spin_iters = cfg.spin_iters;

            threads.push(std::thread::spawn(move || {
                match qos {
                    QosMode::Default => {}
                    QosMode::UserInteractive => sys::set_thread_qos(sys::QOS_CLASS_USER_INTERACTIVE),
                    QosMode::Utility => sys::set_thread_qos(sys::QOS_CLASS_UTILITY),
                }

                let mut seen_epoch = 0u64;
                loop {
                    let mut cur_epoch = st.epoch.load(Ordering::Acquire);
                    if cur_epoch == seen_epoch {
                        let mut spins = 0u32;
                        while cur_epoch == seen_epoch && spins < spin_iters {
                            if st.shutdown.load(Ordering::Relaxed) {
                                return;
                            }
                            std::hint::spin_loop();
                            cur_epoch = st.epoch.load(Ordering::Acquire);
                            spins += 1;
                        }
                        if cur_epoch == seen_epoch {
                            let mut g = st.park_lock.lock().unwrap();
                            while st.epoch.load(Ordering::Acquire) == seen_epoch
                                && !st.shutdown.load(Ordering::Acquire)
                            {
                                g = st.park_cv.wait(g).unwrap();
                            }
                            if st.shutdown.load(Ordering::Acquire) {
                                return;
                            }
                            cur_epoch = st.epoch.load(Ordering::Acquire);
                        }
                    }
                    if st.shutdown.load(Ordering::Acquire) {
                        return;
                    }
                    seen_epoch = cur_epoch;

                    let ptr = st.reqs_ptr.load(Ordering::Relaxed) as *const ReadReq;
                    let len = st.len.load(Ordering::Relaxed);
                    let block_bytes = st.block_bytes.load(Ordering::Relaxed);
                    let reqs = unsafe { std::slice::from_raw_parts(ptr, len) };
                    let shards_u64 = st.shards as u64;

                    match dispatch {
                        DispatchMode::WorkStealing => loop {
                            let i = st.cursor.fetch_add(1, Ordering::Relaxed);
                            if i >= len {
                                break;
                            }
                            let r = reqs[i];
                            let shard = (r.block_id % shards_u64) as usize;
                            let file_off = st.base_offset + (r.block_id / shards_u64) * block_bytes as u64;
                            if let Err(e) =
                                sys::pread_exact(fds_for_worker[shard], r.dst_ptr, block_bytes, file_off)
                            {
                                let _ = st.first_err.compare_exchange(
                                    0,
                                    e,
                                    Ordering::Relaxed,
                                    Ordering::Relaxed,
                                );
                            }
                        },
                        DispatchMode::StaticChunks => {
                            let chunk = (len + st.num_threads - 1) / st.num_threads;
                            let start = tid * chunk;
                            let end = (start + chunk).min(len);
                            for r in &reqs[start..end] {
                                let shard = (r.block_id % shards_u64) as usize;
                                let file_off =
                                    st.base_offset + (r.block_id / shards_u64) * block_bytes as u64;
                                if let Err(e) = sys::pread_exact(
                                    fds_for_worker[shard],
                                    r.dst_ptr,
                                    block_bytes,
                                    file_off,
                                ) {
                                    let _ = st.first_err.compare_exchange(
                                        0,
                                        e,
                                        Ordering::Relaxed,
                                        Ordering::Relaxed,
                                    );
                                }
                            }
                        }
                    }

                    let finished = st.done_workers.fetch_add(1, Ordering::AcqRel) + 1;
                    if finished == st.num_threads {
                        // Wake caller if caller parked.
                        let _g = st.done_lock.lock().unwrap();
                        st.done_cv.notify_one();
                    }
                }
            }));
        }

        Ok(Self {
            state,
            shared_fds,
            worker_fds,
            threads,
            cfg,
            sorted_scratch: Vec::with_capacity(256),
            in_flight: false,
        })
    }

    /// Submit a batch asynchronously and return immediately while SSD reads run in background.
    /// Safety: `reqs` slice and target buffers must remain valid until `finish()` completes.
    pub fn submit_async(&mut self, reqs: &[ReadReq], block_bytes: usize) -> SpinPoolToken {
        assert!(!self.in_flight, "previous batch not finished");
        if reqs.is_empty() {
            return SpinPoolToken { expected_done: 0 };
        }
        self.in_flight = true;

        let active_slice: &[ReadReq] = if self.cfg.sort_by_offset && reqs.len() > 1 {
            self.sorted_scratch.clear();
            self.sorted_scratch.extend_from_slice(reqs);
            self.sorted_scratch.sort_unstable_by_key(|r| r.block_id);
            &self.sorted_scratch
        } else {
            reqs
        };

        self.state
            .reqs_ptr
            .store(active_slice.as_ptr() as usize, Ordering::Relaxed);
        self.state.len.store(active_slice.len(), Ordering::Relaxed);
        self.state.block_bytes.store(block_bytes, Ordering::Relaxed);
        self.state.cursor.store(0, Ordering::Relaxed);
        self.state.done_workers.store(0, Ordering::Relaxed);
        self.state.first_err.store(0, Ordering::Relaxed);

        std::sync::atomic::fence(Ordering::Release);
        self.state.epoch.fetch_add(1, Ordering::Release);
        {
            let _g = self.state.park_lock.lock().unwrap();
            self.state.park_cv.notify_all();
        }

        SpinPoolToken {
            expected_done: self.cfg.num_threads,
        }
    }

    pub fn finish(&mut self, tok: SpinPoolToken) -> Result<(), i32> {
        if tok.expected_done == 0 {
            return Ok(());
        }
        let mut spins = 0u32;
        while self.state.done_workers.load(Ordering::Acquire) < tok.expected_done
            && spins < self.cfg.spin_iters
        {
            std::hint::spin_loop();
            spins += 1;
        }
        if self.state.done_workers.load(Ordering::Acquire) < tok.expected_done {
            let mut g = self.state.done_lock.lock().unwrap();
            while self.state.done_workers.load(Ordering::Acquire) < tok.expected_done {
                g = self.state.done_cv.wait(g).unwrap();
            }
        }
        self.in_flight = false;
        let err = self.state.first_err.load(Ordering::Relaxed);
        if err != 0 {
            Err(err)
        } else {
            Ok(())
        }
    }
}

impl Drop for SpinLockFreePoolPread {
    fn drop(&mut self) {
        if self.in_flight {
            let _ = self.finish(SpinPoolToken {
                expected_done: self.cfg.num_threads,
            });
        }
        self.state.shutdown.store(true, Ordering::Release);
        {
            let _g = self.state.park_lock.lock().unwrap();
            self.state.park_cv.notify_all();
        }
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
        for &fd in &self.shared_fds {
            unsafe { sys::close(fd) };
        }
        for wf in &self.worker_fds {
            for &fd in wf {
                unsafe { sys::close(fd) };
            }
        }
    }
}

impl ReadBackend for SpinLockFreePoolPread {
    fn name(&self) -> String {
        format!(
            "SpinPool(t={},shards={},{:?},{:?},sort={})",
            self.cfg.num_threads,
            self.state.shards,
            self.cfg.fd_mode,
            self.cfg.dispatch,
            self.cfg.sort_by_offset
        )
    }

    fn read_batch_sync(&mut self, reqs: &[ReadReq], block_bytes: usize) -> Result<(), i32> {
        let tok = self.submit_async(reqs, block_bytes);
        self.finish(tok)
    }
}

// ============================================================================
// 4. Apple Metal 3 MTLIOCommandQueue Backend
// ============================================================================

pub struct MtlIoBackend<'a> {
    ctx: &'a MetalContext,
    dst_buf: &'a SharedMetalBuffer,
    file_handles: Vec<*mut c_void>,
    num_cbs: u32,
    file_offsets_scratch: Vec<u64>,
    dst_offsets_scratch: Vec<u64>,
}

impl<'a> MtlIoBackend<'a> {
    pub fn new(
        ctx: &'a MetalContext,
        store: &TempStore,
        dst_buf: &'a SharedMetalBuffer,
        num_cbs: u32,
    ) -> Result<Self, String> {
        if store.paths.len() != 1 {
            return Err("MtlIoBackend expects single-file store".to_string());
        }
        let c_path = CString::new(store.paths[0].to_string_lossy().as_bytes())
            .map_err(|e| format!("invalid path: {e}"))?;
        let fh = unsafe { mfk_io_file_open(ctx.raw, c_path.as_ptr()) };
        if fh.is_null() {
            return Err("mfk_io_file_open failed".to_string());
        }
        Ok(Self {
            ctx,
            dst_buf,
            file_handles: vec![fh],
            num_cbs,
            file_offsets_scratch: Vec::with_capacity(256),
            dst_offsets_scratch: Vec::with_capacity(256),
        })
    }

    pub fn submit_async(&mut self, reqs: &[ReadReq], block_bytes: usize) -> Result<*mut c_void, i32> {
        self.file_offsets_scratch.clear();
        self.dst_offsets_scratch.clear();
        for r in reqs {
            self.file_offsets_scratch.push(r.block_id * block_bytes as u64);
            self.dst_offsets_scratch.push(r.dst_offset);
        }
        let tok = unsafe {
            mfk_mtlio_submit_async(
                self.ctx.raw,
                self.file_handles[0],
                self.dst_buf.raw,
                self.file_offsets_scratch.as_ptr(),
                self.dst_offsets_scratch.as_ptr(),
                block_bytes as u32,
                reqs.len() as u32,
                self.num_cbs,
            )
        };
        if tok.is_null() {
            Err(-1)
        } else {
            Ok(tok)
        }
    }

    pub fn finish(&self, tok: *mut c_void) -> Result<(), i32> {
        let rc = unsafe { mfk_mtlio_wait(tok) };
        if rc != 0 {
            Err(rc)
        } else {
            Ok(())
        }
    }
}

impl<'a> Drop for MtlIoBackend<'a> {
    fn drop(&mut self) {
        for &fh in &self.file_handles {
            if !fh.is_null() {
                unsafe { mfk_io_file_close(fh) };
            }
        }
    }
}

impl<'a> ReadBackend for MtlIoBackend<'a> {
    fn name(&self) -> String {
        format!("MtlIO(cbs={})", self.num_cbs)
    }

    fn read_batch_sync(&mut self, reqs: &[ReadReq], block_bytes: usize) -> Result<(), i32> {
        if reqs.is_empty() {
            return Ok(());
        }
        let tok = self.submit_async(reqs, block_bytes)?;
        self.finish(tok)
    }
}

// ============================================================================
// 5. Low-Priority Background Write Pool (F_NOCACHE + Coalescing + Sync Modes)
// ============================================================================

#[derive(Clone, Copy)]
pub struct WriteReq {
    pub block_id: u64,
    pub src_ptr: *const u8,
}

unsafe impl Send for WriteReq {}
unsafe impl Sync for WriteReq {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WriteSyncMode {
    NoSync,
    FsyncPerBatch,
    FullFsync,
}

#[derive(Clone, Copy)]
pub struct WritePoolConfig {
    pub num_threads: usize,
    pub qos: QosMode,
    pub sync_mode: WriteSyncMode,
    pub coalesce_contiguous: bool,
    pub spin_iters: u32,
}

#[derive(Clone, Copy)]
struct WriteTask {
    shard: usize,
    file_off: u64,
    src_ptr: *const u8,
    bytes: usize,
}

unsafe impl Send for WriteTask {}
unsafe impl Sync for WriteTask {}

struct WriteDispatchState {
    epoch: AtomicU64,
    shutdown: AtomicBool,
    tasks_ptr: AtomicUsize,
    len: AtomicUsize,
    cursor: AtomicUsize,
    done_workers: AtomicUsize,
    first_err: std::sync::atomic::AtomicI32,
    park_lock: Mutex<()>,
    park_cv: Condvar,
    done_lock: Mutex<()>,
    done_cv: Condvar,
}

pub struct WritePoolToken {
    expected_done: usize,
}

pub struct BackgroundWritePool {
    state: Arc<WriteDispatchState>,
    fds: Vec<c_int>,
    threads: Vec<JoinHandle<()>>,
    cfg: WritePoolConfig,
    base_offset: u64,
    tasks_scratch: Vec<WriteTask>,
    in_flight: bool,
}

impl BackgroundWritePool {
    pub fn new(store: &TempStore, cfg: WritePoolConfig) -> Result<Self, String> {
        Self::new_from_paths(&store.paths, 0, cfg)
    }

    pub fn new_from_paths(
        paths: &[PathBuf],
        base_offset: u64,
        cfg: WritePoolConfig,
    ) -> Result<Self, String> {
        assert!(cfg.num_threads >= 1);
        assert!(!paths.is_empty());
        let mut fds = Vec::with_capacity(paths.len());
        for p in paths {
            fds.push(sys::open_direct_readwrite(p)?);
        }

        let state = Arc::new(WriteDispatchState {
            epoch: AtomicU64::new(0),
            shutdown: AtomicBool::new(false),
            tasks_ptr: AtomicUsize::new(0),
            len: AtomicUsize::new(0),
            cursor: AtomicUsize::new(0),
            done_workers: AtomicUsize::new(0),
            first_err: std::sync::atomic::AtomicI32::new(0),
            park_lock: Mutex::new(()),
            park_cv: Condvar::new(),
            done_lock: Mutex::new(()),
            done_cv: Condvar::new(),
        });

        let num_threads = cfg.num_threads;
        let mut threads = Vec::with_capacity(num_threads);
        for _ in 0..num_threads {
            let st = Arc::clone(&state);
            let fds_local = fds.clone();
            let qos = cfg.qos;
            let spin_iters = cfg.spin_iters;

            threads.push(std::thread::spawn(move || {
                match qos {
                    QosMode::Default => {}
                    QosMode::UserInteractive => sys::set_thread_qos(sys::QOS_CLASS_USER_INTERACTIVE),
                    QosMode::Utility => sys::set_thread_qos(sys::QOS_CLASS_UTILITY),
                }

                let mut seen_epoch = 0u64;
                loop {
                    let mut cur_epoch = st.epoch.load(Ordering::Acquire);
                    if cur_epoch == seen_epoch {
                        let mut spins = 0u32;
                        while cur_epoch == seen_epoch && spins < spin_iters {
                            if st.shutdown.load(Ordering::Relaxed) {
                                return;
                            }
                            std::hint::spin_loop();
                            cur_epoch = st.epoch.load(Ordering::Acquire);
                            spins += 1;
                        }
                        if cur_epoch == seen_epoch {
                            let mut g = st.park_lock.lock().unwrap();
                            while st.epoch.load(Ordering::Acquire) == seen_epoch
                                && !st.shutdown.load(Ordering::Acquire)
                            {
                                g = st.park_cv.wait(g).unwrap();
                            }
                            if st.shutdown.load(Ordering::Acquire) {
                                return;
                            }
                            cur_epoch = st.epoch.load(Ordering::Acquire);
                        }
                    }
                    if st.shutdown.load(Ordering::Acquire) {
                        return;
                    }
                    seen_epoch = cur_epoch;

                    let ptr = st.tasks_ptr.load(Ordering::Relaxed) as *const WriteTask;
                    let len = st.len.load(Ordering::Relaxed);
                    let tasks = unsafe { std::slice::from_raw_parts(ptr, len) };

                    loop {
                        let i = st.cursor.fetch_add(1, Ordering::Relaxed);
                        if i >= len {
                            break;
                        }
                        let t = tasks[i];
                        if let Err(e) =
                            sys::pwrite_exact(fds_local[t.shard], t.src_ptr, t.bytes, t.file_off)
                        {
                            let _ = st.first_err.compare_exchange(
                                0,
                                e,
                                Ordering::Relaxed,
                                Ordering::Relaxed,
                            );
                        }
                    }

                    let finished = st.done_workers.fetch_add(1, Ordering::AcqRel) + 1;
                    if finished == num_threads {
                        let _g = st.done_lock.lock().unwrap();
                        st.done_cv.notify_one();
                    }
                }
            }));
        }

        Ok(Self {
            state,
            fds,
            threads,
            cfg,
            base_offset,
            tasks_scratch: Vec::with_capacity(256),
            in_flight: false,
        })
    }

    pub fn submit_async(&mut self, reqs: &[WriteReq], block_bytes: usize) -> WritePoolToken {
        assert!(!self.in_flight, "previous write batch not finished");
        if reqs.is_empty() {
            return WritePoolToken { expected_done: 0 };
        }
        self.in_flight = true;
        self.tasks_scratch.clear();
        let shards = self.fds.len();

        if self.cfg.coalesce_contiguous && shards == 1 {
            let mut i = 0usize;
            while i < reqs.len() {
                let start_blk = reqs[i].block_id;
                let start_ptr = reqs[i].src_ptr;
                let mut run_len = 1usize;
                while i + run_len < reqs.len() {
                    let prev_blk = reqs[i + run_len - 1].block_id;
                    let next_blk = reqs[i + run_len].block_id;
                    let expected_ptr = unsafe { start_ptr.add(run_len * block_bytes) };
                    if next_blk == prev_blk + 1 && reqs[i + run_len].src_ptr == expected_ptr {
                        run_len += 1;
                    } else {
                        break;
                    }
                }
                self.tasks_scratch.push(WriteTask {
                    shard: 0,
                    file_off: self.base_offset + start_blk * block_bytes as u64,
                    src_ptr: start_ptr,
                    bytes: run_len * block_bytes,
                });
                i += run_len;
            }
        } else {
            let shards_u64 = shards as u64;
            for r in reqs {
                self.tasks_scratch.push(WriteTask {
                    shard: (r.block_id % shards_u64) as usize,
                    file_off: self.base_offset + (r.block_id / shards_u64) * block_bytes as u64,
                    src_ptr: r.src_ptr,
                    bytes: block_bytes,
                });
            }
        }

        self.state
            .tasks_ptr
            .store(self.tasks_scratch.as_ptr() as usize, Ordering::Relaxed);
        self.state.len.store(self.tasks_scratch.len(), Ordering::Relaxed);
        self.state.cursor.store(0, Ordering::Relaxed);
        self.state.done_workers.store(0, Ordering::Relaxed);
        self.state.first_err.store(0, Ordering::Relaxed);

        std::sync::atomic::fence(Ordering::Release);
        self.state.epoch.fetch_add(1, Ordering::Release);
        {
            let _g = self.state.park_lock.lock().unwrap();
            self.state.park_cv.notify_all();
        }

        WritePoolToken {
            expected_done: self.cfg.num_threads,
        }
    }

    pub fn is_done(&self, tok: &WritePoolToken) -> bool {
        if tok.expected_done == 0 {
            return true;
        }
        self.state.done_workers.load(Ordering::Acquire) >= tok.expected_done
    }

    pub fn finish(&mut self, tok: WritePoolToken) -> Result<(), i32> {
        if tok.expected_done == 0 {
            return Ok(());
        }
        let mut spins = 0u32;
        while self.state.done_workers.load(Ordering::Acquire) < tok.expected_done
            && spins < self.cfg.spin_iters
        {
            std::hint::spin_loop();
            spins += 1;
        }
        if self.state.done_workers.load(Ordering::Acquire) < tok.expected_done {
            let mut g = self.state.done_lock.lock().unwrap();
            while self.state.done_workers.load(Ordering::Acquire) < tok.expected_done {
                g = self.state.done_cv.wait(g).unwrap();
            }
        }
        self.in_flight = false;
        let err = self.state.first_err.load(Ordering::Relaxed);
        if err != 0 {
            return Err(err);
        }
        match self.cfg.sync_mode {
            WriteSyncMode::NoSync => Ok(()),
            WriteSyncMode::FsyncPerBatch => {
                for &fd in &self.fds {
                    sys::fsync_fd(fd)?;
                }
                Ok(())
            }
            WriteSyncMode::FullFsync => {
                for &fd in &self.fds {
                    sys::full_fsync_fd(fd)?;
                }
                Ok(())
            }
        }
    }

    pub fn write_batch_sync(&mut self, reqs: &[WriteReq], block_bytes: usize) -> Result<(), i32> {
        let tok = self.submit_async(reqs, block_bytes);
        self.finish(tok)
    }

    pub fn name(&self) -> String {
        format!(
            "WritePool(t={},{:?},{:?},coal={})",
            self.cfg.num_threads, self.cfg.qos, self.cfg.sync_mode, self.cfg.coalesce_contiguous
        )
    }
}

impl Drop for BackgroundWritePool {
    fn drop(&mut self) {
        if self.in_flight {
            let _ = self.finish(WritePoolToken {
                expected_done: self.cfg.num_threads,
            });
        }
        self.state.shutdown.store(true, Ordering::Release);
        {
            let _g = self.state.park_lock.lock().unwrap();
            self.state.park_cv.notify_all();
        }
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
        for &fd in &self.fds {
            unsafe { sys::close(fd) };
        }
    }
}
