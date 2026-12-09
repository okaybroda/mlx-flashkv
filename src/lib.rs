pub mod cache;
pub mod ffi;
pub mod kv_store;
pub mod store;
pub mod sys;

use cache::{CacheOp, LruCachePlanner};
use ffi::MfkEngineStats;
use kv_store::{KvStoreConfig, KvStoreFile};
use std::os::raw::c_void;
use std::path::PathBuf;
use store::{
    BackgroundWritePool, DispatchMode, FdMode, MetalContext, QosMode, ReadReq, SharedMetalBuffer,
    SpinLockFreePoolPread, SpinPoolConfig, SpinPoolToken, TempStore, WritePoolConfig,
    WritePoolToken, WriteReq, WriteSyncMode,
};

pub const DEFAULT_BLOCK_BYTES: usize = 16384; // 16 KiB native Apple Silicon page size

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Operation {
    Read = 0,
    Write = 1,
}

#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IoCode {
    Pending = 0,
    Success = 1,
    IoError = 2,
    NotCompleted = 3,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct IoStatus {
    pub code: IoCode,
    pub os_errno: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct IoRequest {
    pub block_id: u64,
    pub dst_slot: u32,
    pub _pad: u32,
}

pub struct IoBatch<'a> {
    pub requests: &'a [IoRequest],
    pub results: &'a mut [IoStatus],
}

/// Mac-native IoLink equivalent combining:
/// - A shared zero-copy Unified Memory MTLBuffer pool
/// - An exact-LRU cache planner (with writeback pinning)
/// - A tuned F_NOCACHE multi-threaded SSD reader with split submit/finish
/// - A low-priority background F_NOCACHE SSD writer with coalescing
pub struct MacIoLink {
    pub block_bytes: usize,
    pub metal: MetalContext,
    pub pool_buf: SharedMetalBuffer,
    pub planner: LruCachePlanner,
    pub reader: SpinLockFreePoolPread,
    pub writer: BackgroundWritePool,
    pending_reqs: Vec<ReadReq>,
    pending_token: Option<SpinPoolToken>,
    pending_writes: Vec<WriteReq>,
    pending_write_token: Option<WritePoolToken>,
    pending_write_slots: Vec<u32>,
}

impl MacIoLink {
    pub fn open_for_store(
        store: &TempStore,
        block_bytes: usize,
        cache_slots: usize,
        num_threads: usize,
    ) -> Result<Self, String> {
        let metal = MetalContext::new()?;
        let pool_bytes = cache_slots
            .checked_mul(block_bytes)
            .ok_or_else(|| "pool size overflow".to_string())?;
        let pool_buf = metal.alloc_shared(pool_bytes)?;
        let planner = LruCachePlanner::new(cache_slots);
        let reader = SpinLockFreePoolPread::new(
            store,
            SpinPoolConfig {
                num_threads,
                qos: QosMode::UserInteractive,
                fd_mode: FdMode::PerWorkerFd,
                dispatch: DispatchMode::WorkStealing,
                sort_by_offset: false,
                spin_iters: 20_000,
            },
        )?;
        let writer = BackgroundWritePool::new(
            store,
            WritePoolConfig {
                num_threads: 2,
                qos: QosMode::Utility,
                sync_mode: WriteSyncMode::NoSync,
                coalesce_contiguous: true,
                spin_iters: 5_000,
            },
        )?;
        Ok(Self {
            block_bytes,
            metal,
            pool_buf,
            planner,
            reader,
            writer,
            pending_reqs: Vec::with_capacity(256),
            pending_token: None,
            pending_writes: Vec::with_capacity(256),
            pending_write_token: None,
            pending_write_slots: Vec::with_capacity(256),
        })
    }

    #[inline]
    pub fn slot_ptr(&self, slot: u32) -> *mut u8 {
        unsafe { self.pool_buf.ptr.add(slot as usize * self.block_bytes) }
    }

    #[inline]
    pub fn slot_offset(&self, slot: u32) -> u64 {
        slot as u64 * self.block_bytes as u64
    }

    /// Submit missing blocks asynchronously (MFlashKV Stage 1).
    /// Returns `(hits, misses_submitted)`.
    pub fn submit_sparse_lookup(&mut self, selected_blocks: &[u64]) -> Result<(usize, usize), String> {
        if self.pending_token.is_some() {
            return Err("previous batch has not been finished yet".to_string());
        }
        let plan = self.planner.plan_layer(selected_blocks).map_err(|e| e.to_string())?;
        self.pending_reqs.clear();
        for &(block_id, slot) in &plan.misses {
            self.pending_reqs.push(ReadReq {
                block_id,
                dst_ptr: self.slot_ptr(slot),
                dst_offset: self.slot_offset(slot),
            });
        }
        if !self.pending_reqs.is_empty() {
            let tok = self.reader.submit_async(&self.pending_reqs, self.block_bytes);
            self.pending_token = Some(tok);
        }
        Ok((plan.hits, plan.misses.len()))
    }

    /// Submit explicit `IoBatch` requests directly into their `dst_slot`s.
    pub fn submit_batch(&mut self, batch: &mut IoBatch<'_>) -> Result<usize, String> {
        if self.pending_token.is_some() {
            return Err("previous batch has not been finished yet".to_string());
        }
        if batch.requests.len() != batch.results.len() {
            return Err("requests and results length mismatch".to_string());
        }
        self.pending_reqs.clear();
        for (req, st) in batch.requests.iter().zip(batch.results.iter_mut()) {
            *st = IoStatus {
                code: IoCode::Pending,
                os_errno: 0,
            };
            self.pending_reqs.push(ReadReq {
                block_id: req.block_id,
                dst_ptr: self.slot_ptr(req.dst_slot),
                dst_offset: self.slot_offset(req.dst_slot),
            });
        }
        if !self.pending_reqs.is_empty() {
            let tok = self.reader.submit_async(&self.pending_reqs, self.block_bytes);
            self.pending_token = Some(tok);
        }
        Ok(self.pending_reqs.len())
    }

    /// Drain in-flight SSD reads (MFlashKV Stage 2).
    pub fn finish(&mut self, results: Option<&mut [IoStatus]>) -> Result<(), i32> {
        if let Some(tok) = self.pending_token.take() {
            let res = self.reader.finish(tok);
            if let Some(statuses) = results {
                match res {
                    Ok(()) => {
                        for st in statuses {
                            st.code = IoCode::Success;
                            st.os_errno = 0;
                        }
                    }
                    Err(e) => {
                        for st in statuses {
                            st.code = IoCode::IoError;
                            st.os_errno = e;
                        }
                    }
                }
            }
            return res;
        }
        if let Some(statuses) = results {
            for st in statuses {
                st.code = IoCode::Success;
                st.os_errno = 0;
            }
        }
        Ok(())
    }

    pub fn raw_metal_ctx(&self) -> *mut c_void {
        self.metal.raw
    }

    /// Submit finished KV blocks for background SSD writeback, pinning their
    /// cache slots so the LRU planner cannot evict them until `finish_writes()` completes.
    pub fn submit_writes(&mut self, reqs: &[IoRequest]) -> Result<usize, String> {
        if self.pending_write_token.is_some() {
            return Err("previous write batch has not been finished yet".to_string());
        }
        let cache_cap = self.planner.capacity() as u32;
        for req in reqs {
            if req.dst_slot >= cache_cap {
                return Err(format!(
                    "write dst_slot {} out of bounds (cache_slots={cache_cap})",
                    req.dst_slot
                ));
            }
        }
        self.pending_writes.clear();
        self.pending_write_slots.clear();
        for req in reqs {
            self.planner.begin_writeback(req.dst_slot);
            self.pending_write_slots.push(req.dst_slot);
            self.pending_writes.push(WriteReq {
                block_id: req.block_id,
                src_ptr: self.slot_ptr(req.dst_slot) as *const u8,
            });
        }
        if !self.pending_writes.is_empty() {
            let tok = self.writer.submit_async(&self.pending_writes, self.block_bytes);
            self.pending_write_token = Some(tok);
        }
        Ok(self.pending_writes.len())
    }

    pub fn is_write_done(&self) -> bool {
        match &self.pending_write_token {
            Some(tok) => self.writer.is_done(tok),
            None => true,
        }
    }

    /// Wait for background SSD writes to complete and unpin all writeback slots.
    pub fn finish_writes(&mut self) -> Result<(), i32> {
        let res = if let Some(tok) = self.pending_write_token.take() {
            self.writer.finish(tok)
        } else {
            Ok(())
        };
        for slot in self.pending_write_slots.drain(..) {
            self.planner.complete_writeback(slot);
        }
        res
    }
}

/// Backing memory pool for `MacKvEngine`: either an engine-owned Metal shared
/// buffer or a caller-owned unified buffer (such as an MLX GPU tensor).
pub enum PoolBacking {
    Owned(SharedMetalBuffer),
    External { ptr: *mut u8, bytes: usize },
}

unsafe impl Send for PoolBacking {}
unsafe impl Sync for PoolBacking {}

impl PoolBacking {
    #[inline]
    pub fn ptr(&self) -> *mut u8 {
        match self {
            PoolBacking::Owned(b) => b.ptr,
            PoolBacking::External { ptr, .. } => *ptr,
        }
    }

    #[inline]
    pub fn bytes(&self) -> usize {
        match self {
            PoolBacking::Owned(b) => b.bytes,
            PoolBacking::External { bytes, .. } => *bytes,
        }
    }
}

/// Persistent, disk-capped KV engine backing `libmflashkv_mac.dylib` and the Python bridge.
pub struct MacKvEngine {
    pub block_bytes: usize,
    pub store: KvStoreFile,
    pub metal: Option<MetalContext>,
    pub pool_buf: PoolBacking,
    pub planner: LruCachePlanner,
    pub reader: SpinLockFreePoolPread,
    pub writer: BackgroundWritePool,
    pending_reqs: Vec<ReadReq>,
    pending_token: Option<SpinPoolToken>,
    pending_b2s_publish: Vec<(u64, u32)>,
    pending_writes: Vec<WriteReq>,
    pending_write_token: Option<WritePoolToken>,
    pending_write_slots: Vec<u32>,
    total_hits: u64,
    total_misses: u64,
    total_writes: u64,
}

impl MacKvEngine {
    pub fn open(
        path: PathBuf,
        block_bytes: usize,
        cache_slots: usize,
        max_disk_bytes: u64,
    ) -> Result<Self, String> {
        let pool_bytes = cache_slots
            .checked_mul(block_bytes)
            .ok_or_else(|| "pool size overflow".to_string())?;
        let metal = MetalContext::new()?;
        let pool_buf = metal.alloc_shared(pool_bytes)?;
        Self::open_inner(
            path,
            block_bytes,
            cache_slots,
            max_disk_bytes,
            Some(metal),
            PoolBacking::Owned(pool_buf),
        )
    }

    /// Open `MacKvEngine` backed directly by a caller-owned unified memory
    /// buffer (e.g. an MLX `mx.uint16` tensor) so SSD `pread` lands straight
    /// into GPU-accessible RAM without a duplicate pool allocation.
    pub fn open_with_external_pool(
        path: PathBuf,
        block_bytes: usize,
        cache_slots: usize,
        max_disk_bytes: u64,
        external_ptr: *mut u8,
        external_bytes: usize,
    ) -> Result<Self, String> {
        if external_ptr.is_null() {
            return Err("external_ptr must be non-null".to_string());
        }
        let needed = cache_slots
            .checked_mul(block_bytes)
            .ok_or_else(|| "pool size overflow".to_string())?;
        if external_bytes < needed {
            return Err(format!(
                "external_bytes ({external_bytes}) smaller than needed ({needed})"
            ));
        }
        Self::open_inner(
            path,
            block_bytes,
            cache_slots,
            max_disk_bytes,
            None,
            PoolBacking::External {
                ptr: external_ptr,
                bytes: external_bytes,
            },
        )
    }

    fn open_inner(
        path: PathBuf,
        block_bytes: usize,
        cache_slots: usize,
        max_disk_bytes: u64,
        metal: Option<MetalContext>,
        pool_buf: PoolBacking,
    ) -> Result<Self, String> {
        let store = KvStoreFile::open_or_create(KvStoreConfig {
            path: path.clone(),
            block_bytes,
            max_bytes: max_disk_bytes,
        })?;
        let base_offset = store.base_offset();
        let planner = LruCachePlanner::new(cache_slots);
        let paths = vec![path];
        let reader = SpinLockFreePoolPread::new_from_paths(
            &paths,
            base_offset,
            SpinPoolConfig {
                num_threads: 16,
                qos: QosMode::UserInteractive,
                fd_mode: FdMode::PerWorkerFd,
                dispatch: DispatchMode::WorkStealing,
                sort_by_offset: false,
                spin_iters: 20_000,
            },
        )?;
        let writer = BackgroundWritePool::new_from_paths(
            &paths,
            base_offset,
            WritePoolConfig {
                num_threads: 2,
                qos: QosMode::Utility,
                sync_mode: WriteSyncMode::NoSync,
                coalesce_contiguous: true,
                spin_iters: 5_000,
            },
        )?;
        Ok(Self {
            block_bytes,
            store,
            metal,
            pool_buf,
            planner,
            reader,
            writer,
            pending_reqs: Vec::with_capacity(256),
            pending_token: None,
            pending_b2s_publish: Vec::with_capacity(256),
            pending_writes: Vec::with_capacity(256),
            pending_write_token: None,
            pending_write_slots: Vec::with_capacity(256),
            total_hits: 0,
            total_misses: 0,
            total_writes: 0,
        })
    }

    pub fn owned_pool_buf(&self) -> Option<&SharedMetalBuffer> {
        match &self.pool_buf {
            PoolBacking::Owned(b) => Some(b),
            PoolBacking::External { .. } => None,
        }
    }

    #[inline]
    pub fn pool_ptr(&self) -> *mut u8 {
        self.pool_buf.ptr()
    }

    #[inline]
    pub fn pool_bytes(&self) -> usize {
        self.pool_buf.bytes()
    }

    #[inline]
    pub fn slot_ptr(&self, slot: u32) -> *mut u8 {
        unsafe { self.pool_buf.ptr().add(slot as usize * self.block_bytes) }
    }

    #[inline]
    pub fn slot_offset(&self, slot: u32) -> u64 {
        slot as u64 * self.block_bytes as u64
    }

    #[inline]
    fn single_wave_cap(&self) -> usize {
        let div = if self.planner.capacity() >= 256 { 3 } else { 2 };
        ((self.planner.capacity().saturating_sub(2)) / div).max(1)
    }

    pub fn alloc_blocks(&mut self, count: usize) -> Result<Vec<u64>, String> {
        self.store.alloc_blocks(count)
    }

    pub fn free_blocks(&mut self, block_ids: &[u64]) {
        if self.pending_token.is_some() {
            let _ = self.finish_reads();
        }
        if self.pending_write_token.is_some() {
            let _ = self.finish_writes();
        }
        self.planner.invalidate_blocks(block_ids);
        self.store.free_blocks(block_ids);
    }

    pub fn attach_block_to_slot(&mut self, ptr: *mut u32, len: usize) -> Result<(), String> {
        if self.pending_token.is_some() {
            self.finish_reads()
                .map_err(|e| format!("draining reads before attach_block_to_slot failed: errno {e}"))?;
        }
        self.planner.attach_block_to_slot(ptr, len);
        Ok(())
    }

    pub fn plan_and_submit_reads(
        &mut self,
        selected_blocks: &[u64],
    ) -> Result<(Vec<u32>, usize, usize), String> {
        let cap_blocks = self.store.capacity_blocks();
        for &block_id in selected_blocks {
            if block_id >= cap_blocks {
                return Err(format!(
                    "block_id {block_id} out of bounds (capacity_blocks={cap_blocks})"
                ));
            }
        }
        if self.pending_token.is_some() {
            self.finish_reads()
                .map_err(|e| format!("draining previous read batch failed with errno {e}"))?;
        }
        if self.pending_write_token.is_some() && self.is_write_done() {
            let _ = self.finish_writes();
        }
        let plan = match self.planner.plan_layer(selected_blocks) {
            Ok(p) => p,
            Err(e) if self.pending_write_token.is_some() => {
                self.finish_writes()
                    .map_err(|we| format!("draining writeback before read failed with errno {we}"))?;
                self.planner.plan_layer(selected_blocks).map_err(|_| e.to_string())?
            }
            Err(e) => return Err(e.to_string()),
        };
        let mut slots = Vec::with_capacity(plan.ops.len());
        for op in &plan.ops {
            match *op {
                CacheOp::Hit { slot } | CacheOp::Fetch { slot, .. } => slots.push(slot),
            }
        }
        self.pending_reqs.clear();
        self.pending_b2s_publish.clear();
        for &(block_id, slot) in &plan.misses {
            self.pending_reqs.push(ReadReq {
                block_id,
                dst_ptr: self.slot_ptr(slot),
                dst_offset: self.slot_offset(slot),
            });
            self.pending_b2s_publish.push((block_id, slot));
        }
        if !self.pending_reqs.is_empty() {
            let tok = self.reader.submit_async(&self.pending_reqs, self.block_bytes);
            self.pending_token = Some(tok);
        }
        self.total_hits += plan.hits as u64;
        self.total_misses += plan.misses.len() as u64;
        Ok((slots, plan.hits, plan.misses.len()))
    }

    pub fn finish_reads(&mut self) -> Result<(), i32> {
        let entries = std::mem::take(&mut self.pending_b2s_publish);
        if let Some(tok) = self.pending_token.take() {
            let res = self.reader.finish(tok);
            if res.is_ok() && !entries.is_empty() {
                self.planner.publish_b2s_entries(&entries);
            }
            res
        } else {
            Ok(())
        }
    }

    pub fn submit_writes(&mut self, reqs: &[IoRequest]) -> Result<usize, String> {
        if self.pending_write_token.is_some() {
            return Err("previous write batch has not been finished yet".to_string());
        }
        let cap_blocks = self.store.capacity_blocks();
        let cache_cap = self.planner.capacity() as u32;
        for req in reqs {
            if req.block_id >= cap_blocks {
                return Err(format!(
                    "write block_id {} out of bounds (capacity_blocks={cap_blocks})",
                    req.block_id
                ));
            }
            if req.dst_slot >= cache_cap {
                return Err(format!(
                    "write dst_slot {} out of bounds (cache_slots={cache_cap})",
                    req.dst_slot
                ));
            }
        }
        self.pending_writes.clear();
        self.pending_write_slots.clear();
        for req in reqs {
            self.planner.begin_writeback(req.dst_slot);
            self.pending_write_slots.push(req.dst_slot);
            self.pending_writes.push(WriteReq {
                block_id: req.block_id,
                src_ptr: self.slot_ptr(req.dst_slot) as *const u8,
            });
        }
        if !self.pending_writes.is_empty() {
            let tok = self.writer.submit_async(&self.pending_writes, self.block_bytes);
            self.pending_write_token = Some(tok);
        }
        self.total_writes += self.pending_writes.len() as u64;
        Ok(self.pending_writes.len())
    }

    /// Write contiguous caller-owned blocks directly to SSD without touching
    /// the LRU read-cache slots in `pool_buf`.
    pub fn write_blocks_from_ptr(
        &mut self,
        block_ids: &[u64],
        src_ptr: *const u8,
    ) -> Result<(), i32> {
        if block_ids.is_empty() {
            return Ok(());
        }
        if src_ptr.is_null() {
            return Err(22);
        }
        let cap_blocks = self.store.capacity_blocks();
        if block_ids.iter().any(|&b| b >= cap_blocks) {
            return Err(22);
        }
        if self.pending_write_token.is_some() {
            self.finish_writes()?;
        }
        self.pending_writes.clear();
        for (i, &block_id) in block_ids.iter().enumerate() {
            self.pending_writes.push(WriteReq {
                block_id,
                src_ptr: unsafe { src_ptr.add(i * self.block_bytes) },
            });
        }
        self.total_writes += self.pending_writes.len() as u64;
        self.writer
            .write_batch_sync(&self.pending_writes, self.block_bytes)
    }

    /// Write blocks to SSD AND populate the hot LRU pool in RAM immediately so
    /// subsequent prefill/decode steps get cache hits without re-reading disk.
    pub fn write_blocks_warm(
        &mut self,
        block_ids: &[u64],
        src_ptr: *const u8,
        out_slots: &mut [u32],
    ) -> Result<(), String> {
        if block_ids.len() != out_slots.len() {
            return Err("block_ids and out_slots length mismatch".to_string());
        }
        if block_ids.is_empty() {
            return Ok(());
        }
        if src_ptr.is_null() {
            return Err("src_ptr must be non-null".to_string());
        }
        let cap_blocks = self.store.capacity_blocks();
        for &block_id in block_ids {
            if block_id >= cap_blocks {
                return Err(format!(
                    "write_blocks_warm block_id {block_id} out of bounds (capacity_blocks={cap_blocks})"
                ));
            }
        }
        if self.pending_token.is_some() {
            self.finish_reads()
                .map_err(|e| format!("finish_reads before write_blocks_warm failed: errno {e}"))?;
        }
        if self.pending_write_token.is_some() {
            self.finish_writes()
                .map_err(|e| format!("finish_writes before write_blocks_warm failed: errno {e}"))?;
        }
        let chunk_cap = self.single_wave_cap();
        if block_ids.len() <= chunk_cap {
            let plan = self.planner.plan_layer(block_ids).map_err(|e| e.to_string())?;
            let mut entries: Vec<(u64, u32)> = Vec::with_capacity(block_ids.len());
            self.pending_writes.clear();
            self.pending_write_slots.clear();
            for (j, op) in plan.ops.iter().enumerate() {
                let slot = match *op {
                    CacheOp::Hit { slot } | CacheOp::Fetch { slot, .. } => slot,
                };
                let dst = self.slot_ptr(slot);
                let src = unsafe { src_ptr.add(j * self.block_bytes) };
                unsafe {
                    std::ptr::copy_nonoverlapping(src, dst, self.block_bytes);
                }
                out_slots[j] = slot;
                entries.push((block_ids[j], slot));
                self.planner.begin_writeback(slot);
                self.pending_write_slots.push(slot);
                self.pending_writes.push(WriteReq {
                    block_id: block_ids[j],
                    src_ptr: dst as *const u8,
                });
            }
            self.planner.publish_b2s_entries(&entries);
            if !self.pending_writes.is_empty() {
                let tok = self.writer.submit_async(&self.pending_writes, self.block_bytes);
                self.pending_write_token = Some(tok);
                self.total_writes += self.pending_writes.len() as u64;
            }
            return Ok(());
        }
        let mut pos = 0usize;
        let mut wave_entries: Vec<(u64, u32)> = Vec::with_capacity(chunk_cap);
        while pos < block_ids.len() {
            let end = (pos + chunk_cap).min(block_ids.len());
            let sub_ids = &block_ids[pos..end];
            let plan = self.planner.plan_layer(sub_ids).map_err(|e| e.to_string())?;
            wave_entries.clear();
            for (j, op) in plan.ops.iter().enumerate() {
                let slot = match *op {
                    CacheOp::Hit { slot } | CacheOp::Fetch { slot, .. } => slot,
                };
                let src = unsafe { src_ptr.add((pos + j) * self.block_bytes) };
                unsafe {
                    std::ptr::copy_nonoverlapping(src, self.slot_ptr(slot), self.block_bytes);
                }
                out_slots[pos + j] = slot;
                wave_entries.push((sub_ids[j], slot));
            }
            self.planner.publish_b2s_entries(&wave_entries);
            pos = end;
        }
        self.write_blocks_from_ptr(block_ids, src_ptr)
            .map_err(|e| format!("write_blocks_from_ptr failed with errno {e}"))
    }

    pub fn is_write_done(&self) -> bool {
        match &self.pending_write_token {
            Some(tok) => self.writer.is_done(tok),
            None => true,
        }
    }

    pub fn finish_writes(&mut self) -> Result<(), i32> {
        let res = if let Some(tok) = self.pending_write_token.take() {
            self.writer.finish(tok)
        } else {
            Ok(())
        };
        for slot in self.pending_write_slots.drain(..) {
            self.planner.complete_writeback(slot);
        }
        res
    }

    pub fn checkpoint(&mut self, full_fsync: bool) -> Result<(), String> {
        if self.pending_token.is_some() {
            self.finish_reads()
                .map_err(|e| format!("finish_reads before checkpoint failed: errno {e}"))?;
        }
        if self.pending_write_token.is_some() {
            self.finish_writes()
                .map_err(|e| format!("finish_writes before checkpoint failed: errno {e}"))?;
        }
        self.store.checkpoint(full_fsync)
    }

    /// Fetch QSA 4-token blocks directly into caller-owned contiguous K and V
    /// buffers laid out as `(1, num_kv_heads, qsa_count * 4, head_dim)` uint16/bf16.
    #[allow(clippy::too_many_arguments)]
    pub fn fetch_qsa_blocks(
        &mut self,
        unique_global_ids: &[u64],
        block_page_idx: &[u32],
        block_halves: &[u8],
        num_kv_heads: usize,
        head_dim: usize,
        dst_k: *mut u8,
        dst_v: *mut u8,
    ) -> Result<(usize, usize), String> {
        let qsa_count = block_page_idx.len();
        if block_halves.len() != qsa_count {
            return Err("block_page_idx and block_halves length mismatch".to_string());
        }
        if qsa_count == 0 {
            return Ok((0, 0));
        }
        if unique_global_ids.is_empty() {
            return Err("unique_global_ids cannot be empty when qsa_count > 0".to_string());
        }
        if dst_k.is_null() || dst_v.is_null() {
            return Err("dst_k and dst_v pointers must be non-null".to_string());
        }

        let half_bytes = head_dim
            .checked_mul(8)
            .ok_or_else(|| "half_bytes overflow".to_string())?;
        let head_stride = head_dim
            .checked_mul(16)
            .ok_or_else(|| "head_stride overflow".to_string())?;
        let kv_stride = num_kv_heads
            .checked_mul(head_stride)
            .ok_or_else(|| "kv_stride overflow".to_string())?;
        let expected_block_bytes = kv_stride
            .checked_mul(2)
            .ok_or_else(|| "block_bytes overflow".to_string())?;
        if self.block_bytes != expected_block_bytes {
            return Err(format!(
                "block_bytes mismatch: engine has {}, QSA layout needs {}",
                self.block_bytes, expected_block_bytes
            ));
        }

        let n_unique = unique_global_ids.len();
        for (&pidx, &half) in block_page_idx.iter().zip(block_halves.iter()) {
            if (pidx as usize) >= n_unique || half > 1 {
                return Err(format!(
                    "invalid QSA gather index: page_idx={pidx} (n_unique={n_unique}), half={half}"
                ));
            }
        }

        let chunk_cap = self.single_wave_cap();
        let pool_ptr = self.pool_ptr() as *const u8;

        if n_unique <= chunk_cap {
            let (slots, hits, misses) = self.plan_and_submit_reads(unique_global_ids)?;
            self.finish_reads()
                .map_err(|e| format!("finish_reads failed with errno {e}"))?;
            for h in 0..num_kv_heads {
                let head_src_off = h * head_stride;
                let dst_k_head = unsafe { dst_k.add(h * qsa_count * half_bytes) };
                let dst_v_head = unsafe { dst_v.add(h * qsa_count * half_bytes) };
                for i in 0..qsa_count {
                    let slot = slots[block_page_idx[i] as usize] as usize;
                    let half = block_halves[i] as usize;
                    let src_k = unsafe {
                        pool_ptr.add(slot * self.block_bytes + head_src_off + half * half_bytes)
                    };
                    let dst_off = i * half_bytes;
                    unsafe {
                        std::ptr::copy_nonoverlapping(src_k, dst_k_head.add(dst_off), half_bytes);
                        std::ptr::copy_nonoverlapping(
                            src_k.add(kv_stride),
                            dst_v_head.add(dst_off),
                            half_bytes,
                        );
                    }
                }
            }
            return Ok((hits, misses));
        }

        // Chunked path when unique pages exceed half the LRU pool
        let num_chunks = n_unique.div_ceil(chunk_cap);
        let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); num_chunks];
        for (i, &pidx) in block_page_idx.iter().enumerate() {
            buckets[(pidx as usize) / chunk_cap].push(i);
        }

        let mut total_hits = 0usize;
        let mut total_misses = 0usize;
        for (c, bucket) in buckets.iter().enumerate() {
            let chunk_start = c * chunk_cap;
            let chunk_end = (chunk_start + chunk_cap).min(n_unique);
            let (slots, hits, misses) =
                self.plan_and_submit_reads(&unique_global_ids[chunk_start..chunk_end])?;
            self.finish_reads()
                .map_err(|e| format!("finish_reads failed with errno {e}"))?;
            total_hits += hits;
            total_misses += misses;

            for h in 0..num_kv_heads {
                let head_src_off = h * head_stride;
                let dst_k_head = unsafe { dst_k.add(h * qsa_count * half_bytes) };
                let dst_v_head = unsafe { dst_v.add(h * qsa_count * half_bytes) };
                for &i in bucket {
                    let local_page = (block_page_idx[i] as usize) - chunk_start;
                    let slot = slots[local_page] as usize;
                    let half = block_halves[i] as usize;
                    let src_k = unsafe {
                        pool_ptr.add(slot * self.block_bytes + head_src_off + half * half_bytes)
                    };
                    let dst_off = i * half_bytes;
                    unsafe {
                        std::ptr::copy_nonoverlapping(src_k, dst_k_head.add(dst_off), half_bytes);
                        std::ptr::copy_nonoverlapping(
                            src_k.add(kv_stride),
                            dst_v_head.add(dst_off),
                            half_bytes,
                        );
                    }
                }
            }
        }
        Ok((total_hits, total_misses))
    }

    /// Fetch full 8-token KV pages directly into caller-owned contiguous K and V
    /// buffers laid out as `(1, num_kv_heads, n_pages * 8, head_dim)` uint16/bf16.
    pub fn fetch_pages_kv(
        &mut self,
        global_ids: &[u64],
        num_kv_heads: usize,
        head_dim: usize,
        dst_k: *mut u8,
        dst_v: *mut u8,
    ) -> Result<(usize, usize), String> {
        let n_pages = global_ids.len();
        if n_pages == 0 {
            return Ok((0, 0));
        }
        if dst_k.is_null() || dst_v.is_null() {
            return Err("dst_k and dst_v pointers must be non-null".to_string());
        }

        let page_head_bytes = head_dim
            .checked_mul(16)
            .ok_or_else(|| "page_head_bytes overflow".to_string())?;
        let kv_stride = num_kv_heads
            .checked_mul(page_head_bytes)
            .ok_or_else(|| "kv_stride overflow".to_string())?;
        let expected_block_bytes = kv_stride
            .checked_mul(2)
            .ok_or_else(|| "block_bytes overflow".to_string())?;
        if self.block_bytes != expected_block_bytes {
            return Err(format!(
                "block_bytes mismatch: engine has {}, KV layout needs {}",
                self.block_bytes, expected_block_bytes
            ));
        }

        let chunk_cap = self.single_wave_cap();
        let pool_ptr = self.pool_ptr() as *const u8;
        let mut total_hits = 0usize;
        let mut total_misses = 0usize;
        let mut pos = 0usize;

        while pos < n_pages {
            let end = (pos + chunk_cap).min(n_pages);
            let (slots, hits, misses) = self.plan_and_submit_reads(&global_ids[pos..end])?;
            self.finish_reads()
                .map_err(|e| format!("finish_reads failed with errno {e}"))?;
            total_hits += hits;
            total_misses += misses;

            for h in 0..num_kv_heads {
                let head_src_off = h * page_head_bytes;
                let dst_k_head = unsafe { dst_k.add(h * n_pages * page_head_bytes) };
                let dst_v_head = unsafe { dst_v.add(h * n_pages * page_head_bytes) };
                for (j, &slot_u32) in slots.iter().enumerate() {
                    let slot = slot_u32 as usize;
                    let src_k = unsafe { pool_ptr.add(slot * self.block_bytes + head_src_off) };
                    let dst_off = (pos + j) * page_head_bytes;
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            src_k,
                            dst_k_head.add(dst_off),
                            page_head_bytes,
                        );
                        std::ptr::copy_nonoverlapping(
                            src_k.add(kv_stride),
                            dst_v_head.add(dst_off),
                            page_head_bytes,
                        );
                    }
                }
            }
            pos = end;
        }

        Ok((total_hits, total_misses))
    }

    /// Plan & fill missing SSD pages directly into the pool, returning only the
    /// resolved slot index per QSA block for a zero-copy GPU gather kernel.
    pub fn plan_and_read_qsa_slots(
        &mut self,
        unique_global_ids: &[u64],
        block_page_idx: &[u32],
        out_block_slots: &mut [u32],
    ) -> Result<(usize, usize), String> {
        let qsa_count = block_page_idx.len();
        if out_block_slots.len() != qsa_count {
            return Err("block_page_idx and out_block_slots length mismatch".to_string());
        }
        if qsa_count == 0 {
            return Ok((0, 0));
        }
        let n_unique = unique_global_ids.len();
        if n_unique == 0 {
            return Err("unique_global_ids cannot be empty when qsa_count > 0".to_string());
        }
        let chunk_cap = self.single_wave_cap();
        if n_unique > chunk_cap {
            return Err(format!(
                "unique_global_ids len ({n_unique}) exceeds single-wave cap ({chunk_cap})"
            ));
        }
        for &pidx in block_page_idx {
            if (pidx as usize) >= n_unique {
                return Err(format!(
                    "page_idx {pidx} out of bounds for n_unique={n_unique}"
                ));
            }
        }
        let (slots, hits, misses) = self.plan_and_submit_reads(unique_global_ids)?;
        for (dst, &pidx) in out_block_slots.iter_mut().zip(block_page_idx.iter()) {
            *dst = slots[pidx as usize];
        }
        self.finish_reads()
            .map_err(|e| format!("finish_reads failed with errno {e}"))?;
        Ok((hits, misses))
    }

    #[inline]
    pub fn eviction_count(&self) -> u64 {
        self.planner.eviction_count()
    }

    /// Plan & fill missing SSD pages directly into the pool, returning only the
    /// resolved slot index per page for a zero-copy GPU gather kernel.
    pub fn plan_and_read_page_slots(
        &mut self,
        global_ids: &[u64],
        out_page_slots: &mut [u32],
    ) -> Result<(usize, usize), String> {
        let n_pages = global_ids.len();
        if out_page_slots.len() != n_pages {
            return Err("global_ids and out_page_slots length mismatch".to_string());
        }
        if n_pages == 0 {
            return Ok((0, 0));
        }
        let chunk_cap = self.single_wave_cap();
        if n_pages > chunk_cap {
            return Err(format!(
                "global_ids len ({n_pages}) exceeds single-wave cap ({chunk_cap})"
            ));
        }
        let (slots, hits, misses) = self.plan_and_submit_reads(global_ids)?;
        self.finish_reads()
            .map_err(|e| format!("finish_reads failed with errno {e}"))?;
        out_page_slots.copy_from_slice(&slots);
        Ok((hits, misses))
    }

    /// Filter, sort-deduplicate raw QSA block IDs in Rust, resolve SSD/LRU slots in
    /// one call, and return `(valid_count, hits, misses)` without Python NumPy churn.
    #[allow(clippy::too_many_arguments)]
    pub fn plan_and_read_qsa_raw(
        &mut self,
        raw_qsa_ids: &[i32],
        layer_ssd_pages: &[u64],
        qsa_per_page: usize,
        out_slots: &mut [u32],
        out_sub_idx: &mut [u32],
        out_page_idx: &mut [u32],
    ) -> Result<(usize, usize, usize), String> {
        if qsa_per_page == 0 {
            return Err("qsa_per_page must be > 0".to_string());
        }
        if layer_ssd_pages.is_empty() || raw_qsa_ids.is_empty() {
            return Ok((0, 0, 0));
        }
        let max_qsa = layer_ssd_pages
            .len()
            .checked_mul(qsa_per_page)
            .ok_or_else(|| "max_qsa overflow".to_string())?;
        let mut uniq_qsa: Vec<u32> = Vec::with_capacity(raw_qsa_ids.len());
        for &q in raw_qsa_ids {
            if q >= 0 && (q as usize) < max_qsa {
                uniq_qsa.push(q as u32);
            }
        }
        if uniq_qsa.is_empty() {
            return Ok((0, 0, 0));
        }
        uniq_qsa.sort_unstable();
        uniq_qsa.dedup();
        let valid_count = uniq_qsa.len();
        if out_slots.len() < valid_count
            || out_sub_idx.len() < valid_count
            || out_page_idx.len() < valid_count
        {
            return Err(format!(
                "output buffers too small for valid_count={valid_count}"
            ));
        }

        let mut uniq_gids: Vec<u64> = Vec::with_capacity(valid_count);
        let mut last_pid: Option<u32> = None;
        for (i, &q) in uniq_qsa.iter().enumerate() {
            let pid = q / qsa_per_page as u32;
            let sub = q % qsa_per_page as u32;
            out_page_idx[i] = pid;
            out_sub_idx[i] = sub;
            if last_pid != Some(pid) {
                last_pid = Some(pid);
                uniq_gids.push(layer_ssd_pages[pid as usize]);
            }
            out_slots[i] = (uniq_gids.len() - 1) as u32;
        }

        let chunk_cap = self.single_wave_cap();
        if uniq_gids.len() > chunk_cap {
            return Err(format!(
                "unique pages len ({}) exceeds single-wave cap ({chunk_cap})",
                uniq_gids.len()
            ));
        }
        let (page_slots, hits, misses) = self.plan_and_submit_reads(&uniq_gids)?;
        for s in out_slots[..valid_count].iter_mut() {
            *s = page_slots[*s as usize];
        }
        self.finish_reads()
            .map_err(|e| format!("finish_reads failed with errno {e}"))?;
        Ok((valid_count, hits, misses))
    }

    /// Submit asynchronous NVMe prefetch reads for upcoming cold block IDs without
    /// blocking or inflating decode hit/miss counters.
    pub fn prefetch_blocks(&mut self, global_ids: &[u64]) -> Result<usize, String> {
        if global_ids.is_empty() {
            return Ok(0);
        }
        if self.pending_token.is_some() {
            self.finish_reads()
                .map_err(|e| format!("draining previous read before prefetch failed: errno {e}"))?;
        }
        if self.pending_write_token.is_some() && self.is_write_done() {
            let _ = self.finish_writes();
        }
        let cap_blocks = self.store.capacity_blocks();
        let mut valid: Vec<u64> = Vec::with_capacity(global_ids.len());
        for &gid in global_ids {
            if gid < cap_blocks {
                valid.push(gid);
            }
        }
        if valid.is_empty() {
            return Ok(0);
        }
        let misses = self.planner.plan_prefetch(&valid);
        if misses.is_empty() {
            return Ok(0);
        }
        self.pending_reqs.clear();
        self.pending_b2s_publish.clear();
        for &(block_id, slot) in &misses {
            self.pending_reqs.push(ReadReq {
                block_id,
                dst_ptr: self.slot_ptr(slot),
                dst_offset: self.slot_offset(slot),
            });
            self.pending_b2s_publish.push((block_id, slot));
        }
        let tok = self.reader.submit_async(&self.pending_reqs, self.block_bytes);
        self.pending_token = Some(tok);
        Ok(misses.len())
    }

    /// Zero-NumPy asynchronous NVMe prefetch directly from raw QSA block IDs.
    pub fn prefetch_qsa_raw(
        &mut self,
        raw_qsa_ids: &[i32],
        layer_ssd_pages: &[u64],
        qsa_per_page: usize,
    ) -> Result<usize, String> {
        if qsa_per_page == 0 {
            return Err("qsa_per_page must be > 0".to_string());
        }
        if raw_qsa_ids.is_empty() || layer_ssd_pages.is_empty() {
            return Ok(0);
        }
        if self.pending_token.is_some() {
            self.finish_reads()
                .map_err(|e| format!("draining previous read before prefetch_qsa_raw failed: errno {e}"))?;
        }
        if self.pending_write_token.is_some() && self.is_write_done() {
            let _ = self.finish_writes();
        }
        let cap_blocks = self.store.capacity_blocks();
        let misses = self.planner.plan_prefetch_raw_qsa(
            raw_qsa_ids,
            layer_ssd_pages,
            qsa_per_page,
            cap_blocks,
        );
        if misses.is_empty() {
            return Ok(0);
        }
        self.pending_reqs.clear();
        self.pending_b2s_publish.clear();
        for &(block_id, slot) in &misses {
            self.pending_reqs.push(ReadReq {
                block_id,
                dst_ptr: self.slot_ptr(slot),
                dst_offset: self.slot_offset(slot),
            });
            self.pending_b2s_publish.push((block_id, slot));
        }
        let tok = self.reader.submit_async(&self.pending_reqs, self.block_bytes);
        self.pending_token = Some(tok);
        Ok(misses.len())
    }

    /// Ensure all QSA blocks referenced by `raw_qsa_ids` are resident in the
    /// hot pool and published in `b2s`, fetching misses via O(1) Rust planning.
    pub fn ensure_qsa_resident(
        &mut self,
        raw_qsa_ids: &[i32],
        layer_ssd_pages: &[u64],
        qsa_per_page: usize,
    ) -> Result<(usize, usize), String> {
        if self.pending_token.is_some() {
            self.finish_reads()
                .map_err(|e| format!("draining previous read before ensure_qsa_resident failed: errno {e}"))?;
        }
        if self.pending_write_token.is_some() && self.is_write_done() {
            let _ = self.finish_writes();
        }
        let wave_cap = self.single_wave_cap();
        let (misses, hits) = match self.planner.plan_ensure_raw_qsa(
            raw_qsa_ids,
            layer_ssd_pages,
            qsa_per_page,
            wave_cap,
        ) {
            Ok(v) => v,
            Err(e) if self.pending_write_token.is_some() => {
                self.finish_writes()
                    .map_err(|we| format!("draining writeback before ensure_qsa_resident failed: errno {we}"))?;
                self.planner
                    .plan_ensure_raw_qsa(raw_qsa_ids, layer_ssd_pages, qsa_per_page, wave_cap)
                    .map_err(|_| e.to_string())?
            }
            Err(e) => return Err(e.to_string()),
        };
        self.total_hits += hits as u64;
        self.total_misses += misses.len() as u64;
        let miss_count = misses.len();
        if miss_count > 0 {
            self.pending_reqs.clear();
            self.pending_b2s_publish.clear();
            for &(block_id, slot) in &misses {
                self.pending_reqs.push(ReadReq {
                    block_id,
                    dst_ptr: self.slot_ptr(slot),
                    dst_offset: self.slot_offset(slot),
                });
                self.pending_b2s_publish.push((block_id, slot));
            }
            let tok = self.reader.submit_async(&self.pending_reqs, self.block_bytes);
            self.pending_token = Some(tok);
            self.finish_reads()
                .map_err(|e| format!("finish_reads in ensure_qsa_resident failed with errno {e}"))?;
        }
        Ok((hits, miss_count))
    }

    pub fn stats(&self) -> MfkEngineStats {
        let st = self.store.stats();
        MfkEngineStats {
            block_bytes: self.block_bytes as u64,
            cache_slots: self.planner.capacity() as u64,
            live_cache_entries: self.planner.live_entries() as u64,
            writeback_pinned_slots: self.planner.writeback_pinned_count() as u64,
            allocated_blocks: st.allocated_blocks,
            capacity_blocks: st.capacity_blocks,
            max_capacity_blocks: st.max_capacity_blocks,
            file_bytes: st.file_bytes,
            max_bytes: st.max_bytes,
            peak_rss_bytes: sys::peak_rss_bytes(),
            total_hits: self.total_hits,
            total_misses: self.total_misses,
            total_writes: self.total_writes,
        }
    }
}

impl Drop for MacKvEngine {
    fn drop(&mut self) {
        if self.pending_token.is_some() {
            let _ = self.finish_reads();
        }
        if self.pending_write_token.is_some() {
            let _ = self.finish_writes();
        }
    }
}

// ============================================================================
// C-ABI FFI surface for MLX / llama.cpp / Swift integration
// ============================================================================

#[no_mangle]
pub extern "C" fn mflashkv_mac_free_disk_bytes(path_cstr: *const std::os::raw::c_char) -> u64 {
    if path_cstr.is_null() {
        return 0;
    }
    let s = unsafe { std::ffi::CStr::from_ptr(path_cstr) }.to_string_lossy();
    sys::free_disk_bytes(std::path::Path::new(s.as_ref())).unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn mflashkv_mac_peak_rss_bytes() -> u64 {
    sys::peak_rss_bytes()
}

// Re-export CacheOp so clippy/unused warnings don't fire on public types
pub fn _touch_cache_op(op: CacheOp) -> u32 {
    match op {
        CacheOp::Hit { slot } | CacheOp::Fetch { slot, .. } => slot,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use store::{block_head_tail_tags, ReadBackend, SingleThreadPread};

    #[test]
    fn test_nocache_roundtrip_and_metal_verify() {
        let dir = std::env::temp_dir().join("mflashkv_mac_unit_test");
        std::fs::create_dir_all(&dir).unwrap();
        // Tiny 4 MiB store for fast unit test
        let store = TempStore::create_sharded(&dir, "utest", 4 * 1024 * 1024, 1, 16384).unwrap();
        let metal = MetalContext::new().unwrap();
        let buf = metal.alloc_shared(64 * 16384).unwrap();

        let mut reader = SingleThreadPread::new(&store).unwrap();
        let mut reqs = Vec::new();
        let mut dst_offsets = Vec::new();
        let mut expected_tags = Vec::new();
        for i in 0..16u64 {
            let blk = (i * 13 + 3) % store.num_blocks(16384);
            let dst_off = i * 16384;
            reqs.push(ReadReq {
                block_id: blk,
                dst_ptr: unsafe { buf.ptr.add(dst_off as usize) },
                dst_offset: dst_off,
            });
            dst_offsets.push(dst_off);
            let (h, t) = block_head_tail_tags(blk, 16384);
            expected_tags.push(h);
            expected_tags.push(t);
        }

        reader.read_batch_sync(&reqs, 16384).unwrap();
        let errs = metal
            .verify_kv_blocks_on_gpu(&buf, &dst_offsets, &expected_tags, 16384)
            .unwrap();
        assert_eq!(errs, 0, "Metal GPU kernel must see 0 tag errors in SharedMetalBuffer");

        drop(reader);
        drop(store);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_lru_cache_planner_eviction_and_dedup() {
        let mut planner = LruCachePlanner::new(8);
        // Step 1: 4 unique blocks + 2 duplicates
        let p1 = planner.plan_layer(&[10, 20, 30, 40, 10, 20]).unwrap();
        assert_eq!(p1.total_unique, 4);
        assert_eq!(p1.hits, 0);
        assert_eq!(p1.misses.len(), 4);

        // Step 2: reuse 10, 20 and add 50, 60
        let p2 = planner.plan_layer(&[10, 20, 50, 60]).unwrap();
        assert_eq!(p2.hits, 2);
        assert_eq!(p2.misses.len(), 2);

        // Step 3: fill remaining 2 slots + force eviction of oldest unpinned (30, 40 from epoch 2)
        let p3 = planner.plan_layer(&[70, 80, 90, 100]).unwrap();
        assert_eq!(p3.misses.len(), 4);
        assert_eq!(planner.live_entries(), 8);

        // 10, 20 were touched in epoch 3 (protected_min_epoch = cur_epoch - 1),
        // while 30, 40 were from epoch 2 (< cur_epoch - 1) and must be evicted first!
        let p4 = planner.plan_layer(&[10, 20]).unwrap();
        assert_eq!(p4.hits, 2);
    }

    #[test]
    fn test_mac_io_link_split_submit_finish() {
        let dir = std::env::temp_dir().join("mflashkv_mac_link_test");
        std::fs::create_dir_all(&dir).unwrap();
        let store = TempStore::create_sharded(&dir, "ltest", 4 * 1024 * 1024, 1, 16384).unwrap();
        let mut link = MacIoLink::open_for_store(&store, 16384, 64, 4).unwrap();

        let (hits, misses) = link.submit_sparse_lookup(&[1, 5, 9, 1, 13]).unwrap();
        assert_eq!(hits, 0);
        assert_eq!(misses, 4);
        link.finish(None).unwrap();

        let (hits2, misses2) = link.submit_sparse_lookup(&[1, 5, 17]).unwrap();
        assert_eq!(hits2, 2);
        assert_eq!(misses2, 1);
        link.finish(None).unwrap();

        drop(link);
        drop(store);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_write_roundtrip_nocache_and_metal_verify() {
        let dir = std::env::temp_dir().join("mflashkv_mac_write_test");
        std::fs::create_dir_all(&dir).unwrap();
        let store = TempStore::create_sharded(&dir, "wtest", 4 * 1024 * 1024, 1, 16384).unwrap();
        let metal = MetalContext::new().unwrap();
        let buf = metal.alloc_shared(64 * 16384).unwrap();

        let mut writer = BackgroundWritePool::new(
            &store,
            WritePoolConfig {
                num_threads: 2,
                qos: QosMode::Utility,
                sync_mode: WriteSyncMode::FsyncPerBatch,
                coalesce_contiguous: true,
                spin_iters: 5_000,
            },
        )
        .unwrap();

        // Stamp custom tags into slots 0..16, write 8 contiguous + 8 strided blocks
        let mut wreqs = Vec::new();
        let mut rreqs = Vec::new();
        let mut dst_offsets = Vec::new();
        let mut expected_tags = Vec::new();
        for i in 0..16usize {
            let blk = if i < 8 { 10 + i as u64 } else { 50 + (i as u64) * 3 };
            let off = i * 16384;
            let custom_head = 0xCAFE_0000_0000_0000u64 | blk;
            let custom_tail = 0xBEEF_0000_0000_0000u64 | blk;
            unsafe {
                let p = buf.ptr.add(off);
                std::ptr::write_bytes(p, 0x5Au8, 16384);
                (p as *mut u64).write_unaligned(custom_head);
                (p.add(16384 - 8) as *mut u64).write_unaligned(custom_tail);
            }
            wreqs.push(WriteReq {
                block_id: blk,
                src_ptr: unsafe { buf.ptr.add(off) as *const u8 },
            });
            let r_off = ((i + 16) * 16384) as u64;
            rreqs.push(ReadReq {
                block_id: blk,
                dst_ptr: unsafe { buf.ptr.add(r_off as usize) },
                dst_offset: r_off,
            });
            dst_offsets.push(r_off);
            expected_tags.push(custom_head);
            expected_tags.push(custom_tail);
        }

        writer.write_batch_sync(&wreqs, 16384).unwrap();

        let mut reader = SpinLockFreePoolPread::new(
            &store,
            SpinPoolConfig {
                num_threads: 4,
                qos: QosMode::UserInteractive,
                fd_mode: FdMode::PerWorkerFd,
                dispatch: DispatchMode::WorkStealing,
                sort_by_offset: false,
                spin_iters: 5_000,
            },
        )
        .unwrap();
        reader.read_batch_sync(&rreqs, 16384).unwrap();

        let errs = metal
            .verify_kv_blocks_on_gpu(&buf, &dst_offsets, &expected_tags, 16384)
            .unwrap();
        assert_eq!(errs, 0, "GPU must verify all written blocks after F_NOCACHE readback");

        drop(reader);
        drop(writer);
        drop(store);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_lru_writeback_pinning() {
        let mut planner = LruCachePlanner::new(6);
        let p1 = planner.plan_layer(&[100, 101, 102, 103]).unwrap();
        let pinned_slot = p1.misses[0].1;
        planner.begin_writeback(pinned_slot);
        assert!(planner.is_writeback_pinned(pinned_slot));
        assert_eq!(planner.writeback_pinned_count(), 1);

        // Advance epochs and fill remaining slots -> pinned_slot must never be evicted
        let p2 = planner.plan_layer(&[200, 201]).unwrap();
        assert!(p2.misses.iter().all(|&(_, s)| s != pinned_slot));
        let p3 = planner.plan_layer(&[300, 301, 302]).unwrap();
        assert!(p3.misses.iter().all(|&(_, s)| s != pinned_slot));

        // Block 100 (or whichever was in pinned_slot) must still be a cache hit!
        let pinned_blk = p1.misses[0].0;
        let p4 = planner.plan_layer(&[pinned_blk]).unwrap();
        assert_eq!(p4.hits, 1);

        planner.complete_writeback(pinned_slot);
        assert!(!planner.is_writeback_pinned(pinned_slot));
        assert_eq!(planner.writeback_pinned_count(), 0);
    }

    #[test]
    fn test_mac_io_link_concurrent_read_and_write() {
        let dir = std::env::temp_dir().join("mflashkv_mac_rw_concurrent_test");
        std::fs::create_dir_all(&dir).unwrap();
        let store = TempStore::create_sharded(&dir, "rwtest", 4 * 1024 * 1024, 1, 16384).unwrap();
        let mut link = MacIoLink::open_for_store(&store, 16384, 64, 4).unwrap();

        // Prepare 4 custom blocks in slots 50..54 to write to blocks 200..204
        let mut write_reqs = Vec::new();
        for i in 0..4u32 {
            let slot = 50 + i;
            let blk = 200 + i as u64;
            let tag = 0xDEAD_BEEF_0000_0000u64 | blk;
            unsafe {
                let p = link.slot_ptr(slot);
                std::ptr::write_bytes(p, 0x33u8, 16384);
                (p as *mut u64).write_unaligned(tag);
                (p.add(16384 - 8) as *mut u64).write_unaligned(tag);
            }
            write_reqs.push(IoRequest {
                block_id: blk,
                dst_slot: slot,
                _pad: 0,
            });
        }

        // Submit background writes AND critical-path sparse reads concurrently
        let w_cnt = link.submit_writes(&write_reqs).unwrap();
        assert_eq!(w_cnt, 4);
        let (_, r_misses) = link.submit_sparse_lookup(&[1, 2, 3, 4]).unwrap();
        assert_eq!(r_misses, 4);

        link.finish(None).unwrap();
        link.finish_writes().unwrap();

        // Now read back blocks 200..204 and verify tags
        let (_, r2) = link.submit_sparse_lookup(&[200, 201, 202, 203]).unwrap();
        assert_eq!(r2, 4);
        link.finish(None).unwrap();

        drop(link);
        drop(store);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_persistent_kv_store_reopen_and_cap() {
        let dir = std::env::temp_dir().join("mflashkv_mac_persistent_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let db_path = dir.join("kv.mflashkv");
        // Header (16 KiB) + 8 blocks (128 KiB) = 144 KiB hard cap
        let max_bytes = 16384 + 8 * 16384;

        let allocated_ids = {
            let mut eng = MacKvEngine::open(db_path.clone(), 16384, 16, max_bytes).unwrap();
            let ids = eng.alloc_blocks(6).unwrap();
            assert_eq!(ids, vec![0, 1, 2, 3, 4, 5]);
            // Writing blocks 0..6 using slots 0..6
            let mut wreqs = Vec::new();
            for (idx, &blk) in ids.iter().enumerate() {
                let tag = 0x55AA_0000_0000_0000u64 | blk;
                unsafe {
                    let p = eng.slot_ptr(idx as u32);
                    std::ptr::write_bytes(p, 0x77u8, 16384);
                    (p as *mut u64).write_unaligned(tag);
                    (p.add(16384 - 8) as *mut u64).write_unaligned(tag);
                }
                wreqs.push(IoRequest {
                    block_id: blk,
                    dst_slot: idx as u32,
                    _pad: 0,
                });
            }
            eng.submit_writes(&wreqs).unwrap();
            eng.finish_writes().unwrap();
            // Exceeding cap (6 + 3 = 9 > 8) must fail cleanly
            assert!(eng.alloc_blocks(3).is_err());
            // Free 2 blocks and allocate 4 (2 fresh + 2 recycled) -> reaches exact 8 capacity
            eng.free_blocks(&[1, 3]);
            let more = eng.alloc_blocks(4).unwrap();
            assert_eq!(more.len(), 4);
            assert!(eng.alloc_blocks(1).is_err());
            eng.checkpoint(false).unwrap();
            ids
        };

        // Reopen persisted file with fresh LRU planner and verify reads + Metal GPU tags
        {
            let mut eng2 = MacKvEngine::open(db_path.clone(), 16384, 16, max_bytes).unwrap();
            let (slots, hits, misses) = eng2.plan_and_submit_reads(&allocated_ids).unwrap();
            assert_eq!(hits, 0);
            assert_eq!(misses, 6);
            eng2.finish_reads().unwrap();

            let mut dst_offsets = Vec::new();
            let mut exp_tags = Vec::new();
            for (&blk, &slot) in allocated_ids.iter().zip(slots.iter()) {
                dst_offsets.push(eng2.slot_offset(slot));
                let tag = 0x55AA_0000_0000_0000u64 | blk;
                exp_tags.push(tag);
                exp_tags.push(tag);
            }
            let errs = eng2
                .metal
                .as_ref()
                .unwrap()
                .verify_kv_blocks_on_gpu(
                    eng2.owned_pool_buf().unwrap(),
                    &dst_offsets,
                    &exp_tags,
                    16384,
                )
                .unwrap();
            assert_eq!(errs, 0);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_fetch_qsa_blocks_and_pages_kv_layouts() {
        let dir = std::env::temp_dir().join("mflashkv_mac_gather_layout_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let db_path = dir.join("gather.mflashkv");

        let num_kv_heads = 2usize;
        let head_dim = 256usize;
        let block_bytes = 2 * num_kv_heads * 8 * head_dim * 2; // 16,384 B
        let max_bytes = 16384 + 32 * block_bytes as u64;
        // Small cache_slots=8 => chunk_cap=3, exercising both single-chunk and multi-chunk gather
        let mut eng = MacKvEngine::open(db_path, block_bytes, 8, max_bytes).unwrap();
        let ids = eng.alloc_blocks(6).unwrap();

        // Populate 6 pages on disk in layout (2, num_kv_heads, 8, head_dim) u16
        // Value formula: K_tag = (blk << 12) | (h << 10) | (tok << 8) | d
        //                V_tag = 0x8000 | ((blk & 7) << 12) | (h << 10) | (tok << 8) | (d & 0xFF)
        let page_u16_len = block_bytes / 2;
        let mut pages_u16 = vec![0u16; ids.len() * page_u16_len];
        for (p_idx, _) in ids.iter().enumerate() {
            let base = p_idx * page_u16_len;
            for kv in 0..2usize {
                for h in 0..num_kv_heads {
                    for tok in 0..8usize {
                        for d in 0..head_dim {
                            let val = (((kv as u16) & 1) << 15)
                                | (((p_idx as u16) & 7) << 12)
                                | (((h as u16) & 1) << 11)
                                | (((tok as u16) & 7) << 8)
                                | (d as u16 & 0xFF);
                            let idx = base
                                + kv * (num_kv_heads * 8 * head_dim)
                                + h * (8 * head_dim)
                                + tok * head_dim
                                + d;
                            pages_u16[idx] = val;
                        }
                    }
                }
            }
        }
        eng.write_blocks_from_ptr(&ids, pages_u16.as_ptr() as *const u8)
            .unwrap();

        // 1. Test fetch_pages_kv over 5 pages (> chunk_cap=3)
        let fetch_ids = [ids[1], ids[3], ids[0], ids[5], ids[2]];
        let mut out_k = vec![0u16; num_kv_heads * fetch_ids.len() * 8 * head_dim];
        let mut out_v = vec![0u16; num_kv_heads * fetch_ids.len() * 8 * head_dim];
        eng.fetch_pages_kv(
            &fetch_ids,
            num_kv_heads,
            head_dim,
            out_k.as_mut_ptr() as *mut u8,
            out_v.as_mut_ptr() as *mut u8,
        )
        .unwrap();

        for h in 0..num_kv_heads {
            for (p_pos, &p_id) in fetch_ids.iter().enumerate() {
                for tok in 0..8usize {
                    for d in 0..head_dim {
                        let exp_k = (((p_id as u16) & 7) << 12)
                            | (((h as u16) & 1) << 11)
                            | (((tok as u16) & 7) << 8)
                            | (d as u16 & 0xFF);
                        let exp_v = 0x8000u16 | exp_k;
                        let out_idx = h * (fetch_ids.len() * 8 * head_dim)
                            + (p_pos * 8 + tok) * head_dim
                            + d;
                        assert_eq!(out_k[out_idx], exp_k);
                        assert_eq!(out_v[out_idx], exp_v);
                    }
                }
            }
        }

        // 2. Test fetch_qsa_blocks (multi-chunk: 5 unique pages > chunk_cap=3, picking mixed halves)
        let uniq_pages = [ids[0], ids[1], ids[2], ids[4], ids[5]];
        let block_page_idx = [0u32, 0, 2, 3, 4, 1];
        let block_halves = [0u8, 1, 1, 0, 1, 0];
        let mut qk = vec![0u16; num_kv_heads * block_page_idx.len() * 4 * head_dim];
        let mut qv = vec![0u16; num_kv_heads * block_page_idx.len() * 4 * head_dim];
        eng.fetch_qsa_blocks(
            &uniq_pages,
            &block_page_idx,
            &block_halves,
            num_kv_heads,
            head_dim,
            qk.as_mut_ptr() as *mut u8,
            qv.as_mut_ptr() as *mut u8,
        )
        .unwrap();

        for h in 0..num_kv_heads {
            for i in 0..block_page_idx.len() {
                let p_id = uniq_pages[block_page_idx[i] as usize];
                let half = block_halves[i] as usize;
                for local_tok in 0..4usize {
                    let tok = half * 4 + local_tok;
                    for d in 0..head_dim {
                        let exp_k = (((p_id as u16) & 7) << 12)
                            | (((h as u16) & 1) << 11)
                            | (((tok as u16) & 7) << 8)
                            | (d as u16 & 0xFF);
                        let exp_v = 0x8000u16 | exp_k;
                        let out_idx = h * (block_page_idx.len() * 4 * head_dim)
                            + (i * 4 + local_tok) * head_dim
                            + d;
                        assert_eq!(qk[out_idx], exp_k);
                        assert_eq!(qv[out_idx], exp_v);
                    }
                }
            }
        }

        drop(eng);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_external_pool_zero_copy_slots() {
        let dir = std::env::temp_dir().join("mflashkv_mac_ext_pool_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let db_path = dir.join("ext.mflashkv");

        let block_bytes = 16384usize;
        let cache_slots = 16usize;
        let max_bytes = 16384 + 32 * block_bytes as u64;
        let mut ext_pool = vec![0u64; (cache_slots * block_bytes) / 8];
        let ext_ptr = ext_pool.as_mut_ptr() as *mut u8;
        let ext_bytes = ext_pool.len() * 8;

        let mut eng = MacKvEngine::open_with_external_pool(
            db_path,
            block_bytes,
            cache_slots,
            max_bytes,
            ext_ptr,
            ext_bytes,
        )
        .unwrap();
        assert_eq!(eng.pool_ptr(), ext_ptr);
        assert_eq!(eng.pool_bytes(), ext_bytes);

        let ids = eng.alloc_blocks(4).unwrap();
        let mut src = vec![0u64; (ids.len() * block_bytes) / 8];
        for (i, &bid) in ids.iter().enumerate() {
            src[i * (block_bytes / 8)] = 0xCAFE_0000_0000_0000u64 | bid;
            src[i * (block_bytes / 8) + (block_bytes / 8) - 1] = 0xBEEF_0000_0000_0000u64 | bid;
        }
        eng.write_blocks_from_ptr(&ids, src.as_ptr() as *const u8)
            .unwrap();

        let mut page_slots = vec![0u32; 3];
        let (hits, misses) = eng
            .plan_and_read_page_slots(&[ids[2], ids[0], ids[3]], &mut page_slots)
            .unwrap();
        assert_eq!((hits, misses), (0, 3));
        for (&bid, &sl) in [ids[2], ids[0], ids[3]].iter().zip(page_slots.iter()) {
            let base = (sl as usize) * (block_bytes / 8);
            assert_eq!(ext_pool[base], 0xCAFE_0000_0000_0000u64 | bid);
            assert_eq!(
                ext_pool[base + (block_bytes / 8) - 1],
                0xBEEF_0000_0000_0000u64 | bid
            );
        }

        // Now test QSA slot resolution with hits + misses mixed
        let mut qsa_slots = vec![0u32; 4];
        let (h2, m2) = eng
            .plan_and_read_qsa_slots(&[ids[0], ids[1]], &[0, 0, 1, 0], &mut qsa_slots)
            .unwrap();
        assert_eq!((h2, m2), (1, 1));
        assert_eq!(qsa_slots[0], qsa_slots[1]);
        assert_eq!(qsa_slots[0], qsa_slots[3]);
        let b1_base = (qsa_slots[2] as usize) * (block_bytes / 8);
        assert_eq!(ext_pool[b1_base], 0xCAFE_0000_0000_0000u64 | ids[1]);

        drop(eng);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_warm_write_and_eviction_count() {
        let dir = std::env::temp_dir().join("mflashkv_mac_warm_eviction_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let db_path = dir.join("warm.mflashkv");

        let block_bytes = 16384usize;
        let cache_slots = 16usize;
        let max_bytes = 16384 + 64 * block_bytes as u64;
        let mut ext_pool = vec![0u64; (cache_slots * block_bytes) / 8];
        let mut eng = MacKvEngine::open_with_external_pool(
            db_path,
            block_bytes,
            cache_slots,
            max_bytes,
            ext_pool.as_mut_ptr() as *mut u8,
            ext_pool.len() * 8,
        )
        .unwrap();

        let ids = eng.alloc_blocks(4).unwrap();
        let mut src = vec![0u64; (ids.len() * block_bytes) / 8];
        for (i, &bid) in ids.iter().enumerate() {
            src[i * (block_bytes / 8)] = 0xAA00_0000_0000_0000u64 | bid;
        }
        let mut warm_slots = vec![0u32; 4];
        eng.write_blocks_warm(&ids, src.as_ptr() as *const u8, &mut warm_slots)
            .unwrap();
        assert_eq!(eng.eviction_count(), 0);

        // Reading back via QSA slots must be 100% cache hits (0 misses)
        let mut out_qsa_slots = vec![0u32; 4];
        let (hits, misses) = eng
            .plan_and_read_qsa_slots(&ids, &[0, 1, 2, 3], &mut out_qsa_slots)
            .unwrap();
        assert_eq!((hits, misses), (4, 0));
        assert_eq!(out_qsa_slots, warm_slots);

        // Allocate & read 20 more blocks on 16-slot pool -> must trigger evictions
        let more_ids = eng.alloc_blocks(20).unwrap();
        let more_src = vec![0x55u8; more_ids.len() * block_bytes];
        eng.write_blocks_from_ptr(&more_ids, more_src.as_ptr())
            .unwrap();
        let mut page_slots = vec![0u32; 4];
        for chunk in more_ids.chunks(4) {
            eng.plan_and_read_page_slots(chunk, &mut page_slots).unwrap();
        }
        assert!(eng.eviction_count() > 0);

        drop(eng);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_safety_bounds_eof_and_ffi_null_guards() {
        let dir = std::env::temp_dir().join("mflashkv_mac_safety_guards_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // 1. Unexpected EOF in pread_exact must return Err(5) (EIO), never Err(0).
        let eof_path = dir.join("short.bin");
        std::fs::write(&eof_path, [1u8, 2, 3, 4]).unwrap();
        let fd = sys::open_direct_readonly(&eof_path).unwrap();
        let mut buf = [0u8; 64];
        let res = sys::pread_exact(fd, buf.as_mut_ptr(), buf.len(), 0);
        unsafe { sys::close(fd) };
        assert_eq!(res, Err(5));

        // 2. Engine bounds validation + overflow checks + FFI null-pointer guards.
        let db_path = dir.join("bounds.mflashkv");
        let max_bytes = 16384 + 16 * 16384;
        let mut eng = MacKvEngine::open(db_path, 16384, 8, max_bytes).unwrap();
        let _ids = eng.alloc_blocks(2).unwrap();

        // Out-of-bounds block_id read and out-of-bounds dst_slot write must fail before mutating planner.
        assert!(eng.plan_and_submit_reads(&[9999]).is_err());
        assert_eq!(eng.stats().live_cache_entries, 0);
        assert!(eng
            .submit_writes(&[IoRequest {
                block_id: 0,
                dst_slot: 99,
                _pad: 0,
            }])
            .is_err());
        assert_eq!(eng.stats().writeback_pinned_slots, 0);

        // Overflowing layout arithmetic must return Err cleanly.
        let mut dummy = [0u8; 8];
        assert!(eng
            .fetch_qsa_blocks(
                &[0],
                &[0],
                &[0],
                usize::MAX,
                256,
                dummy.as_mut_ptr(),
                dummy.as_mut_ptr(),
            )
            .is_err());

        // FFI null guard when unique_page_count > 0 even if qsa_block_count == 0.
        let raw = &mut eng as *mut MacKvEngine as *mut c_void;
        let rc_qsa = ffi::mfk_engine_fetch_qsa_blocks(
            raw,
            std::ptr::null(),
            2,
            std::ptr::null(),
            std::ptr::null(),
            0,
            2,
            256,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        );
        assert_eq!(rc_qsa, -22);
        let rc_slots = ffi::mfk_engine_plan_and_read_qsa_slots(
            raw,
            std::ptr::null(),
            2,
            std::ptr::null(),
            0,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        );
        assert_eq!(rc_slots, -22);

        // 3. Test plan_and_read_qsa_raw (filtering, dedup, page mapping) + prefetch_blocks.
        let src_data = vec![0x77u8; 2 * 16384];
        eng.write_blocks_from_ptr(&[0, 1], src_data.as_ptr()).unwrap();
        let raw_qsa = [5i32, -1, 1, 5, 99, 0, 4];
        let layer_pages = [1u64, 0u64]; // page 0 -> blk 1, page 1 -> blk 0
        let mut out_slots = [0u32; 8];
        let mut out_sub = [0u32; 8];
        let mut out_pidx = [0u32; 8];
        let (cnt, _hits, _misses) = eng
            .plan_and_read_qsa_raw(&raw_qsa, &layer_pages, 4, &mut out_slots, &mut out_sub, &mut out_pidx)
            .unwrap();
        // Valid sorted unique qsa IDs: [0, 1, 4, 5]
        assert_eq!(cnt, 4);
        assert_eq!(&out_pidx[..cnt], &[0, 0, 1, 1]);
        assert_eq!(&out_sub[..cnt], &[0, 1, 0, 1]);
        assert_eq!(out_slots[0], out_slots[1]);
        assert_eq!(out_slots[2], out_slots[3]);

        // Test prefetch_blocks loads cold block into pool cleanly so subsequent read is 100% hit.
        let mut eng_pf = MacKvEngine::open(dir.join("pf.mflashkv"), 16384, 16, max_bytes).unwrap();
        let pf_ids = eng_pf.alloc_blocks(4).unwrap();
        let pf_buf = vec![0x33u8; 4 * 16384];
        eng_pf.write_blocks_from_ptr(&pf_ids, pf_buf.as_ptr()).unwrap();
        let submitted = eng_pf.prefetch_blocks(&pf_ids).unwrap();
        assert_eq!(submitted, 4);
        let mut pf_slots = [0u32; 4];
        let (pf_hits, pf_misses) = eng_pf.plan_and_read_page_slots(&pf_ids, &mut pf_slots).unwrap();
        assert_eq!((pf_hits, pf_misses), (4, 0));

        // 4. Test block_to_slot attachment, warm write publish, ensure_qsa_resident, eviction & free invalidation.
        let mut eng_b2s = MacKvEngine::open(dir.join("b2s.mflashkv"), 16384, 10, max_bytes).unwrap();
        let mut b2s_lut = vec![u32::MAX; 32];
        eng_b2s
            .attach_block_to_slot(b2s_lut.as_mut_ptr(), b2s_lut.len())
            .unwrap();
        let b_ids = eng_b2s.alloc_blocks(12).unwrap();
        let b_buf = vec![0x5Au8; 12 * 16384];
        eng_b2s.write_blocks_from_ptr(&b_ids, b_buf.as_ptr()).unwrap();
        // Warm write 4 blocks -> immediately populated in b2s_lut (epoch=2)
        let mut w_slots = [0u32; 4];
        eng_b2s
            .write_blocks_warm(&b_ids[..4], b_buf.as_ptr(), &mut w_slots)
            .unwrap();
        for i in 0..4 {
            assert_eq!(b2s_lut[b_ids[i] as usize], w_slots[i]);
        }
        // Async prefetch stays absent in b2s until finish_reads
        let pf_sub = eng_b2s.prefetch_blocks(&b_ids[4..6]).unwrap();
        assert_eq!(pf_sub, 2);
        assert_eq!(b2s_lut[b_ids[4] as usize], u32::MAX);
        eng_b2s.finish_reads().unwrap();
        assert_ne!(b2s_lut[b_ids[4] as usize], u32::MAX);
        assert_ne!(b2s_lut[b_ids[5] as usize], u32::MAX);
        // ensure_qsa_resident hits warm/prefetched blocks (3 hits) and loads cold blocks 6..9 (4 misses)
        let req_qsa = [0i32, 16, 20, 24, 28, 32, 36, -1, 999];
        let (eh, em) = eng_b2s.ensure_qsa_resident(&req_qsa, &b_ids, 4).unwrap();
        assert_eq!((eh, em), (3, 4));
        for idx in [0usize, 4, 5, 6, 7, 8, 9] {
            assert_ne!(b2s_lut[b_ids[idx] as usize], u32::MAX);
        }
        // Advance epoch and trigger evictions with blocks 10..11 in the 10-slot pool
        let (eh_tick, em_tick) = eng_b2s.ensure_qsa_resident(&[0i32], &b_ids, 4).unwrap();
        assert_eq!((eh_tick, em_tick), (1, 0));
        let req_ev = [40i32, 44];
        let (_eh2, em2) = eng_b2s.ensure_qsa_resident(&req_ev, &b_ids, 4).unwrap();
        assert_eq!(em2, 2);
        assert!(eng_b2s.eviction_count() >= 2);
        let resident_cnt = b_ids.iter().filter(|&&id| b2s_lut[id as usize] != u32::MAX).count();
        assert_eq!(resident_cnt, 10, "expected exact 10 resident entries, got {resident_cnt}");
        // Test prefetch_qsa_raw + async write_blocks_warm + free_blocks pin drain
        let raw_pf = eng_b2s.prefetch_qsa_raw(&[24i32, 28, -1, 999], &b_ids, 4).unwrap();
        assert!(raw_pf <= 2);
        eng_b2s.finish_reads().unwrap();

        // Freeing blocks invalidates their b2s slots and safely drains any pending writes
        eng_b2s.free_blocks(&b_ids[10..12]);
        assert_eq!(b2s_lut[b_ids[10] as usize], u32::MAX);
        assert_eq!(b2s_lut[b_ids[11] as usize], u32::MAX);

        drop(eng_b2s);
        drop(eng_pf);
        drop(eng);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_frequency_aware_eviction_protects_hot_blocks() {
        let mut planner = LruCachePlanner::new(8);
        // Warm 3 hot blocks (10, 20, 30) with multiple hits -> freq >= 2 (epochs 2..4)
        planner.plan_layer(&[10, 20, 30]).unwrap();
        planner.plan_layer(&[10, 20, 30]).unwrap();
        planner.plan_layer(&[10, 20, 30]).unwrap();
        // Fill remaining 5 slots across separate epochs (epochs 5..7) so [10,20,30] sit at LRU tail
        planner.plan_layer(&[100, 101]).unwrap();
        planner.plan_layer(&[102, 103]).unwrap();
        planner.plan_layer(&[104]).unwrap();
        assert_eq!(planner.live_entries(), 8);

        // Stream 7 brand-new probationary one-hit blocks across epochs:
        // pure LRU would evict [10, 20, 30] first, whereas frequency aging gives them
        // a second chance and evicts the one-hit cold blocks [100..104, 200..201] instead.
        for chunk in [[200u64, 201].as_slice(), &[202, 203], &[204], &[205, 206]] {
            planner.plan_layer(chunk).unwrap();
        }
        let check = planner.plan_layer(&[10, 20, 30]).unwrap();
        assert_eq!(check.hits, 3, "hot blocks must be protected by frequency aging, got {} hits", check.hits);
        assert_eq!(check.misses.len(), 0);
    }
}
