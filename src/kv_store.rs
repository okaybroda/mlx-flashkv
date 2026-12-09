use crate::store::{MIN_FREE_DISK_BYTES, SUB_BLOCK_BYTES};
use crate::sys;
use std::os::raw::c_int;
use std::path::{Path, PathBuf};

const HEADER_MAGIC: &[u8; 8] = b"MFLASHKV";
const HEADER_VERSION: u32 = 1;
const HEADER_META_BYTES: usize = 64;
const MAX_INLINE_FREE_IDS: usize = 2000;

#[derive(Debug, Clone)]
pub struct KvStoreConfig {
    pub path: PathBuf,
    pub block_bytes: usize,
    pub max_bytes: u64,
}

#[derive(Debug, Clone, Copy)]
pub struct KvStoreStats {
    pub block_bytes: usize,
    pub base_offset: u64,
    pub capacity_blocks: u64,
    pub max_capacity_blocks: u64,
    pub allocated_blocks: u64,
    pub free_list_blocks: u64,
    pub file_bytes: u64,
    pub max_bytes: u64,
}

pub struct KvStoreFile {
    path: PathBuf,
    fd: c_int,
    block_bytes: usize,
    base_offset: u64,
    max_bytes: u64,
    max_capacity_blocks: u64,
    capacity_blocks: u64,
    next_fresh_block: u64,
    free_list: Vec<u64>,
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

impl KvStoreFile {
    pub fn open_or_create(cfg: KvStoreConfig) -> Result<Self, String> {
        if cfg.block_bytes < SUB_BLOCK_BYTES || cfg.block_bytes % SUB_BLOCK_BYTES != 0 {
            return Err(format!(
                "block_bytes ({}) must be a multiple of 4096",
                cfg.block_bytes
            ));
        }
        let base_offset = cfg.block_bytes.max(16384) as u64;
        if cfg.max_bytes < base_offset + (2 * cfg.block_bytes as u64) {
            return Err(format!(
                "max_bytes ({}) too small for header + >=2 blocks",
                cfg.max_bytes
            ));
        }
        let free_disk = sys::free_disk_bytes(&cfg.path)?;
        if free_disk < MIN_FREE_DISK_BYTES {
            return Err(format!(
                "free disk {:.2} GiB < 20.00 GiB safety floor",
                free_disk as f64 / (1024.0 * 1024.0 * 1024.0)
            ));
        }

        let max_capacity_blocks = (cfg.max_bytes - base_offset) / cfg.block_bytes as u64;
        let existing_len = std::fs::metadata(&cfg.path).map(|m| m.len()).unwrap_or(0);

        if existing_len >= base_offset {
            let fd = sys::open_direct_readwrite(&cfg.path)?;
            let mut hdr = vec![0u8; base_offset as usize];
            if let Err(e) = sys::pread_exact(fd, hdr.as_mut_ptr(), hdr.len(), 0) {
                unsafe { sys::close(fd) };
                return Err(format!("failed reading header: errno {e}"));
            }
            let parsed = Self::parse_header(&hdr, cfg.block_bytes, cfg.max_bytes, max_capacity_blocks);
            match parsed {
                Ok((capacity_blocks, next_fresh_block, free_list)) => Ok(Self {
                    path: cfg.path,
                    fd,
                    block_bytes: cfg.block_bytes,
                    base_offset,
                    max_bytes: cfg.max_bytes,
                    max_capacity_blocks,
                    capacity_blocks,
                    next_fresh_block,
                    free_list,
                }),
                Err(e) => {
                    unsafe { sys::close(fd) };
                    Err(e)
                }
            }
        } else {
            let fd = sys::open_direct_create(&cfg.path)?;
            let mut store = Self {
                path: cfg.path,
                fd,
                block_bytes: cfg.block_bytes,
                base_offset,
                max_bytes: cfg.max_bytes,
                max_capacity_blocks,
                capacity_blocks: 0,
                next_fresh_block: 0,
                free_list: Vec::new(),
            };
            store.checkpoint(false)?;
            Ok(store)
        }
    }

    fn encode_header(&self) -> Vec<u8> {
        let mut hdr = vec![0u8; self.base_offset as usize];
        hdr[0..8].copy_from_slice(HEADER_MAGIC);
        hdr[8..12].copy_from_slice(&HEADER_VERSION.to_le_bytes());
        hdr[12..16].copy_from_slice(&(self.block_bytes as u32).to_le_bytes());
        hdr[16..24].copy_from_slice(&self.capacity_blocks.to_le_bytes());
        hdr[24..32].copy_from_slice(&self.next_fresh_block.to_le_bytes());
        hdr[32..40].copy_from_slice(&self.max_bytes.to_le_bytes());
        let saved_free = self.free_list.len().min(MAX_INLINE_FREE_IDS);
        hdr[40..48].copy_from_slice(&(saved_free as u64).to_le_bytes());
        for (i, &blk) in self.free_list.iter().take(saved_free).enumerate() {
            let off = HEADER_META_BYTES + i * 8;
            hdr[off..off + 8].copy_from_slice(&blk.to_le_bytes());
        }
        let checksum_end = HEADER_META_BYTES + saved_free * 8;
        let mut csum_input = Vec::with_capacity(checksum_end - 8);
        csum_input.extend_from_slice(&hdr[0..48]);
        csum_input.extend_from_slice(&hdr[HEADER_META_BYTES..checksum_end]);
        let csum = fnv1a_64(&csum_input);
        hdr[48..56].copy_from_slice(&csum.to_le_bytes());
        hdr
    }

    fn parse_header(
        hdr: &[u8],
        expected_block_bytes: usize,
        cfg_max_bytes: u64,
        max_capacity_blocks: u64,
    ) -> Result<(u64, u64, Vec<u64>), String> {
        if hdr.len() < HEADER_META_BYTES || &hdr[0..8] != HEADER_MAGIC {
            return Err("invalid MFLASHKV header magic".to_string());
        }
        let ver = u32::from_le_bytes(hdr[8..12].try_into().unwrap());
        if ver != HEADER_VERSION {
            return Err(format!("unsupported header version {ver}"));
        }
        let blk_bytes = u32::from_le_bytes(hdr[12..16].try_into().unwrap()) as usize;
        if blk_bytes != expected_block_bytes {
            return Err(format!(
                "block_bytes mismatch: file has {blk_bytes}, requested {expected_block_bytes}"
            ));
        }
        let capacity_blocks = u64::from_le_bytes(hdr[16..24].try_into().unwrap());
        let next_fresh_block = u64::from_le_bytes(hdr[24..32].try_into().unwrap());
        let file_max_bytes = u64::from_le_bytes(hdr[32..40].try_into().unwrap());
        let saved_free = u64::from_le_bytes(hdr[40..48].try_into().unwrap()) as usize;
        let stored_csum = u64::from_le_bytes(hdr[48..56].try_into().unwrap());

        if saved_free > MAX_INLINE_FREE_IDS || HEADER_META_BYTES + saved_free * 8 > hdr.len() {
            return Err("corrupt free_list count in header".to_string());
        }
        let checksum_end = HEADER_META_BYTES + saved_free * 8;
        let mut csum_input = Vec::with_capacity(checksum_end - 8);
        csum_input.extend_from_slice(&hdr[0..48]);
        csum_input.extend_from_slice(&hdr[HEADER_META_BYTES..checksum_end]);
        if fnv1a_64(&csum_input) != stored_csum {
            return Err("header checksum mismatch".to_string());
        }
        if next_fresh_block > capacity_blocks || capacity_blocks > max_capacity_blocks {
            return Err(format!(
                "file capacity ({capacity_blocks}) exceeds configured max_bytes ({cfg_max_bytes} / file {file_max_bytes})"
            ));
        }

        let mut free_list = Vec::with_capacity(saved_free);
        for i in 0..saved_free {
            let off = HEADER_META_BYTES + i * 8;
            free_list.push(u64::from_le_bytes(hdr[off..off + 8].try_into().unwrap()));
        }
        Ok((capacity_blocks, next_fresh_block, free_list))
    }

    fn grow_to_blocks(&mut self, target_blocks: u64) -> Result<(), String> {
        if target_blocks <= self.capacity_blocks {
            return Ok(());
        }
        if target_blocks > self.max_capacity_blocks {
            return Err("KvStoreFile max_bytes disk cap reached".to_string());
        }
        let free_disk = sys::free_disk_bytes(&self.path)?;
        if free_disk < MIN_FREE_DISK_BYTES {
            return Err(format!(
                "free disk {:.2} GiB < 20.00 GiB safety floor",
                free_disk as f64 / (1024.0 * 1024.0 * 1024.0)
            ));
        }

        // Pre-extend with a reused <=4 MiB non-zero buffer using F_NOCACHE so APFS
        // materializes real extents without page-cache bloat.
        const CHUNK_BYTES: usize = 4 * 1024 * 1024;
        let buf = vec![0x5Au8; CHUNK_BYTES];
        let start_byte = self.base_offset + self.capacity_blocks * self.block_bytes as u64;
        let end_byte = self.base_offset + target_blocks * self.block_bytes as u64;
        let mut cur = start_byte;
        while cur < end_byte {
            let to_write = ((end_byte - cur) as usize).min(CHUNK_BYTES);
            sys::pwrite_exact(self.fd, buf.as_ptr(), to_write, cur)
                .map_err(|e| format!("KvStoreFile grow pwrite failed: errno {e}"))?;
            cur += to_write as u64;
        }
        self.capacity_blocks = target_blocks;
        Ok(())
    }

    /// Allocates `count` block IDs, preferring contiguous fresh blocks while
    /// capacity remains and recycling `free_list` blocks near the disk cap.
    pub fn alloc_blocks(&mut self, count: usize) -> Result<Vec<u64>, String> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let fresh_avail = (self.max_capacity_blocks - self.next_fresh_block) as usize;
        if count <= fresh_avail {
            let start = self.next_fresh_block;
            let needed_cap = start + count as u64;
            if needed_cap > self.capacity_blocks {
                // Grow in at least 64-block (1 MiB) increments capped at max_capacity_blocks
                let grow_target = (needed_cap.max(self.capacity_blocks + 64)).min(self.max_capacity_blocks);
                self.grow_to_blocks(grow_target)?;
            }
            self.next_fresh_block += count as u64;
            return Ok((start..start + count as u64).collect());
        }

        if count > fresh_avail + self.free_list.len() {
            return Err(format!(
                "KvStoreFile max_bytes disk cap reached (requested {count}, available {})",
                fresh_avail + self.free_list.len()
            ));
        }

        let mut out = Vec::with_capacity(count);
        if fresh_avail > 0 {
            self.grow_to_blocks(self.max_capacity_blocks)?;
            let start = self.next_fresh_block;
            self.next_fresh_block = self.max_capacity_blocks;
            out.extend(start..self.max_capacity_blocks);
        }
        while out.len() < count {
            if let Some(blk) = self.free_list.pop() {
                out.push(blk);
            }
        }
        Ok(out)
    }

    pub fn free_blocks(&mut self, block_ids: &[u64]) {
        for &blk in block_ids {
            if blk < self.next_fresh_block {
                self.free_list.push(blk);
            }
        }
    }

    pub fn checkpoint(&mut self, full_fsync: bool) -> Result<(), String> {
        let hdr = self.encode_header();
        sys::pwrite_exact(self.fd, hdr.as_ptr(), hdr.len(), 0)
            .map_err(|e| format!("checkpoint header write failed: errno {e}"))?;
        if full_fsync {
            sys::full_fsync_fd(self.fd)
                .map_err(|e| format!("checkpoint F_FULLFSYNC failed: errno {e}"))?;
        } else {
            sys::fsync_fd(self.fd).map_err(|e| format!("checkpoint fsync failed: errno {e}"))?;
        }
        Ok(())
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn base_offset(&self) -> u64 {
        self.base_offset
    }

    pub fn block_bytes(&self) -> usize {
        self.block_bytes
    }

    pub fn stats(&self) -> KvStoreStats {
        let allocated_blocks = self.next_fresh_block.saturating_sub(self.free_list.len() as u64);
        KvStoreStats {
            block_bytes: self.block_bytes,
            base_offset: self.base_offset,
            capacity_blocks: self.capacity_blocks,
            max_capacity_blocks: self.max_capacity_blocks,
            allocated_blocks,
            free_list_blocks: self.free_list.len() as u64,
            file_bytes: self.base_offset + self.capacity_blocks * self.block_bytes as u64,
            max_bytes: self.max_bytes,
        }
    }
}

impl Drop for KvStoreFile {
    fn drop(&mut self) {
        if self.fd >= 0 {
            let _ = self.checkpoint(false);
            unsafe { sys::close(self.fd) };
            self.fd = -1;
        }
    }
}
