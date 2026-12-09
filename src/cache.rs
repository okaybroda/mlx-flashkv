use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheOp {
    Hit { slot: u32 },
    Fetch { slot: u32, block_id: u64 },
}

#[derive(Debug, Clone)]
pub struct PlanResult {
    pub ops: Vec<CacheOp>,
    pub misses: Vec<(u64, u32)>,
    pub hits: usize,
    pub total_unique: usize,
}

#[derive(Debug, Clone)]
struct SlotNode {
    block_id: Option<u64>,
    prev: usize,
    next: usize,
    pinned_epoch: u64,
    writeback_pinned: bool,
    freq: u8,
}

/// Exact-LRU hot cache planner modeled after MFlashKV's global HBM pool.
/// Keeps O(1) lookup and O(1) eviction, deduplicates block requests within
/// a layer batch, and protects slots reserved for in-flight SSD fetches.
pub struct LruCachePlanner {
    capacity: usize,
    nodes: Vec<SlotNode>,
    // Sentinel indices: head = capacity (MRU), tail = capacity + 1 (LRU)
    head: usize,
    tail: usize,
    map: HashMap<u64, usize>,
    epoch: u64,
    eviction_count: u64,
    b2s_ptr: *mut u32,
    b2s_len: usize,
}

impl LruCachePlanner {
    pub fn new(capacity_slots: usize) -> Self {
        assert!(capacity_slots >= 4, "cache capacity must be >= 4 slots");
        let head = capacity_slots;
        let tail = capacity_slots + 1;
        let mut nodes = Vec::with_capacity(capacity_slots + 2);
        for i in 0..capacity_slots {
            nodes.push(SlotNode {
                block_id: None,
                prev: if i == 0 { head } else { i - 1 },
                next: if i + 1 == capacity_slots { tail } else { i + 1 },
                pinned_epoch: 0,
                writeback_pinned: false,
                freq: 0,
            });
        }
        nodes.push(SlotNode {
            block_id: None,
            prev: head,
            next: 0,
            pinned_epoch: 0,
            writeback_pinned: false,
            freq: 0,
        }); // head (MRU)
        nodes.push(SlotNode {
            block_id: None,
            prev: capacity_slots - 1,
            next: tail,
            pinned_epoch: 0,
            writeback_pinned: false,
            freq: 0,
        }); // tail (LRU)

        Self {
            capacity: capacity_slots,
            nodes,
            head,
            tail,
            map: HashMap::with_capacity(capacity_slots),
            epoch: 1,
            eviction_count: 0,
            b2s_ptr: std::ptr::null_mut(),
            b2s_len: 0,
        }
    }

    #[inline]
    fn b2s_set(&mut self, blk: u64, val: u32) {
        if !self.b2s_ptr.is_null() && (blk as usize) < self.b2s_len {
            unsafe {
                *self.b2s_ptr.add(blk as usize) = val;
            }
        }
    }

    /// Attach an external zero-copy block_id -> pool_slot LUT (`u32::MAX` = absent).
    /// Synchronizes current live entries immediately.
    pub fn attach_block_to_slot(&mut self, ptr: *mut u32, len: usize) {
        self.b2s_ptr = ptr;
        self.b2s_len = if ptr.is_null() { 0 } else { len };
        if !self.b2s_ptr.is_null() && self.b2s_len > 0 {
            let slice = unsafe { std::slice::from_raw_parts_mut(self.b2s_ptr, self.b2s_len) };
            slice.fill(u32::MAX);
            for (&blk, &slot) in &self.map {
                if (blk as usize) < self.b2s_len {
                    slice[blk as usize] = slot as u32;
                }
            }
        }
    }

    /// Publish newly loaded or warm-written `(block_id, slot)` mappings to `b2s`.
    pub fn publish_b2s_entries(&mut self, entries: &[(u64, u32)]) {
        if self.b2s_ptr.is_null() || self.b2s_len == 0 {
            return;
        }
        for &(blk, slot) in entries {
            if (blk as usize) < self.b2s_len {
                unsafe {
                    *self.b2s_ptr.add(blk as usize) = slot;
                }
            }
        }
    }

    /// Remove freed blocks from the LRU map and invalidate their `b2s` entries.
    pub fn invalidate_blocks(&mut self, block_ids: &[u64]) {
        for &blk in block_ids {
            if let Some(slot) = self.map.remove(&blk) {
                self.nodes[slot].block_id = None;
                self.nodes[slot].pinned_epoch = 0;
                self.nodes[slot].writeback_pinned = false;
                self.nodes[slot].freq = 0;
            }
            self.b2s_set(blk, u32::MAX);
        }
    }

    pub fn eviction_count(&self) -> u64 {
        self.eviction_count
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn live_entries(&self) -> usize {
        self.map.len()
    }

    pub fn begin_writeback(&mut self, slot: u32) {
        if let Some(node) = self.nodes.get_mut(slot as usize) {
            node.writeback_pinned = true;
        }
    }

    pub fn complete_writeback(&mut self, slot: u32) {
        if let Some(node) = self.nodes.get_mut(slot as usize) {
            node.writeback_pinned = false;
        }
    }

    pub fn is_writeback_pinned(&self, slot: u32) -> bool {
        self.nodes
            .get(slot as usize)
            .map(|n| n.writeback_pinned)
            .unwrap_or(false)
    }

    pub fn writeback_pinned_count(&self) -> usize {
        self.nodes[..self.capacity]
            .iter()
            .filter(|n| n.writeback_pinned)
            .count()
    }

    #[inline]
    fn unlink(&mut self, idx: usize) {
        let p = self.nodes[idx].prev;
        let n = self.nodes[idx].next;
        self.nodes[p].next = n;
        self.nodes[n].prev = p;
    }

    #[inline]
    fn push_mru(&mut self, idx: usize) {
        let first = self.nodes[self.head].next;
        self.nodes[idx].prev = self.head;
        self.nodes[idx].next = first;
        self.nodes[self.head].next = idx;
        self.nodes[first].prev = idx;
    }

    #[inline]
    fn evict_slot(&mut self, idx: usize) {
        self.unlink(idx);
        if let Some(old_blk) = self.nodes[idx].block_id.take() {
            self.map.remove(&old_blk);
            self.b2s_set(old_blk, u32::MAX);
            self.eviction_count += 1;
        }
        self.nodes[idx].freq = 0;
    }

    /// Frequency-aware S3-FIFO / second-chance LRU slot reclamation:
    /// one-hit probationary blocks (`freq == 0`) are evicted immediately, while
    /// recurring blocks (`freq > 0`) decay and reinsert toward MRU (capped at 64 checks).
    fn claim_lru_slot(&mut self, protected_min_epoch: u64) -> Option<usize> {
        let mut cur = self.nodes[self.tail].prev;
        let max_reinserts = self.capacity.min(512);
        let mut steps = 0usize;
        let mut reinserts = 0usize;
        let mut fallback: Option<(usize, u8)> = None;

        while cur != self.head && steps < self.capacity {
            let prev = self.nodes[cur].prev;
            steps += 1;
            if !self.nodes[cur].writeback_pinned
                && (self.nodes[cur].block_id.is_none()
                    || self.nodes[cur].pinned_epoch < protected_min_epoch)
            {
                if self.nodes[cur].block_id.is_none() || self.nodes[cur].freq == 0 {
                    self.evict_slot(cur);
                    return Some(cur);
                }
                if reinserts < max_reinserts {
                    self.nodes[cur].freq -= 1;
                    self.unlink(cur);
                    self.push_mru(cur);
                    reinserts += 1;
                    let f = self.nodes[cur].freq;
                    if fallback.map_or(true, |(_, bf)| f < bf) {
                        fallback = Some((cur, f));
                    }
                } else {
                    let victim = fallback.map(|(idx, _)| idx).unwrap_or(cur);
                    self.evict_slot(victim);
                    return Some(victim);
                }
            }
            cur = prev;
        }

        if let Some((victim, _)) = fallback {
            self.evict_slot(victim);
            return Some(victim);
        }
        None
    }

    /// Plan one layer's Top-k block selections:
    /// - Deduplicates repeated block IDs in `selected_blocks`.
    /// - Promotes hits to MRU.
    /// - Claims cold LRU slots for misses while protecting slots touched in
    ///   the active lookahead epochs (2 previous epochs for pools >= 16 slots).
    pub fn plan_layer(&mut self, selected_blocks: &[u64]) -> Result<PlanResult, &'static str> {
        self.epoch += 1;
        let cur_epoch = self.epoch;
        let protected_min_epoch = if self.capacity >= 256 {
            cur_epoch.saturating_sub(2)
        } else {
            cur_epoch.saturating_sub(1)
        };

        let mut ops = Vec::with_capacity(selected_blocks.len());
        let mut misses = Vec::new();
        let mut seen_this_step: HashMap<u64, u32> = HashMap::with_capacity(selected_blocks.len());
        let mut hits = 0usize;

        for &blk in selected_blocks {
            if let Some(&slot) = seen_this_step.get(&blk) {
                ops.push(CacheOp::Hit { slot });
                continue;
            }
            if let Some(&idx) = self.map.get(&blk) {
                self.unlink(idx);
                self.push_mru(idx);
                self.nodes[idx].pinned_epoch = cur_epoch;
                self.nodes[idx].freq = self.nodes[idx].freq.saturating_add(1).min(3);
                let slot = idx as u32;
                seen_this_step.insert(blk, slot);
                ops.push(CacheOp::Hit { slot });
                hits += 1;
            } else {
                let idx = self
                    .claim_lru_slot(protected_min_epoch)
                    .ok_or("all cache slots are pinned by active in-flight waves")?;
                self.nodes[idx].block_id = Some(blk);
                self.nodes[idx].pinned_epoch = cur_epoch;
                self.nodes[idx].freq = 0;
                self.push_mru(idx);
                self.map.insert(blk, idx);
                let slot = idx as u32;
                seen_this_step.insert(blk, slot);
                misses.push((blk, slot));
                ops.push(CacheOp::Fetch { slot, block_id: blk });
            }
        }

        let total_unique = seen_this_step.len();
        Ok(PlanResult {
            ops,
            misses,
            hits,
            total_unique,
        })
    }

    /// Opportunistically claim cold LRU slots for uncached predicted blocks
    /// without advancing the active lookahead epoch or exceeding `capacity / 4`.
    pub fn plan_prefetch(&mut self, candidate_blocks: &[u64]) -> Vec<(u64, u32)> {
        if candidate_blocks.is_empty() {
            return Vec::new();
        }
        let protected_min_epoch = if self.capacity >= 256 {
            self.epoch.saturating_sub(2)
        } else {
            self.epoch
        };
        let max_fetch = (self.capacity / 4).max(1);
        let mut misses = Vec::new();
        for &blk in candidate_blocks {
            if misses.len() >= max_fetch {
                break;
            }
            if self.map.contains_key(&blk) {
                continue;
            }
            let Some(idx) = self.claim_lru_slot(protected_min_epoch) else {
                break;
            };
            self.nodes[idx].block_id = Some(blk);
            self.nodes[idx].pinned_epoch = self.epoch;
            self.nodes[idx].freq = 0;
            self.push_mru(idx);
            self.map.insert(blk, idx);
            misses.push((blk, idx as u32));
        }
        misses
    }

    /// Zero-NumPy opportunistic prefetch planner directly from raw QSA block IDs.
    pub fn plan_prefetch_raw_qsa(
        &mut self,
        raw_qsa_ids: &[i32],
        layer_ssd_pages: &[u64],
        qsa_per_page: usize,
        cap_blocks: u64,
    ) -> Vec<(u64, u32)> {
        if qsa_per_page == 0 || raw_qsa_ids.is_empty() || layer_ssd_pages.is_empty() {
            return Vec::new();
        }
        let Some(max_qsa) = layer_ssd_pages.len().checked_mul(qsa_per_page) else {
            return Vec::new();
        };
        let protected_min_epoch = if self.capacity >= 256 {
            self.epoch.saturating_sub(2)
        } else {
            self.epoch
        };
        let max_fetch = (self.capacity / 4).max(1);
        let has_b2s = !self.b2s_ptr.is_null() && self.b2s_len > 0;
        let mut misses = Vec::new();

        for &q in raw_qsa_ids {
            if misses.len() >= max_fetch {
                break;
            }
            if q < 0 || (q as usize) >= max_qsa {
                continue;
            }
            let gid = layer_ssd_pages[(q as usize) / qsa_per_page];
            if gid >= cap_blocks {
                continue;
            }
            if has_b2s && (gid as usize) < self.b2s_len {
                let s = unsafe { *self.b2s_ptr.add(gid as usize) };
                if s != u32::MAX {
                    continue;
                }
            }
            if self.map.contains_key(&gid) {
                continue;
            }
            let Some(idx) = self.claim_lru_slot(protected_min_epoch) else {
                break;
            };
            self.nodes[idx].block_id = Some(gid);
            self.nodes[idx].pinned_epoch = self.epoch;
            self.nodes[idx].freq = 0;
            self.push_mru(idx);
            self.map.insert(gid, idx);
            misses.push((gid, idx as u32));
        }
        misses
    }

    /// O(1) fast-path planner for `ensure_qsa_resident`: scans raw QSA block IDs
    /// without sorting or hitting `HashMap` on `b2s` hits, returning `(misses, hits)`.
    pub fn plan_ensure_raw_qsa(
        &mut self,
        raw_qsa_ids: &[i32],
        layer_ssd_pages: &[u64],
        qsa_per_page: usize,
        max_misses_cap: usize,
    ) -> Result<(Vec<(u64, u32)>, usize), &'static str> {
        if qsa_per_page == 0 {
            return Err("qsa_per_page must be > 0");
        }
        if raw_qsa_ids.is_empty() || layer_ssd_pages.is_empty() {
            return Ok((Vec::new(), 0));
        }
        self.epoch += 1;
        let cur_epoch = self.epoch;
        let protected_min_epoch = if self.capacity >= 256 {
            cur_epoch.saturating_sub(2)
        } else {
            cur_epoch.saturating_sub(1)
        };
        let max_qsa = layer_ssd_pages
            .len()
            .checked_mul(qsa_per_page)
            .ok_or("max_qsa overflow")?;

        let mut misses: Vec<(u64, u32)> = Vec::new();
        let mut hits = 0usize;
        let has_b2s = !self.b2s_ptr.is_null() && self.b2s_len > 0;

        for &q in raw_qsa_ids {
            if q < 0 || (q as usize) >= max_qsa {
                continue;
            }
            let gid = layer_ssd_pages[(q as usize) / qsa_per_page];

            if has_b2s && (gid as usize) < self.b2s_len {
                let s = unsafe { *self.b2s_ptr.add(gid as usize) };
                if s != u32::MAX {
                    let idx = s as usize;
                    if self.nodes[idx].pinned_epoch != cur_epoch {
                        self.unlink(idx);
                        self.push_mru(idx);
                        self.nodes[idx].pinned_epoch = cur_epoch;
                        self.nodes[idx].freq = self.nodes[idx].freq.saturating_add(1).min(3);
                        hits += 1;
                    }
                    continue;
                }
            }

            if let Some(&idx) = self.map.get(&gid) {
                if self.nodes[idx].pinned_epoch != cur_epoch {
                    self.unlink(idx);
                    self.push_mru(idx);
                    self.nodes[idx].pinned_epoch = cur_epoch;
                    self.nodes[idx].freq = self.nodes[idx].freq.saturating_add(1).min(3);
                    hits += 1;
                }
                continue;
            }

            if misses.len() >= max_misses_cap {
                return Err("all cache slots are pinned by active in-flight waves");
            }
            let idx = self
                .claim_lru_slot(protected_min_epoch)
                .ok_or("all cache slots are pinned by active in-flight waves")?;
            self.nodes[idx].block_id = Some(gid);
            self.nodes[idx].pinned_epoch = cur_epoch;
            self.nodes[idx].freq = 0;
            self.push_mru(idx);
            self.map.insert(gid, idx);
            misses.push((gid, idx as u32));
        }

        Ok((misses, hits))
    }
}
