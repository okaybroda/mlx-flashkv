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
            });
        }
        nodes.push(SlotNode {
            block_id: None,
            prev: head,
            next: 0,
            pinned_epoch: 0,
            writeback_pinned: false,
        }); // head (MRU)
        nodes.push(SlotNode {
            block_id: None,
            prev: capacity_slots - 1,
            next: tail,
            pinned_epoch: 0,
            writeback_pinned: false,
        }); // tail (LRU)

        Self {
            capacity: capacity_slots,
            nodes,
            head,
            tail,
            map: HashMap::with_capacity(capacity_slots),
            epoch: 1,
            eviction_count: 0,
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

    fn claim_lru_slot(&mut self, protected_min_epoch: u64) -> Option<usize> {
        let mut cur = self.nodes[self.tail].prev;
        while cur != self.head {
            if !self.nodes[cur].writeback_pinned
                && (self.nodes[cur].block_id.is_none()
                    || self.nodes[cur].pinned_epoch < protected_min_epoch)
            {
                self.unlink(cur);
                if let Some(old_blk) = self.nodes[cur].block_id.take() {
                    self.map.remove(&old_blk);
                    self.eviction_count += 1;
                }
                return Some(cur);
            }
            cur = self.nodes[cur].prev;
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
            self.epoch.saturating_sub(1)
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
            self.push_mru(idx);
            self.map.insert(blk, idx);
            misses.push((blk, idx as u32));
        }
        misses
    }
}
