"""End-to-end test for the Python ctypes <-> libmflashkv_mac.dylib bridge."""

from __future__ import annotations

import os
import struct
from pathlib import Path
from mflashkv_mac import MFlashKvEngine

BLOCK_BYTES = 16384
MAX_DISK_BYTES = 16 * 1024 * 1024  # 16 MiB cap (header 16 KiB + 1023 blocks max)
CACHE_SLOTS = 128  # 2 MiB shared Metal buffer


def expected_payload_tags(block_id: int) -> tuple[int, int]:
    h = (0xA1B2_C3D4_0000_0000 | block_id) & 0xFFFF_FFFF_FFFF_FFFF
    t = (0xF0E1_D2C3_0000_0000 ^ (block_id * 131)) & 0xFFFF_FFFF_FFFF_FFFF
    return h, t


def main() -> None:
    db_path = Path("/tmp/mflashkv_py_test.mflashkv")
    if db_path.exists():
        db_path.unlink()

    try:
        # 1. Open new store, write 64 blocks via zero-copy slot_view, checkpoint, close
        with MFlashKvEngine(
            db_path, block_bytes=BLOCK_BYTES, cache_slots=CACHE_SLOTS, max_disk_bytes=MAX_DISK_BYTES
        ) as eng:
            block_ids = eng.alloc_blocks(64)
            assert block_ids == list(range(64)), f"unexpected ids: {block_ids[:8]}"
            slots = list(range(64))

            for blk, slot in zip(block_ids, slots):
                mv = eng.slot_view(slot)
                h, t = expected_payload_tags(blk)
                mv[:8] = struct.pack("<Q", h)
                mv[8 : BLOCK_BYTES - 8] = bytes([blk & 0xFF]) * (BLOCK_BYTES - 16)
                mv[BLOCK_BYTES - 8 :] = struct.pack("<Q", t)

            eng.submit_writes(block_ids, slots)
            eng.finish_writes()
            eng.checkpoint(full_fsync=False)
            st1 = eng.stats()
            assert st1["allocated_blocks"] == 64
            assert st1["file_bytes"] <= MAX_DISK_BYTES
            print("Phase 1 (write + checkpoint) OK:", st1)

        # 2. Reopen store, verify persistence across restart + LRU hits + disk cap
        with MFlashKvEngine(
            db_path, block_bytes=BLOCK_BYTES, cache_slots=CACHE_SLOTS, max_disk_bytes=MAX_DISK_BYTES
        ) as eng:
            # First read after reopen: 0 hits, 64 misses (loaded from SSD)
            r_slots, hits, misses = eng.submit_reads(block_ids)
            assert hits == 0 and misses == 64, f"expected 0/64, got {hits}/{misses}"
            eng.finish_reads()

            for blk, slot in zip(block_ids, r_slots):
                mv = eng.slot_view(slot)
                h_got = struct.unpack("<Q", mv[:8])[0]
                t_got = struct.unpack("<Q", mv[BLOCK_BYTES - 8 :])[0]
                h_exp, t_exp = expected_payload_tags(blk)
                assert h_got == h_exp and t_got == t_exp, f"mismatch on block {blk}"
                assert mv[128] == (blk & 0xFF), f"interior byte mismatch on block {blk}"

            # Second read of same 64 blocks: 100% cache hit, 0 SSD misses
            _, hits2, misses2 = eng.submit_reads(block_ids)
            assert hits2 == 64 and misses2 == 0, f"expected 64/0, got {hits2}/{misses2}"
            eng.finish_reads()

            # Hard disk cap check: trying to allocate past 16 MiB must fail cleanly
            st2 = eng.stats()
            remaining = st2["max_capacity_blocks"] - st2["allocated_blocks"]
            assert remaining > 0
            extra = eng.alloc_blocks(remaining)
            assert len(extra) == remaining
            failed_cap = False
            try:
                eng.alloc_blocks(1)
            except RuntimeError:
                failed_cap = True
            assert failed_cap, "expected RuntimeError when exceeding max_disk_bytes"

            final_stats = eng.stats()
            assert final_stats["peak_rss_mb"] < 128.0
            assert final_stats["file_mb"] <= 16.0
            print("Phase 2 (reopen + verify + LRU hit + disk cap) OK:", final_stats)
    finally:
        if db_path.exists():
            db_path.unlink()
        assert not db_path.exists(), "temp test file was not deleted!"

    print("ALL PYTHON BRIDGE TESTS PASSED (temp file removed cleanly).")


if __name__ == "__main__":
    main()
