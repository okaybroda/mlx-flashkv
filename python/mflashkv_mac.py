"""Zero-copy Python ctypes bridge for mflashkv-mac (Apple Silicon Metal + F_NOCACHE SSD)."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from typing import Iterable


class MfkEngineStats(ctypes.Structure):
    _fields_ = [
        ("block_bytes", ctypes.c_uint64),
        ("cache_slots", ctypes.c_uint64),
        ("live_cache_entries", ctypes.c_uint64),
        ("writeback_pinned_slots", ctypes.c_uint64),
        ("allocated_blocks", ctypes.c_uint64),
        ("capacity_blocks", ctypes.c_uint64),
        ("max_capacity_blocks", ctypes.c_uint64),
        ("file_bytes", ctypes.c_uint64),
        ("max_bytes", ctypes.c_uint64),
        ("peak_rss_bytes", ctypes.c_uint64),
        ("total_hits", ctypes.c_uint64),
        ("total_misses", ctypes.c_uint64),
        ("total_writes", ctypes.c_uint64),
    ]


def _default_dylib_path() -> Path:
    override = os.environ.get("MFLASHKV_DYLIB")
    if override:
        p = Path(override)
        if p.exists():
            return p
        raise FileNotFoundError(f"MFLASHKV_DYLIB does not exist: {p}")
    root = Path(__file__).resolve().parent.parent
    candidates = [
        root / "target" / "release" / "libmflashkv_mac.dylib",
        root / "target" / "debug" / "libmflashkv_mac.dylib",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        f"libmflashkv_mac.dylib not found in {root / 'target'}. Run `cargo build --release` first."
    )


def _bind_lib(lib: ctypes.CDLL) -> None:
    lib.mfk_engine_open.argtypes = [
        ctypes.c_char_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint64,
    ]
    lib.mfk_engine_open.restype = ctypes.c_void_p

    lib.mfk_engine_open_external_pool.argtypes = [
        ctypes.c_char_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    lib.mfk_engine_open_external_pool.restype = ctypes.c_void_p

    lib.mfk_engine_close.argtypes = [ctypes.c_void_p]
    lib.mfk_engine_close.restype = None

    lib.mfk_engine_pool_ptr.argtypes = [ctypes.c_void_p]
    lib.mfk_engine_pool_ptr.restype = ctypes.c_void_p

    lib.mfk_engine_pool_bytes.argtypes = [ctypes.c_void_p]
    lib.mfk_engine_pool_bytes.restype = ctypes.c_size_t

    lib.mfk_engine_block_bytes.argtypes = [ctypes.c_void_p]
    lib.mfk_engine_block_bytes.restype = ctypes.c_uint32

    lib.mfk_engine_cache_slots.argtypes = [ctypes.c_void_p]
    lib.mfk_engine_cache_slots.restype = ctypes.c_uint32

    lib.mfk_engine_alloc_blocks.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.mfk_engine_alloc_blocks.restype = ctypes.c_int32

    lib.mfk_engine_free_blocks.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_uint32,
    ]
    lib.mfk_engine_free_blocks.restype = ctypes.c_int32

    lib.mfk_engine_plan_and_submit_reads.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.mfk_engine_plan_and_submit_reads.restype = ctypes.c_int32

    lib.mfk_engine_finish_reads.argtypes = [ctypes.c_void_p]
    lib.mfk_engine_finish_reads.restype = ctypes.c_int32

    lib.mfk_engine_fetch_qsa_blocks.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.mfk_engine_fetch_qsa_blocks.restype = ctypes.c_int32

    lib.mfk_engine_fetch_pages_kv.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.mfk_engine_fetch_pages_kv.restype = ctypes.c_int32

    lib.mfk_engine_plan_and_read_qsa_slots.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.mfk_engine_plan_and_read_qsa_slots.restype = ctypes.c_int32

    lib.mfk_engine_plan_and_read_page_slots.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.mfk_engine_plan_and_read_page_slots.restype = ctypes.c_int32

    lib.mfk_engine_plan_and_read_qsa_raw.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.mfk_engine_plan_and_read_qsa_raw.restype = ctypes.c_int32

    lib.mfk_engine_prefetch_blocks.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.mfk_engine_prefetch_blocks.restype = ctypes.c_int32

    lib.mfk_engine_prefetch_qsa_raw.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.mfk_engine_prefetch_qsa_raw.restype = ctypes.c_int32

    lib.mfk_engine_attach_block_to_slot.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
    ]
    lib.mfk_engine_attach_block_to_slot.restype = ctypes.c_int32

    lib.mfk_engine_ensure_qsa_resident.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.mfk_engine_ensure_qsa_resident.restype = ctypes.c_int32

    lib.mfk_engine_submit_writes.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32,
    ]
    lib.mfk_engine_submit_writes.restype = ctypes.c_int32

    lib.mfk_engine_is_write_done.argtypes = [ctypes.c_void_p]
    lib.mfk_engine_is_write_done.restype = ctypes.c_int32

    lib.mfk_engine_finish_writes.argtypes = [ctypes.c_void_p]
    lib.mfk_engine_finish_writes.restype = ctypes.c_int32

    lib.mfk_engine_write_blocks_from_ptr.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_void_p,
        ctypes.c_uint32,
    ]
    lib.mfk_engine_write_blocks_from_ptr.restype = ctypes.c_int32

    lib.mfk_engine_write_blocks_warm.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_void_p,
    ]
    lib.mfk_engine_write_blocks_warm.restype = ctypes.c_int32

    lib.mfk_engine_eviction_count.argtypes = [ctypes.c_void_p]
    lib.mfk_engine_eviction_count.restype = ctypes.c_uint64

    lib.mfk_engine_checkpoint.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    lib.mfk_engine_checkpoint.restype = ctypes.c_int32

    lib.mfk_engine_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(MfkEngineStats)]
    lib.mfk_engine_stats.restype = ctypes.c_int32


class MFlashKvEngine:
    """Zero-copy Apple Silicon SSD KV engine backed by `libmflashkv_mac.dylib`."""

    def __init__(
        self,
        path: str | Path,
        block_bytes: int = 16384,
        cache_slots: int = 512,
        max_disk_bytes: int = 512 * 1024 * 1024,
        dylib_path: str | Path | None = None,
        external_pool_addr: int | None = None,
        external_pool_bytes: int = 0,
        external_pool_owner: object = None,
    ) -> None:
        lib_file = Path(dylib_path) if dylib_path is not None else _default_dylib_path()
        self._lib = ctypes.CDLL(str(lib_file))
        _bind_lib(self._lib)
        self._external_pool_owner = external_pool_owner

        encoded_path = str(path).encode("utf-8")
        if external_pool_addr is not None:
            self._handle = self._lib.mfk_engine_open_external_pool(
                encoded_path,
                ctypes.c_uint32(block_bytes),
                ctypes.c_uint32(cache_slots),
                ctypes.c_uint64(max_disk_bytes),
                ctypes.c_void_p(int(external_pool_addr)),
                ctypes.c_size_t(int(external_pool_bytes)),
            )
            if not self._handle:
                raise RuntimeError(f"mfk_engine_open_external_pool failed for {path}")
        else:
            self._handle = self._lib.mfk_engine_open(
                encoded_path,
                ctypes.c_uint32(block_bytes),
                ctypes.c_uint32(cache_slots),
                ctypes.c_uint64(max_disk_bytes),
            )
            if not self._handle:
                raise RuntimeError(f"mfk_engine_open failed for {path}")

        self.block_bytes = int(self._lib.mfk_engine_block_bytes(self._handle))
        self.cache_slots = int(self._lib.mfk_engine_cache_slots(self._handle))
        self.pool_addr = int(self._lib.mfk_engine_pool_ptr(self._handle))
        self.pool_bytes = int(self._lib.mfk_engine_pool_bytes(self._handle))
        self._scratch_k = None
        self._scratch_v = None
        self._scratch_elems = 0
        self._slot_scratch = None
        self._slot_scratch_cap = 0
        self._raw_scratch_cap = 0
        self._raw_slots = None
        self._raw_sub = None
        self._raw_pidx = None

    def _require_open(self) -> None:
        if not self._handle:
            raise RuntimeError("MFlashKvEngine is closed")

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.mfk_engine_close(self._handle)
            self._handle = None
        self._external_pool_owner = None

    def __enter__(self) -> "MFlashKvEngine":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()

    def slot_view(self, slot: int) -> memoryview:
        """Return a direct zero-copy memoryview into the shared Metal MTLBuffer slot."""
        self._require_open()
        if slot < 0 or slot >= self.cache_slots:
            raise IndexError(f"slot {slot} out of bounds [0, {self.cache_slots})")
        arr_t = ctypes.c_ubyte * self.block_bytes
        raw_arr = arr_t.from_address(self.pool_addr + slot * self.block_bytes)
        return memoryview(raw_arr).cast("B")

    def alloc_blocks(self, count: int) -> list[int]:
        self._require_open()
        if count <= 0:
            return []
        out = (ctypes.c_uint64 * count)()
        rc = self._lib.mfk_engine_alloc_blocks(self._handle, count, out)
        if rc != 0:
            raise RuntimeError(f"alloc_blocks({count}) failed with code {rc} (disk cap or I/O error)")
        return [int(out[i]) for i in range(count)]

    def free_blocks(self, block_ids: Iterable[int]) -> None:
        self._require_open()
        ids = list(block_ids)
        if not ids:
            return
        arr = (ctypes.c_uint64 * len(ids))(*ids)
        rc = self._lib.mfk_engine_free_blocks(self._handle, arr, len(ids))
        if rc != 0:
            raise RuntimeError(f"free_blocks failed with code {rc}")

    def submit_reads(self, block_ids: Iterable[int]) -> tuple[list[int], int, int]:
        """Plan exact-LRU hits/misses and start background F_NOCACHE reads for misses."""
        self._require_open()
        ids = list(block_ids)
        n = len(ids)
        if n == 0:
            return [], 0, 0
        b_arr = (ctypes.c_uint64 * n)(*ids)
        s_arr = (ctypes.c_uint32 * n)()
        hits = ctypes.c_uint32(0)
        misses = ctypes.c_uint32(0)
        rc = self._lib.mfk_engine_plan_and_submit_reads(
            self._handle, b_arr, n, s_arr, ctypes.byref(hits), ctypes.byref(misses)
        )
        if rc != 0:
            raise RuntimeError(f"plan_and_submit_reads failed with code {rc}")
        return [int(s_arr[i]) for i in range(n)], int(hits.value), int(misses.value)

    def finish_reads(self) -> None:
        self._require_open()
        rc = self._lib.mfk_engine_finish_reads(self._handle)
        if rc != 0:
            raise RuntimeError(f"finish_reads failed with code {rc}")

    def get_kv_scratch(self, k_elems: int):
        """Return reusable contiguous 1D uint16 (K, V) scratch slices without reallocation."""
        import numpy as np

        if k_elems > self._scratch_elems:
            # Start at 2 MiB per tensor (4 MiB total K+V), grow 2x on larger prefills
            new_cap = max(2 * 2048 * 256, k_elems if self._scratch_elems == 0 else max(k_elems, self._scratch_elems * 2))
            self._scratch_k = np.empty(new_cap, dtype=np.uint16)
            self._scratch_v = np.empty(new_cap, dtype=np.uint16)
            self._scratch_elems = new_cap
        return self._scratch_k[:k_elems], self._scratch_v[:k_elems]

    def fetch_qsa_blocks(
        self,
        unique_global_ids,
        block_page_idx,
        block_halves,
        num_kv_heads: int,
        head_dim: int,
        dst_k_addr: int,
        dst_v_addr: int,
    ) -> tuple[int, int]:
        """Gather 4-token QSA blocks directly in Rust into final (1, H_kv, K*4, D) K/V buffers."""
        self._require_open()
        n_qsa = int(block_page_idx.size)
        if n_qsa == 0:
            return 0, 0
        hits = ctypes.c_uint32(0)
        misses = ctypes.c_uint32(0)
        rc = self._lib.mfk_engine_fetch_qsa_blocks(
            self._handle,
            ctypes.c_void_p(int(unique_global_ids.ctypes.data)),
            ctypes.c_uint32(int(unique_global_ids.size)),
            ctypes.c_void_p(int(block_page_idx.ctypes.data)),
            ctypes.c_void_p(int(block_halves.ctypes.data)),
            ctypes.c_uint32(n_qsa),
            ctypes.c_uint32(num_kv_heads),
            ctypes.c_uint32(head_dim),
            ctypes.c_void_p(int(dst_k_addr)),
            ctypes.c_void_p(int(dst_v_addr)),
            ctypes.byref(hits),
            ctypes.byref(misses),
        )
        if rc != 0:
            raise RuntimeError(f"fetch_qsa_blocks failed with code {rc}")
        return int(hits.value), int(misses.value)

    def fetch_pages_kv(
        self,
        global_ids,
        num_kv_heads: int,
        head_dim: int,
        dst_k_addr: int,
        dst_v_addr: int,
    ) -> tuple[int, int]:
        """Gather full 8-token KV pages directly in Rust into final (1, H_kv, N*8, D) K/V buffers."""
        self._require_open()
        n_pages = int(global_ids.size)
        if n_pages == 0:
            return 0, 0
        hits = ctypes.c_uint32(0)
        misses = ctypes.c_uint32(0)
        rc = self._lib.mfk_engine_fetch_pages_kv(
            self._handle,
            ctypes.c_void_p(int(global_ids.ctypes.data)),
            ctypes.c_uint32(n_pages),
            ctypes.c_uint32(num_kv_heads),
            ctypes.c_uint32(head_dim),
            ctypes.c_void_p(int(dst_k_addr)),
            ctypes.c_void_p(int(dst_v_addr)),
            ctypes.byref(hits),
            ctypes.byref(misses),
        )
        if rc != 0:
            raise RuntimeError(f"fetch_pages_kv failed with code {rc}")
        return int(hits.value), int(misses.value)

    def get_slot_scratch(self, count: int):
        """Return reusable contiguous 1D uint32 slot buffer."""
        import numpy as np

        if count > self._slot_scratch_cap:
            new_cap = max(2048, count)
            self._slot_scratch = np.empty(new_cap, dtype=np.uint32)
            self._slot_scratch_cap = new_cap
        return self._slot_scratch[:count]

    def plan_and_read_qsa_slots(
        self,
        unique_global_ids,
        block_page_idx,
        out_block_slots,
    ) -> tuple[int, int]:
        """Plan & fill misses straight into the pool, returning only slot IDs per QSA block."""
        self._require_open()
        n_qsa = int(block_page_idx.size)
        if n_qsa == 0:
            return 0, 0
        hits = ctypes.c_uint32(0)
        misses = ctypes.c_uint32(0)
        rc = self._lib.mfk_engine_plan_and_read_qsa_slots(
            self._handle,
            ctypes.c_void_p(int(unique_global_ids.ctypes.data)),
            ctypes.c_uint32(int(unique_global_ids.size)),
            ctypes.c_void_p(int(block_page_idx.ctypes.data)),
            ctypes.c_uint32(n_qsa),
            ctypes.c_void_p(int(out_block_slots.ctypes.data)),
            ctypes.byref(hits),
            ctypes.byref(misses),
        )
        if rc != 0:
            raise RuntimeError(f"plan_and_read_qsa_slots failed with code {rc}")
        return int(hits.value), int(misses.value)

    def plan_and_read_page_slots(
        self,
        global_ids,
        out_page_slots,
    ) -> tuple[int, int]:
        """Plan & fill misses straight into the pool, returning only slot IDs per page."""
        self._require_open()
        n_pages = int(global_ids.size)
        if n_pages == 0:
            return 0, 0
        hits = ctypes.c_uint32(0)
        misses = ctypes.c_uint32(0)
        rc = self._lib.mfk_engine_plan_and_read_page_slots(
            self._handle,
            ctypes.c_void_p(int(global_ids.ctypes.data)),
            ctypes.c_uint32(n_pages),
            ctypes.c_void_p(int(out_page_slots.ctypes.data)),
            ctypes.byref(hits),
            ctypes.byref(misses),
        )
        if rc != 0:
            raise RuntimeError(f"plan_and_read_page_slots failed with code {rc}")
        return int(hits.value), int(misses.value)

    def plan_and_read_qsa_raw(
        self,
        raw_qsa_i32,
        ssd_pages_u64,
        ssd_page_count: int,
        qsa_per_page: int,
    ):
        """Filter/dedup raw QSA IDs and resolve SSD/LRU slots in one Rust call."""
        self._require_open()
        raw_count = int(raw_qsa_i32.size)
        if raw_count == 0 or ssd_page_count == 0:
            import numpy as np

            empty = np.empty(0, dtype=np.uint32)
            return empty, empty, empty, 0, 0, 0
        if self._raw_scratch_cap < raw_count:
            import numpy as np

            self._raw_scratch_cap = max(raw_count, 512)
            self._raw_slots = np.empty(self._raw_scratch_cap, dtype=np.uint32)
            self._raw_sub = np.empty(self._raw_scratch_cap, dtype=np.uint32)
            self._raw_pidx = np.empty(self._raw_scratch_cap, dtype=np.uint32)

        valid_cnt = ctypes.c_uint32(0)
        hits = ctypes.c_uint32(0)
        misses = ctypes.c_uint32(0)
        rc = self._lib.mfk_engine_plan_and_read_qsa_raw(
            self._handle,
            ctypes.c_void_p(int(raw_qsa_i32.ctypes.data)),
            ctypes.c_uint32(raw_count),
            ctypes.c_void_p(int(ssd_pages_u64.ctypes.data)),
            ctypes.c_uint32(int(ssd_page_count)),
            ctypes.c_uint32(int(qsa_per_page)),
            ctypes.c_void_p(int(self._raw_slots.ctypes.data)),
            ctypes.c_void_p(int(self._raw_sub.ctypes.data)),
            ctypes.c_void_p(int(self._raw_pidx.ctypes.data)),
            ctypes.byref(valid_cnt),
            ctypes.byref(hits),
            ctypes.byref(misses),
        )
        if rc != 0:
            raise RuntimeError(f"plan_and_read_qsa_raw failed with code {rc}")
        k = int(valid_cnt.value)
        return (
            self._raw_slots[:k],
            self._raw_sub[:k],
            self._raw_pidx[:k],
            k,
            int(hits.value),
            int(misses.value),
        )

    def prefetch_blocks(self, global_ids_u64) -> int:
        """Asynchronously prefetch cold block IDs into the LRU hot pool."""
        self._require_open()
        n = int(global_ids_u64.size)
        if n == 0:
            return 0
        submitted = ctypes.c_uint32(0)
        rc = self._lib.mfk_engine_prefetch_blocks(
            self._handle,
            ctypes.c_void_p(int(global_ids_u64.ctypes.data)),
            ctypes.c_uint32(n),
            ctypes.byref(submitted),
        )
        if rc != 0:
            raise RuntimeError(f"prefetch_blocks failed with code {rc}")
        return int(submitted.value)

    def prefetch_qsa_raw(
        self,
        raw_qsa_i32,
        ssd_pages_u64,
        ssd_page_count: int,
        qsa_per_page: int,
    ) -> int:
        """Zero-NumPy asynchronous NVMe prefetch directly from raw QSA block IDs."""
        self._require_open()
        raw_count = int(raw_qsa_i32.size)
        if raw_count == 0 or ssd_page_count == 0:
            return 0
        submitted = ctypes.c_uint32(0)
        rc = self._lib.mfk_engine_prefetch_qsa_raw(
            self._handle,
            ctypes.c_void_p(int(raw_qsa_i32.ctypes.data)),
            ctypes.c_uint32(raw_count),
            ctypes.c_void_p(int(ssd_pages_u64.ctypes.data)),
            ctypes.c_uint32(int(ssd_page_count)),
            ctypes.c_uint32(int(qsa_per_page)),
            ctypes.byref(submitted),
        )
        if rc != 0:
            raise RuntimeError(f"prefetch_qsa_raw failed with code {rc}")
        return int(submitted.value)

    def attach_block_to_slot(self, b2s_ptr: int, b2s_len: int) -> None:
        """Attach an external zero-copy block_id -> pool_slot uint32 LUT (`0xFFFFFFFF` = absent)."""
        self._require_open()
        rc = self._lib.mfk_engine_attach_block_to_slot(
            self._handle,
            ctypes.c_void_p(int(b2s_ptr)),
            ctypes.c_uint32(int(b2s_len)),
        )
        if rc != 0:
            raise RuntimeError(f"attach_block_to_slot failed with code {rc}")

    def ensure_qsa_resident(
        self,
        raw_qsa_i32,
        ssd_pages_u64,
        ssd_page_count: int,
        qsa_per_page: int,
    ) -> tuple[int, int]:
        """Ensure QSA-selected blocks are resident in the hot pool using O(1) b2s lookup."""
        self._require_open()
        raw_count = int(raw_qsa_i32.size)
        if raw_count == 0 or ssd_page_count == 0:
            return 0, 0
        hits = ctypes.c_uint32(0)
        misses = ctypes.c_uint32(0)
        rc = self._lib.mfk_engine_ensure_qsa_resident(
            self._handle,
            ctypes.c_void_p(int(raw_qsa_i32.ctypes.data)),
            ctypes.c_uint32(raw_count),
            ctypes.c_void_p(int(ssd_pages_u64.ctypes.data)),
            ctypes.c_uint32(int(ssd_page_count)),
            ctypes.c_uint32(int(qsa_per_page)),
            ctypes.byref(hits),
            ctypes.byref(misses),
        )
        if rc != 0:
            raise RuntimeError(f"ensure_qsa_resident failed with code {rc}")
        return int(hits.value), int(misses.value)

    def write_blocks_warm(self, block_ids_u64, buffer_addr: int, out_slots_u32) -> None:
        """Write blocks to SSD AND populate the hot LRU pool immediately."""
        self._require_open()
        n = int(block_ids_u64.size)
        if n == 0:
            return
        rc = self._lib.mfk_engine_write_blocks_warm(
            self._handle,
            ctypes.c_void_p(int(block_ids_u64.ctypes.data)),
            ctypes.c_void_p(int(buffer_addr)),
            ctypes.c_uint32(n),
            ctypes.c_void_p(int(out_slots_u32.ctypes.data)),
        )
        if rc != 0:
            raise RuntimeError(f"write_blocks_warm failed with code {rc}")

    def eviction_count(self) -> int:
        self._require_open()
        return int(self._lib.mfk_engine_eviction_count(self._handle))

    def submit_writes(self, block_ids: Iterable[int], slots: Iterable[int]) -> None:
        """Pin slots in LRU and flush them asynchronously on background E-core workers."""
        self._require_open()
        b_list = list(block_ids)
        s_list = list(slots)
        if len(b_list) != len(s_list):
            raise ValueError("block_ids and slots length mismatch")
        if not b_list:
            return
        n = len(b_list)
        b_arr = (ctypes.c_uint64 * n)(*b_list)
        s_arr = (ctypes.c_uint32 * n)(*s_list)
        rc = self._lib.mfk_engine_submit_writes(self._handle, b_arr, s_arr, n)
        if rc != 0:
            raise RuntimeError(f"submit_writes failed with code {rc}")

    def is_write_done(self) -> bool:
        self._require_open()
        rc = self._lib.mfk_engine_is_write_done(self._handle)
        if rc < 0:
            raise RuntimeError(f"is_write_done failed with code {rc}")
        return rc != 0

    def finish_writes(self) -> None:
        self._require_open()
        rc = self._lib.mfk_engine_finish_writes(self._handle)
        if rc != 0:
            raise RuntimeError(f"finish_writes failed with code {rc}")

    def write_blocks_buffer(self, block_ids: Iterable[int], buffer_addr: int) -> None:
        """Write contiguous caller-owned memory directly to SSD without disturbing LRU read slots."""
        self._require_open()
        ids = list(block_ids)
        if not ids:
            return
        n = len(ids)
        b_arr = (ctypes.c_uint64 * n)(*ids)
        rc = self._lib.mfk_engine_write_blocks_from_ptr(
            self._handle, b_arr, ctypes.c_void_p(buffer_addr), n
        )
        if rc != 0:
            raise RuntimeError(f"write_blocks_buffer failed with code {rc}")

    def checkpoint(self, full_fsync: bool = False) -> None:
        self._require_open()
        rc = self._lib.mfk_engine_checkpoint(self._handle, 1 if full_fsync else 0)
        if rc != 0:
            raise RuntimeError(f"checkpoint failed with code {rc}")

    def stats(self) -> dict[str, int | float]:
        self._require_open()
        st = MfkEngineStats()
        rc = self._lib.mfk_engine_stats(self._handle, ctypes.byref(st))
        if rc != 0:
            raise RuntimeError(f"stats failed with code {rc}")
        return {
            "block_bytes": int(st.block_bytes),
            "cache_slots": int(st.cache_slots),
            "live_cache_entries": int(st.live_cache_entries),
            "writeback_pinned_slots": int(st.writeback_pinned_slots),
            "allocated_blocks": int(st.allocated_blocks),
            "capacity_blocks": int(st.capacity_blocks),
            "max_capacity_blocks": int(st.max_capacity_blocks),
            "file_bytes": int(st.file_bytes),
            "max_bytes": int(st.max_bytes),
            "peak_rss_mb": round(st.peak_rss_bytes / (1024 * 1024), 2),
            "file_mb": round(st.file_bytes / (1024 * 1024), 2),
            "total_hits": int(st.total_hits),
            "total_misses": int(st.total_misses),
            "total_writes": int(st.total_writes),
        }
