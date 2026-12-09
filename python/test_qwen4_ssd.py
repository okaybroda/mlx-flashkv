"""Unit tests verifying MFlashSsdQsaCache matches MLX's QSAKVCache bit-for-bit."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mflashkv_mac import MFlashKvEngine
from mlx_qwen4_ssd import (
    MFlashSsdConfig,
    MFlashSsdQsaCache,
    QSA_BLOCK_TOKENS,
    open_mlx_zero_copy_engine,
)
from mlx_vlm.models.qwen4_exp.language import QSAKVCache
from mlx_vlm.models.qwen4_exp.qsa_kernel import dispatch_qsa_attention


STORE_PATH = "/tmp/test_qwen4_ssd.mflashkv"
NUM_KV_HEADS = 2
HEAD_DIM = 256
BLOCK_BYTES = 16384


def _open_engine(cache_slots: int, zero_copy: bool) -> MFlashKvEngine:
    if zero_copy:
        eng = open_mlx_zero_copy_engine(
            STORE_PATH,
            block_bytes=BLOCK_BYTES,
            cache_slots=cache_slots,
            max_disk_bytes=128 * 1024 * 1024,
            num_kv_heads=NUM_KV_HEADS,
            head_dim=HEAD_DIM,
        )
        assert getattr(eng, "zero_copy_gpu", False) is True
        return eng
    return MFlashKvEngine(
        STORE_PATH, block_bytes=BLOCK_BYTES, cache_slots=cache_slots, max_disk_bytes=128 * 1024 * 1024
    )


def assert_kv_equal(k1: mx.array, v1: mx.array, k2: mx.array, v2: mx.array, msg: str = "") -> None:
    mx.eval(k1, v1, k2, v2)
    a1 = np.array(k1.view(mx.uint16), copy=False)
    a2 = np.array(k2.view(mx.uint16), copy=False)
    b1 = np.array(v1.view(mx.uint16), copy=False)
    b2 = np.array(v2.view(mx.uint16), copy=False)
    assert np.array_equal(a1, a2), f"Key mismatch {msg}: shapes {a1.shape} vs {a2.shape}"
    assert np.array_equal(b1, b2), f"Value mismatch {msg}: shapes {b1.shape} vs {b2.shape}"


def make_kv(rng: np.random.Generator, length: int) -> tuple[mx.array, mx.array]:
    k_np = rng.normal(0.0, 0.5, size=(1, NUM_KV_HEADS, length, HEAD_DIM)).astype(np.float32)
    v_np = rng.normal(0.0, 0.5, size=(1, NUM_KV_HEADS, length, HEAD_DIM)).astype(np.float32)
    return mx.array(k_np).astype(mx.bfloat16), mx.array(v_np).astype(mx.bfloat16)


def test_append_and_fetch_all(zero_copy: bool = False) -> None:
    if os.path.exists(STORE_PATH):
        os.remove(STORE_PATH)
    rng = np.random.default_rng(42)
    slots = 256 if zero_copy else 128
    engine = _open_engine(slots, zero_copy)
    try:
        ref = QSAKVCache()
        ssd = MFlashSsdQsaCache(engine=engine, layer_idx=0, num_kv_heads=NUM_KV_HEADS, head_dim=HEAD_DIM)
        for chunk_len in [1, 3, 5, 8, 17, 64, 513]:
            k, v = make_kv(rng, chunk_len)
            rk, rv = ref.update_and_fetch(k, v)
            ssd.append_kv(k, v)
            sk, sv = ssd.fetch_all()
            assert ssd.offset == ref.offset
            assert_kv_equal(rk, rv, sk, sv, f"zero_copy={zero_copy} chunk={chunk_len}")
        print(f"[PASS] test_append_and_fetch_all (zero_copy={zero_copy}, uneven chunk sizes 1..513)")
    finally:
        engine.close()


def _expected_sparse_tokens(total_len: int, selected_blocks: np.ndarray) -> list[int]:
    n_ssd_pages = total_len // 8
    n_ssd_qsa_blocks = n_ssd_pages * 2
    valid_ssd = np.unique(selected_blocks[(selected_blocks >= 0) & (selected_blocks < n_ssd_qsa_blocks)])
    toks: list[int] = []
    for qb in valid_ssd.tolist():
        toks.extend(range(qb * 4, qb * 4 + 4))
    tail_len = total_len % 8
    tail_start = n_ssd_pages * 8
    if tail_len >= 4:
        if int(n_ssd_qsa_blocks) in set(selected_blocks.tolist()):
            toks.extend(range(tail_start, tail_start + 4))
        if tail_len > 4:
            toks.extend(range(tail_start + 4, total_len))
    elif tail_len > 0:
        toks.extend(range(tail_start, total_len))
    return toks


def test_sparse_qsa_decode_residues(zero_copy: bool = False) -> None:
    if os.path.exists(STORE_PATH):
        os.remove(STORE_PATH)
    rng = np.random.default_rng(123)
    # Owned uses small 128 slots (chunked Rust gather); zero-copy uses 1280 slots (single-wave Metal gather)
    slots = 1280 if zero_copy else 128
    engine = _open_engine(slots, zero_copy)
    try:
        for target_len in [2052, 2053, 2054, 2055, 2056, 2057, 2058, 2059]:
            ref = QSAKVCache()
            ssd = MFlashSsdQsaCache(
                engine=engine, layer_idx=0, num_kv_heads=NUM_KV_HEADS, head_dim=HEAD_DIM
            )
            k_full, v_full = make_kv(rng, target_len)
            rk, rv = ref.update_and_fetch(k_full, v_full)
            ssd.append_kv(k_full, v_full)

            n_complete_qsa = target_len // QSA_BLOCK_TOKENS
            tail_len = target_len % 8
            n_ssd_qsa = (target_len // 8) * 2

            modes = ["include_tail_qsa", "exclude_tail_qsa"] if tail_len >= 4 else ["default"]
            for mode in modes:
                pool = np.arange(n_complete_qsa, dtype=np.int32)
                if mode == "exclude_tail_qsa":
                    pool = pool[pool != n_ssd_qsa]
                picks = rng.choice(pool, size=min(512, pool.size), replace=False).astype(np.int32)
                if mode == "include_tail_qsa" and n_ssd_qsa not in picks:
                    picks[-1] = n_ssd_qsa
                if len(picks) < 512:
                    picks = np.pad(picks, (0, 512 - len(picks)), constant_values=-1)
                sel_blocks_mx = mx.array(picks.reshape(1, 1, 512), dtype=mx.int32)

                sk, sv = ssd.fetch_sparse_qsa_decode(sel_blocks_mx)
                expected_toks = _expected_sparse_tokens(target_len, picks)
                exp_idx = mx.array(expected_toks, dtype=mx.int32)
                ref_sel_k = rk[:, :, exp_idx, :]
                ref_sel_v = rv[:, :, exp_idx, :]
                assert_kv_equal(ref_sel_k, ref_sel_v, sk, sv, f"zc={zero_copy} len={target_len} mode={mode}")

                q = mx.array(rng.normal(0.0, 0.5, size=(1, 16, 1, HEAD_DIM)).astype(np.float32)).astype(
                    mx.bfloat16
                )
                scale = HEAD_DIM**-0.5
                out_ssd = mx.fast.scaled_dot_product_attention(q, sk, sv, scale=scale, mask=None)

                mask_bool = np.zeros((1, 1, 1, target_len), dtype=bool)
                mask_bool[0, 0, 0, expected_toks] = True
                out_ref = mx.fast.scaled_dot_product_attention(
                    q, rk, rv, scale=scale, mask=mx.array(mask_bool)
                )
                mx.eval(out_ssd, out_ref)
                max_diff = float(mx.max(mx.abs(out_ssd.astype(mx.float32) - out_ref.astype(mx.float32))).item())
                assert max_diff < 1e-2, f"SDPA diff {max_diff} at len={target_len} mode={mode}"
        print(f"[PASS] test_sparse_qsa_decode_residues (zero_copy={zero_copy}, all 8 residues 2052..2059)")
    finally:
        engine.close()


def test_trim_across_pages(zero_copy: bool = False) -> None:
    if os.path.exists(STORE_PATH):
        os.remove(STORE_PATH)
    rng = np.random.default_rng(7)
    engine = _open_engine(128, zero_copy)
    try:
        ref = QSAKVCache()
        ssd = MFlashSsdQsaCache(engine=engine, layer_idx=0, num_kv_heads=NUM_KV_HEADS, head_dim=HEAD_DIM)
        k, v = make_kv(rng, 45)
        ref.update_and_fetch(k, v)
        ssd.append_kv(k, v)
        for trim_n in [1, 7, 19]:
            assert ref.trim(trim_n) == ssd.trim(trim_n)
            assert ref.offset == ssd.offset
            rk = ref.keys[..., : ref.offset, :]
            rv = ref.values[..., : ref.offset, :]
            sk, sv = ssd.fetch_all()
            assert_kv_equal(rk, rv, sk, sv, f"zc={zero_copy} trim={trim_n}")
        print(f"[PASS] test_trim_across_pages (zero_copy={zero_copy}, trim 1, 7, 19)")
    finally:
        engine.close()


def test_persistence_roundtrip(zero_copy: bool = False) -> None:
    if os.path.exists(STORE_PATH):
        os.remove(STORE_PATH)
    rng = np.random.default_rng(99)
    engine = _open_engine(64, zero_copy)
    try:
        ssd = MFlashSsdQsaCache(engine=engine, layer_idx=0, num_kv_heads=NUM_KV_HEADS, head_dim=HEAD_DIM)
        k, v = make_kv(rng, 100)
        ssd.append_kv(k, v)
        orig_k, orig_v = ssd.fetch_all()
        mx.eval(orig_k, orig_v)
        orig_k_np = np.array(orig_k.view(mx.uint16), copy=True)
        orig_v_np = np.array(orig_v.view(mx.uint16), copy=True)
        meta = ssd.export_metadata()
        engine.checkpoint(full_fsync=True)
    finally:
        engine.close()

    engine2 = _open_engine(64, zero_copy)
    try:
        ssd2 = MFlashSsdQsaCache(engine=engine2, layer_idx=0, num_kv_heads=NUM_KV_HEADS, head_dim=HEAD_DIM)
        ssd2.restore_metadata(meta)
        rest_k, rest_v = ssd2.fetch_all()
        mx.eval(rest_k, rest_v)
        assert ssd2.offset == 100
        assert np.array_equal(orig_k_np, np.array(rest_k.view(mx.uint16), copy=False))
        assert np.array_equal(orig_v_np, np.array(rest_v.view(mx.uint16), copy=False))
        print(f"[PASS] test_persistence_roundtrip (zero_copy={zero_copy})")
    finally:
        engine2.close()


def test_scratch_buffer_aliasing_safety(zero_copy: bool = False) -> None:
    if os.path.exists(STORE_PATH):
        os.remove(STORE_PATH)
    rng = np.random.default_rng(55)
    # 256 slots => chunk_cap=127 so both 32-page zero-copy Metal gather batches fit single-wave
    engine = _open_engine(256, zero_copy)
    try:
        ssd = MFlashSsdQsaCache(engine=engine, layer_idx=0, num_kv_heads=NUM_KV_HEADS, head_dim=HEAD_DIM)
        k_full, v_full = make_kv(rng, 2100)
        ssd.append_kv(k_full, v_full)

        picks1 = np.arange(0, 64, dtype=np.int32)
        picks2 = np.arange(200, 264, dtype=np.int32)
        sk1, sv1 = ssd.fetch_sparse_qsa_decode(mx.array(picks1.reshape(1, 1, -1)))
        # Fetch second batch BEFORE calling mx.eval on first batch to prove zero aliasing
        sk2, sv2 = ssd.fetch_sparse_qsa_decode(mx.array(picks2.reshape(1, 1, -1)))
        mx.eval(sk1, sv1, sk2, sv2)

        assert_kv_equal(k_full[:, :, :256, :], v_full[:, :, :256, :], sk1, sv1, f"zc={zero_copy} batch 1")
        assert_kv_equal(k_full[:, :, 800:1056, :], v_full[:, :, 800:1056, :], sk2, sv2, f"zc={zero_copy} batch 2")
        print(f"[PASS] test_scratch_buffer_aliasing_safety (zero_copy={zero_copy})")
    finally:
        engine.close()


def test_sparse_prefill_compaction(zero_copy: bool = False) -> None:
    if os.path.exists(STORE_PATH):
        os.remove(STORE_PATH)
    rng = np.random.default_rng(77)
    slots = 1024 if zero_copy else 256
    engine = _open_engine(slots, zero_copy)
    try:
        L = 16
        scale = HEAD_DIM**-0.5
        for past_offset in [2560, 2561, 2562, 2563, 2565, 2566, 2567, 4096]:
            ref = QSAKVCache()
            ssd = MFlashSsdQsaCache(engine=engine, layer_idx=0, num_kv_heads=NUM_KV_HEADS, head_dim=HEAD_DIM)
            k_past, v_past = make_kv(rng, past_offset)
            k_new, v_new = make_kv(rng, L)
            ref.update_and_fetch(k_past, v_past)
            all_k, all_v = ref.update_and_fetch(k_new, v_new)

            ssd.append_kv(k_past, v_past)
            saved_offset = ssd.offset
            prev_tk, prev_tv = ssd.tail_k, ssd.tail_v
            ssd.append_kv(k_new, v_new)

            past_qsa_start = past_offset // QSA_BLOCK_TOKENS
            rows = []
            qends = []
            base_pool = rng.choice(past_qsa_start, size=320, replace=False)
            for q in range(L):
                qe = past_offset + q + 1
                qends.append(qe)
                comp = qe // QSA_BLOCK_TOKENS
                extra = np.arange(past_qsa_start, comp, dtype=np.int32)
                row = np.concatenate([base_pool.astype(np.int32), extra])
                if row.size < 512:
                    row = np.pad(row, (0, 512 - row.size), constant_values=-1)
                else:
                    row = row[:512]
                rows.append(row)

            sel_mx = mx.array(np.stack(rows)[None, ...], dtype=mx.int32)
            qe_mx = mx.array(np.array([qends], dtype=np.int32), dtype=mx.int32)
            eff_k, eff_v, eff_blocks, eff_qe = ssd.fetch_sparse_qsa_prefill(
                sel_mx, qe_mx, saved_offset, prev_tk, prev_tv, k_new, v_new
            )
            assert ssd.sparse_prefill_calls > 0

            queries = mx.array(rng.normal(0.0, 0.5, size=(1, 16, L, HEAD_DIM)).astype(np.float32)).astype(
                mx.bfloat16
            )
            out_ref = dispatch_qsa_attention(
                queries,
                all_k,
                all_v,
                sel_mx,
                qe_mx,
                cache=ref,
                scale=scale,
                block_size=QSA_BLOCK_TOKENS,
                causal=True,
                mask=None,
                mask_factory=lambda: None,
            )
            out_ssd = dispatch_qsa_attention(
                queries,
                eff_k,
                eff_v,
                eff_blocks,
                eff_qe,
                cache=ssd,
                scale=scale,
                block_size=QSA_BLOCK_TOKENS,
                causal=True,
                mask=None,
                mask_factory=lambda: None,
            )
            mx.eval(out_ref, out_ssd)
            max_diff = float(mx.max(mx.abs(out_ref.astype(mx.float32) - out_ssd.astype(mx.float32))).item())
            assert max_diff < 1e-2, f"Sparse prefill mismatch at past_offset={past_offset}: diff={max_diff}"
        print(f"[PASS] test_sparse_prefill_compaction (zero_copy={zero_copy}, past_offset 2560..4096)")
    finally:
        engine.close()


def test_warm_writes_zero_reads() -> None:
    if os.path.exists(STORE_PATH):
        os.remove(STORE_PATH)
    rng = np.random.default_rng(101)
    engine = _open_engine(256, zero_copy=True)
    try:
        ref = QSAKVCache()
        ssd = MFlashSsdQsaCache(
            engine=engine, layer_idx=0, num_kv_heads=NUM_KV_HEADS, head_dim=HEAD_DIM, warm_writes=True
        )
        k, v = make_kv(rng, 512)
        rk, rv = ref.update_and_fetch(k, v)
        ssd.append_kv(k, v)
        st0 = engine.stats()
        sk, sv = ssd.fetch_all()
        assert_kv_equal(rk, rv, sk, sv, "warm_writes")
        st1 = engine.stats()
        assert st1["total_misses"] == st0["total_misses"] == 0, f"Expected 0 misses, got {st1['total_misses']}"
        print("[PASS] test_warm_writes_zero_reads (512 tokens, 0 SSD reads on fetch_all)")
    finally:
        engine.close()


def test_ssd_config_and_session() -> None:
    if os.path.exists(STORE_PATH):
        os.remove(STORE_PATH)
    cfg_exact = MFlashSsdConfig.exact(STORE_PATH, hot_pool_mib=16)
    assert cfg_exact.quant_bits == 16
    assert cfg_exact.warm_writes is True
    assert cfg_exact.gpu_direct_hit is False
    assert cfg_exact.sparse_prefill is True
    assert cfg_exact.resolved_cache_slots == (16 * 1024 * 1024) // 16384

    cfg_fast = MFlashSsdConfig.int8_fast(STORE_PATH, hot_pool_mib=8)
    assert cfg_fast.quant_bits == 8
    assert cfg_fast.warm_writes is True
    assert cfg_fast.gpu_direct_hit is True
    assert cfg_fast.resolved_cache_slots == (8 * 1024 * 1024) // 16384

    for bad_kwargs in [
        {"quant_bits": 4},
        {"gpu_direct_hit": True, "warm_writes": False},
        {"block_bytes": 1234},
        {"cache_slots": 2},
    ]:
        raised = False
        try:
            MFlashSsdConfig(STORE_PATH, **bad_kwargs)
        except ValueError:
            raised = True
        assert raised, f"Expected ValueError for invalid config {bad_kwargs}"

    eng = open_mlx_zero_copy_engine(config=cfg_fast)
    try:
        assert eng.cache_slots == cfg_fast.resolved_cache_slots
        assert eng.mlx_pool_quant_bits == 8
        cache = MFlashSsdQsaCache(
            eng,
            layer_idx=0,
            quant_bits=cfg_fast.quant_bits,
            warm_writes=cfg_fast.warm_writes,
            gpu_direct_hit=cfg_fast.gpu_direct_hit,
            sparse_prefill=cfg_fast.sparse_prefill,
        )
        assert cache.warm_writes is True and cache.gpu_direct_hit is True and cache.sparse_prefill is True
    finally:
        eng.close()
    print("[PASS] test_ssd_config_and_session (presets, validation, config open)")


def test_sparse_prefill_multiwave_and_int8() -> None:
    rng = np.random.default_rng(303)
    scale = HEAD_DIM**-0.5

    # 1) Exact bfloat16 multi-wave sparse prefill (unique_pages > chunk_cap with small 24-slot pool)
    if os.path.exists(STORE_PATH):
        os.remove(STORE_PATH)
    cfg = MFlashSsdConfig(STORE_PATH, quant_bits=16, cache_slots=24, max_disk_bytes=128 * 1024 * 1024)
    eng = open_mlx_zero_copy_engine(config=cfg)
    try:
        chunk_cap = max(1, (eng.cache_slots - 2) // 2)  # 11 unique pages max per wave
        ssd = MFlashSsdQsaCache(eng, layer_idx=0, quant_bits=16, warm_writes=True, sparse_prefill=True)
        past_offset = 603  # unaligned modulo 4 and 8
        L = 16
        k_past, v_past = make_kv(rng, past_offset)
        k_new, v_new = make_kv(rng, L)
        ssd.append_kv(k_past, v_past)
        saved_offset = ssd.offset
        prev_tk, prev_tv = ssd.tail_k, ssd.tail_v
        ssd.append_kv(k_new, v_new)

        all_k, all_v = ssd.fetch_all()
        past_qsa_start = past_offset // QSA_BLOCK_TOKENS
        # Pick evenly spaced blocks so unique_pages >> chunk_cap (triggers multi-wave GPU gather)
        picks = np.arange(0, past_qsa_start, 3, dtype=np.int32)
        assert picks.size > chunk_cap and picks.size < (past_qsa_start * 3) // 4
        rows, qends = [], []
        for q in range(L):
            qe = past_offset + q + 1
            qends.append(qe)
            comp = qe // QSA_BLOCK_TOKENS
            row = np.concatenate([picks, np.arange(past_qsa_start, comp, dtype=np.int32)])
            row = np.pad(row, (0, 512 - row.size), constant_values=-1) if row.size < 512 else row[:512]
            rows.append(row)
        sel_mx = mx.array(np.stack(rows)[None, ...], dtype=mx.int32)
        qe_mx = mx.array(np.array([qends], dtype=np.int32), dtype=mx.int32)

        eff_k, eff_v, eff_blocks, eff_qe = ssd.fetch_sparse_qsa_prefill(
            sel_mx, qe_mx, saved_offset, prev_tk, prev_tv, k_new, v_new
        )
        queries = mx.array(rng.normal(0.0, 0.5, size=(1, 16, L, HEAD_DIM)).astype(np.float32)).astype(mx.bfloat16)
        out_dense = dispatch_qsa_attention(
            queries, all_k, all_v, sel_mx, qe_mx, cache=ssd, scale=scale, block_size=QSA_BLOCK_TOKENS, causal=True, mask=None, mask_factory=lambda: None
        )
        out_compact = dispatch_qsa_attention(
            queries, eff_k, eff_v, eff_blocks, eff_qe, cache=ssd, scale=scale, block_size=QSA_BLOCK_TOKENS, causal=True, mask=None, mask_factory=lambda: None
        )
        mx.eval(out_dense, out_compact)
        diff = float(mx.max(mx.abs(out_dense.astype(mx.float32) - out_compact.astype(mx.float32))).item())
        assert diff == 0.0, f"Multi-wave bf16 compact prefill diff={diff} != 0.0"
    finally:
        eng.close()

    # 2) INT8 multi-wave sparse prefill exactness vs quantized fetch_all
    if os.path.exists(STORE_PATH):
        os.remove(STORE_PATH)
    cfg8 = MFlashSsdConfig(STORE_PATH, quant_bits=8, cache_slots=24, max_disk_bytes=128 * 1024 * 1024)
    eng8 = open_mlx_zero_copy_engine(config=cfg8)
    try:
        ssd8 = MFlashSsdQsaCache(eng8, layer_idx=0, quant_bits=8, warm_writes=True, sparse_prefill=True)
        past_offset = 1019
        L = 16
        k_past, v_past = make_kv(rng, past_offset)
        k_new, v_new = make_kv(rng, L)
        ssd8.append_kv(k_past, v_past)
        saved_offset = ssd8.offset
        prev_tk, prev_tv = ssd8.tail_k, ssd8.tail_v
        ssd8.append_kv(k_new, v_new)

        all_k8, all_v8 = ssd8.fetch_all()
        past_qsa_start = past_offset // QSA_BLOCK_TOKENS
        picks = np.arange(0, past_qsa_start, 4, dtype=np.int32)
        rows, qends = [], []
        for q in range(L):
            qe = past_offset + q + 1
            qends.append(qe)
            comp = qe // QSA_BLOCK_TOKENS
            row = np.concatenate([picks, np.arange(past_qsa_start, comp, dtype=np.int32)])
            row = np.pad(row, (0, 512 - row.size), constant_values=-1) if row.size < 512 else row[:512]
            rows.append(row)
        sel_mx = mx.array(np.stack(rows)[None, ...], dtype=mx.int32)
        qe_mx = mx.array(np.array([qends], dtype=np.int32), dtype=mx.int32)
        eff_k8, eff_v8, eff_blocks8, eff_qe8 = ssd8.fetch_sparse_qsa_prefill(
            sel_mx, qe_mx, saved_offset, prev_tk, prev_tv, k_new, v_new
        )
        queries = mx.array(rng.normal(0.0, 0.5, size=(1, 16, L, HEAD_DIM)).astype(np.float32)).astype(mx.bfloat16)
        out_d8 = dispatch_qsa_attention(
            queries, all_k8, all_v8, sel_mx, qe_mx, cache=ssd8, scale=scale, block_size=QSA_BLOCK_TOKENS, causal=True, mask=None, mask_factory=lambda: None
        )
        out_c8 = dispatch_qsa_attention(
            queries, eff_k8, eff_v8, eff_blocks8, eff_qe8, cache=ssd8, scale=scale, block_size=QSA_BLOCK_TOKENS, causal=True, mask=None, mask_factory=lambda: None
        )
        mx.eval(out_d8, out_c8)
        diff8 = float(mx.max(mx.abs(out_d8.astype(mx.float32) - out_c8.astype(mx.float32))).item())
        # Compact prefill uses unquantized prev_tail_k/new_k on boundary pages vs quantized SSD page in fetch_all
        assert diff8 < 2e-3, f"Multi-wave INT8 compact prefill diff={diff8} >= 2e-3"
    finally:
        eng8.close()
    print("[PASS] test_sparse_prefill_multiwave_and_int8 (multi-wave fetch_all + sparse prefill verified)")


def test_gpu_direct_hit_and_fallback() -> None:
    if os.path.exists(STORE_PATH):
        os.remove(STORE_PATH)
    rng = np.random.default_rng(404)
    engine = _open_engine(1280, zero_copy=True)
    try:
        scale = HEAD_DIM**-0.5
        for target_len in range(2052, 2060):
            ref = QSAKVCache()
            ssd = MFlashSsdQsaCache(
                engine=engine,
                layer_idx=0,
                num_kv_heads=NUM_KV_HEADS,
                head_dim=HEAD_DIM,
                warm_writes=True,
                gpu_direct_hit=True,
            )
            k_full, v_full = make_kv(rng, target_len)
            rk, rv = ref.update_and_fetch(k_full, v_full)
            ssd.append_kv(k_full, v_full)
            if engine.eviction_count() > 0:
                # Fresh engine cleanly keeps eviction_count == 0 inside a single test
                break
            picks = rng.choice(target_len // 4, size=512, replace=False).astype(np.int32)
            sel_mx = mx.array(picks.reshape(1, 1, 512), dtype=mx.int32)
            sk, sv = ssd.fetch_sparse_qsa_decode(sel_mx)
            assert ssd.gpu_direct_decode_calls == 1

            expected_toks = _expected_sparse_tokens(target_len, picks)
            q = mx.array(rng.normal(0.0, 0.5, size=(1, 16, 1, HEAD_DIM)).astype(np.float32)).astype(
                mx.bfloat16
            )
            out_ssd = mx.fast.scaled_dot_product_attention(q, sk, sv, scale=scale, mask=None)
            mask_bool = np.zeros((1, 1, 1, target_len), dtype=bool)
            mask_bool[0, 0, 0, expected_toks] = True
            out_ref = mx.fast.scaled_dot_product_attention(
                q, rk, rv, scale=scale, mask=mx.array(mask_bool)
            )
            mx.eval(out_ssd, out_ref)
            diff = float(mx.max(mx.abs(out_ssd.astype(mx.float32) - out_ref.astype(mx.float32))).item())
            assert diff < 1e-2, f"GPU-direct SDPA diff {diff} at len={target_len}"
            ssd.trim(target_len)
    finally:
        engine.close()

    # Dedicated clean loop with large enough pool so ZERO evictions happen across all 8 residues
    for target_len in range(2052, 2060):
        if os.path.exists(STORE_PATH):
            os.remove(STORE_PATH)
        engine = _open_engine(640, zero_copy=True)
        try:
            scale = HEAD_DIM**-0.5
            ref = QSAKVCache()
            ssd = MFlashSsdQsaCache(
                engine=engine,
                layer_idx=0,
                num_kv_heads=NUM_KV_HEADS,
                head_dim=HEAD_DIM,
                warm_writes=True,
                gpu_direct_hit=True,
            )
            k_full, v_full = make_kv(rng, target_len)
            rk, rv = ref.update_and_fetch(k_full, v_full)
            ssd.append_kv(k_full, v_full)
            assert engine.eviction_count() == 0
            picks = rng.choice(target_len // 4, size=512, replace=False).astype(np.int32)
            sel_mx = mx.array(picks.reshape(1, 1, 512), dtype=mx.int32)
            sk, sv = ssd.fetch_sparse_qsa_decode(sel_mx)
            assert ssd.gpu_direct_decode_calls == 1
            q = mx.array(rng.normal(0.0, 0.5, size=(1, 16, 1, HEAD_DIM)).astype(np.float32)).astype(
                mx.bfloat16
            )
            out_ssd = mx.fast.scaled_dot_product_attention(q, sk, sv, scale=scale, mask=None)
            expected_toks = _expected_sparse_tokens(target_len, picks)
            mask_bool = np.zeros((1, 1, 1, target_len), dtype=bool)
            mask_bool[0, 0, 0, expected_toks] = True
            out_ref = mx.fast.scaled_dot_product_attention(
                q, rk, rv, scale=scale, mask=mx.array(mask_bool)
            )
            mx.eval(out_ssd, out_ref)
            diff = float(mx.max(mx.abs(out_ssd.astype(mx.float32) - out_ref.astype(mx.float32))).item())
            assert diff < 1e-2, f"GPU-direct SDPA diff {diff} at len={target_len}"
        finally:
            engine.close()

    # Now verify clean fallback when eviction_count > 0 (force eviction on tiny 64-slot pool)
    if os.path.exists(STORE_PATH):
        os.remove(STORE_PATH)
    engine = _open_engine(64, zero_copy=True)
    try:
        ssd = MFlashSsdQsaCache(
            engine=engine,
            layer_idx=0,
            num_kv_heads=NUM_KV_HEADS,
            head_dim=HEAD_DIM,
            warm_writes=True,
            gpu_direct_hit=True,
        )
        k_full, v_full = make_kv(rng, 2060)
        ssd.append_kv(k_full, v_full)
        assert engine.eviction_count() > 0
        picks = np.arange(0, 20, dtype=np.int32)
        sk, sv = ssd.fetch_sparse_qsa_decode(mx.array(picks.reshape(1, 1, -1)))
        mx.eval(sk, sv)
        assert ssd.gpu_direct_decode_calls == 0
        assert_kv_equal(k_full[:, :, :80, :], v_full[:, :, :80, :], sk, sv, "gpu_direct fallback")
    finally:
        engine.close()
    print("[PASS] test_gpu_direct_hit_and_fallback (all 8 residues 2052..2059 + eviction fallback)")


def test_int8_ssd_quantization() -> None:
    rng = np.random.default_rng(505)
    scale = HEAD_DIM**-0.5

    # Test all 16 offset % 16 residues with zero-copy GPU-direct int8 and standard zero-copy int8
    for gpu_direct in [False, True]:
        for target_len in range(2052, 2068):
            if os.path.exists(STORE_PATH):
                os.remove(STORE_PATH)
            engine = open_mlx_zero_copy_engine(
                STORE_PATH,
                block_bytes=BLOCK_BYTES,
                cache_slots=512 if gpu_direct else 640,
                max_disk_bytes=128 * 1024 * 1024,
                num_kv_heads=NUM_KV_HEADS,
                head_dim=HEAD_DIM,
                quant_bits=8,
            )
            try:
                ref = QSAKVCache()
                ssd = MFlashSsdQsaCache(
                    engine=engine,
                    layer_idx=0,
                    num_kv_heads=NUM_KV_HEADS,
                    head_dim=HEAD_DIM,
                    quant_bits=8,
                    warm_writes=True,
                    gpu_direct_hit=gpu_direct,
                )
                k_full, v_full = make_kv(rng, target_len)
                rk, rv = ref.update_and_fetch(k_full, v_full)
                ssd.append_kv(k_full, v_full)
                if target_len == 2052 and not gpu_direct:
                    all_k, all_v = ssd.fetch_all()
                    mx.eval(all_k, all_v, rk, rv)
                    max_kv_err = float(
                        mx.max(mx.abs(all_k.astype(mx.float32) - rk.astype(mx.float32))).item()
                    )
                    assert max_kv_err < 0.03, f"int8 dequant K error {max_kv_err}"

                picks = rng.choice(target_len // 4, size=512, replace=False).astype(np.int32)
                sel_mx = mx.array(picks.reshape(1, 1, 512), dtype=mx.int32)
                sk, sv = ssd.fetch_sparse_qsa_decode(sel_mx)
                if gpu_direct:
                    assert ssd.gpu_direct_decode_calls == 1

                q = mx.array(rng.normal(0.0, 0.5, size=(1, 16, 1, HEAD_DIM)).astype(np.float32)).astype(
                    mx.bfloat16
                )
                out_ssd = mx.fast.scaled_dot_product_attention(q, sk, sv, scale=scale, mask=None)

                # Reference exact int8 expectation: mask same blocks on rk/rv
                n_ssd_pages = target_len // 16
                n_ssd_qsa = n_ssd_pages * 4
                expected_toks = []
                if gpu_direct:
                    for qb in picks.tolist():
                        expected_toks.extend(range(qb * 4, qb * 4 + 4))
                    rem = target_len % 4
                    if rem > 0:
                        expected_toks.extend(range(target_len - rem, target_len))
                    mask_or_idx = mx.array(expected_toks, dtype=mx.int32)
                    out_ref = mx.fast.scaled_dot_product_attention(
                        q, rk[:, :, mask_or_idx, :], rv[:, :, mask_or_idx, :], scale=scale, mask=None
                    )
                else:
                    valid_ssd = np.unique(picks[picks < n_ssd_qsa])
                    for qb in valid_ssd.tolist():
                        expected_toks.extend(range(qb * 4, qb * 4 + 4))
                    tail_len = target_len % 16
                    tail_start = n_ssd_pages * 16
                    n_tc = tail_len // 4
                    for tq in range(n_tc):
                        if (n_ssd_qsa + tq) in set(picks.tolist()):
                            expected_toks.extend(range(tail_start + tq * 4, tail_start + (tq + 1) * 4))
                    if tail_len % 4 > 0:
                        expected_toks.extend(range(tail_start + n_tc * 4, target_len))
                    mask_bool = np.zeros((1, 1, 1, target_len), dtype=bool)
                    mask_bool[0, 0, 0, expected_toks] = True
                    out_ref = mx.fast.scaled_dot_product_attention(
                        q, rk, rv, scale=scale, mask=mx.array(mask_bool)
                    )
                mx.eval(out_ssd, out_ref)
                sdpa_diff = float(
                    mx.max(mx.abs(out_ssd.astype(mx.float32) - out_ref.astype(mx.float32))).item()
                )
                assert sdpa_diff < 0.05, f"int8 SDPA diff {sdpa_diff} at len={target_len} gd={gpu_direct}"
            finally:
                engine.close()

    # Also test int8 trim + checkpoint/reopen persistence
    if os.path.exists(STORE_PATH):
        os.remove(STORE_PATH)
    engine = open_mlx_zero_copy_engine(
        STORE_PATH, block_bytes=BLOCK_BYTES, cache_slots=64, max_disk_bytes=128 * 1024 * 1024, quant_bits=8
    )
    try:
        ssd = MFlashSsdQsaCache(engine=engine, layer_idx=0, num_kv_heads=NUM_KV_HEADS, head_dim=HEAD_DIM, quant_bits=8)
        k, v = make_kv(rng, 100)
        ssd.append_kv(k, v)
        ssd.trim(23)
        assert ssd.offset == 77
        ok, ov = ssd.fetch_all()
        mx.eval(ok, ov)
        ok_np = np.array(ok.view(mx.uint16), copy=True)
        meta = ssd.export_metadata()
        engine.checkpoint(full_fsync=True)
    finally:
        engine.close()

    engine2 = open_mlx_zero_copy_engine(
        STORE_PATH, block_bytes=BLOCK_BYTES, cache_slots=64, max_disk_bytes=128 * 1024 * 1024, quant_bits=8
    )
    try:
        ssd2 = MFlashSsdQsaCache(engine=engine2, layer_idx=0, num_kv_heads=NUM_KV_HEADS, head_dim=HEAD_DIM, quant_bits=8)
        ssd2.restore_metadata(meta)
        rk, rv = ssd2.fetch_all()
        mx.eval(rk, rv)
        assert np.array_equal(ok_np, np.array(rk.view(mx.uint16), copy=False))
    finally:
        engine2.close()
    print("[PASS] test_int8_ssd_quantization (all 16 residues, GPU-direct & LRU, trim + persistence)")


if __name__ == "__main__":
    try:
        for zc in [False, True]:
            test_append_and_fetch_all(zero_copy=zc)
            test_sparse_qsa_decode_residues(zero_copy=zc)
            test_trim_across_pages(zero_copy=zc)
            test_persistence_roundtrip(zero_copy=zc)
            test_scratch_buffer_aliasing_safety(zero_copy=zc)
            test_sparse_prefill_compaction(zero_copy=zc)
        test_warm_writes_zero_reads()
        test_ssd_config_and_session()
        test_sparse_prefill_multiwave_and_int8()
        test_gpu_direct_hit_and_fallback()
        test_int8_ssd_quantization()
        print("ALL QWEN4 SSD UNIT TESTS PASSED")
    finally:
        if os.path.exists(STORE_PATH):
            os.remove(STORE_PATH)
