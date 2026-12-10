"""Unit tests verifying MFlashSsdQsaCache matches MLX's QSAKVCache bit-for-bit."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mflashkv_mac import MFlashKvEngine
from mlx_qwen4_ssd import (
    MFlashSsdConfig,
    MFlashSsdQsaCache,
    PromptLookupDrafter,
    QSA_BLOCK_TOKENS,
    VisionFeatureCache,
    _sample_token_from_logits,
    generate_qwen4_speculative_ssd,
    make_thinking_budget_criteria,
    open_mlx_zero_copy_engine,
    restore_qwen4_session_state,
    snapshot_qwen4_session_state,
)
from mlx_vlm.models.cache import ArraysCache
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
    assert cfg_exact.gpu_direct_hit is True
    assert cfg_exact.async_prefetch is True
    assert cfg_exact.sparse_prefill is True
    assert cfg_exact.index_quant_bits == 16
    assert cfg_exact.resolved_cache_slots == (16 * 1024 * 1024) // 16384

    cfg_fast = MFlashSsdConfig.int8_fast(STORE_PATH, hot_pool_mib=8)
    assert cfg_fast.quant_bits == 8
    assert cfg_fast.kv_group_size == 32
    assert cfg_fast.warm_writes is True
    assert cfg_fast.gpu_direct_hit is True
    assert cfg_fast.async_prefetch is True
    assert cfg_fast.index_quant_bits == 16
    assert cfg_fast.resolved_cache_slots == (8 * 1024 * 1024) // 16384

    cfg_i4 = MFlashSsdConfig.int4_turbo(STORE_PATH, hot_pool_mib=8)
    assert cfg_i4.quant_bits == 4 and cfg_i4.kv_group_size == 64 and cfg_i4.index_quant_bits == 16

    for bad_kwargs in [
        {"quant_bits": 3},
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
                assert sdpa_diff < 0.02, f"uint8 SDPA diff {sdpa_diff} at len={target_len} gd={gpu_direct}"
            finally:
                engine.close()

    # Test group_size=(32, 64, 128) tight SDPA parity on group_size=32 (< 0.008) for zc True & False
    for zc_flag in (False, True):
        for gs in (32, 64, 128):
            if os.path.exists(STORE_PATH):
                os.remove(STORE_PATH)
            eng_gs = open_mlx_zero_copy_engine(
                STORE_PATH, block_bytes=BLOCK_BYTES, cache_slots=64, max_disk_bytes=128 * 1024 * 1024, quant_bits=8
            ) if zc_flag else MFlashKvEngine(
                STORE_PATH, block_bytes=BLOCK_BYTES, cache_slots=64, max_disk_bytes=128 * 1024 * 1024
            )
            try:
                ref_gs = QSAKVCache()
                ssd_gs = MFlashSsdQsaCache(
                    engine=eng_gs,
                    layer_idx=0,
                    num_kv_heads=NUM_KV_HEADS,
                    head_dim=HEAD_DIM,
                    quant_bits=8,
                    kv_group_size=gs,
                    gpu_direct_hit=zc_flag,
                )
                kg, vg = make_kv(rng, 263)
                rkg, rvg = ref_gs.update_and_fetch(kg, vg)
                ssd_gs.append_kv(kg, vg)
                picks_g = np.arange(0, 64, 4, dtype=np.int32)
                skg, svg = ssd_gs.fetch_sparse_qsa_decode(mx.array(picks_g.reshape(1, 1, 16), dtype=mx.int32))
                qg = mx.array(rng.normal(0.0, 0.5, size=(1, 16, 1, HEAD_DIM)).astype(np.float32)).astype(mx.bfloat16)
                out_g = mx.fast.scaled_dot_product_attention(qg, skg, svg, scale=scale, mask=None)
                exp_t = []
                for qb in picks_g.tolist():
                    exp_t.extend(range(qb * 4, qb * 4 + 4))
                exp_t.extend(range(260, 263))
                out_rg = mx.fast.scaled_dot_product_attention(
                    qg, rkg[:, :, mx.array(exp_t, dtype=mx.int32), :], rvg[:, :, mx.array(exp_t, dtype=mx.int32), :], scale=scale, mask=None
                )
                mx.eval(out_g, out_rg)
                diff_g = float(mx.max(mx.abs(out_g.astype(mx.float32) - out_rg.astype(mx.float32))).item())
                tol = 0.008 if gs == 32 else 0.025
                assert diff_g < tol, f"uint8 gs={gs} zc={zc_flag} SDPA diff={diff_g} >= {tol}"
            finally:
                eng_gs.close()

    # Also test uint8 trim + checkpoint/reopen persistence + kv_group_size mismatch check
    if os.path.exists(STORE_PATH):
        os.remove(STORE_PATH)
    engine = open_mlx_zero_copy_engine(
        STORE_PATH, block_bytes=BLOCK_BYTES, cache_slots=64, max_disk_bytes=128 * 1024 * 1024, quant_bits=8
    )
    try:
        ssd = MFlashSsdQsaCache(
            engine=engine, layer_idx=0, num_kv_heads=NUM_KV_HEADS, head_dim=HEAD_DIM, quant_bits=8, kv_group_size=32
        )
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
        bad8 = MFlashSsdQsaCache(
            engine=engine2, layer_idx=0, num_kv_heads=NUM_KV_HEADS, head_dim=HEAD_DIM, quant_bits=8, kv_group_size=64
        )
        bad_err = False
        try:
            bad8.restore_metadata(meta)
        except ValueError:
            bad_err = True
        assert bad_err, "expected ValueError on uint8 kv_group_size mismatch"

        ssd2 = MFlashSsdQsaCache(
            engine=engine2, layer_idx=0, num_kv_heads=NUM_KV_HEADS, head_dim=HEAD_DIM, quant_bits=8, kv_group_size=32
        )
        ssd2.restore_metadata(meta)
        rk, rv = ssd2.fetch_all()
        mx.eval(rk, rv)
        assert np.array_equal(ok_np, np.array(rk.view(mx.uint16), copy=False))
    finally:
        engine2.close()
    print("[PASS] test_int8_ssd_quantization (all 16 residues, group_size 32/64/128, GPU-direct & LRU, trim + persistence)")


def test_raw_planner_ring_state_and_async_prefetch() -> None:
    rng = np.random.default_rng(123)
    # (a) + (b) + (d): 2-deep gather ring (cache_slots=256), state property,
    # trim() draining across SSD pages, and plan_and_read_qsa_raw bit-for-bit bf16 parity
    if os.path.exists(STORE_PATH):
        os.remove(STORE_PATH)
    engine = open_mlx_zero_copy_engine(
        STORE_PATH,
        block_bytes=BLOCK_BYTES,
        cache_slots=256,
        max_disk_bytes=128 * 1024 * 1024,
        num_kv_heads=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
        quant_bits=16,
    )
    try:
        ref = QSAKVCache()
        ssd = MFlashSsdQsaCache(
            engine=engine,
            layer_idx=0,
            num_kv_heads=NUM_KV_HEADS,
            head_dim=HEAD_DIM,
            quant_bits=16,
            warm_writes=True,
            gpu_direct_hit=False,
        )
        # Keep non-empty tail initially to verify .state property
        k0, v0 = make_kv(rng, 13)
        ref.update_and_fetch(k0, v0)
        ssd.append_kv(k0, v0)
        st = ssd.state
        assert len(st) >= 2 and all(isinstance(x, mx.array) for x in st)

        # Append enough pages to test multi-page SSD + tail
        k1, v1 = make_kv(rng, 400)  # total 413 tokens -> 51 SSD pages + 5 tail tokens
        rk, rv = ref.update_and_fetch(k1, v1)
        ssd.append_kv(k1, v1)

        # Trigger two consecutive sparse decodes so 2-deep ring buffers hold unevaluated gathers,
        # and verify plan_and_read_qsa_raw filters negative/OOB/duplicate IDs bit-for-bit.
        n_ssd_qsa = ssd._ssd_page_count * ssd.qsa_per_page
        raw_picks_a = mx.array([[[-1, 5, 2, 2, n_ssd_qsa + 100, 17, 102, n_ssd_qsa]]], dtype=mx.int32)
        raw_picks_b = mx.array([[[0, 99, 103, 4, -7, 17, 102, 5]]], dtype=mx.int32)
        sk_a, sv_a = ssd.fetch_sparse_qsa_decode(raw_picks_a)
        sk_b, sv_b = ssd.fetch_sparse_qsa_decode(raw_picks_b)
        mx.eval(sk_a, sv_a, sk_b, sv_b)

        def _expected_sparse_idx(picks_np: np.ndarray, total_len: int, ssd_qsa: int) -> list[int]:
            valid_ssd = np.unique(picks_np[(picks_np >= 0) & (picks_np < ssd_qsa)])
            toks: list[int] = []
            for qb in valid_ssd.tolist():
                toks.extend(range(qb * QSA_BLOCK_TOKENS, qb * QSA_BLOCK_TOKENS + QSA_BLOCK_TOKENS))
            tail_len = total_len % ssd.tokens_per_page
            tail_start = (ssd_qsa // ssd.qsa_per_page) * ssd.tokens_per_page
            n_tc = tail_len // QSA_BLOCK_TOKENS
            for tq in range(n_tc):
                if np.any(picks_np == (ssd_qsa + tq)):
                    s = tail_start + tq * QSA_BLOCK_TOKENS
                    toks.extend(range(s, s + QSA_BLOCK_TOKENS))
            rem = total_len % QSA_BLOCK_TOKENS
            if rem > 0:
                toks.extend(range(total_len - rem, total_len))
            return toks

        idx_a = mx.array(_expected_sparse_idx(np.array(raw_picks_a[0, 0]), ref.offset, n_ssd_qsa), dtype=mx.int32)
        idx_b = mx.array(_expected_sparse_idx(np.array(raw_picks_b[0, 0]), ref.offset, n_ssd_qsa), dtype=mx.int32)
        assert_kv_equal(rk[:, :, idx_a, :], rv[:, :, idx_a, :], sk_a, sv_a, "raw_planner_a")
        assert_kv_equal(rk[:, :, idx_b, :], rv[:, :, idx_b, :], sk_b, sv_b, "raw_planner_b")

        # Populate ring again, then immediately trim() across SSD pages without explicit eval
        sk_c, sv_c = ssd.fetch_sparse_qsa_decode(raw_picks_a)
        _ = (sk_c, sv_c)
        ssd.trim(45)
        ref.trim(45)
        assert ssd.offset == ref.offset
        ok, ov = ssd.fetch_all()
        rk_t, rv_t = rk[:, :, : ref.offset, :], rv[:, :, : ref.offset, :]
        assert_kv_equal(rk_t, rv_t, ok, ov, "trim_drains_2deep_ring")
    finally:
        engine.close()

    # (c) async_prefetch=True with cache_slots=256 + cyclic _next_qsa_cache under forced evictions
    for qbits in (16, 8):
        if os.path.exists(STORE_PATH):
            os.remove(STORE_PATH)
        engine = open_mlx_zero_copy_engine(
            STORE_PATH,
            block_bytes=BLOCK_BYTES,
            cache_slots=256,
            max_disk_bytes=128 * 1024 * 1024,
            num_kv_heads=NUM_KV_HEADS,
            head_dim=HEAD_DIM,
            quant_bits=qbits,
        )
        try:
            ssd0 = MFlashSsdQsaCache(
                engine=engine,
                layer_idx=0,
                num_kv_heads=NUM_KV_HEADS,
                head_dim=HEAD_DIM,
                quant_bits=qbits,
                warm_writes=True,
                gpu_direct_hit=True,
                async_prefetch=True,
            )
            ssd1 = MFlashSsdQsaCache(
                engine=engine,
                layer_idx=1,
                num_kv_heads=NUM_KV_HEADS,
                head_dim=HEAD_DIM,
                quant_bits=qbits,
                warm_writes=True,
                gpu_direct_hit=True,
                async_prefetch=True,
            )
            ssd0._next_qsa_cache = ssd1
            ssd1._next_qsa_cache = ssd0
            ref0, ref1 = QSAKVCache(), QSAKVCache()

            # > 256 total pages across 2 layers forces LRU evictions
            n_toks = 160 * ssd0.tokens_per_page + 5
            k0, v0 = make_kv(rng, n_toks)
            k1, v1 = make_kv(rng, n_toks)
            rk0, rv0 = ref0.update_and_fetch(k0, v0)
            rk1, rv1 = ref1.update_and_fetch(k1, v1)
            ssd0.append_kv(k0, v0)
            ssd1.append_kv(k1, v1)
            assert engine.eviction_count() > 0, f"expected evictions for qbits={qbits}"

            n_qsa = ssd0._ssd_page_count * ssd0.qsa_per_page
            picks = np.sort(rng.choice(n_qsa, size=16, replace=False)).astype(np.int32)
            sel = mx.array(picks[None, None, :], dtype=mx.int32)
            for _step in range(3):
                for ssd_cur, rk_cur, rv_cur in ((ssd0, rk0, rv0), (ssd1, rk1, rv1)):
                    sk, sv = ssd_cur.fetch_sparse_qsa_decode(sel)
                    mx.eval(sk, sv)
                    toks: list[int] = []
                    for qb in picks.tolist():
                        toks.extend(range(qb * QSA_BLOCK_TOKENS, (qb + 1) * QSA_BLOCK_TOKENS))
                    rem = n_toks % QSA_BLOCK_TOKENS
                    if rem > 0:
                        toks.extend(range(n_toks - rem, n_toks))
                    idx_mx = mx.array(toks, dtype=mx.int32)
                    ek, ev = rk_cur[:, :, idx_mx, :], rv_cur[:, :, idx_mx, :]
                    if qbits == 16:
                        assert_kv_equal(ek, ev, sk, sv, f"async_prefetch bf16 layer={ssd_cur.layer_idx}")
                    else:
                        k_err = float(mx.max(mx.abs(ek.astype(mx.float32) - sk.astype(mx.float32))).item())
                        v_err = float(mx.max(mx.abs(ev.astype(mx.float32) - sv.astype(mx.float32))).item())
                        assert k_err < 0.06 and v_err < 0.06, f"int8 prefetch err k={k_err} v={v_err}"
        finally:
            engine.close()
    print("[PASS] test_raw_planner_ring_state_and_async_prefetch (2-deep ring, state, trim, async prefetch)")


def test_batched_sparse_verify_parity() -> None:
    rng = np.random.default_rng(777)
    scale = HEAD_DIM**-0.5
    L = 4
    K = 16

    for qbits in (16, 8):
        for gpu_direct in (True, False):
            # Force evictions when gpu_direct=False by filling a 256-slot engine with filler layers
            slots = 512 if gpu_direct else 256
            prefix_len = (31 * (16 if qbits == 8 else 8)) + (14 if qbits == 8 else 6)
            k_pre, v_pre = make_kv(rng, prefix_len)
            k_new, v_new = make_kv(rng, L)
            q = mx.array(rng.normal(0.0, 0.5, size=(1, 16, L, HEAD_DIM)).astype(np.float32)).astype(
                mx.bfloat16
            )

            # Build per-token causal top-K block selections across page boundary crossing inside L=4
            sel_rows: list[np.ndarray] = []
            for t in range(L):
                n_comp_t = (prefix_len + t + 1) // QSA_BLOCK_TOKENS
                picks = np.sort(rng.choice(n_comp_t, size=K, replace=False)).astype(np.int32)
                sel_rows.append(picks)
            sel_mx = mx.array(np.stack(sel_rows, axis=0)[None, ...], dtype=mx.int32)  # (1, L, K)

            # Reference: sequential step-by-step single-token fetch_sparse_qsa_decode
            ref_path = STORE_PATH + ".ref"
            for p in (STORE_PATH, ref_path):
                if os.path.exists(p):
                    os.remove(p)

            eng_ref = open_mlx_zero_copy_engine(
                ref_path,
                block_bytes=BLOCK_BYTES,
                cache_slots=slots,
                max_disk_bytes=128 * 1024 * 1024,
                num_kv_heads=NUM_KV_HEADS,
                head_dim=HEAD_DIM,
                quant_bits=qbits,
            )
            eng_bat = open_mlx_zero_copy_engine(
                STORE_PATH,
                block_bytes=BLOCK_BYTES,
                cache_slots=slots,
                max_disk_bytes=128 * 1024 * 1024,
                num_kv_heads=NUM_KV_HEADS,
                head_dim=HEAD_DIM,
                quant_bits=qbits,
            )
            try:
                ssd_ref = MFlashSsdQsaCache(
                    engine=eng_ref,
                    layer_idx=0,
                    num_kv_heads=NUM_KV_HEADS,
                    head_dim=HEAD_DIM,
                    quant_bits=qbits,
                    warm_writes=True,
                    gpu_direct_hit=gpu_direct,
                )
                ssd_bat = MFlashSsdQsaCache(
                    engine=eng_bat,
                    layer_idx=0,
                    num_kv_heads=NUM_KV_HEADS,
                    head_dim=HEAD_DIM,
                    quant_bits=qbits,
                    warm_writes=True,
                    gpu_direct_hit=gpu_direct,
                    async_prefetch=not gpu_direct,
                )
                ssd_ref.append_kv(k_pre, v_pre)
                ssd_bat.append_kv(k_pre, v_pre)

                if not gpu_direct:
                    # Allocate 260 extra blocks to guarantee eviction_count() > 0 (Path B)
                    fill_n = 260 * ssd_bat.tokens_per_page
                    kf, vf = make_kv(rng, fill_n)
                    fill_ref = MFlashSsdQsaCache(
                        engine=eng_ref,
                        layer_idx=1,
                        num_kv_heads=NUM_KV_HEADS,
                        head_dim=HEAD_DIM,
                        quant_bits=qbits,
                    )
                    fill_bat = MFlashSsdQsaCache(
                        engine=eng_bat,
                        layer_idx=1,
                        num_kv_heads=NUM_KV_HEADS,
                        head_dim=HEAD_DIM,
                        quant_bits=qbits,
                    )
                    ssd_bat._next_qsa_cache = fill_bat
                    fill_bat._next_qsa_cache = ssd_bat
                    fill_ref.append_kv(kf, vf)
                    fill_bat.append_kv(kf, vf)
                    assert eng_bat.eviction_count() > 0

                # Sequential single-token reference
                ref_outs: list[mx.array] = []
                for t in range(L):
                    ssd_ref.append_kv(k_new[:, :, t : t + 1, :], v_new[:, :, t : t + 1, :])
                    sk_t, sv_t = ssd_ref.fetch_sparse_qsa_decode(sel_mx[:, t : t + 1, :])
                    ref_outs.append(
                        mx.fast.scaled_dot_product_attention(
                            q[:, :, t : t + 1, :], sk_t, sv_t, scale=scale, mask=None
                        )
                    )
                out_ref = mx.concatenate(ref_outs, axis=2)

                # Batched L=4 sparse verify
                past_offset = ssd_bat.offset
                prev_tk, prev_tv = ssd_bat.tail_k, ssd_bat.tail_v
                ssd_bat.append_kv(k_new, v_new)
                out_bat = ssd_bat.attend_sparse_qsa_verify(
                    q, sel_mx, past_offset, prev_tk, prev_tv, k_new, v_new, scale
                )
                mx.eval(out_ref, out_bat)

                if qbits == 16:
                    assert np.array_equal(
                        np.array(out_ref.view(mx.uint16), copy=False),
                        np.array(out_bat.view(mx.uint16), copy=False),
                    ), f"bf16 batched verify mismatch (gd={gpu_direct})"
                else:
                    diff = float(
                        mx.max(mx.abs(out_ref.astype(mx.float32) - out_bat.astype(mx.float32))).item()
                    )
                    assert diff < 1e-3, f"int8 batched verify diff={diff} (gd={gpu_direct})"
            finally:
                eng_ref.close()
                eng_bat.close()
                if os.path.exists(ref_path):
                    os.remove(ref_path)
    print("[PASS] test_batched_sparse_verify_parity (L=4 page-crossing, bf16 bit-exact & int8, gd True/False)")


def test_dynamic_gpu_direct_and_b2s_eviction() -> None:
    rng = np.random.default_rng(909)
    scale = HEAD_DIM**-0.5

    for qbits in (16, 8):
        if os.path.exists(STORE_PATH):
            os.remove(STORE_PATH)
        # 256-slot pool; append >256 pages across 2 layers to force evictions cleanly
        engine = open_mlx_zero_copy_engine(
            STORE_PATH,
            block_bytes=BLOCK_BYTES,
            cache_slots=256,
            max_disk_bytes=128 * 1024 * 1024,
            num_kv_heads=NUM_KV_HEADS,
            head_dim=HEAD_DIM,
            quant_bits=qbits,
        )
        try:
            assert getattr(engine, "mlx_block_to_slot", None) is not None
            ssd0 = MFlashSsdQsaCache(
                engine=engine,
                layer_idx=0,
                num_kv_heads=NUM_KV_HEADS,
                head_dim=HEAD_DIM,
                quant_bits=qbits,
                warm_writes=True,
                gpu_direct_hit=True,
                async_prefetch=True,
            )
            ssd1 = MFlashSsdQsaCache(
                engine=engine,
                layer_idx=1,
                num_kv_heads=NUM_KV_HEADS,
                head_dim=HEAD_DIM,
                quant_bits=qbits,
                warm_writes=True,
                gpu_direct_hit=True,
                async_prefetch=True,
            )
            ssd0._next_qsa_cache = ssd1
            ssd1._next_qsa_cache = ssd0
            ref0 = QSAKVCache()

            # Allocate 180 pages (~1440 tok bf16 / ~2880 tok int8) + tail residue per layer = 360 pages > 256 slots
            n_toks = 180 * ssd0.tokens_per_page + 5
            k0, v0 = make_kv(rng, n_toks)
            k1, v1 = make_kv(rng, n_toks)
            rk0, rv0 = ref0.update_and_fetch(k0, v0)
            ssd0.append_kv(k0, v0)
            ssd1.append_kv(k1, v1)
            assert engine.eviction_count() > 0

            # (b) Verify _fetch_sparse_qsa_dynamic_gpu miss_mask marks evicted ssd0 blocks as 1
            # and resident blocks as 0
            b2s_np = np.array(engine.mlx_block_to_slot, copy=False)
            evicted_qsa = [
                i * ssd0.qsa_per_page
                for i, gid in enumerate(ssd0.ssd_pages)
                if b2s_np[gid] == 0xFFFFFFFF
            ]
            resident_qsa = [
                i * ssd0.qsa_per_page
                for i, gid in enumerate(ssd0.ssd_pages)
                if b2s_np[gid] != 0xFFFFFFFF
            ]
            assert evicted_qsa and resident_qsa, "expected mix of evicted and resident blocks on layer 0"
            probe_picks = mx.array([[[evicted_qsa[0], resident_qsa[0]]]], dtype=mx.int32)
            _pk, _pv, miss_mask = ssd0._fetch_sparse_qsa_dynamic_gpu(probe_picks)
            mx.eval(miss_mask)
            assert miss_mask.tolist() == [1, 0], f"unexpected miss_mask={miss_mask.tolist()}"

            # (a) fetch_sparse_qsa_decode under eviction uses dynamic path (ensure_qsa_resident + dynamic Metal gather)
            n_comp_qsa = n_toks // QSA_BLOCK_TOKENS
            picks = np.sort(rng.choice(n_comp_qsa, size=32, replace=False)).astype(np.int32)
            sel_mx = mx.array(picks.reshape(1, 1, 32), dtype=mx.int32)
            sk, sv = ssd0.fetch_sparse_qsa_decode(sel_mx)
            assert ssd0.dynamic_gpu_gather_calls == 1
            assert ssd0.gpu_direct_decode_calls == 0

            toks: list[int] = []
            for qb in picks.tolist():
                toks.extend(range(qb * QSA_BLOCK_TOKENS, (qb + 1) * QSA_BLOCK_TOKENS))
            rem = n_toks % QSA_BLOCK_TOKENS
            if rem > 0:
                toks.extend(range(n_toks - rem, n_toks))
            exp_idx = mx.array(toks, dtype=mx.int32)

            if qbits == 16:
                assert_kv_equal(rk0[:, :, exp_idx, :], rv0[:, :, exp_idx, :], sk, sv, "dynamic bf16")
            else:
                q = mx.array(rng.normal(0.0, 0.5, size=(1, 16, 1, HEAD_DIM)).astype(np.float32)).astype(
                    mx.bfloat16
                )
                out_ssd = mx.fast.scaled_dot_product_attention(q, sk, sv, scale=scale, mask=None)
                mask_bool = np.zeros((1, 1, 1, n_toks), dtype=bool)
                mask_bool[0, 0, 0, toks] = True
                out_ref = mx.fast.scaled_dot_product_attention(
                    q, rk0, rv0, scale=scale, mask=mx.array(mask_bool)
                )
                mx.eval(out_ssd, out_ref)
                diff = float(mx.max(mx.abs(out_ssd.astype(mx.float32) - out_ref.astype(mx.float32))).item())
                assert diff < 0.05, f"dynamic int8 SDPA diff={diff}"

            # (c) trim() across SSD pages invalidates freed blocks in mlx_block_to_slot
            # and truncates _scales_mx + _ssd_pages_mx
            pre_pages = len(ssd0.ssd_pages)
            trim_tokens = 2 * ssd0.tokens_per_page + 5
            freed_gids = list(ssd0.ssd_pages[-2:])
            ssd0.trim(trim_tokens)
            assert len(ssd0.ssd_pages) == pre_pages - 2
            assert ssd0._ssd_pages_mx is not None and int(ssd0._ssd_pages_mx.shape[0]) == pre_pages - 2
            if qbits == 8:
                assert ssd0._scales_mx is not None and int(ssd0._scales_mx.shape[0]) == pre_pages - 2
            b2s_after = np.array(engine.mlx_block_to_slot, copy=False)
            for gid in freed_gids:
                assert b2s_after[gid] == 0xFFFFFFFF, f"freed gid {gid} still present in mlx_block_to_slot"
        finally:
            engine.close()
    print("[PASS] test_dynamic_gpu_direct_and_b2s_eviction (miss_mask, bf16/int8 parity, trim b2s invalidation)")


def test_int4_ssd_quantization() -> None:
    rng = np.random.default_rng(1414)
    scale = HEAD_DIM**-0.5

    # 1. Config preset & kv_group_size validation
    cfg4 = MFlashSsdConfig.int4_turbo(STORE_PATH, kv_group_size=32)
    assert cfg4.quant_bits == 4 and cfg4.kv_group_size == 32 and cfg4.warm_writes is True
    for bad_gs in (4, 48, 512):
        failed = False
        try:
            MFlashSsdConfig.int4_turbo(STORE_PATH, kv_group_size=bad_gs)
        except ValueError:
            failed = True
        assert failed, f"expected ValueError for invalid kv_group_size={bad_gs}"

    # 2. All 32 offset % 32 residues (2052..2083) on GPU-direct True & False (SDPA diff < 0.12)
    for gpu_direct in (False, True):
        slots = 128
        for target_len in range(2052, 2084):
            if os.path.exists(STORE_PATH):
                os.remove(STORE_PATH)
            engine = open_mlx_zero_copy_engine(
                STORE_PATH,
                block_bytes=BLOCK_BYTES,
                cache_slots=slots,
                max_disk_bytes=128 * 1024 * 1024,
                num_kv_heads=NUM_KV_HEADS,
                head_dim=HEAD_DIM,
                quant_bits=4,
            )
            try:
                ref = QSAKVCache()
                ssd = MFlashSsdQsaCache(
                    engine=engine,
                    layer_idx=0,
                    num_kv_heads=NUM_KV_HEADS,
                    head_dim=HEAD_DIM,
                    quant_bits=4,
                    kv_group_size=64,
                    warm_writes=True,
                    gpu_direct_hit=gpu_direct,
                )
                k_full, v_full = make_kv(rng, target_len)
                rk, rv = ref.update_and_fetch(k_full, v_full)
                ssd.append_kv(k_full, v_full)
                assert ssd.offset == target_len
                if gpu_direct:
                    assert engine.eviction_count() == 0

                n_comp_qsa = target_len // QSA_BLOCK_TOKENS
                picks = np.sort(rng.choice(n_comp_qsa, size=64, replace=False)).astype(np.int32)
                sk, sv = ssd.fetch_sparse_qsa_decode(mx.array(picks.reshape(1, 1, 64), dtype=mx.int32))
                q = mx.array(rng.normal(0.0, 0.5, size=(1, 16, 1, HEAD_DIM)).astype(np.float32)).astype(
                    mx.bfloat16
                )
                out_ssd = mx.fast.scaled_dot_product_attention(q, sk, sv, scale=scale, mask=None)

                n_ssd_pages = ssd._ssd_page_count
                n_ssd_qsa = n_ssd_pages * 8
                expected_toks: list[int] = []
                if gpu_direct:
                    for qb in picks.tolist():
                        expected_toks.extend(range(qb * 4, qb * 4 + 4))
                    rem = target_len % 4
                    if rem > 0:
                        expected_toks.extend(range(target_len - rem, target_len))
                    mask_idx = mx.array(expected_toks, dtype=mx.int32)
                    out_ref = mx.fast.scaled_dot_product_attention(
                        q, rk[:, :, mask_idx, :], rv[:, :, mask_idx, :], scale=scale, mask=None
                    )
                else:
                    valid_ssd = np.unique(picks[picks < n_ssd_qsa])
                    for qb in valid_ssd.tolist():
                        expected_toks.extend(range(qb * 4, qb * 4 + 4))
                    tail_len = target_len % 32
                    tail_start = n_ssd_pages * 32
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
                assert sdpa_diff < 0.12, f"int4 SDPA diff {sdpa_diff} at len={target_len} gd={gpu_direct}"
            finally:
                engine.close()

    # 3. Configurable kv_group_size in (32, 64, 128) + zero_copy=False CPU fallback
    for gs in (32, 64, 128):
        for zero_copy in (True, False):
            if os.path.exists(STORE_PATH):
                os.remove(STORE_PATH)
            engine = (
                open_mlx_zero_copy_engine(
                    STORE_PATH,
                    block_bytes=BLOCK_BYTES,
                    cache_slots=128,
                    max_disk_bytes=128 * 1024 * 1024,
                    quant_bits=4,
                )
                if zero_copy
                else MFlashKvEngine(
                    STORE_PATH,
                    block_bytes=BLOCK_BYTES,
                    cache_slots=128,
                    max_disk_bytes=128 * 1024 * 1024,
                )
            )
            try:
                ref = QSAKVCache()
                ssd = MFlashSsdQsaCache(
                    engine=engine,
                    layer_idx=0,
                    num_kv_heads=NUM_KV_HEADS,
                    head_dim=HEAD_DIM,
                    quant_bits=4,
                    kv_group_size=gs,
                    warm_writes=zero_copy,
                    gpu_direct_hit=zero_copy,
                )
                k_full, v_full = make_kv(rng, 200)  # 6 full pages (192) + 8 tail tokens
                rk, rv = ref.update_and_fetch(k_full, v_full)
                ssd.append_kv(k_full, v_full)
                fk, fv = ssd.fetch_all()
                q = mx.array(rng.normal(0.0, 0.5, size=(1, 16, 1, HEAD_DIM)).astype(np.float32)).astype(
                    mx.bfloat16
                )
                out_all = mx.fast.scaled_dot_product_attention(q, fk, fv, scale=scale, mask=None)
                out_ref = mx.fast.scaled_dot_product_attention(q, rk, rv, scale=scale, mask=None)
                mx.eval(out_all, out_ref)
                diff_all = float(mx.max(mx.abs(out_all.astype(mx.float32) - out_ref.astype(mx.float32))).item())
                assert diff_all < 0.12, f"int4 fetch_all diff={diff_all} gs={gs} zc={zero_copy}"

                picks = np.array([0, 7, 15, 23, 39, 47], dtype=np.int32)
                sk, sv = ssd.fetch_sparse_qsa_decode(mx.array(picks.reshape(1, 1, -1), dtype=mx.int32))
                out_sp = mx.fast.scaled_dot_product_attention(q, sk, sv, scale=scale, mask=None)
                mask_bool = np.zeros((1, 1, 1, 200), dtype=bool)
                for qb in picks.tolist():
                    mask_bool[0, 0, 0, qb * 4 : qb * 4 + 4] = True
                out_sp_ref = mx.fast.scaled_dot_product_attention(
                    q, rk, rv, scale=scale, mask=mx.array(mask_bool)
                )
                mx.eval(out_sp, out_sp_ref)
                diff_sp = float(mx.max(mx.abs(out_sp.astype(mx.float32) - out_sp_ref.astype(mx.float32))).item())
                assert diff_sp < 0.12, f"int4 sparse diff={diff_sp} gs={gs} zc={zero_copy}"
            finally:
                engine.close()

    # 4. Dynamic mlx_b2s eviction + miss_mask + L=4 page-crossing attend_sparse_qsa_verify
    if os.path.exists(STORE_PATH):
        os.remove(STORE_PATH)
    engine = open_mlx_zero_copy_engine(
        STORE_PATH,
        block_bytes=BLOCK_BYTES,
        cache_slots=256,
        max_disk_bytes=128 * 1024 * 1024,
        quant_bits=4,
    )
    try:
        ssd0 = MFlashSsdQsaCache(
            engine=engine,
            layer_idx=0,
            num_kv_heads=NUM_KV_HEADS,
            head_dim=HEAD_DIM,
            quant_bits=4,
            kv_group_size=64,
            warm_writes=True,
            gpu_direct_hit=True,
        )
        ssd1 = MFlashSsdQsaCache(
            engine=engine,
            layer_idx=1,
            num_kv_heads=NUM_KV_HEADS,
            head_dim=HEAD_DIM,
            quant_bits=4,
            kv_group_size=64,
            warm_writes=True,
            gpu_direct_hit=True,
        )
        ref0 = QSAKVCache()
        k0, v0 = make_kv(rng, 31 * 32 + 30)  # 1022 tokens (crosses 32-tok boundary in L=4 verify)
        k1, v1 = make_kv(rng, 240 * 32)
        rk0, rv0 = ref0.update_and_fetch(k0, v0)
        ssd0.append_kv(k0, v0)
        ssd1.append_kv(k1, v1)
        assert engine.eviction_count() > 0

        b2s_np = np.array(engine.mlx_block_to_slot, copy=False)
        ev_qsa = [i * 8 for i, gid in enumerate(ssd0.ssd_pages) if b2s_np[gid] == 0xFFFFFFFF]
        res_qsa = [i * 8 for i, gid in enumerate(ssd0.ssd_pages) if b2s_np[gid] != 0xFFFFFFFF]
        assert ev_qsa and res_qsa
        _pk, _pv, mm = ssd0._fetch_sparse_qsa_dynamic_gpu(
            mx.array([[[ev_qsa[0], res_qsa[0]]]], dtype=mx.int32)
        )
        mx.eval(mm)
        assert mm.tolist() == [1, 0]

        k_new, v_new = make_kv(rng, 4)
        q4 = mx.array(rng.normal(0.0, 0.5, size=(1, 16, 4, HEAD_DIM)).astype(np.float32)).astype(
            mx.bfloat16
        )
        sel_rows = []
        ref_outs = []
        for t in range(4):
            rk_step, rv_step = ref0.update_and_fetch(k_new[:, :, t : t + 1, :], v_new[:, :, t : t + 1, :])
            n_comp = (1022 + t + 1) // 4
            picks = np.sort(rng.choice(n_comp, size=16, replace=False)).astype(np.int32)
            sel_rows.append(picks)
            mask_b = np.zeros((1, 1, 1, ref0.offset), dtype=bool)
            for qb in picks.tolist():
                mask_b[0, 0, 0, qb * 4 : qb * 4 + 4] = True
            rem_t = ref0.offset % 4
            if rem_t > 0:
                mask_b[0, 0, 0, ref0.offset - rem_t :] = True
            ref_outs.append(
                mx.fast.scaled_dot_product_attention(
                    q4[:, :, t : t + 1, :], rk_step, rv_step, scale=scale, mask=mx.array(mask_b)
                )
            )
        out_ref4 = mx.concatenate(ref_outs, axis=2)
        sel_mx4 = mx.array(np.stack(sel_rows, axis=0)[None, ...], dtype=mx.int32)

        past_off = ssd0.offset
        prev_tk, prev_tv = ssd0.tail_k, ssd0.tail_v
        ssd0.append_kv(k_new, v_new)
        out_bat4 = ssd0.attend_sparse_qsa_verify(
            q4, sel_mx4, past_off, prev_tk, prev_tv, k_new, v_new, scale
        )
        mx.eval(out_ref4, out_bat4)
        diff4 = float(mx.max(mx.abs(out_ref4.astype(mx.float32) - out_bat4.astype(mx.float32))).item())
        assert diff4 < 0.12, f"int4 L=4 verify SDPA diff={diff4}"
        assert ssd0.trim(35) == 35
    finally:
        engine.close()

    # 5. Trim across 32-token pages + checkpoint / export_metadata / restore_metadata roundtrip
    if os.path.exists(STORE_PATH):
        os.remove(STORE_PATH)
    engine = open_mlx_zero_copy_engine(
        STORE_PATH, block_bytes=BLOCK_BYTES, cache_slots=64, max_disk_bytes=128 * 1024 * 1024, quant_bits=4
    )
    try:
        ssd = MFlashSsdQsaCache(
            engine=engine,
            layer_idx=0,
            num_kv_heads=NUM_KV_HEADS,
            head_dim=HEAD_DIM,
            quant_bits=4,
            kv_group_size=32,
        )
        k, v = make_kv(rng, 140)
        ssd.append_kv(k, v)
        ssd.trim(45)
        assert ssd.offset == 95
        ok, ov = ssd.fetch_all()
        mx.eval(ok, ov)
        ok_np = np.array(ok.view(mx.uint16), copy=True)
        meta = ssd.export_metadata()
        engine.checkpoint(full_fsync=True)
    finally:
        engine.close()

    engine2 = open_mlx_zero_copy_engine(
        STORE_PATH, block_bytes=BLOCK_BYTES, cache_slots=64, max_disk_bytes=128 * 1024 * 1024, quant_bits=4
    )
    try:
        bad_ssd = MFlashSsdQsaCache(
            engine=engine2,
            layer_idx=0,
            num_kv_heads=NUM_KV_HEADS,
            head_dim=HEAD_DIM,
            quant_bits=4,
            kv_group_size=64,
        )
        bad_failed = False
        try:
            bad_ssd.restore_metadata(meta)
        except ValueError:
            bad_failed = True
        assert bad_failed, "expected ValueError on kv_group_size metadata mismatch"

        ssd2 = MFlashSsdQsaCache(
            engine=engine2,
            layer_idx=0,
            num_kv_heads=NUM_KV_HEADS,
            head_dim=HEAD_DIM,
            quant_bits=4,
            kv_group_size=32,
        )
        ssd2.restore_metadata(meta)
        rk, rv = ssd2.fetch_all()
        mx.eval(rk, rv)
        assert np.array_equal(ok_np, np.array(rk.view(mx.uint16), copy=False))
    finally:
        engine2.close()
    print("[PASS] test_int4_ssd_quantization (all 32 residues, kv_group_size 32/64/128, dynamic b2s, L=4 verify, trim+persist)")


def test_compact_and_quantized_indexer() -> None:
    from types import SimpleNamespace
    from mlx_vlm.models.qwen4_exp.language import Qwen4ExpQSAIndexer
    from mlx_qwen4_ssd import install_qwen4_ssd_hook

    install_qwen4_ssd_hook()

    # Validate index_quant_bits config validation
    bad_failed = False
    try:
        MFlashSsdConfig(STORE_PATH, index_quant_bits=4)
    except ValueError:
        bad_failed = True
    assert bad_failed, "expected ValueError for invalid index_quant_bits=4"

    class _SimpleRotary:
        def __init__(self, dim: int):
            self.dim = dim
            half = dim // 2
            inv_freq = 1.0 / (10000.0 ** (mx.arange(0, half, dtype=mx.float32) / half))
            self.inv_freq = inv_freq

        def apply_rotary(self, q: mx.array, k: mx.array, pos: mx.array, unsqueeze_dim: int = 1):
            # Per-position rotary identical in shift-invariance to Qwen4 MRoPE
            p = pos.astype(mx.float32)
            angles = p[..., None] * self.inv_freq[None, None, :]  # (B, L, half)
            cos = mx.cos(angles)[:, None, :, :]
            sin = mx.sin(angles)[:, None, :, :]
            half = self.dim // 2

            def _rot(x: mx.array) -> mx.array:
                x_f = x.astype(mx.float32)
                x1, x2 = x_f[..., :half], x_f[..., half:]
                return mx.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1).astype(x.dtype)

            return _rot(q), _rot(k)

    cfg_idx = SimpleNamespace(
        hidden_size=256,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_budget=512,
        indexer_compress_ratio=4,
        rms_norm_eps=1e-6,
    )
    rotary = _SimpleRotary(128)
    indexer = Qwen4ExpQSAIndexer(cfg_idx, rotary)
    indexer.set_dtype(mx.bfloat16)
    mx.eval(indexer.parameters())

    rng = np.random.default_rng(777)
    if os.path.exists(STORE_PATH):
        os.remove(STORE_PATH)

    engine = open_mlx_zero_copy_engine(
        STORE_PATH, block_bytes=BLOCK_BYTES, cache_slots=256, max_disk_bytes=128 * 1024 * 1024, quant_bits=4
    )
    try:
        ref = QSAKVCache()
        c16 = MFlashSsdQsaCache(
            engine=engine,
            layer_idx=0,
            num_kv_heads=NUM_KV_HEADS,
            head_dim=HEAD_DIM,
            quant_bits=4,
            compact_indexer=True,
            index_quant_bits=16,
        )
        c8 = MFlashSsdQsaCache(
            engine=engine,
            layer_idx=1,
            num_kv_heads=NUM_KV_HEADS,
            head_dim=HEAD_DIM,
            quant_bits=4,
            compact_indexer=True,
            index_quant_bits=8,
        )
        c_full = MFlashSsdQsaCache(
            engine=engine,
            layer_idx=2,
            num_kv_heads=NUM_KV_HEADS,
            head_dim=HEAD_DIM,
            quant_bits=4,
            compact_indexer=False,
        )

        # Prefill 2,048 tokens across 4 chunks of 512 (triggers 256-block flush at 1,024 & 2,048 tokens)
        for ch in range(4):
            h = mx.array(rng.normal(0.0, 1.0, size=(1, 512, 256)).astype(np.float32)).astype(mx.bfloat16)
            dummy_kv = mx.zeros((1, NUM_KV_HEADS, 512, HEAD_DIM), dtype=mx.bfloat16)
            s_ref = indexer.select(h, ref, None)
            ref.update_and_fetch(dummy_kv, dummy_kv)
            s_16 = indexer.select(h, c16, None)
            c16.offset += 512
            s_8 = indexer.select(h, c8, None)
            c8.offset += 512
            indexer.select(h, c_full, None)
            c_full.offset += 512

        # Note: indexer-only RAM (offset updated without KV tail) shows > 5x reduction for compact 8-bit
        assert c8.nbytes * 5 < c_full.nbytes, (
            f"expected >=5x indexer RAM savings, got compact8={c8.nbytes} vs full={c_full.nbytes}"
        )
        assert c16._index_raw_tail is not None and int(c16._index_raw_tail.shape[1]) <= 64
        assert c8._idx_comm_count == 512 and c8._idx_blk_stage is None

        # Decode 12 steps and assert bit-exact parity for index_quant_bits=16 and >98% recall overlap for 8-bit
        overlap_sum = 0.0
        for _ in range(12):
            hd = mx.array(rng.normal(0.0, 1.0, size=(1, 1, 256)).astype(np.float32)).astype(mx.bfloat16)
            dk = mx.zeros((1, NUM_KV_HEADS, 1, HEAD_DIM), dtype=mx.bfloat16)
            s_ref = indexer.select(hd, ref, None)
            ref.update_and_fetch(dk, dk)
            s_16 = indexer.select(hd, c16, None)
            c16.offset += 1
            s_8 = indexer.select(hd, c8, None)
            c8.offset += 1
            mx.eval(s_ref.selected_blocks, s_16.selected_blocks, s_8.selected_blocks)
            a_ref = set(np.asarray(s_ref.selected_blocks[0, 0]).tolist())
            a_16 = set(np.asarray(s_16.selected_blocks[0, 0]).tolist())
            a_8 = set(np.asarray(s_8.selected_blocks[0, 0]).tolist())
            assert np.array_equal(
                np.sort(np.asarray(s_ref.selected_blocks[0, 0])),
                np.sort(np.asarray(s_16.selected_blocks[0, 0])),
            ), "compact index_quant_bits=16 must match QSAKVCache selected_blocks bit-for-bit"
            overlap_sum += len(a_ref & a_8) / float(len(a_ref))
        mean_overlap = overlap_sum / 12.0
        assert mean_overlap >= 0.98, f"expected >=98% top-k overlap for index_quant_bits=8, got {mean_overlap:.3f}"

        # Rollback trim(7) + continue decode -> still bit-exact for c16 and valid for c8
        ref.trim(7)
        c16.trim(7)
        c8.trim(7)
        for _ in range(5):
            hd = mx.array(rng.normal(0.0, 1.0, size=(1, 1, 256)).astype(np.float32)).astype(mx.bfloat16)
            dk = mx.zeros((1, NUM_KV_HEADS, 1, HEAD_DIM), dtype=mx.bfloat16)
            s_ref = indexer.select(hd, ref, None)
            ref.update_and_fetch(dk, dk)
            s_16 = indexer.select(hd, c16, None)
            c16.offset += 1
            s_8 = indexer.select(hd, c8, None)
            c8.offset += 1
            mx.eval(s_ref.selected_blocks, s_16.selected_blocks, s_8.selected_blocks)
            assert np.array_equal(
                np.sort(np.asarray(s_ref.selected_blocks[0, 0])),
                np.sort(np.asarray(s_16.selected_blocks[0, 0])),
            ), "post-trim compact index_quant_bits=16 drifted from QSAKVCache"

        # Verify fused Metal bf16 indexer kernel score parity vs float32 reference (< 1e-4)
        q_probe = mx.array(rng.normal(0.0, 0.5, size=(1, 4, 3, 128)).astype(np.float32), dtype=mx.bfloat16)
        n_b = c16._idx_total_blk_count()
        sc_fused = c16.score_compact_index_blocks_fused(q_probe, n_b, 128)
        sc_ref = mx.sum(mx.maximum(c16.score_compact_index_blocks(q_probe, n_b), 0), axis=1) / (128**0.5)
        mx.eval(sc_fused, sc_ref)
        f_diff = float(mx.max(mx.abs(sc_fused - sc_ref)).item())
        assert f_diff < 1e-4, f"fused bf16 indexer score kernel diff={f_diff} >= 1e-4"

        # Persistence roundtrip for compact 8-bit indexer
        meta8 = c8.export_metadata()
        c8_restored = MFlashSsdQsaCache(
            engine=engine,
            layer_idx=1,
            num_kv_heads=NUM_KV_HEADS,
            head_dim=HEAD_DIM,
            quant_bits=4,
            compact_indexer=True,
            index_quant_bits=8,
        )
        c8_restored.restore_metadata(meta8)
        hd_fin = mx.array(rng.normal(0.0, 1.0, size=(1, 1, 256)).astype(np.float32)).astype(mx.bfloat16)
        s_orig = indexer.select(hd_fin, c8, None)
        s_rest = indexer.select(hd_fin, c8_restored, None)
        mx.eval(s_orig.selected_blocks, s_rest.selected_blocks)
        assert np.array_equal(
            np.asarray(s_orig.selected_blocks),
            np.asarray(s_rest.selected_blocks),
        ), "compact 8-bit indexer metadata roundtrip mismatch"
    finally:
        engine.close()
    print(f"[PASS] test_compact_and_quantized_indexer (bf16 bit-exact, 8-bit overlap={mean_overlap:.3f}, trim+persist)")


def test_speculative_cache_transaction() -> None:
    from mlx_vlm.speculative.cache_state import start_speculative_cache

    rng = np.random.default_rng(2026)
    scale = HEAD_DIM**-0.5

    # Part A: Deferred SSD flush across page boundaries + commit + abort across quant_bits=(16, 8, 4)
    for qb, gs in ((16, 64), (8, 32), (4, 64)):
        if os.path.exists(STORE_PATH):
            os.remove(STORE_PATH)
        eng = open_mlx_zero_copy_engine(
            STORE_PATH,
            block_bytes=BLOCK_BYTES,
            cache_slots=256,
            max_disk_bytes=128 * 1024 * 1024,
            num_kv_heads=NUM_KV_HEADS,
            head_dim=HEAD_DIM,
            quant_bits=qb,
        )
        try:
            cache = MFlashSsdQsaCache(
                engine=eng,
                layer_idx=0,
                num_kv_heads=NUM_KV_HEADS,
                head_dim=HEAD_DIM,
                quant_bits=qb,
                kv_group_size=gs,
                warm_writes=True,
                gpu_direct_hit=True,
                compact_indexer=True,
                index_quant_bits=16,
            )
            ref = QSAKVCache()
            tpp = cache.tokens_per_page
            # Leave (tpp - 2) tokens in tail so appending L=6 crosses a page boundary
            n_init = 6 * tpp + (tpp - 2)
            k0, v0 = make_kv(rng, n_init)
            cache.append_kv(k0, v0)
            ref.update_and_fetch(k0, v0)

            pre_pages = len(cache.ssd_pages)
            pre_offset = cache.offset
            pre_blocks = rng.integers(
                0, 64, size=(1, 1, pre_offset // QSA_BLOCK_TOKENS, 4), dtype=np.int32
            )
            cache.append_compact_index_blocks(
                mx.array(pre_blocks, dtype=mx.bfloat16), ratio=QSA_BLOCK_TOKENS
            )

            L = 6
            K = 8
            k_spec, v_spec = make_kv(rng, L)
            q = mx.array(rng.normal(0.0, 0.5, size=(1, 16, L, HEAD_DIM)).astype(np.float32)).astype(
                mx.bfloat16
            )
            picks_rows = []
            for t in range(L):
                avail = (pre_offset + t + 1) // QSA_BLOCK_TOKENS
                assert avail >= K
                row = np.sort(rng.choice(avail, size=K, replace=False)).astype(np.int32)
                picks_rows.append(row)
            sel_mx = mx.array(np.stack(picks_rows, axis=0)[None, ...], dtype=mx.int32)

            # Sequential single-token reference on dense QSAKVCache + masked SDPA
            txn = start_speculative_cache([cache], L)
            assert cache.is_speculating is True
            prev_tk, prev_tv = cache.tail_k, cache.tail_v
            cache.append_kv(k_spec, v_spec)
            new_idx_cnt = (cache.offset // QSA_BLOCK_TOKENS) - (pre_offset // QSA_BLOCK_TOKENS)
            if new_idx_cnt > 0:
                cache.append_compact_index_blocks(
                    mx.array(
                        rng.integers(0, 64, size=(1, 1, new_idx_cnt, 4), dtype=np.int32),
                        dtype=mx.bfloat16,
                    ),
                    ratio=QSA_BLOCK_TOKENS,
                )
            assert len(cache.ssd_pages) == pre_pages, "expected deferred SSD flush during speculation"
            assert cache.offset == pre_offset + L

            out_ssd = cache.attend_sparse_qsa_verify(
                q, sel_mx, pre_offset, prev_tk, prev_tv, k_spec, v_spec, scale
            )
            rk_all, rv_all = ref.update_and_fetch(k_spec, v_spec)
            ref_outs = []
            for t in range(L):
                tot_t = pre_offset + t + 1
                sel_idx: list[int] = []
                for b_id in picks_rows[t].tolist():
                    sel_idx.extend(range(b_id * QSA_BLOCK_TOKENS, (b_id + 1) * QSA_BLOCK_TOKENS))
                rem_t = tot_t % QSA_BLOCK_TOKENS
                if rem_t > 0:
                    sel_idx.extend(range(tot_t - rem_t, tot_t))
                idx_mx = mx.array(sel_idx, dtype=mx.int32)
                ref_outs.append(
                    mx.fast.scaled_dot_product_attention(
                        q[:, :, t : t + 1, :],
                        rk_all[:, :, idx_mx, :],
                        rv_all[:, :, idx_mx, :],
                        scale=scale,
                        mask=None,
                    )
                )
            out_ref = mx.concatenate(ref_outs, axis=2)
            mx.eval(out_ssd, out_ref)
            if qb == 16:
                assert np.array_equal(
                    np.array(out_ssd.view(mx.uint16), copy=False),
                    np.array(out_ref.view(mx.uint16), copy=False),
                ), "bf16 speculative verify mismatch vs bit-exact reference"
            else:
                diff = float(mx.max(mx.abs(out_ssd.astype(mx.float32) - out_ref.astype(mx.float32))).item())
                if qb == 8:
                    assert diff < 0.02, f"u8_g32 speculative verify diff={diff}"
                else:
                    assert diff < 0.15, f"u4_g64 speculative verify diff={diff}"

            # Commit keep=2 (crosses the page boundary (tpp-2)+2 = tpp!)
            txn.commit([2])
            assert cache.is_speculating is False
            assert cache.offset == pre_offset + 2
            assert len(cache.ssd_pages) == pre_pages + 1, "expected page flush on commit"
            if qb == 16:
                fk, fv = cache.fetch_all()
                assert_kv_equal(rk_all[:, :, : cache.offset, :], rv_all[:, :, : cache.offset, :], fk, fv, "commit bf16")

            # Abort test: start transaction, append 6 tokens, abort cleanly
            pages_before_abort = len(cache.ssd_pages)
            off_before_abort = cache.offset
            idx_before_abort = cache._idx_total_blk_count()
            txn2 = start_speculative_cache([cache], L)
            k_ab, v_ab = make_kv(rng, L)
            cache.append_kv(k_ab, v_ab)
            cache.append_compact_index_blocks(
                mx.array(rng.integers(0, 64, size=(1, 1, 2, 4), dtype=np.int32), dtype=mx.bfloat16),
                ratio=QSA_BLOCK_TOKENS,
            )
            assert len(cache.ssd_pages) == pages_before_abort
            txn2.abort()
            assert cache.is_speculating is False
            assert cache.offset == off_before_abort
            assert len(cache.ssd_pages) == pages_before_abort
            assert cache._idx_total_blk_count() == idx_before_abort
        finally:
            eng.close()

    # Part B: Dynamic zero-copy mlx_block_to_slot inside attend_sparse_qsa_verify under spill
    if os.path.exists(STORE_PATH):
        os.remove(STORE_PATH)
    eng = open_mlx_zero_copy_engine(
        STORE_PATH,
        block_bytes=BLOCK_BYTES,
        cache_slots=256,
        max_disk_bytes=128 * 1024 * 1024,
        num_kv_heads=NUM_KV_HEADS,
        head_dim=HEAD_DIM,
        quant_bits=16,
    )
    try:
        ssd0 = MFlashSsdQsaCache(
            engine=eng,
            layer_idx=0,
            num_kv_heads=NUM_KV_HEADS,
            head_dim=HEAD_DIM,
            quant_bits=16,
            warm_writes=True,
            gpu_direct_hit=True,
            async_prefetch=True,
        )
        ssd1 = MFlashSsdQsaCache(
            engine=eng,
            layer_idx=1,
            num_kv_heads=NUM_KV_HEADS,
            head_dim=HEAD_DIM,
            quant_bits=16,
            warm_writes=True,
            gpu_direct_hit=True,
            async_prefetch=True,
        )
        ssd0._next_qsa_cache = ssd1
        ssd1._next_qsa_cache = ssd0
        ref0 = QSAKVCache()

        n_toks = 180 * ssd0.tokens_per_page + 6
        k0, v0 = make_kv(rng, n_toks)
        k1, v1 = make_kv(rng, n_toks)
        ref0.update_and_fetch(k0, v0)
        ssd0.append_kv(k0, v0)
        ssd1.append_kv(k1, v1)
        assert eng.eviction_count() > 0

        L, K = 6, 12  # L*K = 72 <= 256//2
        k_sp, v_sp = make_kv(rng, L)
        q = mx.array(rng.normal(0.0, 0.5, size=(1, 16, L, HEAD_DIM)).astype(np.float32)).astype(
            mx.bfloat16
        )
        b2s_np = np.array(eng.mlx_block_to_slot, copy=False)
        evicted_qsa = [
            i * ssd0.qsa_per_page for i, gid in enumerate(ssd0.ssd_pages) if b2s_np[gid] == 0xFFFFFFFF
        ]
        resident_qsa = [
            i * ssd0.qsa_per_page for i, gid in enumerate(ssd0.ssd_pages) if b2s_np[gid] != 0xFFFFFFFF
        ]
        base_picks = np.array(evicted_qsa[:6] + resident_qsa[:6], dtype=np.int32)
        picks_mx = mx.array(np.broadcast_to(base_picks[None, None, :], (1, L, K)), dtype=mx.int32)

        txn = start_speculative_cache([ssd0], L)
        prev_tk, prev_tv = ssd0.tail_k, ssd0.tail_v
        past_off = ssd0.offset
        ssd0.append_kv(k_sp, v_sp)
        out_dyn = ssd0.attend_sparse_qsa_verify(
            q, picks_mx, past_off, prev_tk, prev_tv, k_sp, v_sp, scale
        )
        assert ssd0.dynamic_gpu_gather_calls == 1
        assert ssd0.gpu_direct_decode_calls == 0

        rk, rv = ref0.update_and_fetch(k_sp, v_sp)
        ref_outs = []
        for t in range(L):
            tot_t = past_off + t + 1
            sel_idx = []
            for b_id in base_picks.tolist():
                sel_idx.extend(range(b_id * QSA_BLOCK_TOKENS, (b_id + 1) * QSA_BLOCK_TOKENS))
            rem_t = tot_t % QSA_BLOCK_TOKENS
            if rem_t > 0:
                sel_idx.extend(range(tot_t - rem_t, tot_t))
            idx_mx = mx.array(sel_idx, dtype=mx.int32)
            ref_outs.append(
                mx.fast.scaled_dot_product_attention(
                    q[:, :, t : t + 1, :],
                    rk[:, :, idx_mx, :],
                    rv[:, :, idx_mx, :],
                    scale=scale,
                    mask=None,
                )
            )
        out_ref = mx.concatenate(ref_outs, axis=2)
        mx.eval(out_dyn, out_ref)
        assert np.array_equal(
            np.array(out_dyn.view(mx.uint16), copy=False),
            np.array(out_ref.view(mx.uint16), copy=False),
        ), "dynamic spill verify mismatch vs bf16 reference"
        txn.commit([3])
        assert ssd0.offset == past_off + 3
        fk, fv = ssd0.fetch_all()
        assert_kv_equal(rk[:, :, : ssd0.offset, :], rv[:, :, : ssd0.offset, :], fk, fv, "spill commit bf16")
    finally:
        eng.close()
    print("[PASS] test_speculative_cache_transaction (defer-flush, commit/abort, dynamic spill verify)")


def test_prompt_lookup_drafter() -> None:
    d = PromptLookupDrafter(min_ngram=3, max_ngram=6, max_draft=6, cooldown_on_reject=2)
    d.feed([1, 2, 3, 4, 5, 6, 7, 10, 11, 1, 2, 3, 4])
    draft, matched_n = d.propose()
    assert matched_n == 4, f"expected n=4 match, got {matched_n}"
    assert draft == [5, 6, 7, 10, 11, 1], f"unexpected draft={draft}"

    # Verify self-match exclusion when sequence has only appeared once
    d_once = PromptLookupDrafter(min_ngram=3, max_ngram=5, max_draft=5)
    d_once.feed([100, 101, 102, 103, 104])
    assert d_once.propose() == ([], 0)

    # n=3 match picks most recent prior occurrence and caps at 4 tokens
    d.feed([99, 1, 2, 3])
    draft3, n3 = d.propose()
    assert n3 == 3 and draft3 == [4, 99, 1, 2], f"got n3={n3}, draft3={draft3}"

    # Cooldown skips n=3 matches but still permits n>=4 matches, then clears
    d.record_outcome(0, 4)
    assert d.propose() == ([], 0), "cooldown should suppress n=3 match"
    d.feed([4])  # now suffix is [1, 2, 3, 4] (n=4), most recent prior ended at pos=13
    draft4_cd, n4_cd = d.propose()
    assert n4_cd == 4 and draft4_cd == [99, 1, 2, 3, 4], f"got n4={n4_cd}, draft4={draft4_cd}"
    d.record_outcome(3, 6)
    assert d._cooldown == 0
    print("[PASS] test_prompt_lookup_drafter (longest ngram, self-exclude, MoE caps, cooldown)")


class _MockBudgetTokenizer:
    _VOCAB = {
        "<think>": [1],
        "</think>": [2],
        "\n": [3],
        "STOP": [30, 31],
    }

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text in self._VOCAB:
            return list(self._VOCAB[text])
        return [50 + (ord(c) % 10) for c in text]


class _MockBudgetCache:
    def __init__(self) -> None:
        self.tokens: list[int] = []

    @property
    def offset(self) -> int:
        return len(self.tokens)


class _MockBudgetTxn:
    def __init__(self, cache: _MockBudgetCache, staged: list[int]) -> None:
        self.cache = cache
        self.staged = staged

    def commit(self, counts: list[int]) -> None:
        self.cache.tokens.extend(self.staged[: int(counts[0])])

    def abort(self) -> None:
        pass


class _MockRamblingLM:
    vocab_size = 128

    def _predict_after(self, prefix: list[int]) -> int:
        # Ramble in cyclic [10, 11, 12, 13] inside <think>, then finish [20, 21, 99] after </think>=2.
        if 2 in prefix:
            after = prefix[prefix.index(2) + 1 :]
            if len(after) == 0:
                return 20
            if len(after) == 1:
                return 21
            return 99
        last = prefix[-1]
        if 10 <= last <= 13:
            return 10 if last == 13 else last + 1
        return 10

    def _logits_row(self, tok_id: int) -> list[float]:
        row = [-20.0] * self.vocab_size
        row[tok_id] = 20.0
        return row

    def __call__(self, inputs: mx.array, cache: list[_MockBudgetCache]) -> Any:
        seq = [int(x) for x in inputs.reshape(-1).tolist()]
        c = cache[0]
        rows = []
        hist = list(c.tokens)
        for t in seq:
            hist.append(t)
            rows.append(self._logits_row(self._predict_after(hist)))
        c.tokens.extend(seq)
        logits = mx.array([rows], dtype=mx.float32)

        class _Out:
            def __init__(self, lg: mx.array) -> None:
                self.logits = lg

        return _Out(logits)

    def speculative_verify_hidden(
        self, verify_mx: mx.array, caches: list[_MockBudgetCache]
    ) -> tuple[mx.array, None, _MockBudgetTxn]:
        seq = [int(x) for x in verify_mx.reshape(-1).tolist()]
        c = caches[0]
        preds = []
        hist = list(c.tokens)
        for t in seq:
            hist.append(t)
            preds.append(self._predict_after(hist))
        hidden = mx.array([preds], dtype=mx.int32)
        return hidden, None, _MockBudgetTxn(c, seq)

    def speculative_argmax_from_hidden(self, hidden: mx.array) -> mx.array:
        return hidden


def test_thinking_budget_single_and_speculative() -> None:
    tok = _MockBudgetTokenizer()
    lm = _MockRamblingLM()
    prompt_ids = [10, 11, 12, 13, 10, 11, 12, 13]

    for mode in ("single", "prompt_lookup"):
        caches = [_MockBudgetCache()]
        criteria = make_thinking_budget_criteria(
            tok,
            thinking_budget=5,
            closing_message="STOP",
            prompt_preopens_thinking=True,
        )
        gen_ids, stats = generate_qwen4_speculative_ssd(
            lm,
            caches,
            prompt_ids,
            max_new_tokens=32,
            mode=mode,
            max_draft_tokens=6,
            min_ngram=3,
            eos_ids={99},
            thinking_budget_criteria=criteria,
        )
        assert stats["thinking_budget_triggered"] is True, f"{mode}: budget should trigger"
        assert gen_ids == [10, 11, 12, 13, 10, 11, 30, 31, 2, 20, 21, 99], (
            f"{mode}: unexpected gen_ids={gen_ids}"
        )
        assert caches[0].offset == len(prompt_ids) + len(gen_ids) - 1, (
            f"{mode}: cache offset mismatch {caches[0].offset} != {len(prompt_ids) + len(gen_ids) - 1}"
        )
        if mode == "prompt_lookup":
            assert stats["spec_rounds"] >= 1, f"expected spec_rounds >= 1, got {stats}"
    print("[PASS] test_thinking_budget_single_and_speculative (single + prompt_lookup cache parity)")


def test_sampling_top_k_top_p_presence() -> None:
    logits = mx.array([10.0, 9.0, 2.0, -5.0], dtype=mx.float32)
    # Presence penalty pushes token 0 below token 1 even in greedy mode
    picked_greedy = _sample_token_from_logits(
        logits, temperature=0.0, presence_penalty=5.0, seen_tokens={0}
    )
    assert picked_greedy == 1, f"expected token 1 after presence penalty, got {picked_greedy}"

    mx.random.seed(42)
    for _ in range(12):
        picked = _sample_token_from_logits(
            logits, temperature=0.6, top_p=0.95, top_k=2, presence_penalty=0.0
        )
        assert picked in (0, 1), f"top_k=2 sampled out-of-range token {picked}"

    # Verify generate_qwen4_speculative_ssd sampling path + cache consistency
    tok = _MockBudgetTokenizer()
    lm = _MockRamblingLM()
    prompt_ids = [10, 11, 12, 13, 2]
    caches = [_MockBudgetCache()]
    criteria = make_thinking_budget_criteria(
        tok, thinking_budget=5, closing_message="STOP", prompt_preopens_thinking=False
    )
    gen_ids, stats = generate_qwen4_speculative_ssd(
        lm,
        caches,
        prompt_ids,
        max_new_tokens=16,
        mode="prompt_lookup",
        eos_ids={99},
        temperature=0.6,
        top_p=0.95,
        top_k=20,
        presence_penalty=1.0,
        thinking_budget_criteria=criteria,
    )
    assert gen_ids == [20, 21, 99], f"unexpected sampled gen_ids={gen_ids}"
    assert stats["thinking_budget_triggered"] is False
    assert caches[0].offset == len(prompt_ids) + len(gen_ids) - 1
    print("[PASS] test_sampling_top_k_top_p_presence")


class _MockVisionLM(_MockRamblingLM):
    def __init__(self) -> None:
        self._position_ids = None
        self._rope_deltas = None
        self.prefill_calls: list[tuple[Any, Any, Any]] = []

    def __call__(
        self,
        inputs: mx.array,
        cache: list[_MockBudgetCache],
        inputs_embeds: Any = None,
        position_ids: Any = None,
        rope_deltas: Any = None,
    ) -> Any:
        if inputs_embeds is not None:
            self.prefill_calls.append(
                (tuple(inputs_embeds.shape), tuple(position_ids.shape), rope_deltas.tolist())
            )
            assert inputs_embeds.shape[:2] == inputs.shape[:2]
            assert position_ids.shape == (3, 1, inputs.shape[1])
        return super().__call__(inputs, cache=cache)


def test_multimodal_vision_prefill_and_mrope() -> None:
    from types import SimpleNamespace

    lm = _MockVisionLM()
    prompt_ids = [10, 248056, 248056, 248056, 11, 12]
    fake_embeds = mx.ones((1, len(prompt_ids), 8), dtype=mx.float32)
    fake_pos = mx.broadcast_to(
        mx.arange(len(prompt_ids), dtype=mx.int32)[None, None, :],
        (3, 1, len(prompt_ids)),
    )
    fake_deltas = mx.array([[-4]], dtype=mx.int32)

    class _MockVLM:
        def get_input_embeddings(self, input_ids: mx.array, pixel_values: mx.array, **kwargs: Any):
            assert input_ids.shape == (1, len(prompt_ids))
            assert "image_grid_thw" in kwargs
            return SimpleNamespace(
                inputs_embeds=fake_embeds,
                position_ids=fake_pos,
                rope_deltas=fake_deltas,
            )

    caches = [_MockBudgetCache()]
    # Override prediction on turn 1 so it stops right after 2 tokens (after image prefill)
    caches[0].tokens = []
    prompt_ids_end_think = [10, 248056, 248056, 248056, 11, 2]
    gen1, st1 = generate_qwen4_speculative_ssd(
        lm,
        caches,
        prompt_ids_end_think,
        max_new_tokens=8,
        mode="prompt_lookup",
        chunk_size=4,
        eos_ids={99},
        vlm_model=_MockVLM(),
        pixel_values=mx.zeros((4, 8), dtype=mx.float32),
        image_grid_thw=mx.array([[1, 2, 2]], dtype=mx.int32),
    )
    assert len(lm.prefill_calls) == 2
    assert lm.prefill_calls[0][0] == (1, 4, 8) and lm.prefill_calls[0][1] == (3, 1, 4)
    assert lm.prefill_calls[1][0] == (1, 2, 8) and lm.prefill_calls[1][1] == (3, 1, 2)
    assert lm._position_ids is fake_pos
    assert lm._rope_deltas is fake_deltas
    assert st1["vision_s"] >= 0.0
    assert caches[0].offset == len(prompt_ids_end_think) + len(gen1) - 1

    # Turn 2 follow-up text turn (past_offset > 0, pixel_values=None): must keep mRoPE deltas!
    # Step the uncached EOS token first in simulated server prefix continuation, or use a fresh text delta:
    delta_ids = [12, 13]
    gen2, st2 = generate_qwen4_speculative_ssd(
        lm,
        caches,
        delta_ids,
        max_new_tokens=4,
        mode="single",
        eos_ids={99},
    )
    assert lm._position_ids is fake_pos, "follow-up turn must retain _position_ids"
    assert lm._rope_deltas is fake_deltas, "follow-up turn must retain _rope_deltas"
    assert st2["vision_s"] == 0.0
    assert caches[0].offset == (len(prompt_ids_end_think) + len(gen1) - 1) + len(delta_ids) + len(gen2) - 1

    # Fresh text-only session (past_offset == 0, pixel_values=None): must clear mRoPE state!
    fresh_caches = [_MockBudgetCache()]
    gen3, _ = generate_qwen4_speculative_ssd(
        lm,
        fresh_caches,
        [10, 11, 2],
        max_new_tokens=4,
        mode="single",
        eos_ids={99},
    )
    assert lm._position_ids is None and lm._rope_deltas is None
    assert fresh_caches[0].offset == 3 + len(gen3) - 1
    print("[PASS] test_multimodal_vision_prefill_and_mrope")


def test_vision_cache_and_pre_think_snapshot() -> None:
    from types import SimpleNamespace

    # 1. VisionFeatureCache LRU eviction + generate_qwen4_speculative_ssd reuse
    vc = VisionFeatureCache(max_entries=2)
    vc.put("k1", mx.ones((2, 4)))
    vc.put("k2", mx.ones((2, 4)) * 2)
    assert vc.get("k1") is not None  # k1 becomes MRU; k2 becomes LRU
    vc.put("k3", mx.ones((2, 4)) * 3)
    assert vc.get("k2") is None, "LRU entry k2 should be evicted"
    assert vc.get("k1") is not None and vc.get("k3") is not None

    prompt_ids = [10, 248056, 248056, 11, 1]
    fake_embeds = mx.ones((1, len(prompt_ids), 8), dtype=mx.float32)
    fake_pos = mx.broadcast_to(mx.arange(len(prompt_ids), dtype=mx.int32)[None, None, :], (3, 1, len(prompt_ids)))
    fake_deltas = mx.array([[-2]], dtype=mx.int32)

    class _CachingVLM:
        def __init__(self) -> None:
            self.vision_calls = 0

        def get_input_embeddings(self, input_ids: mx.array, pixel_values: mx.array, **kwargs: Any):
            vcache = kwargs.get("vision_cache")
            ikey = kwargs.get("_image_key")
            cached = vcache.get(ikey) if (vcache is not None and ikey is not None) else None
            if cached is None:
                self.vision_calls += 1
                cached = fake_embeds
                if vcache is not None and ikey is not None:
                    vcache.put(ikey, cached)
            return SimpleNamespace(
                inputs_embeds=cached,
                position_ids=fake_pos,
                rope_deltas=fake_deltas,
            )

    lm = _MockVisionLM()
    vlm = _CachingVLM()
    req_vc = VisionFeatureCache(max_entries=2)
    snap_out: dict[str, Any] = {}
    c1 = [_MockBudgetCache()]
    gen1, _ = generate_qwen4_speculative_ssd(
        lm,
        c1,
        prompt_ids,
        max_new_tokens=4,
        mode="single",
        eos_ids={99},
        vlm_model=vlm,
        pixel_values=mx.zeros((2, 4), dtype=mx.float32),
        vision_cache=req_vc,
        image_key="img_A",
        snapshot_at_prefill_index=len(prompt_ids) - 1,
        snapshot_out=snap_out,
    )
    assert vlm.vision_calls == 1
    assert snap_out and snap_out["qsa"] == {}, "captured snapshot before last prompt token"

    c2 = [_MockBudgetCache()]
    generate_qwen4_speculative_ssd(
        lm,
        c2,
        prompt_ids,
        max_new_tokens=4,
        mode="single",
        eos_ids={99},
        vlm_model=vlm,
        pixel_values=mx.zeros((2, 4), dtype=mx.float32),
        vision_cache=req_vc,
        image_key="img_A",
    )
    assert vlm.vision_calls == 1, f"expected cached vision hit, got {vlm.vision_calls}"

    # 2. Real MFlashSsdQsaCache (compact_indexer=True) + ArraysCache snapshot/restore across page boundaries
    rng = np.random.default_rng(77)
    eng = _open_engine(cache_slots=16, zero_copy=True)
    try:
        qsa = MFlashSsdQsaCache(
            eng,
            layer_idx=0,
            num_kv_heads=NUM_KV_HEADS,
            head_dim=HEAD_DIM,
            compact_indexer=True,
        )
        arr_c = ArraysCache(size=2)
        arr_c[0] = mx.array(rng.normal(size=(1, 4, 8)).astype(np.float32))
        arr_c[1] = mx.array(rng.normal(size=(1, 4, 8)).astype(np.float32))
        exp_a0 = np.array(arr_c[0], copy=True)
        exp_a1 = np.array(arr_c[1], copy=True)

        k37, v37 = make_kv(rng, 37)
        qsa.append_kv(k37, v37)
        rk37 = mx.array(rng.normal(size=(1, 37, 16)).astype(np.float32))
        rp37 = mx.broadcast_to(mx.arange(37, dtype=mx.int32)[None, None, :], (3, 1, 37))
        qsa.append_compact_indexer_raw(rk37, rp37)
        qsa.append_compact_index_blocks(
            mx.array(rng.normal(size=(1, 1, 37 // 4, 16)).astype(np.float32)), ratio=4
        )
        assert qsa.offset == 37
        exp_rt = np.array(qsa._index_raw_tail, copy=True)
        exp_pt = np.array(qsa._index_pos_tail, copy=True)

        fake_lm = SimpleNamespace(_position_ids=rp37, _rope_deltas=fake_deltas)
        snap = snapshot_qwen4_session_state([qsa, arr_c], fake_lm)

        # Mutate past snapshot across another SSD page and indexer blocks
        k20, v20 = make_kv(rng, 20)
        qsa.append_kv(k20, v20)
        qsa.append_compact_indexer_raw(
            mx.array(rng.normal(size=(1, 20, 16)).astype(np.float32)),
            mx.broadcast_to(mx.arange(37, 57, dtype=mx.int32)[None, None, :], (3, 1, 20)),
        )
        qsa.append_compact_index_blocks(
            mx.array(rng.normal(size=(1, 1, 5, 16)).astype(np.float32)), ratio=4
        )
        arr_c[0] = mx.zeros_like(arr_c[0])
        arr_c[1] = mx.zeros_like(arr_c[1])
        fake_lm._position_ids = None
        fake_lm._rope_deltas = None

        restore_qwen4_session_state([qsa, arr_c], fake_lm, snap)
        assert qsa.offset == 37
        fk, fv = qsa.fetch_all()
        assert_kv_equal(k37, v37, fk, fv, "snapshot restore kv")
        assert np.array_equal(np.array(qsa._index_raw_tail), exp_rt)
        assert np.array_equal(np.array(qsa._index_pos_tail), exp_pt)
        assert np.array_equal(np.array(arr_c[0]), exp_a0)
        assert np.array_equal(np.array(arr_c[1]), exp_a1)
        assert fake_lm._position_ids is rp37 and fake_lm._rope_deltas is fake_deltas
    finally:
        eng.close()
    print("[PASS] test_vision_cache_and_pre_think_snapshot")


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
        test_raw_planner_ring_state_and_async_prefetch()
        test_batched_sparse_verify_parity()
        test_dynamic_gpu_direct_and_b2s_eviction()
        test_int4_ssd_quantization()
        test_compact_and_quantized_indexer()
        test_speculative_cache_transaction()
        test_prompt_lookup_drafter()
        test_thinking_budget_single_and_speculative()
        test_sampling_top_k_top_p_presence()
        test_multimodal_vision_prefill_and_mrope()
        test_vision_cache_and_pre_think_snapshot()
        print("ALL QWEN4 SSD UNIT TESTS PASSED")
    finally:
        if os.path.exists(STORE_PATH):
            os.remove(STORE_PATH)
