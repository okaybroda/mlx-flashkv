"""End-to-end Qwen4-35B-A3B benchmark comparing MLX RAM QSAKVCache vs MFlashKV-Mac SSD."""

from __future__ import annotations

import argparse
import gc
import json
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import mlx_vlm
from mflashkv_mac import MFlashKvEngine
from mlx_qwen4_ssd import (
    MFlashSsdQsaCache,
    enable_qwen4_extended_ple_layouts,
    make_qwen4_ssd_cache,
    open_mlx_zero_copy_engine,
)
from mlx_vlm.models.cache import ArraysCache
from mlx_vlm.models.qwen4_exp.language import QSAKVCache

DEFAULT_MODEL = os.environ.get("MFLASHKV_MODEL", "mlx-community/Qwen4-35B-A3B-oQ2.5e-mtp")
STORE_PATH = "/tmp/qwen4_e2e_kv.mflashkv"
RESULTS_JSON_PATH = str(Path(__file__).resolve().parent / "qwen4_e2e_results.json")

HARD_PEAK_MEM_BYTES = int(19.5 * (1024**3))
MAX_DISK_BYTES = 2 * (1024**3)
CACHE_SLOTS = 8192  # 128 MiB total hot pool across all 10 QSA layers
COLD_STRESS_SLOTS = 1024  # 16 MiB stress pool for Before/After comparison
CHUNK_SIZE = 512


class MemoryGuardError(RuntimeError):
    """Raised if MLX peak memory exceeds HARD_PEAK_MEM_BYTES."""


def rss_mb() -> float:
    # macOS ru_maxrss is in bytes
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)


def check_mem_guard(stage: str) -> None:
    peak = mx.get_peak_memory()
    if peak > HARD_PEAK_MEM_BYTES:
        raise MemoryGuardError(
            f"Peak MLX memory {peak / (1024**3):.3f} GiB exceeded 19.500 GiB guard at {stage}"
        )


def cleanup_store() -> None:
    if os.path.exists(STORE_PATH):
        os.remove(STORE_PATH)


def reset_mem_stats() -> None:
    gc.collect()
    mx.clear_cache()
    mx.reset_peak_memory()


def cache_ram_bytes(caches: list[Any]) -> int:
    total = 0
    for c in caches:
        if isinstance(c, (QSAKVCache, MFlashSsdQsaCache)):
            total += c.nbytes
    return total


def cache_ssd_bytes(caches: list[Any]) -> int:
    return sum(c.ssd_bytes() for c in caches if isinstance(c, MFlashSsdQsaCache))


def sparse_stats(caches: list[Any]) -> tuple[int, int, int]:
    sp = sum(c.sparse_decode_calls for c in caches if isinstance(c, MFlashSsdQsaCache))
    spf = sum(c.sparse_prefill_calls for c in caches if isinstance(c, MFlashSsdQsaCache))
    dn = sum(c.dense_calls for c in caches if isinstance(c, MFlashSsdQsaCache))
    return sp, spf, dn


def prefill_in_chunks(
    lm: Any,
    prompt_ids: list[int],
    caches: list[Any],
    chunk_size: int = CHUNK_SIZE,
) -> tuple[mx.array, float]:
    n = len(prompt_ids)
    t0 = time.perf_counter()
    last_logits = None
    for start in range(0, n, chunk_size):
        chunk = mx.array([prompt_ids[start : start + chunk_size]], dtype=mx.int32)
        out = lm(chunk, cache=caches)
        last_logits = out.logits[0, -1].astype(mx.float32)
        mx.eval(last_logits)
        check_mem_guard(f"prefill@{min(start + chunk_size, n)}/{n}")
    prefill_s = time.perf_counter() - t0
    assert last_logits is not None
    return last_logits, prefill_s


def decode_from_logits(
    lm: Any,
    first_logits: mx.array,
    caches: list[Any],
    max_new_tokens: int,
) -> tuple[list[int], float]:
    first_tok = int(mx.argmax(first_logits).item())
    gen = [first_tok]
    if max_new_tokens <= 1:
        return gen, 0.0

    t0 = time.perf_counter()
    for _ in range(max_new_tokens - 1):
        step_in = mx.array([[gen[-1]]], dtype=mx.int32)
        step_out = lm(step_in, cache=caches)
        next_tok = mx.argmax(step_out.logits[0, -1], axis=-1)
        mx.eval(next_tok)
        gen.append(int(next_tok.item()))
    decode_s = time.perf_counter() - t0
    check_mem_guard(f"decode+{max_new_tokens}")
    return gen, decode_s


def prefill_and_decode(
    lm: Any,
    prompt_ids: list[int],
    caches: list[Any],
    max_new_tokens: int = 32,
    chunk_size: int = CHUNK_SIZE,
    engine: MFlashKvEngine | None = None,
) -> dict[str, Any]:
    first_logits, prefill_s = prefill_in_chunks(lm, prompt_ids, caches, chunk_size=chunk_size)
    first_logits_np = np.array(first_logits, copy=True)
    pre_st = engine.stats() if engine is not None else None
    gen, decode_s = decode_from_logits(lm, first_logits, caches, max_new_tokens=max_new_tokens)
    post_st = engine.stats() if engine is not None else None

    dec_hit_pct = None
    if pre_st is not None and post_st is not None:
        dh = post_st["total_hits"] - pre_st["total_hits"]
        dm = post_st["total_misses"] - pre_st["total_misses"]
        if dh + dm > 0:
            dec_hit_pct = round(100.0 * dh / (dh + dm), 1)

    sp_calls, sp_prefill_calls, dn_calls = sparse_stats(caches)
    return {
        "prompt_tokens": len(prompt_ids),
        "gen_tokens": gen,
        "first_logits": first_logits_np,
        "prefill_s": prefill_s,
        "prefill_tok_s": len(prompt_ids) / max(prefill_s, 1e-9),
        "decode_steps": max(0, len(gen) - 1),
        "decode_s": decode_s,
        "decode_tok_s": max(0, len(gen) - 1) / max(decode_s, 1e-9),
        "active_gib": mx.get_active_memory() / (1024**3),
        "peak_gib": mx.get_peak_memory() / (1024**3),
        "rss_mb": rss_mb(),
        "qsa_ram_mib": cache_ram_bytes(caches) / (1024 * 1024),
        "qsa_ssd_mib": cache_ssd_bytes(caches) / (1024 * 1024),
        "sparse_decode_calls": sp_calls,
        "sparse_prefill_calls": sp_prefill_calls,
        "dense_calls": dn_calls,
        "decode_hit_pct": dec_hit_pct,
    }


def make_prompt_of_length(tok: Any, target_tokens: int, seed_text: str, suffix_text: str) -> list[int]:
    filler = (
        "Systems engineering requires balancing compute throughput, memory bandwidth, and storage latency. "
        "Modern Apple Silicon unified memory shares bandwidth between CPU cores, GPU compute units, and neural accelerators. "
        "Careful page alignment and direct non-cached I/O keep memory resident footprints bounded during long sessions. "
    )
    seed_ids = tok.encode(seed_text)
    suffix_ids = tok.encode(suffix_text)
    filler_ids = tok.encode(filler)

    body_needed = max(0, target_tokens - len(seed_ids) - len(suffix_ids))
    reps = (body_needed // len(filler_ids)) + 2
    mid_ids = (filler_ids * reps)[:body_needed]
    out = seed_ids + mid_ids + suffix_ids
    return out[:target_tokens]


def snapshot_arrays_caches(caches: list[Any]) -> list[tuple[int, list[tuple[str, np.ndarray] | None]]]:
    saved = []
    for idx, c in enumerate(caches):
        if isinstance(c, ArraysCache):
            items: list[tuple[str, np.ndarray] | None] = []
            for arr in c.cache:
                if arr is None:
                    items.append(None)
                else:
                    mx.eval(arr)
                    if arr.dtype == mx.bfloat16:
                        items.append(("bfloat16", np.array(arr.view(mx.uint16), copy=True)))
                    elif arr.dtype == mx.float16:
                        items.append(("float16", np.array(arr.view(mx.uint16), copy=True)))
                    else:
                        items.append((str(arr.dtype), np.array(arr, copy=True)))
            saved.append((idx, items))
    return saved


def restore_arrays_caches(
    caches: list[Any], saved: list[tuple[int, list[tuple[str, np.ndarray] | None]]]
) -> None:
    for idx, items in saved:
        c = caches[idx]
        assert isinstance(c, ArraysCache)
        for slot_idx, item in enumerate(items):
            if item is None:
                c.cache[slot_idx] = None
            else:
                dt_name, arr_np = item
                if dt_name == "bfloat16":
                    c.cache[slot_idx] = mx.array(arr_np).view(mx.bfloat16)
                elif dt_name == "float16":
                    c.cache[slot_idx] = mx.array(arr_np).view(mx.float16)
                else:
                    c.cache[slot_idx] = mx.array(arr_np)


def run_benchmark(
    model_path: str = DEFAULT_MODEL, max_ctx: int = 32768, skip_cold_stress: bool = False
) -> None:
    cleanup_store()
    print(f"Loading model from {model_path}...")
    enable_qwen4_extended_ple_layouts()
    t_load0 = time.perf_counter()
    model, processor = mlx_vlm.load(model_path)
    # Keep MLX buffer cache bounded so mmap'd PLE rows keep OS page cache
    mx.set_cache_limit(512 * 1024 * 1024)
    load_s = time.perf_counter() - t_load0
    lm = model.language_model
    tok = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    print(
        f"Loaded in {load_s:.2f}s | active={mx.get_active_memory() / (1024**3):.3f} GiB | "
        f"layers={len(lm.layers)}"
    )

    results: dict[str, Any] = {
        "model": model_path,
        "load_s": round(load_s, 3),
        "cache_slots": CACHE_SLOTS,
        "zero_copy_gpu": True,
        "test_a": {},
        "test_b": [],
        "test_c": {},
        "test_d_cold_16mib": [],
    }

    # Warmup small pass to compile Metal shaders cleanly
    reset_mem_stats()
    warm_caches = lm.make_cache()
    _ = prefill_and_decode(lm, tok.encode("Warmup sequence for Metal shader compilation."), warm_caches, 4)
    del warm_caches
    reset_mem_stats()

    # =========================================================================
    # TEST A: Greedy Correctness (Short 128t dense + 3072t sparse-active needle)
    # =========================================================================
    print("\n=== TEST A: GREEDY CORRECTNESS (Baseline RAM vs MFlashKV SSD) ===")
    prompts_a = {
        "short_128": make_prompt_of_length(
            tok,
            128,
            "Question: In plain words, what happens when a laptop stores an LLM cache on SSD? ",
            " Summary answer in one clear sentence:",
        ),
        "needle_3072": make_prompt_of_length(
            tok,
            3072,
            (
                "Important archival record: The secret calibration passphrase for Orion Station "
                "is 'copper-falcon-492' and the backup generator frequency is 418 Hz.\n\n"
            ),
            (
                "\n\nQuestion: Based solely on the archival record above, what is the secret "
                "calibration passphrase for Orion Station and what is the backup generator frequency? "
                "Answer concisely:"
            ),
        ),
    }

    for name, prompt_ids in prompts_a.items():
        reset_mem_stats()
        ram_caches = lm.make_cache()
        ram_res = prefill_and_decode(lm, prompt_ids, ram_caches, max_new_tokens=32)
        ram_text = tok.decode(ram_res["gen_tokens"])
        del ram_caches
        reset_mem_stats()

        cleanup_store()
        engine = open_mlx_zero_copy_engine(
            STORE_PATH, block_bytes=16384, cache_slots=CACHE_SLOTS, max_disk_bytes=MAX_DISK_BYTES
        )
        ssd_caches = None
        try:
            ssd_caches = make_qwen4_ssd_cache(lm, engine)
            ssd_res = prefill_and_decode(lm, prompt_ids, ssd_caches, max_new_tokens=32, engine=engine)
            ssd_text = tok.decode(ssd_res["gen_tokens"])
            eng_stats = engine.stats()
        finally:
            if ssd_caches is not None:
                del ssd_caches
            engine.close()
            del engine
            cleanup_store()

        matches = sum(a == b for a, b in zip(ram_res["gen_tokens"], ssd_res["gen_tokens"]))
        max_logit_diff = float(np.max(np.abs(ram_res["first_logits"] - ssd_res["first_logits"])))
        print(
            f"[{name} | {len(prompt_ids)} tok] token_match={matches}/32 | "
            f"first_logit_max_diff={max_logit_diff:.5f} | sparse_decode_calls={ssd_res['sparse_decode_calls']}"
        )
        print(f"  RAM text: {ram_text!r}")
        print(f"  SSD text: {ssd_text!r}")
        print(
            f"  RAM decode={ram_res['decode_tok_s']:.1f} tok/s (QSA RAM {ram_res['qsa_ram_mib']:.2f} MiB) | "
            f"SSD decode={ssd_res['decode_tok_s']:.1f} tok/s (QSA RAM {ssd_res['qsa_ram_mib']:.2f} MiB, "
            f"SSD {ssd_res['qsa_ssd_mib']:.2f} MiB, hits={eng_stats['total_hits']}, misses={eng_stats['total_misses']})"
        )

        if name == "needle_3072" and ssd_res["sparse_decode_calls"] != 10 * 31:
            raise RuntimeError(
                f"Expected 310 sparse_decode_calls at 3072 tokens, got {ssd_res['sparse_decode_calls']}"
            )

        results["test_a"][name] = {
            "prompt_tokens": len(prompt_ids),
            "token_matches": matches,
            "total_tokens": 32,
            "first_logit_max_diff": round(max_logit_diff, 6),
            "sparse_decode_calls": ssd_res["sparse_decode_calls"],
            "ram_decode_tok_s": round(ram_res["decode_tok_s"], 2),
            "ssd_decode_tok_s": round(ssd_res["decode_tok_s"], 2),
            "ram_text": ram_text,
            "ssd_text": ssd_text,
        }

    # =========================================================================
    # TEST B: Long-Context Scaling (4K -> 8K -> 16K -> 32K, hard stop at 19.5 GiB)
    # =========================================================================
    print(f"\n=== TEST B: LONG-CONTEXT SCALING (RAM vs ZERO-COPY SSD <= {max_ctx}) ===")
    ram_stopped = False
    ssd_stopped = False
    for ctx_len in [c for c in [4096, 8192, 16384, 32768] if c <= max_ctx]:
        prompt_ids = make_prompt_of_length(
            tok,
            ctx_len,
            "Archival Log Entry #101: Peak voltage recorded at 12.4V on Channel Beta.\n",
            "\nQuestion: What peak voltage was recorded on Channel Beta in Entry #101? Answer:",
        )

        # 1. Baseline RAM run
        ram_entry: dict[str, Any] = {"ctx_len": ctx_len, "mode": "RAM"}
        if ram_stopped:
            ram_entry["status"] = "skipped_prior_guard"
            print(f"[{ctx_len} RAM] SKIPPED (prior guard)")
        else:
            reset_mem_stats()
            ram_caches = lm.make_cache()
            try:
                r = prefill_and_decode(lm, prompt_ids, ram_caches, max_new_tokens=32)
                ram_entry.update(
                    {
                        "status": "ok",
                        "prefill_tok_s": round(r["prefill_tok_s"], 1),
                        "decode_tok_s": round(r["decode_tok_s"], 1),
                        "active_gib": round(r["active_gib"], 3),
                        "peak_gib": round(r["peak_gib"], 3),
                        "qsa_ram_mib": round(r["qsa_ram_mib"], 2),
                        "qsa_ssd_mib": 0.0,
                        "hit_rate_pct": None,
                        "reads": 0,
                        "writes": 0,
                        "file_mib": 0.0,
                    }
                )
                print(
                    f"[{ctx_len} RAM] prefill={r['prefill_tok_s']:.1f} t/s | "
                    f"decode={r['decode_tok_s']:.1f} t/s | active={r['active_gib']:.3f} GiB | "
                    f"peak={r['peak_gib']:.3f} GiB | QSA_RAM={r['qsa_ram_mib']:.2f} MiB"
                )
                if r["peak_gib"] > 18.8:
                    ram_stopped = True
            except MemoryGuardError as err:
                ram_stopped = True
                ram_entry["status"] = f"stopped_guard: {err}"
                print(f"[{ctx_len} RAM] STOPPED by 19.5 GiB memory guard: {err}")
            finally:
                del ram_caches
                reset_mem_stats()
        results["test_b"].append(ram_entry)

        # 2. MFlashKV SSD run
        ssd_entry: dict[str, Any] = {"ctx_len": ctx_len, "mode": "SSD"}
        if ssd_stopped:
            ssd_entry["status"] = "skipped_prior_guard"
            print(f"[{ctx_len} SSD] SKIPPED (prior guard)")
        else:
            cleanup_store()
            engine = open_mlx_zero_copy_engine(
                STORE_PATH, block_bytes=16384, cache_slots=CACHE_SLOTS, max_disk_bytes=MAX_DISK_BYTES
            )
            ssd_caches = None
            try:
                ssd_caches = make_qwen4_ssd_cache(lm, engine)
                s = prefill_and_decode(lm, prompt_ids, ssd_caches, max_new_tokens=32, engine=engine)
                st = engine.stats()
                tot_io = st["total_hits"] + st["total_misses"]
                hit_pct = (100.0 * st["total_hits"] / tot_io) if tot_io > 0 else 0.0
                ssd_entry.update(
                    {
                        "status": "ok",
                        "prefill_tok_s": round(s["prefill_tok_s"], 1),
                        "decode_tok_s": round(s["decode_tok_s"], 1),
                        "active_gib": round(s["active_gib"], 3),
                        "peak_gib": round(s["peak_gib"], 3),
                        "qsa_ram_mib": round(s["qsa_ram_mib"], 2),
                        "qsa_ssd_mib": round(s["qsa_ssd_mib"], 2),
                        "hit_rate_pct": round(hit_pct, 1),
                        "decode_hit_rate_pct": s["decode_hit_pct"],
                        "reads": st["total_misses"],
                        "writes": st["total_writes"],
                        "file_mib": st["file_mb"],
                        "sparse_decode_calls": s["sparse_decode_calls"],
                        "sparse_prefill_calls": s["sparse_prefill_calls"],
                    }
                )
                print(
                    f"[{ctx_len} ZC-SSD 128M] prefill={s['prefill_tok_s']:.1f} t/s | "
                    f"decode={s['decode_tok_s']:.1f} t/s | active={s['active_gib']:.3f} GiB | "
                    f"peak={s['peak_gib']:.3f} GiB | QSA_RAM={s['qsa_ram_mib']:.2f} MiB | "
                    f"QSA_SSD={s['qsa_ssd_mib']:.2f} MiB | dec_hit={s['decode_hit_pct']}% | "
                    f"reads={st['total_misses']} writes={st['total_writes']} file={st['file_mb']} MiB"
                )
                if s["peak_gib"] > 18.8:
                    ssd_stopped = True
            except MemoryGuardError as err:
                ssd_stopped = True
                ssd_entry["status"] = f"stopped_guard: {err}"
                print(f"[{ctx_len} ZC-SSD] STOPPED by 19.5 GiB memory guard: {err}")
            finally:
                if ssd_caches is not None:
                    del ssd_caches
                engine.close()
                del engine
                cleanup_store()
                reset_mem_stats()
        results["test_b"].append(ssd_entry)

    # =========================================================================
    # TEST C: Cross-Turn Persistence (~3072 tokens checkpoint -> reopen -> decode)
    # =========================================================================
    print("\n=== TEST C: CROSS-TURN PERSISTENCE ===")
    cleanup_store()
    needle_prompt = prompts_a["needle_3072"]

    engine1 = open_mlx_zero_copy_engine(
        STORE_PATH, block_bytes=16384, cache_slots=CACHE_SLOTS, max_disk_bytes=MAX_DISK_BYTES
    )
    caches1 = None
    try:
        caches1 = make_qwen4_ssd_cache(lm, engine1)
        last_logits, prefill_s = prefill_in_chunks(lm, needle_prompt, caches1)
        qsa_meta = [
            (i, c.export_metadata())
            for i, c in enumerate(caches1)
            if isinstance(c, MFlashSsdQsaCache)
        ]
        arrays_meta = snapshot_arrays_caches(caches1)
        t_ckpt0 = time.perf_counter()
        engine1.checkpoint(full_fsync=True)
        ckpt_ms = (time.perf_counter() - t_ckpt0) * 1000.0
        file_mib = engine1.stats()["file_mb"]

        # Uninterrupted generation from prefill end
        uninterrupted_tokens, dec1_s = decode_from_logits(
            lm, last_logits, caches1, max_new_tokens=32
        )
    finally:
        if caches1 is not None:
            del caches1
        engine1.close()
        del engine1

    reset_mem_stats()
    t_reopen0 = time.perf_counter()
    engine2 = open_mlx_zero_copy_engine(
        STORE_PATH, block_bytes=16384, cache_slots=CACHE_SLOTS, max_disk_bytes=MAX_DISK_BYTES
    )
    caches2 = None
    try:
        caches2 = make_qwen4_ssd_cache(lm, engine2)
        for i, meta in qsa_meta:
            c = caches2[i]
            assert isinstance(c, MFlashSsdQsaCache)
            c.restore_metadata(meta)
        restore_arrays_caches(caches2, arrays_meta)
        reopen_ms = (time.perf_counter() - t_reopen0) * 1000.0

        # Resume immediately without re-prefilling any of the 3072 prompt tokens!
        t_dec2 = time.perf_counter()
        restored_tokens = [uninterrupted_tokens[0]]
        for _ in range(31):
            step_in = mx.array([[restored_tokens[-1]]], dtype=mx.int32)
            step_out = lm(step_in, cache=caches2)
            nt = mx.argmax(step_out.logits[0, -1], axis=-1)
            mx.eval(nt)
            restored_tokens.append(int(nt.item()))
        dec2_s = time.perf_counter() - t_dec2
        assert restored_tokens == uninterrupted_tokens, (
            f"Persistence mismatch!\n{uninterrupted_tokens}\nvs\n{restored_tokens}"
        )
        print(
            f"[PASS] Persistence 32/32 exact token match! | prefill={prefill_s:.2f}s (skipped on turn 2!) | "
            f"ckpt={ckpt_ms:.1f}ms | reopen+restore={reopen_ms:.1f}ms | decode={31/dec2_s:.1f} tok/s | "
            f"file={file_mib:.2f} MiB"
        )
        print(f"  Resumed answer: {tok.decode(restored_tokens)!r}")
        results["test_c"] = {
            "prompt_tokens": len(needle_prompt),
            "exact_token_match": 32,
            "prefill_saved_s": round(prefill_s, 3),
            "checkpoint_ms": round(ckpt_ms, 2),
            "reopen_restore_ms": round(reopen_ms, 2),
            "resumed_decode_tok_s": round(31 / max(dec2_s, 1e-9), 2),
            "file_mib": file_mib,
            "resumed_text": tok.decode(restored_tokens),
        }
    finally:
        if caches2 is not None:
            del caches2
        engine2.close()
        del engine2
        cleanup_store()

    # =========================================================================
    # TEST D: Cold-Pool Stress Comparison (16 MiB / 1024 slots at 8K and 32K)
    # =========================================================================
    if not skip_cold_stress:
        print("\n=== TEST D: COLD-POOL STRESS (16 MiB pool, Before vs After Rust Gather + Sparse Prefill) ===")
        for ctx_len in [c for c in [8192, 32768] if c <= max_ctx]:
            prompt_ids = make_prompt_of_length(
                tok,
                ctx_len,
                "Archival Log Entry #101: Peak voltage recorded at 12.4V on Channel Beta.\n",
                "\nQuestion: What peak voltage was recorded on Channel Beta in Entry #101? Answer:",
            )
            cleanup_store()
            reset_mem_stats()
            engine = MFlashKvEngine(
                STORE_PATH,
                block_bytes=16384,
                cache_slots=COLD_STRESS_SLOTS,
                max_disk_bytes=MAX_DISK_BYTES,
            )
            ssd_caches = None
            try:
                ssd_caches = make_qwen4_ssd_cache(lm, engine)
                s = prefill_and_decode(lm, prompt_ids, ssd_caches, max_new_tokens=32, engine=engine)
                st = engine.stats()
                tot_io = st["total_hits"] + st["total_misses"]
                hit_pct = (100.0 * st["total_hits"] / tot_io) if tot_io > 0 else 0.0
                entry = {
                    "ctx_len": ctx_len,
                    "cache_slots": COLD_STRESS_SLOTS,
                    "prefill_tok_s": round(s["prefill_tok_s"], 1),
                    "decode_tok_s": round(s["decode_tok_s"], 1),
                    "active_gib": round(s["active_gib"], 3),
                    "peak_gib": round(s["peak_gib"], 3),
                    "hit_rate_pct": round(hit_pct, 1),
                    "decode_hit_rate_pct": s["decode_hit_pct"],
                    "reads": st["total_misses"],
                    "writes": st["total_writes"],
                    "sparse_prefill_calls": s["sparse_prefill_calls"],
                }
                print(
                    f"[{ctx_len} SSD 16M] prefill={s['prefill_tok_s']:.1f} t/s (sp_pf={s['sparse_prefill_calls']}) | "
                    f"decode={s['decode_tok_s']:.1f} t/s | peak={s['peak_gib']:.3f} GiB | "
                    f"dec_hit={s['decode_hit_pct']}% | reads={st['total_misses']}"
                )
                results["test_d_cold_16mib"].append(entry)
            finally:
                if ssd_caches is not None:
                    del ssd_caches
                engine.close()
                cleanup_store()
                reset_mem_stats()

    with open(RESULTS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved structured results to {RESULTS_JSON_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark Qwen4-35B-A3B with MFlashKV-Mac")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help="HuggingFace repo ID or local model dir")
    parser.add_argument("--max-ctx", type=int, default=32768, help="Max context length for Test B/D")
    parser.add_argument("--skip-cold-stress", action="store_true", help="Skip Test D 16 MiB stress run")
    args = parser.parse_args()
    try:
        run_benchmark(model_path=args.model, max_ctx=args.max_ctx, skip_cold_stress=args.skip_cold_stress)
    finally:
        cleanup_store()
