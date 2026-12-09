"""Ablation benchmark comparing kept MFlashKV-Mac configurations on Qwen4-35B-A3B."""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import mlx_vlm
from mlx_qwen4_ssd import (
    MFlashSsdConfig,
    MFlashSsdQsaCache,
    create_qwen4_ssd_session,
    enable_qwen4_extended_ple_layouts,
)
from mlx_vlm.models.qwen4_exp.language import QSAKVCache

DEFAULT_MODEL = os.environ.get("MFLASHKV_MODEL", "mlx-community/Qwen4-35B-A3B-oQ2.5e-mtp")
STORE_PATH = "/tmp/qwen4_ablation.mflashkv"
RESULTS_JSON_PATH = str(Path(__file__).resolve().parent / "qwen4_ablation_results.json")

HARD_PEAK_MEM_BYTES = int(19.5 * (1024**3))
MAX_DISK_BYTES = 2 * (1024**3)
CACHE_SLOTS = 8192  # 128 MiB zero-copy MLX Metal hot pool
CHUNK_SIZE = 512


def cleanup_store() -> None:
    if os.path.exists(STORE_PATH):
        os.remove(STORE_PATH)


def reset_mem_stats() -> None:
    gc.collect()
    mx.clear_cache()
    mx.reset_peak_memory()


def swap_used_gib() -> float:
    out = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True)
    # e.g. "total = 12288.00M  used = 10648.50M  free = 1639.50M ..."
    for part in out.split("  "):
        part = part.strip()
        if part.startswith("used = "):
            val = part.split("=")[1].strip()
            if val.endswith("M"):
                return float(val[:-1]) / 1024.0
            if val.endswith("G"):
                return float(val[:-1])
    return 0.0


def cache_ram_bytes(caches: list[Any]) -> int:
    return sum(c.nbytes for c in caches if isinstance(c, (QSAKVCache, MFlashSsdQsaCache)))


def cache_ssd_bytes(caches: list[Any]) -> int:
    return sum(c.ssd_bytes() for c in caches if isinstance(c, MFlashSsdQsaCache))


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
    return (seed_ids + mid_ids + suffix_ids)[:target_tokens]


def run_single(
    lm: Any,
    prompt_ids: list[int],
    caches: list[Any],
    max_new_tokens: int = 32,
    engine: Any | None = None,
) -> dict[str, Any]:
    n = len(prompt_ids)
    t0 = time.perf_counter()
    last_logits = None
    for st in range(0, n, CHUNK_SIZE):
        chunk = mx.array([prompt_ids[st : st + CHUNK_SIZE]], dtype=mx.int32)
        out = lm(chunk, cache=caches)
        last_logits = out.logits[0, -1].astype(mx.float32)
        mx.eval(last_logits)
        if mx.get_peak_memory() > HARD_PEAK_MEM_BYTES:
            raise RuntimeError("Peak memory exceeded 19.5 GiB guard during prefill")
    prefill_s = time.perf_counter() - t0
    assert last_logits is not None
    first_logits_np = np.array(last_logits, copy=True)

    pre_st = engine.stats() if engine is not None else None
    gen = [int(mx.argmax(last_logits).item())]
    # Time step 0 separately (absorbs any 1-time Metal JIT compile on new variants) + steady tokens 1..30
    t_dec0 = time.perf_counter()
    t_steady0 = None
    for step_idx in range(max_new_tokens - 1):
        if step_idx == 1:
            t_steady0 = time.perf_counter()
        step_in = mx.array([[gen[-1]]], dtype=mx.int32)
        step_out = lm(step_in, cache=caches)
        nt = mx.argmax(step_out.logits[0, -1], axis=-1)
        mx.eval(nt)
        gen.append(int(nt.item()))
    t_end = time.perf_counter()
    decode_all_s = t_end - t_dec0
    decode_steady_s = (t_end - t_steady0) if t_steady0 is not None else decode_all_s
    steady_steps = max(1, (max_new_tokens - 1) - 1) if t_steady0 is not None else max(1, max_new_tokens - 1)

    post_st = engine.stats() if engine is not None else None
    dec_hit_pct = None
    dec_misses = 0
    tot_reads = 0
    if pre_st is not None and post_st is not None:
        dh = post_st["total_hits"] - pre_st["total_hits"]
        dm = post_st["total_misses"] - pre_st["total_misses"]
        dec_misses = int(dm)
        tot_reads = int(post_st["total_misses"])
        if dh + dm > 0:
            dec_hit_pct = round(100.0 * dh / (dh + dm), 1)

    gd_calls = sum(
        c.gpu_direct_decode_calls for c in caches if isinstance(c, MFlashSsdQsaCache)
    )
    sp_calls = sum(
        c.sparse_decode_calls for c in caches if isinstance(c, MFlashSsdQsaCache)
    )
    evictions = engine.eviction_count() if engine is not None else 0

    return {
        "gen_tokens": gen,
        "first_logits": first_logits_np,
        "prefill_tok_s": round(n / max(prefill_s, 1e-9), 1),
        "decode_tok_s": round((max_new_tokens - 1) / max(decode_all_s, 1e-9), 1),
        "steady_decode_tok_s": round(steady_steps / max(decode_steady_s, 1e-9), 1),
        "active_gib": round(mx.get_active_memory() / (1024**3), 3),
        "peak_gib": round(mx.get_peak_memory() / (1024**3), 3),
        "qsa_ram_mib": round(cache_ram_bytes(caches) / (1024 * 1024), 2),
        "qsa_ssd_mib": round(cache_ssd_bytes(caches) / (1024 * 1024), 2),
        "decode_hit_pct": dec_hit_pct,
        "decode_misses": dec_misses,
        "total_reads": tot_reads,
        "evictions": evictions,
        "sparse_decode_calls": sp_calls,
        "gpu_direct_decode_calls": gd_calls,
    }


def main(model_path: str = DEFAULT_MODEL, wired_limit_gib: float = 16.0) -> None:
    cleanup_store()
    if wired_limit_gib > 0:
        max_rec = int(mx.device_info().get("max_recommended_working_set_size", int(wired_limit_gib * (1024**3))))
        mx.set_wired_limit(min(int(wired_limit_gib * (1024**3)), max_rec))
    enable_qwen4_extended_ple_layouts()
    t0 = time.perf_counter()
    model, processor = mlx_vlm.load(model_path)
    mx.set_cache_limit(512 * 1024 * 1024)
    load_s = time.perf_counter() - t0
    lm = model.language_model
    tok = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    print(f"Loaded Qwen4 in {load_s:.2f}s | active={mx.get_active_memory()/(1024**3):.3f} GiB | swap={swap_used_gib():.2f} GiB")

    # Warmup RAM kernels
    reset_mem_stats()
    wc = lm.make_cache()
    _ = run_single(lm, tok.encode("Warmup sequence for Metal."), wc, max_new_tokens=4)
    del wc
    reset_mem_stats()

    needle_ids = make_prompt_of_length(
        tok,
        3072,
        "Important archival record: The secret calibration passphrase for Orion Station "
        "is 'copper-falcon-492' and the backup generator frequency is 418 Hz.\n\n",
        "\n\nQuestion: Based solely on the archival record above, what is the secret "
        "calibration passphrase for Orion Station and what is the backup generator frequency? Answer concisely:",
    )
    p4k = make_prompt_of_length(
        tok,
        4096,
        "Archival Log Entry #101: Peak voltage recorded at 12.4V on Channel Beta.\n",
        "\nQuestion: What peak voltage was recorded on Channel Beta in Entry #101? Answer:",
    )
    p8k = make_prompt_of_length(
        tok,
        8192,
        "Archival Log Entry #101: Peak voltage recorded at 12.4V on Channel Beta.\n",
        "\nQuestion: What peak voltage was recorded on Channel Beta in Entry #101? Answer:",
    )

    configs: list[dict[str, Any]] = [
        {"name": "RAM Baseline", "mode": "ram"},
        {"name": "Control (ZC-Metal bf16)", "mode": "ssd", "quant_bits": 16, "warm_writes": False},
        {"name": "+ #3 Warm Writes", "mode": "ssd", "quant_bits": 16, "warm_writes": True},
        {"name": "+ #4b GPU-Direct Zero-Sync", "mode": "ssd", "quant_bits": 16, "warm_writes": True, "gpu_direct_hit": True},
        {"name": "+ #1 INT8 SSD KV", "mode": "ssd", "quant_bits": 8, "warm_writes": True},
        {"name": "INT8 + #4b GPU-Direct", "mode": "ssd", "quant_bits": 8, "warm_writes": True, "gpu_direct_hit": True},
    ]

    ref_needle_tokens: list[int] | None = None
    ref_needle_logits: np.ndarray | None = None
    ram_speeds: dict[int, float] = {}
    all_rows: list[dict[str, Any]] = []

    for cfg in configs:
        name = cfg["name"]
        row: dict[str, Any] = {"name": name, "config": cfg, "runs": {}}
        print(f"\n=== CONFIG: {name} ===")

        for ctx_name, prompt_ids in [("3072_needle", needle_ids), ("4096", p4k), ("8192", p8k)]:
            if ctx_name == "8192" and swap_used_gib() > 13.5:
                print(f"  [{ctx_name}] SKIPPED (swap {swap_used_gib():.2f} GiB > 13.5 GiB safety ceiling)")
                continue

            reset_mem_stats()
            if cfg["mode"] == "ram":
                caches = lm.make_cache()
                res = run_single(lm, prompt_ids, caches, max_new_tokens=32, engine=None)
                del caches
                reset_mem_stats()
            else:
                cleanup_store()
                ssd_cfg = MFlashSsdConfig(
                    store_path=STORE_PATH,
                    quant_bits=int(cfg.get("quant_bits", 16)),
                    warm_writes=bool(cfg.get("warm_writes", True)),
                    gpu_direct_hit=bool(cfg.get("gpu_direct_hit", False)),
                    cache_slots=CACHE_SLOTS,
                    block_bytes=16384,
                    max_disk_bytes=MAX_DISK_BYTES,
                )
                engine, caches = create_qwen4_ssd_session(lm, ssd_cfg)
                try:
                    res = run_single(lm, prompt_ids, caches, max_new_tokens=32, engine=engine)
                finally:
                    if caches is not None:
                        del caches
                    engine.close()
                    del engine
                    cleanup_store()
                    reset_mem_stats()

            gen_tokens = res.pop("gen_tokens")
            first_logits = res.pop("first_logits")

            if ctx_name == "3072_needle":
                txt = tok.decode(gen_tokens)
                needle_ok = ("copper-falcon-492" in txt) and ("418 Hz" in txt)
                if ref_needle_tokens is None:
                    ref_needle_tokens = gen_tokens
                    ref_needle_logits = first_logits
                    matches = 32
                    logit_diff = 0.0
                else:
                    matches = sum(a == b for a, b in zip(ref_needle_tokens, gen_tokens))
                    logit_diff = round(float(np.max(np.abs(ref_needle_logits - first_logits))), 5)
                res["token_match"] = matches
                res["first_logit_diff"] = logit_diff
                res["needle_ok"] = needle_ok
                res["text"] = txt
                ram_speeds.setdefault(3072, res["steady_decode_tok_s"])
                pct = 100.0 * res["steady_decode_tok_s"] / ram_speeds[3072]
                print(
                    f"  [3072_needle] match={matches}/32 needle_ok={needle_ok} diff={logit_diff:.5f} | "
                    f"decode={res['decode_tok_s']:.1f} (steady {res['steady_decode_tok_s']:.1f} t/s, {pct:.1f}% RAM) | "
                    f"prefill={res['prefill_tok_s']:.1f} | gd={res['gpu_direct_decode_calls']} evict={res['evictions']}"
                )
            else:
                ctx_num = int(ctx_name)
                ram_speeds.setdefault(ctx_num, res["steady_decode_tok_s"])
                pct = 100.0 * res["steady_decode_tok_s"] / ram_speeds[ctx_num]
                res["pct_ram_decode"] = round(pct, 1)
                print(
                    f"  [{ctx_name}] prefill={res['prefill_tok_s']:.1f} t/s | "
                    f"decode={res['decode_tok_s']:.1f} (steady {res['steady_decode_tok_s']:.1f} t/s, {pct:.1f}% RAM) | "
                    f"hit={res['decode_hit_pct']}% misses={res['decode_misses']} tot_reads={res['total_reads']} | "
                    f"RAM={res['qsa_ram_mib']}M SSD={res['qsa_ssd_mib']}M peak={res['peak_gib']}G gd={res['gpu_direct_decode_calls']} ev={res['evictions']}"
                )

            row["runs"][ctx_name] = res
        all_rows.append(row)

    with open(RESULTS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(all_rows, f, indent=2)
    print(f"\nSaved ablation results to {RESULTS_JSON_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark MFlashKV-Mac configurations on Qwen4")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help="HuggingFace repo ID or local model dir")
    parser.add_argument("--wired-limit-gib", type=float, default=16.0, help="Wire Metal working set up to N GiB (<=0 disables)")
    args = parser.parse_args()
    try:
        main(model_path=args.model, wired_limit_gib=args.wired_limit_gib)
    finally:
        cleanup_store()
