"""Super-long-context benchmark (100K, 200K, and ceiling push) for MFlashKV-Mac on Qwen4-35B-A3B."""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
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

DEFAULT_MODEL = os.environ.get("MFLASHKV_MODEL", "mlx-community/Qwen4-35B-A3B-oQ2.5e-mtp")
DEFAULT_STORE_PATH = "/tmp/qwen4_long_ctx.mflashkv"
DEFAULT_RESULTS_PATH = str(Path(__file__).resolve().parent / "qwen4_long_context_results.json")

NEEDLES = [
    ("amber-lynx-731", "Orion Station calibration passphrase", "Important Archive Entry #0: The secret calibration passphrase for Orion Station is 'amber-lynx-731'.\n"),
    ("942 MHz", "backup beacon frequency", "\nImportant Archive Entry #100K: The Orion backup telemetry beacon frequency is 942 MHz.\n"),
    ("solaris-99", "reactor override code", "\nImportant Archive Entry #200K: The emergency reactor manual override code is 'solaris-99'.\n"),
    ("Sector-7G", "primary docking bay", "\nImportant Archive Entry #300K: The primary heavy supply docking bay is Sector-7G.\n"),
]


def cleanup_store(path: str) -> None:
    if os.path.exists(path):
        os.remove(path)


def swap_used_gib() -> float:
    out = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True)
    for part in out.split("  "):
        part = part.strip()
        if part.startswith("used = "):
            val = part.split("=")[1].strip()
            if val.endswith("M"):
                return float(val[:-1]) / 1024.0
            if val.endswith("G"):
                return float(val[:-1])
    return 0.0


def free_disk_gib(path: str = "/tmp") -> float:
    usage = shutil.disk_usage(path)
    return usage.free / (1024**3)


def qsa_ram_bytes(caches: list[Any]) -> int:
    return sum(c.nbytes for c in caches if isinstance(c, MFlashSsdQsaCache))


def all_cache_ram_bytes(caches: list[Any]) -> int:
    total = 0
    for c in caches:
        if hasattr(c, "nbytes"):
            total += int(c.nbytes)
        elif hasattr(c, "cache") and isinstance(getattr(c, "cache", None), list):
            for arr in c.cache:
                if isinstance(arr, mx.array):
                    total += int(arr.nbytes)
    return total


def total_ssd_bytes(caches: list[Any]) -> int:
    return sum(c.ssd_bytes() for c in caches if isinstance(c, MFlashSsdQsaCache))


def analytical_ram_qsa_kv_mib(caches: list[Any], total_tokens: int) -> float:
    """Exact MiB if QSA K/V tensors were stored uncompressed in RAM (bfloat16) + indexer RAM."""
    qsa_caches = [c for c in caches if isinstance(c, MFlashSsdQsaCache)]
    if not qsa_caches:
        return 0.0
    indexer_bytes = 0
    for c in qsa_caches:
        if getattr(c, "compact_indexer", False) and c.index_keys is None:
            ratio = int(c.index_block_ratio or 4)
            idx_dim = 128
            if c._idx_comm_q is not None:
                idx_dim = int(c._idx_comm_q.shape[1]) * 4
            elif c._idx_comm_bf16 is not None:
                idx_dim = int(c._idx_comm_bf16.shape[-1])
            elif c._index_raw_tail is not None:
                idx_dim = int(c._index_raw_tail.shape[-1])
            indexer_bytes += total_tokens * (idx_dim * 2 + 4) + (total_tokens // ratio) * idx_dim * 2
        else:
            for attr in ("index_keys", "index_position_ids", "index_block_keys"):
                arr = getattr(c, attr, None)
                if arr is not None:
                    indexer_bytes += int(arr.nbytes)
    kv_ram_bytes = sum(2 * c.num_kv_heads * total_tokens * c.head_dim * 2 for c in qsa_caches)
    return (kv_ram_bytes + indexer_bytes) / (1024 * 1024)


PROSE_PARAGRAPHS = [
    "Systems engineering balances compute throughput, memory bandwidth, and storage latency across heterogeneous accelerators. On Apple Silicon, CPU cores and Metal GPU shaders share unified physical RAM without explicit PCIe copies.",
    "Careful page alignment and direct non-cached file I/O keep resident memory bounded during marathon long-context inference sessions without starving the host operating system's virtual memory subsystem.",
    "Sparse attention layers retrieve only the most relevant four-token blocks scored by lightweight query-key inner products, skipping unnecessary dense quadratic softmax scans over distant context history.",
    "Solid-state drives deliver high sequential and parallel random-read bandwidth when multiple asynchronous requests remain in flight across background worker queues.",
    "Power electronics inside the auxiliary bus regulator convert raw solar array voltage into tightly filtered rails for avionics, flight computers, and precision optical star trackers.",
    "Thermal control loops circulate ammonia coolant through radiator panels on the anti-sunward truss to reject waste heat generated by radar transponders and reaction wheel assemblies.",
    "Telemetry encoders multiplex structural strain gauges, propellant tank pressure transducers, and gyroscope drift estimates into fixed-length downlink frames every quarter second.",
    "Redundant inertial measurement units cross-check ring-laser gyroscopes against star-catalog quaternion solutions to bound attitude pointing error below ten arcseconds during maneuvers.",
    "Acoustic vibration sensors mounted along the payload adapter ring detect harmonic resonance during main-engine cutoff and verify clean stage separation before fairing deployment.",
    "Optical inter-satellite crosslinks steer narrow infrared beams using fast piezoceramic mirrors, achieving multi-gigabit coherent laser communications across thousands of kilometers of vacuum.",
    "Autonomous fault management monitors triple-modular-redundant flight processors for single-event upsets caused by trapped radiation belts and triggers bumpless switchover within milliseconds.",
    "Battery charge controllers equalize lithium-ion cell voltages during sunlit orbital arcs while reserving minimum state-of-charge margins for deep eclipse science observations.",
    "Krylov subspace solvers and preconditioned conjugate-gradient iterations accelerate finite-element structural modal analyses before hardware qualification vibration shaking begins.",
    "Deterministic discrete-event simulators replay flight software binaries against high-fidelity six-degree-of-freedom orbital dynamics to verify safe rendezvous approach corridors.",
    "Cleanroom particulate counters sample laminar airflow benches continuously while technicians inspect gold-plated RF harness connectors under stereoscopic microscopes.",
    "Cryptographic command authenticators verify HMAC signatures and monotonic sequence counters before allowing any ground uplink command to modify thruster valve schedules.",
    "Cryogenic fluid management models track boil-off rates in multi-layer insulated propellant depots using acoustic liquid-level probes and distributed platinum resistance thermometers.",
    "Precision machining tolerances on titanium gimbal housings are inspected with coordinate measuring machines in temperature-stabilized metrology laboratories prior to final assembly.",
    "Differential GPS carrier-phase receivers compute relative range vectors with centimeter precision when formation-flying inspection spacecraft approach a target servicing port.",
    "Synthetic aperture radar pulses chirp across wide spectral bandwidths and compress range-Doppler echoes on radiation-hardened DSP fabrics to image surface roughness through cloud cover.",
    "Magnetic torque rods desaturate spinning momentum wheels by reacting against Earth's geomagnetic field whenever external aerodynamic and gravity-gradient torques accumulate.",
    "Software verification suites exercise boundary conditions, resource exhaustion paths, and crash-recovery checkpoints to ensure persistent stores survive unexpected power loss cleanly.",
]


def make_filler_tokens(
    tok: Any, start_idx: int, min_tokens: int, mode: str = "prose"
) -> tuple[list[int], int]:
    """Generate filler tokens (`prose` keeps 3-gram PLE OS page cache warm; `unique-logs` stresses random hashes)."""
    chunks: list[str] = []
    idx = start_idx
    approx_tokens = 0
    if mode == "prose":
        while approx_tokens < min_tokens:
            p = PROSE_PARAGRAPHS[idx % len(PROSE_PARAGRAPHS)]
            chunks.append(p + " ")
            idx += 1
            approx_tokens += len(p) // 4
    else:
        while approx_tokens < min_tokens:
            v = 11.5 + ((idx * 7) % 19) * 0.1
            temp = 34 + ((idx * 13) % 27)
            sector = (idx % 12) + 1
            chunks.append(
                f"Log #{idx:06d} [Sector-{sector:02d}]: Bus voltage {v:.1f}V, coolant {temp}C, "
                f"bus load {(idx * 37) % 97}%, checksum {(idx * 2654435761) & 0xFFFF:04X}. "
            )
            idx += 1
            approx_tokens += 30
    return tok.encode("".join(chunks)), idx


def chunk_size_for_offset(offset: int, evictions: int = 0) -> int:
    if evictions == 0 and offset < 65536:
        return 512
    if offset < 16384:
        return 512
    if offset < 100000:
        return 256
    return 128


def main() -> None:
    parser = argparse.ArgumentParser(description="Push MFlashKV-Mac to 100K, 200K, and beyond on Qwen4")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help="HuggingFace repo ID or local path")
    parser.add_argument("--store-path", type=str, default=DEFAULT_STORE_PATH)
    parser.add_argument("--output", type=str, default=DEFAULT_RESULTS_PATH)
    parser.add_argument("--quant-bits", type=int, default=8, choices=[4, 8, 16])
    parser.add_argument("--kv-group-size", type=int, default=64, choices=[32, 64, 128, 256])
    parser.add_argument("--index-quant-bits", type=int, default=16, choices=[8, 16])
    parser.add_argument("--no-compact-indexer", action="store_true")
    parser.add_argument("--hot-pool-mib", type=int, default=128)
    parser.add_argument("--gpu-direct", action="store_true", help="Enable #4b GPU-Direct zero-sync hits")
    parser.add_argument("--no-warm-writes", action="store_true")
    parser.add_argument("--no-sparse-prefill", action="store_true")
    parser.add_argument("--max-disk-gib", type=float, default=8.0)
    parser.add_argument("--milestones", type=int, nargs="+", default=[100000, 200000, 300000, 400000])
    parser.add_argument("--filler-mode", type=str, default="prose", choices=["prose", "unique-logs"])
    parser.add_argument("--wired-limit-gib", type=float, default=16.0, help="Wire Metal working set up to N GiB (<=0 disables)")
    parser.add_argument("--chat-template", action="store_true", help="Wrap prompt with non-thinking chat template and Archive Record 01")
    parser.add_argument("--peak-limit-gib", type=float, default=19.2)
    parser.add_argument("--swap-limit-gib", type=float, default=13.8)
    parser.add_argument("--min-disk-free-gib", type=float, default=15.0)
    parser.add_argument("--max-minutes", type=float, default=25.0)
    args = parser.parse_args()

    milestones = sorted(args.milestones)
    cleanup_store(args.store_path)

    if args.wired_limit_gib > 0:
        max_rec = int(mx.device_info().get("max_recommended_working_set_size", int(args.wired_limit_gib * (1024**3))))
        wired_bytes = min(int(args.wired_limit_gib * (1024**3)), max_rec)
        mx.set_wired_limit(wired_bytes)
    else:
        wired_bytes = 0

    enable_qwen4_extended_ple_layouts()
    t0 = time.perf_counter()
    model, processor = mlx_vlm.load(args.model)
    mx.set_cache_limit(512 * 1024 * 1024)
    load_s = time.perf_counter() - t0
    lm = model.language_model
    tok = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    print(
        f"Loaded model in {load_s:.2f}s | wired_limit={wired_bytes/(1024**3):.2f} GiB "
        f"| active={mx.get_active_memory()/(1024**3):.3f} GiB "
        f"| swap={swap_used_gib():.2f} GiB | disk_free={free_disk_gib():.1f} GiB"
    )

    cfg = MFlashSsdConfig(
        store_path=args.store_path,
        quant_bits=args.quant_bits,
        kv_group_size=args.kv_group_size,
        compact_indexer=not args.no_compact_indexer,
        index_quant_bits=args.index_quant_bits,
        warm_writes=not args.no_warm_writes,
        gpu_direct_hit=args.gpu_direct,
        sparse_prefill=not args.no_sparse_prefill,
        hot_pool_mib=args.hot_pool_mib,
        block_bytes=16384,
        max_disk_bytes=int(args.max_disk_gib * (1024**3)),
    )
    engine, caches = create_qwen4_ssd_session(lm, cfg)

    results: dict[str, Any] = {
        "model": args.model,
        "config": {
            "quant_bits": cfg.quant_bits,
            "kv_group_size": cfg.kv_group_size,
            "compact_indexer": cfg.compact_indexer,
            "index_quant_bits": cfg.index_quant_bits,
            "warm_writes": cfg.warm_writes,
            "gpu_direct_hit": cfg.gpu_direct_hit,
            "sparse_prefill": cfg.sparse_prefill,
            "hot_pool_mib": cfg.hot_pool_mib,
            "cache_slots": cfg.resolved_cache_slots,
            "max_disk_gib": args.max_disk_gib,
            "filler_mode": args.filler_mode,
        },
        "milestones": [],
        "stopped_reason": "completed_all_milestones",
    }

    try:
        cur_tokens = 0
        record_idx = 1
        planted_needles: list[tuple[str, str]] = []
        buf: list[int] = []

        # Plant initial needle at token ~0
        chat_suffix = ""
        eos_ids: set[int] = set()
        if args.chat_template:
            try:
                tpl = tok.apply_chat_template(
                    [{"role": "user", "content": "__BODY__"}],
                    add_generation_prompt=True,
                    tokenize=False,
                    enable_thinking=False,
                )
            except TypeError:
                tpl = (
                    tok.apply_chat_template(
                        [{"role": "user", "content": "__BODY__"}],
                        add_generation_prompt=True,
                        tokenize=False,
                    )
                    + "<think>\n\n</think>\n\n"
                )
            chat_prefix, chat_suffix = tpl.split("__BODY__", 1)
            text0 = (
                chat_prefix
                + "Archive Record 01: The telemetry callsign for Orion Station is 'amber-lynx-731' "
                "and the nominal downlink frequency is 418 Hz.\n\n"
            )
            buf.extend(tok.encode(text0))
            planted_needles.extend([("amber-lynx-731", "telemetry callsign"), ("418", "nominal downlink frequency")])
            val_eos = getattr(tok, "eos_token_id", None)
            if isinstance(val_eos, (list, tuple, set)):
                eos_ids.update(int(x) for x in val_eos)
            elif val_eos is not None:
                eos_ids.add(int(val_eos))
            for sym in ("<|endoftext|>", "<|im_end|>"):
                try:
                    tid = tok.convert_tokens_to_ids(sym)
                    if isinstance(tid, int) and tid >= 0:
                        eos_ids.add(tid)
                except Exception:
                    pass
        else:
            val0, desc0, text0 = NEEDLES[0]
            buf.extend(tok.encode(text0))
            planted_needles.append((val0, desc0))

        t_session0 = time.perf_counter()
        next_log_tokens = 10000
        stop_early = False

        for m_idx, target_tok in enumerate(milestones):
            # Build exact recall prompt so milestone fires cleanly right around target_tok
            if args.chat_template:
                q_str = (
                    "\n\nBased on Archive Record 01 at the beginning of this document, what are the "
                    "telemetry callsign and nominal downlink frequency for Orion Station? "
                    "Reply in one short sentence."
                    + chat_suffix
                )
            elif len(planted_needles) == 1:
                q_str = (
                    "\n\nQuestion: From the archival entries above, what is the Orion Station "
                    "calibration passphrase? Answer concisely:"
                )
            else:
                items = ", ".join(desc for _, desc in planted_needles)
                q_str = f"\n\nQuestion: From the Important Archive Entries above, state cleanly the {items}. Answer:"
            q_ids = tok.encode(q_str)
            prefill_stop = max(cur_tokens, target_tok - len(q_ids) - 32)

            win_toks = 0
            win_t0 = time.perf_counter()

            while cur_tokens < prefill_stop:
                csz = chunk_size_for_offset(cur_tokens, engine.eviction_count())
                need = min(csz, prefill_stop - cur_tokens)
                while len(buf) < need:
                    more, record_idx = make_filler_tokens(
                        tok, record_idx, max(4096, need * 4), mode=args.filler_mode
                    )
                    buf.extend(more)
                step_ids = buf[:need]
                del buf[:need]

                t_c0 = time.perf_counter()
                chunk = mx.array([step_ids], dtype=mx.int32)
                out = lm(chunk, cache=caches)
                last_logits = out.logits[0, -1].astype(mx.float32)
                mx.eval(last_logits)
                dt_c = time.perf_counter() - t_c0
                cur_tokens += need
                win_toks += need

                peak_gib = mx.get_peak_memory() / (1024**3)
                if cur_tokens >= next_log_tokens or cur_tokens >= prefill_stop:
                    mx.clear_cache()
                    gc.collect()
                    sw = swap_used_gib()
                    fd = free_disk_gib()
                    win_dt = time.perf_counter() - win_t0
                    q_ram_mib = qsa_ram_bytes(caches) / (1024 * 1024)
                    ssd_mib = total_ssd_bytes(caches) / (1024 * 1024)
                    sp_pf = sum(c.sparse_prefill_calls for c in caches if isinstance(c, MFlashSsdQsaCache))
                    dns = sum(c.dense_calls for c in caches if isinstance(c, MFlashSsdQsaCache))
                    print(
                        f"  [prog {cur_tokens:>7,}t] win_prefill={win_toks/max(win_dt,1e-9):6.1f} t/s "
                        f"(last {need/max(dt_c,1e-9):5.1f}) | active={mx.get_active_memory()/(1024**3):.2f}G "
                        f"peak={peak_gib:.2f}G swap={sw:.2f}G | qsa_ram={q_ram_mib:.1f}M ssd={ssd_mib:.1f}M "
                        f"sp_pf={sp_pf} dense={dns} evict={engine.eviction_count()}",
                        flush=True,
                    )
                    next_log_tokens = ((cur_tokens // 10000) + 1) * 10000
                    win_toks = 0
                    win_t0 = time.perf_counter()

                    elapsed_min = (time.perf_counter() - t_session0) / 60.0
                    if peak_gib > args.peak_limit_gib:
                        results["stopped_reason"] = f"peak_mem_guard ({peak_gib:.2f} > {args.peak_limit_gib} GiB)"
                        stop_early = True
                        break
                    if sw > args.swap_limit_gib:
                        results["stopped_reason"] = f"swap_guard ({sw:.2f} > {args.swap_limit_gib} GiB)"
                        stop_early = True
                        break
                    if fd < args.min_disk_free_gib:
                        results["stopped_reason"] = f"disk_free_guard ({fd:.1f} < {args.min_disk_free_gib} GiB)"
                        stop_early = True
                        break
                    if elapsed_min > args.max_minutes:
                        results["stopped_reason"] = f"time_limit ({elapsed_min:.1f}m > {args.max_minutes}m)"
                        stop_early = True
                        break

            if stop_early:
                results["max_tokens_reached"] = cur_tokens
                break

            # Prefill milestone recall question & measure decode at this context depth
            t_q0 = time.perf_counter()
            q_chunk = mx.array([q_ids], dtype=mx.int32)
            q_out = lm(q_chunk, cache=caches)
            q_logits = q_out.logits[0, -1].astype(mx.float32)
            mx.eval(q_logits)
            cur_tokens += len(q_ids)

            pre_st = engine.stats()
            first_tok = int(mx.argmax(q_logits).item())
            gen = [first_tok]
            t_dec0 = time.perf_counter()
            t_steady0 = None
            max_new = 64 if args.chat_template else 40
            if first_tok not in eos_ids:
                for si in range(max_new - 1):
                    if si == 1:
                        t_steady0 = time.perf_counter()
                    step_out = lm(mx.array([[gen[-1]]], dtype=mx.int32), cache=caches)
                    nt = mx.argmax(step_out.logits[0, -1], axis=-1)
                    mx.eval(nt)
                    tok_id = int(nt.item())
                    gen.append(tok_id)
                    if tok_id in eos_ids:
                        break
            t_dec_end = time.perf_counter()
            n_step_toks = len(gen) - 1
            cur_tokens += n_step_toks
            post_st = engine.stats()

            display_ids = [t for t in gen if t not in eos_ids]
            txt = tok.decode(display_ids)
            needle_hits = {val: (val in txt) for val, _ in planted_needles}
            dh = post_st["total_hits"] - pre_st["total_hits"]
            dm = post_st["total_misses"] - pre_st["total_misses"]
            hit_pct = round(100.0 * dh / (dh + dm), 1) if (dh + dm) > 0 else None

            q_ram_mib = round(qsa_ram_bytes(caches) / (1024 * 1024), 2)
            tot_cache_mib = round(all_cache_ram_bytes(caches) / (1024 * 1024), 2)
            eq_ram_mib = round(analytical_ram_qsa_kv_mib(caches, cur_tokens), 2)
            ssd_mib = round(total_ssd_bytes(caches) / (1024 * 1024), 2)
            if t_steady0 is not None and n_step_toks > 1:
                steady_tok_s = round((n_step_toks - 1) / max(t_dec_end - t_steady0, 1e-9), 1)
            else:
                steady_tok_s = round(n_step_toks / max(t_dec_end - t_dec0, 1e-9), 1) if n_step_toks > 0 else 0.0
            all_tok_s = round(n_step_toks / max(t_dec_end - t_dec0, 1e-9), 1) if n_step_toks > 0 else 0.0
            peak_gib = round(mx.get_peak_memory() / (1024**3), 3)
            active_gib = round(mx.get_active_memory() / (1024**3), 3)
            sw_gib = round(swap_used_gib(), 2)
            sp_pf = sum(c.sparse_prefill_calls for c in caches if isinstance(c, MFlashSsdQsaCache))

            m_rec = {
                "target_milestone": target_tok,
                "actual_tokens": cur_tokens,
                "elapsed_min": round((time.perf_counter() - t_session0) / 60.0, 2),
                "steady_decode_tok_s": steady_tok_s,
                "decode_tok_s": all_tok_s,
                "decode_hit_pct": hit_pct,
                "decode_misses": int(dm),
                "evictions": int(engine.eviction_count()),
                "sparse_prefill_calls": sp_pf,
                "qsa_ram_mib": q_ram_mib,
                "total_hybrid_cache_ram_mib": tot_cache_mib,
                "analytical_full_ram_qsa_mib": eq_ram_mib,
                "ram_saved_mib": round(eq_ram_mib - q_ram_mib, 2),
                "ssd_mib": ssd_mib,
                "active_gib": active_gib,
                "peak_gib": peak_gib,
                "swap_gib": sw_gib,
                "needle_hits": needle_hits,
                "all_needles_ok": all(needle_hits.values()),
                "answer_preview": txt[:180],
            }
            results["milestones"].append(m_rec)
            results["max_tokens_reached"] = cur_tokens
            with open(args.output, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2)

            print(
                f"\n=== MILESTONE {cur_tokens:,} tokens ({m_rec['elapsed_min']:.1f}m) ===\n"
                f"  decode={steady_tok_s:.1f} tok/s | hit={hit_pct}% misses={dm} evict={engine.eviction_count()}\n"
                f"  QSA RAM={q_ram_mib:.1f} MiB vs Full-RAM QSA={eq_ram_mib:.1f} MiB (saved {m_rec['ram_saved_mib']:.1f} MiB) | SSD={ssd_mib:.1f} MiB\n"
                f"  active={active_gib:.3f}G peak={peak_gib:.3f}G swap={sw_gib:.2f}G\n"
                f"  needles={needle_hits} | answer={txt!r}\n",
                flush=True,
            )

            # Plant next needle right after milestone if another milestone remains
            if m_idx + 1 < len(milestones) and m_idx + 1 < len(NEEDLES):
                nv, nd, ntext = NEEDLES[m_idx + 1]
                buf = tok.encode(ntext) + buf
                planted_needles.append((nv, nd))

        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"Saved long-context results to {args.output} (stopped_reason={results['stopped_reason']})")
    finally:
        del caches
        engine.close()
        del engine
        cleanup_store(args.store_path)


if __name__ == "__main__":
    main()
