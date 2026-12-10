"""MFlashKV-Mac SSD KV-Cache adapter for Qwen4 Sparse Attention (QSA) in mlx-vlm."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import struct
from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import mlx.core as mx
import numpy as np

from mflashkv_mac import MFlashKvEngine
from mlx_vlm.models.cache import ArraysCache, _BaseCache, create_attention_mask
from mlx_vlm.models.qwen3_5.language import apply_multimodal_rotary_pos_emb
from mlx_vlm.models.qwen4_exp.language import (
    LanguageModel as Qwen4ExpLanguageModel,
    Qwen4ExpAttention,
    Qwen4ExpBatchInvariantForward,
    Qwen4ExpModel,
    Qwen4ExpQSAIndexer,
    _append_indexer_positions,
    _qsa_memory_profile,
)
from mlx_vlm.models.qwen4_exp.qsa_kernel import dispatch_qsa_attention


def enable_qwen4_extended_ple_layouts() -> None:
    """Register group_size=64/128 affine layouts in mlx_vlm's QuantizedMMapNGramEmbedding."""
    from mlx_vlm.models.qwen4_exp import ple_storage as _ple

    for bits in (1, 2, 3, 4, 5, 6, 8):
        for gs in (32, 64, 128):
            _ple._QUANTIZATION_LAYOUTS.setdefault((bits, gs, "affine"), _ple._AFFINE_TENSORS)


enable_qwen4_extended_ple_layouts()


_PLE_SHARD_PREFIX_RE = re.compile(r"^(.*\.ple\.ple_embedding\.ngram_embedding(?:\.shards)?\.(\d+))\.")


def prepare_qwen4_external_ple_view(
    source_path: str | Path,
    target_path: str | Path,
    *,
    cache_rows: int = 65536,
    overwrite: bool = False,
) -> Path:
    """Create a zero-duplication hard-linked model view with mmap'd external PLE storage.

    Supports both official ``mlx-community`` checkpoints (``...ngram_embedding.<idx>`` and
    ``group_size=64``) and ``mlx-vlm`` sharded checkpoints (``...ngram_embedding.shards.<idx>``).
    """
    from mlx_vlm.models.qwen4_exp import ple_storage as _ple

    enable_qwen4_extended_ple_layouts()
    src = Path(source_path).resolve()
    dst = Path(target_path).resolve()
    if dst.exists() and (dst / "ple-store.json").exists() and not overwrite:
        return dst
    if dst.exists():
        if not overwrite and any(dst.iterdir()):
            raise FileExistsError(f"Target directory already exists and is non-empty: {dst}")
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    if src.stat().st_dev != dst.stat().st_dev:
        raise ValueError("source_path and target_path must reside on the same filesystem for hard links")

    index = json.loads((src / "model.safetensors.index.json").read_text())
    config = json.loads((src / "config.json").read_text())
    weight_map: dict[str, str] = index["weight_map"]

    prefix_to_idx: dict[str, int] = {}
    for key in weight_map:
        m = _PLE_SHARD_PREFIX_RE.match(key)
        if m:
            prefix_to_idx[m.group(1)] = int(m.group(2))
    if not prefix_to_idx:
        raise ValueError(f"No Qwen4 PLE ngram_embedding shards found in {src}")

    headers: dict[str, tuple[int, dict[str, Any]]] = {}

    def _validated_shard_paths(fname: str) -> tuple[Path, Path]:
        norm = os.path.normpath(fname)
        if not fname or os.path.isabs(fname) or norm == ".." or norm.startswith(".." + os.sep):
            raise ValueError(f"Invalid shard filename in weight_map: {fname!r}")
        src_p = src / fname
        dst_p = dst / fname
        src_abs = os.path.abspath(str(src))
        if not os.path.abspath(str(src_p)).startswith(src_abs + os.sep):
            raise ValueError(f"Shard path escapes source directory: {fname!r}")
        if not dst_p.resolve().is_relative_to(dst):
            raise ValueError(f"Shard path escapes target directory: {fname!r}")
        return src_p, dst_p

    def _tensor_desc(key: str) -> dict[str, Any]:
        fname = weight_map[key]
        src_p, _ = _validated_shard_paths(fname)
        if fname not in headers:
            with src_p.open("rb") as f:
                raw_len = f.read(8)
                if len(raw_len) < 8:
                    raise ValueError(f"Truncated safetensors header in {fname}")
                hsz = struct.unpack("<Q", raw_len)[0]
                if hsz > 256 * 1024 * 1024:
                    raise ValueError(f"Safetensors header too large ({hsz} bytes) in {fname}")
                hdr_bytes = f.read(hsz)
                if len(hdr_bytes) < hsz:
                    raise ValueError(f"Truncated safetensors JSON header in {fname}")
                headers[fname] = (8 + hsz, json.loads(hdr_bytes))
        pstart, hdr = headers[fname]
        info = hdr[key]
        return {
            "file": fname,
            "offset": pstart + int(info["data_offsets"][0]),
            "dtype": info["dtype"],
            "shape": info["shape"],
        }

    quant_root = config.get("quantization_config") or config.get("quantization") or {}
    shards = []
    row_start = 0
    manifest_q = None
    tensor_layout = None
    for prefix, _idx in sorted(prefix_to_idx.items(), key=lambda kv: kv[1]):
        params = quant_root.get(prefix, quant_root)
        if not isinstance(params, dict):
            params = quant_root
        cur_q = {k: params.get(k) for k in ("bits", "group_size", "mode")}
        cur_layout = _ple._quantization_layout(cur_q)
        if manifest_q is None:
            manifest_q = cur_q
            tensor_layout = cur_layout
        elif cur_q != manifest_q:
            raise ValueError(f"Mixed PLE shard quantizations unsupported: {cur_q} vs {manifest_q}")
        tensors = {name: _tensor_desc(f"{prefix}.{name}") for name, _ in tensor_layout}
        rcount = int(tensors["weight"]["shape"][0])
        shards.append({"row_start": row_start, "row_count": rcount, **tensors})
        row_start += rcount

    packed_words = int(shards[0]["weight"]["shape"][1])
    manifest_path = dst / "ple-store.json"
    manifest = {
        "version": _ple.QuantizedMMapNGramEmbedding.MANIFEST_VERSION,
        "source_root": ".",
        "layout": "safetensors_ranges",
        "row_width": packed_words * 32 // int(manifest_q["bits"]),
        "row_count": row_start,
        "quantization": manifest_q,
        "cache_rows": int(cache_rows),
        "shards": shards,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    resident_wm = {k: v for k, v in weight_map.items() if not _PLE_SHARD_PREFIX_RE.match(k)}
    used_files = sorted(set(weight_map.values()))
    for fname in used_files:
        src_p, dst_p = _validated_shard_paths(fname)
        dst_p.parent.mkdir(parents=True, exist_ok=True)
        os.link(src_p, dst_p)

    dst_index = dict(index)
    dst_index["weight_map"] = resident_wm
    (dst / "model.safetensors.index.json").write_text(json.dumps(dst_index, indent=2) + "\n")

    for src_file in src.iterdir():
        if not src_file.is_file() or src_file.suffix == ".safetensors":
            continue
        if src_file.name in {"config.json", "model.safetensors.index.json"}:
            continue
        shutil.copy2(src_file, dst / src_file.name)

    has_mm_prefix = any(
        k.startswith("language_model.") or k.startswith("model.language_model.") or "vision" in k
        for k in resident_wm
    )
    ple_cfg = {"manifest": str(manifest_path), "cache_rows": int(cache_rows)}

    if not has_mm_prefix and isinstance(config.get("text_config"), dict):
        # Text-only checkpoints (e.g. mlx-community/*-3bit-text) omit model.language_model.
        out_cfg = dict(config["text_config"])
        out_cfg["model_type"] = "qwen4_moe_text"
        for k in ("quantization", "quantization_config", "vocab_size", "eos_token_id", "tie_word_embeddings"):
            if k in config and k not in out_cfg:
                out_cfg[k] = config[k]
        if isinstance(out_cfg.get("quantization"), dict):
            out_cfg["quantization"] = {
                qk: qv for qk, qv in out_cfg["quantization"].items() if ".ngram_embedding." not in qk
            }
        div = int(out_cfg.get("make_ngram_vocab_size_divisible_by", 1))
        if div > 1 and (row_start % div) != 0:
            out_cfg["make_ngram_vocab_size_divisible_by"] = 1
        out_cfg["ple_storage"] = ple_cfg
    else:
        out_cfg = json.loads(json.dumps(config))
        tc = out_cfg.setdefault("text_config", {})
        tc["ple_storage"] = {"manifest": "ple-store.json", "cache_rows": int(cache_rows)}
        div = int(tc.get("make_ngram_vocab_size_divisible_by", 1))
        if div > 1 and (row_start % div) != 0:
            tc["make_ngram_vocab_size_divisible_by"] = 1
        if isinstance(out_cfg.get("quantization"), dict):
            out_cfg["quantization"] = {
                qk: qv for qk, qv in out_cfg["quantization"].items() if ".ngram_embedding." not in qk
            }

    (dst / "config.json").write_text(json.dumps(out_cfg, indent=2) + "\n")
    return dst


def set_qwen4_ple_cache_rows(language_model: Any, cache_rows: int = 65536) -> int:
    """Configure in-RAM LRU row cache size across mmap'd Qwen4 PLE embeddings."""
    from mlx_vlm.models.qwen4_exp import ple_storage as _ple

    if cache_rows < 0:
        raise ValueError(f"cache_rows must be >= 0, got {cache_rows}")
    updated = 0
    seen: set[int] = set()
    for _name, mod in language_model.named_modules():
        for obj in (mod, getattr(mod, "ngram_embedding", None)):
            if isinstance(obj, _ple.QuantizedMMapNGramEmbedding) and id(obj) not in seen:
                seen.add(id(obj))
                obj.cache_rows = int(cache_rows)
                if cache_rows == 0:
                    obj._cache.clear()
                else:
                    while len(obj._cache) > obj.cache_rows:
                        obj._cache.popitem(last=False)
                updated += 1
    return updated


QSA_BLOCK_TOKENS = 4  # Qwen4 indexer_compress_ratio = 4 tokens


# =============================================================================
# Metal Kernels (bfloat16 gather, int8 dequant-gather, GPU-direct)
# =============================================================================


@lru_cache(maxsize=None)
def _qsa_pool_gather_blocks_kernel():
    src = r"""
        uint vec_d = thread_position_in_grid.x;
        uint bi    = thread_position_in_grid.y;
        uint ht    = thread_position_in_grid.z;
        uint k_cnt = threads_per_grid.y;
        uint h     = ht >> 2;
        uint tok   = ht & 3;

        uint slot     = slot_ids[bi];
        uint half_idx = half_ids[bi];

        const device uint4* p4 = (const device uint4*)pool;
        device uint4* ok4      = (device uint4*)out_k;
        device uint4* ov4      = (device uint4*)out_v;

        constexpr uint kv_stride = NUM_KV_HEADS * 8 * VEC_D;
        uint in_off = slot * (2 * kv_stride)
                    + h * (8 * VEC_D)
                    + half_idx * (4 * VEC_D)
                    + tok * VEC_D
                    + vec_d;
        uint out_off = ((h * k_cnt + bi) * 4 + tok) * VEC_D + vec_d;
        ok4[out_off] = p4[in_off];
        ov4[out_off] = p4[in_off + kv_stride];
    """
    return mx.fast.metal_kernel(
        name="qsa_pool_gather_blocks_u4",
        input_names=["pool", "slot_ids", "half_ids"],
        output_names=["out_k", "out_v"],
        source=src,
    )


@lru_cache(maxsize=None)
def _qsa_pool_gather_pages_kernel():
    src = r"""
        uint vec_d = thread_position_in_grid.x;
        uint bi    = thread_position_in_grid.y;
        uint ht    = thread_position_in_grid.z;
        uint n_pg  = threads_per_grid.y;
        uint h     = ht >> 3;
        uint tok   = ht & 7;

        uint slot = slot_ids[bi];

        const device uint4* p4 = (const device uint4*)pool;
        device uint4* ok4      = (device uint4*)out_k;
        device uint4* ov4      = (device uint4*)out_v;

        constexpr uint kv_stride = NUM_KV_HEADS * 8 * VEC_D;
        uint in_off = slot * (2 * kv_stride)
                    + h * (8 * VEC_D)
                    + tok * VEC_D
                    + vec_d;
        uint out_off = ((h * n_pg + bi) * 8 + tok) * VEC_D + vec_d;
        ok4[out_off] = p4[in_off];
        ov4[out_off] = p4[in_off + kv_stride];
    """
    return mx.fast.metal_kernel(
        name="qsa_pool_gather_pages_u4",
        input_names=["pool", "slot_ids"],
        output_names=["out_k", "out_v"],
        source=src,
    )


@lru_cache(maxsize=None)
def _qsa_pool_dequant_blocks_i8_kernel():
    src = r"""
        uint vec_d = thread_position_in_grid.x;
        uint bi    = thread_position_in_grid.y;
        uint ht    = thread_position_in_grid.z;
        uint k_cnt = threads_per_grid.y;
        uint h     = ht >> 2;
        uint tok   = ht & 3;

        uint slot = slot_ids[bi];
        uint qtr  = qtr_ids[bi];
        uint pid  = page_ids[bi];

        const device uint2* p2 = (const device uint2*)pool;
        constexpr uint kv_stride2 = NUM_KV_HEADS * 16 * VEC_D8;
        uint in_off = slot * (2 * kv_stride2)
                    + h * (16 * VEC_D8)
                    + qtr * (4 * VEC_D8)
                    + tok * VEC_D8
                    + vec_d;

        // scales shape: (n_pages, 2 [K/V], H_kv, 16 [tok16], N_GROUPS, 2 [scale, bias]) bf16
        uint tok16 = qtr * 4 + tok;
        uint grp   = vec_d >> GRP_SHIFT;
        uint s_k   = (((pid * (2 * NUM_KV_HEADS) + h) * 16 + tok16) * N_GROUPS + grp) * 2;
        uint s_v   = s_k + NUM_KV_HEADS * 16 * N_GROUPS * 2;
        const device uint* sc32 = (const device uint*)scales;
        uint skp = sc32[s_k >> 1];
        uint svp = sc32[s_v >> 1];
        float sk = float(as_type<T_OUT>(ushort(skp & 0xFFFFu)));
        float zk = float(as_type<T_OUT>(ushort(skp >> 16)));
        float sv = float(as_type<T_OUT>(ushort(svp & 0xFFFFu)));
        float zv = float(as_type<T_OUT>(ushort(svp >> 16)));

        uint rk_lo = p2[in_off].x, rk_hi = p2[in_off].y;
        uint rv_lo = p2[in_off + kv_stride2].x, rv_hi = p2[in_off + kv_stride2].y;
        uchar4 k0 = as_type<uchar4>(rk_lo), k1 = as_type<uchar4>(rk_hi);
        uchar4 v0 = as_type<uchar4>(rv_lo), v1 = as_type<uchar4>(rv_hi);

        uint4 vk, vv;
        vk.x = uint(as_type<ushort>(static_cast<T_OUT>(float(k0[0]) * sk + zk)))
             | (uint(as_type<ushort>(static_cast<T_OUT>(float(k0[1]) * sk + zk))) << 16);
        vk.y = uint(as_type<ushort>(static_cast<T_OUT>(float(k0[2]) * sk + zk)))
             | (uint(as_type<ushort>(static_cast<T_OUT>(float(k0[3]) * sk + zk))) << 16);
        vk.z = uint(as_type<ushort>(static_cast<T_OUT>(float(k1[0]) * sk + zk)))
             | (uint(as_type<ushort>(static_cast<T_OUT>(float(k1[1]) * sk + zk))) << 16);
        vk.w = uint(as_type<ushort>(static_cast<T_OUT>(float(k1[2]) * sk + zk)))
             | (uint(as_type<ushort>(static_cast<T_OUT>(float(k1[3]) * sk + zk))) << 16);
        vv.x = uint(as_type<ushort>(static_cast<T_OUT>(float(v0[0]) * sv + zv)))
             | (uint(as_type<ushort>(static_cast<T_OUT>(float(v0[1]) * sv + zv))) << 16);
        vv.y = uint(as_type<ushort>(static_cast<T_OUT>(float(v0[2]) * sv + zv)))
             | (uint(as_type<ushort>(static_cast<T_OUT>(float(v0[3]) * sv + zv))) << 16);
        vv.z = uint(as_type<ushort>(static_cast<T_OUT>(float(v1[0]) * sv + zv)))
             | (uint(as_type<ushort>(static_cast<T_OUT>(float(v1[1]) * sv + zv))) << 16);
        vv.w = uint(as_type<ushort>(static_cast<T_OUT>(float(v1[2]) * sv + zv)))
             | (uint(as_type<ushort>(static_cast<T_OUT>(float(v1[3]) * sv + zv))) << 16);

        device uint4* ok4 = (device uint4*)out_k;
        device uint4* ov4 = (device uint4*)out_v;
        uint o4 = ((h * k_cnt + bi) * 4 + tok) * VEC_D8 + vec_d;
        ok4[o4] = vk;
        ov4[o4] = vv;
    """
    return mx.fast.metal_kernel(
        name="qsa_pool_dequant_blocks_i8",
        input_names=["pool", "scales", "slot_ids", "qtr_ids", "page_ids"],
        output_names=["out_k", "out_v"],
        source=src,
    )


@lru_cache(maxsize=None)
def _qsa_pool_dequant_pages_i8_kernel():
    src = r"""
        uint vec_d = thread_position_in_grid.x;
        uint bi    = thread_position_in_grid.y;
        uint ht    = thread_position_in_grid.z;
        uint n_pg  = threads_per_grid.y;
        uint h     = ht >> 4;
        uint tok16 = ht & 15;

        uint slot = slot_ids[bi];
        const device uint2* p2 = (const device uint2*)pool;
        constexpr uint kv_stride2 = NUM_KV_HEADS * 16 * VEC_D8;
        uint in_off = slot * (2 * kv_stride2)
                    + h * (16 * VEC_D8)
                    + tok16 * VEC_D8
                    + vec_d;

        uint grp = vec_d >> GRP_SHIFT;
        uint s_k = (((bi * (2 * NUM_KV_HEADS) + h) * 16 + tok16) * N_GROUPS + grp) * 2;
        uint s_v = s_k + NUM_KV_HEADS * 16 * N_GROUPS * 2;
        const device uint* sc32 = (const device uint*)scales;
        uint skp = sc32[s_k >> 1];
        uint svp = sc32[s_v >> 1];
        float sk = float(as_type<T_OUT>(ushort(skp & 0xFFFFu)));
        float zk = float(as_type<T_OUT>(ushort(skp >> 16)));
        float sv = float(as_type<T_OUT>(ushort(svp & 0xFFFFu)));
        float zv = float(as_type<T_OUT>(ushort(svp >> 16)));

        uint2 rk = p2[in_off];
        uint2 rv = p2[in_off + kv_stride2];
        uchar4 k0 = as_type<uchar4>(rk.x), k1 = as_type<uchar4>(rk.y);
        uchar4 v0 = as_type<uchar4>(rv.x), v1 = as_type<uchar4>(rv.y);

        uint4 vk, vv;
        vk.x = uint(as_type<ushort>(static_cast<T_OUT>(float(k0[0]) * sk + zk)))
             | (uint(as_type<ushort>(static_cast<T_OUT>(float(k0[1]) * sk + zk))) << 16);
        vk.y = uint(as_type<ushort>(static_cast<T_OUT>(float(k0[2]) * sk + zk)))
             | (uint(as_type<ushort>(static_cast<T_OUT>(float(k0[3]) * sk + zk))) << 16);
        vk.z = uint(as_type<ushort>(static_cast<T_OUT>(float(k1[0]) * sk + zk)))
             | (uint(as_type<ushort>(static_cast<T_OUT>(float(k1[1]) * sk + zk))) << 16);
        vk.w = uint(as_type<ushort>(static_cast<T_OUT>(float(k1[2]) * sk + zk)))
             | (uint(as_type<ushort>(static_cast<T_OUT>(float(k1[3]) * sk + zk))) << 16);
        vv.x = uint(as_type<ushort>(static_cast<T_OUT>(float(v0[0]) * sv + zv)))
             | (uint(as_type<ushort>(static_cast<T_OUT>(float(v0[1]) * sv + zv))) << 16);
        vv.y = uint(as_type<ushort>(static_cast<T_OUT>(float(v0[2]) * sv + zv)))
             | (uint(as_type<ushort>(static_cast<T_OUT>(float(v0[3]) * sv + zv))) << 16);
        vv.z = uint(as_type<ushort>(static_cast<T_OUT>(float(v1[0]) * sv + zv)))
             | (uint(as_type<ushort>(static_cast<T_OUT>(float(v1[1]) * sv + zv))) << 16);
        vv.w = uint(as_type<ushort>(static_cast<T_OUT>(float(v1[2]) * sv + zv)))
             | (uint(as_type<ushort>(static_cast<T_OUT>(float(v1[3]) * sv + zv))) << 16);

        device uint4* ok4 = (device uint4*)out_k;
        device uint4* ov4 = (device uint4*)out_v;
        uint o4 = ((h * n_pg + bi) * 16 + tok16) * VEC_D8 + vec_d;
        ok4[o4] = vk;
        ov4[o4] = vv;
    """
    return mx.fast.metal_kernel(
        name="qsa_pool_dequant_pages_i8",
        input_names=["pool", "scales", "slot_ids"],
        output_names=["out_k", "out_v"],
        source=src,
    )


@lru_cache(maxsize=None)
def _qsa_pool_gather_direct_gpu_bf16_kernel():
    # Zero CPU sync gather directly from selected_blocks (int32) when eviction_count == 0
    src = r"""
        uint vec_d = thread_position_in_grid.x;
        uint bi    = thread_position_in_grid.y;
        uint ht    = thread_position_in_grid.z;
        uint k_cnt = threads_per_grid.y;
        uint h     = ht >> 2;
        uint tok   = ht & 3;

        int qb = selected_blocks[bi];
        int n_ssd_qsa  = limits[0];
        int n_comp_qsa = limits[1];
        uint tail_len  = uint(limits[2]);
        uint out_off   = ((h * k_cnt + bi) * 4 + tok) * VEC_D + vec_d;

        device uint4* ok4 = (device uint4*)out_k;
        device uint4* ov4 = (device uint4*)out_v;

        if (qb >= 0 && qb < n_ssd_qsa) {
            uint pid      = uint(qb) >> 1;
            uint half_idx = uint(qb) & 1;
            uint slot     = page_to_slot[pid];
            const device uint4* p4 = (const device uint4*)pool;
            constexpr uint kv_stride = NUM_KV_HEADS * 8 * VEC_D;
            uint in_off = slot * (2 * kv_stride)
                        + h * (8 * VEC_D)
                        + half_idx * (4 * VEC_D)
                        + tok * VEC_D
                        + vec_d;
            ok4[out_off] = p4[in_off];
            ov4[out_off] = p4[in_off + kv_stride];
        } else if (qb >= n_ssd_qsa && qb < n_comp_qsa) {
            uint t_tok = uint(qb - n_ssd_qsa) * 4 + tok;
            const device uint4* tk4 = (const device uint4*)tail_k_pad;
            const device uint4* tv4 = (const device uint4*)tail_v_pad;
            uint toff = (h * tail_len + t_tok) * VEC_D + vec_d;
            ok4[out_off] = tk4[toff];
            ov4[out_off] = tv4[toff];
        } else {
            ok4[out_off] = uint4(0);
            ov4[out_off] = uint4(0);
        }
    """
    return mx.fast.metal_kernel(
        name="qsa_pool_gather_direct_gpu_bf16",
        input_names=["pool", "page_to_slot", "selected_blocks", "tail_k_pad", "tail_v_pad", "limits"],
        output_names=["out_k", "out_v"],
        source=src,
    )


@lru_cache(maxsize=None)
def _qsa_pool_gather_direct_gpu_i8_kernel():
    # Zero CPU sync dequant-gather directly from selected_blocks for int8 pool
    src = r"""
        uint vec_d = thread_position_in_grid.x;
        uint bi    = thread_position_in_grid.y;
        uint ht    = thread_position_in_grid.z;
        uint k_cnt = threads_per_grid.y;
        uint h     = ht >> 2;
        uint tok   = ht & 3;

        int qb = selected_blocks[bi];
        int n_ssd_qsa  = limits[0];
        int n_comp_qsa = limits[1];
        uint tail_len  = uint(limits[2]);
        uint o4        = ((h * k_cnt + bi) * 4 + tok) * VEC_D8 + vec_d;
        device uint4* ok4 = (device uint4*)out_k;
        device uint4* ov4 = (device uint4*)out_v;

        if (qb >= 0 && qb < n_ssd_qsa) {
            uint pid  = uint(qb) >> 2;
            uint qtr  = uint(qb) & 3;
            uint slot = page_to_slot[pid];
            const device uint2* p2 = (const device uint2*)pool;
            constexpr uint kv_stride2 = NUM_KV_HEADS * 16 * VEC_D8;
            uint in_off = slot * (2 * kv_stride2)
                        + h * (16 * VEC_D8)
                        + qtr * (4 * VEC_D8)
                        + tok * VEC_D8
                        + vec_d;
            uint tok16 = qtr * 4 + tok;
            uint grp   = vec_d >> GRP_SHIFT;
            uint s_k   = (((pid * (2 * NUM_KV_HEADS) + h) * 16 + tok16) * N_GROUPS + grp) * 2;
            uint s_v   = s_k + NUM_KV_HEADS * 16 * N_GROUPS * 2;
            const device uint* sc32 = (const device uint*)scales;
            uint skp = sc32[s_k >> 1];
            uint svp = sc32[s_v >> 1];
            float sk = float(as_type<T_OUT>(ushort(skp & 0xFFFFu)));
            float zk = float(as_type<T_OUT>(ushort(skp >> 16)));
            float sv = float(as_type<T_OUT>(ushort(svp & 0xFFFFu)));
            float zv = float(as_type<T_OUT>(ushort(svp >> 16)));
            uint2 rk = p2[in_off];
            uint2 rv = p2[in_off + kv_stride2];
            uchar4 k0 = as_type<uchar4>(rk.x), k1 = as_type<uchar4>(rk.y);
            uchar4 v0 = as_type<uchar4>(rv.x), v1 = as_type<uchar4>(rv.y);
            uint4 vk, vv;
            vk.x = uint(as_type<ushort>(static_cast<T_OUT>(float(k0[0]) * sk + zk)))
                 | (uint(as_type<ushort>(static_cast<T_OUT>(float(k0[1]) * sk + zk))) << 16);
            vk.y = uint(as_type<ushort>(static_cast<T_OUT>(float(k0[2]) * sk + zk)))
                 | (uint(as_type<ushort>(static_cast<T_OUT>(float(k0[3]) * sk + zk))) << 16);
            vk.z = uint(as_type<ushort>(static_cast<T_OUT>(float(k1[0]) * sk + zk)))
                 | (uint(as_type<ushort>(static_cast<T_OUT>(float(k1[1]) * sk + zk))) << 16);
            vk.w = uint(as_type<ushort>(static_cast<T_OUT>(float(k1[2]) * sk + zk)))
                 | (uint(as_type<ushort>(static_cast<T_OUT>(float(k1[3]) * sk + zk))) << 16);
            vv.x = uint(as_type<ushort>(static_cast<T_OUT>(float(v0[0]) * sv + zv)))
                 | (uint(as_type<ushort>(static_cast<T_OUT>(float(v0[1]) * sv + zv))) << 16);
            vv.y = uint(as_type<ushort>(static_cast<T_OUT>(float(v0[2]) * sv + zv)))
                 | (uint(as_type<ushort>(static_cast<T_OUT>(float(v0[3]) * sv + zv))) << 16);
            vv.z = uint(as_type<ushort>(static_cast<T_OUT>(float(v1[0]) * sv + zv)))
                 | (uint(as_type<ushort>(static_cast<T_OUT>(float(v1[1]) * sv + zv))) << 16);
            vv.w = uint(as_type<ushort>(static_cast<T_OUT>(float(v1[2]) * sv + zv)))
                 | (uint(as_type<ushort>(static_cast<T_OUT>(float(v1[3]) * sv + zv))) << 16);
            ok4[o4] = vk;
            ov4[o4] = vv;
        } else if (qb >= n_ssd_qsa && qb < n_comp_qsa) {
            uint t_tok = uint(qb - n_ssd_qsa) * 4 + tok;
            const device uint4* tk4 = (const device uint4*)tail_k_pad;
            const device uint4* tv4 = (const device uint4*)tail_v_pad;
            uint toff = (h * tail_len + t_tok) * VEC_D8 + vec_d;
            ok4[o4] = tk4[toff];
            ov4[o4] = tv4[toff];
        } else {
            ok4[o4] = uint4(0);
            ov4[o4] = uint4(0);
        }
    """
    return mx.fast.metal_kernel(
        name="qsa_pool_gather_direct_gpu_i8",
        input_names=[
            "pool",
            "scales",
            "page_to_slot",
            "selected_blocks",
            "tail_k_pad",
            "tail_v_pad",
            "limits",
        ],
        output_names=["out_k", "out_v"],
        source=src,
    )


@lru_cache(maxsize=None)
def _qsa_pool_gather_dynamic_gpu_bf16_kernel():
    # Dynamic GPU-direct gather using Rust-maintained global block_to_slot LUT
    src = r"""
        uint vec_d = thread_position_in_grid.x;
        uint bi    = thread_position_in_grid.y;
        uint ht    = thread_position_in_grid.z;
        uint k_cnt = threads_per_grid.y;
        uint h     = ht >> 2;
        uint tok   = ht & 3;

        int qb = selected_blocks[bi];
        int n_ssd_qsa  = limits[0];
        int n_comp_qsa = limits[1];
        uint b2s_len   = uint(limits[2]);
        uint tail_len  = uint(limits[3]);
        uint out_off   = ((h * k_cnt + bi) * 4 + tok) * VEC_D + vec_d;

        device uint4* ok4 = (device uint4*)out_k;
        device uint4* ov4 = (device uint4*)out_v;

        uint is_miss = 0u;
        if (qb >= 0 && qb < n_ssd_qsa) {
            uint pid      = uint(qb) >> 1;
            uint half_idx = uint(qb) & 1;
            uint gid      = layer_gids[pid];
            uint slot     = (gid < b2s_len) ? block_to_slot[gid] : 0xFFFFFFFFu;
            if (slot == 0xFFFFFFFFu) {
                is_miss = 1u;
                ok4[out_off] = uint4(0);
                ov4[out_off] = uint4(0);
            } else {
                const device uint4* p4 = (const device uint4*)pool;
                constexpr uint kv_stride = NUM_KV_HEADS * 8 * VEC_D;
                uint in_off = slot * (2 * kv_stride)
                            + h * (8 * VEC_D)
                            + half_idx * (4 * VEC_D)
                            + tok * VEC_D
                            + vec_d;
                ok4[out_off] = p4[in_off];
                ov4[out_off] = p4[in_off + kv_stride];
            }
        } else if (qb >= n_ssd_qsa && qb < n_comp_qsa) {
            uint t_tok = uint(qb - n_ssd_qsa) * 4 + tok;
            const device uint4* tk4 = (const device uint4*)tail_k_pad;
            const device uint4* tv4 = (const device uint4*)tail_v_pad;
            uint toff = (h * tail_len + t_tok) * VEC_D + vec_d;
            ok4[out_off] = tk4[toff];
            ov4[out_off] = tv4[toff];
        } else {
            ok4[out_off] = uint4(0);
            ov4[out_off] = uint4(0);
        }
        if (vec_d == 0 && ht == 0) {
            miss_mask[bi] = uchar(is_miss);
        }
    """
    return mx.fast.metal_kernel(
        name="qsa_pool_gather_dynamic_gpu_bf16",
        input_names=[
            "pool",
            "layer_gids",
            "block_to_slot",
            "selected_blocks",
            "tail_k_pad",
            "tail_v_pad",
            "limits",
        ],
        output_names=["out_k", "out_v", "miss_mask"],
        source=src,
    )


@lru_cache(maxsize=None)
def _qsa_index_score_fused_bf16_kernel():
    """Fused QSA indexer scoring directly on bfloat16 block keys: ReLU(q @ k.T) sum * inv_sqrt_d."""
    src = r"""
        uint lane = thread_position_in_threadgroup.x;
        uint bi   = thread_position_in_grid.y;
        uint s    = thread_position_in_grid.z;
        uint n_blk   = uint(params[0]);
        uint seq_len = uint(params[1]);

        const device float4* q4 = (const device float4*)q_in;
        const device uint2* k2  = (const device uint2*)k_in;

        float acc[N_HEADS];
        for (uint h = 0; h < N_HEADS; ++h) {
            acc[h] = 0.0f;
        }
        for (uint i = lane; i < VEC4; i += 32) {
            uint2 raw = k2[bi * VEC4 + i];
            ushort2 r0 = as_type<ushort2>(raw.x);
            ushort2 r1 = as_type<ushort2>(raw.y);
            float4 kf = float4(
                float(as_type<T_BF>(r0.x)),
                float(as_type<T_BF>(r0.y)),
                float(as_type<T_BF>(r1.x)),
                float(as_type<T_BF>(r1.y))
            );
            for (uint h = 0; h < N_HEADS; ++h) {
                float4 qf = q4[(h * seq_len + s) * VEC4 + i];
                acc[h] += dot(qf, kf);
            }
        }
        float total = 0.0f;
        for (uint h = 0; h < N_HEADS; ++h) {
            float v = simd_sum(acc[h]);
            total += (v > 0.0f) ? v : 0.0f;
        }
        if (lane == 0) {
            out[s * n_blk + bi] = total * inv_sqrt_d[0];
        }
    """
    return mx.fast.metal_kernel(
        name="qsa_index_score_fused_bf16",
        input_names=["q_in", "k_in", "params", "inv_sqrt_d"],
        output_names=["out"],
        source=src,
    )


@lru_cache(maxsize=None)
def _qsa_pool_gather_dynamic_gpu_i8_kernel():
    # Dynamic GPU-direct dequant-gather for int8 pool using global block_to_slot LUT
    src = r"""
        uint vec_d = thread_position_in_grid.x;
        uint bi    = thread_position_in_grid.y;
        uint ht    = thread_position_in_grid.z;
        uint k_cnt = threads_per_grid.y;
        uint h     = ht >> 2;
        uint tok   = ht & 3;

        int qb = selected_blocks[bi];
        int n_ssd_qsa  = limits[0];
        int n_comp_qsa = limits[1];
        uint b2s_len   = uint(limits[2]);
        uint tail_len  = uint(limits[3]);
        uint o4        = ((h * k_cnt + bi) * 4 + tok) * VEC_D8 + vec_d;
        device uint4* ok4 = (device uint4*)out_k;
        device uint4* ov4 = (device uint4*)out_v;

        uint is_miss = 0u;
        if (qb >= 0 && qb < n_ssd_qsa) {
            uint pid  = uint(qb) >> 2;
            uint qtr  = uint(qb) & 3;
            uint gid  = layer_gids[pid];
            uint slot = (gid < b2s_len) ? block_to_slot[gid] : 0xFFFFFFFFu;
            if (slot == 0xFFFFFFFFu) {
                is_miss = 1u;
                ok4[o4] = uint4(0);
                ov4[o4] = uint4(0);
            } else {
                const device uint2* p2 = (const device uint2*)pool;
                constexpr uint kv_stride2 = NUM_KV_HEADS * 16 * VEC_D8;
                uint in_off = slot * (2 * kv_stride2)
                            + h * (16 * VEC_D8)
                            + qtr * (4 * VEC_D8)
                            + tok * VEC_D8
                            + vec_d;
                uint tok16 = qtr * 4 + tok;
                uint grp   = vec_d >> GRP_SHIFT;
                uint s_k   = (((pid * (2 * NUM_KV_HEADS) + h) * 16 + tok16) * N_GROUPS + grp) * 2;
                uint s_v   = s_k + NUM_KV_HEADS * 16 * N_GROUPS * 2;
                const device uint* sc32 = (const device uint*)scales;
                uint skp = sc32[s_k >> 1];
                uint svp = sc32[s_v >> 1];
                float sk = float(as_type<T_OUT>(ushort(skp & 0xFFFFu)));
                float zk = float(as_type<T_OUT>(ushort(skp >> 16)));
                float sv = float(as_type<T_OUT>(ushort(svp & 0xFFFFu)));
                float zv = float(as_type<T_OUT>(ushort(svp >> 16)));
                uint2 rk = p2[in_off];
                uint2 rv = p2[in_off + kv_stride2];
                uchar4 k0 = as_type<uchar4>(rk.x), k1 = as_type<uchar4>(rk.y);
                uchar4 v0 = as_type<uchar4>(rv.x), v1 = as_type<uchar4>(rv.y);
                uint4 vk, vv;
                vk.x = uint(as_type<ushort>(static_cast<T_OUT>(float(k0[0]) * sk + zk)))
                     | (uint(as_type<ushort>(static_cast<T_OUT>(float(k0[1]) * sk + zk))) << 16);
                vk.y = uint(as_type<ushort>(static_cast<T_OUT>(float(k0[2]) * sk + zk)))
                     | (uint(as_type<ushort>(static_cast<T_OUT>(float(k0[3]) * sk + zk))) << 16);
                vk.z = uint(as_type<ushort>(static_cast<T_OUT>(float(k1[0]) * sk + zk)))
                     | (uint(as_type<ushort>(static_cast<T_OUT>(float(k1[1]) * sk + zk))) << 16);
                vk.w = uint(as_type<ushort>(static_cast<T_OUT>(float(k1[2]) * sk + zk)))
                     | (uint(as_type<ushort>(static_cast<T_OUT>(float(k1[3]) * sk + zk))) << 16);
                vv.x = uint(as_type<ushort>(static_cast<T_OUT>(float(v0[0]) * sv + zv)))
                     | (uint(as_type<ushort>(static_cast<T_OUT>(float(v0[1]) * sv + zv))) << 16);
                vv.y = uint(as_type<ushort>(static_cast<T_OUT>(float(v0[2]) * sv + zv)))
                     | (uint(as_type<ushort>(static_cast<T_OUT>(float(v0[3]) * sv + zv))) << 16);
                vv.z = uint(as_type<ushort>(static_cast<T_OUT>(float(v1[0]) * sv + zv)))
                     | (uint(as_type<ushort>(static_cast<T_OUT>(float(v1[1]) * sv + zv))) << 16);
                vv.w = uint(as_type<ushort>(static_cast<T_OUT>(float(v1[2]) * sv + zv)))
                     | (uint(as_type<ushort>(static_cast<T_OUT>(float(v1[3]) * sv + zv))) << 16);
                ok4[o4] = vk;
                ov4[o4] = vv;
            }
        } else if (qb >= n_ssd_qsa && qb < n_comp_qsa) {
            uint t_tok = uint(qb - n_ssd_qsa) * 4 + tok;
            const device uint4* tk4 = (const device uint4*)tail_k_pad;
            const device uint4* tv4 = (const device uint4*)tail_v_pad;
            uint toff = (h * tail_len + t_tok) * VEC_D8 + vec_d;
            ok4[o4] = tk4[toff];
            ov4[o4] = tv4[toff];
        } else {
            ok4[o4] = uint4(0);
            ov4[o4] = uint4(0);
        }
        if (vec_d == 0 && ht == 0) {
            miss_mask[bi] = uchar(is_miss);
        }
    """
    return mx.fast.metal_kernel(
        name="qsa_pool_gather_dynamic_gpu_i8",
        input_names=[
            "pool",
            "scales",
            "layer_gids",
            "block_to_slot",
            "selected_blocks",
            "tail_k_pad",
            "tail_v_pad",
            "limits",
        ],
        output_names=["out_k", "out_v", "miss_mask"],
        source=src,
    )


@lru_cache(maxsize=None)
def _qsa_index_score_fused_bf16_kernel():
    """Fused QSA indexer scoring directly on bfloat16 block keys: ReLU(q @ k.T) sum * inv_sqrt_d."""
    src = r"""
        uint lane = thread_position_in_threadgroup.x;
        uint bi   = thread_position_in_grid.y;
        uint s    = thread_position_in_grid.z;
        uint n_blk   = uint(params[0]);
        uint seq_len = uint(params[1]);

        const device float4* q4 = (const device float4*)q_in;
        const device uint2* k2  = (const device uint2*)k_in;

        float acc[N_HEADS];
        for (uint h = 0; h < N_HEADS; ++h) {
            acc[h] = 0.0f;
        }
        for (uint i = lane; i < VEC4; i += 32) {
            uint2 raw = k2[bi * VEC4 + i];
            ushort2 r0 = as_type<ushort2>(raw.x);
            ushort2 r1 = as_type<ushort2>(raw.y);
            float4 kf = float4(
                float(as_type<T_BF>(r0.x)),
                float(as_type<T_BF>(r0.y)),
                float(as_type<T_BF>(r1.x)),
                float(as_type<T_BF>(r1.y))
            );
            for (uint h = 0; h < N_HEADS; ++h) {
                float4 qf = q4[(h * seq_len + s) * VEC4 + i];
                acc[h] += dot(qf, kf);
            }
        }
        float total = 0.0f;
        for (uint h = 0; h < N_HEADS; ++h) {
            float v = simd_sum(acc[h]);
            total += (v > 0.0f) ? v : 0.0f;
        }
        if (lane == 0) {
            out[s * n_blk + bi] = total * inv_sqrt_d[0];
        }
    """
    return mx.fast.metal_kernel(
        name="qsa_index_score_fused_bf16",
        input_names=["q_in", "k_in", "params", "inv_sqrt_d"],
        output_names=["out"],
        source=src,
    )


@lru_cache(maxsize=None)
def _qsa_pool_dequant_blocks_i4_kernel():
    src = r"""
        uint vec_d = thread_position_in_grid.x;
        uint bi    = thread_position_in_grid.y;
        uint ht    = thread_position_in_grid.z;
        uint k_cnt = threads_per_grid.y;
        uint h     = ht >> 2;
        uint tok   = ht & 3;

        uint slot = slot_ids[bi];
        uint qtr  = qtr_ids[bi];
        uint pid  = page_ids[bi];

        const device uint* p32 = (const device uint*)pool;
        constexpr uint kv_stride32 = NUM_KV_HEADS * 32 * VEC_D8;
        uint in_off = slot * (2 * kv_stride32)
                    + h * (32 * VEC_D8)
                    + qtr * (4 * VEC_D8)
                    + tok * VEC_D8
                    + vec_d;

        uint tok32 = qtr * 4 + tok;
        uint grp   = vec_d >> GRP_SHIFT;
        uint s_k   = (((pid * (2 * NUM_KV_HEADS) + h) * 32 + tok32) * N_GROUPS + grp) * 2;
        uint s_v   = s_k + NUM_KV_HEADS * 32 * N_GROUPS * 2;
        const device uint* sc32 = (const device uint*)scales;
        uint skp = sc32[s_k >> 1];
        uint svp = sc32[s_v >> 1];
        float sk = float(as_type<T_OUT>(ushort(skp & 0xFFFFu)));
        float zk = float(as_type<T_OUT>(ushort(skp >> 16)));
        float sv = float(as_type<T_OUT>(ushort(svp & 0xFFFFu)));
        float zv = float(as_type<T_OUT>(ushort(svp >> 16)));

        uint rk = p32[in_off];
        uint rv = p32[in_off + kv_stride32];
        uint4 vk, vv;
        for (int j = 0; j < 4; ++j) {
            uint bk = (rk >> (8 * j)) & 0xFFu;
            uint bv = (rv >> (8 * j)) & 0xFFu;
            uint k_lo = uint(as_type<ushort>(static_cast<T_OUT>(float(bk & 0xFu) * sk + zk)));
            uint k_hi = uint(as_type<ushort>(static_cast<T_OUT>(float(bk >> 4) * sk + zk)));
            vk[j] = k_lo | (k_hi << 16);
            uint v_lo = uint(as_type<ushort>(static_cast<T_OUT>(float(bv & 0xFu) * sv + zv)));
            uint v_hi = uint(as_type<ushort>(static_cast<T_OUT>(float(bv >> 4) * sv + zv)));
            vv[j] = v_lo | (v_hi << 16);
        }
        device uint4* ok4 = (device uint4*)out_k;
        device uint4* ov4 = (device uint4*)out_v;
        uint o4 = ((h * k_cnt + bi) * 4 + tok) * VEC_D8 + vec_d;
        ok4[o4] = vk;
        ov4[o4] = vv;
    """
    return mx.fast.metal_kernel(
        name="qsa_pool_dequant_blocks_i4",
        input_names=["pool", "scales", "slot_ids", "qtr_ids", "page_ids"],
        output_names=["out_k", "out_v"],
        source=src,
    )


@lru_cache(maxsize=None)
def _qsa_pool_dequant_pages_i4_kernel():
    src = r"""
        uint vec_d = thread_position_in_grid.x;
        uint bi    = thread_position_in_grid.y;
        uint ht    = thread_position_in_grid.z;
        uint n_pg  = threads_per_grid.y;
        uint h     = ht >> 5;
        uint tok32 = ht & 31;

        uint slot = slot_ids[bi];
        const device uint* p32 = (const device uint*)pool;
        constexpr uint kv_stride32 = NUM_KV_HEADS * 32 * VEC_D8;
        uint in_off = slot * (2 * kv_stride32)
                    + h * (32 * VEC_D8)
                    + tok32 * VEC_D8
                    + vec_d;

        uint grp = vec_d >> GRP_SHIFT;
        uint s_k = (((bi * (2 * NUM_KV_HEADS) + h) * 32 + tok32) * N_GROUPS + grp) * 2;
        uint s_v = s_k + NUM_KV_HEADS * 32 * N_GROUPS * 2;
        const device uint* sc32 = (const device uint*)scales;
        uint skp = sc32[s_k >> 1];
        uint svp = sc32[s_v >> 1];
        float sk = float(as_type<T_OUT>(ushort(skp & 0xFFFFu)));
        float zk = float(as_type<T_OUT>(ushort(skp >> 16)));
        float sv = float(as_type<T_OUT>(ushort(svp & 0xFFFFu)));
        float zv = float(as_type<T_OUT>(ushort(svp >> 16)));

        uint rk = p32[in_off];
        uint rv = p32[in_off + kv_stride32];
        uint4 vk, vv;
        for (int j = 0; j < 4; ++j) {
            uint bk = (rk >> (8 * j)) & 0xFFu;
            uint bv = (rv >> (8 * j)) & 0xFFu;
            uint k_lo = uint(as_type<ushort>(static_cast<T_OUT>(float(bk & 0xFu) * sk + zk)));
            uint k_hi = uint(as_type<ushort>(static_cast<T_OUT>(float(bk >> 4) * sk + zk)));
            vk[j] = k_lo | (k_hi << 16);
            uint v_lo = uint(as_type<ushort>(static_cast<T_OUT>(float(bv & 0xFu) * sv + zv)));
            uint v_hi = uint(as_type<ushort>(static_cast<T_OUT>(float(bv >> 4) * sv + zv)));
            vv[j] = v_lo | (v_hi << 16);
        }
        device uint4* ok4 = (device uint4*)out_k;
        device uint4* ov4 = (device uint4*)out_v;
        uint o4 = ((h * n_pg + bi) * 32 + tok32) * VEC_D8 + vec_d;
        ok4[o4] = vk;
        ov4[o4] = vv;
    """
    return mx.fast.metal_kernel(
        name="qsa_pool_dequant_pages_i4",
        input_names=["pool", "scales", "slot_ids"],
        output_names=["out_k", "out_v"],
        source=src,
    )


@lru_cache(maxsize=None)
def _qsa_pool_gather_direct_gpu_i4_kernel():
    src = r"""
        uint vec_d = thread_position_in_grid.x;
        uint bi    = thread_position_in_grid.y;
        uint ht    = thread_position_in_grid.z;
        uint k_cnt = threads_per_grid.y;
        uint h     = ht >> 2;
        uint tok   = ht & 3;

        int qb = selected_blocks[bi];
        int n_ssd_qsa  = limits[0];
        int n_comp_qsa = limits[1];
        uint tail_len  = uint(limits[2]);
        uint o4        = ((h * k_cnt + bi) * 4 + tok) * VEC_D8 + vec_d;
        device uint4* ok4 = (device uint4*)out_k;
        device uint4* ov4 = (device uint4*)out_v;

        if (qb >= 0 && qb < n_ssd_qsa) {
            uint pid  = uint(qb) >> 3;
            uint qtr  = uint(qb) & 7;
            uint slot = page_to_slot[pid];
            const device uint* p32 = (const device uint*)pool;
            constexpr uint kv_stride32 = NUM_KV_HEADS * 32 * VEC_D8;
            uint in_off = slot * (2 * kv_stride32)
                        + h * (32 * VEC_D8)
                        + qtr * (4 * VEC_D8)
                        + tok * VEC_D8
                        + vec_d;
            uint tok32 = qtr * 4 + tok;
            uint grp   = vec_d >> GRP_SHIFT;
            uint s_k   = (((pid * (2 * NUM_KV_HEADS) + h) * 32 + tok32) * N_GROUPS + grp) * 2;
            uint s_v   = s_k + NUM_KV_HEADS * 32 * N_GROUPS * 2;
            const device uint* sc32 = (const device uint*)scales;
            uint skp = sc32[s_k >> 1];
            uint svp = sc32[s_v >> 1];
            float sk = float(as_type<T_OUT>(ushort(skp & 0xFFFFu)));
            float zk = float(as_type<T_OUT>(ushort(skp >> 16)));
            float sv = float(as_type<T_OUT>(ushort(svp & 0xFFFFu)));
            float zv = float(as_type<T_OUT>(ushort(svp >> 16)));
            uint rk = p32[in_off];
            uint rv = p32[in_off + kv_stride32];
            uint4 vk, vv;
            for (int j = 0; j < 4; ++j) {
                uint bk = (rk >> (8 * j)) & 0xFFu;
                uint bv = (rv >> (8 * j)) & 0xFFu;
                uint k_lo = uint(as_type<ushort>(static_cast<T_OUT>(float(bk & 0xFu) * sk + zk)));
                uint k_hi = uint(as_type<ushort>(static_cast<T_OUT>(float(bk >> 4) * sk + zk)));
                vk[j] = k_lo | (k_hi << 16);
                uint v_lo = uint(as_type<ushort>(static_cast<T_OUT>(float(bv & 0xFu) * sv + zv)));
                uint v_hi = uint(as_type<ushort>(static_cast<T_OUT>(float(bv >> 4) * sv + zv)));
                vv[j] = v_lo | (v_hi << 16);
            }
            ok4[o4] = vk;
            ov4[o4] = vv;
        } else if (qb >= n_ssd_qsa && qb < n_comp_qsa) {
            uint t_tok = uint(qb - n_ssd_qsa) * 4 + tok;
            const device uint4* tk4 = (const device uint4*)tail_k_pad;
            const device uint4* tv4 = (const device uint4*)tail_v_pad;
            uint toff = (h * tail_len + t_tok) * VEC_D8 + vec_d;
            ok4[o4] = tk4[toff];
            ov4[o4] = tv4[toff];
        } else {
            ok4[o4] = uint4(0);
            ov4[o4] = uint4(0);
        }
    """
    return mx.fast.metal_kernel(
        name="qsa_pool_gather_direct_gpu_i4",
        input_names=[
            "pool",
            "scales",
            "page_to_slot",
            "selected_blocks",
            "tail_k_pad",
            "tail_v_pad",
            "limits",
        ],
        output_names=["out_k", "out_v"],
        source=src,
    )


@lru_cache(maxsize=None)
def _qsa_pool_gather_dynamic_gpu_i4_kernel():
    src = r"""
        uint vec_d = thread_position_in_grid.x;
        uint bi    = thread_position_in_grid.y;
        uint ht    = thread_position_in_grid.z;
        uint k_cnt = threads_per_grid.y;
        uint h     = ht >> 2;
        uint tok   = ht & 3;

        int qb = selected_blocks[bi];
        int n_ssd_qsa  = limits[0];
        int n_comp_qsa = limits[1];
        uint b2s_len   = uint(limits[2]);
        uint tail_len  = uint(limits[3]);
        uint o4        = ((h * k_cnt + bi) * 4 + tok) * VEC_D8 + vec_d;
        device uint4* ok4 = (device uint4*)out_k;
        device uint4* ov4 = (device uint4*)out_v;

        uint is_miss = 0u;
        if (qb >= 0 && qb < n_ssd_qsa) {
            uint pid  = uint(qb) >> 3;
            uint qtr  = uint(qb) & 7;
            uint gid  = layer_gids[pid];
            uint slot = (gid < b2s_len) ? block_to_slot[gid] : 0xFFFFFFFFu;
            if (slot == 0xFFFFFFFFu) {
                is_miss = 1u;
                ok4[o4] = uint4(0);
                ov4[o4] = uint4(0);
            } else {
                const device uint* p32 = (const device uint*)pool;
                constexpr uint kv_stride32 = NUM_KV_HEADS * 32 * VEC_D8;
                uint in_off = slot * (2 * kv_stride32)
                            + h * (32 * VEC_D8)
                            + qtr * (4 * VEC_D8)
                            + tok * VEC_D8
                            + vec_d;
                uint tok32 = qtr * 4 + tok;
                uint grp   = vec_d >> GRP_SHIFT;
                uint s_k   = (((pid * (2 * NUM_KV_HEADS) + h) * 32 + tok32) * N_GROUPS + grp) * 2;
                uint s_v   = s_k + NUM_KV_HEADS * 32 * N_GROUPS * 2;
                const device uint* sc32 = (const device uint*)scales;
                uint skp = sc32[s_k >> 1];
                uint svp = sc32[s_v >> 1];
                float sk = float(as_type<T_OUT>(ushort(skp & 0xFFFFu)));
                float zk = float(as_type<T_OUT>(ushort(skp >> 16)));
                float sv = float(as_type<T_OUT>(ushort(svp & 0xFFFFu)));
                float zv = float(as_type<T_OUT>(ushort(svp >> 16)));
                uint rk = p32[in_off];
                uint rv = p32[in_off + kv_stride32];
                uint4 vk, vv;
                for (int j = 0; j < 4; ++j) {
                    uint bk = (rk >> (8 * j)) & 0xFFu;
                    uint bv = (rv >> (8 * j)) & 0xFFu;
                    uint k_lo = uint(as_type<ushort>(static_cast<T_OUT>(float(bk & 0xFu) * sk + zk)));
                    uint k_hi = uint(as_type<ushort>(static_cast<T_OUT>(float(bk >> 4) * sk + zk)));
                    vk[j] = k_lo | (k_hi << 16);
                    uint v_lo = uint(as_type<ushort>(static_cast<T_OUT>(float(bv & 0xFu) * sv + zv)));
                    uint v_hi = uint(as_type<ushort>(static_cast<T_OUT>(float(bv >> 4) * sv + zv)));
                    vv[j] = v_lo | (v_hi << 16);
                }
                ok4[o4] = vk;
                ov4[o4] = vv;
            }
        } else if (qb >= n_ssd_qsa && qb < n_comp_qsa) {
            uint t_tok = uint(qb - n_ssd_qsa) * 4 + tok;
            const device uint4* tk4 = (const device uint4*)tail_k_pad;
            const device uint4* tv4 = (const device uint4*)tail_v_pad;
            uint toff = (h * tail_len + t_tok) * VEC_D8 + vec_d;
            ok4[o4] = tk4[toff];
            ov4[o4] = tv4[toff];
        } else {
            ok4[o4] = uint4(0);
            ov4[o4] = uint4(0);
        }
        if (vec_d == 0 && ht == 0) {
            miss_mask[bi] = uchar(is_miss);
        }
    """
    return mx.fast.metal_kernel(
        name="qsa_pool_gather_dynamic_gpu_i4",
        input_names=[
            "pool",
            "scales",
            "layer_gids",
            "block_to_slot",
            "selected_blocks",
            "tail_k_pad",
            "tail_v_pad",
            "limits",
        ],
        output_names=["out_k", "out_v", "miss_mask"],
        source=src,
    )


@lru_cache(maxsize=None)
def _qsa_index_score_fused_bf16_kernel():
    """Fused QSA indexer scoring directly on bfloat16 block keys: ReLU(q @ k.T) sum * inv_sqrt_d."""
    src = r"""
        uint lane = thread_position_in_threadgroup.x;
        uint bi   = thread_position_in_grid.y;
        uint s    = thread_position_in_grid.z;
        uint n_blk   = uint(params[0]);
        uint seq_len = uint(params[1]);

        const device float4* q4 = (const device float4*)q_in;
        const device uint2* k2  = (const device uint2*)k_in;

        float acc[N_HEADS];
        for (uint h = 0; h < N_HEADS; ++h) {
            acc[h] = 0.0f;
        }
        for (uint i = lane; i < VEC4; i += 32) {
            uint2 raw = k2[bi * VEC4 + i];
            ushort2 r0 = as_type<ushort2>(raw.x);
            ushort2 r1 = as_type<ushort2>(raw.y);
            float4 kf = float4(
                float(as_type<T_BF>(r0.x)),
                float(as_type<T_BF>(r0.y)),
                float(as_type<T_BF>(r1.x)),
                float(as_type<T_BF>(r1.y))
            );
            for (uint h = 0; h < N_HEADS; ++h) {
                float4 qf = q4[(h * seq_len + s) * VEC4 + i];
                acc[h] += dot(qf, kf);
            }
        }
        float total = 0.0f;
        for (uint h = 0; h < N_HEADS; ++h) {
            float v = simd_sum(acc[h]);
            total += (v > 0.0f) ? v : 0.0f;
        }
        if (lane == 0) {
            out[s * n_blk + bi] = total * inv_sqrt_d[0];
        }
    """
    return mx.fast.metal_kernel(
        name="qsa_index_score_fused_bf16",
        input_names=["q_in", "k_in", "params", "inv_sqrt_d"],
        output_names=["out"],
        source=src,
    )


@dataclass
class MFlashSsdConfig:
    """Validated runtime configuration for MFlashKV-Mac SSD QSA KV offloading."""

    store_path: str | Path
    quant_bits: int = 16
    kv_group_size: int = 64
    compact_indexer: bool = True
    index_quant_bits: int = 16
    warm_writes: bool = True
    gpu_direct_hit: bool = False
    sparse_prefill: bool = True
    async_prefetch: bool = False
    ple_cache_rows: int = 65536
    hot_pool_mib: int = 128
    cache_slots: Optional[int] = None
    block_bytes: int = 16384
    max_disk_bytes: int = 8 * (1024**3)
    num_kv_heads: int = 2
    head_dim: int = 256

    def __post_init__(self) -> None:
        if self.quant_bits not in (4, 8, 16):
            raise ValueError(f"quant_bits must be 4, 8, or 16, got {self.quant_bits}")
        if self.index_quant_bits not in (8, 16):
            raise ValueError(f"index_quant_bits must be 8 or 16, got {self.index_quant_bits}")
        if self.quant_bits in (4, 8):
            if (
                self.kv_group_size < 8
                or (self.kv_group_size & (self.kv_group_size - 1)) != 0
                or (self.head_dim % self.kv_group_size) != 0
            ):
                raise ValueError(
                    f"quant_bits={self.quant_bits} requires power-of-2 kv_group_size >= 8 dividing head_dim={self.head_dim}, got {self.kv_group_size}"
                )
        if self.gpu_direct_hit and not self.warm_writes:
            raise ValueError("gpu_direct_hit=True requires warm_writes=True")
        if self.ple_cache_rows < 0:
            raise ValueError(f"ple_cache_rows must be >= 0, got {self.ple_cache_rows}")
        if self.block_bytes <= 0 or (self.block_bytes % 16384) != 0:
            raise ValueError(f"block_bytes must be a positive multiple of 16384, got {self.block_bytes}")
        if self.hot_pool_mib <= 0 and self.cache_slots is None:
            raise ValueError(f"hot_pool_mib must be > 0, got {self.hot_pool_mib}")
        if self.resolved_cache_slots < 4:
            raise ValueError(f"resolved_cache_slots must be >= 4, got {self.resolved_cache_slots}")
        if self.max_disk_bytes <= self.block_bytes:
            raise ValueError(
                f"max_disk_bytes ({self.max_disk_bytes}) must exceed block_bytes ({self.block_bytes})"
            )

    @property
    def resolved_cache_slots(self) -> int:
        if self.cache_slots is not None:
            return int(self.cache_slots)
        return (int(self.hot_pool_mib) * 1024 * 1024) // int(self.block_bytes)

    @classmethod
    def exact(
        cls,
        store_path: str | Path,
        *,
        hot_pool_mib: int = 128,
        max_disk_bytes: int = 8 * (1024**3),
        gpu_direct_hit: bool = True,
        sparse_prefill: bool = True,
        async_prefetch: bool = True,
        ple_cache_rows: int = 65536,
        compact_indexer: bool = True,
        index_quant_bits: int = 16,
    ) -> "MFlashSsdConfig":
        """Bit-exact bfloat16 SSD KV preset (`quant_bits=16, warm_writes=True, gpu_direct_hit=True`)."""
        return cls(
            store_path=store_path,
            quant_bits=16,
            compact_indexer=compact_indexer,
            index_quant_bits=index_quant_bits,
            warm_writes=True,
            gpu_direct_hit=gpu_direct_hit,
            sparse_prefill=sparse_prefill,
            async_prefetch=async_prefetch,
            ple_cache_rows=ple_cache_rows,
            hot_pool_mib=hot_pool_mib,
            max_disk_bytes=max_disk_bytes,
        )

    @classmethod
    def int8_fast(
        cls,
        store_path: str | Path,
        *,
        hot_pool_mib: int = 128,
        max_disk_bytes: int = 8 * (1024**3),
        kv_group_size: int = 32,
        gpu_direct_hit: bool = True,
        sparse_prefill: bool = True,
        async_prefetch: bool = True,
        ple_cache_rows: int = 65536,
        compact_indexer: bool = True,
        index_quant_bits: int = 16,
    ) -> "MFlashSsdConfig":
        """Near-bit-exact 2x-capacity group-wise uint8 preset (`quant_bits=8, kv_group_size=32`)."""
        return cls(
            store_path=store_path,
            quant_bits=8,
            kv_group_size=kv_group_size,
            compact_indexer=compact_indexer,
            index_quant_bits=index_quant_bits,
            warm_writes=True,
            gpu_direct_hit=gpu_direct_hit,
            sparse_prefill=sparse_prefill,
            async_prefetch=async_prefetch,
            ple_cache_rows=ple_cache_rows,
            hot_pool_mib=hot_pool_mib,
            max_disk_bytes=max_disk_bytes,
        )

    @classmethod
    def int4_turbo(
        cls,
        store_path: str | Path,
        *,
        hot_pool_mib: int = 128,
        max_disk_bytes: int = 8 * (1024**3),
        kv_group_size: int = 64,
        gpu_direct_hit: bool = True,
        sparse_prefill: bool = True,
        async_prefetch: bool = True,
        ple_cache_rows: int = 65536,
        compact_indexer: bool = True,
        index_quant_bits: int = 16,
    ) -> "MFlashSsdConfig":
        """4x SSD/hot-pool capacity 4-bit preset (`quant_bits=4, warm_writes=True, gpu_direct_hit=True`)."""
        return cls(
            store_path=store_path,
            quant_bits=4,
            kv_group_size=kv_group_size,
            compact_indexer=compact_indexer,
            index_quant_bits=index_quant_bits,
            warm_writes=True,
            gpu_direct_hit=gpu_direct_hit,
            sparse_prefill=sparse_prefill,
            async_prefetch=async_prefetch,
            ple_cache_rows=ple_cache_rows,
            hot_pool_mib=hot_pool_mib,
            max_disk_bytes=max_disk_bytes,
        )


def open_mlx_zero_copy_engine(
    path: str | Path | None = None,
    block_bytes: int = 16384,
    cache_slots: int = 8192,
    max_disk_bytes: int = 2 * 1024 * 1024 * 1024,
    num_kv_heads: int = 2,
    head_dim: int = 256,
    quant_bits: int = 16,
    *,
    config: Optional[MFlashSsdConfig] = None,
) -> MFlashKvEngine:
    """Open MFlashKvEngine directly over an MLX unified buffer so SSD reads land zero-copy in GPU RAM."""
    if config is not None:
        path = config.store_path
        block_bytes = config.block_bytes
        cache_slots = config.resolved_cache_slots
        max_disk_bytes = config.max_disk_bytes
        num_kv_heads = config.num_kv_heads
        head_dim = config.head_dim
        quant_bits = config.quant_bits
    elif path is None:
        raise ValueError("Either path or config must be provided")

    if quant_bits not in (4, 8, 16):
        raise ValueError(f"Unsupported quant_bits={quant_bits}; expected 4, 8, or 16")
    qsa_per_page = {16: 2, 8: 4, 4: 8}[quant_bits]
    tokens_per_page = qsa_per_page * QSA_BLOCK_TOKENS
    packed_dim = head_dim // 2 if quant_bits == 4 else head_dim
    elem_bytes = 2 if quant_bits == 16 else 1
    expected = 2 * num_kv_heads * tokens_per_page * packed_dim * elem_bytes
    if block_bytes != expected:
        raise ValueError(f"block_bytes={block_bytes} != expected {expected}")

    pool_dtype = mx.uint16 if quant_bits == 16 else mx.uint8
    pool_arr = mx.zeros(
        (cache_slots, 2, num_kv_heads, qsa_per_page, QSA_BLOCK_TOKENS, packed_dim), dtype=pool_dtype
    )
    mx.eval(pool_arr)
    mv = memoryview(pool_arr)
    np_view = np.asarray(mv)
    if mv.readonly or not np_view.flags["C_CONTIGUOUS"]:
        raise RuntimeError("MLX pool memoryview is not writable/C-contiguous")

    engine = MFlashKvEngine(
        path,
        block_bytes=block_bytes,
        cache_slots=cache_slots,
        max_disk_bytes=max_disk_bytes,
        external_pool_addr=int(np_view.ctypes.data),
        external_pool_bytes=int(np_view.nbytes),
        external_pool_owner=(pool_arr, mv, np_view),
    )
    engine.mlx_pool = pool_arr.view(mx.bfloat16) if quant_bits == 16 else pool_arr
    engine.mlx_pool_quant_bits = quant_bits
    engine.zero_copy_gpu = True
    engine._pending_gpu_gather = None
    engine._pending_gpu_gather_ring = [None, None]
    engine._gather_ring_idx = 0

    max_cap = int(engine.stats()["max_capacity_blocks"])
    max_b2s = max(1, min(max_cap, 524288))
    b2s_arr = mx.full((max_b2s,), 0xFFFFFFFF, dtype=mx.uint32)
    mx.eval(b2s_arr)
    b2s_mv = memoryview(b2s_arr)
    b2s_np = np.asarray(b2s_mv)
    if b2s_mv.readonly or not b2s_np.flags["C_CONTIGUOUS"]:
        raise RuntimeError("MLX b2s buffer is not writable/C-contiguous")
    engine.attach_block_to_slot(int(b2s_np.ctypes.data), int(max_b2s))
    engine.mlx_block_to_slot = b2s_arr
    engine._b2s_owner = (b2s_arr, b2s_mv, b2s_np)
    engine._b2s_len = max_b2s
    engine._in_optimistic_pass = False
    engine._optimistic_ready = False
    engine._optimistic_miss_flags = []
    engine._step_ssd_misses = 0
    engine.optimistic_decode_hits = 0
    engine.optimistic_decode_rollbacks = 0
    return engine


# =============================================================================
# Drop-in MFlashSsdQsaCache
# =============================================================================


class MFlashSsdQsaCache(_BaseCache):
    """Drop-in QSA KV cache storing completed 16 KiB pages (8 bf16 or 16 int8 tokens) on SSD."""

    memory_profile = _qsa_memory_profile
    preserve_auxiliary_kv_state = True
    step = 8

    def __init__(
        self,
        engine: MFlashKvEngine,
        layer_idx: int,
        num_kv_heads: int = 2,
        head_dim: int = 256,
        *,
        quant_bits: int = 16,
        kv_group_size: int = 64,
        warm_writes: bool = True,
        gpu_direct_hit: bool = False,
        sparse_prefill: bool = True,
        async_prefetch: bool = False,
        compact_indexer: bool = True,
        index_quant_bits: int = 16,
    ) -> None:
        if quant_bits not in (4, 8, 16):
            raise ValueError(f"quant_bits must be 4, 8, or 16, got {quant_bits}")
        if index_quant_bits not in (8, 16):
            raise ValueError(f"index_quant_bits must be 8 or 16, got {index_quant_bits}")
        if quant_bits in (4, 8) and (
            kv_group_size < 8
            or (kv_group_size & (kv_group_size - 1)) != 0
            or (head_dim % kv_group_size) != 0
        ):
            raise ValueError(
                f"quant_bits={quant_bits} requires power-of-2 kv_group_size >= 8 dividing head_dim={head_dim}, got {kv_group_size}"
            )
        pool_qb = getattr(engine, "mlx_pool_quant_bits", None)
        if pool_qb is not None and pool_qb != quant_bits:
            raise ValueError(
                f"Engine zero-copy pool has quant_bits={pool_qb}, cache requested {quant_bits}"
            )
        if gpu_direct_hit and not warm_writes:
            raise ValueError("gpu_direct_hit=True requires warm_writes=True")

        self.engine = engine
        self.layer_idx = layer_idx
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.quant_bits = quant_bits
        self.kv_group_size = kv_group_size
        self._kv_n_groups = max(1, head_dim // kv_group_size)
        self._kv_grp_shift = max(0, (kv_group_size // 8).bit_length() - 1)
        self.warm_writes = warm_writes
        self.gpu_direct_hit = gpu_direct_hit
        self.sparse_prefill = sparse_prefill
        self.async_prefetch = async_prefetch
        self._next_qsa_cache: Optional["MFlashSsdQsaCache"] = None
        self._last_decode_raw: Optional[np.ndarray] = None
        self._last_decode_gids: Optional[np.ndarray] = None
        self._zero_tail = mx.zeros((1, num_kv_heads, 1, head_dim), dtype=mx.bfloat16)

        self.qsa_per_page = {16: 2, 8: 4, 4: 8}[quant_bits]
        self.qsa_shift = {16: 1, 8: 2, 4: 3}[quant_bits]
        self.qsa_mask = self.qsa_per_page - 1
        self.tokens_per_page = self.qsa_per_page * QSA_BLOCK_TOKENS
        packed_dim = head_dim // 2 if quant_bits == 4 else head_dim
        elem_bytes = 2 if quant_bits == 16 else 1
        expected_page_bytes = 2 * num_kv_heads * self.tokens_per_page * packed_dim * elem_bytes
        if expected_page_bytes != engine.block_bytes:
            raise ValueError(
                f"Page size mismatch: KV page needs {expected_page_bytes} bytes, "
                f"engine block_bytes={engine.block_bytes}"
            )

        self.offset: int = 0
        self.ssd_pages: list[int] = []
        self._ssd_pages_buf = np.empty(1024, dtype=np.uint64)
        self._ssd_page_count: int = 0
        self.tail_k: Optional[mx.array] = None  # (1, num_kv_heads, <tokens_per_page, head_dim) bfloat16
        self.tail_v: Optional[mx.array] = None

        # Compact per-(page, kv, head, tok) symmetric scales in RAM for quant_bits=8
        self._scales_mx: Optional[mx.array] = None  # (n_pages, 2, H_kv, 4, 4) bfloat16

        # Mapping layer_page_idx -> hot pool slot for #4b gpu_direct_hit
        self._page_to_slot_list: list[int] = []
        self._page_to_slot_mx: Optional[mx.array] = None

        # QSA indexer state (compact tail + optional 8-bit 2-tier block summaries)
        self.compact_indexer: bool = bool(compact_indexer)
        self.index_quant_bits: int = int(index_quant_bits)
        self.index_keys: Optional[mx.array] = None
        self.index_position_ids: Optional[mx.array] = None
        self.index_block_keys: Optional[mx.array] = None
        self.index_block_ratio: Optional[int] = None
        self._index_total_len: int = 0
        self._index_tail_start: int = 0
        self._index_raw_tail: Optional[mx.array] = None
        self._index_pos_tail: Optional[mx.array] = None
        self._idx_comm_count: int = 0
        self._idx_comm_bf16: Optional[mx.array] = None
        self._idx_comm_q: Optional[mx.array] = None
        self._idx_comm_scales: Optional[mx.array] = None
        self._idx_comm_biases: Optional[mx.array] = None
        self._idx_blk_stage: Optional[mx.array] = None

        # Instrumentation counters & speculative transaction state
        self.sparse_decode_calls: int = 0
        self.sparse_prefill_calls: int = 0
        self.dense_calls: int = 0
        self.gpu_direct_decode_calls: int = 0
        self.dynamic_gpu_gather_calls: int = 0
        self._ssd_pages_mx: Optional[mx.array] = None
        self._max_ssd_gid: int = -1
        self._spec_gen: int = 0
        self._spec_active: bool = False
        self._spec_start_offset: int = 0
        self._spec_length: int = 0

    def _refresh_ssd_pages_mx(self) -> None:
        if self._ssd_page_count > 0:
            view = self._ssd_pages_buf[: self._ssd_page_count]
            self._ssd_pages_mx = mx.array(view, dtype=mx.uint32)
            self._max_ssd_gid = int(view.max())
        else:
            self._ssd_pages_mx = None
            self._max_ssd_gid = -1

    def _sync_pages_buf_append(self, new_blk_ids: list[int]) -> None:
        self.ssd_pages.extend(new_blk_ids)
        need = self._ssd_page_count + len(new_blk_ids)
        if need > self._ssd_pages_buf.size:
            new_cap = max(need, self._ssd_pages_buf.size * 2)
            grown = np.empty(new_cap, dtype=np.uint64)
            if self._ssd_page_count > 0:
                grown[: self._ssd_page_count] = self._ssd_pages_buf[: self._ssd_page_count]
            self._ssd_pages_buf = grown
        self._ssd_pages_buf[self._ssd_page_count : need] = new_blk_ids
        self._ssd_page_count = need
        self._refresh_ssd_pages_mx()

    def _sync_pages_buf_truncate(self, keep_pages: int) -> None:
        self.ssd_pages = self.ssd_pages[:keep_pages]
        self._ssd_page_count = keep_pages
        if self._scales_mx is not None:
            self._scales_mx = self._scales_mx[:keep_pages] if keep_pages > 0 else None
        if keep_pages < len(self._page_to_slot_list):
            self._page_to_slot_list = self._page_to_slot_list[:keep_pages]
            self._page_to_slot_mx = (
                mx.array(self._page_to_slot_list, dtype=mx.uint32) if keep_pages > 0 else None
            )
        self._refresh_ssd_pages_mx()

    def _sync_pages_buf_set(self, pages: list[int]) -> None:
        self.ssd_pages = list(pages)
        n = len(self.ssd_pages)
        if n > self._ssd_pages_buf.size:
            self._ssd_pages_buf = np.empty(max(1024, n), dtype=np.uint64)
        if n > 0:
            self._ssd_pages_buf[:n] = self.ssd_pages
        self._ssd_page_count = n
        self._page_to_slot_list = []
        self._page_to_slot_mx = None
        self._refresh_ssd_pages_mx()

    def _drain_pending_gpu_gather(self, drain_all: bool = False) -> None:
        ring = getattr(self.engine, "_pending_gpu_gather_ring", None)
        if ring is not None:
            if drain_all or self.engine.cache_slots < 256:
                for i in range(len(ring)):
                    item = ring[i]
                    if item is not None:
                        mx.eval(*item)
                        ring[i] = None
            else:
                idx = int(getattr(self.engine, "_gather_ring_idx", 0))
                item = ring[idx]
                if item is not None:
                    mx.eval(*item)
                    ring[idx] = None
        pending = getattr(self.engine, "_pending_gpu_gather", None)
        if pending is not None:
            mx.eval(*pending)
            self.engine._pending_gpu_gather = None

    def _record_gpu_gather(self, ok: mx.array, ov: mx.array) -> None:
        ring = getattr(self.engine, "_pending_gpu_gather_ring", None)
        if ring is not None and self.engine.cache_slots >= 256:
            idx = int(getattr(self.engine, "_gather_ring_idx", 0))
            if ring[idx] is not None:
                mx.eval(*ring[idx])
            ring[idx] = (ok, ov)
            self.engine._gather_ring_idx = (idx + 1) & 1
        else:
            self.engine._pending_gpu_gather = (ok, ov)

    def _wave_cap(self) -> int:
        div = 3 if self.engine.cache_slots >= 256 else 2
        return max(1, (self.engine.cache_slots - 2) // div)

    @property
    def state(self) -> list[mx.array]:
        return [
            x
            for x in (
                self.tail_k,
                self.tail_v,
                self.index_keys,
                self.index_position_ids,
                self.index_block_keys,
                self._index_raw_tail,
                self._index_pos_tail,
                self._idx_comm_bf16,
                self._idx_comm_q,
                self._idx_comm_scales,
                self._idx_comm_biases,
                self._idx_blk_stage,
            )
            if x is not None
        ]

    def _pool_bf16_or_i8(self) -> Optional[mx.array]:
        return getattr(self.engine, "mlx_pool", getattr(self.engine, "mlx_pool_bf16", None))

    def _idx_total_blk_count(self) -> int:
        st = 0 if self._idx_blk_stage is None else int(self._idx_blk_stage.shape[2])
        return self._idx_comm_count + st

    def append_compact_indexer_raw(
        self, raw_keys: mx.array, position_ids: mx.array
    ) -> tuple[int, int, mx.array, mx.array]:
        if self._index_raw_tail is None:
            self._index_raw_tail = raw_keys
            self._index_pos_tail = position_ids
        else:
            self._index_raw_tail = mx.concatenate([self._index_raw_tail, raw_keys], axis=1)
            self._index_pos_tail = _append_indexer_positions(
                self._index_pos_tail, position_ids
            )
        self._index_total_len += int(raw_keys.shape[1])
        return (
            self._index_total_len,
            self._index_tail_start,
            self._index_raw_tail,
            self._index_pos_tail,
        )

    def _flush_compact_index_stage(self) -> None:
        st = self._idx_blk_stage
        if st is None:
            return
        n_st = int(st.shape[2])
        if n_st == 0:
            self._idx_blk_stage = None
            return
        if self.index_quant_bits == 16:
            self._idx_comm_bf16 = (
                st
                if self._idx_comm_bf16 is None
                else mx.concatenate([self._idx_comm_bf16, st], axis=2)
            )
        else:
            fq, fs, fb = mx.quantize(st[0, 0].astype(mx.bfloat16), group_size=64, bits=8)
            if self._idx_comm_q is None:
                self._idx_comm_q = fq
                self._idx_comm_scales = fs
                self._idx_comm_biases = fb
            else:
                self._idx_comm_q = mx.concatenate([self._idx_comm_q, fq], axis=0)
                self._idx_comm_scales = mx.concatenate([self._idx_comm_scales, fs], axis=0)
                self._idx_comm_biases = mx.concatenate([self._idx_comm_biases, fb], axis=0)
        self._idx_blk_stage = None
        self._idx_comm_count += n_st

    def append_compact_index_blocks(
        self, new_blocks: Optional[mx.array], ratio: int, keep_tail_tokens: int = 64
    ) -> None:
        if self.index_block_ratio != ratio:
            self.clear_index_blocks()
            self.index_block_ratio = ratio
        if new_blocks is not None and int(new_blocks.shape[2]) > 0:
            self._idx_blk_stage = (
                new_blocks
                if self._idx_blk_stage is None
                else mx.concatenate([self._idx_blk_stage, new_blocks], axis=2)
            )
            if not self._spec_active and int(self._idx_blk_stage.shape[2]) >= 256:
                self._flush_compact_index_stage()
        total_blk = self._idx_total_blk_count()
        folded_end = total_blk * ratio
        target_start = min(
            folded_end,
            max(self._index_tail_start, self._index_total_len - keep_tail_tokens),
        )
        drop = target_start - self._index_tail_start
        if drop > 0 and self._index_raw_tail is not None:
            if drop >= int(self._index_raw_tail.shape[1]):
                self._index_raw_tail = None
                self._index_pos_tail = None
            else:
                self._index_raw_tail = mx.contiguous(self._index_raw_tail[:, drop:])
                self._index_pos_tail = mx.contiguous(self._index_pos_tail[..., drop:])
            self._index_tail_start += drop

    def score_compact_index_blocks(self, query: mx.array, n_blocks: int) -> mx.array:
        if n_blocks <= 0:
            return mx.zeros((1, query.shape[1], query.shape[2], 0), dtype=mx.float32)
        parts: list[mx.array] = []
        q_f32: Optional[mx.array] = None
        if self._idx_comm_count > 0:
            if self.index_quant_bits == 16:
                assert self._idx_comm_bf16 is not None
                q_f32 = query if query.dtype == mx.float32 else query.astype(mx.float32)
                parts.append(
                    q_f32 @ self._idx_comm_bf16.astype(mx.float32).transpose(0, 1, 3, 2)
                )
            else:
                assert (
                    self._idx_comm_q is not None
                    and self._idx_comm_scales is not None
                    and self._idx_comm_biases is not None
                )
                q_bf = query if query.dtype == mx.bfloat16 else query.astype(mx.bfloat16)
                sc = mx.quantized_matmul(
                    q_bf,
                    self._idx_comm_q,
                    self._idx_comm_scales,
                    self._idx_comm_biases,
                    transpose=True,
                    group_size=64,
                    bits=8,
                )
                parts.append(sc.astype(mx.float32))
        if self._idx_blk_stage is not None and int(self._idx_blk_stage.shape[2]) > 0:
            if q_f32 is None:
                q_f32 = query if query.dtype == mx.float32 else query.astype(mx.float32)
            parts.append(
                q_f32 @ self._idx_blk_stage.astype(mx.float32).transpose(0, 1, 3, 2)
            )
        if not parts:
            return mx.zeros((1, query.shape[1], query.shape[2], 0), dtype=mx.float32)
        scores = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=-1)
        if int(scores.shape[-1]) > n_blocks:
            scores = scores[..., :n_blocks]
        return scores

    def score_compact_index_blocks_fused(
        self, query: mx.array, n_blocks: int, head_dim: int
    ) -> mx.array:
        """Exact float32 ReLU+head-sum indexer scoring over bfloat16 block keys via fused Metal kernel."""
        seq_len = int(query.shape[2])
        is_bf16 = (self._idx_comm_bf16 is None or self._idx_comm_bf16.dtype == mx.bfloat16) and (
            self._idx_blk_stage is None or self._idx_blk_stage.dtype == mx.bfloat16
        )
        if (
            self.index_quant_bits == 16
            and is_bf16
            and n_blocks > 0
            and seq_len <= 8
            and head_dim % 4 == 0
        ):
            n_heads = int(query.shape[1])
            vec4 = head_dim // 4
            q_f32 = mx.contiguous(query if query.dtype == mx.float32 else query.astype(mx.float32))
            inv_sqrt_d = mx.array([head_dim**-0.5], dtype=mx.float32)
            tpl = [("T_BF", mx.bfloat16), ("N_HEADS", n_heads), ("VEC4", vec4)]
            parts: list[mx.array] = []
            if self._idx_comm_count > 0 and self._idx_comm_bf16 is not None:
                n_c = int(self._idx_comm_bf16.shape[2])
                params_c = mx.array([n_c, seq_len], dtype=mx.int32)
                (sc_c,) = _qsa_index_score_fused_bf16_kernel()(
                    inputs=[q_f32, mx.contiguous(self._idx_comm_bf16), params_c, inv_sqrt_d],
                    template=tpl,
                    grid=(32, n_c, seq_len),
                    threadgroup=(32, 1, 1),
                    output_shapes=[(1, seq_len, n_c)],
                    output_dtypes=[mx.float32],
                )
                parts.append(sc_c)
            if self._idx_blk_stage is not None and int(self._idx_blk_stage.shape[2]) > 0:
                n_s = int(self._idx_blk_stage.shape[2])
                params_s = mx.array([n_s, seq_len], dtype=mx.int32)
                (sc_s,) = _qsa_index_score_fused_bf16_kernel()(
                    inputs=[q_f32, mx.contiguous(self._idx_blk_stage), params_s, inv_sqrt_d],
                    template=tpl,
                    grid=(32, n_s, seq_len),
                    threadgroup=(32, 1, 1),
                    output_shapes=[(1, seq_len, n_s)],
                    output_dtypes=[mx.float32],
                )
                parts.append(sc_s)
            if not parts:
                return mx.zeros((1, seq_len, 0), dtype=mx.float32)
            scores = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=-1)
            return scores[..., :n_blocks] if int(scores.shape[-1]) > n_blocks else scores

        raw = self.score_compact_index_blocks(query, n_blocks)
        return mx.sum(mx.maximum(raw, 0), axis=1) / math.sqrt(head_dim)

    def update_indexer(self, keys: mx.array, position_ids: mx.array):
        if self.index_keys is None:
            self.index_keys = keys
            self.index_position_ids = position_ids
        else:
            self.index_keys = mx.concatenate([self.index_keys, keys], axis=1)
            self.index_position_ids = _append_indexer_positions(
                self.index_position_ids, position_ids
            )
        return self.index_keys, self.index_position_ids

    def clear_index_blocks(self):
        self.index_block_keys = None
        self.index_block_ratio = None
        self._idx_comm_count = 0
        self._idx_comm_bf16 = None
        self._idx_comm_q = None
        self._idx_comm_scales = None
        self._idx_comm_biases = None
        self._idx_blk_stage = None

    def empty(self) -> bool:
        return self.offset == 0

    def size(self) -> int:
        return self.offset

    def is_trimmable(self) -> bool:
        return True

    def trim(self, n: int) -> int:
        self._drain_pending_gpu_gather(drain_all=True)
        n = min(self.offset, n)
        new_offset = self.offset - n
        keep_pages = new_offset // self.tokens_per_page
        rem = new_offset % self.tokens_per_page
        if keep_pages < len(self.ssd_pages):
            if rem > 0:
                k_blk, v_blk = self._fetch_ssd_pages([keep_pages])
                self.tail_k = k_blk[..., :rem, :]
                self.tail_v = v_blk[..., :rem, :]
            else:
                self.tail_k = None
                self.tail_v = None
            freed = self.ssd_pages[keep_pages:]
            self.engine.free_blocks(freed)
            self._sync_pages_buf_truncate(keep_pages)
            self._last_decode_raw = None
            self._last_decode_gids = None
        elif self.tail_k is not None:
            tail_rem = new_offset - len(self.ssd_pages) * self.tokens_per_page
            self.tail_k = mx.contiguous(self.tail_k[..., :tail_rem, :]) if tail_rem > 0 else None
            self.tail_v = mx.contiguous(self.tail_v[..., :tail_rem, :]) if tail_rem > 0 else None
        self.offset = new_offset
        if self.compact_indexer:
            ratio = self.index_block_ratio or QSA_BLOCK_TOKENS
            total_blk = self._idx_total_blk_count()
            new_blk = min(total_blk, self.offset // ratio)
            if new_blk < self._idx_comm_count:
                self._idx_blk_stage = None
                if new_blk == 0:
                    self._idx_comm_count = 0
                    self._idx_comm_bf16 = None
                    self._idx_comm_q = None
                    self._idx_comm_scales = None
                    self._idx_comm_biases = None
                else:
                    if self._idx_comm_bf16 is not None:
                        self._idx_comm_bf16 = mx.contiguous(self._idx_comm_bf16[:, :, :new_blk, :])
                    if self._idx_comm_q is not None:
                        self._idx_comm_q = mx.contiguous(self._idx_comm_q[:new_blk])
                        self._idx_comm_scales = mx.contiguous(self._idx_comm_scales[:new_blk])
                        self._idx_comm_biases = mx.contiguous(self._idx_comm_biases[:new_blk])
                    self._idx_comm_count = new_blk
            elif new_blk == self._idx_comm_count:
                self._idx_blk_stage = None
            elif self._idx_blk_stage is not None and new_blk < total_blk:
                keep_st = new_blk - self._idx_comm_count
                self._idx_blk_stage = mx.contiguous(self._idx_blk_stage[:, :, :keep_st, :])

            if self._index_raw_tail is not None:
                if self.offset > self._index_tail_start:
                    keep_t = self.offset - self._index_tail_start
                    self._index_raw_tail = mx.contiguous(self._index_raw_tail[:, :keep_t])
                    self._index_pos_tail = mx.contiguous(self._index_pos_tail[..., :keep_t])
                    self._index_total_len = self.offset
                else:
                    rem_tok = self.offset - new_blk * ratio
                    if rem_tok > 0:
                        self._index_raw_tail = mx.zeros(
                            (1, rem_tok, self._index_raw_tail.shape[-1]),
                            dtype=self._index_raw_tail.dtype,
                        )
                        p_shape = (*self._index_pos_tail.shape[:-1], rem_tok)
                        self._index_pos_tail = mx.zeros(p_shape, dtype=self._index_pos_tail.dtype)
                        self._index_tail_start = new_blk * ratio
                        self._index_total_len = self.offset
                    else:
                        self._index_raw_tail = None
                        self._index_pos_tail = None
                        self._index_tail_start = new_blk * ratio
                        self._index_total_len = new_blk * ratio
            else:
                self._index_tail_start = min(self._index_tail_start, new_blk * ratio)
                self._index_total_len = min(self._index_total_len, self.offset)
        elif self.index_keys is not None:
            self.index_keys = self.index_keys[:, : self.offset]
            self.index_position_ids = self.index_position_ids[..., : self.offset]
            self.clear_index_blocks()
        else:
            self.clear_index_blocks()
        return n

    def make_mask(self, *args, **kwargs):
        return create_attention_mask(*args, offset=self.offset, **kwargs)

    @property
    def nbytes(self) -> int:
        total = 0
        if self.tail_k is not None:
            total += self.tail_k.nbytes + self.tail_v.nbytes
        if self._scales_mx is not None:
            total += self._scales_mx.nbytes
        if self.index_keys is not None:
            total += self.index_keys.nbytes + self.index_position_ids.nbytes
        if self.index_block_keys is not None:
            total += self.index_block_keys.nbytes
        for arr in (
            self._index_raw_tail,
            self._index_pos_tail,
            self._idx_comm_bf16,
            self._idx_comm_q,
            self._idx_comm_scales,
            self._idx_comm_biases,
            self._idx_blk_stage,
        ):
            if arr is not None:
                total += arr.nbytes
        return total

    def ssd_bytes(self) -> int:
        return len(self.ssd_pages) * self.engine.block_bytes

    def _pack_full_pages(
        self, cur_k: mx.array, cur_v: mx.array, n_full_pages: int
    ) -> tuple[mx.array, Optional[mx.array]]:
        flush_tokens = n_full_pages * self.tokens_per_page
        if self.quant_bits == 16:
            fk = (
                cur_k[0, :, :flush_tokens, :]
                .reshape(self.num_kv_heads, n_full_pages, self.tokens_per_page, self.head_dim)
                .transpose(1, 0, 2, 3)
            )
            fv = (
                cur_v[0, :, :flush_tokens, :]
                .reshape(self.num_kv_heads, n_full_pages, self.tokens_per_page, self.head_dim)
                .transpose(1, 0, 2, 3)
            )
            return mx.stack([fk.view(mx.uint16), fv.view(mx.uint16)], axis=1), None

        # Asymmetric configurable group-wise 4-bit (32 tok/pg) or 8-bit (16 tok/pg) quantization
        n_groups = self._kv_n_groups
        g_sz = self.kv_group_size
        tpp = self.tokens_per_page
        qmax = 15.0 if self.quant_bits == 4 else 255.0
        k_f = (
            cur_k[0, :, :flush_tokens, :]
            .reshape(self.num_kv_heads, n_full_pages, tpp, n_groups, g_sz)
            .transpose(1, 0, 2, 3, 4)
            .astype(mx.float32)
        )
        v_f = (
            cur_v[0, :, :flush_tokens, :]
            .reshape(self.num_kv_heads, n_full_pages, tpp, n_groups, g_sz)
            .transpose(1, 0, 2, 3, 4)
            .astype(mx.float32)
        )
        k_min, k_max = mx.min(k_f, axis=-1), mx.max(k_f, axis=-1)
        v_min, v_max = mx.min(v_f, axis=-1), mx.max(v_f, axis=-1)
        sk_bf16 = (mx.maximum(k_max - k_min, 1e-6) / qmax).astype(mx.bfloat16)
        zk_bf16 = k_min.astype(mx.bfloat16)
        sv_bf16 = (mx.maximum(v_max - v_min, 1e-6) / qmax).astype(mx.bfloat16)
        zv_bf16 = v_min.astype(mx.bfloat16)
        qk_u8 = mx.clip(
            mx.round(
                (k_f - zk_bf16[..., None].astype(mx.float32))
                / sk_bf16[..., None].astype(mx.float32)
            ),
            0.0,
            qmax,
        ).astype(mx.uint8)
        qv_u8 = mx.clip(
            mx.round(
                (v_f - zv_bf16[..., None].astype(mx.float32))
                / sv_bf16[..., None].astype(mx.float32)
            ),
            0.0,
            qmax,
        ).astype(mx.uint8)
        if self.quant_bits == 4:
            qk4 = qk_u8.reshape(
                n_full_pages, self.num_kv_heads, 8, QSA_BLOCK_TOKENS, self.head_dim // 2, 2
            )
            qv4 = qv_u8.reshape(
                n_full_pages, self.num_kv_heads, 8, QSA_BLOCK_TOKENS, self.head_dim // 2, 2
            )
            packed = mx.stack([qk4[..., 0] | (qk4[..., 1] << 4), qv4[..., 0] | (qv4[..., 1] << 4)], axis=1)
        else:
            packed = mx.stack(
                [
                    qk_u8.reshape(n_full_pages, self.num_kv_heads, 4, QSA_BLOCK_TOKENS, self.head_dim),
                    qv_u8.reshape(n_full_pages, self.num_kv_heads, 4, QSA_BLOCK_TOKENS, self.head_dim),
                ],
                axis=1,
            )
        scales = mx.stack(
            [mx.stack([sk_bf16, zk_bf16], axis=-1), mx.stack([sv_bf16, zv_bf16], axis=-1)], axis=1
        )  # (n_full, 2, H_kv, tpp, n_groups, 2) bf16
        return packed, scales

    @property
    def is_speculating(self) -> bool:
        return self._spec_active

    @property
    def batch_size(self) -> int:
        return 1

    def start_speculation(self, length: int) -> int:
        """Begin a speculative verify transaction, deferring SSD page flushes until commit."""
        if self._spec_active:
            raise RuntimeError("Speculative transaction already active.")
        self._spec_gen += 1
        self._spec_active = True
        self._spec_start_offset = self.offset
        self._spec_length = int(length)
        return self._spec_gen

    def validate_speculation(self, lengths: list[int], generation: int) -> None:
        if not self._spec_active or generation != self._spec_gen:
            raise RuntimeError(
                f"Invalid speculative transaction generation={generation} (active={self._spec_active}, expected={self._spec_gen})."
            )
        if len(lengths) != 1:
            raise ValueError(f"MFlashSsdQsaCache expects batch size 1, got {len(lengths)} lengths.")
        keep = int(lengths[0])
        if keep < 0 or keep > self._spec_length:
            raise ValueError(f"Speculative commit length {keep} out of bounds [0, {self._spec_length}].")

    def commit_speculation(self, lengths: list[int], generation: int) -> None:
        """Trim rejected tail tokens purely in GPU memory, then flush completed SSD pages."""
        self.validate_speculation(lengths, generation)
        keep = int(lengths[0])
        advance = self.offset - self._spec_start_offset
        trim_n = max(0, advance - keep)
        self._spec_active = False
        self._spec_length = 0
        if trim_n > 0:
            self.trim(trim_n)
        self._flush_pending_tail_pages()
        if (
            self.compact_indexer
            and self._idx_blk_stage is not None
            and int(self._idx_blk_stage.shape[2]) >= 256
        ):
            self._flush_compact_index_stage()

    def abort_speculation(self, generation: int) -> None:
        """Roll back an aborted speculative verify round without touching SSD pages."""
        if not self._spec_active or generation != self._spec_gen:
            return
        advance = self.offset - self._spec_start_offset
        self._spec_active = False
        self._spec_length = 0
        if advance > 0:
            self.trim(advance)

    def _flush_pending_tail_pages(self) -> None:
        """Flush complete tokens_per_page blocks from tail_k/tail_v onto SSD and warm pool."""
        if self.tail_k is None or self.tail_v is None:
            return
        cur_k = self.tail_k
        cur_v = self.tail_v
        total_tail = cur_k.shape[2]
        n_full_pages = total_tail // self.tokens_per_page
        if n_full_pages <= 0:
            return
        rem = total_tail % self.tokens_per_page
        flush_tokens = n_full_pages * self.tokens_per_page
        packed, new_scales = self._pack_full_pages(cur_k, cur_v, n_full_pages)
        if new_scales is not None:
            self._scales_mx = (
                new_scales
                if self._scales_mx is None
                else mx.concatenate([self._scales_mx, new_scales], axis=0)
            )
            mx.eval(packed, self._scales_mx)
        else:
            mx.eval(packed)

        np_packed = np.ascontiguousarray(np.array(packed, copy=False))
        new_blk_ids = self.engine.alloc_blocks(n_full_pages)
        if self.warm_writes:
            self._drain_pending_gpu_gather(drain_all=True)
            out_slots = self.engine.get_slot_scratch(n_full_pages)
            self.engine.write_blocks_warm(
                np.asarray(new_blk_ids, dtype=np.uint64), np_packed.ctypes.data, out_slots
            )
            if self.gpu_direct_hit and self.engine.eviction_count() == 0:
                self._page_to_slot_list.extend(out_slots.tolist())
                self._page_to_slot_mx = mx.array(self._page_to_slot_list, dtype=mx.uint32)
            elif self._page_to_slot_mx is not None:
                self._page_to_slot_list = []
                self._page_to_slot_mx = None
        else:
            self.engine.write_blocks_buffer(new_blk_ids, np_packed.ctypes.data)
        self._sync_pages_buf_append(new_blk_ids)

        if rem > 0:
            self.tail_k = mx.contiguous(cur_k[:, :, flush_tokens:, :])
            self.tail_v = mx.contiguous(cur_v[:, :, flush_tokens:, :])
        else:
            self.tail_k = None
            self.tail_v = None

    def append_kv(self, keys: mx.array, values: mx.array) -> None:
        """Append new (1, H_kv, L, D) bfloat16 K/V and flush completed 16 KiB pages to SSD."""
        if self.tail_k is None:
            self.tail_k = keys
            self.tail_v = values
        else:
            self.tail_k = mx.concatenate([self.tail_k, keys], axis=2)
            self.tail_v = mx.concatenate([self.tail_v, values], axis=2)

        self.offset += keys.shape[2]
        if not self._spec_active:
            self._flush_pending_tail_pages()

    def _fetch_ssd_pages_dequant_cpu_i8(self, idx_arr: np.ndarray, global_ids: np.ndarray) -> tuple[mx.array, mx.array]:
        n = int(idx_arr.size)
        elems = self.num_kv_heads * n * self.tokens_per_page * self.head_dim
        k_flat = np.empty(elems, dtype=np.uint8)
        v_flat = np.empty(elems, dtype=np.uint8)
        page_head_bytes = self.tokens_per_page * self.head_dim
        chunk_cap = max(1, (self.engine.cache_slots - 2) // 2)
        pos = 0
        while pos < n:
            sub = global_ids[pos : pos + chunk_cap].tolist()
            slots, _, _ = self.engine.submit_reads(sub)
            self.engine.finish_reads()
            for j, sl in enumerate(slots):
                raw = np.frombuffer(self.engine.slot_view(sl), dtype=np.uint8).reshape(
                    2, self.num_kv_heads, page_head_bytes
                )
                for h in range(self.num_kv_heads):
                    dst_off = (h * n + pos + j) * page_head_bytes
                    k_flat[dst_off : dst_off + page_head_bytes] = raw[0, h]
                    v_flat[dst_off : dst_off + page_head_bytes] = raw[1, h]
            pos += len(sub)
        assert self._scales_mx is not None
        scales_sel = self._scales_mx[mx.array(idx_arr, dtype=mx.int32)]  # (n, 2, H_kv, 16, n_groups, 2)
        sc_k = scales_sel[:, 0].transpose(1, 0, 2, 3, 4).reshape(
            1, self.num_kv_heads, n * 16, self._kv_n_groups, 2
        )
        sc_v = scales_sel[:, 1].transpose(1, 0, 2, 3, 4).reshape(
            1, self.num_kv_heads, n * 16, self._kv_n_groups, 2
        )
        k_u8 = mx.array(k_flat.reshape(1, self.num_kv_heads, n * 16, self._kv_n_groups, self.kv_group_size))
        v_u8 = mx.array(v_flat.reshape(1, self.num_kv_heads, n * 16, self._kv_n_groups, self.kv_group_size))
        dk = (
            k_u8.astype(mx.float32) * sc_k[..., 0:1].astype(mx.float32) + sc_k[..., 1:2].astype(mx.float32)
        ).reshape(1, self.num_kv_heads, n * 16, self.head_dim).astype(mx.bfloat16)
        dv = (
            v_u8.astype(mx.float32) * sc_v[..., 0:1].astype(mx.float32) + sc_v[..., 1:2].astype(mx.float32)
        ).reshape(1, self.num_kv_heads, n * 16, self.head_dim).astype(mx.bfloat16)
        return dk, dv

    def _quant_template(self) -> list[tuple[str, Any]]:
        return [
            ("T_OUT", mx.bfloat16),
            ("NUM_KV_HEADS", self.num_kv_heads),
            ("VEC_D8", self.head_dim // 8),
            ("N_GROUPS", self._kv_n_groups),
            ("GRP_SHIFT", self._kv_grp_shift),
        ]

    _i4_template = _quant_template

    def _fetch_ssd_pages_dequant_cpu_i4(self, idx_arr: np.ndarray, global_ids: np.ndarray) -> tuple[mx.array, mx.array]:
        n = int(idx_arr.size)
        half_d = self.head_dim // 2
        page_head_bytes = self.tokens_per_page * half_d
        elems_packed = self.num_kv_heads * n * page_head_bytes
        k_flat = np.empty(elems_packed, dtype=np.uint8)
        v_flat = np.empty(elems_packed, dtype=np.uint8)
        chunk_cap = max(1, (self.engine.cache_slots - 2) // 2)
        pos = 0
        while pos < n:
            sub = global_ids[pos : pos + chunk_cap].tolist()
            slots, _, _ = self.engine.submit_reads(sub)
            self.engine.finish_reads()
            for j, sl in enumerate(slots):
                raw = np.frombuffer(self.engine.slot_view(sl), dtype=np.uint8).reshape(
                    2, self.num_kv_heads, page_head_bytes
                )
                for h in range(self.num_kv_heads):
                    dst_off = (h * n + pos + j) * page_head_bytes
                    k_flat[dst_off : dst_off + page_head_bytes] = raw[0, h]
                    v_flat[dst_off : dst_off + page_head_bytes] = raw[1, h]
            pos += len(sub)

        def _unpack_and_dequant(flat_u8: np.ndarray, sc_pair: mx.array) -> mx.array:
            p = flat_u8.reshape(1, self.num_kv_heads, n * 32, half_d)
            unp = np.empty((1, self.num_kv_heads, n * 32, half_d, 2), dtype=np.uint8)
            unp[..., 0] = p & 0x0F
            unp[..., 1] = p >> 4
            q = mx.array(unp.reshape(1, self.num_kv_heads, n * 32, self._kv_n_groups, self.kv_group_size))
            sc = sc_pair[..., 0:1].astype(mx.float32)
            zp = sc_pair[..., 1:2].astype(mx.float32)
            return (q.astype(mx.float32) * sc + zp).reshape(
                1, self.num_kv_heads, n * 32, self.head_dim
            ).astype(mx.bfloat16)

        assert self._scales_mx is not None
        scales_sel = self._scales_mx[mx.array(idx_arr, dtype=mx.int32)]  # (n, 2, H_kv, 32, n_groups, 2)
        sc_k = scales_sel[:, 0].transpose(1, 0, 2, 3, 4).reshape(
            1, self.num_kv_heads, n * 32, self._kv_n_groups, 2
        )
        sc_v = scales_sel[:, 1].transpose(1, 0, 2, 3, 4).reshape(
            1, self.num_kv_heads, n * 32, self._kv_n_groups, 2
        )
        return _unpack_and_dequant(k_flat, sc_k), _unpack_and_dequant(v_flat, sc_v)

    def _fetch_ssd_pages(self, page_indices: list[int] | np.ndarray) -> tuple[mx.array, mx.array]:
        """Read `page_indices` (0-based within this layer) via zero-copy Metal or Rust gather."""
        idx_arr = np.asarray(page_indices, dtype=np.intp)
        n = int(idx_arr.size)
        if n == 0:
            empty = mx.zeros((1, self.num_kv_heads, 0, self.head_dim), dtype=mx.bfloat16)
            return empty, empty

        global_ids = np.ascontiguousarray(
            self._ssd_pages_buf[: self._ssd_page_count][idx_arr], dtype=np.uint64
        )
        pool = self._pool_bf16_or_i8()
        chunk_cap = self._wave_cap()

        if pool is not None and self.head_dim % 8 == 0:
            vec_d = self.head_dim // 8
            wave_k: list[mx.array] = []
            wave_v: list[mx.array] = []
            pos = 0
            while pos < n:
                end = min(n, pos + chunk_cap)
                sub_idx = idx_arr[pos:end]
                sub_gids = np.ascontiguousarray(global_ids[pos:end], dtype=np.uint64)
                sub_n = int(sub_idx.size)
                self._drain_pending_gpu_gather()
                out_slots = self.engine.get_slot_scratch(sub_n)
                self.engine.plan_and_read_page_slots(sub_gids, out_slots)
                slots_mx = mx.array(np.ascontiguousarray(out_slots, dtype=np.uint32))
                if self.quant_bits == 16:
                    wk, wv = _qsa_pool_gather_pages_kernel()(
                        inputs=[pool, slots_mx],
                        template=[("NUM_KV_HEADS", self.num_kv_heads), ("VEC_D", vec_d)],
                        grid=(vec_d, sub_n, self.num_kv_heads * self.tokens_per_page),
                        threadgroup=(vec_d, 1, 1),
                        output_shapes=[
                            (1, self.num_kv_heads, sub_n * self.tokens_per_page, self.head_dim),
                            (1, self.num_kv_heads, sub_n * self.tokens_per_page, self.head_dim),
                        ],
                        output_dtypes=[mx.bfloat16, mx.bfloat16],
                    )
                else:
                    assert self._scales_mx is not None
                    scales_sel = self._scales_mx[mx.array(sub_idx, dtype=mx.int32)]
                    if self.quant_bits == 4:
                        wk, wv = _qsa_pool_dequant_pages_i4_kernel()(
                            inputs=[pool, mx.contiguous(scales_sel), slots_mx],
                            template=self._i4_template(),
                            grid=(vec_d, sub_n, self.num_kv_heads * self.tokens_per_page),
                            threadgroup=(vec_d, 1, 1),
                            output_shapes=[
                                (1, self.num_kv_heads, sub_n * self.tokens_per_page, self.head_dim),
                                (1, self.num_kv_heads, sub_n * self.tokens_per_page, self.head_dim),
                            ],
                            output_dtypes=[mx.bfloat16, mx.bfloat16],
                        )
                    else:
                        wk, wv = _qsa_pool_dequant_pages_i8_kernel()(
                            inputs=[pool, mx.contiguous(scales_sel), slots_mx],
                            template=self._quant_template(),
                            grid=(vec_d, sub_n, self.num_kv_heads * self.tokens_per_page),
                            threadgroup=(vec_d, 1, 1),
                            output_shapes=[
                                (1, self.num_kv_heads, sub_n * self.tokens_per_page, self.head_dim),
                                (1, self.num_kv_heads, sub_n * self.tokens_per_page, self.head_dim),
                            ],
                            output_dtypes=[mx.bfloat16, mx.bfloat16],
                        )
                self._record_gpu_gather(wk, wv)
                wave_k.append(wk)
                wave_v.append(wv)
                pos = end
            if len(wave_k) == 1:
                return wave_k[0], wave_v[0]
            self._drain_pending_gpu_gather()
            return mx.concatenate(wave_k, axis=2), mx.concatenate(wave_v, axis=2)

        if self.quant_bits == 4:
            return self._fetch_ssd_pages_dequant_cpu_i4(idx_arr, global_ids)
        if self.quant_bits == 8:
            return self._fetch_ssd_pages_dequant_cpu_i8(idx_arr, global_ids)

        elems = self.num_kv_heads * n * self.tokens_per_page * self.head_dim
        k_flat, v_flat = self.engine.get_kv_scratch(elems)
        self.engine.fetch_pages_kv(
            global_ids, self.num_kv_heads, self.head_dim, k_flat.ctypes.data, v_flat.ctypes.data
        )
        k_view = k_flat.reshape(1, self.num_kv_heads, n * self.tokens_per_page, self.head_dim)
        v_view = v_flat.reshape(1, self.num_kv_heads, n * self.tokens_per_page, self.head_dim)
        return mx.array(k_view).view(mx.bfloat16), mx.array(v_view).view(mx.bfloat16)

    def _gather_qsa_from_raw_slots(
        self,
        pool: mx.array,
        slots_u32: np.ndarray,
        qtr_u32: np.ndarray,
        pids_local_u32: np.ndarray,
    ) -> tuple[mx.array, mx.array]:
        n_qsa = int(slots_u32.size)
        vec_d = self.head_dim // 8
        slots_mx = mx.array(np.ascontiguousarray(slots_u32, dtype=np.uint32))
        qtr_mx = mx.array(np.ascontiguousarray(qtr_u32, dtype=np.uint32))
        if self.quant_bits == 16:
            ok, ov = _qsa_pool_gather_blocks_kernel()(
                inputs=[pool, slots_mx, qtr_mx],
                template=[("NUM_KV_HEADS", self.num_kv_heads), ("VEC_D", vec_d)],
                grid=(vec_d, n_qsa, self.num_kv_heads * QSA_BLOCK_TOKENS),
                threadgroup=(vec_d, 1, 1),
                output_shapes=[
                    (1, self.num_kv_heads, n_qsa * QSA_BLOCK_TOKENS, self.head_dim),
                    (1, self.num_kv_heads, n_qsa * QSA_BLOCK_TOKENS, self.head_dim),
                ],
                output_dtypes=[mx.bfloat16, mx.bfloat16],
            )
        else:
            assert self._scales_mx is not None
            pids_mx = mx.array(np.ascontiguousarray(pids_local_u32, dtype=np.uint32))
            if self.quant_bits == 4:
                ok, ov = _qsa_pool_dequant_blocks_i4_kernel()(
                    inputs=[pool, self._scales_mx, slots_mx, qtr_mx, pids_mx],
                    template=self._i4_template(),
                    grid=(vec_d, n_qsa, self.num_kv_heads * QSA_BLOCK_TOKENS),
                    threadgroup=(vec_d, 1, 1),
                    output_shapes=[
                        (1, self.num_kv_heads, n_qsa * QSA_BLOCK_TOKENS, self.head_dim),
                        (1, self.num_kv_heads, n_qsa * QSA_BLOCK_TOKENS, self.head_dim),
                    ],
                    output_dtypes=[mx.bfloat16, mx.bfloat16],
                )
            else:
                ok, ov = _qsa_pool_dequant_blocks_i8_kernel()(
                    inputs=[pool, self._scales_mx, slots_mx, qtr_mx, pids_mx],
                    template=self._quant_template(),
                    grid=(vec_d, n_qsa, self.num_kv_heads * QSA_BLOCK_TOKENS),
                    threadgroup=(vec_d, 1, 1),
                    output_shapes=[
                        (1, self.num_kv_heads, n_qsa * QSA_BLOCK_TOKENS, self.head_dim),
                        (1, self.num_kv_heads, n_qsa * QSA_BLOCK_TOKENS, self.head_dim),
                    ],
                    output_dtypes=[mx.bfloat16, mx.bfloat16],
                )
        self._record_gpu_gather(ok, ov)
        return ok, ov

    def _gather_qsa_from_resolved_slots(
        self,
        pool: mx.array,
        valid_arr: np.ndarray,
        page_ids_local: np.ndarray,
        slots_u32: np.ndarray,
    ) -> tuple[mx.array, mx.array]:
        qtr_u32 = np.ascontiguousarray(valid_arr & self.qsa_mask, dtype=np.uint32)
        pids_u32 = np.ascontiguousarray(page_ids_local, dtype=np.uint32)
        return self._gather_qsa_from_raw_slots(pool, slots_u32, qtr_u32, pids_u32)

    def _fetch_qsa_block_ids_ssd_dequant_cpu_i8(
        self, valid_arr: np.ndarray, unique_pages: np.ndarray, inverse_idx: np.ndarray
    ) -> tuple[mx.array, mx.array]:
        k_pages, v_pages = self._fetch_ssd_pages(unique_pages)
        # k_pages shape: (1, H_kv, len(unique_pages) * tokens_per_page, D) bfloat16
        k_np = np.array(k_pages.view(mx.uint16), copy=False).reshape(
            self.num_kv_heads, len(unique_pages), self.qsa_per_page, QSA_BLOCK_TOKENS, self.head_dim
        )
        v_np = np.array(v_pages.view(mx.uint16), copy=False).reshape(
            self.num_kv_heads, len(unique_pages), self.qsa_per_page, QSA_BLOCK_TOKENS, self.head_dim
        )
        qtr = valid_arr & self.qsa_mask
        sk = np.ascontiguousarray(k_np[:, inverse_idx, qtr]).reshape(
            1, self.num_kv_heads, valid_arr.size * QSA_BLOCK_TOKENS, self.head_dim
        )
        sv = np.ascontiguousarray(v_np[:, inverse_idx, qtr]).reshape(
            1, self.num_kv_heads, valid_arr.size * QSA_BLOCK_TOKENS, self.head_dim
        )
        return mx.array(sk).view(mx.bfloat16), mx.array(sv).view(mx.bfloat16)

    def _fetch_qsa_block_ids_ssd(
        self, valid_arr: np.ndarray, ssd_page_count: Optional[int] = None
    ) -> tuple[Optional[mx.array], Optional[mx.array]]:
        """Fetch sorted unique QSA blocks (< page_count * qsa_per_page) via Metal or Rust gather."""
        n_qsa = int(valid_arr.size)
        if n_qsa == 0:
            return None, None
        page_lim = self._ssd_page_count if ssd_page_count is None else ssd_page_count
        pages_view = self._ssd_pages_buf[:page_lim]
        page_ids_local = valid_arr >> self.qsa_shift
        unique_pages, inverse_idx = np.unique(page_ids_local, return_inverse=True)

        pool = self._pool_bf16_or_i8()
        chunk_cap = self._wave_cap()
        if pool is not None and unique_pages.size <= chunk_cap and self.head_dim % 8 == 0:
            self._drain_pending_gpu_gather()
            global_ids = np.ascontiguousarray(pages_view[unique_pages], dtype=np.uint64)
            page_idx_u32 = np.ascontiguousarray(inverse_idx, dtype=np.uint32)
            out_slots = self.engine.get_slot_scratch(n_qsa)
            self.engine.plan_and_read_qsa_slots(global_ids, page_idx_u32, out_slots)
            return self._gather_qsa_from_resolved_slots(pool, valid_arr, page_ids_local, out_slots)

        if pool is not None and unique_pages.size > chunk_cap and self.head_dim % 8 == 0:
            # Multi-wave GPU gather when sparse prefill references > chunk_cap unique pages.
            wave_k: list[mx.array] = []
            wave_v: list[mx.array] = []
            u_pos = 0
            v_pos = 0
            n_uniq = int(unique_pages.size)
            while u_pos < n_uniq:
                u_end = min(n_uniq, u_pos + chunk_cap)
                last_pg = unique_pages[u_end - 1]
                v_end = int(np.searchsorted(page_ids_local, last_pg, side="right"))
                sub_valid = valid_arr[v_pos:v_end]
                sub_pages_local = page_ids_local[v_pos:v_end]
                sub_uniq = unique_pages[u_pos:u_end]
                sub_inv = np.ascontiguousarray(inverse_idx[v_pos:v_end] - u_pos, dtype=np.uint32)
                self._drain_pending_gpu_gather()
                sub_gids = np.ascontiguousarray(pages_view[sub_uniq], dtype=np.uint64)
                out_slots = self.engine.get_slot_scratch(int(sub_valid.size))
                self.engine.plan_and_read_qsa_slots(sub_gids, sub_inv, out_slots)
                wk, wv = self._gather_qsa_from_resolved_slots(pool, sub_valid, sub_pages_local, out_slots)
                wave_k.append(wk)
                wave_v.append(wv)
                u_pos = u_end
                v_pos = v_end
            self._drain_pending_gpu_gather(drain_all=True)
            return mx.concatenate(wave_k, axis=2), mx.concatenate(wave_v, axis=2)

        global_ids = np.ascontiguousarray(pages_view[unique_pages], dtype=np.uint64)
        page_idx_u32 = np.ascontiguousarray(inverse_idx, dtype=np.uint32)
        if self.quant_bits in (4, 8):
            return self._fetch_qsa_block_ids_ssd_dequant_cpu_i8(valid_arr, unique_pages, inverse_idx)

        halves_u8 = np.ascontiguousarray(valid_arr & 1, dtype=np.uint8)
        elems = self.num_kv_heads * n_qsa * QSA_BLOCK_TOKENS * self.head_dim
        k_flat, v_flat = self.engine.get_kv_scratch(elems)
        self.engine.fetch_qsa_blocks(
            global_ids,
            page_idx_u32,
            halves_u8,
            self.num_kv_heads,
            self.head_dim,
            k_flat.ctypes.data,
            v_flat.ctypes.data,
        )
        k_view = k_flat.reshape(1, self.num_kv_heads, n_qsa * QSA_BLOCK_TOKENS, self.head_dim)
        v_view = v_flat.reshape(1, self.num_kv_heads, n_qsa * QSA_BLOCK_TOKENS, self.head_dim)
        return mx.array(k_view).view(mx.bfloat16), mx.array(v_view).view(mx.bfloat16)

    def fetch_all(self) -> tuple[mx.array, mx.array]:
        """Reconstruct full K/V (used during short-context or dense prefill)."""
        self.dense_calls += 1
        parts_k = []
        parts_v = []
        if self._ssd_page_count > 0:
            k_ssd, v_ssd = self._fetch_ssd_pages(np.arange(self._ssd_page_count, dtype=np.intp))
            parts_k.append(k_ssd)
            parts_v.append(v_ssd)
        if self.tail_k is not None:
            parts_k.append(self.tail_k)
            parts_v.append(self.tail_v)
        if not parts_k:
            empty = mx.zeros((1, self.num_kv_heads, 0, self.head_dim), dtype=mx.bfloat16)
            return empty, empty
        if len(parts_k) == 1:
            return parts_k[0], parts_v[0]
        return mx.concatenate(parts_k, axis=2), mx.concatenate(parts_v, axis=2)

    def _extract_tail_complete_only(
        self, raw_arr: np.ndarray, n_ssd_qsa_blocks: int
    ) -> tuple[Optional[mx.array], Optional[mx.array]]:
        if self.tail_k is None:
            return None, None
        n_tail_complete = self.tail_k.shape[2] // QSA_BLOCK_TOKENS
        if n_tail_complete <= 0:
            return None, None
        parts_k: list[mx.array] = []
        parts_v: list[mx.array] = []
        for tq in range(n_tail_complete):
            if bool(np.any(raw_arr == (n_ssd_qsa_blocks + tq))):
                s = tq * QSA_BLOCK_TOKENS
                e = s + QSA_BLOCK_TOKENS
                parts_k.append(self.tail_k[:, :, s:e, :])
                parts_v.append(self.tail_v[:, :, s:e, :])
        if not parts_k:
            return None, None
        tk = parts_k[0] if len(parts_k) == 1 else mx.concatenate(parts_k, axis=2)
        tv = parts_v[0] if len(parts_v) == 1 else mx.concatenate(parts_v, axis=2)
        return tk, tv

    def _extract_tail_for_sparse(
        self, raw_arr: np.ndarray, n_ssd_qsa_blocks: int
    ) -> tuple[Optional[mx.array], Optional[mx.array]]:
        if self.tail_k is None:
            return None, None
        tail_len = self.tail_k.shape[2]
        n_tail_complete = tail_len // QSA_BLOCK_TOKENS
        tail_rem = tail_len % QSA_BLOCK_TOKENS
        parts_k: list[mx.array] = []
        parts_v: list[mx.array] = []
        for tq in range(n_tail_complete):
            if bool(np.any(raw_arr == (n_ssd_qsa_blocks + tq))):
                s = tq * QSA_BLOCK_TOKENS
                e = s + QSA_BLOCK_TOKENS
                parts_k.append(self.tail_k[:, :, s:e, :])
                parts_v.append(self.tail_v[:, :, s:e, :])
        if tail_rem > 0:
            s = n_tail_complete * QSA_BLOCK_TOKENS
            parts_k.append(self.tail_k[:, :, s:, :])
            parts_v.append(self.tail_v[:, :, s:, :])
        if not parts_k:
            return None, None
        tk = parts_k[0] if len(parts_k) == 1 else mx.concatenate(parts_k, axis=2)
        tv = parts_v[0] if len(parts_v) == 1 else mx.concatenate(parts_v, axis=2)
        return tk, tv

    def _trigger_next_layer_prefetch(self) -> None:
        if not self.async_prefetch or self._next_qsa_cache is None:
            return
        if self.engine.eviction_count() == 0:
            return
        nxt = self._next_qsa_cache
        nxt_raw = nxt._last_decode_raw
        if nxt_raw is not None and nxt_raw.size > 0 and nxt._ssd_page_count > 0:
            self.engine.prefetch_qsa_raw(
                nxt_raw, nxt._ssd_pages_buf, nxt._ssd_page_count, nxt.qsa_per_page
            )
            return
        nxt_gids = nxt._last_decode_gids
        if nxt_gids is not None and nxt_gids.size > 0:
            self.engine.prefetch_blocks(nxt_gids)

    def _can_use_gpu_direct(self) -> bool:
        return (
            self.gpu_direct_hit
            and self._page_to_slot_mx is not None
            and self._ssd_page_count > 0
            and len(self._page_to_slot_list) == self._ssd_page_count
            and self.head_dim % 8 == 0
            and self._pool_bf16_or_i8() is not None
            and self.engine.eviction_count() == 0
        )

    def _dispatch_direct_gpu_gather(
        self, pool: mx.array, sb: mx.array, topk: int
    ) -> tuple[mx.array, mx.array]:
        assert self._page_to_slot_mx is not None
        n_ssd_qsa = self._ssd_page_count * self.qsa_per_page
        n_comp_qsa = self.offset // QSA_BLOCK_TOKENS
        if self.tail_k is not None:
            tail_len = int(self.tail_k.shape[2])
            tk_pad = mx.contiguous(self.tail_k)
            tv_pad = mx.contiguous(self.tail_v)
        else:
            tail_len = 0
            tk_pad = self._zero_tail
            tv_pad = self._zero_tail
        limits = mx.array([n_ssd_qsa, n_comp_qsa, tail_len], dtype=mx.int32)
        vec_d = self.head_dim // 8
        out_shapes = [
            (1, self.num_kv_heads, topk * QSA_BLOCK_TOKENS, self.head_dim),
            (1, self.num_kv_heads, topk * QSA_BLOCK_TOKENS, self.head_dim),
        ]
        if self.quant_bits == 16:
            return _qsa_pool_gather_direct_gpu_bf16_kernel()(
                inputs=[pool, self._page_to_slot_mx, sb, tk_pad, tv_pad, limits],
                template=[("NUM_KV_HEADS", self.num_kv_heads), ("VEC_D", vec_d)],
                grid=(vec_d, topk, self.num_kv_heads * QSA_BLOCK_TOKENS),
                threadgroup=(vec_d, 1, 1),
                output_shapes=out_shapes,
                output_dtypes=[mx.bfloat16, mx.bfloat16],
            )
        assert self._scales_mx is not None
        if self.quant_bits == 4:
            return _qsa_pool_gather_direct_gpu_i4_kernel()(
                inputs=[pool, self._scales_mx, self._page_to_slot_mx, sb, tk_pad, tv_pad, limits],
                template=self._i4_template(),
                grid=(vec_d, topk, self.num_kv_heads * QSA_BLOCK_TOKENS),
                threadgroup=(vec_d, 1, 1),
                output_shapes=out_shapes,
                output_dtypes=[mx.bfloat16, mx.bfloat16],
            )
        return _qsa_pool_gather_direct_gpu_i8_kernel()(
            inputs=[pool, self._scales_mx, self._page_to_slot_mx, sb, tk_pad, tv_pad, limits],
            template=self._quant_template(),
            grid=(vec_d, topk, self.num_kv_heads * QSA_BLOCK_TOKENS),
            threadgroup=(vec_d, 1, 1),
            output_shapes=out_shapes,
            output_dtypes=[mx.bfloat16, mx.bfloat16],
        )

    def _fetch_sparse_qsa_gpu_direct(self, selected_qsa_blocks: mx.array) -> tuple[mx.array, mx.array]:
        self.gpu_direct_decode_calls += 1
        pool = self._pool_bf16_or_i8()
        assert pool is not None and self._page_to_slot_mx is not None
        sb_0 = selected_qsa_blocks[0, 0]
        sb = mx.contiguous(sb_0 if sb_0.dtype == mx.int32 else sb_0.astype(mx.int32))
        ok, ov = self._dispatch_direct_gpu_gather(pool, sb, int(sb.shape[0]))
        self.engine._pending_gpu_gather = (ok, ov)

        rem = self.offset % QSA_BLOCK_TOKENS
        if rem > 0 and self.tail_k is not None:
            rem_start = (self.tail_k.shape[2] // QSA_BLOCK_TOKENS) * QSA_BLOCK_TOKENS
            return (
                mx.concatenate([ok, self.tail_k[:, :, rem_start:, :]], axis=2),
                mx.concatenate([ov, self.tail_v[:, :, rem_start:, :]], axis=2),
            )
        return ok, ov

    def _can_use_dynamic_gpu_direct(self) -> bool:
        pool = self._pool_bf16_or_i8()
        b2s = getattr(self.engine, "mlx_block_to_slot", None)
        b2s_len = int(getattr(self.engine, "_b2s_len", 0))
        return (
            self.gpu_direct_hit
            and self._ssd_page_count > 0
            and self._ssd_pages_mx is not None
            and self.head_dim % 8 == 0
            and pool is not None
            and b2s is not None
            and self._max_ssd_gid < b2s_len
        )

    def _dispatch_dynamic_gpu_gather(
        self, pool: mx.array, sb: mx.array, topk: int
    ) -> tuple[mx.array, mx.array, mx.array]:
        b2s = self.engine.mlx_block_to_slot
        b2s_len = int(self.engine._b2s_len)
        assert self._ssd_pages_mx is not None and b2s is not None
        n_ssd_qsa = self._ssd_page_count * self.qsa_per_page
        n_comp_qsa = self.offset // QSA_BLOCK_TOKENS

        if self.tail_k is not None:
            tail_len = int(self.tail_k.shape[2])
            tk_pad = mx.contiguous(self.tail_k)
            tv_pad = mx.contiguous(self.tail_v)
        else:
            tail_len = 0
            tk_pad = self._zero_tail
            tv_pad = self._zero_tail

        limits = mx.array([n_ssd_qsa, n_comp_qsa, b2s_len, tail_len], dtype=mx.int32)
        vec_d = self.head_dim // 8
        out_shapes = [
            (1, self.num_kv_heads, topk * QSA_BLOCK_TOKENS, self.head_dim),
            (1, self.num_kv_heads, topk * QSA_BLOCK_TOKENS, self.head_dim),
            (topk,),
        ]
        out_dtypes = [mx.bfloat16, mx.bfloat16, mx.uint8]
        if self.quant_bits == 16:
            return _qsa_pool_gather_dynamic_gpu_bf16_kernel()(
                inputs=[pool, self._ssd_pages_mx, b2s, sb, tk_pad, tv_pad, limits],
                template=[("NUM_KV_HEADS", self.num_kv_heads), ("VEC_D", vec_d)],
                grid=(vec_d, topk, self.num_kv_heads * QSA_BLOCK_TOKENS),
                threadgroup=(vec_d, 1, 1),
                output_shapes=out_shapes,
                output_dtypes=out_dtypes,
            )
        assert self._scales_mx is not None
        if self.quant_bits == 4:
            return _qsa_pool_gather_dynamic_gpu_i4_kernel()(
                inputs=[pool, self._scales_mx, self._ssd_pages_mx, b2s, sb, tk_pad, tv_pad, limits],
                template=self._i4_template(),
                grid=(vec_d, topk, self.num_kv_heads * QSA_BLOCK_TOKENS),
                threadgroup=(vec_d, 1, 1),
                output_shapes=out_shapes,
                output_dtypes=out_dtypes,
            )
        return _qsa_pool_gather_dynamic_gpu_i8_kernel()(
            inputs=[pool, self._scales_mx, self._ssd_pages_mx, b2s, sb, tk_pad, tv_pad, limits],
            template=self._quant_template(),
            grid=(vec_d, topk, self.num_kv_heads * QSA_BLOCK_TOKENS),
            threadgroup=(vec_d, 1, 1),
            output_shapes=out_shapes,
            output_dtypes=out_dtypes,
        )

    def _fetch_sparse_qsa_dynamic_gpu(
        self, selected_qsa_blocks: mx.array, *, record_ring: bool = False
    ) -> tuple[mx.array, mx.array, mx.array]:
        pool = self._pool_bf16_or_i8()
        assert pool is not None

        sb_0 = selected_qsa_blocks[0, 0]
        sb = mx.contiguous(sb_0 if sb_0.dtype == mx.int32 else sb_0.astype(mx.int32))
        ok, ov, miss_mask = self._dispatch_dynamic_gpu_gather(pool, sb, int(sb.shape[0]))
        if record_ring:
            self._record_gpu_gather(ok, ov)
        else:
            self.engine._pending_gpu_gather = (ok, ov)

        rem = self.offset % QSA_BLOCK_TOKENS
        if rem > 0 and self.tail_k is not None:
            rem_start = (self.tail_k.shape[2] // QSA_BLOCK_TOKENS) * QSA_BLOCK_TOKENS
            return (
                mx.concatenate([ok, self.tail_k[:, :, rem_start:, :]], axis=2),
                mx.concatenate([ov, self.tail_v[:, :, rem_start:, :]], axis=2),
                miss_mask,
            )
        return ok, ov, miss_mask

    def fetch_sparse_qsa_decode(
        self,
        selected_qsa_blocks: mx.array,
        *,
        overlap_arrays: Optional[tuple[mx.array, ...]] = None,
    ) -> tuple[mx.array, mx.array]:
        """Fetch ONLY the 4-token QSA blocks picked by the indexer + incomplete tail."""
        self.sparse_decode_calls += 1
        if self._can_use_gpu_direct():
            return self._fetch_sparse_qsa_gpu_direct(selected_qsa_blocks)

        if getattr(self.engine, "_in_optimistic_pass", False) and self._can_use_dynamic_gpu_direct():
            self.gpu_direct_decode_calls += 1
            ok, ov, miss_mask = self._fetch_sparse_qsa_dynamic_gpu(
                selected_qsa_blocks, record_ring=False
            )
            self.engine._optimistic_miss_flags.append(mx.any(miss_mask))
            return ok, ov

        if overlap_arrays:
            mx.async_eval(*overlap_arrays)
        mx.eval(selected_qsa_blocks)
        raw_arr = np.ascontiguousarray(selected_qsa_blocks[0, 0], dtype=np.int32)
        n_ssd_qsa_blocks = self._ssd_page_count * self.qsa_per_page
        pool = self._pool_bf16_or_i8()
        chunk_cap = self._wave_cap()

        if (
            self._can_use_dynamic_gpu_direct()
            and raw_arr.size <= chunk_cap
            and raw_arr.size > 0
            and int(raw_arr.min()) >= 0
            and int(raw_arr.max()) < (self.offset // QSA_BLOCK_TOKENS)
        ):
            self._drain_pending_gpu_gather()
            _hits, misses = self.engine.ensure_qsa_resident(
                raw_arr,
                self._ssd_pages_buf,
                self._ssd_page_count,
                self.qsa_per_page,
            )
            self.engine._step_ssd_misses = getattr(self.engine, "_step_ssd_misses", 0) + misses
            ok, ov, _miss_mask = self._fetch_sparse_qsa_dynamic_gpu(
                selected_qsa_blocks, record_ring=True
            )
            self.dynamic_gpu_gather_calls += 1
            if self.async_prefetch:
                self._last_decode_raw = raw_arr
                self._trigger_next_layer_prefetch()
            return ok, ov

        sel_k: Optional[mx.array] = None
        sel_v: Optional[mx.array] = None
        if (
            pool is not None
            and self.head_dim % 8 == 0
            and self._ssd_page_count > 0
            and raw_arr.size <= chunk_cap
        ):
            self._drain_pending_gpu_gather()
            slots_u32, sub_u32, pidx_u32, valid_cnt, _, misses = self.engine.plan_and_read_qsa_raw(
                raw_arr,
                self._ssd_pages_buf,
                self._ssd_page_count,
                self.qsa_per_page,
            )
            self.engine._step_ssd_misses = getattr(self.engine, "_step_ssd_misses", 0) + misses
            if valid_cnt > 0:
                sel_k, sel_v = self._gather_qsa_from_raw_slots(pool, slots_u32, sub_u32, pidx_u32)
                if self.async_prefetch:
                    self._last_decode_raw = raw_arr
                    self._trigger_next_layer_prefetch()
        else:
            valid_arr = np.unique(raw_arr[(raw_arr >= 0) & (raw_arr < n_ssd_qsa_blocks)])
            sel_k, sel_v = self._fetch_qsa_block_ids_ssd(valid_arr)
            self.engine._step_ssd_misses = getattr(self.engine, "_step_ssd_misses", 0) + 1
            if self.async_prefetch and valid_arr.size > 0:
                self._last_decode_raw = raw_arr
                self._trigger_next_layer_prefetch()

        tk, tv = self._extract_tail_for_sparse(raw_arr, n_ssd_qsa_blocks)
        if tk is not None:
            if sel_k is None:
                return tk, tv
            return mx.concatenate([sel_k, tk], axis=2), mx.concatenate([sel_v, tv], axis=2)
        if sel_k is None:
            empty = mx.zeros((1, self.num_kv_heads, 0, self.head_dim), dtype=mx.bfloat16)
            return empty, empty
        return sel_k, sel_v

    def _attend_verify_from_gathered(
        self,
        queries: mx.array,
        ok: mx.array,
        ov: mx.array,
        L: int,
        K: int,
        past_offset: int,
        comb_k: mx.array,
        comb_v: mx.array,
        prev_tail_len: int,
        scale: float,
    ) -> mx.array:
        stride = K * QSA_BLOCK_TOKENS
        outs: list[mx.array] = []
        for t in range(L):
            s = t * stride
            e = s + stride
            k_t = ok[:, :, s:e, :]
            v_t = ov[:, :, s:e, :]
            local_end = prev_tail_len + t + 1
            rem_t = (past_offset + t + 1) % QSA_BLOCK_TOKENS
            if rem_t > 0:
                rs = local_end - rem_t
                k_t = mx.concatenate([k_t, comb_k[:, :, rs:local_end, :]], axis=2)
                v_t = mx.concatenate([v_t, comb_v[:, :, rs:local_end, :]], axis=2)
            outs.append(
                mx.fast.scaled_dot_product_attention(
                    queries[:, :, t : t + 1, :], k_t, v_t, scale=scale, mask=None
                )
            )
        return mx.concatenate(outs, axis=2)

    def attend_sparse_qsa_verify(
        self,
        queries: mx.array,
        selected_blocks: mx.array,
        past_offset: int,
        prev_tk: Optional[mx.array],
        prev_tv: Optional[mx.array],
        new_k: mx.array,
        new_v: mx.array,
        scale: float,
    ) -> mx.array:
        """Batched causal sparse verification over L=2..8 tokens without CPU/NumPy splitting."""
        L = int(queries.shape[2])
        K = int(selected_blocks.shape[-1])
        comb_k = new_k if prev_tk is None else mx.concatenate([prev_tk, new_k], axis=2)
        comb_v = new_v if prev_tv is None else mx.concatenate([prev_tv, new_v], axis=2)
        prev_tail_len = 0 if prev_tk is None else int(prev_tk.shape[2])

        if self._can_use_gpu_direct():
            self.gpu_direct_decode_calls += 1
            pool = self._pool_bf16_or_i8()
            assert pool is not None and self._page_to_slot_mx is not None
            sb = mx.contiguous(selected_blocks[0].reshape(-1).astype(mx.int32))
            ok, ov = self._dispatch_direct_gpu_gather(pool, sb, L * K)
            self.engine._pending_gpu_gather = (ok, ov)
            return self._attend_verify_from_gathered(
                queries, ok, ov, L, K, past_offset, comb_k, comb_v, prev_tail_len, scale
            )

        # Path B1: Dynamic zero-copy mlx_block_to_slot under SSD spill
        if self._can_use_dynamic_gpu_direct() and (L * K) <= max(1, self.engine.cache_slots // 2):
            mx.eval(selected_blocks)
            raw_flat = np.ascontiguousarray(selected_blocks[0].reshape(-1), dtype=np.int32)
            self._drain_pending_gpu_gather()
            _hits, misses = self.engine.ensure_qsa_resident(
                raw_flat,
                self._ssd_pages_buf,
                self._ssd_page_count,
                self.qsa_per_page,
            )
            self.engine._step_ssd_misses = getattr(self.engine, "_step_ssd_misses", 0) + misses
            if self.async_prefetch:
                self._last_decode_raw = raw_flat
                self._trigger_next_layer_prefetch()
            pool = self._pool_bf16_or_i8()
            assert pool is not None
            sb = mx.contiguous(selected_blocks[0].reshape(-1).astype(mx.int32))
            ok, ov, _ = self._dispatch_dynamic_gpu_gather(pool, sb, L * K)
            self.dynamic_gpu_gather_calls += 1
            self._record_gpu_gather(ok, ov)
            return self._attend_verify_from_gathered(
                queries, ok, ov, L, K, past_offset, comb_k, comb_v, prev_tail_len, scale
            )

        # Path B2: SSD-spill / LRU fallback via single Rust raw union read + single gather
        mx.eval(selected_blocks)
        raw_2d = np.ascontiguousarray(selected_blocks[0], dtype=np.int32)
        raw_flat = np.ascontiguousarray(raw_2d.reshape(-1), dtype=np.int32)
        n_ssd_qsa = self._ssd_page_count * self.qsa_per_page
        pool = self._pool_bf16_or_i8()
        chunk_cap = self._wave_cap()

        use_fast_union = (
            pool is not None
            and self.head_dim % 8 == 0
            and self._ssd_page_count > 0
            and raw_flat.size <= chunk_cap
        )
        per_tok_ssd_k: list[Optional[mx.array]] = [None] * L
        per_tok_ssd_v: list[Optional[mx.array]] = [None] * L

        if use_fast_union:
            self._drain_pending_gpu_gather()
            u_slots, _u_sub, u_pidx, u_valid, _, _ = self.engine.plan_and_read_qsa_raw(
                raw_flat,
                self._ssd_pages_buf,
                self._ssd_page_count,
                self.qsa_per_page,
            )
            if u_valid > 0:
                u_pidx_v = u_pidx[:u_valid]
                u_slots_v = u_slots[:u_valid]
                all_slots_l: list[np.ndarray] = []
                all_sub_l: list[np.ndarray] = []
                all_pidx_l: list[np.ndarray] = []
                tok_counts: list[int] = []
                for t in range(L):
                    r_t = raw_2d[t]
                    valid_t = np.unique(r_t[(r_t >= 0) & (r_t < n_ssd_qsa)])
                    cnt = int(valid_t.size)
                    tok_counts.append(cnt)
                    if cnt > 0:
                        pidx_t = (valid_t >> self.qsa_shift).astype(np.uint32)
                        match_idx = np.searchsorted(u_pidx_v, pidx_t)
                        all_slots_l.append(u_slots_v[match_idx])
                        all_sub_l.append((valid_t & self.qsa_mask).astype(np.uint32))
                        all_pidx_l.append(pidx_t)

                if all_slots_l:
                    all_slots = np.ascontiguousarray(np.concatenate(all_slots_l), dtype=np.uint32)
                    all_sub = np.ascontiguousarray(np.concatenate(all_sub_l), dtype=np.uint32)
                    all_pidx = np.ascontiguousarray(np.concatenate(all_pidx_l), dtype=np.uint32)
                    ok, ov = self._gather_qsa_from_raw_slots(pool, all_slots, all_sub, all_pidx)
                    if self.async_prefetch:
                        self._last_decode_raw = raw_flat
                        self._trigger_next_layer_prefetch()
                    pos_tok = 0
                    for t, cnt in enumerate(tok_counts):
                        if cnt > 0:
                            e_tok = pos_tok + cnt * QSA_BLOCK_TOKENS
                            per_tok_ssd_k[t] = ok[:, :, pos_tok:e_tok, :]
                            per_tok_ssd_v[t] = ov[:, :, pos_tok:e_tok, :]
                            pos_tok = e_tok
        else:
            for t in range(L):
                r_t = raw_2d[t]
                valid_t = np.unique(r_t[(r_t >= 0) & (r_t < n_ssd_qsa)])
                per_tok_ssd_k[t], per_tok_ssd_v[t] = self._fetch_qsa_block_ids_ssd(valid_t)
            if self.async_prefetch:
                self._last_decode_raw = raw_flat
                self._trigger_next_layer_prefetch()

        outs = []
        for t in range(L):
            parts_k: list[mx.array] = []
            parts_v: list[mx.array] = []
            if per_tok_ssd_k[t] is not None:
                parts_k.append(per_tok_ssd_k[t])
                parts_v.append(per_tok_ssd_v[t])
            tk, tv = self._extract_tail_complete_only(raw_2d[t], n_ssd_qsa)
            if tk is not None:
                parts_k.append(tk)
                parts_v.append(tv)
            local_end = prev_tail_len + t + 1
            rem_t = (past_offset + t + 1) % QSA_BLOCK_TOKENS
            if rem_t > 0:
                rs = local_end - rem_t
                parts_k.append(comb_k[:, :, rs:local_end, :])
                parts_v.append(comb_v[:, :, rs:local_end, :])
            k_t = parts_k[0] if len(parts_k) == 1 else mx.concatenate(parts_k, axis=2)
            v_t = parts_v[0] if len(parts_v) == 1 else mx.concatenate(parts_v, axis=2)
            outs.append(
                mx.fast.scaled_dot_product_attention(
                    queries[:, :, t : t + 1, :], k_t, v_t, scale=scale, mask=None
                )
            )
        return mx.concatenate(outs, axis=2)

    def fetch_sparse_qsa_prefill(
        self,
        selected_blocks: mx.array,
        query_ends: mx.array,
        past_offset: int,
        prev_tail_k: Optional[mx.array],
        prev_tail_v: Optional[mx.array],
        new_k: mx.array,
        new_v: mx.array,
    ) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        """Fetch ONLY prior QSA blocks needed by this prefill chunk and remap indices."""
        mx.eval(selected_blocks)
        sel_np = np.asarray(selected_blocks[0], dtype=np.int32)
        past_qsa_start = past_offset // QSA_BLOCK_TOKENS
        old_qsa = np.unique(sel_np[(sel_np >= 0) & (sel_np < past_qsa_start)])
        m_blocks = int(old_qsa.size)

        if past_qsa_start == 0 or m_blocks >= (past_qsa_start * 9) // 10:
            all_k, all_v = self.fetch_all()
            return all_k, all_v, selected_blocks, query_ends

        self.sparse_prefill_calls += 1
        old_ssd_pages = past_offset // self.tokens_per_page
        old_ssd_qsa_blocks = old_ssd_pages * self.qsa_per_page
        ssd_old_qsa = old_qsa[old_qsa < old_ssd_qsa_blocks]

        parts_k: list[mx.array] = []
        parts_v: list[mx.array] = []
        if ssd_old_qsa.size > 0:
            sk, sv = self._fetch_qsa_block_ids_ssd(ssd_old_qsa, ssd_page_count=old_ssd_pages)
            if sk is not None:
                parts_k.append(sk)
                parts_v.append(sv)

        n_tail_complete = (past_offset % self.tokens_per_page) // QSA_BLOCK_TOKENS
        if n_tail_complete > 0 and prev_tail_k is not None:
            for tq in range(n_tail_complete):
                if bool(np.any(old_qsa == (old_ssd_qsa_blocks + tq))):
                    s = tq * QSA_BLOCK_TOKENS
                    e = s + QSA_BLOCK_TOKENS
                    parts_k.append(prev_tail_k[:, :, s:e, :])
                    parts_v.append(prev_tail_v[:, :, s:e, :])

        prefix_rem = past_offset % QSA_BLOCK_TOKENS
        if prefix_rem > 0 and prev_tail_k is not None:
            parts_k.append(prev_tail_k[:, :, -prefix_rem:, :])
            parts_v.append(prev_tail_v[:, :, -prefix_rem:, :])

        parts_k.append(new_k)
        parts_v.append(new_v)
        compact_k = parts_k[0] if len(parts_k) == 1 else mx.concatenate(parts_k, axis=2)
        compact_v = parts_v[0] if len(parts_v) == 1 else mx.concatenate(parts_v, axis=2)

        lut = np.full(max(1, past_qsa_start), -1, dtype=np.int32)
        if m_blocks > 0:
            lut[old_qsa] = np.arange(m_blocks, dtype=np.int32)
        shift_blocks = past_qsa_start - m_blocks
        safe_old_idx = np.clip(sel_np, 0, max(0, past_qsa_start - 1))
        remapped_np = np.where(
            sel_np < 0,
            -1,
            np.where(sel_np < past_qsa_start, lut[safe_old_idx], sel_np - shift_blocks),
        )
        remapped_blocks = mx.array(remapped_np[None, ...], dtype=mx.int32)
        remapped_query_ends = query_ends - (shift_blocks * QSA_BLOCK_TOKENS)
        return compact_k, compact_v, remapped_blocks, remapped_query_ends

    def update_and_fetch(self, keys: mx.array, values: mx.array) -> tuple[mx.array, mx.array]:
        self.append_kv(keys, values)
        return self.fetch_all()

    @staticmethod
    def _export_mx_meta(arr: Optional[mx.array]) -> Optional[np.ndarray]:
        if arr is None:
            return None
        if arr.dtype == mx.bfloat16:
            return np.array(arr.view(mx.uint16))
        return np.array(arr)

    @staticmethod
    def _restore_mx_meta(val: Any) -> Optional[mx.array]:
        if val is None:
            return None
        arr_np = np.asarray(val)
        if arr_np.dtype == np.uint16:
            return mx.array(arr_np).view(mx.bfloat16)
        return mx.array(arr_np)

    def export_metadata(self) -> dict[str, Any]:
        return {
            "layer_idx": self.layer_idx,
            "offset": self.offset,
            "quant_bits": self.quant_bits,
            "kv_group_size": self.kv_group_size,
            "ssd_pages": list(self.ssd_pages),
            "tail_k": self._export_mx_meta(self.tail_k),
            "tail_v": self._export_mx_meta(self.tail_v),
            "scales": self._export_mx_meta(self._scales_mx),
            "index_keys": self._export_mx_meta(self.index_keys),
            "index_position_ids": self._export_mx_meta(self.index_position_ids),
            "index_block_keys": self._export_mx_meta(self.index_block_keys),
            "index_block_ratio": self.index_block_ratio,
            "compact_indexer": self.compact_indexer,
            "index_quant_bits": self.index_quant_bits,
            "index_total_len": self._index_total_len,
            "index_tail_start": self._index_tail_start,
            "index_raw_tail": self._export_mx_meta(self._index_raw_tail),
            "index_pos_tail": self._export_mx_meta(self._index_pos_tail),
            "idx_comm_count": self._idx_comm_count,
            "idx_comm_bf16": self._export_mx_meta(self._idx_comm_bf16),
            "idx_comm_q": self._export_mx_meta(self._idx_comm_q),
            "idx_comm_scales": self._export_mx_meta(self._idx_comm_scales),
            "idx_comm_biases": self._export_mx_meta(self._idx_comm_biases),
            "idx_blk_stage": self._export_mx_meta(self._idx_blk_stage),
        }

    def restore_metadata(self, meta: dict[str, Any]) -> None:
        if int(meta.get("quant_bits", 16)) != self.quant_bits:
            raise ValueError(
                f"Metadata quant_bits={meta.get('quant_bits')} != cache quant_bits={self.quant_bits}"
            )
        if self.quant_bits in (4, 8) and "kv_group_size" in meta:
            if int(meta["kv_group_size"]) != self.kv_group_size:
                raise ValueError(
                    f"Metadata kv_group_size={meta['kv_group_size']} != cache kv_group_size={self.kv_group_size}"
                )
        if "compact_indexer" in meta and bool(meta["compact_indexer"]) != self.compact_indexer:
            raise ValueError(
                f"Metadata compact_indexer={meta['compact_indexer']} != cache compact_indexer={self.compact_indexer}"
            )
        if "index_quant_bits" in meta and int(meta["index_quant_bits"]) != self.index_quant_bits:
            raise ValueError(
                f"Metadata index_quant_bits={meta['index_quant_bits']} != cache index_quant_bits={self.index_quant_bits}"
            )
        self.offset = int(meta["offset"])
        self._sync_pages_buf_set(meta["ssd_pages"])
        self._last_decode_raw = None
        self._last_decode_gids = None
        self.tail_k = self._restore_mx_meta(meta["tail_k"])
        self.tail_v = self._restore_mx_meta(meta["tail_v"])
        self._scales_mx = self._restore_mx_meta(meta.get("scales"))
        self.index_keys = self._restore_mx_meta(meta["index_keys"])
        self.index_position_ids = self._restore_mx_meta(meta["index_position_ids"])
        self.index_block_keys = self._restore_mx_meta(meta["index_block_keys"])
        self.index_block_ratio = meta["index_block_ratio"]
        self._index_total_len = int(meta.get("index_total_len", self.offset))
        self._index_tail_start = int(meta.get("index_tail_start", self._index_total_len))
        self._index_raw_tail = self._restore_mx_meta(meta.get("index_raw_tail"))
        self._index_pos_tail = self._restore_mx_meta(meta.get("index_pos_tail"))
        self._idx_comm_count = int(meta.get("idx_comm_count", 0))
        self._idx_comm_bf16 = self._restore_mx_meta(meta.get("idx_comm_bf16"))
        self._idx_comm_q = self._restore_mx_meta(meta.get("idx_comm_q"))
        self._idx_comm_scales = self._restore_mx_meta(meta.get("idx_comm_scales"))
        self._idx_comm_biases = self._restore_mx_meta(meta.get("idx_comm_biases"))
        self._idx_blk_stage = self._restore_mx_meta(meta.get("idx_blk_stage"))
        self._spec_active = False
        self._spec_start_offset = self.offset
        self._spec_length = 0


_PATCHED = False


def install_qwen4_ssd_hook() -> None:
    """Patch Qwen4ExpAttention.__call__ and Qwen4ExpBatchInvariantForward._qsa_attention."""
    global _PATCHED
    if _PATCHED:
        return

    orig_call = Qwen4ExpAttention.__call__
    orig_bi_qsa = Qwen4ExpBatchInvariantForward._qsa_attention
    orig_lm_call = Qwen4ExpLanguageModel.__call__
    orig_select_from_projected = Qwen4ExpQSAIndexer.select_from_projected

    def ssd_aware_select_from_projected(
        self: Qwen4ExpQSAIndexer,
        qk: mx.array,
        cache: Optional[Any],
        position_ids: Optional[mx.array],
    ):
        if (
            not isinstance(cache, MFlashSsdQsaCache)
            or not cache.compact_indexer
            or qk.shape[0] != 1
            or getattr(cache, "left_padding", None) is not None
        ):
            return orig_select_from_projected(self, qk, cache, position_ids)

        batch, seq_len, _ = qk.shape
        past_len = cache._index_total_len
        if position_ids is None:
            position_ids = self._default_position_ids(batch, past_len, seq_len)

        qk = qk.reshape(batch, seq_len, self.n_heads + self.kv_heads, self.head_dim)
        query = qk[:, :, : self.n_heads]
        raw_keys = qk[:, :, self.n_heads :].squeeze(2)
        query = self.q_layernorm(query).transpose(0, 2, 1, 3)

        key_len, tail_start, tail_keys, tail_pos = cache.append_compact_indexer_raw(
            raw_keys, position_ids
        )
        max_complete_blocks = key_len // self.compress_ratio
        first_new_block = (
            cache._idx_total_blk_count()
            if cache.index_block_ratio == self.compress_ratio
            else 0
        )

        new_blocks: Optional[mx.array] = None
        if max_complete_blocks > first_new_block:
            new_token_start = first_new_block * self.compress_ratio
            complete_key_len = max_complete_blocks * self.compress_ratio
            rel_start = new_token_start - tail_start
            rel_end = complete_key_len - tail_start
            pooled_keys = tail_keys[:, rel_start:rel_end].reshape(
                batch,
                max_complete_blocks - first_new_block,
                self.compress_ratio,
                self.head_dim,
            )
            pooled_keys = mx.expand_dims(
                self.k_layernorm(
                    mx.mean(pooled_keys.astype(mx.float32), axis=2).astype(raw_keys.dtype)
                ),
                axis=1,
            )
            rel_pos = (
                mx.arange(first_new_block, max_complete_blocks, dtype=mx.int32)
                * self.compress_ratio
                - tail_start
            )
            block_position_ids = tail_pos[..., rel_pos]
            new_blocks = self._apply_rope(pooled_keys, block_position_ids)
        cache.append_compact_index_blocks(new_blocks, self.compress_ratio)

        if seq_len == 1 and max_complete_blocks <= self.block_topk:
            return None

        query = self._apply_rope(query, position_ids)
        scores = cache.score_compact_index_blocks_fused(query, max_complete_blocks, self.head_dim)

        left_padding = mx.zeros((batch,), dtype=mx.int32)
        block_ids = mx.arange(max_complete_blocks, dtype=mx.int32)
        query_ends = past_len + mx.arange(seq_len, dtype=mx.int32) + 1
        visible_counts = mx.maximum(query_ends[None], 0)
        complete_counts = visible_counts // self.compress_ratio
        valid_blocks = block_ids[None, None] < complete_counts[..., None]
        scores = mx.where(valid_blocks, scores, -mx.inf)
        if max_complete_blocks < self.block_topk:
            scores = mx.pad(
                scores,
                [(0, 0), (0, 0), (0, self.block_topk - max_complete_blocks)],
                constant_values=-mx.inf,
            )
        selected_blocks = mx.argpartition(scores, kth=-self.block_topk, axis=-1)[
            ..., -self.block_topk :
        ].astype(mx.int32)
        selected_blocks = mx.where(
            selected_blocks < complete_counts[..., None], selected_blocks, -1
        )
        from types import SimpleNamespace

        return SimpleNamespace(
            selected_blocks=selected_blocks,
            query_ends=mx.broadcast_to(query_ends[None], (batch, seq_len)),
            complete_counts=complete_counts,
            left_padding=left_padding,
            key_len=key_len,
            zero_padding=True,
        )

    def _prepare_qkv_for_ssd(
        attn: Qwen4ExpAttention,
        q_proj_output: mx.array,
        keys: mx.array,
        values: mx.array,
        cache: MFlashSsdQsaCache,
        position_ids: Optional[mx.array],
        position_embeddings: Optional[tuple[mx.array, mx.array]],
    ):
        B, L, _ = q_proj_output.shape
        queries, gate = mx.split(
            q_proj_output.reshape(B, L, attn.num_attention_heads, -1), 2, axis=-1
        )
        gate = gate.reshape(B, L, -1)
        queries = attn.q_norm(queries).transpose(0, 2, 1, 3)
        keys = attn.k_norm(keys.reshape(B, L, attn.num_key_value_heads, -1)).transpose(
            0, 2, 1, 3
        )
        values = values.reshape(B, L, attn.num_key_value_heads, -1).transpose(
            0, 2, 1, 3
        )

        if position_ids is None:
            cache_offset = cache.offset
            pos = mx.arange(cache_offset, cache_offset + L)
            pos = mx.tile(mx.expand_dims(pos, axis=0), (3, 1, 1))
        else:
            pos = position_ids

        if position_embeddings is None:
            queries, keys = attn.rotary_emb.apply_rotary(queries, keys, pos, unsqueeze_dim=1)
        else:
            cos, sin = position_embeddings
            queries, keys = apply_multimodal_rotary_pos_emb(queries, keys, cos, sin)
        return queries, keys, values, gate

    def ssd_aware_call(
        self: Qwen4ExpAttention,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
        position_ids: Optional[mx.array] = None,
        position_embeddings: Optional[tuple[mx.array, mx.array]] = None,
    ) -> mx.array:
        if not isinstance(cache, MFlashSsdQsaCache):
            return orig_call(
                self,
                x,
                mask=mask,
                cache=cache,
                position_ids=position_ids,
                position_embeddings=position_embeddings,
            )

        selection = self.indexer.select(x, cache, position_ids)
        B, L, _ = x.shape
        standard_causal_mask = mask is None or (isinstance(mask, str) and mask == "causal")
        sparse_dec = (
            selection is not None
            and L == 1
            and B == 1
            and standard_causal_mask
            and selection.zero_padding
        )
        if (
            sparse_dec
            and not cache._can_use_gpu_direct()
            and not getattr(cache.engine, "_in_optimistic_pass", False)
        ):
            mx.async_eval(selection.selected_blocks)

        q_proj_output, keys, values = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        queries, keys, values, gate = _prepare_qkv_for_ssd(
            self, q_proj_output, keys, values, cache, position_ids, position_embeddings
        )
        past_offset = cache.offset
        prev_tail_k = cache.tail_k
        prev_tail_v = cache.tail_v
        cache.append_kv(keys, values)

        if sparse_dec:
            sel_k, sel_v = cache.fetch_sparse_qsa_decode(
                selection.selected_blocks,
                overlap_arrays=(queries, keys, values, gate),
            )
            output = mx.fast.scaled_dot_product_attention(
                queries, sel_k, sel_v, scale=self.scale, mask=None
            )
            output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)
            return self.o_proj(output * mx.sigmoid(gate))

        if selection is None:
            all_k, all_v = cache.fetch_all()
            if isinstance(mask, mx.array):
                mask = mask[..., : cache.offset]
            output = mx.fast.scaled_dot_product_attention(
                queries, all_k, all_v, scale=self.scale, mask=mask
            )
            output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)
            out = self.o_proj(output * mx.sigmoid(gate))
            if L > 1 and cache.offset > 2048:
                mx.eval(out)
            return out

        sparse_candidate = selection.zero_padding and standard_causal_mask
        if (
            sparse_candidate
            and cache.sparse_prefill
            and B == 1
            and L > 1
            and past_offset > 0
            and queries.dtype in (mx.bfloat16, mx.float16)
            and cache.head_dim % 32 == 0
            and selection.selected_blocks.shape[-1] > 0
        ):
            eff_k, eff_v, eff_blocks, eff_query_ends = cache.fetch_sparse_qsa_prefill(
                selection.selected_blocks,
                selection.query_ends,
                past_offset,
                prev_tail_k,
                prev_tail_v,
                keys,
                values,
            )
        else:
            eff_k, eff_v = cache.fetch_all()
            eff_blocks = selection.selected_blocks
            eff_query_ends = selection.query_ends
        qsa_mask = None if sparse_candidate else self.indexer.build_mask(selection)
        if qsa_mask is not None and not standard_causal_mask and isinstance(mask, mx.array):
            mask = mask[..., : cache.offset]
            if mask.dtype == mx.bool_:
                qsa_mask = mask & qsa_mask
            else:
                qsa_mask = mask + mx.where(qsa_mask, 0.0, -mx.inf).astype(mask.dtype)

        output = dispatch_qsa_attention(
            queries,
            eff_k,
            eff_v,
            eff_blocks,
            eff_query_ends,
            cache=cache,
            scale=self.scale,
            block_size=self.indexer.compress_ratio,
            causal=standard_causal_mask,
            mask=None if sparse_candidate else qsa_mask,
            mask_factory=lambda: self.indexer.build_mask(selection),
        )
        output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)
        out = self.o_proj(output * mx.sigmoid(gate))
        if L > 1 and cache.offset > 2048:
            mx.eval(out)
        return out

    def ssd_aware_bi_qsa(
        self: Qwen4ExpBatchInvariantForward,
        attention: Qwen4ExpAttention,
        hidden_states: mx.array,
        cache: Optional[Any],
        position_ids: Optional[mx.array],
        mask: Optional[mx.array],
    ) -> mx.array:
        if not isinstance(cache, MFlashSsdQsaCache) or hidden_states.shape[0] != 1:
            return orig_bi_qsa(self, attention, hidden_states, cache, position_ids, mask)

        L = int(hidden_states.shape[1])
        standard_causal = mask is None or (isinstance(mask, str) and mask == "causal")
        past_index_len = getattr(cache, "index_offset", getattr(cache, "offset", 0))
        sparse_start = (
            attention.indexer.block_topk + 1
        ) * attention.indexer.compress_ratio
        sparse_active = (
            not isinstance(past_index_len, mx.array)
            and int(past_index_len) + 1 >= sparse_start
        )
        crosses_sparse_start = (
            not isinstance(past_index_len, mx.array)
            and int(past_index_len) + 1
            < sparse_start
            <= int(past_index_len) + L
        )
        step = 1 if crosses_sparse_start else 8
        if L > step and standard_causal and (sparse_active or crosses_sparse_start):
            return mx.concatenate(
                [
                    self._qsa_attention(
                        attention,
                        hidden_states[:, idx : idx + step],
                        cache,
                        None if position_ids is None else position_ids[..., idx : idx + step],
                        None,
                    )
                    for idx in range(0, L, step)
                ],
                axis=1,
            )

        projected = self._linear(attention.indexer.index_qk_proj, hidden_states)
        selection = None
        if L <= 8:
            selection = attention.indexer.select_from_projected(
                projected, cache, position_ids
            )
            sparse_decode = (
                selection is not None
                and selection.key_len // attention.indexer.compress_ratio
                > attention.indexer.block_topk
            )
            if sparse_decode and not cache._can_use_gpu_direct():
                mx.async_eval(selection.selected_blocks)
        else:
            qsa_mask = attention.indexer.from_projected(projected, cache, position_ids)
            sparse_decode = False

        q_proj, keys, values = self._linears(
            (attention.q_proj, attention.k_proj, attention.v_proj), hidden_states
        )
        queries, keys, values, gate = _prepare_qkv_for_ssd(
            attention, q_proj, keys, values, cache, position_ids, None
        )
        past_offset = cache.offset
        prev_tk = cache.tail_k
        prev_tv = cache.tail_v
        cache.append_kv(keys, values)

        if L > 8:
            sel_k, sel_v = cache.fetch_all()
            if qsa_mask is not None:
                if standard_causal:
                    attn_mask = qsa_mask
                elif isinstance(mask, mx.array):
                    m = mask[..., : cache.offset]
                    if m.dtype == mx.bool_:
                        attn_mask = m & qsa_mask
                    else:
                        attn_mask = m + mx.where(qsa_mask, 0.0, -mx.inf).astype(m.dtype)
                else:
                    attn_mask = qsa_mask
            elif isinstance(mask, mx.array):
                attn_mask = mask[..., : cache.offset]
            else:
                attn_mask = "causal" if standard_causal else mask
            output = mx.fast.scaled_dot_product_attention(
                queries, sel_k, sel_v, scale=attention.scale, mask=attn_mask
            )
        elif not sparse_decode:
            sel_k, sel_v = cache.fetch_all()
            if isinstance(mask, mx.array):
                attn_mask = mask[..., : cache.offset]
            elif standard_causal and L > 1:
                attn_mask = "causal"
            else:
                attn_mask = None
            output = mx.fast.scaled_dot_product_attention(
                queries, sel_k, sel_v, scale=attention.scale, mask=attn_mask
            )
        elif L == 1:
            sel_k, sel_v = cache.fetch_sparse_qsa_decode(selection.selected_blocks)
            output = mx.fast.scaled_dot_product_attention(
                queries, sel_k, sel_v, scale=attention.scale, mask=None
            )
        else:
            sparse_candidate = selection.zero_padding and standard_causal
            if sparse_candidate:
                output = cache.attend_sparse_qsa_verify(
                    queries,
                    selection.selected_blocks,
                    past_offset,
                    prev_tk,
                    prev_tv,
                    keys,
                    values,
                    attention.scale,
                )
            else:
                eff_k, eff_v = cache.fetch_all()
                qsa_mask = attention.indexer.build_mask(selection)
                if qsa_mask is not None and not standard_causal and isinstance(mask, mx.array):
                    m = mask[..., : cache.offset]
                    if m.dtype == mx.bool_:
                        qsa_mask = m & qsa_mask
                    else:
                        qsa_mask = m + mx.where(qsa_mask, 0.0, -mx.inf).astype(m.dtype)
                output = dispatch_qsa_attention(
                    queries,
                    eff_k,
                    eff_v,
                    selection.selected_blocks,
                    selection.query_ends,
                    cache=cache,
                    scale=attention.scale,
                    block_size=attention.indexer.compress_ratio,
                    causal=standard_causal,
                    mask=qsa_mask,
                    mask_factory=lambda: attention.indexer.build_mask(selection),
                    allow_sparse_decode=True,
                )

        output = output.transpose(0, 2, 1, 3).reshape(1, L, -1)
        return self._linear(attention.o_proj, output * mx.sigmoid(gate))

    def ssd_aware_lm_call(
        self: Qwen4ExpLanguageModel,
        inputs: mx.array,
        inputs_embeds: Optional[mx.array] = None,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
        **kwargs,
    ):
        if (
            inputs is None
            or inputs_embeds is not None
            or getattr(inputs, "shape", None) != (1, 1)
            or cache is None
        ):
            return orig_lm_call(
                self, inputs, inputs_embeds=inputs_embeds, mask=mask, cache=cache, **kwargs
            )

        qsa_caches = [c for c in cache if isinstance(c, MFlashSsdQsaCache)]
        if not qsa_caches:
            return orig_lm_call(
                self, inputs, inputs_embeds=inputs_embeds, mask=mask, cache=cache, **kwargs
            )
        eng = qsa_caches[0].engine
        if (
            not qsa_caches[0].gpu_direct_hit
            or getattr(eng, "mlx_block_to_slot", None) is None
            or eng.eviction_count() == 0
            or getattr(eng, "_in_optimistic_pass", False)
        ):
            return orig_lm_call(
                self, inputs, inputs_embeds=inputs_embeds, mask=mask, cache=cache, **kwargs
            )

        if getattr(eng, "_optimistic_ready", False):
            saved_arrays = [
                (
                    c,
                    list(c.cache),
                    getattr(c, "_left_padding_advance", 0),
                    getattr(c, "_lengths_advance", 0),
                )
                for c in cache
                if not isinstance(c, MFlashSsdQsaCache)
                and hasattr(c, "cache")
                and isinstance(c.cache, list)
            ]
            eng._optimistic_miss_flags = []
            eng._in_optimistic_pass = True
            try:
                out = orig_lm_call(
                    self, inputs, inputs_embeds=inputs_embeds, mask=mask, cache=cache, **kwargs
                )
                miss_flags = list(eng._optimistic_miss_flags)
            finally:
                eng._in_optimistic_pass = False
                eng._optimistic_miss_flags = []

            if miss_flags:
                any_miss = mx.any(mx.stack(miss_flags))
                to_eval = [any_miss]
                if out.logits is not None:
                    to_eval.append(out.logits)
                elif out.hidden_states is not None:
                    to_eval.append(out.hidden_states[-1])
                mx.eval(*to_eval)
                if not bool(any_miss.item()):
                    eng.optimistic_decode_hits = getattr(eng, "optimistic_decode_hits", 0) + 1
                    return out
                # Optimistic pass hit a cold block: roll back linear + QSA caches and replay exact
                for c, prev_cache, lpa, lna in saved_arrays:
                    c.cache[:] = prev_cache
                    c._left_padding_advance = lpa
                    c._lengths_advance = lna
                for q in qsa_caches:
                    q.trim(1)
                eng.optimistic_decode_rollbacks = (
                    getattr(eng, "optimistic_decode_rollbacks", 0) + 1
                )
                eng._optimistic_ready = False
                eng._step_ssd_misses = 0
                return orig_lm_call(
                    self, inputs, inputs_embeds=inputs_embeds, mask=mask, cache=cache, **kwargs
                )
            eng.optimistic_decode_hits = getattr(eng, "optimistic_decode_hits", 0) + 1
            return out

        eng._step_ssd_misses = 0
        before_dyn = qsa_caches[0].dynamic_gpu_gather_calls
        out = orig_lm_call(
            self, inputs, inputs_embeds=inputs_embeds, mask=mask, cache=cache, **kwargs
        )
        if (
            eng._step_ssd_misses == 0
            and qsa_caches[0].dynamic_gpu_gather_calls > before_dyn
        ):
            eng._optimistic_ready = True
        return out

    Qwen4ExpAttention.__call__ = ssd_aware_call
    Qwen4ExpBatchInvariantForward._qsa_attention = ssd_aware_bi_qsa
    Qwen4ExpLanguageModel.__call__ = ssd_aware_lm_call
    Qwen4ExpQSAIndexer.select_from_projected = ssd_aware_select_from_projected
    _PATCHED = True


def make_qwen4_ssd_cache(
    language_model: Any,
    engine: MFlashKvEngine,
    *,
    config: Optional[MFlashSsdConfig] = None,
    quant_bits: int = 16,
    kv_group_size: int = 64,
    compact_indexer: bool = True,
    index_quant_bits: int = 16,
    warm_writes: bool = True,
    gpu_direct_hit: bool = False,
    sparse_prefill: bool = True,
    async_prefetch: bool = False,
    ple_cache_rows: Optional[int] = None,
) -> list[Any]:
    """Create hybrid cache list: DeltaNet ArraysCache in RAM + MFlashSsdQsaCache on SSD."""
    if config is not None:
        quant_bits = config.quant_bits
        kv_group_size = config.kv_group_size
        compact_indexer = config.compact_indexer
        index_quant_bits = config.index_quant_bits
        warm_writes = config.warm_writes
        gpu_direct_hit = config.gpu_direct_hit
        sparse_prefill = config.sparse_prefill
        async_prefetch = config.async_prefetch
        if ple_cache_rows is None:
            ple_cache_rows = config.ple_cache_rows

    install_qwen4_ssd_hook()
    if ple_cache_rows is not None:
        set_qwen4_ple_cache_rows(language_model, int(ple_cache_rows))
    inner: Qwen4ExpModel = language_model.model
    args = language_model.args
    caches: list[Any] = []
    qsa_caches: list[MFlashSsdQsaCache] = []
    for idx, layer in enumerate(inner.layers):
        if layer.is_linear:
            caches.append(ArraysCache(size=4 if "ple" in layer else 2))
        else:
            q_cache = MFlashSsdQsaCache(
                engine=engine,
                layer_idx=idx,
                num_kv_heads=args.num_key_value_heads,
                head_dim=args.head_dim,
                quant_bits=quant_bits,
                kv_group_size=kv_group_size,
                compact_indexer=compact_indexer,
                index_quant_bits=index_quant_bits,
                warm_writes=warm_writes,
                gpu_direct_hit=gpu_direct_hit,
                sparse_prefill=sparse_prefill,
                async_prefetch=async_prefetch,
            )
            caches.append(q_cache)
            qsa_caches.append(q_cache)
    for i, q_cache in enumerate(qsa_caches):
        q_cache._next_qsa_cache = qsa_caches[(i + 1) % len(qsa_caches)]
    return caches


def create_qwen4_ssd_session(
    language_model: Any,
    config: MFlashSsdConfig,
) -> tuple[MFlashKvEngine, list[Any]]:
    """Open an MLX zero-copy engine and create Qwen4 hybrid SSD caches from `config`."""
    args = language_model.args
    if config.num_kv_heads != args.num_key_value_heads or config.head_dim != args.head_dim:
        config = MFlashSsdConfig(
            store_path=config.store_path,
            quant_bits=config.quant_bits,
            kv_group_size=config.kv_group_size,
            compact_indexer=config.compact_indexer,
            index_quant_bits=config.index_quant_bits,
            warm_writes=config.warm_writes,
            gpu_direct_hit=config.gpu_direct_hit,
            sparse_prefill=config.sparse_prefill,
            async_prefetch=config.async_prefetch,
            ple_cache_rows=config.ple_cache_rows,
            hot_pool_mib=config.hot_pool_mib,
            cache_slots=config.cache_slots,
            block_bytes=config.block_bytes,
            max_disk_bytes=config.max_disk_bytes,
            num_kv_heads=args.num_key_value_heads,
            head_dim=args.head_dim,
        )
    engine = open_mlx_zero_copy_engine(config=config)
    caches = make_qwen4_ssd_cache(language_model, engine, config=config)
    return engine, caches


def load_qwen4_mtp_drafter(model_path: str | Path) -> Any:
    """Load the bundled Qwen4-Exp Multi-Token Prediction (MTP) drafter from a checkpoint."""
    from mlx_vlm.speculative.drafters.qwen4_exp_mtp.split import Qwen4ExpMTPSplitter

    p = Path(model_path)
    cfg = json.loads((p / "config.json").read_text())
    return Qwen4ExpMTPSplitter().load(p, source_config=cfg)


def generate_qwen4_mtp_ssd(
    language_model: Any,
    draft_model: Any,
    caches: list[Any],
    prompt_ids: list[int],
    max_new_tokens: int = 32,
    *,
    draft_block_size: int = 4,
    eos_ids: Optional[set[int]] = None,
    chunk_size: int = 512,
    clear_cache_interval: int = 4096,
    lookup_prefix_ids: Optional[list[int]] = None,
) -> tuple[list[int], dict[str, Any]]:
    """Prefill in chunks and decode with native Qwen4 MTP speculative verification over SSD KV."""
    import time
    from mlx_vlm.speculative.mtp import _mtp_rounds

    if max_new_tokens <= 0:
        return [], {"prefill_tok_s": 0.0, "decode_tok_s": 0.0, "steady_decode_tok_s": 0.0}

    n_prompt = len(prompt_ids)
    t_pf0 = time.perf_counter()
    pos = 0
    last_out = None
    last_chunk: list[int] = []
    while pos < n_prompt:
        end = min(pos + chunk_size, n_prompt)
        last_chunk = prompt_ids[pos:end]
        chunk_mx = mx.array([last_chunk], dtype=mx.int32)
        if end == n_prompt:
            last_out = language_model(
                chunk_mx,
                cache=caches,
                return_hidden=True,
                return_shared_kv=True,
            )
            mx.eval(last_out.logits, last_out.hidden_states[-1])
        else:
            out = language_model(chunk_mx, cache=caches)
            mx.eval(out.logits[0, -1])
        pos = end
        if clear_cache_interval > 0 and (pos % clear_cache_interval == 0 or pos == n_prompt):
            mx.clear_cache()
    t_pf1 = time.perf_counter()
    prefill_s = t_pf1 - t_pf0

    first_logits = last_out.logits[0, -1]
    first_tok = int(mx.argmax(first_logits, axis=-1).item())
    hidden = last_out.hidden_states[-1]
    prompt_tail_mx = mx.array([last_chunk], dtype=mx.int32)
    mx.eval(hidden)

    generated: list[int] = [first_tok]
    if eos_ids and first_tok in eos_ids:
        return generated, {
            "prefill_s": prefill_s,
            "prefill_tok_s": round(n_prompt / max(prefill_s, 1e-9), 1),
            "decode_tok_s": 0.0,
            "steady_decode_tok_s": 0.0,
            "acceptance_rate": None,
            "mean_accepted_tokens": None,
            "mtp_rounds": 0,
            "total_accepted_drafts": 0,
            "mean_tokens_per_round": 0.0,
            "draft_acceptance_rate": 0.0,
        }

    mtp_rounds = 0
    total_accepted_drafts = 0
    total_proposed_drafts = 0
    total_emitted_in_rounds = 0
    orig_accept = getattr(draft_model, "accept_verified_tokens", None)

    if callable(orig_accept):
        def _tracked_accept(
            verify_hidden,
            draft_tokens,
            accepted,
            new_tokens,
            sampler,
            token_dtype=mx.int32,
            greedy=False,
        ):
            nonlocal mtp_rounds, total_accepted_drafts, total_proposed_drafts, total_emitted_in_rounds
            mtp_rounds += 1
            total_accepted_drafts += int(accepted)
            total_proposed_drafts += int(draft_tokens.shape[1]) if draft_tokens is not None else 0
            total_emitted_in_rounds += len(new_tokens) if new_tokens is not None else 0
            return orig_accept(
                verify_hidden,
                draft_tokens,
                accepted,
                new_tokens,
                sampler,
                token_dtype,
                greedy,
            )

        draft_model.accept_verified_tokens = _tracked_accept

    t_dec0 = time.perf_counter()
    t_steady0: Optional[float] = None
    try:
        gen_iter = _mtp_rounds(
            language_model,
            draft_model,
            caches,
            hidden,
            getattr(last_out, "shared_kv_states", None) or {},
            prompt_tokens=prompt_tail_mx if n_prompt <= chunk_size else None,
            first_bonus=first_tok,
            max_tokens=max_new_tokens,
            sampler=lambda lg: mx.argmax(lg, axis=-1),
            draft_block_size=draft_block_size,
            token_dtype=mx.int32,
            greedy_sampling=True,
        )
        for idx_tok, (tok_id, _) in enumerate(gen_iter):
            if idx_tok == 1:
                t_steady0 = time.perf_counter()
            generated.append(int(tok_id))
            if eos_ids and int(tok_id) in eos_ids:
                break
    finally:
        if callable(orig_accept):
            draft_model.accept_verified_tokens = orig_accept
    t_dec1 = time.perf_counter()

    n_step = max(0, len(generated) - 1)
    decode_s = t_dec1 - t_dec0
    steady_s = (t_dec1 - t_steady0) if (t_steady0 is not None and n_step > 1) else decode_s
    steady_n = max(1, n_step - 1) if (t_steady0 is not None and n_step > 1) else n_step

    stats_fn = getattr(draft_model, "stats", None)
    d_stats = stats_fn() if callable(stats_fn) else {}
    return generated, {
        "prefill_s": round(prefill_s, 3),
        "prefill_tok_s": round(n_prompt / max(prefill_s, 1e-9), 1),
        "decode_s": round(decode_s, 3),
        "decode_tok_s": round(n_step / max(decode_s, 1e-9), 1) if n_step > 0 else 0.0,
        "steady_decode_tok_s": round(steady_n / max(steady_s, 1e-9), 1) if n_step > 0 else 0.0,
        "mtp_rounds": mtp_rounds,
        "total_accepted_drafts": total_accepted_drafts,
        "mean_tokens_per_round": round(total_emitted_in_rounds / mtp_rounds, 3) if mtp_rounds > 0 else 0.0,
        "draft_acceptance_rate": round(total_accepted_drafts / total_proposed_drafts, 3) if total_proposed_drafts > 0 else 0.0,
        "drafter_stats": d_stats,
    }


class PromptLookupDrafter:
    """Zero-RAM MoE-aware n-gram suffix drafter for prompt-lookup speculative decoding."""

    def __init__(
        self,
        min_ngram: int = 3,
        max_ngram: int = 6,
        max_draft: int = 6,
        cooldown_on_reject: int = 2,
    ) -> None:
        if min_ngram < 1 or max_ngram < min_ngram:
            raise ValueError(f"Invalid ngram bounds min={min_ngram}, max={max_ngram}")
        if max_draft < 1:
            raise ValueError(f"max_draft must be >= 1, got {max_draft}")
        self.min_ngram = int(min_ngram)
        self.max_ngram = int(max_ngram)
        self.max_draft = int(max_draft)
        self.cooldown_on_reject = max(0, int(cooldown_on_reject))
        self.tokens: list[int] = []
        self._index: dict[int, dict[tuple[int, ...], tuple[int, int]]] = {
            n: {} for n in range(self.min_ngram, self.max_ngram + 1)
        }
        self._cooldown: int = 0

    def feed(self, new_tokens: list[int]) -> None:
        """Incrementally append tokens and index all newly completed n-grams."""
        if not new_tokens:
            return
        start = len(self.tokens)
        self.tokens.extend(int(t) for t in new_tokens)
        end = len(self.tokens)
        toks = self.tokens
        for idx in range(start, end):
            pos = idx + 1
            for n in range(self.min_ngram, self.max_ngram + 1):
                if pos >= n:
                    key = tuple(toks[pos - n : pos])
                    bucket = self._index[n]
                    prev = bucket.get(key)
                    bucket[key] = (-1 if prev is None else prev[1], pos)

    def propose(self, max_draft: Optional[int] = None) -> tuple[list[int], int]:
        """Return (draft_tokens, matched_n) from the longest prior matching suffix."""
        cap = self.max_draft if max_draft is None else min(self.max_draft, int(max_draft))
        cur_len = len(self.tokens)
        if cap <= 0 or cur_len < self.min_ngram:
            return [], 0
        min_n = min(self.max_ngram, 4) if self._cooldown > 0 else self.min_ngram
        toks = self.tokens
        for n in range(self.max_ngram, min_n - 1, -1):
            if cur_len < n:
                continue
            entry = self._index[n].get(tuple(toks[-n:]))
            if entry is None:
                continue
            prev_pos, latest_pos = entry
            pos = prev_pos if latest_pos == cur_len else latest_pos
            if pos < 0 or pos >= cur_len:
                continue
            avail = cur_len - pos
            if n >= 4:
                k = min(cap, avail)
            elif n == 3:
                k = min(cap, 4, avail)
            else:
                k = min(cap, 3, avail)
            if k > 0:
                return list(toks[pos : pos + k]), n
        return [], 0

    def record_outcome(self, accepted: int, proposed: int) -> None:
        if proposed > 0 and accepted == 0:
            self._cooldown = self.cooldown_on_reject
        elif accepted >= 2:
            self._cooldown = 0
        elif self._cooldown > 0:
            self._cooldown -= 1

    def tick_single_token(self) -> None:
        if self._cooldown > 0:
            self._cooldown -= 1


def make_thinking_budget_criteria(
    tokenizer: Any,
    thinking_budget: int,
    *,
    closing_message: str = "\nOkay, I've thought enough. Let me act now.\n",
    thinking_start_token: str = "<think>",
    thinking_end_token: str = "</think>",
    prompt_preopens_thinking: bool = True,
) -> Any:
    """Create an ``mlx_vlm.utils.ThinkingBudgetCriteria`` with an optional wrap-up cue."""
    from mlx_vlm.utils import ThinkingBudgetCriteria

    criteria = ThinkingBudgetCriteria(
        tokenizer=tokenizer,
        thinking_budget=int(thinking_budget),
        thinking_start_token=thinking_start_token,
        thinking_end_token=thinking_end_token,
        enable_thinking=True,
        prompt_preopens_thinking=prompt_preopens_thinking,
    )
    if closing_message:
        msg_ids = list(tokenizer.encode(closing_message, add_special_tokens=False))
        criteria._forced_sequence = msg_ids + [int(criteria.thinking_end_token_id)]
    return criteria


def _sample_token_from_logits(
    logits_1d: mx.array,
    *,
    temperature: float,
    top_p: float = 0.95,
    top_k: int = 20,
    presence_penalty: float = 0.0,
    seen_tokens: Optional[set[int]] = None,
) -> int:
    """Sample or greedily pick one token ID from 1D logits in MLX."""
    logits = logits_1d.reshape(-1).astype(mx.float32)
    if presence_penalty > 0.0 and seen_tokens:
        seen_idx = mx.array(sorted(seen_tokens), dtype=mx.int32)
        logits = logits.at[seen_idx].add(-float(presence_penalty))

    if temperature <= 0.0:
        tok_arr = mx.argmax(logits, axis=-1)
        mx.eval(tok_arr)
        return int(tok_arr.item())

    vocab_size = int(logits.shape[0])
    if 0 < top_k < vocab_size:
        top_idx = mx.argpartition(-logits, kth=top_k - 1)[:top_k]
        cand_logits = logits[top_idx]
    else:
        top_idx = None
        cand_logits = logits

    scaled = cand_logits / float(temperature)
    if 0.0 < top_p < 1.0:
        order = mx.argsort(-scaled)
        sorted_logits = scaled[order]
        probs = mx.softmax(sorted_logits, axis=-1)
        cumprobs = mx.cumsum(probs, axis=-1)
        keep = (cumprobs - probs) < float(top_p)
        masked = mx.where(keep, sorted_logits, -1e9)
        picked_pos = mx.random.categorical(masked)
        picked_local = order[picked_pos]
    else:
        picked_local = mx.random.categorical(scaled)

    tok_arr = top_idx[picked_local] if top_idx is not None else picked_local
    mx.eval(tok_arr)
    return int(tok_arr.item())


class VisionFeatureCache:
    """Bounded LRU cache for evaluated vision-tower hidden states keyed by image hash."""

    def __init__(self, max_entries: int = 16) -> None:
        self.max_entries = max(1, int(max_entries))
        self._entries: OrderedDict[str, mx.array] = OrderedDict()

    def get(self, key: Optional[str]) -> Optional[mx.array]:
        if key is None:
            return None
        val = self._entries.get(key)
        if val is not None:
            self._entries.move_to_end(key)
        return val

    def put(self, key: str, value: mx.array) -> None:
        if not key:
            return
        self._entries[key] = value
        self._entries.move_to_end(key)
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)


def _clone_opt_mx(arr: Optional[mx.array], to_eval: Optional[list[mx.array]] = None) -> Optional[mx.array]:
    if arr is None:
        return None
    cloned = mx.array(arr)
    if to_eval is not None:
        to_eval.append(cloned)
    return cloned


def snapshot_qwen4_session_state(caches: list[Any], language_model: Any) -> dict[str, Any]:
    """Snapshot QSA offsets/tail metadata and DeltaNet ArraysCache state for fast rewind."""
    qsa_snap: dict[int, tuple[int, Optional[mx.array], Optional[mx.array], int, int]] = {}
    arr_snap: dict[int, tuple[list[Optional[mx.array]], Any, Any]] = {}
    to_eval: list[mx.array] = []

    for idx, c in enumerate(caches):
        if isinstance(c, MFlashSsdQsaCache):
            qsa_snap[idx] = (
                int(c.offset),
                _clone_opt_mx(c._index_raw_tail, to_eval),
                _clone_opt_mx(c._index_pos_tail, to_eval),
                int(c._index_tail_start),
                int(c._index_total_len),
            )
        elif hasattr(c, "cache") and isinstance(c.cache, list):
            arr_snap[idx] = (
                [_clone_opt_mx(a, to_eval) for a in c.cache],
                getattr(c, "_left_padding_advance", 0),
                getattr(c, "_lengths_advance", 0),
            )

    if to_eval:
        mx.eval(*to_eval)

    return {
        "qsa": qsa_snap,
        "arrays": arr_snap,
        "position_ids": getattr(language_model, "_position_ids", None),
        "rope_deltas": getattr(language_model, "_rope_deltas", None),
    }


def restore_qwen4_session_state(
    caches: list[Any], language_model: Any, snapshot: dict[str, Any]
) -> None:
    """Restore SSD QSA caches, DeltaNet ArraysCaches, and mRoPE state from a snapshot."""
    for idx, (target_off, raw_tail, pos_tail, tail_start, total_len) in snapshot["qsa"].items():
        c = caches[idx]
        trim_n = int(c.offset) - int(target_off)
        if trim_n > 0:
            c.trim(trim_n)
        elif trim_n < 0:
            raise ValueError(f"Cannot restore snapshot forward: offset={c.offset} < target={target_off}")
        if c.compact_indexer:
            c._index_raw_tail = _clone_opt_mx(raw_tail)
            c._index_pos_tail = _clone_opt_mx(pos_tail)
            c._index_tail_start = int(tail_start)
            c._index_total_len = int(total_len)

    for idx, (arrs, lpa, lna) in snapshot["arrays"].items():
        c = caches[idx]
        c.cache[:] = [_clone_opt_mx(a) for a in arrs]
        c._left_padding_advance = lpa
        c._lengths_advance = lna

    if hasattr(language_model, "_position_ids"):
        language_model._position_ids = snapshot.get("position_ids")
    if hasattr(language_model, "_rope_deltas"):
        language_model._rope_deltas = snapshot.get("rope_deltas")


def generate_qwen4_speculative_ssd(
    language_model: Any,
    caches: list[Any],
    prompt_ids: list[int],
    max_new_tokens: int = 64,
    *,
    mode: str = "prompt_lookup",
    draft_model: Optional[Any] = None,
    max_draft_tokens: int = 6,
    min_ngram: int = 3,
    max_ngram: int = 6,
    cooldown_on_reject: int = 2,
    draft_block_size: int = 4,
    use_fused_greedy: bool = True,
    eos_ids: Optional[set[int]] = None,
    chunk_size: int = 512,
    clear_cache_interval: int = 4096,
    lookup_prefix_ids: Optional[list[int]] = None,
    vlm_model: Optional[Any] = None,
    pixel_values: Optional[mx.array] = None,
    image_grid_thw: Optional[mx.array] = None,
    video_grid_thw: Optional[mx.array] = None,
    attention_mask: Optional[mx.array] = None,
    vision_cache: Optional[Any] = None,
    image_key: Optional[str] = None,
    snapshot_at_prefill_index: Optional[int] = None,
    snapshot_out: Optional[dict[str, Any]] = None,
    temperature: float = 0.0,
    top_p: float = 0.95,
    top_k: int = 20,
    presence_penalty: float = 0.0,
    thinking_budget_criteria: Optional[Any] = None,
) -> tuple[list[int], dict[str, Any]]:
    """Chunked prefill and SSD decode in 'prompt_lookup', 'single', or 'mtp' mode."""
    import time

    if mode not in ("prompt_lookup", "single", "mtp"):
        raise ValueError(f"Unsupported mode={mode!r}; expected 'prompt_lookup', 'single', or 'mtp'.")
    if mode == "mtp":
        if draft_model is None:
            raise ValueError("mode='mtp' requires draft_model.")
        return generate_qwen4_mtp_ssd(
            language_model,
            draft_model,
            caches,
            prompt_ids,
            max_new_tokens=max_new_tokens,
            draft_block_size=draft_block_size,
            eos_ids=eos_ids,
            chunk_size=chunk_size,
            clear_cache_interval=clear_cache_interval,
        )

    if max_new_tokens <= 0:
        return [], {
            "vision_s": 0.0,
            "prefill_s": 0.0,
            "prefill_tok_s": 0.0,
            "decode_s": 0.0,
            "decode_tok_s": 0.0,
            "steady_decode_tok_s": 0.0,
            "tail32_decode_tok_s": 0.0,
            "single_token_steps": 0,
            "spec_rounds": 0,
            "total_proposed_drafts": 0,
            "total_accepted_drafts": 0,
            "draft_acceptance_rate": 0.0,
            "mean_tokens_per_spec_round": 0.0,
            "mean_tokens_per_step": 0.0,
            "thinking_budget_triggered": False,
        }

    use_sampling = (temperature > 0.0) or (presence_penalty > 0.0)
    seen_tokens: Optional[set[int]] = set() if presence_penalty > 0.0 else None

    past_offset = next(
        (
            int(getattr(c, "offset", 0))
            for c in caches
            if hasattr(c, "offset") and isinstance(getattr(c, "offset", 0), int)
        ),
        0,
    )
    full_inputs_embeds: Optional[mx.array] = None
    full_position_ids: Optional[mx.array] = None
    rope_deltas: Optional[mx.array] = None
    vision_s = 0.0
    if pixel_values is not None:
        if vlm_model is None:
            raise ValueError("pixel_values requires vlm_model.")
        t_vis0 = time.perf_counter()
        full_ids_mx = mx.array([prompt_ids], dtype=mx.int32)
        emb_kwargs: dict[str, Any] = {}
        if image_grid_thw is not None:
            emb_kwargs["image_grid_thw"] = image_grid_thw
        if video_grid_thw is not None:
            emb_kwargs["video_grid_thw"] = video_grid_thw
        if attention_mask is not None:
            emb_kwargs["mask"] = attention_mask
        if vision_cache is not None:
            emb_kwargs["vision_cache"] = vision_cache
        if image_key is not None:
            emb_kwargs["_image_key"] = image_key
        emb_features = vlm_model.get_input_embeddings(
            full_ids_mx, pixel_values=pixel_values, **emb_kwargs
        )
        full_inputs_embeds = emb_features.inputs_embeds
        full_position_ids = emb_features.position_ids
        rope_deltas = emb_features.rope_deltas
        mx.eval(full_inputs_embeds, full_position_ids, rope_deltas)
        del emb_features
        mx.clear_cache()
        vision_s = time.perf_counter() - t_vis0
        language_model._position_ids = full_position_ids
        language_model._rope_deltas = rope_deltas
    elif past_offset == 0:
        if hasattr(language_model, "_position_ids"):
            language_model._position_ids = None
        if hasattr(language_model, "_rope_deltas"):
            language_model._rope_deltas = None

    n_prompt = len(prompt_ids)
    t_pf0 = time.perf_counter()
    pos = 0
    first_tok = 0
    while pos < n_prompt:
        end = min(pos + chunk_size, n_prompt)
        if snapshot_at_prefill_index is not None and pos < snapshot_at_prefill_index < end:
            end = int(snapshot_at_prefill_index)
        chunk_mx = mx.array([prompt_ids[pos:end]], dtype=mx.int32)
        if full_inputs_embeds is not None:
            chunk_embeds = full_inputs_embeds[:, pos:end, :]
            chunk_pos = (
                full_position_ids[:, :, pos:end]
                if full_position_ids.ndim == 3
                else full_position_ids[:, pos:end]
            )
            out = language_model(
                chunk_mx,
                inputs_embeds=chunk_embeds,
                position_ids=chunk_pos,
                cache=caches,
                rope_deltas=rope_deltas,
            )
        else:
            out = language_model(chunk_mx, cache=caches)
        if end == n_prompt:
            if use_sampling:
                first_tok = _sample_token_from_logits(
                    out.logits[0, -1],
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    presence_penalty=presence_penalty,
                    seen_tokens=seen_tokens,
                )
            else:
                tok_arr = mx.argmax(out.logits[0, -1], axis=-1)
                mx.eval(tok_arr)
                first_tok = int(tok_arr.reshape(-1).item())
        else:
            mx.eval(out.logits[0, -1])
        if (
            snapshot_out is not None
            and snapshot_at_prefill_index is not None
            and end == snapshot_at_prefill_index
        ):
            snapshot_out.clear()
            snapshot_out.update(snapshot_qwen4_session_state(caches, language_model))
        pos = end
        if clear_cache_interval > 0 and (pos % clear_cache_interval == 0 or pos == n_prompt):
            mx.clear_cache()
    full_inputs_embeds = None
    if pixel_values is not None:
        mx.clear_cache()
    t_pf1 = time.perf_counter()
    prefill_s = t_pf1 - t_pf0

    generated: list[int] = [first_tok]
    if seen_tokens is not None:
        seen_tokens.add(first_tok)
    thinking_budget_triggered = False
    if eos_ids and first_tok in eos_ids:
        return generated, {
            "vision_s": round(vision_s, 3),
            "prefill_s": round(prefill_s, 3),
            "prefill_tok_s": round(n_prompt / max(prefill_s, 1e-9), 1),
            "decode_s": 0.0,
            "decode_tok_s": 0.0,
            "steady_decode_tok_s": 0.0,
            "tail32_decode_tok_s": 0.0,
            "single_token_steps": 0,
            "spec_rounds": 0,
            "total_proposed_drafts": 0,
            "total_accepted_drafts": 0,
            "draft_acceptance_rate": 0.0,
            "mean_tokens_per_spec_round": 0.0,
            "mean_tokens_per_step": 0.0,
            "thinking_budget_triggered": thinking_budget_triggered,
        }

    if thinking_budget_criteria is not None:
        if thinking_budget_criteria(first_tok) is not None:
            thinking_budget_triggered = True

    drafter: Optional[PromptLookupDrafter] = None
    if mode == "prompt_lookup" and not use_sampling:
        drafter = PromptLookupDrafter(
            min_ngram=min_ngram,
            max_ngram=max_ngram,
            max_draft=min(7, max_draft_tokens),
            cooldown_on_reject=cooldown_on_reject,
        )
        if lookup_prefix_ids:
            drafter.feed(lookup_prefix_ids)
        drafter.feed(prompt_ids)
        drafter.feed([first_tok])

    fused_fn = (
        getattr(language_model, "fused_greedy_decode", None)
        if (use_fused_greedy and not use_sampling)
        else None
    )
    verify_hidden_fn = getattr(language_model, "speculative_verify_hidden", None)
    argmax_hidden_fn = getattr(language_model, "speculative_argmax_from_hidden", None)
    logits_hidden_fn = getattr(language_model, "speculative_logits_from_hidden", None)

    single_token_steps = 0
    spec_rounds = 0
    total_proposed_drafts = 0
    total_accepted_drafts = 0
    total_emitted_in_spec = 0
    decode_steps = 0
    tail_target_start = max(2, max_new_tokens - 32)
    t_steady0: Optional[float] = None
    steady_start_toks = 1
    t_tail32: Optional[float] = None
    tail32_start_toks = 1
    hit_eos = False

    t_dec0 = time.perf_counter()
    while len(generated) < max_new_tokens and not hit_eos:
        rem = max_new_tokens - len(generated)
        last_tok = generated[-1]
        pending_forced = (
            thinking_budget_criteria.pop_forced_token_id()
            if thinking_budget_criteria is not None
            else None
        )
        draft_list: list[int] = []
        if (
            pending_forced is None
            and drafter is not None
            and rem >= 2
            and callable(verify_hidden_fn)
            and callable(argmax_hidden_fn)
        ):
            draft_list, _ = drafter.propose(max_draft=min(max_draft_tokens, 7, rem - 1))

        if pending_forced is not None or not draft_list:
            tok_mx = mx.array([[last_tok]], dtype=mx.int32)
            if pending_forced is not None:
                thinking_budget_triggered = True
                step_arr = fused_fn(tok_mx, cache=caches) if callable(fused_fn) else None
                if step_arr is None:
                    step_arr = language_model(tok_mx, cache=caches).logits[0, -1]
                mx.eval(step_arr)
                nxt = int(pending_forced)
            elif use_sampling:
                out = language_model(tok_mx, cache=caches)
                nxt = _sample_token_from_logits(
                    out.logits[0, -1],
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    presence_penalty=presence_penalty,
                    seen_tokens=seen_tokens,
                )
            else:
                nxt_arr = fused_fn(tok_mx, cache=caches) if callable(fused_fn) else None
                if nxt_arr is None:
                    nxt_arr = mx.argmax(language_model(tok_mx, cache=caches).logits[0, -1], axis=-1)
                mx.eval(nxt_arr)
                nxt = int(nxt_arr.reshape(-1).item())
            generated.append(nxt)
            if seen_tokens is not None:
                seen_tokens.add(nxt)
            if thinking_budget_criteria is not None:
                if thinking_budget_criteria(nxt) is not None:
                    thinking_budget_triggered = True
            if drafter is not None:
                drafter.feed([nxt])
                drafter.tick_single_token()
            single_token_steps += 1
            if eos_ids and nxt in eos_ids:
                hit_eos = True
        else:
            verify_mx = mx.array([[last_tok] + draft_list], dtype=mx.int32)
            hidden, _, txn = verify_hidden_fn(verify_mx, caches)
            try:
                target_arr = argmax_hidden_fn(hidden)
                if target_arr is None and callable(logits_hidden_fn):
                    target_arr = mx.argmax(logits_hidden_fn(hidden), axis=-1)
                mx.eval(target_arr)
                target_row = [int(x) for x in target_arr.reshape(-1).tolist()]

                accepted = len(draft_list)
                for i, (d_tok, t_tok) in enumerate(zip(draft_list, target_row)):
                    if d_tok != t_tok:
                        accepted = i
                        break
                emitted_now = (draft_list[:accepted] + [target_row[accepted]])[:rem]
                commit_keep = min(accepted + 1, len(emitted_now))
                for j, tok_j in enumerate(emitted_now):
                    if eos_ids and tok_j in eos_ids:
                        emitted_now = emitted_now[: j + 1]
                        commit_keep = j + 1
                        hit_eos = True
                        break
                    if thinking_budget_criteria is not None:
                        if thinking_budget_criteria(tok_j) is not None:
                            thinking_budget_triggered = True
                            emitted_now = emitted_now[: j + 1]
                            commit_keep = j + 1
                            break
                txn.commit([commit_keep])
            except BaseException:
                txn.abort()
                raise

            spec_rounds += 1
            total_proposed_drafts += len(draft_list)
            total_accepted_drafts += min(accepted, len(emitted_now))
            total_emitted_in_spec += len(emitted_now)
            generated.extend(emitted_now)
            if seen_tokens is not None:
                seen_tokens.update(emitted_now)
            if drafter is not None:
                drafter.record_outcome(accepted, len(draft_list))
                drafter.feed(emitted_now)

        decode_steps += 1
        now = time.perf_counter()
        if decode_steps == 1:
            t_steady0 = now
            steady_start_toks = len(generated)
        if t_tail32 is None and len(generated) >= tail_target_start:
            t_tail32 = now
            tail32_start_toks = len(generated)
        if clear_cache_interval > 0 and decode_steps % 256 == 0:
            mx.clear_cache()

    t_dec1 = time.perf_counter()
    n_step = max(0, len(generated) - 1)
    decode_s = t_dec1 - t_dec0
    if t_steady0 is not None and len(generated) > steady_start_toks:
        steady_tok_s = round((len(generated) - steady_start_toks) / max(t_dec1 - t_steady0, 1e-9), 2)
    else:
        steady_tok_s = round(n_step / max(decode_s, 1e-9), 2) if n_step > 0 else 0.0
    if t_tail32 is not None and len(generated) > tail32_start_toks:
        tail32_tok_s = round((len(generated) - tail32_start_toks) / max(t_dec1 - t_tail32, 1e-9), 2)
    else:
        tail32_tok_s = steady_tok_s

    total_steps = single_token_steps + spec_rounds
    return generated, {
        "vision_s": round(vision_s, 3),
        "prefill_s": round(prefill_s, 3),
        "prefill_tok_s": round(n_prompt / max(prefill_s, 1e-9), 1),
        "decode_s": round(decode_s, 3),
        "decode_tok_s": round(n_step / max(decode_s, 1e-9), 2) if n_step > 0 else 0.0,
        "steady_decode_tok_s": steady_tok_s,
        "tail32_decode_tok_s": tail32_tok_s,
        "single_token_steps": single_token_steps,
        "spec_rounds": spec_rounds,
        "total_proposed_drafts": total_proposed_drafts,
        "total_accepted_drafts": total_accepted_drafts,
        "draft_acceptance_rate": (
            round(total_accepted_drafts / total_proposed_drafts, 3)
            if total_proposed_drafts > 0
            else 0.0
        ),
        "mean_tokens_per_spec_round": (
            round(total_emitted_in_spec / spec_rounds, 3) if spec_rounds > 0 else 0.0
        ),
        "mean_tokens_per_step": round(n_step / total_steps, 3) if total_steps > 0 else 0.0,
        "thinking_budget_triggered": thinking_budget_triggered,
    }
