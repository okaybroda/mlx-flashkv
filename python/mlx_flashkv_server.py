"""Local OpenAI-compatible HTTP server backed by mlx-flashkv (Qwen4 + Apple Silicon Metal)."""

from __future__ import annotations

import argparse
import base64
import gc
import hashlib
import io
import json
import os
import re
import sys
import threading
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Optional

import mlx.core as mx
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from mlx_vlm import load as load_vlm
from mlx_vlm.utils import prepare_inputs
from PIL import Image
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mlx_qwen4_ssd import (  # noqa: E402
    MFlashSsdConfig,
    VisionFeatureCache,
    create_qwen4_ssd_session,
    enable_qwen4_extended_ple_layouts,
    generate_qwen4_speculative_ssd,
    make_thinking_budget_criteria,
    restore_qwen4_session_state,
)


VALID_REASONING_EFFORTS = ("off", "low", "high", "xhigh")

THINK_RE = re.compile(r"^\s*<think>(.*?)</think>\s*", re.DOTALL)
TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
XML_FUNC_RE = re.compile(r"<function=([^>\n]+)>\s*(.*?)\s*</function>", re.DOTALL)
XML_PARAM_RE = re.compile(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", re.DOTALL)


class ChatCompletionRequest(BaseModel):
    model: Optional[str] = None
    messages: list[dict[str, Any]]
    tools: Optional[list[dict[str, Any]]] = None
    max_tokens: Optional[int] = Field(default=None, ge=1)
    max_completion_tokens: Optional[int] = Field(default=None, ge=1)
    temperature: Optional[float] = None
    top_p: float = 0.95
    top_k: int = 20
    presence_penalty: float = 0.0
    stream: bool = False
    stop: Optional[list[str] | str] = None
    reasoning_effort: Optional[str] = None
    thinking_budget: Optional[int] = Field(default=None, ge=1)
    thinking_budget_message: Optional[str] = None


def _load_pil_image(source: str) -> tuple[Image.Image, str]:
    src = source.strip()
    if src.startswith("data:"):
        header, _, payload = src.partition(",")
        if ";base64" not in header.lower() or not payload:
            raise ValueError("Unsupported data: image URI (expected base64 payload).")
        raw = base64.b64decode(payload)
        key = hashlib.sha256(raw).hexdigest()
        with Image.open(io.BytesIO(raw)) as img:
            return img.convert("RGB"), key
    if src.startswith(("http://", "https://")):
        req = urllib.request.Request(src, headers={"User-Agent": "mlx-flashkv/1.0"})
        with urllib.request.urlopen(req, timeout=20.0) as resp:
            raw = resp.read()
        key = hashlib.sha256(raw).hexdigest()
        with Image.open(io.BytesIO(raw)) as img:
            return img.convert("RGB"), key
    path_str = src[7:] if src.startswith("file://") else src
    p = Path(path_str).expanduser().resolve()
    raw = p.read_bytes()
    key = hashlib.sha256(raw).hexdigest()
    with Image.open(io.BytesIO(raw)) as img:
        return img.convert("RGB"), key


def _extract_images(messages: list[dict[str, Any]]) -> tuple[list[Image.Image], list[str]]:
    images: list[Image.Image] = []
    keys: list[str] = []
    for msg in messages:
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for item in content:
            if not isinstance(item, dict):
                continue
            itype = item.get("type")
            src: Optional[str] = None
            if itype == "image_url":
                iu = item.get("image_url")
                if isinstance(iu, dict):
                    src = iu.get("url")
                elif isinstance(iu, str):
                    src = iu
            elif itype == "image":
                src = item.get("image") or item.get("url")
            if src is not None:
                img, key = _load_pil_image(str(src))
                images.append(img)
                keys.append(key)
    return images, keys


def _normalize_tools(tools: Optional[list[dict[str, Any]]]) -> Optional[list[dict[str, Any]]]:
    if not tools:
        return None
    norm: list[dict[str, Any]] = []
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        if tool.get("type") == "function" and isinstance(tool.get("function"), dict):
            norm.append(tool)
        elif "function" in tool and isinstance(tool["function"], dict):
            norm.append({"type": "function", "function": tool["function"]})
        elif "name" in tool:
            norm.append({"type": "function", "function": tool})
    return norm or None


def _normalize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    norm: list[dict[str, Any]] = []
    for msg in messages:
        item = dict(msg)
        role = item.get("role")
        if role == "assistant" and isinstance(item.get("tool_calls"), list):
            new_calls: list[dict[str, Any]] = []
            for tc in item["tool_calls"]:
                tc_copy = dict(tc)
                fn = tc_copy.get("function")
                if isinstance(fn, dict):
                    fn_copy = dict(fn)
                    args = fn_copy.get("arguments")
                    if isinstance(args, str):
                        s = args.strip()
                        if not s:
                            fn_copy["arguments"] = {}
                        else:
                            try:
                                parsed = json.loads(s)
                                fn_copy["arguments"] = (
                                    parsed if isinstance(parsed, dict) else {"value": parsed}
                                )
                            except Exception:
                                fn_copy["arguments"] = {"raw": args}
                    tc_copy["function"] = fn_copy
                new_calls.append(tc_copy)
            item["tool_calls"] = new_calls
        norm.append(item)
    return norm


def _coerce_param_value(raw_val: str, expected_type: Optional[str]) -> Any:
    if expected_type == "string":
        return raw_val
    stripped = raw_val.strip()
    if expected_type in ("integer", "number", "boolean", "array", "object") or (
        expected_type is None and stripped.startswith(("{", "["))
    ):
        try:
            return json.loads(stripped)
        except Exception:
            return raw_val
    if stripped in ("true", "false", "null"):
        return json.loads(stripped)
    return raw_val


def _parse_qwen4_response(
    raw_text: str,
    tools: Optional[list[dict[str, Any]]],
    special_tokens: list[str],
    *,
    thinking_prefilled: bool = False,
) -> tuple[str, Optional[str], list[dict[str, Any]]]:
    cleaned = raw_text
    for tok in special_tokens:
        if tok:
            cleaned = cleaned.replace(tok, "")

    reasoning: Optional[str] = None
    m_think = THINK_RE.match(cleaned)
    if m_think is not None:
        r_txt = m_think.group(1).strip()
        reasoning = r_txt or None
        cleaned = cleaned[m_think.end() :]
    elif thinking_prefilled:
        if "</think>" in cleaned:
            before, after = cleaned.split("</think>", 1)
            reasoning = before.strip() or None
            cleaned = after.lstrip()
        else:
            reasoning = cleaned.strip() or None
            cleaned = ""

    tool_schemas: dict[str, dict[str, Any]] = {}
    if tools:
        for t in tools:
            fn = t.get("function", {})
            if isinstance(fn, dict) and fn.get("name"):
                props = fn.get("parameters", {}).get("properties", {})
                if isinstance(props, dict):
                    tool_schemas[str(fn["name"])] = props

    parsed_calls: list[dict[str, Any]] = []

    def _replace_block(match: re.Match[str]) -> str:
        body = match.group(1).strip()
        m_fn = XML_FUNC_RE.search(body)
        if m_fn is not None:
            fn_name = m_fn.group(1).strip()
            inner = m_fn.group(2)
            props = tool_schemas.get(fn_name, {})
            args_dict: dict[str, Any] = {}
            for pm in XML_PARAM_RE.finditer(inner):
                p_name = pm.group(1).strip()
                p_raw = pm.group(2)
                p_schema = props.get(p_name, {}) if isinstance(props, dict) else {}
                p_type = p_schema.get("type") if isinstance(p_schema, dict) else None
                args_dict[p_name] = _coerce_param_value(p_raw, p_type)
            parsed_calls.append(
                {
                    "id": f"call_{uuid.uuid4().hex[:12]}",
                    "type": "function",
                    "function": {"name": fn_name, "arguments": json.dumps(args_dict)},
                }
            )
            return ""
        try:
            obj = json.loads(body)
            if isinstance(obj, dict) and "name" in obj:
                args = obj.get("arguments", {})
                args_str = args if isinstance(args, str) else json.dumps(args)
                parsed_calls.append(
                    {
                        "id": f"call_{uuid.uuid4().hex[:12]}",
                        "type": "function",
                        "function": {"name": str(obj["name"]), "arguments": args_str},
                    }
                )
                return ""
        except Exception:
            pass
        return match.group(0)

    content = TOOL_CALL_BLOCK_RE.sub(_replace_block, cleaned).strip()
    return content, reasoning, parsed_calls


def _build_config(
    preset: str,
    store_path: str,
    hot_pool_mib: Optional[int],
    async_prefetch: bool,
) -> MFlashSsdConfig:
    if preset == "exact":
        pool = 512 if hot_pool_mib is None else hot_pool_mib
        return MFlashSsdConfig.exact(store_path, hot_pool_mib=pool, async_prefetch=async_prefetch)
    if preset == "int8_fast":
        pool = 512 if hot_pool_mib is None else hot_pool_mib
        return MFlashSsdConfig.int8_fast(store_path, hot_pool_mib=pool, async_prefetch=async_prefetch)
    if preset == "int4_turbo":
        pool = 256 if hot_pool_mib is None else hot_pool_mib
        return MFlashSsdConfig.int4_turbo(store_path, hot_pool_mib=pool, async_prefetch=async_prefetch)
    raise ValueError(f"Unsupported preset={preset!r}")


class MlxFlashKvRunner:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.lock = threading.Lock()
        self.model_path = Path(args.model).expanduser().resolve()
        self.model_id = args.model_name or self.model_path.name
        self.store_path = Path(args.store_path)

        enable_qwen4_extended_ple_layouts()
        dev_info = mx.device_info()
        max_rec = int(dev_info.get("max_recommended_working_set_size", 16 * (1024**3)))
        wired = min(int(args.wired_limit_gib * (1024**3)), max_rec)
        mx.set_wired_limit(wired)

        t0 = time.perf_counter()
        self.model, self.processor = load_vlm(str(self.model_path))
        self.lm = self.model.language_model
        self.tokenizer = self.processor.tokenizer
        self.load_seconds = round(time.perf_counter() - t0, 2)

        self.eos_ids: set[int] = set()
        for attr in ("eos_token_id", "eos_token_ids"):
            val = getattr(self.tokenizer, attr, None)
            if isinstance(val, int):
                self.eos_ids.add(int(val))
            elif val is not None:
                self.eos_ids.update(int(x) for x in val)
        gen_cfg_path = self.model_path / "generation_config.json"
        if gen_cfg_path.exists():
            gen_cfg = json.loads(gen_cfg_path.read_text())
            ev = gen_cfg.get("eos_token_id")
            if isinstance(ev, int):
                self.eos_ids.add(int(ev))
            elif isinstance(ev, list):
                self.eos_ids.update(int(x) for x in ev)

        self.special_strip_tokens: list[str] = ["<|im_end|>", "<|endoftext|>"]
        eos_tok = getattr(self.tokenizer, "eos_token", None)
        if isinstance(eos_tok, str) and eos_tok not in self.special_strip_tokens:
            self.special_strip_tokens.append(eos_tok)

        self.cfg = _build_config(
            args.preset, str(self.store_path), args.hot_pool_mib, not args.no_async_prefetch
        )
        self.default_reasoning_effort: str = (
            args.reasoning_effort if args.reasoning_effort is not None else ("low" if args.enable_thinking else "off")
        )
        if args.max_image_pixels > 0 and hasattr(self.processor, "image_processor"):
            ip = self.processor.image_processor
            if hasattr(ip, "max_pixels"):
                ip.max_pixels = int(args.max_image_pixels)
        self.vision_cache = VisionFeatureCache(max_entries=16)
        try:
            ts_ids = self.tokenizer.encode("<think>", add_special_tokens=False)
            self.think_start_id: Optional[int] = int(ts_ids[-1]) if ts_ids else None
        except Exception:
            self.think_start_id = None

        self.engine = None
        self.caches = None
        self.cached_ids: list[int] = []
        self.cached_image_keys: list[str] = []
        self.prefill_snapshot: Optional[dict[str, Any]] = None
        self.prefill_snapshot_ids: list[int] = []

        if not args.no_warmup:
            self._warmup()

    def _warmup(self) -> None:
        self._reset_session()
        assert self.caches is not None
        generate_qwen4_speculative_ssd(
            self.lm,
            self.caches,
            [10, 11, 12, 10, 11, 12],
            max_new_tokens=4,
            mode=self.args.mode,
            max_draft_tokens=min(4, self.args.max_draft_tokens),
            eos_ids=self.eos_ids,
        )
        self._reset_session()

    def _reset_session(self) -> None:
        if self.engine is not None:
            self.engine.close()
        self.engine = None
        self.caches = None
        self.cached_ids = []
        self.cached_image_keys = []
        self.prefill_snapshot = None
        self.prefill_snapshot_ids = []
        if hasattr(self.lm, "_position_ids"):
            self.lm._position_ids = None
        if hasattr(self.lm, "_rope_deltas"):
            self.lm._rope_deltas = None
        gc.collect()
        mx.clear_cache()
        if self.store_path.exists():
            self.store_path.unlink()
        self.engine, self.caches = create_qwen4_ssd_session(self.lm, self.cfg)

    def _encode_messages(
        self,
        messages: list[dict[str, Any]],
        tools: Optional[list[dict[str, Any]]],
        *,
        reasoning_effort: str,
    ) -> list[int]:
        norm_msgs = _normalize_messages(messages)
        kwargs: dict[str, Any] = {
            "tokenize": True,
            "add_generation_prompt": True,
            "enable_thinking": reasoning_effort != "off",
            "reasoning_effort": reasoning_effort,
        }
        if tools:
            kwargs["tools"] = tools
        try:
            rendered = self.tokenizer.apply_chat_template(norm_msgs, **kwargs)
        except TypeError:
            kwargs.pop("enable_thinking", None)
            kwargs.pop("reasoning_effort", None)
            rendered = self.tokenizer.apply_chat_template(norm_msgs, **kwargs)

        if hasattr(rendered, "get") and "input_ids" in rendered:
            ids = rendered["input_ids"]
        elif hasattr(rendered, "input_ids"):
            ids = rendered.input_ids
        else:
            ids = rendered
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        return [int(x) for x in ids]

    def _encode_multimodal_messages(
        self,
        messages: list[dict[str, Any]],
        tools: Optional[list[dict[str, Any]]],
        images: list[Image.Image],
        *,
        reasoning_effort: str,
    ) -> tuple[list[int], Optional[mx.array], Optional[mx.array], Optional[mx.array]]:
        norm_msgs = _normalize_messages(messages)
        kwargs: dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": True,
            "enable_thinking": reasoning_effort != "off",
            "reasoning_effort": reasoning_effort,
        }
        if tools:
            kwargs["tools"] = tools
        try:
            prompt_str = self.tokenizer.apply_chat_template(norm_msgs, **kwargs)
        except TypeError:
            kwargs.pop("enable_thinking", None)
            kwargs.pop("reasoning_effort", None)
            prompt_str = self.tokenizer.apply_chat_template(norm_msgs, **kwargs)

        model_inputs = prepare_inputs(
            self.processor,
            images=images,
            prompts=prompt_str,
            padding=False,
            return_tensors="mlx",
        )
        prompt_ids = [int(x) for x in model_inputs["input_ids"].reshape(-1).tolist()]
        return (
            prompt_ids,
            model_inputs.get("pixel_values"),
            model_inputs.get("image_grid_thw"),
            model_inputs.get("attention_mask"),
        )

    def complete(self, req: ChatCompletionRequest) -> dict[str, Any]:
        tools = _normalize_tools(req.tools)
        max_new = int(req.max_completion_tokens or req.max_tokens or self.args.default_max_tokens)
        stop_seqs = [req.stop] if isinstance(req.stop, str) else list(req.stop or [])
        effort = (req.reasoning_effort or self.default_reasoning_effort).strip().lower()
        if effort not in VALID_REASONING_EFFORTS:
            raise ValueError(
                f"Invalid reasoning_effort={effort!r}; expected one of {VALID_REASONING_EFFORTS}."
            )

        temp = self.args.default_temperature if req.temperature is None else float(req.temperature)
        budget = req.thinking_budget if req.thinking_budget is not None else self.args.thinking_budget
        budget_msg = (
            req.thinking_budget_message
            if req.thinking_budget_message is not None
            else self.args.thinking_budget_message
        )
        budget_criteria = (
            make_thinking_budget_criteria(
                self.tokenizer,
                budget,
                closing_message=budget_msg,
                prompt_preopens_thinking=True,
            )
            if (effort != "off" and budget is not None)
            else None
        )
        images, image_keys = _extract_images(req.messages)
        image_cache_key = (
            f"px{self.args.max_image_pixels}|" + "|".join(image_keys) if image_keys else None
        )

        with self.lock:
            if images:
                prompt_ids, pixel_values, image_grid_thw, attention_mask = (
                    self._encode_multimodal_messages(
                        req.messages, tools, images, reasoning_effort=effort
                    )
                )
            else:
                prompt_ids = self._encode_messages(req.messages, tools, reasoning_effort=effort)
                pixel_values = None
                image_grid_thw = None
                attention_mask = None

            prefix_reused = False
            if (
                self.caches is not None
                and self.cached_ids
                and image_keys == self.cached_image_keys
                and len(prompt_ids) > len(self.cached_ids)
                and prompt_ids[: len(self.cached_ids)] == self.cached_ids
            ):
                input_ids = prompt_ids[len(self.cached_ids) :]
                lookup_prefix: Optional[list[int]] = list(self.cached_ids)
                prefix_reused = True
                run_vlm = None
                run_pv = None
                run_thw = None
                run_mask = None
            elif (
                self.caches is not None
                and self.prefill_snapshot is not None
                and self.prefill_snapshot_ids
                and image_keys == self.cached_image_keys
                and len(prompt_ids) > len(self.prefill_snapshot_ids)
                and prompt_ids[: len(self.prefill_snapshot_ids)] == self.prefill_snapshot_ids
            ):
                restore_qwen4_session_state(self.caches, self.lm, self.prefill_snapshot)
                input_ids = prompt_ids[len(self.prefill_snapshot_ids) :]
                lookup_prefix = list(self.prefill_snapshot_ids)
                prefix_reused = True
                run_vlm = None
                run_pv = None
                run_thw = None
                run_mask = None
            else:
                self._reset_session()
                self.cached_image_keys = list(image_keys)
                input_ids = prompt_ids
                lookup_prefix = None
                run_vlm = self.model if pixel_values is not None else None
                run_pv = pixel_values
                run_thw = image_grid_thw
                run_mask = attention_mask

            snap_idx: Optional[int] = None
            new_snap: dict[str, Any] = {}
            if (
                effort != "off"
                and self.think_start_id is not None
                and len(input_ids) >= 2
                and input_ids[-1] == self.think_start_id
            ):
                snap_idx = len(input_ids) - 1

            assert self.caches is not None
            gen_ids, stats = generate_qwen4_speculative_ssd(
                self.lm,
                self.caches,
                input_ids,
                max_new_tokens=max_new,
                mode=self.args.mode,
                max_draft_tokens=self.args.max_draft_tokens,
                eos_ids=self.eos_ids,
                lookup_prefix_ids=lookup_prefix,
                vlm_model=run_vlm,
                pixel_values=run_pv,
                image_grid_thw=run_thw,
                attention_mask=run_mask,
                vision_cache=self.vision_cache,
                image_key=image_cache_key,
                snapshot_at_prefill_index=snap_idx,
                snapshot_out=new_snap if snap_idx is not None else None,
                temperature=temp,
                top_p=req.top_p,
                top_k=req.top_k,
                presence_penalty=req.presence_penalty,
                thinking_budget_criteria=budget_criteria,
            )
            # Only tokens actually stepped through lm as inputs exist in caches
            self.cached_ids = prompt_ids + (gen_ids[:-1] if len(gen_ids) > 1 else [])
            if new_snap:
                self.prefill_snapshot = new_snap
                self.prefill_snapshot_ids = list(prompt_ids[:-1])

        raw_text = self.tokenizer.decode(gen_ids, skip_special_tokens=False)
        for s in stop_seqs:
            if s and s in raw_text:
                raw_text = raw_text.split(s, 1)[0]

        content, reasoning, tool_calls = _parse_qwen4_response(
            raw_text,
            tools,
            self.special_strip_tokens,
            thinking_prefilled=(effort != "off"),
        )
        hit_eos = bool(gen_ids and gen_ids[-1] in self.eos_ids)
        finish_reason = "tool_calls" if tool_calls else ("stop" if hit_eos else "length")

        msg_out: dict[str, Any] = {"role": "assistant", "content": content}
        if reasoning:
            msg_out["reasoning_content"] = reasoning
        if tool_calls:
            msg_out["tool_calls"] = tool_calls

        prompt_toks = len(prompt_ids)
        comp_toks = len(gen_ids)
        reasoning_toks = (
            len(self.tokenizer.encode(reasoning, add_special_tokens=False)) if reasoning else 0
        )
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:16]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": req.model or self.model_id,
            "choices": [
                {
                    "index": 0,
                    "message": msg_out,
                    "finish_reason": finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": prompt_toks,
                "completion_tokens": comp_toks,
                "total_tokens": prompt_toks + comp_toks,
                "completion_tokens_details": {"reasoning_tokens": reasoning_toks},
            },
            "timings": {
                **stats,
                "reasoning_effort": effort,
                "reasoning_tokens": reasoning_toks,
                "thinking_budget": budget,
                "num_images": len(images),
                "prefix_reused": prefix_reused,
                "delta_prefill_tokens": len(input_ids),
            },
        }

    def close(self) -> None:
        with self.lock:
            if self.engine is not None:
                self.engine.close()
                self.engine = None
            if self.store_path.exists():
                self.store_path.unlink()


def create_app(runner: MlxFlashKvRunner) -> FastAPI:
    app = FastAPI(title="mlx-flashkv OpenAI Server")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "model": runner.model_id,
            "preset": runner.args.preset,
            "mode": runner.args.mode,
            "reasoning_effort": runner.default_reasoning_effort,
            "thinking_budget": runner.args.thinking_budget,
            "max_image_pixels": runner.args.max_image_pixels,
            "wired_limit_gib": runner.args.wired_limit_gib,
            "load_seconds": runner.load_seconds,
        }

    @app.get("/v1/models")
    def list_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": runner.model_id,
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "mlx-flashkv",
                }
            ],
        }

    @app.post("/v1/chat/completions")
    def chat_completions(req: ChatCompletionRequest) -> Any:
        try:
            resp = runner.complete(req)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if not req.stream:
            return JSONResponse(resp)

        def _sse_iter():
            choice = resp["choices"][0]
            msg = choice["message"]
            base = {
                "id": resp["id"],
                "object": "chat.completion.chunk",
                "created": resp["created"],
                "model": resp["model"],
            }
            delta1: dict[str, Any] = {"role": "assistant"}
            if msg.get("reasoning_content"):
                delta1["reasoning_content"] = msg["reasoning_content"]
            if msg.get("content"):
                delta1["content"] = msg["content"]
            if msg.get("tool_calls"):
                delta1["tool_calls"] = [
                    {
                        "index": i,
                        "id": tc["id"],
                        "type": "function",
                        "function": tc["function"],
                    }
                    for i, tc in enumerate(msg["tool_calls"])
                ]
            chunk1 = {**base, "choices": [{"index": 0, "delta": delta1, "finish_reason": None}]}
            yield f"data: {json.dumps(chunk1)}\n\n"
            chunk2 = {
                **base,
                "choices": [{"index": 0, "delta": {}, "finish_reason": choice["finish_reason"]}],
                "usage": resp["usage"],
            }
            yield f"data: {json.dumps(chunk2)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(_sse_iter(), media_type="text/event-stream")

    return app


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Local OpenAI-compatible server for mlx-flashkv.")
    ap.add_argument("--model", default=os.environ.get("MFLASHKV_MODEL"), help="Path to Qwen4 MLX model dir.")
    ap.add_argument("--model-name", default=None, help="Served model ID (defaults to folder basename).")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--preset", choices=("exact", "int8_fast", "int4_turbo"), default="exact")
    ap.add_argument("--hot-pool-mib", type=int, default=None)
    ap.add_argument("--wired-limit-gib", type=float, default=14.5)
    ap.add_argument("--mode", choices=("prompt_lookup", "single"), default="prompt_lookup")
    ap.add_argument("--max-draft-tokens", type=int, default=6)
    ap.add_argument("--default-max-tokens", type=int, default=1024)
    ap.add_argument("--store-path", default="/tmp/mlx_flashkv_server.mflashkv")
    ap.add_argument("--enable-thinking", action="store_true")
    ap.add_argument("--reasoning-effort", choices=VALID_REASONING_EFFORTS, default=None)
    ap.add_argument("--thinking-budget", type=int, default=None)
    ap.add_argument(
        "--thinking-budget-message",
        default="\nOkay, I've thought enough. Let me act now.\n",
    )
    ap.add_argument("--default-temperature", type=float, default=0.0)
    ap.add_argument("--max-image-pixels", type=int, default=786432)
    ap.add_argument("--no-warmup", action="store_true")
    ap.add_argument("--no-async-prefetch", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if not args.model:
        raise SystemExit("Error: pass --model or set MFLASHKV_MODEL.")
    runner = MlxFlashKvRunner(args)
    app = create_app(runner)
    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    finally:
        runner.close()


if __name__ == "__main__":
    main()
