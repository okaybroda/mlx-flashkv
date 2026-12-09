"""Lightweight OpenAI-compatible coding-agent test harness designed to run inside Seatbelt."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path
from typing import Any

import httpx


TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files inside the workspace directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative directory path inside workspace (default '.').",
                    }
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read the UTF-8 contents of a file inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path to read."}
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a UTF-8 file inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path to write."},
                    "content": {"type": "string", "description": "Full text content to write."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": "Run a shell command in the workspace via /bin/sh -c inside the sandbox.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to execute."},
                    "timeout": {"type": "integer", "description": "Timeout in seconds (default 15)."},
                },
                "required": ["command"],
            },
        },
    },
]


def _resolve_in_workspace(workspace: Path, rel_path: str) -> Path:
    target = (workspace / rel_path).resolve()
    if target != workspace and workspace not in target.parents:
        raise ValueError(f"Path {rel_path!r} escapes workspace {workspace}")
    return target


def execute_tool(workspace: Path, name: str, raw_args: str | dict[str, Any]) -> str:
    try:
        args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
    except Exception as exc:
        return f"Tool argument JSON parse error: {exc}"

    try:
        if name == "list_files":
            rel = str(args.get("path", "."))
            base = _resolve_in_workspace(workspace, rel)
            entries: list[str] = []
            for item in sorted(base.rglob("*")):
                rel_item = item.relative_to(workspace)
                if any(part.startswith(".sandbox_") for part in rel_item.parts):
                    continue
                suffix = "/" if item.is_dir() else ""
                entries.append(f"{rel_item}{suffix}")
            return "\n".join(entries) if entries else "(empty)"

        if name == "read_file":
            p = _resolve_in_workspace(workspace, str(args["path"]))
            return p.read_text()

        if name == "write_file":
            p = _resolve_in_workspace(workspace, str(args["path"]))
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(str(args["content"]))
            return f"Wrote {len(str(args['content']))} bytes to {p.relative_to(workspace)}"

        if name == "run_shell":
            cmd = str(args["command"])
            timeout = int(args.get("timeout", 15))
            res = subprocess.run(
                ["/bin/sh", "-c", cmd],
                cwd=str(workspace),
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            out = f"exit_code={res.returncode}\n"
            if res.stdout:
                out += f"stdout:\n{res.stdout}\n"
            if res.stderr:
                out += f"stderr:\n{res.stderr}\n"
            return out.strip()

        return f"Unknown tool: {name}"
    except Exception as exc:
        return f"Tool {name} error ({type(exc).__name__}): {exc}"


def run_task(
    client: httpx.Client,
    base_url: str,
    model: str,
    workspace: Path,
    messages: list[dict[str, Any]],
    *,
    max_turns: int,
    max_tokens: int,
    reasoning_effort: str | None = None,
    thinking_budget: int | None = None,
    temperature: float = 0.0,
    top_p: float = 0.95,
    top_k: int = 20,
    presence_penalty: float = 0.0,
) -> str:
    for turn in range(1, max_turns + 1):
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "tools": TOOLS,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "presence_penalty": presence_penalty,
        }
        if reasoning_effort is not None:
            payload["reasoning_effort"] = reasoning_effort
        if thinking_budget is not None:
            payload["thinking_budget"] = thinking_budget
        resp = client.post(f"{base_url}/chat/completions", json=payload)
        resp.raise_for_status()
        data = resp.json()
        choice = data["choices"][0]
        msg = choice["message"]
        timings = data.get("timings", {})
        usage = data.get("usage", {})
        speed = timings.get("steady_decode_tok_s") or timings.get("decode_tok_s") or 0.0
        prefix_hit = timings.get("prefix_reused", False)
        comp_toks = usage.get("completion_tokens", 0)
        r_toks = timings.get("reasoning_tokens", 0)
        budget_hit = timings.get("thinking_budget_triggered", False)

        messages.append(msg)
        tool_calls = msg.get("tool_calls") or []
        print(
            f"\n[Turn {turn}] finish={choice.get('finish_reason')} | "
            f"decode={speed} tok/s | comp_toks={comp_toks} | reasoning_toks={r_toks} | "
            f"prefix_reused={prefix_hit} | tool_calls={len(tool_calls)} | budget_hit={budget_hit}",
            flush=True,
        )
        if msg.get("content"):
            print(f"[Assistant]: {msg['content']}", flush=True)

        if not tool_calls:
            if choice.get("finish_reason") == "length":
                if not msg.get("content"):
                    messages[-1] = {
                        "role": "assistant",
                        "content": "(Response truncated at token limit.)",
                    }
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Your previous turn hit the token limit before calling a tool or finishing. "
                            "Stop overthinking and immediately emit the next tool call or final answer."
                        ),
                    }
                )
                print("[Harness]: Truncated at max_tokens; nudging model to act...", flush=True)
                continue
            return str(msg.get("content") or "")

        for tc in tool_calls:
            fn = tc["function"]
            fn_name = fn["name"]
            fn_args = fn["arguments"]
            print(f"  -> Tool call: {fn_name}({fn_args})", flush=True)
            result = execute_tool(workspace, fn_name, fn_args)
            preview = result if len(result) <= 400 else result[:400] + "\n... [truncated]"
            print(f"  <- Tool result:\n{preview}", flush=True)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": result,
                }
            )
    raise RuntimeError(f"Exceeded max_turns={max_turns} without finishing task.")


def main() -> None:
    ap = argparse.ArgumentParser(description="Sandboxed coding agent harness for mlx-flashkv.")
    ap.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8080/v1"))
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "local-sandbox"))
    ap.add_argument("--workspace", default=os.environ.get("SANDBOX_WORKSPACE", "."))
    ap.add_argument("--model", default="qwen4-flashkv")
    ap.add_argument("--task", default=None)
    ap.add_argument("--interactive", action="store_true")
    ap.add_argument("--max-turns", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--reasoning-effort", choices=("off", "low", "high", "xhigh"), default=None)
    ap.add_argument("--thinking-budget", type=int, default=None)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--presence-penalty", type=float, default=0.0)
    args = ap.parse_args()

    workspace = Path(args.workspace).resolve()
    base_url = args.base_url.rstrip("/")
    headers = {"Authorization": f"Bearer {args.api_key}"}

    sys_prompt = (
        "You are an autonomous coding assistant running inside a confined sandboxed workspace. "
        "Use your tools (`list_files`, `read_file`, `write_file`, `run_shell`) to inspect files, "
        "edit code, and verify changes with tests before giving a concise final summary."
    )

    with httpx.Client(headers=headers, timeout=300.0) as client:
        if args.task:
            messages = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": args.task},
            ]
            run_task(
                client,
                base_url,
                args.model,
                workspace,
                messages,
                max_turns=args.max_turns,
                max_tokens=args.max_tokens,
                reasoning_effort=args.reasoning_effort,
                thinking_budget=args.thinking_budget,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
                presence_penalty=args.presence_penalty,
            )
            return

        if not args.interactive:
            raise SystemExit("Pass --task '...' or --interactive.")

        messages = [{"role": "system", "content": sys_prompt}]
        print(f"Connected to {base_url} | workspace={workspace}")
        print("Type a coding task (or 'exit' / Ctrl-D to quit).")
        while True:
            try:
                user_msg = input("\n> ").strip()
            except EOFError:
                break
            if not user_msg:
                continue
            if user_msg.lower() in ("exit", "quit"):
                break
            messages.append({"role": "user", "content": user_msg})
            run_task(
                client,
                base_url,
                args.model,
                workspace,
                messages,
                max_turns=args.max_turns,
                max_tokens=args.max_tokens,
                reasoning_effort=args.reasoning_effort,
                thinking_budget=args.thinking_budget,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
                presence_penalty=args.presence_penalty,
            )


if __name__ == "__main__":
    main()
