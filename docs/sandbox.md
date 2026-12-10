# Sandboxed Agent Testing (`sandbox/`)

The [`sandbox/`](../sandbox/) directory contains a kernel-enforced **macOS Seatbelt (`sandbox-exec`)** test harness for running local tool-using coding agents against [`python/mlx_flashkv_server.py`](../python/mlx_flashkv_server.py). The model server runs natively on Metal GPU outside the sandbox while every agent file operation and shell command runs inside a deny-by-default kernel sandbox.

## Files

- [`sandbox/agent_harness.sb`](../sandbox/agent_harness.sb): Deny-by-default Apple SBPL profile (`(version 1) (deny default)` with `(import "system.sb")`, no `system-network` or `system-graphics`). Restricts writes strictly to `WORKSPACE`, `.sandbox_home`, and `.sandbox_tmp`, blocks reading user personal folders (`~/`, `~/.ssh`, `~/Documents`, `~/Desktop`, `~/Library/Keychains`), and denies all network access except outbound TCP to `localhost:<PORT>`.
- [`sandbox/run_sandboxed.sh`](../sandbox/run_sandboxed.sh): Executable launcher that sanitizes host environment variables via `/usr/bin/env -i`, computes dynamic `file-read-metadata` ancestor traversal for Python/venv paths, and invokes `/usr/bin/sandbox-exec`.
- [`sandbox/verify_sandbox.py`](../sandbox/verify_sandbox.py): Automated 14-check kernel lockdown verification suite (verifies `Operation not permitted` on external files, remote IPs, DNS, localhost non-target ports, and child `/bin/sh` inheritance, plus HTTP access to the configured model server port).
- [`sandbox/coding_agent_harness.py`](../sandbox/coding_agent_harness.py): Tool-using coding agent (`list_files`, `read_file`, `write_file`, `run_shell`) wired to OpenAI-compatible `/v1/chat/completions`, with `--reasoning-effort`, `--thinking-budget`, sampling controls (`--temperature`, `--top-p`, `--top-k`, `--presence-penalty`), per-turn speed/reasoning telemetry, and automatic `finish_reason == "length"` nudge recovery.

## Usage

### 1. Verify Sandbox Enforcement

Start `python/mlx_flashkv_server.py` on port `8080`, then run the 14 kernel checks inside Seatbelt against an isolated workspace:

```bash
mkdir -p /tmp/my-agent-ws
./sandbox/run_sandboxed.sh --workspace /tmp/my-agent-ws --port 8080 -- \
  .venv/bin/python sandbox/verify_sandbox.py --workspace /tmp/my-agent-ws --port 8080
```

### 2. Run a Sandboxed Coding Task

```bash
./sandbox/run_sandboxed.sh --workspace /tmp/my-agent-ws --port 8080 -- \
  .venv/bin/python sandbox/coding_agent_harness.py \
  --task "Inspect the files, fix failing tests, and run unittest until all pass." \
  --reasoning-effort low \
  --thinking-budget 1536 \
  --max-tokens 4096
```

You can also pass `--interactive` instead of `--task` for an interactive terminal coding session confined to the target workspace.
