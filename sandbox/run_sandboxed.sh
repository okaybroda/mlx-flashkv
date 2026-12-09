#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
SB_PROFILE="$SCRIPT_DIR/agent_harness.sb"

PORT="8080"
WORKSPACE=""
VERIFY_MODE=0
CHECK_SERVER=0
KEEP_WORKSPACE=1

while [[ $# -gt 0 ]]; do
  case "$1" in
    --workspace)
      WORKSPACE="$2"
      shift 2
      ;;
    --port)
      PORT="$2"
      shift 2
      ;;
    --verify)
      VERIFY_MODE=1
      shift
      ;;
    --check-server)
      CHECK_SERVER=1
      shift
      ;;
    --)
      shift
      break
      ;;
    -h|--help)
      echo "Usage: $0 [--workspace DIR] [--port PORT] [--verify [--check-server]] -- <command...>"
      exit 0
      ;;
    *)
      break
      ;;
  esac
done

if [[ -z "$WORKSPACE" ]]; then
  WORKSPACE="$(mktemp -d /tmp/mlx-agent-ws-XXXXXX)"
  KEEP_WORKSPACE=0
else
  mkdir -p "$WORKSPACE"
fi

WORKSPACE="$(cd "$WORKSPACE" && pwd -P)"
SANDBOX_HOME="$WORKSPACE/.sandbox_home"
SANDBOX_TMP="$WORKSPACE/.sandbox_tmp"
mkdir -p "$SANDBOX_HOME/.config" "$SANDBOX_HOME/.cache" "$SANDBOX_TMP"

VENV_DIR="$REPO_DIR/.venv"
if [[ ! -d "$VENV_DIR" ]]; then
  echo "Error: virtualenv not found at $VENV_DIR" >&2
  exit 1
fi
VENV_DIR="$(cd "$VENV_DIR" && pwd -P)"

PYTHON_BIN="$VENV_DIR/bin/python"
PYTHON_BASE="$("$PYTHON_BIN" -c 'import sys, pathlib; print(pathlib.Path(sys.base_prefix).resolve())')"

# Collect ancestor directories needed strictly for symlink/realpath metadata traversal
TRAVERSE_LIST=()
while IFS= read -r line; do
  [[ -n "$line" ]] && TRAVERSE_LIST+=("$line")
done < <("$PYTHON_BIN" -c 'import pathlib, sys
seen = set()
fixed = {"/", "/Users", "/private", "/private/var", "/private/tmp", "/var", "/tmp"}
ancestors = []
for raw in sys.argv[1:]:
    p = pathlib.Path(raw).resolve()
    cur = p.parent
    while str(cur) != "/" and str(cur) not in fixed:
        s = str(cur)
        if s not in seen:
            seen.add(s)
            ancestors.append(s)
        cur = cur.parent
for item in ancestors[:6]:
    print(item)' "$SCRIPT_DIR" "$VENV_DIR" "$PYTHON_BASE" "$WORKSPACE")

while [[ ${#TRAVERSE_LIST[@]} -lt 6 ]]; do
  TRAVERSE_LIST+=("/dev/null")
done

if [[ $VERIFY_MODE -eq 1 ]]; then
  REAL_HOME_ARG="$HOME"
  CMD=("$PYTHON_BIN" "$SCRIPT_DIR/verify_sandbox.py" "--port" "$PORT" "--real-home" "$REAL_HOME_ARG")
  if [[ $CHECK_SERVER -eq 1 ]]; then
    CMD+=("--check-server")
  fi
elif [[ $# -gt 0 ]]; then
  CMD=("$@")
else
  CMD=("$PYTHON_BIN" "$SCRIPT_DIR/coding_agent_harness.py" "--interactive")
fi

# Strip host secrets & env vars via env -i; expose only safe sandbox paths + loopback URL
SANDBOX_PATH="/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin:$VENV_DIR/bin"

exec /usr/bin/sandbox-exec \
  -f "$SB_PROFILE" \
  -D "PORT=$PORT" \
  -D "HARNESS_DIR=$SCRIPT_DIR" \
  -D "VENV_DIR=$VENV_DIR" \
  -D "PYTHON_BASE=$PYTHON_BASE" \
  -D "WORKSPACE=$WORKSPACE" \
  -D "SANDBOX_HOME=$SANDBOX_HOME" \
  -D "SANDBOX_TMP=$SANDBOX_TMP" \
  -D "TRAVERSE_1=${TRAVERSE_LIST[0]}" \
  -D "TRAVERSE_2=${TRAVERSE_LIST[1]}" \
  -D "TRAVERSE_3=${TRAVERSE_LIST[2]}" \
  -D "TRAVERSE_4=${TRAVERSE_LIST[3]}" \
  -D "TRAVERSE_5=${TRAVERSE_LIST[4]}" \
  -D "TRAVERSE_6=${TRAVERSE_LIST[5]}" \
  /usr/bin/env -i \
    "PATH=$SANDBOX_PATH" \
    "HOME=$SANDBOX_HOME" \
    "TMPDIR=$SANDBOX_TMP" \
    "XDG_CONFIG_HOME=$SANDBOX_HOME/.config" \
    "XDG_CACHE_HOME=$SANDBOX_HOME/.cache" \
    "LANG=en_US.UTF-8" \
    "TERM=${TERM:-xterm-256color}" \
    "OPENAI_BASE_URL=http://127.0.0.1:${PORT}/v1" \
    "OPENAI_API_KEY=local-sandbox" \
    "MLX_SERVER_PORT=$PORT" \
    "SANDBOX_WORKSPACE=$WORKSPACE" \
    "${CMD[@]}"
