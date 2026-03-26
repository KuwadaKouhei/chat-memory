#!/bin/bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
input=$(cat)
echo "$input" | uv run --project "$PROJECT_DIR" -- python -m chat_memory.hooks.on_prompt
