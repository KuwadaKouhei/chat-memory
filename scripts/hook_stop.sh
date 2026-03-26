#!/bin/bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
LOG_FILE="$PROJECT_DIR/data/hook_stop_bash.log"

echo "$(date '+%Y-%m-%d %H:%M:%S') === hook_stop.sh started ===" >> "$LOG_FILE"
input=$(cat)
echo "$(date '+%Y-%m-%d %H:%M:%S') stdin length: ${#input}" >> "$LOG_FILE"
echo "$(date '+%Y-%m-%d %H:%M:%S') input: $input" >> "$LOG_FILE" 2>&1

echo "$input" | uv run --project "$PROJECT_DIR" -- python -m chat_memory.hooks.on_stop 2>> "$LOG_FILE"
exit_code=$?
echo "$(date '+%Y-%m-%d %H:%M:%S') exit code: $exit_code" >> "$LOG_FILE"
