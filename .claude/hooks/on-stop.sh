#!/usr/bin/env bash
# Stop hook for cloud sessions: don't let Claude finish while scripts/check.sh
# fails. Blocks up to three times, then gives up and tells the user.
set -u

[ "${CLAUDE_CODE_REMOTE:-}" = "true" ] || exit 0

cd "${CLAUDE_PROJECT_DIR:-$(dirname "$0")/../..}" || exit 0

LOG=/tmp/check.log
TRIES=/tmp/check.tries
MAX_TRIES=3

if scripts/check.sh >"$LOG" 2>&1; then
  rm -f "$TRIES"
  exit 0
fi

tries=$(cat "$TRIES" 2>/dev/null || echo 0)
case "$tries" in ''|*[!0-9]*) tries=0 ;; esac
tries=$((tries + 1))

if [ "$tries" -gt "$MAX_TRIES" ]; then
  rm -f "$TRIES"
  printf '{"systemMessage": "scripts/check.sh still fails after %d attempts; stopping anyway. See /tmp/check.log."}\n' "$MAX_TRIES"
  exit 0
fi
echo "$tries" >"$TRIES"

{
  echo "scripts/check.sh failed (attempt $tries of $MAX_TRIES). Last 80 lines of $LOG:"
  echo
  tail -n 80 "$LOG"
  echo
  echo "Fix the failures before finishing."
  echo "If a check is wrong or you can't reach something, don't work around it. Say what's blocking you."
} >&2
exit 2
