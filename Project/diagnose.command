#!/bin/bash
set -eu
ROOT="$(cd -- "$(dirname -- "$0")" && pwd -P)"
export PATH="/Library/Frameworks/Python.framework/Versions/3.11/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
PYTHON=""
for candidate in python3.11 python3; do
  if command -v "$candidate" >/dev/null 2>&1; then
    if "$candidate" -I -c 'import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)' >/dev/null 2>&1; then
      PYTHON="$(command -v "$candidate")"
      break
    fi
  fi
done
if [ -z "$PYTHON" ]; then
  echo "Python 3.11 is required. Open ../Study/05-install-and-operate.md for the official installation options."
  exit 2
fi
STATUS=0
"$PYTHON" -I -B "$ROOT/tools/handoff.py" diagnose "$@" || STATUS=$?
if [ -t 0 ] && [ "${DEMISTIFY_NO_PAUSE:-0}" != 1 ]; then
  echo
  read -r -p "Press Return to close this window... " _reply || true
fi
exit "$STATUS"
