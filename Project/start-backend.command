#!/bin/bash
# Start the backend against the environment that is already set up.
#
# This used to run `pip install -r requirements.txt` on every launch. That is
# the wrong thing to do seconds before a demo: it needs the network, it can
# take minutes, and — the real risk — it can *change* a working environment.
# This project's macOS environment was assembled deliberately (arm64-native
# wheels, a specific SciPy that avoids a loader failure on this machine), and a
# re-resolve at startup is exactly how that gets undone in front of an audience.
#
# So: verify, don't install. If something is missing, say precisely what to run
# and stop, rather than trying to fix it here.
cd "$(dirname "$0")"
echo "== Demistify backend =="

if [ ! -x venv/bin/python ]; then
  echo
  echo "  No virtual environment found at ./venv"
  echo
  echo "  Set it up once with:"
  echo "      python3.11 -m venv venv"
  echo "      source venv/bin/activate"
  echo "      pip install -r requirements.txt"
  echo
  exit 1
fi

source venv/bin/activate

# Actually import the runtime dependencies. Do not weaken this to find_spec.
#
# find_spec only proves Python can *locate* a package, which is precisely the
# check that would have passed during the failure this project already hit: a
# venv copied from another Mac had every path and every .so file present, and
# macOS refused the native libraries at dlopen time. scipy failed with
#   "section '__DATA/__thread_bss' has a zero-fill section type, but offset
#    field is not zero"
# and pydantic_core, onnxruntime and sklearn failed the same way. Every one of
# them would have satisfied find_spec.
#
# Importing is the only check that exercises the native loader, which is where
# this class of failure lives. It costs a few seconds once, at the moment when
# finding out is cheapest.
if ! python - <<'PY'
import sys
failed = []
for name in ("fastapi", "uvicorn", "onnxruntime", "faiss", "numpy", "sklearn"):
    try:
        __import__(name)
    except Exception as e:
        # Type and message only. A traceback here would bury the one line that
        # matters under frames from inside the library.
        failed.append(f"{name}: {type(e).__name__}: {e}")
if failed:
    print("  Environment check failed:")
    for line in failed:
        print("    - " + line)
    sys.exit(1)
PY
then
  echo
  echo "  The venv exists but its packages do not load on this machine."
  echo "  This is usually a venv copied from another Mac: the files are there,"
  echo "  but macOS rejects the native libraries. Rebuild it natively:"
  echo
  echo "      rm -rf venv"
  echo "      python3.11 -m venv venv"
  echo "      source venv/bin/activate"
  echo "      pip install -r requirements.txt"
  echo
  exit 1
fi

echo
echo "Starting backend on http://localhost:8000 ..."
echo "Wait for the line: 'Demistify backend ready.' before using the app."
echo
uvicorn main:app --reload --port 8000
