#!/bin/bash
# Double-click this. It rebuilds the demo dataset and puts it back.
#
# Why this exists: it restores the demo dataset from scratch, so a wiped or
# half-written index is one double-click away from working again rather than a
# debugging session. It indexes Demistify's own source plus its README, which
# is what makes the demo self-referential -- "here is a map of the tool you are
# looking at".
#
# Both halves matter. Without the README (a non-code document) the intent
# toggle is inert: code_to_doc boosts pdf/text/readme 2x and would have nothing
# to boost, so both intents would return identical results.
#
# Safe to re-run: it clears the user's index first, so re-running never stacks
# duplicate chunks.

set -e
cd "$(dirname "$0")"

# No default user id. Clerk issues a new id per account, so a baked-in constant
# silently rebuilds an index for a user nobody is signed in as — the script
# reports success and the dashboard still shows nothing, which is the exact
# symptom this script exists to fix.
USER_ID="${1:-$DEMO_USER_ID}"

if [ -z "$USER_ID" ]; then
  echo
  echo "  No user id given."
  echo
  echo "  Pass it as an argument:"
  echo "      ./rebuild-index.command <clerk_user_id>"
  echo "  or set it in the environment:"
  echo "      export DEMO_USER_ID=<clerk_user_id>"
  echo
  echo "  It is the id of the account you will actually be signed in as."
  echo
  read -p "  Press Return to close. "
  exit 1
fi

echo
echo "  ════════════════════════════════════════════════════════"
echo "   Rebuilding the Demistify demo index"
echo "  ════════════════════════════════════════════════════════"
echo

# Pick an interpreter the pinned dependencies actually support.
#
# Two ways this goes wrong on a Mac, and both happened here:
#   - the existing venv was on 3.9 (Apple's system Python). Everything in
#     requirements.txt needs >=3.10, so pip reported the confusing
#     "Could not find a version that satisfies fastapi==0.141.1".
#   - `python3` is 3.14, which is *too new*: onnxruntime publishes no wheel
#     for it below 1.24, and this project pins 1.23.2 to match production.
#
# So: prefer 3.11 (what the deployed instance runs), then 3.12/3.13, and only
# fall back to bare python3 if none of those exist.
PY_BIN=""
for c in /opt/homebrew/bin/python3.11 python3.11 python3.12 python3.13 python3; do
  if command -v "$c" >/dev/null 2>&1; then
    V=$("$c" -c 'import sys; print("%d%02d" % sys.version_info[:2])' 2>/dev/null || echo 0)
    if [ "$V" -ge 310 ] && [ "$V" -le 313 ]; then PY_BIN="$c"; break; fi
  fi
done

if [ -z "$PY_BIN" ]; then
  echo "  !! No Python between 3.10 and 3.13 found."
  echo "     Install one with:  brew install python@3.11"
  read -p "  Press Return to close. "; exit 1
fi
echo "  Using $($PY_BIN --version) from $PY_BIN"

# Rebuild the venv if it's missing or on the wrong interpreter.
NEED_VENV=1
if [ -x venv/bin/python ]; then
  CUR=$(venv/bin/python -c 'import sys; print("%d%02d" % sys.version_info[:2])' 2>/dev/null || echo 0)
  [ "$CUR" -ge 310 ] && [ "$CUR" -le 313 ] && NEED_VENV=0
fi
if [ "$NEED_VENV" = "1" ]; then
  echo "  Recreating venv/ on a supported Python..."
  rm -rf venv
  "$PY_BIN" -m venv venv
fi

echo "  [1/3] Installing dependencies (first run takes a few minutes)..."
source venv/bin/activate
pip install --upgrade pip --quiet
pip install -r requirements.txt --quiet
echo "        done"
echo

echo "  [2/3] Building the index locally..."
# The heredoc is quoted, so the id is handed over through the environment
# rather than interpolated into the script body.
DEMISTIFY_USER_ID="$USER_ID" python - <<'PY'
import os, sys, shutil
sys.path.insert(0, os.getcwd())

USER_ID = os.environ["DEMISTIFY_USER_ID"]

from core.chunker import process_code_zip, process_plaintext
from core.embedding import embed_chunks, build_or_update_index

# Start clean so re-runs don't stack duplicate chunks onto the same index.
local_dir = os.path.join("vectorstore", USER_ID)
if os.path.isdir(local_dir):
    shutil.rmtree(local_dir)

# --- the code half: Demistify's own source, zipped in memory
import io, zipfile
buf = io.BytesIO()
with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
    for root in ("core", "routers"):
        for dirpath, _, files in os.walk(root):
            if "__pycache__" in dirpath:
                continue
            for fn in files:
                if fn.endswith(".py"):
                    p = os.path.join(dirpath, fn)
                    z.write(p, p)
    z.write("main.py", "main.py")
code_chunks = process_code_zip(buf.getvalue(), source="demistify-source.zip")
print(f"        code: {len(code_chunks)} chunks")

# --- the documentation half. Without a non-code document the intent toggle is
#     inert: code_to_doc boosts pdf/text/readme 2x and has nothing to boost.
doc_chunks = process_plaintext(open("README.md").read(), source="architecture-notes.md")
print(f"        docs: {len(doc_chunks)} chunks")

chunks = code_chunks + doc_chunks
print(f"        embedding {len(chunks)} chunks...")
emb = embed_chunks(chunks)
count, index_path, meta_path = build_or_update_index(emb, chunks, USER_ID)
print(f"        built: {count} vectors -> {index_path}")
PY
echo

echo "  [3/3] Verifying against the local backend..."
sleep 1
if curl -s -m 10 "http://localhost:8000/file-summary?user_id=$USER_ID"; then
  echo
  echo
  echo "  ^ if that shows files > 0, the demo is ready at http://localhost:3000"
else
  echo "  (backend not running -- start it with start-backend.command;"
  echo "   the index is built either way)"
fi
echo
echo "  Optional but recommended before a demo:"
echo "    ./warm-explanations.command $USER_ID   # pre-generates node explanations"
echo
read -p "  Press Return to close. "
