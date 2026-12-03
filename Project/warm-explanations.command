#!/bin/bash
# Pre-generate every node explanation the demo will need, once, ahead of time.
# Run this after indexing and before an interview — then every node click is a
# local cache hit instead of a 7-23s free-tier LLM call that might rate-limit.
cd "$(dirname "$0")"
source venv/bin/activate

# No default user id.
#
# There used to be a Clerk id baked in here. Clerk issues a new id per account,
# so the moment the demo is signed in as anyone else — a fresh account, a
# different machine — that default silently warmed a *stale* index belonging to
# a user who is not the one presenting. The failure is invisible: the script
# reports success, and every node click during the demo is still a cold call.
# Fail loudly instead of guessing.
USER_ID="${1:-$DEMO_USER_ID}"

if [ -z "$USER_ID" ]; then
  echo "  No user id given."
  echo
  echo "  Pass it as an argument:"
  echo "      ./warm-explanations.command <clerk_user_id>"
  echo "  or set it in the environment:"
  echo "      export DEMO_USER_ID=<clerk_user_id>"
  echo
  echo "  It is the id shown in the dashboard URL / Clerk session for the"
  echo "  account you will actually be signed in as."
  echo
  read -n 1 -s -p "  Press any key to close."
  exit 1
fi

echo "== Pre-generating explanations for $USER_ID =="
echo "This talks to free-tier models and deliberately paces itself, so expect"
echo "a few minutes. Already-cached entries are skipped, so re-running is cheap."
echo
python scripts/warm_explanations.py "$USER_ID"
echo
echo "Press any key to close."
read -n 1 -s
