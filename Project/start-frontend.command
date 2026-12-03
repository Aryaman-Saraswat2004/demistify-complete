#!/bin/bash
# Start the frontend against the dependencies that are already installed.
#
# This used to run `npm install` on every launch, which is the same mistake
# start-backend.command documents at length and for the same reasons: it needs
# the network, it can take minutes, and — the real risk — `npm install` is
# allowed to *change* a working tree of dependencies. It resolves semver ranges
# afresh, so a patch release published this morning can land in node_modules
# seconds before a demo, and package-lock.json can be rewritten underneath a
# clean checkout.
#
# So: verify, don't install. If dependencies are missing, say exactly what to
# run and stop. `npm ci` is the command to use when they are — it installs the
# locked versions exactly and never edits the lockfile — but it is setup, and
# setup is a thing to do deliberately, not four seconds before an interview.
cd "$(dirname "$0")/frontend_app" || exit 1
echo "== Demistify frontend =="

if [ ! -d node_modules ] || [ ! -d node_modules/next ]; then
  echo
  echo "  Frontend dependencies are not installed."
  echo
  echo "  Set them up once, from the frontend_app folder:"
  echo "      npm ci"
  echo
  echo "  Nothing has been installed or changed."
  echo
  exit 1
fi

echo
echo "Starting frontend on http://localhost:3000 ..."
echo
npm run dev
