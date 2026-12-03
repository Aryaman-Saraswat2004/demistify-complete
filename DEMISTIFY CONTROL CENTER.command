#!/bin/bash
#
# Demistify Control Center — the file a person double-clicks in Finder.
#
# This is the canonical copy. The one that actually gets double-clicked lives
# one level up, beside the project folder, as "DEMISTIFY CONTROL CENTER.command"
# — Finder is where it has to be, and Finder is outside the repository. Keeping
# the original in here means the launcher is version-controlled like everything
# else, and tests/test_control_center.py asserts the deployed copy still matches
# it, so the two cannot quietly drift apart.
#
# It is deliberately this small. A wrapper that cannot be reviewed at a glance
# is a wrapper nobody reviews, and every decision worth making lives in
# scripts/control_center.sh where it is tested.
#
# It finds itself rather than being told where it is: no absolute path is
# written down here, so the whole workspace folder can be renamed or moved and
# this keeps working. `pwd -P` and the quoting throughout are what make that
# safe for a path containing spaces and hyphens, which this one has.

set -u

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
CONTROL="$HERE/Project/scripts/control_center.sh"

if [ ! -f "$CONTROL" ]; then
    printf '\n  Could not find the Demistify project.\n\n'
    printf '  Expected it here:\n      %s\n\n' "$HERE/Project"
    printf '  This launcher has to stay in the same folder as the Demistify\n'
    printf '  project folder. Nothing has been changed.\n\n'
    printf '  Press return to close. '
    read -r _
    exit 1
fi

exec /bin/bash "$CONTROL"
