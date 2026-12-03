#!/bin/bash
#
# Demistify Control Center — the human-facing menu.
#
# The launcher a person double-clicks lives outside the repository, because it
# has to sit next to the project folder in Finder. It is deliberately tiny: it
# finds this file and hands over. Everything that makes a decision lives here,
# inside the repository, so it is version-controlled, reviewable, and covered
# by tests/test_control_center.py.
#
# ---------------------------------------------------------------------------
# SAFETY CONTRACT
# ---------------------------------------------------------------------------
# This script verifies. It never repairs, and it never destroys.
#
# There is no path through this menu that deletes source, deletes an index,
# deletes the explanation cache, edits configuration, resets or rewrites git
# state, pushes, installs or upgrades a dependency, rebuilds an index, or
# terminates a process. Not as a policy someone has to remember -- there is no
# code here that does any of those things, and the test suite asserts their
# absence rather than trusting this comment.
#
# The reason is specific rather than general. The moment this script exists to
# serve is the ten minutes before a live demo, which is exactly when a
# "helpful" automatic repair does the most damage: it needs the network, it
# takes minutes, and it can change an environment that was working. So when
# something is missing, this script says precisely what is missing and stops.
# Fixing it is a decision a person makes with time to spare, not something a
# menu does on their behalf while they are watching.
#
# Terminating processes is refused for the same reason, plus a sharper one: no
# ownership test available to a shell script is good enough to promise that the
# thing being killed is mine. `killall python`/`killall node` would end a
# Jupyter kernel or an unrelated dev server just as happily as they would end
# this app. So when a port is occupied by something that is not Demistify, this
# script reports the conflict and changes nothing at all.
#
# ---------------------------------------------------------------------------
# WHY SERVICES GET THEIR OWN WINDOWS
# ---------------------------------------------------------------------------
# Run opens the backend and the frontend in their own Terminal windows, via the
# project's existing start-*.command scripts, rather than running them as
# children of this menu. Three things follow from that, all of them wanted:
#
#   * closing the Control Center cannot take the app down with it -- this
#     process is a menu, not the thing keeping the demo alive;
#   * each service's log is visible in its own window, where someone can read
#     it if something goes wrong mid-demo;
#   * stopping a service is closing its window or pressing Ctrl-C in it -- an
#     affordance macOS already provides, which is safer and more obvious than
#     any Stop button this menu could offer. See START_HERE.md.
#
# ---------------------------------------------------------------------------

set -u

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd -P)"
WORKSPACE="$(cd -- "$ROOT/.." && pwd -P)"

BACKEND_PORT=8000
FRONTEND_PORT=3000

# Positive identification from the service's own response. Never the port
# number alone -- telling "my backend is already up" apart from "something
# unrelated owns 8000" is the entire point, and only the body can do that.
BACKEND_MARKER="Demistify Backend"     # main.py's `/` returns this in JSON
FRONTEND_MARKER="Demistify"            # layout.tsx sets <title>Demistify</title>

# The backend loads the embedding model before it answers, and the frontend
# compiles on first request; both are slow once and fast afterwards.
BACKEND_READY_TIMEOUT=120
FRONTEND_READY_TIMEOUT=180

BOLD=$'\033[1m'; DIM=$'\033[2m'; RESET=$'\033[0m'
GREEN=$'\033[32m'; YELLOW=$'\033[33m'; RED=$'\033[31m'

say()  { printf '%s\n' "$*"; }
ok()   { printf '  %s✓%s %s\n' "$GREEN" "$RESET" "$*"; }
warn() { printf '  %s!%s %s\n' "$YELLOW" "$RESET" "$*"; }
bad()  { printf '  %s✗%s %s\n' "$RED" "$RESET" "$*"; }

pause() { printf '\n%sPress return to go back to the menu.%s ' "$DIM" "$RESET"; read -r _; }

# --------------------------------------------------------------------------
# port inspection -- read-only
# --------------------------------------------------------------------------

port_listening() {
    lsof -nP -iTCP:"$1" -sTCP:LISTEN >/dev/null 2>&1
}

# Echoes FREE, DEMISTIFY or FOREIGN. Never acts on the answer.
port_state() {
    local port="$1" marker="$2" body
    if ! port_listening "$port"; then
        printf 'FREE'
        return
    fi
    body="$(curl -fsS --max-time 5 "http://127.0.0.1:${port}/" 2>/dev/null)"
    if [ -n "$body" ] && printf '%s' "$body" | grep -q "$marker"; then
        printf 'DEMISTIFY'
    else
        printf 'FOREIGN'
    fi
}

describe_conflict() {
    local port="$1"
    say ""
    say "  What is on port ${port} right now:"
    lsof -nP -iTCP:"$port" -sTCP:LISTEN 2>/dev/null | sed 's/^/    /' || true
    say ""
    say "  Demistify has not been started and nothing has been terminated."
    say "  Quit whatever owns that port yourself, then run this again."
}

wait_until_ready() {
    local port="$1" marker="$2" limit="$3" label="$4" waited=0 body
    printf '  waiting for %s ' "$label"
    while [ "$waited" -lt "$limit" ]; do
        body="$(curl -fsS --max-time 3 "http://127.0.0.1:${port}/" 2>/dev/null)"
        if [ -n "$body" ] && printf '%s' "$body" | grep -q "$marker"; then
            printf ' ready\n'
            return 0
        fi
        printf '.'
        sleep 2
        waited=$((waited + 2))
    done
    printf ' timed out after %ss\n' "$limit"
    return 1
}

# --------------------------------------------------------------------------
# prerequisites -- reported, never installed
# --------------------------------------------------------------------------

prerequisites_ok() {
    local missing=0
    if [ ! -x "$ROOT/venv/bin/python" ]; then
        bad "Python environment missing (venv/)"
        missing=1
    fi
    if [ ! -d "$ROOT/frontend_app/node_modules" ]; then
        bad "Frontend dependencies missing (frontend_app/node_modules)"
        missing=1
    fi
    if [ ! -f "$ROOT/.env" ]; then
        bad "Backend configuration missing (.env)"
        missing=1
    fi
    if [ ! -f "$ROOT/frontend_app/.env.local" ]; then
        bad "Frontend configuration missing (frontend_app/.env.local)"
        missing=1
    fi
    if [ "$missing" -ne 0 ]; then
        say ""
        say "  This is first-time setup, and it is not something to do now if a"
        say "  demo is imminent. START_HERE.md has the full instructions; the"
        say "  short version, run once from the project folder, is:"
        say ""
        say "      python3.11 -m venv venv"
        say "      ./venv/bin/pip install -r requirements.txt"
        say "      cd frontend_app && npm ci"
        say ""
        say "  Nothing has been installed or changed."
        return 1
    fi
    return 0
}

# --------------------------------------------------------------------------
# 1. Run Demistify
# --------------------------------------------------------------------------

run_demistify() {
    say ""
    say "${BOLD}Run Demistify${RESET}"
    say ""

    prerequisites_ok || return 0

    local backend frontend
    backend="$(port_state "$BACKEND_PORT" "$BACKEND_MARKER")"
    frontend="$(port_state "$FRONTEND_PORT" "$FRONTEND_MARKER")"

    if [ "$backend" = "FOREIGN" ]; then
        bad "Port ${BACKEND_PORT} is in use by something that is not Demistify."
        describe_conflict "$BACKEND_PORT"
        return 0
    fi
    if [ "$frontend" = "FOREIGN" ]; then
        bad "Port ${FRONTEND_PORT} is in use by something that is not Demistify."
        describe_conflict "$FRONTEND_PORT"
        return 0
    fi

    if [ "$backend" = "DEMISTIFY" ]; then
        ok "Backend already running on ${BACKEND_PORT} — reusing it."
    else
        ok "Starting the backend in its own Terminal window…"
        open "$ROOT/start-backend.command"
    fi

    if [ "$frontend" = "DEMISTIFY" ]; then
        ok "Frontend already running on ${FRONTEND_PORT} — reusing it."
    else
        ok "Starting the frontend in its own Terminal window…"
        open "$ROOT/start-frontend.command"
    fi

    say ""
    if ! wait_until_ready "$BACKEND_PORT" "$BACKEND_MARKER" \
                          "$BACKEND_READY_TIMEOUT" "the backend"; then
        bad "The backend did not become ready. Read its Terminal window for the reason."
        say "  The browser has not been opened. Nothing has been changed."
        return 0
    fi
    if ! wait_until_ready "$FRONTEND_PORT" "$FRONTEND_MARKER" \
                          "$FRONTEND_READY_TIMEOUT" "the frontend"; then
        bad "The frontend did not become ready. Read its Terminal window for the reason."
        say "  The browser has not been opened. Nothing has been changed."
        return 0
    fi

    say ""
    ok "Demistify is up. Opening http://localhost:${FRONTEND_PORT}"
    open "http://localhost:${FRONTEND_PORT}"
    say ""
    say "  ${DIM}Each service has its own Terminal window. Closing this menu"
    say "  leaves them running; close a service's own window to stop it.${RESET}"
}

# --------------------------------------------------------------------------
# 2. Readiness check
# --------------------------------------------------------------------------

readiness_check() {
    say ""
    if [ ! -x "$ROOT/venv/bin/python" ]; then
        bad "Cannot run the readiness check: the Python environment is missing."
        say "  See START_HERE.md, 'First-time setup'. Nothing has been changed."
        return 0
    fi
    "$ROOT/venv/bin/python" "$ROOT/scripts/readiness_check.py"
}

# --------------------------------------------------------------------------
# 3-7. reveal things
# --------------------------------------------------------------------------

reveal() {
    local target="$1" label="$2"
    if [ ! -e "$target" ]; then
        bad "$label was not found at the expected location."
        return 0
    fi
    ok "Opening $label"
    open "$target"
}

# --------------------------------------------------------------------------
# menu
# --------------------------------------------------------------------------

menu() {
    say ""
    say "${BOLD}  DEMISTIFY CONTROL CENTER${RESET}"
    say "${DIM}  $ROOT${RESET}"
    say ""
    say "    1  Run Demistify"
    say "    2  Pre-Interview Readiness Check"
    say "    3  Open START_HERE"
    say "    4  Open Interview Preparation Guide"
    say "    5  Open Technical Architecture"
    say "    6  Open Demo Folder"
    say "    7  Open Demistify Project Folder"
    say "    8  Exit"
    say ""
}

main() {
    while true; do
        menu
        printf '  Choose 1-8: '
        if ! read -r choice; then
            say ""
            return 0
        fi
        case "$choice" in
            1) run_demistify; pause ;;
            2) readiness_check; pause ;;
            3) reveal "$ROOT/START_HERE.md" "START_HERE.md"; pause ;;
            4) reveal "$ROOT/INTERVIEW_PREP.md" "INTERVIEW_PREP.md"; pause ;;
            5) reveal "$ROOT/docs/project/ARCHITECTURE.md" "ARCHITECTURE.md"; pause ;;
            6) reveal "$WORKSPACE/Demo" "the Demo folder"; pause ;;
            7) reveal "$ROOT" "the Demistify project folder"; pause ;;
            8) say ""; say "  Any running services are unaffected."; say ""; return 0 ;;
            *) say ""; warn "Choose a number from 1 to 8."; pause ;;
        esac
    done
}

main "$@"
