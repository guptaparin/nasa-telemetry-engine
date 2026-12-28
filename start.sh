#!/usr/bin/env bash
# Set up and run the telemetry engine: API on port 8000, console on port 3000.
# Needs Python 3.12 and Node 20.9 or newer. Ctrl+C stops both servers.
#   ./start.sh [--no-browser]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
PYTHON="$ROOT/.venv/bin/python"
API_PORT=8000
WEB_PORT=3000

fail() {
    echo "ERROR: $*"
    exit 1
}

step() {
    echo "==> $1"
    shift
    "$@" || fail "that step failed"
}

assert_port_free() {
    local port="$1" owner=""
    if command -v lsof >/dev/null 2>&1; then
        owner="$(lsof -nP -iTCP:"$port" -sTCP:LISTEN 2>/dev/null |
            awk 'NR == 2 { print $1 " (PID " $2 ")" }')" || true
    elif command -v ss >/dev/null 2>&1; then
        owner="$(ss -ltnpH "sport = :$port" 2>/dev/null |
            sed -n '1s/.*users:(("\([^"]*\)",pid=\([0-9]*\).*/\1 (PID \2)/p')" || true
    fi
    # Without lsof or ss, or for another user's process, a connection still shows the port is taken.
    if [ -z "$owner" ] && (exec 3<>"/dev/tcp/127.0.0.1/$port") 2>/dev/null; then
        owner="an unknown process"
    fi
    if [ -n "$owner" ]; then
        fail "Port $port is already in use by $owner. Stop it and run start.sh again."
    fi
}

find_python() {
    local candidate
    for candidate in python3.12 python3 python; do
        if command -v "$candidate" >/dev/null 2>&1 &&
            "$candidate" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))' 2>/dev/null; then
            echo "$candidate"
            return
        fi
    done
    return 1
}

wait_ready() {
    local url="$1" i
    for ((i = 0; i < 120; i++)); do
        kill -0 "$api" 2>/dev/null && kill -0 "$web" 2>/dev/null ||
            fail "A server stopped during startup."
        if "$PYTHON" -c 'import sys, urllib.request; urllib.request.urlopen(sys.argv[1], timeout=5)' \
            "$url" >/dev/null 2>&1; then
            return
        fi
        sleep 0.5
    done
    fail "$url did not answer within a minute."
}

browser=1
[ "${1:-}" = "--no-browser" ] && browser=0

assert_port_free "$API_PORT"
assert_port_free "$WEB_PORT"
base="$(find_python)" || fail "Python 3.12 was not found. Install it from https://www.python.org/downloads/"
command -v node >/dev/null 2>&1 || fail "Node.js was not found. Install Node 24 from https://nodejs.org/"
node -e 'const [a, b] = process.versions.node.split(".").map(Number); process.exit(a > 20 || (a === 20 && b >= 9) ? 0 : 1)' ||
    fail "Node $(node --version) is too old; 20.9 or newer is needed."

cd "$ROOT"
[ -x "$PYTHON" ] || step "Creating the Python environment" "$base" -m venv .venv
# Runtime packages only, at the versions in the lock file. PyTorch is not needed to run.
step "Installing Python packages" \
    "$PYTHON" -m pip install --quiet --disable-pip-version-check -c requirements.lock.txt -e .
step "Downloading and verifying the data" "$PYTHON" -m telemetry_engine.data.download

export NEXT_TELEMETRY_DISABLED=1
cd "$ROOT/web"
if [ ! node_modules/.package-lock.json -nt package-lock.json ]; then
    step "Installing console packages" npm ci --no-fund --no-audit
fi
step "Building the console" npm run build

assert_port_free "$API_PORT"
assert_port_free "$WEB_PORT"
echo "==> Starting the API and the console"
api=""
web=""
stop_servers() {
    for pid in $api $web; do
        kill "$pid" 2>/dev/null || true
    done
    wait 2>/dev/null || true
}
trap stop_servers EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

cd "$ROOT"
"$PYTHON" -m telemetry_engine.api.app &
api=$!
cd "$ROOT/web"
node node_modules/next/dist/bin/next start -H 127.0.0.1 -p "$WEB_PORT" &
web=$!

wait_ready "http://127.0.0.1:$API_PORT/api/health"
wait_ready "http://127.0.0.1:$WEB_PORT"
url="http://localhost:$WEB_PORT"
echo "==> Console: $url   (Ctrl+C stops both servers)"
if [ "$browser" = 1 ]; then
    if command -v open >/dev/null 2>&1; then
        open "$url" || true
    elif command -v xdg-open >/dev/null 2>&1; then
        xdg-open "$url" >/dev/null 2>&1 || true
    fi
fi

while kill -0 "$api" 2>/dev/null && kill -0 "$web" 2>/dev/null; do
    sleep 1
done
fail "A server stopped. Shutting the other one down."
