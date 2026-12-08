#!/bin/sh
# Starts uvicorn with settings taken from the environment (see .env.example).
set -eu

# Workers: a number, or "auto" = CPU cores visible to the container minus 1 (min 1).
WORKERS="${WEB_CONCURRENCY:-8}"
if [ "$WORKERS" = "auto" ]; then
    # Not `nproc`: GNU nproc returns OMP_NUM_THREADS (=1 here). Count the CPUs this
    # container may use, capped by a --cpus / compose `cpus:` quota if one is set.
    CORES=$(python - <<'PY'
import math, os
n = len(os.sched_getaffinity(0))
try:
    quota, period = open("/sys/fs/cgroup/cpu.max").read().split()
    if quota != "max":
        n = min(n, max(1, math.ceil(int(quota) / int(period))))
except (OSError, ValueError):
    pass
print(n)
PY
)
    WORKERS=$(( CORES > 2 ? CORES - 1 : 1 ))
fi

# jemalloc: faster allocation for PyTorch on CPU and less memory fragmentation
# across many long-running workers. Disable with USE_JEMALLOC=0.
if [ "${USE_JEMALLOC:-1}" = "1" ] && [ -f /usr/local/lib/libjemalloc.so.2 ]; then
    export LD_PRELOAD="/usr/local/lib/libjemalloc.so.2${LD_PRELOAD:+:$LD_PRELOAD}"
    export MALLOC_CONF="${MALLOC_CONF:-background_thread:true,dirty_decay_ms:10000,muzzy_decay_ms:10000}"
fi

echo "Starting Pocket-TTS: workers=$WORKERS torch_threads=${TORCH_THREADS:-1} cpus_visible=${CORES:-n/a} jemalloc=${USE_JEMALLOC:-1}"

# Optional load shedding: max open connections per worker before uvicorn answers 503.
set -- --host 0.0.0.0 --port 8000 --workers "$WORKERS" --timeout-keep-alive 3000
if [ -n "${MAX_CONNECTIONS_PER_WORKER:-}" ]; then
    set -- "$@" --limit-concurrency "$MAX_CONNECTIONS_PER_WORKER"
fi

exec uvicorn main:app "$@"
