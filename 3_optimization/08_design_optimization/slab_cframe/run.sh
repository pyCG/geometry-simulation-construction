#!/usr/bin/env bash
# slab_cframe/run.sh - the slab comparison in the cframe AppFrame, with the streamlit of the active environment (cframe, the CSCP AppFrame, installed in it).
#   bash 3_optimization/08_design_optimization/slab_cframe/run.sh [port]      -> http://localhost:<port>/slab/   (default 8524)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PORT="${1:-8524}"
exec "${STREAMLIT:-streamlit}" run "$HERE/app.py" --server.port "$PORT" \
    --server.baseUrlPath slab --server.headless true --browser.gatherUsageStats false
