#!/usr/bin/env bash
# Execute on the dedicated load generator. Stage the repository/config/seed first.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
exec python3 "$HERE/experiment.py" "$@"
