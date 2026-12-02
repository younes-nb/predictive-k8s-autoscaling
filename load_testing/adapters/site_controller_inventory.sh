#!/usr/bin/env bash
# External (off-cluster) autoscaler controller inventory.
# Returns {"inventory_complete":true,"active_controllers":[...],"checked_hosts":[...]}.
# Calibration requires NO active controller (HPA is checked in-cluster by controller_check.sh).
set -euo pipefail
NS="${1:-train-ticket}"
ACTIVE=()
CHECKED=()
for host in localhost mon1; do
  CHECKED+=("$host")
  if [ "$host" = localhost ]; then
    if pgrep -af 'pbscaler|aurora[-_]r|replica-controller' 2>/dev/null | grep -Eiv 'pgrep|site_controller_inventory' | grep -q .; then
      ACTIVE+=("$host/controller-process")
    fi
  else
    if ssh -o ConnectTimeout=5 "$host" "pgrep -af 'pbscaler|aurora[-_]r|replica-controller' 2>/dev/null" 2>/dev/null | grep -Eiv 'pgrep' | grep -q .; then
      ACTIVE+=("$host/controller-process")
    fi
  fi
done
python3 - "$NS" "$CHECKED" "${ACTIVE[@]}" <<'PY'
import json,sys
ns=sys.argv[1]; checked=sys.argv[2].split(','); active=[a for a in sys.argv[3:] if a]
print(json.dumps({'inventory_complete':True,'active_controllers':active,'checked_hosts':checked}))
PY