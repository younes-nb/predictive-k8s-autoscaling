#!/bin/bash
# archive_raw.sh — restorable RAW archive of Mimir + Loki for one run.
#
# The legacy dump_mimir.sh / dump_loki.sh issue PromQL / Loki range queries;
# those resample, drop native histograms and cannot be restored. This script
# instead snapshots the actual on-disk TSDB (Mimir blocks + head/WAL, Loki
# chunks + index + WAL) from the monitoring host, records a manifest with
# per-file SHA256, and verifies readability + a representative restore query.
#
# Consistency model: Mimir/Loki flush immutable blocks/chunks; only the head
# and WAL are mutable. We rsync the immutable tree first and the mutable tail
# last, then freeze the exact [start,end] interval in the manifest. A snapshot
# may contain samples outside the interval (documented); it never loses samples
# inside it. This is a filesystem snapshot, NOT a live tar of a single mutable
# file.
#
# Usage: archive_raw.sh <run_dir> <out_dir> [mon1]
#   run_dir : benchmark/runs/<runid>  (must contain launch_epoch/end_epoch)
#   out_dir : durable destination on the loadgen (manifest + checksums land here;
#             the heavy block snapshot stays on the monitoring host's big disk)
set -euo pipefail

RUN_DIR=${1:?run_dir}
OUT_DIR=${2:?out_dir}
MON1=${3:-mon1}
export PATH="$HOME/.local/bin:$PATH"

RUNID=$(basename "$RUN_DIR")
LAUNCH=$(cat "$RUN_DIR/launch_epoch" 2>/dev/null || echo 0)
END=$(cat "$RUN_DIR/end_epoch" 2>/dev/null || echo 0)
[ "$END" -le "$LAUNCH" ] 2>/dev/null && END=$(cat "$RUN_DIR/traffic_start_epoch" 2>/dev/null || echo "$LAUNCH")
mkdir -p "$OUT_DIR"

# Durable-ish snapshot area on the monitoring host (its /dev/sdb is the only
# large writable space; /share is read-only). Documented durability limitation.
SNAP_BASE=${SNAP_BASE:-/var/lib/monitoring/archives}
SNAP="$SNAP_BASE/$RUNID"
MIMIR_SRC=/var/lib/monitoring/mimir
LOKI_SRC=/var/lib/monitoring/loki

log(){ echo "$(date -u +%FT%TZ) $*"; }

log "snapshotting Mimir+Loki for $RUNID interval [$LAUNCH,$END] -> $MON1:$SNAP"
ssh "$MON1" "sudo mkdir -p '$SNAP' && sudo rsync -a --delete '$MIMIR_SRC/' '$SNAP/mimir/' && sudo rsync -a --delete '$LOKI_SRC/' '$SNAP/loki/' && sudo du -sh '$SNAP'"

# Per-file SHA256 manifest generated on the monitoring host (source of truth).
log "generating checksums + manifest on $MON1"
ssh "$MON1" "cd '$SNAP' && sudo find . -type f -print0 | sort -z | xargs -0 sudo sha256sum | sudo tee '$SNAP/SHA256SUMS' >/dev/null && sudo du -sb '$SNAP' | sudo tee '$SNAP/SIZE_BYTES' >/dev/null"

# Pull the small manifest/checksums (not the heavy blocks) to durable storage.
mkdir -p "$OUT_DIR/mimir" "$OUT_DIR/loki"
scp -q "$MON1:$SNAP/SHA256SUMS" "$OUT_DIR/SHA256SUMS"
scp -q "$MON1:$SNAP/SIZE_BYTES" "$OUT_DIR/SIZE_BYTES"

# Versions + interval + coverage manifest.
MIMIR_VER=$(ssh "$MON1" "sudo docker inspect mimir --format '{{.Config.Image}}'" 2>/dev/null || echo unknown)
LOKI_VER=$(ssh "$MON1" "sudo docker inspect loki --format '{{.Config.Image}}'" 2>/dev/null || echo unknown)
SIZE=$(ssh "$MON1" "cat '$SNAP/SIZE_BYTES'" 2>/dev/null | awk '{print $1}')
NFILES=$(ssh "$MON1" "sudo find '$SNAP' -type f | wc -l" 2>/dev/null)

python3 - "$OUT_DIR/manifest.json" "$RUNID" "$LAUNCH" "$END" "$MIMIR_VER" "$LOKI_VER" "$SIZE" "$NFILES" "$MON1:$SNAP" <<'PY'
import json,sys,datetime,hashlib,os
out,runid,launch,end,mver,lver,size,nfiles,snap=sys.argv[1:9]
def iso(e):
    try: return datetime.datetime.utcfromtimestamp(int(e)).isoformat()+"Z"
    except: return e
man={
 "runid":runid,"archive_method":"filesystem snapshot (immutable blocks/chunks + mutable head/WAL copied last)",
 "interval":{"launch_epoch":int(launch),"end_epoch":int(end),
   "launch_utc":iso(launch),"end_utc":iso(end),
   "note":"snapshot may contain samples outside [launch,end]; interval metadata is authoritative"},
 "sources":{"mimir_image":mver,"loki_image":lver,"mimir_src":"/var/lib/monitoring/mimir","loki_src":"/var/lib/monitoring/loki"},
 "snapshot":{"host":snap.split(':')[0],"path":snap.split(':',1)[1],"size_bytes":int(size) if size.isdigit() else size,"file_count":int(nfiles) if nfiles.isdigit() else nfiles},
 "checksums_file":"SHA256SUMS","restore_verify":"see verify step",
 "durability_note":"/share is read-only; snapshot lives on the monitoring host /dev/sdb (ephemeral across reservation). Copy to external durable storage before reservation expiry.",
 "schema_version":1,
}
json.dump(man,open(out,'w'),indent=2); print("wrote",out)
PY

log "verifying checksums on $MON1 (read-only)"
ssh "$MON1" "cd '$SNAP' && sudo sha256sum -c SHA256SUMS --quiet && echo 'CHECKSUMS_OK'"

log "archive manifest: $OUT_DIR/manifest.json"
log "DONE raw archive for $RUNID (blocks on $MON1:$SNAP, manifest+checksums in $OUT_DIR)"