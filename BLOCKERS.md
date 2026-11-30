# BLOCKERS

## Active
- **F5 NOT CERTIFIED (nominal).** Valid C0=17.02 (2/2 healthy) and D0=18.12 (2/2 degraded).
  Edge ranking (Beyla) surfaced ts-auth-service; auth:4 recovers D0 but not CH=29.0; auth:8 at
  CH=29.0 is INVALID (reproducible 2x) — memory telemetry (generator/broker/cluster/storage
  memory) absent from Mimir during the 29.0 load (Alloy/cadvisor scraper gap under load; present
  at idle, 795 series). k6 0 failed, 0 drops, replicas stable → NOT a capacity result.
- **Limiting condition:** CH=29.0 (trace-geometry target, D0*1.25=22.65 → first eligible NASA
  grid point 29.0) exceeds reliable telemetry range; the memory series drop makes runtime_headroom
  unverifiable. Do not fabricate PASS; do not reduce target post hoc.
- **Decision needed:** (A) fix the Alloy/cadvisor memory-scrape gap under load (infra) then re-run
  CH; (B) validate whether the NASA geometry genuinely needs 29.0 vs a lower measurable CH;
  (C) accept NOT CERTIFIED and propose a fixed-resource baseline workload.

## Resolved this session
- Discovery stable under constant load (600s, 0 anomalies); order cold start ~7 min; F5 "No
  instances" = client-side (seat Ribbon) staleness during scaling → require_stable_discovery gate.
- Collectors implemented + validated (discovery_stable=true, edge ranking verified).
- Adaptive patch (a49607d), state fix (b4cc940), nominal patch (7053d80), collectors (666c23c).
- F5 state-check drift (orders/contacts = load output) → excluded from stability hash.

## Known limitations (not blockers)
- rabbitmq_cpu/database/gateway age_expr lack container_id join (latent).
- mongodb_*/JVM heap absent (documented).