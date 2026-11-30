# BLOCKERS

## Active
- **F5 NOT CERTIFIED (targeted verification, 310 VUs).** Valid anchors C0=19.02 (2/2 healthy)
  and D0=22.67 (2/2 degraded). All 5 bounded candidates (travel:4, travel:2, auth:4, seat:4,
  travel:8/combined) FAILED to recover D0=22.67 → "no sufficient recoverable envelope".
- **Root cause = non-scalable shared bottleneck** (NOT telemetry, NOT the allowlist):
  telemetry defect FIXED (paired-window policy; raw data was complete). Scaling travel/auth/seat
  does not recover D0=22.67 → the limiting dependency is shared (DB/discovery), not a scalable
  service. This is a genuine capacity limit, not a query artifact.
- **Geometry:** minimum required CH = 26.833 it/s (for D0=18.12); for the observed D0=22.67 the
  geometry target is 36.28. The cluster's scalable capacity is below this.
- **F4 compatibility:** F5 used 310 VUs (200 exhausted); F4 was 200 VUs → F4 must be revalidated
  at the final VU contract before F6.
- **Decision needed:** (A) propose a fixed-resource baseline / representative business mix that
  allows horizontal recovery (research design amendment, applied to all methods); (B) investigate
  the shared DB/discovery bottleneck for a separately-justified fix; (C) accept NOT CERTIFIED.

## Resolved this session
- Memory telemetry: raw COMPLETE; instant selectors failed; fixed 4 policy exprs to paired [30s]
  (new policy sha ceebc3ac). probe_evidence on invalid 010 now all-true. Root cause = query/lookback.
- Discovery stable under load; order cold start ~7 min; "No instances" = client-side staleness.
- Collectors (Beyla edge + discovery) implemented + validated.
- Efficiency patches a49607d/b4cc940/7053d80/666c23c; diagnostics worktree f5diag (70 tests).
- F5 state-check drift (orders/contacts = load output) → excluded from stability hash.

## Known limitations (not blockers)
- rabbitmq_cpu/database/gateway age_expr lack container_id join (latent).
- mongodb_*/JVM heap absent (documented).