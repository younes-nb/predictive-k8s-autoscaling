# BLOCKERS

## Active
- **F5 NOT CERTIFIED (targeted verification, 310 VUs) — envelope fully exhausted.** Valid anchors
  C0=19.02 (2/2 healthy) and D0=22.67 (2/2 degraded). Candidates travel:4, travel:2, auth:4,
  seat:4, travel:8/combined all failed D0. **auth:8 (strongest) also FAILS D0: 2/2 degraded
  (p90 343 ms, 389 ms; goodput 0.991/0.972)** → no sufficient recoverable envelope.
- **Root cause = non-scalable shared bottleneck** (NOT telemetry, NOT the allowlist):
  telemetry defect FIXED (paired-window policy; raw data complete). Even max auth (8) cannot
  recover D0=22.67 → limiting dependency is shared (DB/discovery), a genuine capacity limit.
- **Geometry:** min required CH = 26.833 (D0=18.12) / 33.583 (D0=22.67). Cluster scalable
  capacity is below this.
- **F4 compatibility:** F5 used 310 VUs (200 exhausted); F4 was 200 VUs → F4 must be revalidated
  at 310 VUs before F6 (F6 blocked: no envelope).
- **Decision needed:** (A) fixed-resource baseline / representative business mix allowing
  horizontal recovery (research-design amendment, all methods); (B) separately-justified shared
  DB/discovery fix; (C) accept NOT CERTIFIED.

## Resolved this session
- **F4 revalidation @310 VUs PASS:** lifecycle_verified=True, issues=[], delivery+schedule verified,
  env before/after MATCH (35b9027a). F4 compatible with the 310-VU contract (F6 prerequisite).
- Memory telemetry: raw COMPLETE; instant selectors failed; fixed 4 policy exprs to paired [30s]
  (sha ceebc3ac). probe_evidence on invalid 010 now all-true. Root cause = query/lookback.
- auth:8 tested at D0=22.67 (reviewer gap closed): 2/2 degraded.
- Discovery stable under load; order cold start ~7 min; "No instances" = client-side staleness.
- Collectors (Beyla edge + discovery) implemented + validated.
- Efficiency patches a49607d/b4cc940/7053d80/666c23c; diagnostics worktree f5diag (70 tests).
- F5 state-check drift (orders/contacts = load output) → excluded from stability hash.

## Known limitations (not blockers)
- rabbitmq_cpu/database/gateway age_expr lack container_id join (latent).
- mongodb_*/JVM heap absent (documented).