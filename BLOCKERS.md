# BLOCKERS

## Active
- **F5 capacity search STOPPED (bounded investigation exhausted).** Under the final 310-VU
  contract: C0=19.02 (2/2 healthy); lowest reproducibly degraded D0=20.5 (base p90 311/348 ms,
  2/2). Recovery tests at D0=20.5: auth:4 273/290 ms (2/2 deg), auth:8 264/287 ms (2/2 deg) →
  NO horizontal recovery. The tested interventions (travel:4/2, auth:4/8, seat:4, combined) did
  NOT recover D0; the limiting dependency is NOT causally established (per instruction).
- **Proposed amendment (needs authorization):** representative business-workload amendment —
  primary comparison workload = realistic, reproducible business mix with offered-load peaks
  bounded to the verified recoverable envelope (C0≈19 ips + safety margin, peak ≤ ~19–20 ips),
  identical across HPA/PBScaler/proposed; min 1 / max 8 replicas; 200 ms HTTP SLO; independent
  auth; no CPU/DB/discovery changes. Nonrecoverable regime (D0=20.5, no recovery) retained as a
  separate robustness scenario (unnecessary-scaling / scaling-effectiveness detection).
- **F4 compatible @310 VUs (PASS).** F6 blocked until the primary workload is finalized/validated.
- **Decision needed:** authorize the representative-workload amendment (A) or a separately-
  justified shared-dependency fix (B) or accept NOT CERTIFIED (C).

## Resolved this session
- **Bounded recoverable-region investigation:** 20.5 lowest reproducibly degraded; auth:4/auth:8
  fail to recover it (2/2 each). No full restart; prior valid measurements preserved.
- **F4 revalidation @310 VUs PASS:** lifecycle_verified=True, issues=[], delivery+schedule verified,
  env before/after MATCH (35b9027a).
- Memory telemetry: raw COMPLETE; instant selectors failed; fixed 4 policy exprs to paired [30s]
  (sha ceebc3ac). probe_evidence on invalid 010 now all-true. Root cause = query/lookback.
- Discovery stable under load; order cold start ~7 min; "No instances" = client-side staleness.
- Collectors (Beyla edge + discovery) implemented + validated.
- Efficiency patches a49607d/b4cc940/7053d80/666c23c; diagnostics worktree f5diag (70 tests).
- F5 state-check drift (orders/contacts = load output) → excluded from stability hash.

## Known limitations (not blockers)
- rabbitmq_cpu/database/gateway age_expr lack container_id join (latent).
- mongodb_*/JVM heap absent (documented).