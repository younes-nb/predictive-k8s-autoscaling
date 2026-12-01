# BLOCKERS

## Active
- **Business-mix screening complete: NO amended mix demonstrates horizontal recovery.**
  Mix A (search 70/15/15) base@20.5 p90 893 ms (worse). Mix B (account 40/35/25) base@20.5
  p90 86 ms healthy, base@32 p90 323 ms degraded, auth:8@32 p90 360 ms (no recovery). 4/6
  screening used; unpromising branches stopped early. Original F5 (55/25/20) remains NOT CERTIFIED.
- **Proposed controlled scalable-bottleneck scenario (needs authorization; no infra change under
  this goal):** a stateless, demonstrably CPU-limited service (fixed per-Pod CPU budget) with a
  shared dependency (MySQL/Nacos) that has demonstrated headroom; identical fixed resources and
  replica bounds (1–8) frozen for HPA/PBScaler/proposed; only horizontal scaling during
  measurement. Autoscalers compared on detecting/relieving the CPU bottleneck via horizontal
  scaling. Justified by actual telemetry (CPU throttling at target load; shared dependency headroom).
- **F4 compatible @310 VUs (PASS).** F6 blocked until a primary scenario is validated.
- **Decision needed:** authorize the controlled scalable-bottleneck scenario (A) or a separately-
  justified shared-dependency fix (B) or accept NOT CERTIFIED (C).

## Resolved this session
- **Business-mix patch applied** (73 tests, 1 skip; committed 381cfab). business_mix bound to F4/F5/frozen.
- **Bounded screening (4/6):** Mix A worse; Mix B no recovery with auth:8. No full restart.
- **F4 revalidation @310 VUs PASS:** lifecycle_verified=True, env match (35b9027a).
- Memory telemetry fixed (paired [30s]; raw complete; sha ceebc3ac).
- Collectors (Beyla edge + discovery) implemented + validated; diagnostics worktree f5diag (70 tests).
- Original nonrecoverable measurements retained as robustness scenario.

## Known limitations (not blockers)
- rabbitmq_cpu/database/gateway age_expr lack container_id join (latent).
- mongodb_*/JVM heap absent (documented).