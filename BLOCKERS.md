# BLOCKERS

## Active
- **Controlled scalable-bottleneck PoC: interventions INEFFECTIVE (stopped early, 3/10 probes).**
  ts-route-service @ fixed 300m CPU: base@20.5 p90 3405 ms (CPU-limited degradation), route:8@20.5
  p90 9174 ms / goodput 0.729 / drops 1.95% → scaling makes it WORSE (more pods → shared MySQL/Nacos
  connection load saturates). ts-travel:8 @20.5 (Mix A) p90 730 ms, 121 failed → no recovery.
  Rollback done: route-service restored to upstream 500m/1 replica (no drift).
- **Specific limiting condition:** the shared MySQL/Nacos dependency saturates when the stateless
  service is scaled horizontally (per-Pod connections), so horizontal scaling does not recover;
  the only observed recovery (auth:4 @18.12) is below C0 under the old 200-VU contract.
- Original F5 (55/25/20) remains NOT CERTIFIED; nonrecoverable measurements retained as robustness.
- **Decision needed:** (A) a separately-justified shared-dependency fix (e.g., connection-pool/
  Nacos capacity) with evidence, then re-run the controlled scenario; (B) accept NOT CERTIFIED and
  finalize the research as a negative result with the robustness scenario; (C) a different
  controlled design (e.g., a service with no shared-DB dependency).

## Resolved this session
- Business-mix patch applied (73 tests, 1 skip; 381cfab); business_mix bound to F4/F5/frozen.
- Business-mix screening (4/6): Mix A worse; Mix B auth:8 no recovery.
- F4 revalidation @310 VUs PASS (lifecycle_verified, env match 35b9027a).
- Memory telemetry fixed (paired [30s]; raw complete; sha ceebc3ac).
- Collectors (Beyla edge + discovery) implemented + validated; diagnostics worktree f5diag (70 tests).
- Original nonrecoverable measurements retained as robustness scenario.

## Known limitations (not blockers)
- rabbitmq_cpu/database/gateway age_expr lack container_id join (latent).
- mongodb_*/JVM heap absent (documented).