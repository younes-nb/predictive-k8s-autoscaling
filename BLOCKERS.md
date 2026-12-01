# BLOCKERS

## Active
- **Controlled scalable-bottleneck PoC complete: NO recovery (6/10 probes, stopped).**
  travel:8@20.5 730 ms/121 failed (no recovery); route:8@20.5 9174 ms (300m) / 13739 ms (500m)
  → WORSE; auth:300m@20.5 310 ms (no degradation). Rollback done (route/auth upstream 500m, no drift).
- **Specific limiting condition (not causally established):** horizontal scaling of the stateless
  services (travel, route) does NOT recover the degraded rate — it makes it worse; auth scaling
  does not degrade. MySQL connections 252/1000 (not the limit). The limiting component is NOT
  causally identified (per instruction, failed interventions ≠ causal proof).
- Original F5 (55/25/20) NOT CERTIFIED; nonrecoverable measurements retained as robustness scenario.
- **Decision needed:** (A) a separately-justified shared-dependency fix with direct evidence
  (per-component saturation trace), then re-run; (B) accept NOT CERTIFIED as the final negative
  result (no recoverable envelope on this frozen cluster) and document the robustness scenario;
  (C) a fundamentally different controlled design (service with no shared dependency).

## Resolved this session
- Business-mix patch (73 tests; 381cfab); business-mix screening (Mix A worse, Mix B no recovery).
- F4 revalidation @310 VUs PASS (env match 35b9027a).
- Memory telemetry fixed (paired [30s]; raw complete; sha ceebc3ac).
- Collectors (Beyla edge + discovery) validated; diagnostics worktree f5diag (70 tests).
- Original nonrecoverable measurements retained as robustness scenario.

## Known limitations (not blockers)
- rabbitmq_cpu/database/gateway age_expr lack container_id join (latent).
- mongodb_*/JVM heap absent (documented).