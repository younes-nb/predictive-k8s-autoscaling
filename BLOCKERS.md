# BLOCKERS

## Active
- **Controlled scalable-bottleneck PoC exhausted (9/10): NO <200ms recovery.**
  route-service @300m: base@20.5 3405 ms; route:4 431 ms (best); route:6 2037 ms; route:8 9174 ms
  → NON-MONOTONIC (per-pod overhead dominates beyond 4 replicas). travel:8 730 ms/121 failed;
  auth:300m 310 ms (no degradation). Rollback done (route/auth upstream 500m, no drift).
- **Specific limiting condition (not causally established):** horizontal scaling of the stateless
  services does not reliably recover the degraded rate; route-service scaling is non-monotonic
  (4 pods best). Node (2.5/32 cores) and MySQL (252/1000) have headroom; the limiting component
  is NOT causally identified (failed interventions ≠ causal proof).
- Original F5 (55/25/20) NOT CERTIFIED; nonrecoverable measurements retained as robustness scenario.
- **Decision needed:** (A) accept NOT CERTIFIED as the final negative result (no recoverable
  envelope on this frozen cluster) and document the robustness scenario; (B) a fundamentally
  different controlled design (service with no shared dependency / no per-pod overhead); (C) a
  separately-justified shared-dependency fix requires first identifying the specific saturating
  component with direct evidence (read-only investigation done: node/DB have headroom).

## Resolved this session
- Business-mix patch (73 tests; 381cfab); business-mix screening (Mix A worse, Mix B no recovery).
- F4 revalidation @310 VUs PASS (env match 35b9027a).
- Memory telemetry fixed (paired [30s]; raw complete; sha ceebc3ac).
- Collectors (Beyla edge + discovery) validated; diagnostics worktree f5diag (70 tests).
- Per-component saturation investigation: route pod 100% CFS throttled at 300m; node/DB headroom.
- Original nonrecoverable measurements retained as robustness scenario.

## Known limitations (not blockers)
- rabbitmq_cpu/database/gateway age_expr lack container_id join (latent).
- mongodb_*/JVM heap absent (documented).