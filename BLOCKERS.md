# BLOCKERS

## Active
- **Controlled scalable-bottleneck PoC exhausted (10/10): NO recovery on this frozen cluster.**
  route@300m: base 3405 ms, route:4 431 ms (best), route:6 2037, route:8 9174; station:4 15003 ms;
  travel:8 730 ms/121 failed; auth:300m 310 ms (no degradation). All scaling interventions worse
  or ineffective. Rollback done (route/station/auth upstream 500m, no drift, 0 not-ready).
- **Specific limiting condition (not causally established):** horizontal scaling of the stateless
  services does not recover the degraded rate (per-pod overhead / shared dependency); node (2.5/32
  cores) and MySQL (252/1000) have headroom, so the limiting component is NOT causally identified.
- Original F5 (55/25/20) NOT CERTIFIED; nonrecoverable measurements retained as robustness scenario.
- **Final recommendation:** accept NOT CERTIFIED as the negative result — no recoverable envelope
  via horizontal scaling on this frozen cluster. The robustness scenario (unnecessary-scaling /
  scaling-effectiveness detection) is the valid research artifact. A different design would require
  a service with no shared dependency and no per-pod overhead (not available in TrainTicket).

## Resolved this session
- Business-mix patch (73 tests; 381cfab); business-mix screening (Mix A worse, Mix B no recovery).
- F4 revalidation @310 VUs PASS (env match 35b9027a).
- Memory telemetry fixed (paired [30s]; raw complete; sha ceebc3ac).
- Collectors (Beyla edge + discovery) validated; diagnostics worktree f5diag (70 tests).
- Per-component saturation: route pod 100% CFS throttled at 300m; node/DB headroom.
- Original nonrecoverable measurements retained as robustness scenario.

## Known limitations (not blockers)
- rabbitmq_cpu/database/gateway age_expr lack container_id join (latent).
- mongodb_*/JVM heap absent (documented).