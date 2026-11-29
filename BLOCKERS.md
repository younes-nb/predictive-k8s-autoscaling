# BLOCKERS

## Active
- **F5 cannot certify a CH (expanded capacity).** Adaptive search established valid
  C0=20.32 (2/2 healthy) and D0=22.5 (2/2 degraded; confirmed with clean state: p90 703 ms,
  goodput 0.942). But all 5 bounded candidates (travel:4, travel+order:4, travel:2, order:4,
  order:8) failed to recover D0=22.5 → "no sufficient recoverable envelope".
- **Root cause = non-allowlisted downstream bottleneck + endpoint-only ranking.** Travel
  endpoint p90 1564 ms but order 65 ms → the slow dependency is downstream (ts-seat-service /
  user / discovery), not travel/order capacity. `candidate_discovery` ranks by endpoint p90
  (no Beyla edge evidence), so it cannot surface seat. Seat is not in `scalable_max_replicas`.
- **Recurring Nacos discovery defect.** ts-order-service (ephemeral, CPU limit 500m) drops its
  Nacos registration under load → seat gets "No instances available for ts-order-service" → 500
  → travel 500. Restarting order re-registers it (trips/left 200) but it recurs under load.
- **Decision needed:** (A) add ts-seat-service to the allowlist (justified: stateless/horizontally
  scalable) + edge-based ranking, then re-run expanded search; (B) accept F5 as NOT CERTIFIED and
  report the bottleneck; (C) fix the Nacos discovery defect (heartbeat/CPU) first.

## Resolved this session
- F5 state-check drift: orders/contacts are load output → excluded from stability hash (audit counts kept).
- F5 scale-out 504/500: cold-start preflight retry + Nacos re-register.
- Site controller inventory false-positive; throttling age; readiness probe; ts-consign dup.
- Adaptive patch (a49607d) + state fix (b4cc940) applied, 63/63 tests.

## Known limitations (not blockers)
- rabbitmq_cpu/database/gateway age_expr lack container_id join (latent).
- mongodb_*/JVM heap absent (documented).
- Mimir tunnel down at report time (no edge query).