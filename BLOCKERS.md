# BLOCKERS

## Active
- **F5 calibration `calib_final16` (PID 2388338) running** — gen 2, probe 034/039 (expanded0
  `{ts-travel-service:2}`). ~13.6 min/probe, valid. F6/F7/F8/F9 blocked until it exits and the
  efficiency+infra-binding patch is applied + validated.
- **F6/F7 suspended** until final acceptance (no auto-progression).

## Resolved this session
- F5 state-check drift: orders/contacts are load output, not fixture → excluded (16-table fixture hash).
- F5 scale-out 504 at expanded0: transient; idle repro 200; not reproducible on calib_final15/16.
- Site controller inventory false-positive (k8s-autoscal pattern) → removed.
- application_throttling age (dead-container cfs) → container_id join.
- Readiness probe made load-tolerant (30 s, failures 5) via tt_probe_overrides.
- ts-consign duplicate cleared (rows=1).

## Known limitations (not blockers)
- rabbitmq_cpu/database/gateway age_expr lack container_id join (latent; fix after F5).
- mongodb_*/JVM heap absent (documented).
- Historical profiles without contemporaneous environment identity cannot be retroactively
  certified; preserve as diagnostic, repeat only required compatible confirmations.