# TASKS

Goal: finish F5 efficiently without sacrificing validity, then apply the combined
efficiency+infrastructure-binding patch, then F6/F7/F8/F9. Suspend F6/F7 auto-progression
until final acceptance.

Live calibration: `calib_final16` (PID 2388338), config `/tmp/opencode/calibration_final.json`.
Do NOT edit source/adapters/config or apply scaling while it is active.

## F5 efficiency audit (2026-11-29, read-only)
- [x] Process tree: `calibrate.py` 2388338 → `experiment.py` (per-probe). Not stuck.
- [x] Generation 2 (VU restart 200→500 in gen1); max_vu_restarts=3 (budget OK).
- [x] Current probe 034_g2_expanded0_intervention `{ts-travel-service:2}` @24 ips/180 s.
- [x] Candidate budget: 3 expanded candidates → 6 probes
      (expanded0 {travel:2}=034/035, expanded1 {order:2}=036/037,
       expanded2 {travel:2,travel2:2}=038/039); each recovered candidate then runs a
       full capacity_search (bisection 24→40).
- [x] Stage duration ~13.6 min/probe (dir mtimes 06:39→06:52→07:06→07:19).
- [x] Validity: 033 k6_exit 0, 4319 iters, 0 failed/timeout, state hash stable, no errors.
- [x] reset.sh is replica-only (`application_state_restored:false`) → retention justified.
- [x] Infra changes predate run (predictive HEAD cbacaf1; site collector d589e0e).
- [x] DECISION: valid + progressing + final phase → let finish provisionally; do NOT kill.

## Done (prior)
- [x] a55fe52 acceptance patch integrated; static_validate PASS, 27 unittests, pinned quickstart PASS (dd0801a).
- [x] P0 cAdvisor single owner; P2 edge exemptions; P3 k6 scenario; check_live_metrics 67 PASS.
- [x] F4 PASS (final contract). Site inventory, throttling age, readiness probe, ts-consign dup, state_check fixes (cbacaf1).

## Pending (after F5 exits)
- [ ] Apply `~/load_testing_f5_efficiency.patch` (combined infra-binding + efficiency). Do NOT apply the earlier binding patch separately.
- [ ] Run: `cd load_testing && PYTHONPATH=. python3 -m unittest discover -s tests -v`; `python3 -m compileall -q .`; `bash -n adapters/reset.sh`; `bash -n adapters/controller_check.sh`. (offline ref: 48 tests)
- [ ] Improve `adapters/site_environment_check.py` to emit the 9 REQUIRED identity components (node allocatable+CPU model, live image IDs deduped, resources/readiness/placement, gateway/VIP/topology, DB/discovery, monitoring+policy hash, loadgen/tools); fail-closed on missing evidence; no secrets/ephemeral IDs.
- [ ] Wire `experiment.environment_check_command` in the calibration config to the collector; freeze code/config; record env hash.
- [ ] Enable `retain_candidate_replicas_between_probes` + `reset_hook_replica_only` ONLY if re-running calibration (justified: reset replica-only). Reduce candidate budget prospectively if re-running.
- [ ] F6 — trace_design select-calibrated + freeze_experiments (reference_ips != C0), short dynamic pilot + dataset-quality test.
- [ ] F7 — HPA template audit + official 4 h training dataset (only after F1–F6 pass).
- [ ] F8 — 2 h held-out comparison (hpa/pbscaler/aurora_r).
- [ ] F9 — analysis + AURORA weaknesses.
- [ ] Final PASS/FAIL/NOT RUN table + rollback.

## F7 HPA template audit (offline, done)
- `pbscaler/deploy/templates/hpas.yaml` targets 42 services (min 3 / max 10 / CPU 80%); 2 targets
  do not exist in v1.0.0: `ts-food-map-service`, `ts-ticketinfo-service` → remove/remap before applying.