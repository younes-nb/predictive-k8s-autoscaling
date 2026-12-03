# TASKS

Goal: finish F5 efficiently (targeted verification, not full restart), then F6/F7. F8 reserved.
Primary objective: match offered load to frozen infra capacity to compare autoscalers (not max throughput).

Live: F4 revalidation @310 VUs (PID 3381574) — remaining prerequisite. F5 NOT CERTIFIED.

## F5 status: NOT CERTIFIED (envelope exhausted)
- Telemetry defect FIXED: memory audit showed raw COMPLETE; instant selectors failed; 4 policy
  exprs → paired [30s] (sha ceebc3ac). probe_evidence on invalid 010 now all-true.
- Geometry min CH: 26.833 (D0=18.12) / 33.583 (D0=22.67). 29.0 was gain-ladder over-selection.
- Targeted 310-VU runs: C0=19.02 (2/2 healthy), D0=22.67 (2/2 degraded). Candidates travel:4,
  travel:2, auth:4, seat:4, travel:8/combined all fail D0. auth:8 (strongest) 2/2 degraded
  (p90 343/389 ms). => no recoverable envelope. Non-scalable shared bottleneck (DB/discovery).
- Evidence: /users/younes02/audit_results/f5_adaptive/{nominal_run,targeted_run,auth8_2267_m1,m2}.
- Diagnostics worktree: /users/younes02/predictive-k8s-autoscaling-f5diag (70 tests).

## Done
- a55fe52 acceptance; P0 cAdvisor single owner; P2 edge; P3 k6; F4 PASS (200 VUs).
- Efficiency patches a49607d/b4cc940; nominal 7053d80; collectors 666c23c; diagnostics patch (worktree).
- F5 state-check fix (orders/contacts = load output); cold-start preflight retry.

## Pending (blocked on F5 envelope / decision)
- [ ] F4 revalidation @310 VUs (running) — confirm auth contract at final VU budget.
- [ ] DECISION: (A) fixed-resource baseline / representative business mix allowing recovery;
      (B) separately-justified shared DB/discovery fix; (C) accept NOT CERTIFIED.
- [ ] F6 — select-calibrated + freeze_experiments (only after a sufficient envelope is verified).
- [ ] F7 — official 4 h HPA dataset (only after F1–F6 pass).
- [ ] F8 — held-out comparison (reserved).
- [ ] Final PASS/FAIL/NOT RUN table + rollback.

## F7 HPA template audit (offline, done)
- `pbscaler/deploy/templates/hpas.yaml` targets 42 services; 2 non-existent (`ts-food-map-service`,
  `ts-ticketinfo-service`) → remove/remap. Min 1 / max 8 for eligible services.

## Active pipeline (2026-12-01, per ~/autoscaler_comparison_agent_prompt.md)
- [x] Orchestrator↔experiment.py compatibility fixed (commits through `50eb79e`): --config/--out,
      K6_OUT_DIR default, set +u, PATH export, python3 -u, 1200s k6-process start poll.
- [x] Held-out patch applied; regression 83 tests OK (1 skip).
- [x] `benchmark/archive_raw.sh` — restorable Mimir+Loki filesystem snapshot + SHA256 manifest (a944b24).
- [ ] F7 HPA 4h RUNNING (`f7_hpa_20261201T223115Z`, frozen train_slice_0900_1300, ref 41.75, 310 VUs, HPA 1-8).
- [ ] Validate F7 (coverage ~100%, k6 exit 0) → raw archive (archive_raw.sh) → verify.
- [ ] PBScaler RF dataset/model from F7; proposed autoscaler models from raw telemetry.
- [ ] select_heldout.py 120-min held-out freeze (gap 60, exclude all dev intervals).
- [ ] Offline + live-telemetry + shadow + active smoke tests (HPA/PBScaler/proposed autoscaler).
- [ ] F8: one 120-min comparison per method (identical conditions); raw archive after each.
- [ ] Reporting pipeline (extend build_run_report.py): perf/SLO/resources/scaling/effectiveness/overhead.
- [ ] Final combined report + artifact inventory + commits.
- LIMITATION: /share read-only; raw snapshots live on mon1 /dev/sdb (ephemeral across reservation).