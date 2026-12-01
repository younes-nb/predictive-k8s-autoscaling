# BLOCKERS

## Active (genuine prerequisites)
- **Orchestrator deadline truncation FIXED (commit 4659d1c):** `K6_DEADLINE_OFFSET` now `K6_RUN_S+1200` (prep buffer) so the full 4h/2h measurement is never truncated. F7 re-launched cleanly (`f7_hpa_20261201T225457Z`, deadline launch+15600, k6 ends ~launch+14987 → 100%).
- **Aurora-R live-model design gap (decision needed):** `controller.py` refuses `mode=live, policy_source=model` unless `eligible_for_live()` (intervention_validated + usable_interventions>=min + heldout_deployment_validation + probability_calibrated). That requires **eligible controlled interventions** (`eligible()`: settled+isolated+matched_control+confidence_tag in matched/randomized+post_eligible>=20). No such journals exist (F5 NOT CERTIFIED; f4/f5 probes left only broker/auth/discovery logs, no ActionJournal). → Trained Aurora-R model is **SHADOW ONLY**. Native fallback: `policy_source=rule` (`choose_rule`, "bootstrap for the response model") CAN run live. F8 Aurora-R arm will use rule policy unless user supplies/approves controlled interventions; the learned model stays shadow. Not a hard stop (HPA/PBScaler proceed; Aurora-R shadow+rule is within existing design) but the thesis "deep learning" claim is weakened — recorded for decision.
- Resolved: `pbscaler/.venv` built (py3.12, sklearn 1.9.1); `aurora_r/` source present; heldout patch applied (83 tests); run_experiment.sh frozen-slice + experiment.py fixes (through `50eb79e`); `archive_raw.sh` + reporting NaN fix committed.
- Cluster frozen (base restored, 0 not-ready, gateway 200, no procs/HPA). Original F5 NOT CERTIFIED; F5b/F8 reserved.
- F7 HPA 4h RUNNING (`f7_hpa_20261201T223115Z`).

## Resolved this session
- Combined Jul+Aug canonical (89281 min, 81396 observed); in-window pilot PASS (p90 575ms genuine degradation); HPA 40 min1/max8; fail-closed plan checks; dataset-quality 100% coverage.
- Automatic trace selection patch; F5a capacity profile (C0=19.02, D0=20.5, certified CH=None).

## (prior) Controlled scalable-bottleneck PoC exhausted (10/10): NO recovery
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