# BLOCKERS

## Active (genuine prerequisites)
- **Online SLO source gap (Option A):** canonical SLO = client-side app HTTP P90 (k6 `app_http_duration_ms`), but k6 metrics are NOT remote-written to Mimir (http_req_duration/iterations/app_http_duration all 0 series). Only istio gateway p90 (~25 ms, unviolable) is in Mimir. Offline labels use k6 samples; online inference (proposed autoscaler) has no equivalent real-time client-latency source. Options: enable k6 remote-write (K6_PROMETHEUS_RW_SERVER_URL) so app_http_duration_ms lands in Mimir, or use Beyla per-service RED as the online proxy. Recorded for resolution before proposed autoscaler active F8.
- **BLOCKER (telemetry completeness): F4 lifecycle PASSES but `freeze` is blocked by a minor loadgen node_memory scrape gap.** F4 auth lifecycle verified (delivery_verified=True, 633 renewals + 576 new_logins, 0 issues, sha `a2161849`, 592 VUs), and the HPA pilot is certified (27.9% violating, within 10–30% target). But `probe_evidence.py` fails `generator_memory`/`cluster_memory`/`storage` with "incomplete or duplicate samples": loadgen `node_memory_MemAvailable_bytes{instance="loadgen"}` returns **190/192** samples at 15s over the 48-min F4 interval (2 missing). The strict `len(vals)!=count` check is fail-closed on any gap. `probe_evidence.py` is in the measurement-identity file set → editing it changes `environment_sha256` (forces full recalibration). DECISION NEEDED: (A) fix the loadgen node_memory scrape (infrastructure), (B) relax the headroom count tolerance for a <2% gap (measurement change → recalibrate), or (C) accept the F4 lifecycle as the gate and proceed with a documented headroom limitation.
- **Reservation-adaptive campaign (2026-12-02):** live cluster = emulab 32-core/64GB; current environment_sha256=`a2161849fe52955e23303e3672ca84be2b57f66de6869f78d4fababd6b302344` (was 70a15149 before the 10–30% policy edits to capacity_match.py). Old calibration (30k–480k/min) INVALID. Patch applied (93 tests). F7z preserved (modern runner, stale 41.75 ref → 30 ips peak → 0 violations; NOT sufficient training data). C0=18.2, D0=20, ceiling=30 ips; generator 320 ips/592 VUs; HPA pilot certified at ref 33.43 (peak 24 ips, 27.9% violating).
- **Missing implementations (blocking calibration):** no `configs/calibration.example.json`; no `generator_capacity_evidence.json` (generator qualification tool); no pilot adapter; no ceiling-extension adapter; no `controllers.json`. calibrate.py + capacity_match.py are ready but need these site adapters.
- **F7z post-run (resolved/preserved):** tar rc=2 = root-owned `/opt/loadgen/failure_logs` → FIXED (FAILURE_LOG_DIR mkdir+fallback, 4f66da6). cold reset = transient ts-consign-price crash (InitData JPA getSingleResult) + slow 353s start; recovered on pod restart; cluster now all 1/1, drift 0, gateway 200, 0 HPA.
- **proposed autoscaler live-model design gap (decision needed):** `controller.py` refuses `mode=live, policy_source=model` unless `eligible_for_live()` (intervention_validated + usable_interventions>=min + heldout_deployment_validation + probability_calibrated). That requires **eligible controlled interventions** (`eligible()`: settled+isolated+matched_control+confidence_tag in matched/randomized+post_eligible>=20). No such journals exist (F5 NOT CERTIFIED; f4/f5 probes left only broker/auth/discovery logs, no ActionJournal). → Trained proposed autoscaler model is **SHADOW ONLY**. Native fallback: `policy_source=rule` (`choose_rule`, "bootstrap for the response model") CAN run live. F8 proposed autoscaler arm will use rule policy unless user supplies/approves controlled interventions; the learned model stays shadow. Not a hard stop (HPA/PBScaler proceed; proposed autoscaler shadow+rule is within existing design) but the thesis "deep learning" claim is weakened — recorded for decision.
- Resolved: `pbscaler/.venv` built (py3.12, sklearn 1.9.1); `proposed_autoscaler/` source present; heldout patch applied (83 tests); run_experiment.sh frozen-slice + experiment.py fixes (through `50eb79e`); `archive_raw.sh` + reporting NaN fix committed.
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