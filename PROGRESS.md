## 2026-11-28 — F5 infrastructure-binding audit (read-only)
- F5 PID 1455311 (calib_final4) running gen 2; config sha 10c8a96a; code hashes recorded.
- F4/F5 auth EQUAL (renew 2700, login_rate 0.2, recovery [60,180], vus 200/session 500/new_login 100, seed f0ff92a7).
- Telemetry policy: Mimir, step 15, canonical cAdvisor; throttling age fixed. Latent: rabbitmq/database/gateway age_expr need container_id join (fix after F5).
- DECISION: continue F5; apply infrastructure_binding patch after it exits.

# PROGRESS

## 2026-12-03 — Rename Aurora-R -> proposed autoscaler; remove aurora/; venv ready
- Removed `aurora/` (separate duplicate codebase, 41 files). Renamed `aurora_r/` -> `proposed_autoscaler/` EVERYWHERE (package, paths `/var/lib/proposed-autoscaler`, hooks `benchmark/hooks/proposed_autoscaler/`, CLI `proposed-autoscaler`, docs). Commit 52129e2.
- `proposed_autoscaler/.venv` ready: torch 2.15.0, numpy, requests, kubernetes, pytest, prometheus_client. **35 tests pass** (`pytest proposed_autoscaler/tests`).
- Next: build GraphSnapshots from F7 Mimir telemetry (canonical client SLO) -> Stage-1 training -> smoke/shadow (HPA/PBScaler/proposed) -> F8 (one 2h/method) -> reports.

## 2026-12-03 — Freeze v5 (e2724d24) + F7z valid
- Recalibrated (probe_evidence opt-in tolerance changed identity): gencap v5 → calibrate v5 (C0=18.7, D0=20.75, ceiling=31.13) → pilot v5 ref32 (26% violating, accepted, all evidence booleans from actual kubectl/probe checks) → F4 v5 verified → **freeze v5** (travel_date 2026-12-04): training_hpa.json + comparison_{hpa,pbscaler,proposed-autoscaler}.json.
- **F7z (official F7, frozen config ref32) VALID**: 100% coverage, 10.6% k6 violations, k6 exit 0. Dataset at /proj/.../f7z_dataset (Mimir features + k6 labels).
- pilot_adapter.py evidence fix (actual kubectl/controller/probe, no hard-coded) + probe_evidence opt-in tolerance (93 tests).
- Next: proposed autoscaler GraphSnapshots (metrics.py + canonical SLO) → Stage-1 training → smoke/shadow → F8 (one 2h/method) → reports.

## 2026-12-03 — Option A SLO reconstruction + PBScaler RF trained
- **Option A authorized**: client-observed application HTTP P90 (k6 app_http_duration_ms), 5s windows, 200ms, 0=violation/1=satisfaction/-1=unknown. `benchmark/reconstruct_slo.py` rebuilds train_data.csv labels from raw k6 samples (Mimir per-service features preserved).
- **F7 reconstructed**: 2880 labeled, **305 violations (10.6%)**, 2575 healthy, both classes, 0 nodata. F7 raw archive 55G on mon1 (CHECKSUMS_OK, 8358 files). F7 preserved at audit_results/reservation_adaptive/f7_run + /proj/.../f7.
- **PBScaler RF trained** (pbscaler/.venv): 138 features (46 svc × 3), 2304 train/565 test (viol 141/163), acc 0.651, recall 0.178, auc 0.511. Model+cards at /proj/.../models/pbscaler. LIMITATION: replica diversity all=1 (HPA didn't scale at this load) — documented, no fake labels.
- Frozen configs (ref 32, f6e5348d) at /tmp/opencode/frozen + audit_results/reservation_adaptive/frozen.
- Next: proposed autoscaler Stage-1 shadow model (no eligible interventions → shadow), smoke tests, F8 (one 2h/method), reports.

## 2026-12-02 — Generator capacity measured; calibrate.py running
- Generator capacity (600-account seed, emulab): **verified_max_ips=320** (400 ips sustained 0 drops, 0.8 safety bound), **verified_max_vus=592**, environment_sha256=`70a15149...`. Evidence: /tmp/opencode/gencap_full/generator_capacity_evidence.json. App is slow under load (business iteration p95 25s at 200 ips) but generator delivers 0 drops up to 400 ips.
- Template auth prep sped up (prepare_rate 10, setup-only; steady-state renewal/login unchanged). Identity stable (generator_capacity.py/configs not in identity file set).
- **calibrate.py RUNNING** (background, configs/calibration.example.json → /tmp/opencode/calib_run): characterization_only, start 1→ceiling 320 ips, 45 stateless svcs max 8, discovery evidence. ~2h. Produces calibration_profile.json (C0/D0).
- Next: autotune (pilot+ceiling adapters) → freeze + controllers.json → F4 → F7.

## 2026-12-02 — Reservation-adaptive adapters implemented; gencap running
- Implemented live adapters (committed fdbd5ab): `adapters/generator_capacity.py` (real constant-rate probes → generator_capacity_evidence.json), `adapters/pilot_adapter.py` (HPA-on training-only pilot → {run,evidence}), `adapters/ceiling_adapter.py` (2 fixed-replica ceiling probes → extended profile), `adapters/site_controller_inventory.sh`.
- Configs: `configs/experiment_template.json`, `configs/calibration.example.json` (characterization_only:true, NO ceiling_ips, wired reset/state/controller/probe-evidence/discovery, 45 stateless svcs max 8).
- Generator capacity full measurement RUNNING (600-account seed, start 50→max 400 ips, ~600s auth prep/probe; detached PID 4191367, out /tmp/opencode/gencap_full). App is slow (business iteration 2–7s) so generator is VU-bound.
- Next: gencap evidence → calibrate.py → capacity_match autotune (pilot+ceiling) → freeze → F7.

## 2026-12-02 — Reservation-adaptive objective started; F7z triaged; identity captured
- Applied `load_testing_reservation_adaptive.patch` (93 tests OK); framework: capacity_match.py (select/autotune/freeze/audit-training), calibrate.py characterization_only, site_environment_check identity.
- F7z preserved → `/users/younes02/audit_results/f7z_preserved/` (19M). Audit: used MODERN experiment.py runner, but stale low rate — trace scaled to reference 41.75 → mean 10.3 / peak 30 ips (=max_requests 1800/min). New cluster 0 violations. Unit mismatch: old calibration probes 30k–480k/min (500–8000/s) vs F7z 30/s.
- tar rc=2 root cause: `FAILURE_LOG_DIR=$LOADGEN_HOME/failure_logs` (legacy /opt/loadgen, root-owned). FIXED: mkdir -p + fallback to /tmp (commit 4f66da6).
- cold reset fail: `ts-consign-price-service` CrashLoopBackOff (InitData JPA getSingleResult throws at startup; 18 restarts) + slow Spring Boot start (~353s) > wait_ready timeout. DB pods (ts-mysql, nacosdb-mysql, nacos) all Running. Pod deleted to restart; base drift 0.
- **Reservation identity captured**: emulab cluster (node0/1...emulab.net), 32 cores / 64 GB per node, 8 nodes. environment_sha256=`70a15149232372c5cbfbbf8ee8ee71921d226cd6df26d322227dd1c1e48ac267`. Saved `audit_results/reservation_adaptive/environment_before.json`. NOTE: this is NOT the clemson 40-core cluster from old AGENTS.md — all old calibration invalid.
- Next: recover ts-consign-price/prove reset → generator capacity → calibrate.py → implement pilot+ceiling adapters → autotune → freeze → F7.

## 2026-12-01 — Held-out selector dry-run PASS (offline); all offline tooling verified
- `select_heldout.py` dry-run (provisional ledger, real freeze after F7): valid 120-min window start_min 17880 (1995-07-13 14:00-16:00Z), includes never-executed 14:05-15:05 window. Diagnostics: peak 24.95 ips, mean 17.15, 38 near-boundary (longest 12), **27 D0-minutes**, 9-min healthy valley, 0 above ceiling → all constraints satisfied. Frozen manifest has constraints/selection/ref 41.7496/ceiling 30.
- Offline tooling now all verified: regression 83 OK; archive_raw.sh written; build_run_report NaN-safe + runs; PBScaler RF trainer runs in venv; proposed autoscaler mapped (live-model design gap in BLOCKERS); held-out selector works.
- F7 HPA 4h still running (`f7_hpa_20261201T223115Z`).

## 2026-12-01 — Reporting + PBScaler RF pipeline verified offline (F7 still running)
- `build_run_report.py`: NaN-safe iteration count (commit c9f463d); report now runs on incomplete datasets. Sections: §0 aggregated+deltas+verdicts, §1 load, §2 SLO, §3 reliability, §4 resources, §5 autoscaler, §6 efficiency/stability, §7 data quality, §A per-run.
- PBScaler RF path confirmed: F7 `dataset_*/train_data.csv` (schema timestamp,front_p90,front_avg,front_source,slo_reward,total_qps,<svc>&qps,<svc>&count) is the predictor input; `simulation/RandomForestClassify.py` does chronological split+embargo+strict labels/features+svc-order bake+envelope+model card. Smoke on fixture: 2880 rows, 2625 no-data rejected, 255 usable, correctly failed min-test-violations (fixture had 0 violations) → pipeline works; real F7 trains.
- F7 HPA 4h still running (`f7_hpa_20261201T223115Z`).

## 2026-12-01 — F7 orchestrator/experiment.py compatibility fixed; F7 running
- The new `experiment.py`-based harness exposed a chain of orchestrator incompatibilities, fixed & committed (through `50eb79e`):
  - `experiment.py --config --out` invocation; K6_OUT_DIR default; `set +u` in launch subshell; hardcoded `--out` path.
  - k6 start check now polls the **k6 process** (not console log size) for up to **1200 s** (`K6_START_POLL`), because `experiment.py` does ~600 s sequential auth prep (500 session + 100 new logins @1/s) + 60 s warmup before the measurement k6 starts.
  - launch subshell now `export PATH="$HOME/.local/bin:$PATH"` (env check needs kubectl) and uses `python3 -u` (unbuffered, so errors aren't lost).
- **F7 HPA 4 h launched cleanly** (run `f7_hpa_20261201T223115Z`, PID 3911414): k6 started, traffic detected +512 s, 310 VUs, ~8 it/s, status in progress. Frozen slice `train_slice_0900_1300.csv`, ref 41.75, max-requests 1800, HPA min1/max8.
- F5 remains NOT CERTIFIED (unchanged). Next (after F7 validates ~100% coverage, k6 exit 0): PBScaler RF dataset/model, proposed autoscaler models, 120-min held-out freeze, smoke tests, F8 runs, archives, reporting.

## 2026-12-01 — Combined Jul+Aug canonical; all F7 pre-checks pass
1. Combined canonical (trace_design build --raw Jul95+Aug95): 89281 min (Jul 1-Aug 31), observed 81396, missing 7884 (Hurricane Erin), sha 74a79c3f, sources [14995aed Aug, 199109ed Jul]. Persistent: audit_results/f5_adaptive/canonical_combined.csv.
3. Selection (combined, stride=1, ceiling 30): TRAIN 07-13 09:00-13:00 (peak 30, mean 10.3, 157-min valley, 32 min>=D0), EVAL 14:05-15:05 (reserved), ref 41.75.
4. Reconcile: ceiling 30; 34.7 was the manual pilot (12:40-13:20) past 13:00 (diagnostic); in-window max 30.
5. Fail-closed added (plan peak<=ceiling, reaches degraded); rejected the 34.7 plan; in-window max 30.
6. In-window pilot (12:30-13:00, max 30, 21 min>=D0): p90 575 ms (genuine degradation), goodput 0.966, complete, env MATCH.
7. 310 VUs/500/100. 8. Headroom OK. 9. HPA 40 min1/max8. All pre-checks PASS.
- F7 (4h HPA dev dataset) ready. Original F5 NOT CERTIFIED; F5b/F8 reserved.

## 2026-12-01 — HPA fixed; launching F7 dev dataset
- HPA template: 40 HPAs, all minReplicas=1 / maxReplicas=8 (was 10/3); removed non-existent ts-food-map-service, ts-ticketinfo-service. YAML valid.
- All pre-F7 checks pass: NASA coverage (39693/39531/162), safety (node 2.5/32, MySQL 252/1000), stress pilot (p90 1354ms genuine degradation at 30-ips peak), rebuild no zero-fill, HPA 1-8, base restored.
- Launching F7 dev dataset (4h HPA, trace start_min 17580, ref 41.75). Original F5 NOT CERTIFIED; F5b/F8 reserved.

## 2026-12-01 — Pre-F7 final verification
1. NASA coverage: canonical 39693 min, observed 39531, missing 162, 1995-07-01T04:00→07-28T17:32, sha bdd8a0a6.
2. Safety for 30-ips ceiling (NOT CH): node 2.5/32 cores, MySQL 252/1000, 500-VU generator <36 cap.
3. F6 stress plan: 40 min, 1.2-34.7 ips (mean 25.1), 35 min>=C0, 32 min>=D0.
4. Stress pilot (12:40-13:20, peak 30.9): p90 1354 ms (genuine degradation), goodput 0.867, complete, env MATCH.
5. Delivery/auth/generator/telemetry valid; base restored (0 drift).
6. rebuild_train_data.py: no zero/forward-fill; tracks no_data_rows+coverage.
7. HPA AUDIT: template maxReplicas 10 (>8), minReplicas 3 (>1), 2 non-existent targets → MUST FIX to 1-8 before F7.
- F7 SUSPENDED pending HPA template fix. Original F5 NOT CERTIFIED. F5b/F8 reserved.

## 2026-12-01 — Dataset-quality validation PASS; all automatic-selection requirements met
- Dataset builder (benchmark/rebuild_train_data.py, --mimir-url .../prometheus) on f6_pilot window:
  360 rows, front_p90_samples 360, no_data_rows 0, coverage 100%, labels_violation 0.
  Files: f6_pilot_dataset/{meta.json,metrics.csv,train_data.csv}.
- All requirements pass: F7 suspended; patch applied (79 tests); full 2-month scan (train 07-13
  09:00-13:00 peak 30, 32 min>=D0, 157-min valley; eval 14:05-15:05; ref 41.75); SVG plot;
  configs verified (310 VUs, 55/25/20, F5a contract MATCH); F6 pilot PASS (p90 91ms, goodput .9966);
  dataset-quality PASS (100% coverage).
- F7 (4h HPA dev dataset) may proceed with the new config. Original F5 NOT CERTIFIED; F5b/F8 reserved.

## 2026-12-01 — Plots + configs verified against F4/F5a contract
- SVG plot: dev_freeze_v2/workload_rates.svg (train peak 30 mean 10.3/240m; eval peak 24.95 mean 17.25/60m; C0/D0 lines).
- Final configs aligned: train_config.json / comparison_config.json → vus 310, sessions 500, new_login 100,
  business_mix 55/25/20, profile business, SLO 2000ms deadline, preflight True, auth (1.0/2700/0.2/[60,180]),
  workload trace ref 41.75, seed 600 accounts, env_check command. MATCHES F5a contract: True. env sha 0d7a19f6.
- F6 pilot PASS (p90 91ms, goodput 0.9966, complete, env match, rate variation 2.8-8.15).
- Next: dataset-quality validation (dataset builder on pilot), then F7 dev dataset (4h HPA). F7 SUSPENDED.

## 2026-12-01 — Automatic trace selection + F6 development pilot PASS
- Ceiling amendment: allow ceiling>D0 with safety evidence (default stays D0); test updated; 79 tests pass (6d6a324).
- Full 2-month canonical CSV scanned (stride=1, near 1.0, valley 0.8, ceiling 30):
  TRAIN 1995-07-13 09:00-13:00 (peak 30, mean 10.3, 157-min valley, 32 min >=D0, 0 above ceiling);
  EVAL (reserved) 14:05-15:05. ref_ips 41.75. Artifacts dev_freeze_v2/ (manifest, configs, rates CSV).
- F6 development pilot (trace 30-min segment): p90 91 ms, goodput 0.9966, 0 drops, complete=True,
  env before/after MATCH, base restored (0 drift), rate variation 2.8-8.15 ips. PASS.
- F7 SUSPENDED pending dataset-quality validation. Original F5 NOT CERTIFIED. F5b/F8 reserved.
- Note: pilot used vus 200 (base template); align final configs to 310 (F4/F5a) before F7.

## 2026-12-01 — Automatic trace selection: patch applied (79 tests); no eligible pair
- Patch load_testing_automatic_trace_selection.patch applied (development_freeze.py + test_development_selection.py);
  79 tests (1 skip), compile OK.
- Full 2-month canonical CSV (39693 min, 1995-07-01→07-28, mean x 0.118, p90 0.225, max 1.0).
  Selector (stride=1, near 1.0, valley 0.8, ceiling≤D0=20.5): NO eligible development pair.
- Geometry: max sustained 10-min min-x 0.632 → reference 30.08 needed (peak 30 > D0); only 1 min x≥0.93.
  D0 ceiling too low for sustained near-capacity load.
- Proposed amendment (needs authorization): allow ceiling>D0 (30) with headroom evidence (node 2.5/32,
  MySQL 252/1000, 500-VU generator <36). Code currently enforces ceiling≤D0.
- F7 SUSPENDED. Original F5 NOT CERTIFIED. F5b/F8 reserved.

## 2026-12-01 — F5a/F5b split: capacity profile + development-freeze mode
- F5a capacity profile: /users/younes02/audit_results/f5_adaptive/F5a_capacity_profile.json
  (C0=19.02, D0=20.5, certified CH=None, tested replica configs + responses, headroom, env fp).
- development_freeze.py: separate dev-workload selection/freezing (F5a-based, safe ceiling=D0,
  NO certified CH). Output: dev_freeze/development_calibration.json (development_only=True,
  certified_recoverable=False, CH=None) + development_manifest.json.
- Dev window: train 1995-07-05T16:30-20:30, eval 1995-07-13T12:50-13:50; ref_ips 20.5.
  NASA trace low-baseline (p90 0.225) → dev workload low-load (peak 9.86 ips, healthy).
- F5b (positive recovery) reserved; F8 reserved. Original F5 NOT CERTIFIED. 73 tests pass.
- Next: short F6 development pilot (delivery/telemetry/dataset-quality), then F7 dev dataset.

## 2026-12-01 — Controlled PoC exhausted (10/10): no recovery; final negative result
- station:4@300m 15003 ms (worse). All interventions: route:4 431 best, route:6 2037, route:8
  9174, station:4 15003, travel:8 730/121 failed, auth:300m no degradation. No <200ms recovery.
- Rollback: route/station/auth upstream 500m/1 replica (no drift, 0 not-ready, gateway 200).
- Limiting condition NOT causally established (node/DB headroom). Original F5 NOT CERTIFIED.
- Final: accept negative result; robustness scenario (unnecessary-scaling detection) is the artifact.
- Evidence: f5_adaptive/{poc_base205,route4_300_205,route6_300_205,route8_warm_205,station4_300_205,mixA_travel8_205}.

## 2026-12-01 — Controlled PoC exhausted (9/10): route scaling non-monotonic, no recovery
- route@300m: base 3405 ms, route:4 431 ms (best), route:6 2037 ms, route:8 9174 ms → non-monotonic
  (per-pod overhead beyond 4). travel:8 730 ms/121 failed; auth:300m 310 ms (no degradation).
- Per-component: route pod 100% CFS throttled at 300m; node 2.5/32 cores, MySQL 252/1000 → headroom.
- Rollback: route/auth upstream 500m/1 replica (no drift, 0 not-ready, gateway 200, no procs).
- Limiting condition NOT causally established. Original F5 NOT CERTIFIED; robustness scenario kept.
- Evidence: f5_adaptive/{poc_base205,route4_300_205,route4_400_205,route6_300_205,route8_warm_205,mixA_travel8_205}.

## 2026-12-01 — Controlled PoC: route scaling inconsistent; route:6 test (9/10)
- route:4@300m 431 ms (best, partial); route:4@400m 15003 ms (worse); route:8@300m/500m worse.
  Route-service scaling is INCONSISTENT — no reliable <200ms recovery. route:6@300m running (9/10).
- If route:6 <200ms → validated; else stop (≤1 probe left) and report limiting condition.

## 2026-12-01 — Controlled PoC: route:4 partial recovery; route:4@400m test
- route:4@20.5 (300m x4): p90 431 ms goodput 0.94 (vs base 3405 ms) → 8x better but not <200ms;
  each pod still CPU-limited. route:8 was worse (too many pods). Testing route:4@400m (probe 8/10).
- If route:4@400m <200ms → controlled scenario validated (fixed 400m, route:4, 1-8 bounds).

## 2026-12-01 — Per-component saturation investigation (read-only) + route:4 test
- poc_base205 (route@300m base@20.5=3405ms): route pod nkf9v CPU 0.299/0.3 cores, CFS throttled
  100% → route-service's OWN CPU is the limit. Node 2.5/32 cores, MySQL 252/1000 → headroom.
- route:8 (8 pods) worse (9174/13739ms) — possibly too many pods (per-pod overhead). Testing
  route:4 (moderate) @20.5 (300m) — probe 7/10 running (background).
- If route:4 recovers ≤200ms → controlled scenario validated (moderate horizontal scaling).

## 2026-12-01 — Controlled PoC final: no recovery; rollback to upstream
- route:8 warm@20.5 (500m x8): p90 13739 ms goodput 0.62 drops 1.9% → WORSE (route scaling fails
  at 300m and 500m). auth:300m@20.5 310 ms (no degradation). travel:8@20.5 730 ms/121 failed.
- 6/10 probes; all interventions ineffective. Rollback: route/auth restored to upstream 500m/1
  replica (no drift, 0 not-ready, gateway 200, no procs).
- Limiting condition NOT causally established (failed interventions ≠ causal proof). MySQL 252/1000.
- Original F5 NOT CERTIFIED; nonrecoverable measurements kept as robustness scenario.
- Evidence: f5_adaptive/{poc_base205,poc_route8_205,route8_warm_205,auth300_base205,mixA_travel8_205}.

## 2026-12-01 — Controlled PoC cont.: auth:300m no degradation; route:8 warm retest
- ts-auth-service @300m base@20.5: p90 310 ms (no significant degradation; auth not the
  bottleneck — travel path dominates). Auth-service rejected as controlled bottleneck.
- MySQL max_connections=1000, current 252 → DB connections NOT the limit (route:8 9174 ms
  not DB saturation). route:8 warm retest @20.5 (300m) running (background) to rule out cold-start.
- Probes used 5/10. Rollback of route-service to upstream 500m pending PoC conclusion.

## 2026-12-01 — Controlled scalable-bottleneck PoC: ineffective; rollback done
- ts-route-service @300m: base@20.5 3405 ms (CPU-limited), route:8@20.5 9174 ms goodput 0.729
  drops 1.95% → WORSE (shared MySQL/Nacos saturates with more pods). ts-travel:8@20.5 730 ms/121
  failed → no recovery. 3/10 probes; stopped early.
- Rollback: route-service restored to upstream 500m/1 replica (no drift, 0 not-ready, gateway 200).
- Limiting condition: shared MySQL/Nacos saturates on horizontal scaling (per-Pod connections).
- Original F5 NOT CERTIFIED; nonrecoverable measurements kept as robustness scenario.
- Evidence: f5_adaptive/{poc_base205,poc_route8_205,mixA_travel8_205}.

## 2026-12-01 — Controlled scalable-bottleneck PoC (route-service, route:300m)
- Selected ts-route-service (read-heavy, stateless, horizontally scalable); fixed per-Pod CPU
  limit 300m (request 100m) — CPU-bound route queries; DB/Nacos/gateway headroom verified.
  300m starts acceptably (1/1 Ready, route 200/39ms); 200m too slow to Ready (rejected).
- PoC step 1+2 (base@20.5, route:300m): p90 3405 ms, goodput 0.849 → clear CPU-limited degradation.
- PoC step 3+4 (route:8 @20.5, route:300m): recovery probe running (background).
- Budget ≤10 physical probes. Travel:8 PoC earlier failed (shared bottleneck) → travel rejected.
- Provisioning profile (Ansible) + rollback to upstream (500m) pending PoC success.

## 2026-12-01 — Business-mix screening: no recovery; propose controlled scalable-bottleneck
- Mix A (70/15/15) base@20.5 893 ms (worse). Mix B (40/35/25): 20.5 86 ms healthy, 32 323 ms
  degraded, auth:8@32 360 ms (no recovery). 4/6 screening; stopped early. No full restart.
- Original F5 (55/25/20) NOT CERTIFIED; nonrecoverable measurements kept as robustness scenario.
- Proposed controlled scalable-bottleneck scenario (fixed per-Pod CPU for a stateless service,
  shared dependency with headroom, identical resources 1–8 for all autoscalers, only horizontal
  scaling). Needs authorization; no infra change under this goal.
- Base restored (auth:1, no drift), 0 not-ready, gateway 200, no procs.
- Evidence: f5_adaptive/{mixA_base205,mixB_base205,mixB_base32,mixB_auth8_32}.

## 2026-12-01 — Business-mix amendment: bounded screening (≤6 probes)
- Patch load_testing_business_mix.patch applied (73 tests, 1 skip); committed 381cfab.
  business_mix {travel,orders,user_profile} positive ints sum 100, bound to F4/F5/frozen.
- Scenario manifest: f5_adaptive/scenario_manifest.json (mixes A 70/15/15, B 40/35/25).
- Mix A (search-heavy 70/15/15) base@20.5: p90 893 ms goodput 0.927 → WORSE (travel-heavy
  stresses bottleneck). Branch stopped early.
- Mix B (account-heavy 40/35/25): base@20.5 p90 86 ms goodput 0.997 HEALTHY; base@32 p90 323 ms
  goodput 0.971 DEGRADED. auth:8@32 recovery running (background).
- Screening used 3/6. If auth:8 recovers 32 → Mix B promising → confirmation (≤8).

## 2026-11-30 — Bounded recoverable-region investigation: no recovery; capacity search stopped
- Lowest reproducibly degraded (310 VUs) = 20.5 ips (base p90 311/348 ms, 2/2; goodput .99).
- Recovery @20.5: auth:4 273/290 ms (2/2 deg); auth:8 264/287 ms (2/2 deg) → NO recovery.
  (auth:4 previously recovered 18.12 under the 200-VU contract; not under 310 VUs.)
- Tested interventions (travel:4/2, auth:4/8, seat:4, combined) did NOT recover D0; limiting
  dependency NOT causally established. Capacity search STOPPED (bounded, no full restart).
- Proposed representative business-workload amendment (peaks within recoverable envelope,
  identical across HPA/PBScaler/proposed; nonrecoverable regime kept as robustness scenario).
- Base restored (auth:1, no drift), 0 not-ready, gateway 200, no procs.
- Evidence: f5_adaptive/{probe205_out,probe205_m2,auth4_205_m1,m2,auth8_205_m1,m2}.

## 2026-11-30 — Bounded recoverable-region investigation (no full restart)
- Existing base-vector obs (310 VUs): 17.02 p90 112 healthy; 19.02 p90 177/195 healthy (C0);
  19.93 MIXED (499 deg / 199 healthy); 22.67 p90 361/550 degraded.
- Lowest reproducibly degraded = **20.5 ips** (m1 311 ms, m2 348 ms; 2/2 degraded, goodput .99).
- Recovery test auth:4 @20.5 (previously recovered 18.12 under 200-VU contract): m1 273 ms,
  m2 290 ms → 2/2 DEGRADED (improved but not recovered).
- auth:8 @20.5 (strongest) running (background) — final bounded check.
- If auth:8 fails → stop capacity search, propose representative business-workload amendment.

## 2026-11-30 — F4 revalidation @310 VUs PASS
- experiment.py 2880s @2 ips, 310 VUs, 500 sessions: 5759 iters, 0 failed.
  lifecycle_verified=True, issues=[]; delivery+schedule verified; env before/after MATCH (35b9027a).
- F4 compatible with the 310-VU final contract (F6 prerequisite). F6 still blocked (F5 no envelope).
- Evidence: /users/younes02/audit_results/f5_adaptive/f4_310.

## 2026-11-30 — auth:8 tested at D0=22.67 (reviewer gap closed): 2/2 degraded
- Scaled auth 1→8 (Ready 430s). experiment.py @22.67 (310 VUs, 180s) x2:
  m1 p90 343 ms goodput 0.991; m2 p90 389 ms goodput 0.972. Both >200 ms → DEGRADED.
- => auth:8 (strongest candidate) does NOT recover D0=22.67. Envelope fully exhausted.
- Geometry min CH: 26.833 (D0=18.12) / 33.583 (D0=22.67). Cluster scalable capacity below this.
- Base restored (auth:1, no drift), 0 not-ready, gateway 200, no procs.
- F5 NOT CERTIFIED (non-scalable shared bottleneck). F4 revalidation at 310 VUs pending; F6 blocked.
- Evidence: /users/younes02/audit_results/f5_adaptive/auth8_2267_m{1,2}.

## 2026-11-30 — F5 targeted verification: NOT CERTIFIED (non-scalable shared bottleneck)
- Telemetry FIXED: memory audit showed raw COMPLETE, instant selectors failed; 4 policy exprs →
  paired [30s] (sha ceebc3ac); probe_evidence on invalid 010 now all-true.
- Geometry: min CH=26.833 (D0=18.12); for D0=22.67 target 36.28.
- Targeted runs (310 VUs, ceiling 40, start 17.02, hint 22.67): C0=19.02 (2/2), D0=22.67 (2/2).
  Candidates travel:4, travel:2, auth:4, seat:4, travel:8/combined ALL fail D0 → no envelope.
- Root cause: non-scalable shared bottleneck (scaling travel/auth/seat doesn't recover D0).
- F4 (200 VUs) must be revalidated at 310 VUs before F6.
- Base restored (no drift), 0 not-ready, gateway 200, no procs. Evidence: f5_adaptive/targeted_run.
- F6/F7/F8 official runs SUSPENDED. NOT CERTIFIED (no fabricated PASS).

## 2026-11-30 — F5 diagnostics: root cause = instant selectors; geometry min CH=26.83; targeted run
- Worktree f5diag: applied f5_diagnostics patch (memory_telemetry_audit, audit_trace_geometry, +3 tests)
  → 70/70 tests. Main tree checkpoint identity preserved.
- Memory audit (010/011 invalid 29 ips + valid 18): raw data COMPLETE (raw_coverage_verified=true,
  31 samples, 5-15s gaps); ORIGINAL instant-vector exprs FAIL ("incomplete or duplicate samples");
  proposed paired-window [30s] both operands WORKS. Valid 18 ips passes original. => query/lookback
  defect, NOT data loss. Fixed 4 policy exprs (generator/broker/cluster memory + storage) to
  min_over_time(num)/max_over_time(den) [30s]; new policy sha ceebc3ac. probe_evidence on 010 now
  telemetry_verified/generator_healthy/runtime_headroom/replicas_stable all TRUE.
- 010/011 (auth:8 @29.0) actual: p90 737/757 ms (>200 degraded), goodput 0.965. So 29.0 genuinely
  not recovered (telemetry was invalid, response degraded).
- Geometry audit: MINIMUM required CH = 26.833 it/s (reference 90.58=5xD0), NOT 29.0 (gain-ladder
  over-selection). Target set to ~26.9 (gain 0.485) + margin.
- Targeted run (calibration_targeted.json): start 17.02, hint 18.12, gain_ladder [0.485], new journal.
  Re-confirms C0/D0 (~4 probes) + tests auth candidates at D0/26.9 with early stop. PID 3126445.

## 2026-11-30 — Nominal F5 run: valid C0/D0, CH blocked by telemetry gap (NOT CERTIFIED)
- Collectors validated (short 18 ips/180s): discovery_stable=true (problems=[]), edge ranking
  verified (auth/travel top). Sampler writes valid Nacos membership.
- F5 nominal (bounded, edge-guided, require_stable_discovery + require_edge_candidate_evidence):
  C0=17.02 (2/2 healthy), D0=18.12 (2/2 degraded). Edge ranking → auth. auth:4 recovers D0 but
  not CH=29.0; auth:8 at CH=29.0 INVALID 2x (memory telemetry absent during 29.0 load; k6 0 failed,
  0 drops, replicas stable). Resume replayed 9 probes, re-tried CH, same telemetry gap.
- Limiting condition: CH=29.0 (trace geometry) → Alloy/cadvisor memory-series gap under load →
  runtime_headroom unverifiable. NOT a capacity result; F5 NOT CERTIFIED (no fabricated PASS).
- Base restored (no drift), 0 not-ready, no procs, memory metrics present at idle (795 series).
- Evidence: /users/younes02/audit_results/f5_adaptive/nominal_run (+ .bak). Commits 7053d80, 666c23c.
- F6/F7/F8 official runs SUSPENDED.

## 2026-11-30 — Nominal-capacity: diagnostics + collectors + config (no full run yet)
- Discovery diagnostics (short, controlled): 600 s @ 22.5 it/s → discovery STABLE (219 samples,
  0 anomalies, order/seat Nacos 1/1); p90 390 ms, goodput 0.986. Constant load does NOT drop
  discovery. Order scale 1→4: 3 new pods not Ready in 300 s (~7 min cold start, like travel);
  original pod stays Ready (server Nacos 1/1). => F5 "No instances available" is CLIENT-side
  (seat Ribbon) staleness during scaling transitions, not CPU/heartbeat. Fix = require_stable_discovery
  gate (reject unstable probes), NOT CPU/heartbeat changes.
- Applied nominal_capacity patch (7053d80): degraded-rate hint, edge+discovery hooks, 67 tests.
- Implemented collectors (666c23c): service_candidate_evidence.py (Beyla server-side p90 ranking),
  discovery_evidence.py (Nacos membership stability), DiscoverySampler wired into experiment.py.
- Config calibration_nominal.json: start 20.32, hint 22.5, scalable_max=8 for 13 services
  (travel/travel2/auth/order/user/basic/contacts/price/route/seat/order-other/train/station),
  require_stable_discovery + require_edge_candidate_evidence.
- Short validation (18 ips/180 s) running to confirm sampler + both collectors end-to-end.
- F6/F7/F8 official runs SUSPENDED. Next: bounded F5 confirmation, then report.

## 2026-11-29/30 — Adaptive F5: valid C0/D0 but no CH (non-allowlisted bottleneck)
- Adaptive run (b4cc940) + resume: C0=20.32 (2/2 healthy), D0=22.5 (2/2 degraded). Clean-state
  diagnostic (orders=0) at 22.5: p90 703 ms, goodput 0.942 → D0 is genuine, not accumulation.
- All 5 candidates (travel:4, travel+order:4, travel:2, order:4, order:8) failed to recover 22.5
  → "no sufficient recoverable envelope". Base restored (no drift), no procs, trips/left 200.
- Root cause: travel p90 1564 ms vs order 65 ms → downstream (seat/user/discovery) is the
  bottleneck, not travel/order. Endpoint-only ranking can't surface seat (not in allowlist).
- Recurring Nacos discovery defect: order-service (ephemeral, 500m CPU) unregisters under load →
  seat "No instances available" → 500. Restart re-registers (trips/left 200) but recurs.
- Evidence: /users/younes02/audit_results/f5_adaptive/{run,run_prestatefix_1845,diag225_out}.
- BLOCKED on decision (allowlist+edge ranking vs accept vs Nacos fix). F6/F7 suspended.

## 2026-11-29 — F5 state-check fix (volatile load output) + adaptive relaunch
- First adaptive run (a49607d) failed at expanded0: 'application state changed between probes'.
  Cause: new state_check.py hashed orders/contacts/orders_other, which the business profile
  writes every probe (observed 0->36 orders). Fixed: fixture hash = 10 stable tables; orders/
  contacts captured as audit volatile_counts, excluded from hash (no records deleted). 63/63 tests.
  Committed b4cc940. Old run preserved as run_prestatefix_* (diagnostic, not a checkpoint).
- Adaptive F5 relaunched (PID 2779105) at b4cc940, fresh run dir. Monitoring.

## 2026-11-29 — Adaptive F5 patch applied + validated + adaptive run launched
- Stopped calib_final18 (user request); base restored (no drift), no procs/HPA, evidence kept.
- Applied `~/load_testing_adaptive_f5.patch` (82 KB) cleanly; merged with site changes
  (preflight cold-start retry + collector hardening survived). 63/63 unittests, compileall OK,
  all adapters/*.sh bash -n OK. Committed a49607d (pushed).
- Verified on live cluster: state_check.py 13 tables/1923 rows stable (2866ff3e); reset.sh bulk
  replica-only 0.57s; probe_evidence all-true incl local_broker_process (peak 0.074 cores/49MB);
  env identity stable; merged policy (site 17 checks + local_broker_process).
- Config /users/younes02/audit_results/f5_adaptive/calibration_adaptive.json: start 18/ceiling 40,
  scalable_max 8 (travel/travel2/auth/order), retain+replica_only, adaptive max_probes 32,
  candidate_limit 5, trace_requirement (canonical.csv, train 240/eval 60, stress 10/valley 5).
- F5 adaptive launched (PID 2732507) → run dir /users/younes02/audit_results/f5_adaptive/run.
  001 precheck 7.1s, reset 38.7s, in measurement, no errors. Monitoring on the fly.
- F4 compatibility (final lifecycle) + F6/F7 remain.

## 2026-11-29 — F5 crashed (504 expanded0) → patch applied + validated + F5 relaunched
- calib_final16 crashed at 034 expanded0 (504: warmup's 200 served by old pod, experiment.py
  strict preflight hit cold new ts-travel pod). Base restored (no drift), no procs, no HPA.
- Applied `~/load_testing_f5_efficiency.patch` (combined infra-binding + efficiency): 48/48 tests,
  compileall OK, bash -n reset.sh/controller_check.sh OK. Committed b3ee5ad (pushed).
- Fix: experiment.preflight bounded retry on transient 502/503/504 (still fails if never 200).
- Hardened site_environment_check.py (fail-closed policy hash, live image digests, loadgen+mon1 hw,
  readiness/placement, alloy scrape intervals, DB topology, gateway VIP). Stable hash, env-guard accepts.
- Config: env_check inside `experiment`; retain_candidate_replicas_between_probes=true +
  reset_hook_replica_only=true (justified: reset.sh replica-only); candidate_limit=1 +
  expanded_candidates=[{travel:2}] (first-feasible: travel is dominant owner p90 2517ms).
- Smoke (2 ips/60s): 120 iters, 0 fail, env before==after (272aacc2). Chain validated.
- F5 relaunched calib_final17 (PID 2688802). Retention CONFIRMED: 001 reset=True/settled 63s,
  002 reset=False/settled 42s. 001=24 ips degraded (healthy=False). Monitoring on the fly.
- F6/F7 suspended pending final acceptance.

## 2026-11-29 — F5 efficiency audit (read-only) + decision
- Audited live `calib_final16` (PID 2388338) at 7h46m: gen 2 (VU 200→500 restart done in gen1,
  budget 3), probe 034_g2_expanded0 `{ts-travel-service:2}` @24 ips/180 s; child experiment.py alive.
- Candidate budget = 3 expanded (6 probes): expanded0 {travel:2}, expanded1 {order:2},
  expanded2 {travel:2,travel2:2}; each recovered candidate triggers a full capacity_search (24→40).
- Stage ~13.6 min/probe (mtimes 06:39/06:52/07:06/07:19). Validity OK: 033 k6_exit 0, 4319 iters,
  0 failed/timeout, state hash stable, f5p.log no errors.
- reset.sh verified replica-only (`application_state_restored:false`) → retention scientifically
  justified (patch §3). Infra predates run (predictive cbacaf1, collector d589e0e).
- DECISION: valid + progressing + final phase + not stuck + restart budget OK → let finish
  provisionally; do NOT terminate. Efficiency patch (retention/known_healthy/env-guard) applied
  AFTER exit, not by discarding 7h46m of valid measurements.
- Tracking files updated (TASKS/PROGRESS/BLOCKERS). F6/F7 suspended pending final acceptance.

## 2026-11-27 — Final telemetry patch (cluster-final-telemetry-c64c881)
- Phase 0: patch SHA 3a8221e4… applied; static_validate/unittest(20)/pinned-quickstart PASS.
- **Phase 1 PASS**: k6 native RW streams mid-run; JS counters renamed lab_* → k6_lab_*_total; native histograms; check_k6_stream PASS (attempted=120, http_reqs=325).
- **Phase 2 PASS**: edge rules use actual Beyla labels (client/server_k8s_namespace_name); edge_latency 0 nonfinite; no-missing-latency only for HTTP edges.
- **Phase 3 PASS**: standalone cadvisor DaemonSet (v0.49.1, 3s) + alloy-node scrape/relabel; 6 nodes, 6–12s source age.
- **Phase 4 PASS**: check_live_metrics 64 PASS during active load (twice).
- **Phase 5 PASS**: idempotency re-run changed=0; FINAL_READINESS.md; cluster-repo HEAD 9dc8c1a, predictive ea30b56 (pushed).

## 2026-11-27 — Final telemetry patch (cluster-final-telemetry-c64c881)
- Phase 0: patch SHA 3a8221e4… applied; static_validate/unittest(40)/pinned-quickstart PASS. HEAD 92471a1 (pushed).
- **Phase 1 PASS**: k6 native remote-write streams mid-run (check_k6_stream PASS attempted=80); k6 aliases removed.
- **Phase 3 PASS**: Alloy `prometheus.exporter.cadvisor` (store_container_labels) + containerd socket; source job `integrations/cadvisor`, **6 nodes, max age 4.9 s** (≤15 s). Validator updated.
- Phase 2: edge_latency full-identity rule (5 nonfinite remain — Beyla histogram gap).
- Next: Phase 2 coverage, Phase 4 full acceptance, Phase 5 FINAL_READINESS.md.

## 2026-11-27 — Final telemetry patch (cluster-final-telemetry-c64c881)
- Phase 0: patch SHA 3a8221e4… applied; static_validate/unittest(40)/pinned-quickstart PASS.
- **Phase 1 PASS**: k6 native remote-write streams raw counters mid-run — check_k6_stream PASS (k6_lab_attempted=80, good=79, slow=1, http_reqs=80, 21 polls, rc=0). Fix = native RW (not buffered JSON collector). Evidence: acceptance/evidence/telemetry-20261127T134538…/.
- Phase 2 source: edge_latency rule matches full directed identity + drops NaN.
- Phase 3 source: alloy cadvisor 3s scrape (patch).
- Next: reconcile monitoring rules/Alloy, verify live, then Phases 4-5.

## 2026-11-27 — Metrics/observability acceptance (F1, Phases 0–5)
- **Phase 0**: applied `k8s-cluster-setup-metrics-fixes-c1a8594.patch` (SHA eeff81fa…); static_validate PASS, unittest rc=0, pinned quickstart PASS. HEAD 1620bba (pushed).
- **Phase 1 (control-plane certs)**: moved legacy `*.yaml.bak` out of `/etc/kubernetes/manifests`; added read-only PKI mount to static pods; `--tags metrics-certs` adopted existing certs **without rotation**; **3+3 healthy** `lab-scheduler`/`lab-controller-manager`/`lab-etcd` (up=1); scheduler `/metrics` HTTP 200 with alloy-node SA token.
- **Phase 2 (Nacos/RabbitMQ)**: RabbitMQ 3.8.19 `rabbitmq_prometheus` enabled declaratively (ConfigMap + 15692, helm rev 2); **lab-nacos 3/3 up, lab-rabbitmq 1/1 up**, `rabbitmq_connections=2` substantive.
- **Phase 3 (readiness/Beyla)**: Beyla ignore patterns applied (nacos health/prometheus/metrics); DaemonSet 3/3 ready. Generic `/` probes remain (documented).
- **Phase 4 (live-contract)**: `acceptance/live-contract.json` written (47 deployments, rabbitmq pod, etcd/apiserver/beyla/rabbitmq/nacos metrics). `check_live_metrics` under sustained load: PASS for Nacos/RabbitMQ healthy+fresh, 47 Beyla services, service P90, etcd, API, RabbitMQ queue, raw edge counter freshness. **k6→Mimir fixed**: added opt-in `experimental-prometheus-rw` to experiment.py (K6_RW_SERVER_URL); k6_lab_*/k6_http_reqs_total/histograms now present in Mimir. **Remaining FAILs**: k6 instant query empty (timing/tenant), edge recording-rule identities, MySQL exporter query, cAdvisor freshness, Nacos query (many series). Predictive repo HEAD f76a6ac.
- **Phase 5**: pending (idempotency re-run + final deliverables).

### Phase 4 fixes (in progress)
- k6 remote-write: `K6_PROMETHEUS_RW_SERVER_URL` + `K6_RW_ADD_NAME_PREFIX=false` + `experiment` tag; custom counters mangled to `k6_k6_lab_*_total` → added **recording-rule aliases** `k6_lab_* ← k6_k6_lab_*_total` (Mimir reloaded, aliases present).
- edge_latency nonfinite → recording rule now filters to active edges (`and on(client,server) autoscaler:edge_requests:rate1m > 0`).
- MySQL `lab-mysql` job → alloy relabel rule added (re-applying).
- Freshness → check must run during active load.

## 2026-11-26 — Corrective patch: calibration validity (Step 0 complete)

### Step 0 — Stop calib6, freeze progression (DONE)
- **calib6 process tree identified**: `bash supervisor 498742` → `python3 calibrate.py 498747` → `experiment.py 510635` (probe 003); `tail -40 498749`. PGID 498742. No k6/broker child at abort instant. No cron, no systemd timer, no opencode automation, no F6/F7/F8 chain script existed — the only continuation was the background shell task `sh_2184de34f001JP2BRnq95KuWnl`.
- **Graceful termination**: `kill -INT -498742` (SIGINT to the whole process group). Bounded 20 s wait → no remaining processes in the group. Background task reported exit 130 (SIGINT). No escalation needed.
- **Raw evidence retained**: `/tmp/opencode/calib6/` (001–003 probe dirs, `cluster.json`, `probes.json`, configs) + `ABORT_REASON.txt` + `STATUS.txt=ABORTED_DIAGNOSTIC`. Marked **ABORTED_DIAGNOSTIC**, not PASS.
- **Replica recovery**: compared all 47 deployments' actual `spec.replicas` vs the pre-calib6 snapshot `calib6/cluster.json` → **ALL MATCH** (no drift; calib6 only reached the initial search at base replicas).
- **Controller state**: `kubectl get hpa -A` → none; no pbscaler/aurora/replica-controller deployments; infra `dns-autoscaler` (kube-system) left intact. No namespace/PVC/user/DB deletion.
- **Downstream launch frozen** until F1–F6 genuinely pass.

### Reason for interruption
Primary capacity criterion used HTTP P90 ≤ 2000 ms (business completion deadline) instead of the agreed **200 ms HTTP** objective. The 28 ips figure is a goodput-saturation diagnostic only, not a valid capacity boundary. Re-run required with corrected criteria.

## 2026-11-26 — Corrective patch applied + site adapters (Steps 1–3)

### Step 1 — Patch applied (DONE)
- Patch SHA-256 verified `933476267fa1ab66e6e5ec53de7d793b92f3dedf8a7afd9ba326997bde927684`.
- Backups: `/tmp/opencode/pre_patch_backup/{existing.diff,load_testing_pre.tgz}`.
- `git apply --check` OK → `git apply` OK (12 files: controller_check.sh, reset.sh, probe_evidence.py, candidate_discovery.py, auth_probe.py, new auth_calibrate.py, calibrate.py, configs/calibration.example.json, session_manager.py, trace_design.py, freeze_experiments.py, new tests/test_runtime_validity.py).
- Tests: `python3 -m unittest discover -s tests` → **22 tests OK** (5 design + 10 corrective + 7 validity). `py_compile` clean; `bash -n` clean. Exec bits preserved.

### Step 2/3 — Site adapters implemented (real, tested)
- `initial_replicas.json` — 47 deployments, all replicas=1 (from pre-calib6 snapshot).
- `site_controller_inventory.sh` — real discovery on loadgen + mon1 (ssh) + kubernetes; returns `inventory_complete:true, active_controllers:[], checked_hosts:[loadgen,mon1,kubernetes]`. `controller_check.sh` → `no_active_controllers:true`.
- `state_check.sh` — MD5 fingerprint of sorted PKs of 12 stable tables (auth_user,user,user_roles,contacts,orders,orders_other,train_type,route,station,trip,trip2,price_config) + DB health; stable hash `e543f3f2…` across runs.
- `runtime-evidence-policy.json` — 15 checks (12 required + broker/database/gateway memory) with exact discovered labels, `step_seconds:15`, `replica_max_age_seconds:90`, `max_age_seconds:90` (container scrape ~23 s). **Validated against real run**: `probe_evidence` → `telemetry_verified:true, generator_healthy:true, runtime_headroom:true, replicas_stable:true`, all checks within bounds.
- `calibration_vnext.json` — corrected criteria `{http_p90_ms:200,min_goodput_ratio:0.95,max_drop_ratio:0.001}`, business_slo_ms 2000, all site hooks wired, start 16 / ceiling 40, repeats 2, probe 180 s.
- `auth_interval_evidence.py` + `auth_probe_config.json` — F4 auth evidence (interval telemetry + controller + replica) and bounded login-rate ladder config.
- Integration probe (short, 2 ips/60 s) running to validate the full chain end-to-end before the multi-hour calibration.

### Integration probe PASSED (full chain)
- `experiment.py` 2 ips/60 s → 119 iters, p90 93 ms, goodput 1.0, 0 drops, 0 broker errors.
- `probe_evidence` → `telemetry_verified:true, generator_healthy:true, runtime_headroom:true, replicas_stable:true`.
- `state_check` → hash `e543f3f2…` **identical to baseline** (read-only workload confirmed stable).
- `candidate_discovery` → ranks `ts-travel-service` first.
- **Full corrected calibration launched**: `calibrate.py --config calibration_vnext.json --out /tmp/opencode/calib_vnext` (200 ms criteria, 16–40 ips, repeats 2, probe 180 s). Running in background.
- F4 auth calibration, F6 select-calibrated/freeze, F7 HPA dataset are blocked until calib_vnext completes (auth calibration must not run alongside a business experiment).

### Controller-inventory false positive fixed
- First `calib_vnext` attempt aborted at `verify_controllers`: the site inventory's `ps` pattern `predictive[-_]autoscal` matched the benchmark's **own** harness processes (repo path `predictive-k8s-autoscaling` in `experiment.py`/bash cmd lines).
- Fix: `site_controller_inventory.sh` now excludes the harness's own executables (`load_testing`, `calibrate.py`, `experiment.py`, `auth_*`, `probe_evidence`, `candidate_discovery`, `controller_check`, `state_check`, `reset.sh`).
- Verified: a dummy harness-path process is NOT flagged; a real `pbscaler-controller` process IS flagged (`active_controllers:["loadgen: … pbscaler-controller …"]`). Failed dir preserved as `calib_vnext_FAILED_ctrl`.
- `calib_vnext` relaunched (background, PID 525165).

### Telemetry-policy robustness fixes (validated on real 180 s run)
- **Age flakiness**: Mimir lookback ≈5 s vs node_exporter ~10 s scrape → `timestamp()` age expr returned empty at some grid steps ("incomplete or duplicate samples"). Fixed all 15 `age_expr`s to `max by(...)(max_over_time((time() - timestamp(raw))[95s:5s]))` (explicit 5 s resolution).
- **Gauge division flakiness**: single-instance `A/B` (generator_memory, storage) subject to the same lookback gap → wrapped in `max_over_time(...[30s])`.
- **Replica-history age**: hardened the code's `timestamp()` age to the same subquery form.
- Result on real run `calib_vnext/001`: `telemetry_verified:true, generator_healthy:true, runtime_headroom:true, replicas_stable:true` (all 15 checks + replica histories pass).
- Failed dirs preserved: `calib_vnext_FAILED_ctrl`, `calib_vnext_FAILED_evidence`.
- `calib_vnext` relaunched (background, PID 535923).

### Cluster-wide scraper-gap robustness (validated on real runs 001 + 006)
- A brief Alloy scraper hiccup made all node_memory series absent for 2 steps → `cluster_memory` raw `sum()` had 10/12 samples. Fixed by wrapping all raw-gauge sums in `max_over_time(...[30s])`: `cluster_memory`, `broker_memory`, `database_memory`, `gateway_memory`, `pending_pods`.
- `probe_evidence` now returns `telemetry_verified:true, generator_healthy:true, runtime_headroom:true, replicas_stable:true` on both the 16 ips (001) and 24 ips (006) real runs.
- Failed dirs preserved: `calib_vnext_FAILED_ctrl`, `_FAILED_evidence`, `_FAILED_clustermem`.
- Search so far (200 ms criterion): 16 ips healthy (p90 91–125 ms), 24 ips degraded (goodput 0.947), 32 ips degraded (p90 ~2000 ms) → boundary converging ~16–24 ips.
- `calib_vnext` relaunched (background, PID 589307).

### Calibration reached the boundary; warm-up fix for scale-up 504
- The run completed **two generations** (VU resize 200→449) and converged the initial boundary: **healthy 18 ips / degraded 20 ips** (g2: 18 p90 140–141 ms goodput 0.99; 20 mixed p90 178–292 ms; 24 p90 443–644 ms; 32 p90 1609–5424 ms).
- Crashed only at the first intervention: after scaling `ts-travel-service` 1→2, the strict preflight `trips/left` hit a **cold-start 504** (new pod JIT/connection warmup).
- Fix: added a bounded `warmup_gateway()` to `calibrate.py` (retries `trips/left` up to 12×5 s until 200) after apply+settle, **before** the strict preflight — `experiment.py` stays strict; if the path never returns 200 the preflight still fails. Verified `warmup -> True`.
- Failed dir preserved: `calib_vnext_FAILED_warmup`.
- `calib_vnext` relaunched (background, PID 535923).

### Loadgen-side k6 range collector (Phase 4 fix)
- k6 1.6.0 flushes custom counters only at run end → k6_lab_* absent during the run. Implemented `/tmp/opencode/k6_collector.py` (pure-python Prometheus remote-write: protobuf + raw snappy) that reads `measurement_samples.json.gz` and pushes `k6_lab_*` every 5 s. Verified: pushed k6_lab_attempted_total=1200 etc. to Mimir (experiment=rw_run10).
- Integrated into `experiment.py` run_k6 (starts collector when `K6_COLLECTOR` env set, waits after).
- Edge_latency: +Inf filter reduced NaN; remaining is Beyla histogram gap.

## 2026-11-26 — Acceptance audit patch + retrospective audit (calib_vnext finished)
- `calib_vnext` (PID 716275) finished: g1 16 ips healthy / 32 ips degraded; g2 16 ips healthy then a transient `application_throttling` stale-source gap (probe 006). Replicas restored to base (all match), no HPA/controllers, no leftover procs. Marked provisional.
- **Acceptance patch applied to live tree**: `load_testing_acceptance_audit.patch` (SHA 76e6cc…e1a). Backup `/tmp/opencode/pre_acceptance_backup.tgz`. **31/31 tests pass**, compileall OK, seed v3 PASS, seed v4 109/109 (legacy stale-hash guard separate, not claimed resolved).
- **Retrospective auth audit** (live `auth_reconcile.py`) on calib_vnext + FAILED_warmup: all initial probes `delivery=True schedule=True complete=True`; only `014_g2_expanded0_intervention` invalid (crashed). Stored `/users/younes02/audit_results/retrospective_auth_audit_all.json`.
- **Raw telemetry coverage audit**: node_exporter(loadgen) max gap 20 s; cfs/kube clean 5 s → 30 s max_over_time + 90 s max-age + [95s:5s] age subquery tolerate it. Stored `raw_telemetry_coverage.txt`.
- **Semantic state hashing**: `state_check.sh` extended from PK-only (12 tables) to PK + deterministic non-secret semantic fields (route/station/trip/train/price/contact/order/user identity; 21 tables), excluding passwords/PII/volatile timestamps. Stable hash `16f9fd36…`.
- Site artifacts + patch hashes persisted in `/users/younes02/audit_results/`.
- **F4 auth calibration running** (isolated, cluster free; PID 773869).

### F4 worker sizing
- First F4 attempt (8 workers) failed at rate 4/s: 88 `dropped_concurrency` (p95 3.16 s) — a generator worker limit, not a server boundary (rates 0.25–2 all clean: 30/120/240 success, p95 400/308 ms).
- Fix: `auth_probe_config.json` workers 8→32 (safe on 40 cores); preserved `auth_calib_FAILED_workers8`. Rerun PID 777672.

### F4 capacity result (auth_calibrate)
- Healthy auth rate **2/s** (p95 1243 ms, 100% success; rates 0.25/0.5/1/2 all clean). Right-censored (rate 4/s saturates: p95 13.9 s, drops — server boundary, preserved `auth_calib_FAILED_rate4`).
- Settings: prepare_rate 1.0/s, prepare_concurrency 2, est. prepare 601 s (600 sessions). `requires_session_aging_validation:false` (601+60+120+2700=3481<3600). `f4_pass:false` (capacity alone ≠ F4).
- JWT TTL 3600 s > renew_period 2700 s (renews 15 min before expiry).
- `calibration_final.json` auth aligned to F4 (prepare_rate 1, concurrency 2, session_count 600, vus 200).
- **F4 lifecycle test running** (PID 783713): 200 established + 50 new-login, production period 2700 s, recovery 60/180 s, one full cycle (~50 min).

## 2026-11-26 — cluster-repo fixes (user-requested, before F4–F8)
- Applied `k8s-cluster-setup-fixes.patch` (SHA 6cc68f0c…) on HEAD 7615859; `git diff --check` clean.
- **Phase 0 validation**: `tests/static_validate.py` PASS (41 YAML, 13 templates, no NodePort, 11 dashboards, fail-closed probes, resources preserved); `unittest` exit 0 (FAIL lines are expected negatives); `test_pinned_quickstart.py` PASS (46 Deployments, 27 DB secrets, original resources, worker placement, no NodePort). Committed/pushed `afa95b0`.
- **Phase 1 live audit**: resources preserved (100m/500m, 300Mi/2000Mi; UI 50m/500m, 100Mi/500Mi), no app pods on masters, 2 standalone MySQL (nacosdb-mysql, ts-mysql), Nacos 3 replicas ClusterIP+gRPC, Envoy LoadBalancer VIP 10.10.1.50. **Fixed live gap**: converted `ts-gateway-service` (30467) and `ts-ui-dashboard` (32677) NodePort→ClusterIP; no app/nacos NodePort remains; gateway/login/trips 200.
- Remaining cluster-repo Phases 2–4 (load-testing investigation, observability validation, live execution) are large and overlap F4–F8; continuing alongside.

## 2026-11-26 — F4 contract correction
- **Stopped renewal-only F5** (PID 899312: new_login_accounts=0, login_rate=0) → PROVISIONAL_DIAGNOSTIC, replicas restored/verified (all match base), no controllers.
- **Applied `load_testing_f4_contract.patch`** (SHA 0c5c71…e80): **40/40 tests pass**, compileall OK, bash -n OK. Backup `/tmp/opencode/pre_f4contract_backup.tgz`.
- **72 unaccounted F4 events explained**: my lifecycle script's wait deadline (`t0+duration+30`) ignored the ~200 s prepare, so `begin()` ran 2647.5 s not 2820 s (12 renewals + 34 logins + 26 recovery = 72). Test-harness bug, not framework/auth. Final lifecycle uses `experiment.py` (phase-aware).
- **Final auth contract** (validate_auth_contract PASS): session_count 500, new_login_accounts 100 (disjoint), login_rate 0.2/s, renew_period 2700, recovery [60,180], vus 200 (max 500), seeds 600. Same contract for F4/F5–F8.
- **Telemetry policy corrected** (17 checks): broker=loadgen Python host (RabbitMQ kept as separate shared-dependency), cluster per-node (8 nodes, max CPU/min-avail-mem/max-rx), availability minima, `max_over_time` smoothing. Validated on real probe (all true). Stored in audit_results.
- **Adapters wired**: controller_check → `site_controller_inventory.py` (inventory_complete true, no controllers); auth evidence → new strict `auth_interval_evidence.py`.
- **Final F4 lifecycle running** via `experiment.py` (PID 983845): 500 established + 100 extra, 2880 s, strict preflight.

### F4 PASS (final contract)
- `experiment.py` 48 min, 5759 iters @2 ips, 0 failed, p90 94 ms, goodput 0.9986, 0 drops, 0 broker errors.
- `auth_reconcile`: delivery+schedule True, **2136/2136 events accounted** (72-gap resolved), 535 renewals + 576 new logins success.
- `probe_evidence`: tel/gen/hr/rep all True. `f4_acceptance`: **lifecycle_verified True, issues []**, 501/501 identities renewed, duration 2880/2880.
- Artifacts stored `/users/younes02/audit_results/f4_*`.
- **F5 launched with final contract** (`calibration_final.json` → `/tmp/opencode/calib_final2`): 500+100, login_rate 0.2, recovery [60,180], 200 ms criteria, start 24.

### F4 lifecycle PASS
- `prepared_ready:true` (201/201 initial success = 200 users + admin); **198 renewals success** over the actual 2700 s cycle; **530 new_login success** (independent traffic); 377 `renewal_recovery/skipped_already_renewed` (slots fired, already renewed → correctly skipped); **0 drops, 0 failures**. Stored `/users/younes02/audit_results/f4_lifecycle_summary.json`.
- F4 evidence: capacity (healthy 2/s) + lifecycle (renewals/new-login/recovery/token availability) + generator headroom (no drops). Note: no actual renewal failure occurred, so failed-renewal recovery was exercised as accounted skips, not a forced failure.
- Cluster at base, gateway 200, no leftover procs.
- **Final patched F5 calibration launched** (`calibration_final.json` → `/tmp/opencode/calib_final`): confirm_degraded_rate, per-probe auth_reconciliation, semantic warmup, semantic state, 200 ms criteria.

### F5 confirm_degraded_rate fix
- First final-F5 attempt failed: the 16-ips boundary is **mixed** (one probe p90 291 ms fail, repeat p90 92 ms pass); `confirm_degraded_rate` re-probed 16 and both passed → no reproducibly-degraded rate. The search never tested a clearly-degraded rate above the boundary.
- Fix: `start_ips` 16→24 (24 is consistently degraded: p90 443–644 ms), so the search brackets healthy ~15–18 and confirms 24 as the intervention rate. Preserved `calib_final_FAILED_mixed16`. Rerun PID 899308.