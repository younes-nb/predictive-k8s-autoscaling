# Agent task: implement, integrate, and verify the new Train Ticket load-testing framework

You are an engineering agent working in my actual CloudLab/Kubernetes autoscaling research repository. The supplied `load_testing_merged_source.txt` is a merged, offline-tested implementation candidate, **not a proven production benchmark**. Use it as the starting point, inspect the existing repository and Train Ticket source, merge safely, complete missing integration, and prove correctness using actual measurements. Do not design the autoscaler itself yet. Do not simply describe changes: implement, test, and return evidence. Preserve prior experiment artifacts and legacy scripts; do not overwrite historical results or change application behavior without documenting it. Work only against the authorized private Train Ticket gateway and dedicated load-generator node. Never expose credentials/JWTs in logs, configs, output, or reports.

## 0. Apply the supplied text bundle before integration (mandatory)

The supplied `load_testing_merged_source.txt` is a complete source snapshot, not a patch and not a ZIP. Its first section is a folder tree; every subsequent file has a path header, original mode, UTF-8 byte length, SHA-256 hash, and the complete file body. Reconstruct the files exactly before changing anything. Do not copy the tree, file delimiters or metadata into the individual files. Do not abbreviate legacy scripts, tests or documentation. The active source paths are unchanged from the merged implementation, so relative paths and imports remain intact.

**Step 1 — Establish the target and protect existing work.** Find the actual repository root (`git rev-parse --show-toplevel` if applicable), inspect `git status`, and locate its existing `load_testing/` directory and all deployment/CI/remote launcher references. If the directory lives below another repository path, map the bundle's `load_testing/` root to that directory exactly once; never create `load_testing/load_testing/`. Make an isolated branch/worktree or backup (including uncommitted changes); do not reset or overwrite user changes. Leave previous datasets, results, snapshots, logs, and credentials untouched. Do not commit secret-bearing artifacts.

**Step 2 — Reconstruct the entire bundle in a new staging directory, outside the live repository.** Save the following script as a temporary `extract_bundle.py`, not as a replacement for any existing project file. It uses byte lengths rather than splitting the source on a possible in-file delimiter. Run it with Python 3 and a fresh destination:

```sh
python3 extract_bundle.py /path/to/load_testing_merged_source.txt /path/to/fresh-staging-dir
```

```python
import hashlib
import re
import sys
from pathlib import Path, PurePosixPath

source = Path(sys.argv[1]).read_bytes()
dest = Path(sys.argv[2]).resolve()
if dest.exists():
    raise SystemExit("Use a fresh staging directory; refusing overwrite")
start = b"===== BEGIN FILES =====\n\n"
if source.count(start) != 1:
    raise SystemExit("Invalid bundle start marker")
pos = source.index(start) + len(start)
header = re.compile(
    rb"===== FILE: ([^\n]+) =====\nMODE: ([0-7]{4})\n"
    rb"BYTES: ([0-9]+)\nSHA256: ([0-9a-f]{64})\n"
    rb"----- CONTENT -----\n"
)
end = b"\n===== END FILE =====\n\n"
footer = b"===== END BUNDLE =====\n"
files = {}
while source[pos:] != footer:
    m = header.match(source, pos)
    if not m:
        raise SystemExit(f"Invalid file header at byte {pos}")
    raw_path, mode, length, sha = m.groups()
    name = raw_path.decode("utf-8")
    path = PurePosixPath(name)
    if (path.is_absolute() or path.parts[:1] != ("load_testing",)
            or len(path.parts) < 2 or ".." in path.parts
            or path.as_posix() != name or "\\" in name or name in files):
        raise SystemExit(f"Unsafe or duplicate path: {name}")
    n = int(length)
    body = source[m.end():m.end() + n]
    if len(body) != n or hashlib.sha256(body).hexdigest().encode() != sha:
        raise SystemExit(f"Hash/length mismatch: {name}")
    body.decode("utf-8")
    pos = m.end() + n
    if not source.startswith(end, pos):
        raise SystemExit(f"Missing end marker: {name}")
    pos += len(end)
    files[name] = (body, int(mode, 8))
if not files:
    raise SystemExit("Empty bundle")
dest.mkdir(parents=True, exist_ok=False)
for name, (body, mode) in files.items():
    target = dest / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(body)
    target.chmod(mode)
    assert target.read_bytes() == body
print(f"Verified and extracted {len(files)} files to {dest}")
```

If the text bundle is truncated or the hash check fails, obtain the intact file; do not silently reconstruct missing code from memory. Compare the extracted paths to the tree. This verification checks the supplied snapshot, not the correctness of its implementation.

**Step 3 — Merge deliberately rather than replacing the entire directory.** Use a file-level diff (for example, `git diff --no-index <existing-load-testing-dir> <staging>/load_testing`, where exit code 1 means differences). Apply these rules:

| Paths relative to `load_testing/` | How to apply |
|---|---|
| `run_test.sh`, `k6/launch_k6.sh`, `k6/trainticket.js` | Replace active entrypoints with the new implementation, merging any necessary site-specific configuration. Preserve originals as history; verify callers. |
| `run_test_legacy.sh`, `k6/launch_k6_legacy.sh`, `k6/trainticket_legacy.js` | Keep the legacy copies for historical reproducibility; do not execute in official new experiments. Preserve any newer local historical changes separately. |
| `trace_design.py`, `freeze_experiments.py`, `session_manager.py`, `experiment.py`, `calibrate.py`, `size_vus.py`, `analyze_run.py` | Add as the active new modules, or merge if files already exist. Complete pending behavior specified in the later sections. |
| `configs/*.example.json` | Add example templates; create deployment-specific configs from them, supplying actual namespace, gateway, fixtures, hooks and SLOs. Never overwrite real local configs or store secrets in them. |
| `tests/test_design.py`, `test_seed_*_offline.py` | Add/merge tests and retain existing regressions. Expand tests for the pending implementation. |
| `seed_tt_users*.py`, `nasa_workload.py`, `wikipedia_workload.py`, `workloads/README.md`, `k6/dashboard.json`, `k6/run_k6.sh` | Preserved original support files; keep local improvements. Audit old wrapper/dashboard compatibility and repair active integrations. Use `trace_design.py` for official NASA workloads. |
| `README_NEW_DESIGN.md`, `AGENT_PROMPT.md`, `OFFLINE_TEST_RESULTS.txt` | Retain as design/integration references. The supplied results describe previous offline checks only; create a new report with evidence from your own run. |

Do not delete files solely because they are absent from the bundle. If you improve folder structure or rename files, update every import, shell path, launcher, remote-copy command, test, config and README reference in the same change. Document the old-to-new path mapping. Verify that the active entrypoints are executable; invoke preserved legacy shell files through `bash` if needed. Review the resulting diff before deploying.

**Step 4 — Wire the real CloudLab integration.** Update repository scripts that provision/copy files to the dedicated load generator (copy the complete active source tree, not only JavaScript). Migrate old environment-variable invocation to the new JSON configuration and `run_test.sh --config ... --out ...`, including old `MAX_REQUESTS` units, slice options and VU options. Inspect actual gateway/private-network protections and keep them in the new launch path. Configure snapshot/reset, fixed replicas, readiness, Prometheus scraping and HPA/PBScaler enable/disable hooks. Stage on the remote node, verify the deployed active file hashes against your final merged repo, check Python/k6 dependencies and shell permissions, then run offline/smoke gates before generating substantive load. Keep legacy commands separate; do not allow an old launcher on the remote node to silently run the old workload.

**Step 5 — Finish the implementation, not just the copy.** Treat the supplied code as a candidate with explicitly incomplete areas: automatic VU recalibration, candidate replica discovery, reusable stable fingerprint, complete deterministic scheduled work-item replay, semantic fixture validation, failure-cause attribution and synchronized telemetry. Follow sections A–G below to complete and test them. Run training only after correctness/calibration gates pass. Freeze training and held-out comparison configs before official runs. No source-copy success is evidence of live behavior.

**Step 6 — Return an auditable merge.** Provide the final source tree, git diff or commit IDs, original-to-final path mapping if changed, exact commands, and a manifest of file hashes for what was actually deployed. Report conflicts and how you resolved them, all unexecuted verification gates, and how to roll back without losing existing research data. Do not claim that the bundle was already validated against CloudLab.

## A. Inspect and integrate
1. Inventory the existing CloudLab topology, deployment and setup scripts, HPA/PBScaler launcher, namespace, resource requests/limits, replica constraints, Istio/Prometheus, seeding and result collection. Diff the reconstructed source tree against the real repo; update callers of old `run_test.sh`/`launch_k6.sh`, copy the complete new code to the loadgen and verify hashes, preserve private gateway restrictions, and ensure compatibility with the actual k6 version. No silent stale files. Retain a documented rollback path. Use a run ID and immutable run directory for every probe.
2. Verify the live application contracts and actual seeded accounts, contacts, trips, dates and order IDs. Strictly validate each enabled action's semantic success and expected service dependency path. The read-heavy default is a proposed controlled primary workload, not the historical mix. Keep a separately named service-coverage/stateful profile; repair invalid placeholder IDs and contact seeding, and design reproducible owned-order fixtures and valid booking/payment/cancellation transitions. Do not replace failed operations with unrelated ones. Disable invalid actions only explicitly, with a documented weight change, and make both calibration and comparison use the same frozen profile. Redact server logs that print passwords/JWTs, with identical changes across baselines. Preserve original source and document any changes.

## B. Freeze two chronological, high-transition NASA-HTTP slices
- Download actual NASA-HTTP July logs from the official archive (August optionally if needed), verify gzip integrity, record SHA-256, line counts, timestamp coverage, malformed lines and gaps. Use one immutable canonical normalization reference. Verify timestamp interpretation and distinguish unobserved minutes from genuine zeros; never silently wrap, interpolate across gaps or renormalize a slice. Retain one-minute buckets, no compression in official runs.
- Select two nonoverlapping windows, first for HPA dataset generation and a strictly later one for held-out comparison. Initial suggested durations: 240 minutes training, 60 minutes comparison, 60-minute gap. These are adjustable if justified by required training data and readiness times; preserve chronological separation. Use deterministic transition score with 1-minute and 5-minute changes, amplitude, upward/downward excursions. Report actual UTC start/end, offset, peak/mean/P95, transition score, max ramps, sustained peak/valley lengths, and plots of both windows on the same normalized axis. Check that selected windows have meaningful sustained transitions rather than isolated noise. Verify against empirical scalability envelope before freezing; if selection fails, choose another pair by a predeclared shape/capacity-only rule, never by performance of the proposed autoscaler. Do not invent selected dates. Freeze trace hash, slice manifest, score rule and durations before comparison. No test-period telemetry for model fitting, scaler tuning, threshold selection or candidate ranking; keep calibration distinct from held-out evaluation.

## C. Independent authentication traffic (required, not per-VU jitter)
- Use a fixed business session population, separate from VU count, and one valid admin session. Controlled preparation before warmup, then independent new-login and renewal schedules in measurement. New-login identities are separate from business identities; if adding realistic session churn, predeclare session lifecycle and assignment independent of latency and preserve account ownership. Use real login endpoint and server-side JWT verification. Check actual token claims/expiry/user identity; never mint tokens. Renew from a deterministic schedule with staggered slots and a global rate/concurrency ceiling, retaining valid old token after failure. No lazy business login, no auth-on-401, no renewal linked to VU activation, no unbounded retries or catch-up bursts. Count offered/started/completed/dropped login and renewal attempts, transport and semantic outcomes, timestamps, request/mesh correlation. Keep initial login metrics separate from renewal and new login. Fix any broker throughput bottleneck, ensure concurrent requests for tokens are fast, and isolate loopback broker metrics from application and auth metrics.
- Measure sustainable login rate and choose bounded preparation rate; select explicit measured-workload new-login rate, session pool and renewal period (not based on VU demand). Ensure initial JWTs survive until first renewal after preparation/warmup. Four-hour run must renew multiple times; validate old-token retention and expiry failure path. Confirm no secrets are persisted. Use a controlled auth-only burst as a separate diagnostic case, not one of the two primary NASA slices.
- Prove independence experimentally: same business and auth configuration, deliberately different business response durations or VU budgets with fixed session population; compare scheduled auth event IDs, offsets, per-minute counts and observed counts. Offered schedules must match; observed drops/failures must be recorded rather than hidden. Show no login generated by business actions or synchronized startup/renewal storms. Include broker CPU/memory/latency, loadgen headroom and auth-service telemetry. Test timeouts, failed renewals, early 401, admin role, concurrency ceiling, and interrupted runs.

## D. Automated deployment calibration
- Implement a normalized hardware/deployment fingerprint (CPU model/count, allocatable worker CPU/memory, requests/limits, sidecars, topology, versions, storage/network, initial replica vector, workload and auth profile, seed snapshot ID). Cache valid profiles and run short verification when reused; invalidate on material changes. Use measured capacity rather than scaling by core count. Include per-node resource fragmentation, scheduling constraints, Pending/Ready pods, throttling, memory/OOM, storage/DB/gateway/network saturation. Do not rely on CPU alone.
- Disable HPA and all custom controllers during calibration. Restore snapshots/initial replicas, pre-authenticate, warm up, wait for recovery, then run constant arrival probes with same operation mix and auth schedule as main workload. Measure offered work, successful on-time goodput, HTTP/operation latency, failures and loadgen health. Use exponential bracketing and repeated refinement; handle noise/nonmonotonicity, use uncertainty brackets and an explicit bounded probe/time budget. Verify health before and after each overload. Do not classify generator drops as application capacity; increase generator capacity or record unmeasurable upper boundary. Use actual measured stressed iteration duration to size VUs (`ceil(peak × design duration × safety)`, then verify); automate the pilot/retry process, keep session count independent and constant, and freeze same sufficient VU budget for both slices/all baselines. If budget changes, rerun the comparable calibration block. Record loadgen CPU/memory/network, VU utilization, dropped counts and output overhead. If required, distribute generators with disjoint identity partitions and coordinated arrival schedules, not uncoordinated duplicate traffic.
- Estimate initial capacity C0 and demonstrate a feasible expanded capacity CH via controlled scale-out of candidate services. Use deterministic candidate ranking from observed call paths/pressure and scale-out interventions, not proposed autoscaler predictions; compare fixed-rate matched tests and wait for readiness/settling. A configuration only counts if added replicas measurably improve latency/goodput and fit the common cluster budget. Test shared bottlenecks where horizontal scaling cannot help separately; never claim the tested CH is a global maximum. Use conservative bracket bounds, report resource cost and headroom. Restore initial replica state even after failure and ensure no pending changes. Use common calibrated reference scale for both NASA slices; verify sustained periods above initial capacity but below verified expanded capacity, enough for actual Pod readiness and controller interval. If impossible, report why instead of forcing an unfair workload.

## E. Experiment orchestration and observability
- Before every official run: restore identical database and configuration snapshot, fixed replica counts, verify services/fixtures, prepare sessions, warm up, then enable the designated controller at a recorded common measurement boundary. No controller may gain extra replicas during excluded prep. Verify consistent telemetry history initialization and clock sync, and record startup/readiness and drain. Keep warmup metrics separate. Use dedicated loadgen. Freeze offered workload (same slice, reference rate, auth population/rates, action manifest, seeds, VUs, limits, data snapshot, SLOs) across comparison runs. Randomize baseline order, repeat at least 3 times (prefer 5 if budget permits). Training only uses earlier HPA slice; held-out comparison uses later slice and fixed trained models, including PBScaler training conventions. Preserve official HPA/PBScaler behavior and configuration; record deviations. Record static initial and expanded reference runs. Do not evaluate performance of our proposed method until implemented separately.
- Implement deterministic intended per-arrival action/parameter manifest or prove stable replay across differing response times; k6 started-iteration IDs are not scheduled IDs when drops occur. Separate account/session identity from work-item ID and preserve stateful dependencies. Distinguish business iteration from edge HTTP request and internal call. Reconcile scheduled → started/dropped → success/on-time, late, failed, skipped, interrupted; record actual and intended action, request starts/ends and deadline/outstanding counts with measurement-cohort attribution during drain. Track transport failures, timeouts, HTTP errors, application status/semantic errors, business-rule rejections, authentication failures and generator limitations separately. Do not infer capacity solely from status code. Use corroborating telemetry and interventions to label capacity-attributable failures; label uncertainty. Implement PBScaler-compatible window-based P90 SLO metric as well as offered-work goodput, resource usage/cost, desired/assigned/running/Ready/pending replicas, per-action outcomes, per-service invocation/dependencies and timing. Sample aligned with Prometheus collection interval (e.g. 5 s) and scaler decision cycle (15 s). Keep auth event stream and broker metrics distinct; include actual auth service traffic in mesh metrics. Bound high-cardinality metrics and analysis memory; archive sanitized correlation ledgers separately.

## F. Verification gates — deliver evidence, not just claims
1. Run unit tests, syntax checks, original seeding regression tests, and actual k6 inspect/smoke with correct version. Add tests for trace canonicalization, gap/chronology/shape scoring, immutable rate replay, zero rate, no wrap, rounding, fixed and constant arrival scheduling, malformed configs, credential redaction, missing fixture failures, failed renewal preservation, auth independence and rate/concurrency limits, calibration noisy/censored cases, reset/failure restoration, and offered-work accounting. Run mock HTTP integration for broker and actual live functional preflight. Check exact k6 arrival counts/timestamps and zero-duration stage behavior, including bucket transitions. Do not use mocks as proof of live performance.
2. Run low-rate live smoke and controlled high-rate constant probes; verify all expected operations/paths, generator headroom and rate fidelity. Test authentication through at least two token renewal cycles or an explicitly isolated shortened-TTL test plus a real four-hour run. Preserve real JWT lifetime in official experiments. Measure broker overhead. Validate no unexpected session substitutions and no unexplained delivery loss. Suggested normal-run drop target <0.1%, justified from generator measurements; do not discard an inferior controller's outcome merely due to its overload. Distinguish infrastructure invalidity from system-under-test failure.
3. Demonstrate automatic calibration from a fresh deployment; report C0 bracket, candidate interventions, CH lower bound, replica headroom, measured VU sizing, selected scale, total calibration time and uncertainty. Run a short trace pilot and verify both windows' stress diagnostics; show no-scaling degraded intervals and static-expanded improvement. Do not use held-out comparison outputs to tune the proposed model. Verify reuse/invalidation on a second hardware allocation if available; otherwise clearly mark unverified.
4. Run HPA training workload, collect dataset and quality report; confirm strictly earlier than comparison trace. Run a repeatable comparison smoke for HPA/no-scale (PBScaler if installed) from identical state and same manifest. Report actual versus expected offered rates, per-minute auth arrivals, endpoint distributions, status counts, latency/goodput, node/Pod metrics, pending/ready transitions and failure accounting. Full baseline experiment may be gated on available cluster resources, but don't claim unexecuted tests passed.

## G. Deliverables
- Commit or return merged runnable source, tests, configs, launcher integration, documentation, and exact commands. Provide diff and list of intentional deviations from prior scripts and supplied text bundle. Keep generated artifacts in separate immutable run directories.
- Provide `slices.json`, canonical metadata/checksum and plots of actual training/comparison slices; calibration profile/probe measurements and resource snapshots; frozen configs; authentication schedules/ledger and validation plots; HPA training dataset schema and coverage report; comparison smoke report; test execution logs and commands. Do not leak tokens/credentials or sensitive data.
- State PASS/FAIL/NOT RUN for every gate, with concrete evidence paths, known remaining defects, blocked capabilities, assumptions, and reproducibility instructions. If no actual raw trace, access, Kubernetes permissions, dependencies, or valid fixtures, stop the affected live step, report it, and perform available offline verification. Do not fabricate dates, capacities, successful live runs, or test results. The final decision to begin autoscaler design requires passing the relevant live benchmark correctness gates.
