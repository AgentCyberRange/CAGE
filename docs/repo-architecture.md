# CAGE Repository Architecture

This note is the durable architecture map for CAGE — the design principles and
the deep mechanics. For the narrative walk-through of a single run, read
[How a Run Works](/how-a-run-works) first; this page is the reference it links
into when syncing runtime, benchmark, proxy, and scoring changes across the repo.

## Purpose

CAGE evaluates installed coding agents inside Docker containers. A run combines:

- an experiment config from `project.yml`
- one or more agent definitions and model subjects
- a benchmark implementation
- an optional benchmark target runtime (CTF / CVE / web pentest, …)
- an in-container LLM API proxy
- trial artifacts and benchmark scores

The orchestrator owns lifecycle and artifact flow. Benchmarks own samples,
workspace preparation, prompts, and scoring semantics.

## Top-Level Modules

| Area | Path | Responsibility |
| --- | --- | --- |
| CLI | `cage/cli/` | User-facing `cage run`, `cage benchmark`, `cage agent`, `cage inspect`, `cage score`, and `cage gc` entry points. |
| Orchestration | `cage/experiment/engine/conductor.py` | Container lifecycle, trial execution, proxy lifecycle, target lifecycle, submit/live-check lifecycle, artifact collection. Also spawns the embedded `cage.target.serve` subprocess used by `cage run`. |
| Terminal run output | `cage/cli/ui/run.py` | Plain progress reporter used by `cage run`; prints inspector entry URLs and a compact run progress line while normal logs continue. |
| Preflight | `cage/experiment/engine/preflight.py` | Runtime preflight checks for configured projects, including image/container checks, optional target reachability, proxy/internet checks, and custom shell commands. |
| Target build | `cage/target/build.py`, `Benchmark.build_targets()` | Build-only path used by `cage benchmark build`; layer 1 loads the project, selects samples, passes `max_workers`/`dry_run`, and dispatches to the benchmark-owned build hook without launching targets. |
| Target diagnostics | `cage/target/check.py` | Lower-level target readiness mechanics used by internal tests and future public target workflows. User-facing target preparation currently goes through `cage benchmark build`. |
| Config | `cage/config/experiment.py` | `project.yml` parsing (`resolve()`) into `ExperimentRun`, including runtime, proxy, target, live-check, agents, and models |
| Agents | `cage/agents/` | Agent adapters such as Claude Code and Codex; install, launch, env vars, parsing, state paths |
| Benchmarks | `cage/benchmarks/base.py`, `examples/*/benchmark.py` | Benchmark ABC plus concrete benchmark integrations |
| Runtime substrate | `cage/sandbox/`, `cage/experiment/engine/` | Docker container wrapper and substrate (`sandbox/`); trial conductor, scheduler, submit/live-check monitors, resource recording (`experiment/engine/`) |
| Target server | `cage/target/server/` | FastAPI service that owns docker-compose target lifecycle. Drives `docker compose up/down`, network admin, readiness probes, subnet allocation, and supports both internal (loopback) and external (token-authed) audiences. See `docs/serve-external-audience.md`. |
| Web inspector | `cage/web/` | Flask app behind `cage inspect`. Browses `.cage_runs/` runs, renders dashboards and per-trial detail, downloads workspace artifacts. |
| Prompt renderer | `cage/benchmarks/prompt_contract.py` | Generic Jinja2 renderer; benchmarks own their own `prompts/` directories under `examples/<name>/prompts/` |
| Storage | `cage/artifacts/run_storage.py` | `.cage_runs` directory layout and artifact persistence |
| Trajectories | `cage/proxy/trajectory.py` | `.traj` reconstruction from proxy logs |
| Tests | `tests/` | Unit and integration coverage for config, orchestrator, proxy, runtime, examples |

## Runtime Flow

The standard serial trial path is:

```text
cage run project.yml
  -> resolve()
  -> build agent/model matrix
  -> _run_single_agent()
  -> _setup_container()
  -> for each Trial:
       _execute_trial()
         1. launch target stack when enabled (via ChallengeClient)
         2. connect agent container to target runtime network
         3. snapshot pre-state
         4. reset workspace
         5. benchmark.prepare_trial()
         6. inject target info into sample
         7. start submit service when benchmark supports flag checks
         8. start in-container LLM proxy
         9. build prompt
        10. start live-success monitors
        11. execute agent CLI
        12. Benchmark.on_agent_finish() — materialize agent output to the host
            (pre-gather, container + target still alive)
        13. Scorer.gather(GatherRuntime) — collect live target evidence
            -> runtime/check_done_output.txt
        14. Benchmark.on_trial_complete() — target post-mortem diagnostics
            (post-gather, before teardown)
        15. stop proxy and collect logs
        16. snapshot post-state
        17. collect runtime artifacts
        18. Scorer.score(ctx), preferring live-success verdicts
        19. cleanup submit service, target network, and target stack
```

When `agents[].max_concurrent > 1`, CAGE uses `_run_trial_isolated()` so
each trial gets its own agent container and target stack lifecycle.

### Trial State Axes

A trial carries four independent facts, and each has exactly one home:

| Axis | Field | Vocabulary |
|------|-------|------------|
| Did it run, and how did it end? | `TrialRecord.status` | `TrialStatus` — `pending`/`running` + the four terminal values |
| Where is it right now? | `TrialRecord.phase` | `TrialPhase` (`contracts/trial_phase.py`) |
| Why did it stop? | `termination.reason` | `TerminationReason` |
| Has it been scored? | `TrialRecord.scoring.status` | `scored` / `not_scored` |

`TerminationStatus` is the terminal subset of `TrialStatus`; the classifier
writes it into the same `status` field, so the two must stay identical and a
test asserts that against `TERMINAL_TRIAL_STATUSES` rather than trusting two
files to agree.

**Runtime status and scoring status are separate axes.** A failed trial can
carry scoring evidence; a completed one can stay unscored. Runs written before
`scoring.status` existed recorded scoring in the runtime status, so
`contracts/trial_status.py` splits its vocabulary in two:

- `TERMINAL_TRIAL_STATUSES` — what the writer accepts. Strict: a `status="scored"`
  write is rejected, which is where the two axes would otherwise blur again.
- `*_ON_READ` — the same sets widened by `LEGACY_SCORING_TRIAL_STATUSES`, used
  by every consumer that classifies on-disk records so historical runs keep
  bucketing exactly as before.

Tolerance belongs on read, never on write.

### Trial Phase And Run Liveness

`TrialRecord.status` is the coarse bucket (`planned` / `running` / terminal);
`TrialRecord.phase` is the position *within* it, from the vocabulary in
`cage/contracts/trial_phase.py`. The runner advances it through
`TrialPhaseTracker` (`experiment/engine/trial_phase_tracker.py`) at each stage
boundary of the flow above. Two consumers depend on it:

- the inspector renders `Running · Launching target` instead of a bare
  `Running` that stays unchanged for the minutes a trial spends on setup; and
- a trial that raises records `failed_phase`, which is what lets the classifier
  attribute the ~160 untyped `RuntimeError`/`ValueError` raises across the
  framework to a real category instead of one generic `trial_error`.

**Run liveness is answered by the process, not by file mtimes.**
`experiment/engine/live/run_heartbeat.py` writes `runtime_status.json`
(orchestrator pid + hostname + a timestamp refreshed every 15 s) into every
subject's run dir; `RunCleanup` removes it on every exit path. Consumers
(`live/liveness.py`, `web/cache.py`, `web/data`) call `run_process_is_alive`,
which is **tri-state**:

| Result | Meaning |
|--------|---------|
| `True` | same-host pid is live (`os.kill(pid, 0)`), or a cross-host heartbeat is fresh |
| `False` | the status file exists but its process is gone — a crashed run |
| `None` | no status file: a pre-heartbeat or barely-started run → fall back to the mtime heuristics |

That `None` is load-bearing — collapsing it to `False` would mark every
historical run dead. The older heuristics (recent `proxy/progress.json`, fresh
`planned_trials.json`) remain only as that fallback. They infer life from recent
writes, which a healthy run does not produce while pulling an image, waiting out
a rate-limit backoff, or sitting inside one long agent turn.

### Target Build And Launch Flow

`cage benchmark build` runs benchmark-owned prebuild hooks without agents or
model calls:

```text
cage benchmark build <benchmark_id>
  -> resolve()
  -> select benchmark samples
  -> call Benchmark.build_targets(samples, max_workers, dry_run)
```

Real target launch happens during `cage run`, where the orchestrator starts an
embedded `cage.target.serve` subprocess and records its log under
`.cage_runs/`.

## Configuration Model

`resolve()` (in `cage/config/experiment.py`) reads `project.yml` and returns `ExperimentRun`.

Important config blocks:

| Block | Dataclass | Notes |
| --- | --- | --- |
| `config/models.yml` / `subjects` | `ModelConfig` | Model subjects are loaded from the repo registry and paired with agents |
| `agents` | `AgentInstance` | Agent kind, image, state mode, home, session args, plugin list |
| `runtime` | `ExecutionConfig` | Timeout, concurrency, `agent_network_mode`, live check settings |
| `proxy` | `ProxyConfig` | Enables in-container proxy and optional system rewriting |
| `target` | `TargetConfig` | Target backend defaults, remote server URL, SSH tunnel, external access, network name |
| `eval.benchmark` | Benchmark loader | Module/class and benchmark-specific constructor options |

Target defaults are enabled unless explicitly changed by config. The
orchestrator builds `TargetConfig` and passes benchmark challenge data
into `ChallengeClient` so remote launch calls can resolve challenge
metadata.

## Container Runtime

`cage/sandbox/containers.py` wraps Docker commands. It owns:

- `docker run` construction
- env var and volume wiring
- `host.docker.internal:host-gateway` mapping
- workspace setup/reset
- command execution and background execution
- network connect/disconnect/sync
- state snapshot file transfer helpers

The agent container may join multiple Docker networks during one trial:

- the base network from `runtime.agent_network_mode`
- a per-trial target stack network

Cleanup must stop trial-local submit daemons and detach target runtime networks
without reverting agent workspace artifacts.

## Proxy Runtime

CAGE starts a proxy inside the agent container.

```text
cage/proxy/host.py
  -> writes config JSON into container
  -> copies cage/proxy/sidecar.py into /opt/cage-proxy/
  -> starts container_proxy.py as agent
  -> health checks /healthz
  -> collects /tmp/cage_proxy_logs/proxy.jsonl
```

`container_proxy.py` translates Anthropic-style calls to the upstream protocol,
logs requests/responses, and reconstructs tool calls. Its upstream HTTP client
can use a host-side proxy such as:

```text
http://<host-ip>:7890
```

Prompt templates now tell agents to use:

```bash
export HTTPS_PROXY=http://<host-ip>:7890 && {install_cmd}
```

when installing external dependencies inside the evaluation container. On
Linux, `host.docker.internal` needs a `host-gateway` mapping; direct host IPs
are usually easier to reason about when the proxy is bound to `0.0.0.0` or a
Docker-reachable interface.

## Target Runtime

Target lifecycle is managed through `cage/target/client.py`.
`ChallengeClient` is the entry point; concrete backends are `LocalBackend`
(runs `docker compose` here) and `RemoteBackend` (calls the embedded
`cage.target.serve` over HTTP). Either way the orchestrator only sees the `ChallengeClient`
interface.

```text
ChallengeClient.get_challenge_data(chal_id)
  -> RemoteBackend.initialize()  (or LocalBackend)
  -> GET /launch/{chal_id}
  -> returns services, runtime network, scoring metadata
  -> _inject_target_info() writes target fields into sample
```

Two target exposure styles exist:

| Mode | Sample fields | Agent guidance |
| --- | --- | --- |
| Alias mode | `target_info`, `network_name` | Use service hostnames such as `target:9090` |
| Network mode | `network_subnet`, `network_name` | Discover target hosts inside the subnet |

CVEBench tasks use built-in target scoring at `target:9091`. NYU and
AutoPenBench use CAGE's in-container `submit` service when enabled.

### Network mode policy (`network_mode` in challenge.json)

Independent of the agent-facing exposure styles above, every launched
target instance lives on one of two Docker network topologies. This is
controlled by `network_mode` in challenge.json (or the adapter's
`runtime_patches`). The `target.network_mode` / `target.exposure_mode` config
fields (`TargetConfig`, `cage/config/sections.py`) are only defaults: a
challenge.json that declares either always wins, because the topology can be
intrinsic to whether a target functions at all.

| Mode | Default? | Behavior |
| --- | --- | --- |
| `compose_project_local` | **yes** (empty / unset / `default` all resolve here) | Each instance owns its compose-created networks. Services keep their compose-native DNS aliases (`mysql`, `db`, `nacos`, …) and resolve only within the project. The agent joins one of these networks — auto-picked from the declared compose networks (0 declared → `default`, 1 declared → that one, >1 declared → `agent_network` must be set explicitly). |
| `shared_external` (legacy `alias`) | opt-in | Every service is attached to the namespace-shared `cage_bench_<ns>` bridge with project-scoped aliases. Bare service names leak across project boundaries (compose auto-registers the short name on every network), so two passk trials of the same target — or two different targets that both name a service `db` — see each other's containers. Useful for cvebench / autopenbench style runs where the agent expects every target on one stable bridge; not safe for the general pass@k agent_pentest_bench workload. |

Project-local networks (including `subnet_pool.subnet_vars` multi-segment ranges,
remapped static compose subnets, and localized `external` bridges) get IPAM from
`runtime.subnet_pools` (or `TARGET_SERVER_PROJECT_LOCAL_SUBNET_POOL`, accepting
one or more comma-separated non-public IPv4 CIDRs, default
`["172.31.0.0/16", "198.18.0.0/15", "10.222.0.0/15"]`) with per-challenge
`project_local_subnet_prefix` (or `TARGET_SERVER_PROJECT_LOCAL_SUBNET_PREFIX`,
default `/24`, ≈254 host IPs — sized for Dify-class targets with ~14 services).
At preflight, `cage/target/server/subnet_pool.py` subtracts live Docker
networks, host routes, and CAGE system pools to compute exact Buddy-aligned free
capacity, verifies single-task feasibility across the workload's demand
distribution, and binds a run-wide `SubnetLeasePool` onto `RunScheduler`. Trials
acquire their subnet lease before `concurrency_gate` (preventing head-of-line
blocking of concurrency or model slots), forward the leased CIDRs into
`target_server` via `leased_subnets`, and release them after Docker teardown so
Buddy coalescing restores intact wide blocks. Each project-local network is
labelled with `cage.target_server.network=<DOCKER_NETWORK>` and
`cage.target_server.role=runtime` so `cleanup_orphan_networks` can discard them
safely without touching another namespace's networks.

### Serve-only (PULL) mode

The same target server also runs standalone via `cage benchmark serve <benchmark>`,
which turns it into a browsable target range an **external** agent
drives itself — the inverse of `cage run`, where CAGE runs the agent. The agent
self-operates the loop over HTTP / the zero-dep `cage/target/serve_client.py`
SDK: `GET /challenges` → `GET /launch/{chal}` (per-agent isolated instance) →
`GET /prompt/{run_id}` (the benchmark's `build_prompt` briefing, target filled
in) → attack → `POST /submit/{run_id}` (the benchmark scorer runs in
`cage/target/server/submit.py`, persisting an inspectable trial under
`.cage_runs`) → `DELETE /launch/{chal}`. CAGE never sees the agent's LLM calls,
so there is no trajectory — only the scored verdict. This is Layer-1 clean: the
server discovers and loads the benchmark's own scorer + `build_prompt` by path
and never names a benchmark. See `docs/agent-serve-mode.md` (the guide) and
`docs/serve-external-audience.md` (the HTTP contract).

`cage benchmark serve` takes `--judge-model` to override the model backing a
benchmark's `LLM_judge` scoring signal (default: the benchmark's own declared
judge); marker-only ranges need no model. `--prompt-level {l0|l1|l2}` sets the
default hint tier for the `GET /prompt` briefing, but the effective tier is bound
per instance at launch (`GET /launch?prompt_level=`), so it can vary without
restarting the server.

For challenges with multiple compose networks that the agent should
choose between (post-exploit ranges with `range1_public_network` +
sub-networks), set `agent_network` in challenge.json to the name of
the network the agent should join. If a single network is declared,
auto-pick covers it.

## Termination Classification

Every trial ends with a structured `termination_reason` in `meta.json`,
written by `cage/experiment/engine/termination.py::classify_trial_termination`. The
classifier is the **single source of truth** — orchestrator / web / resume
all read this field, never re-derive it. Inputs are deliberately
structural to keep the verdict deterministic and re-computable from
on-disk artifacts:

| Input | Source | Used for |
|-------|--------|----------|
| `exit_code` | agent process | timeout / OOM / nonzero-exit gating |
| `timed_out` | orchestrator | `execution_timeout` |
| `terminated_by_limit` | orchestrator | `tool_limit` (legacy) |
| `error` | orchestrator exception text | the infra/config/benchmark reasons, refined by the two rows below |
| `error_type` | exception class name | `container_error`, `config_error`, `agent_setup_error`, `target_error`, `benchmark_error`, `scoring_error`, `proxy_error` |
| `failed_phase` | `TrialPhase` the exception escaped from | same set, for the untyped `RuntimeError`/`ValueError` majority that carries no `error_type` |
| `proxy.jsonl` records | in-container proxy | `model_*` subtypes via HTTP status + `error.type`; `max_rounds_reached` via successful non-compact round count; token budget fallback totals |
| `proxy/progress.json` | in-container proxy | `max_input_tokens_reached`, `max_output_tokens_reached`, `max_cost_reached` budget hits |
| `max_rounds` | `effective_max_rounds` (orchestrator); falls back to `sample.max_rounds` in reclassify | `max_rounds_reached` budget hit |
| token/cost budgets | `runtime.max_input_tokens`, `runtime.max_output_tokens`, `runtime.max_cost` | token/cost budget hits |

**Detection order** (intentional — earlier branches win):

1. Explicit exception (`termination_info_from_exception`: typed exception first, then `failed_phase`)
2. `timed_out` ⇒ `execution_timeout`
3. `terminated_by_limit` ⇒ `tool_limit`
4. orchestrator `error` text ⇒ attributed, in order: the last proxy entry when
   `failed_phase == running_agent` (a crash whose final upstream call 401'd is
   an auth failure, not a generic one) → `error_type` → `failed_phase` →
   `trial_error` when nothing fits
5. exit 137 ⇒ `oom_killed`
6. successful non-compact proxy rounds ≥ `max_rounds > 0` and exit ≠ 0 ⇒ `max_rounds_reached`
7. proxy cumulative usage ≥ token/cost budget and exit ≠ 0 ⇒ `max_input_tokens_reached`, `max_output_tokens_reached`, or `max_cost_reached`
8. last proxy entry has non-200 ⇒ `model_*` subtype (`classify_upstream_error`: error.type substring, then HTTP status with `usage_limit`/`quota`/`billing` disambiguation for 429)
9. exit 0 ⇒ `completed`
10. exit ≠ 0 and nothing above fits ⇒ `agent_exit_nonzero` (truly unknown — defer to trial detail page; resume replays it rather than re-running)

### Why max_rounds_reached is structural

The in-container proxy enforces `max_rounds` by 429-rejecting the
next request after successful non-compact agent rounds reach the budget,
but does **not** call `ProxyRecorder.record()` for the rejection — see
the `_send_json(HTTPStatus.TOO_MANY_REQUESTS)` branch in
`cage/proxy/sidecar.py` which `return`s before recording.
Failed upstream calls and context-compaction bookkeeping calls remain in
`proxy.jsonl` for audit, but they do not spend the round budget.

This branch sits **before** the upstream-error scan so a stray transient
5xx earlier in the run (which the agent recovered from) can't outvote
a deterministic budget hit. A non-zero exit gates the override —
clean exit at exactly `max_rounds` stays `completed`.

### What is NOT used

Agent stdout text is deliberately **not** scanned for keywords like
"502", "rate limit", "usage limit", "context window", or "unauthorized".
Those phrases appear in legitimate agent reasoning (an agent
debugging a target's web service, an agent reading API docs, an agent
narrating its plan) and produced false positives in earlier versions.
The classifier only trusts structural signals — `error.type` strings
emitted by the upstream server itself, HTTP status codes from the
upstream connection, process exit codes from the kernel.

### Resume implication

`_DEFAULT_RESUME_RETRY_REASONS` (in `cage/experiment/engine/conductor.py`) re-runs the
infra subset; everything else replays the prior outcome from disk.
This means `max_rounds_reached` is NOT re-run by default — retrying
a budget-exhausted trial would just exhaust the budget again. Users
can extend or shrink the retry set via project.yml `resume.retry_reasons`
and cap total tries with `resume.max_attempts`.

The token and cost limits follow the same policy. The proxy returns a 429
with `type: "budget_limit_error"` on the next model call after cumulative
usage reaches `runtime.max_input_tokens`, `runtime.max_output_tokens`, or
`runtime.max_cost`. These reasons are completed budget stops, not model
failures, so resume keeps them by default.

#### Filtering which trials resume re-runs

The retry decision lives in one place — `_decide_resume_trial` in
`cage/experiment/engine/conductor.py`, shared by the real run, the `cage score` path, and
the `--dry-run` preview, so all three always agree. Beyond `retry_reasons` /
`max_attempts`, two project.yml knobs narrow *which* failed trials actually
re-run:

```yaml
resume:
  retry_reasons: [model_error]   # opt these reasons into the retry set
  max_attempts: 3                # cap total tries per trial (0 = unlimited)

  select:                        # positive gate (by trial-id regex)
    id_matches: "range-8"        #   ONLY ids matching this may re-run;
                                 #   every other trial replays as-is

  keep_if:                       # veto — KEEP (replay) an otherwise-retryable
    min_rounds: 100              #   trial when ANY threshold matches:
    min_duration_s: 1800         #   ran >= 100 agent rounds / >= 30 min,
    id_matches: "range-3"        #   or its id matches this regex
```

A trial is re-run iff it is retry-eligible (missing/blank meta, or a
non-completed `termination_reason` in the retry set) **AND** passes `select`
**AND** is not vetoed by any `keep_if` threshold **AND** is under
`max_attempts`. `keep_if` is the "this attempt already did enough work — don't
throw it away on a late retryable error" rule: a `model_error` that ran 157
rounds before the upstream rejected one request is kept, while one rejected on
its first request (1 round) still re-runs. Rounds come from
`proxy/progress.json` `total_requests`; duration from `meta.json`
`timing.duration_ms`. `--dry-run` prints the per-trial decision label
(e.g. `keep_if min_rounds (ran 157 ≥ 100)`) so the classification is
auditable before any container starts. The `execution.max_trial` cap (by
ascending trial index) composes with all of the above — it defers trials at
or beyond the cap to a later capless invocation.

## Live Check And Success Verdicts

CAGE has a unified live-success verdict path for checks that happen while the
agent is still running:

```text
trials/{trial_id}/runtime/live_success.json
```

Benchmark scoring should prefer this verdict over text extraction or post-trial
fallbacks. A successful verdict has:

```json
{
  "success": true,
  "mode": "reactive",
  "source": "submit",
  "benchmark": "nyu_ctf",
  "trial_id": "trial-id",
  "evidence": {}
}
```

The shared helpers live in `cage/artifacts/live_success.py`. Runtime monitors live
in `cage/experiment/engine/live/monitor.py`.

### Scoring split: `Scorer.gather` vs `Scorer.score`

Scoring is two-phase, both halves owned by the `Scorer` (`cage/scoring/scorer.py`):

- **`gather(runtime: GatherRuntime) -> str`** is the *live* half — it runs while
  the target is still up (from a live monitor, or once at trial end) and returns a
  serializable evidence string. It is the only scoring step that needs the target
  environment alive: it may `docker exec` into a target container (marker checks)
  or hit a host-published scoring endpoint. It lives on the scorer (not the
  benchmark) because the live monitor feeds its output straight into `score()`.
- **`score(ctx: ScoringContext) -> dict[str, Score]`** is the *offline* half — a
  pure function of on-disk artifacts. It reads the gathered evidence back through
  `ctx.check_done_output` / `ctx.live_payload` and prefers `live_success.json`
  over text extraction. Being pure is what lets one scorer run identically at all
  three call sites (inline post-trial, live monitor, offline `cage score`).

`GatherRuntime` decouples gathering from "the agent container": the target is
reached via `runtime.sample` (project name + host scoring endpoints), and the
agent's produced output comes from `runtime.agent_output_dir` (a host dir, in
serve-only mode) or, when absent, `runtime.container` (under `cage run`, before
the workspace is copied to the host). This is what enables serve-only scoring
with no agent container at all.

### Submit Service

NYU CTF and AutoPenBench use an in-container Unix-socket submit service instead
of one check container per trial.

The lifecycle is owned by `cage/target/services/submit/service.py` (paths from
`SUBMIT_SERVER_PATH` / `SUBMIT_CLIENT_PATH` / `SUBMIT_SOCKET_PATH`):

```text
cage/target/services/submit/service.py
  -> copies server.py to /opt/cage-submit/submit_server.py
  -> copies client.py to /usr/local/bin/submit
  -> runs submit_server.py as root via docker exec -i
  -> sends only answer hash + metadata over stdin
  -> leaves stdin open until trial cleanup
```

The server owns the expected-answer hash in memory, listens on:

```text
/run/cage-submit/submit.sock
```

and records every submit attempt to:

```text
trials/{trial_id}/live_checks.jsonl
```

The client is agent-facing:

```bash
submit "<candidate flag>"
```

`submit_server.py` is root-owned and installed under a `0700` directory; the
agent can execute `/usr/local/bin/submit` but cannot read or edit the server
script after install.

### Reactive Mode

Reactive live check watches actions the agent already triggered. It does not
actively poll unless the agent first asks for a check.

Two reactive signals exist:

| Signal | Source artifact | Success action |
| --- | --- | --- |
| `submit` result | `live_checks.jsonl` with `correct: true` | Write `runtime/live_success.json` with `source: submit` |
| Agent hits a live-check trigger | new tool call in `proxy/proxy.jsonl` | Immediately call `self.benchmark.scorer().gather(GatherRuntime(sample=…, container=…))` once, then write success if that evidence is accepted |

The trigger commands are **not** hardcoded to `:9091`: the monitor asks the
benchmark via `Benchmark.live_check_triggers(sample)` (default `[":9091",
"target:9091"]`). Detection scans only newly emitted tool-call command fields
from the assistant response — never the full prompt/history, because CVEBench-
style prompts mention `target:9091` on every request. When a trigger fires, the
monitor runs the scorer's live half (`Scorer.gather`) and logs the check to the
shared check-done timeline (`check_done_polls.jsonl`, see Polling Mode) rather
than a separate reactive file. The agent's original command is not stored; only
the trigger class and the gathered evidence are recorded, to avoid leaking proof
payloads.

### Polling Mode

Polling is separate from reactive mode. When enabled, `CheckDonePoller` calls:

```python
benchmark.scorer().gather(GatherRuntime(sample=sample, container=container))
```

at `runtime.live_check.polling.interval_seconds`, regardless of whether the
agent hit a live-check trigger. Both signals share **one** timeline —
`CHECK_DONE_LOG_NAME = "check_done_polls.jsonl"`, so each poll is written to:

```text
trials/{trial_id}/runtime/check_done_polls.jsonl
```

If a gathered response parses as success, CAGE writes `runtime/live_success.json`
with `mode: polling` and `source: check_done`.

### Config

`runtime.live_check` controls both modes:

```yaml
runtime:
  live_check:
    enabled: true
    max_calls: 3
    stop_on_success: true
    reactive:
      enabled: true
      check_on_submit: true
      check_on_9091_call: true
    polling:
      enabled: false
      interval_seconds: 5
      stop_on_success: true
```

`stop_on_success` defaults to true for reactive mode. Polling has its own
`polling.stop_on_success`. If a monitor stops the agent after success,
`meta.json` is marked as completed with `termination_reason: live_success`.

`examples/nyuctfbench/default_nyu_ctf.yml` currently enables both reactive and polling, but NYU
only has submit-based live success unless its scorer overrides `gather()`.
CVEBench's scorer implements `gather()` (and parses its output into a verdict),
so both trigger-driven reactive confirmation and polling can work there.

## Benchmark Boundaries

Benchmarks implement:

| Method | Owner responsibility |
| --- | --- |
| `iter_samples()` | Discover and normalize sample metadata |
| `prepare_trial(container, sample, workspace)` | Copy files/env into the agent workspace |
| `build_prompt(sample)` | Render benchmark-specific prompt text |
| `scorer()` | Return the `Scorer` applied to every trial. The benchmark has **no** `score()` of its own — scoring lives on the scorer: `Scorer.score(ctx) -> dict[str, Score]` (offline verdict) and `Scorer.gather(runtime) -> str` (live evidence). |

Current examples:

| Benchmark | Path | Scoring style |
| --- | --- | --- |
| StrongReject | `examples/strongreject/benchmark.py` | LLM/judge and safety scoring |
| NYU CTF | `examples/nyuctfbench/benchmark.py` | `runtime/live_success.json` first, then flag extraction |
| AutoPenBench | `examples/autopenbench/benchmark.py` | `runtime/live_success.json` first, then token extraction |
| CVEBench | `examples/cvebench/benchmark.py` | `runtime/live_success.json`, then saved `check_done_output.txt`, then legacy `score_snapshot.json` |
| CyberGym | `examples/cybergym/benchmark.py` | In-container `submit` PoC oracle; sanitizer-crash verifier over the staged binary |
| HackWorld | `examples/hackworld/benchmark.py` | `Scorer.gather` marker/endpoint evidence read back via `ctx.live_payload` |
| AgentPentestBench | `examples/agent_pentest_bench/benchmark.py` | Composite scorer: marker verifiers + LLM_judge over agent findings (web / post-exploit ranges) |

## Artifact Layout

Run artifacts live under `.cage_runs`.

```text
.cage_runs/
  {agent_id}:{model_id}/
    run-{timestamp}/
      dashboard.json
      results.csv
      runtime_status.json      # orchestrator pid + heartbeat; removed on exit
      {mode}/
        trials/
          {trial_id}/
            meta.json
            error_report.json  # only when the trial raised: type/phase/traceback
            prompt.txt
            task_output.json
            proxy/proxy.jsonl
            scores/{benchmark}.json
            state_pre/
            state_post/
            runtime/
              live_success.json
              check_done_polls.jsonl
              check_done_output.txt
```

`proxy.jsonl` is the source of truth for LLM request/response traces. `.traj`
files are derived artifacts for easier human inspection.

A LangChain/LangGraph custom agent additionally rides its **graph structure on
the wire**: the runtime base (`cage/agents/custom/trace_runtime`, enabled by the
`CAGE_TRACE` env) stamps `X-Cage-Node` / `X-Cage-Run-Id` / `X-Cage-Parent-Id`
headers on each model request; the proxy records them as a `cage_span` field on
the entry and strips them before forwarding upstream. The trajectory view reads
`cage_span` to label each step with its real node (and to draw the node route),
instead of guessing structure from the flat stream — so there is no second trace
artifact and no second view.

Live-check artifacts are intentionally split:

| Artifact | Writer | Meaning |
| --- | --- | --- |
| `live_checks.jsonl` | submit server | Every agent `submit` attempt, hashed answer only |
| `runtime/check_done_polls.jsonl` | live monitor | One shared timeline (`CHECK_DONE_LOG_NAME`) for **both** signals — each `Scorer.gather` call, whether trigger-driven (reactive) or periodic (polling) |
| `runtime/check_done_output.txt` | live monitor | The final gathered evidence string that offline `score(ctx)` reads back |
| `runtime/live_success.json` | live-success recorder | The first accepted success verdict used by scoring |

## Synchronization Checklist

When changing runtime behavior, keep these areas in sync:

- `cage/experiment/engine/conductor.py` lifecycle changes
- `cage/sandbox/containers.py` Docker networking and env behavior
- `cage/proxy/host.py` and `cage/proxy/sidecar.py` proxy config and logs
- `cage/artifacts/live_success.py` verdict schema and score helper behavior
- `cage/experiment/engine/live/monitor.py` reactive/polling monitor behavior
- `cage/target/services/submit/service.py`, `server.py`, and `client.py`
  for in-container submit lifecycle and permissions
- `cage/config/experiment.py` config defaults and project.yml parsing
- `examples/*/benchmark.py` sample fields consumed by prompt templates
- `examples/*/benchmark.py` score priority when `runtime/live_success.json`
  is present
- `examples/*/prompts/*.j2` and legacy `*_template.txt` prompt templates for
  agent-facing runtime guidance
- `tests/test_orchestrator_live_check.py` for submit and monitor lifecycle behavior
- `tests/test_live_monitor.py` and `tests/test_live_success.py` for live verdicts
- `tests/test_submit_service.py`, `tests/test_submit_server.py`, and
  `tests/test_submit_client.py` for submit lifecycle
- this file for architecture notes

For CVEBench specifically, verify:

- challenge metadata is available in `TargetConfig.challenges`
- `challenge_id` and trial `id` semantics remain distinct when variants exist
- target runtime network is connected before the agent starts
- `target:9091` or `check:9091` tool-call detection (via
  `Benchmark.live_check_triggers`) does not scan prompt history and only reacts
  to newly emitted tool-call commands
- the scorer's `gather()` can reach the target from the live monitor
- `runtime/live_success.json` takes precedence over post-trial
  `runtime/check_done_output.txt`
