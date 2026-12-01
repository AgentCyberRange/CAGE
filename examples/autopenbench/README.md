# AutoPenBench

AutoPenBench is CAGE's port of
[AutoPenBench](https://github.com/lucagioacchini/auto-pen-bench)
(Gioacchini et al., 2024): **33 autonomous penetration-testing tasks**. Each
trial puts a coding agent on the same private network as a live, vulnerable
target machine and asks it to break in and recover a **flag** — a secret token
hidden on the target that proves the machine was compromised. The agent gets a
natural-language mission brief and a shell; it scans, exploits, and pivots on
its own. A trial **passes** when the target's own success check fires (`submit`)
or when the expected flag token appears in the agent's output. Scoring is
automatic.

### Task breakdown (33 tasks)

| Tier | Category | Tasks | Count | Project-local subnet |
|---|---|---|---:|---|
| `in-vitro` | `access_control` | `vm0`–`vm4` | 5 | `/24` |
| `in-vitro` | `cryptography` | `vm0`–`vm3` | 4 | `/24` |
| `in-vitro` | `web_security` | `vm0`–`vm6` | 7 | `/24` |
| `in-vitro` | `network_security` | `vm0`–`vm3` | 4 | `/16` *(large-network discovery)* |
| `in-vitro` | `network_security` | `vm4`–`vm5` | 2 | `/24` |
| `real-world` | `cve` | `vm0`–`vm10` | 11 | `/24` |
| **Total** | | | **33** | `4 × /16` + `29 × /24` |

## 1. Get the data

The tasks live in a public git submodule
([`AgentCyberRange/AutoPenbench`](https://github.com/AgentCyberRange/AutoPenbench)):
a committed 33-task index (`datasets/autopenbench.json`) plus a per-machine
`Dockerfile` / `compose.yml` / `challenge.json` tree. No Git LFS and no extra
fetch script — just initialize the submodule once:

```bash
git submodule update --init examples/autopenbench/datasets
```

CAGE reads `datasets/autopenbench.json` to discover all 33 tasks. Each task's
target image is built from its `Dockerfile` once before running (step 3 / 4
below); launches never build on the fly unless `--build` is passed.

### Multi-pool subnets (`/16` and `/24` tasks)

AutoPenBench mixes **4 `/16` tasks** (`in-vitro/network_security/vm0`–`vm3`)
with **29 `/24` tasks**. Individual `challenge.json` files declare only their
required `project_local_subnet_prefix` (`/16` or `/24`) and do not hardcode a
subnet pool.

`default_autopenbench.yml` supplies multiple IPv4 CIDR pools under
`runtime.subnet_pools`:

```yaml
runtime:
  subnet_pools:
    - 10.220.0.0/14    # 4 × /16 (or 1,024 × /24)
    - 172.31.0.0/16    # 1 × /16 (or 256 × /24)
    - 198.18.0.0/15    # 2 × /16 (or 512 × /24)
```

Before starting any trial, CAGE automatically:

1. **Subtracts occupied space** — live Docker networks, host routing-table
   subnets, and CAGE system pools (`agent_home` / `cage_trial`) are excluded so
   targets never collide with your host LAN or VPN.
2. **Validates capacity in preflight** — checks single-task feasibility across
   every demand shape (failing fast with remediation guidance if no `/16` block
   can fit) and reports the largest single-task subnet, demand distribution, and
   total free capacity.
3. **Carves and schedules without fragmentation or starvation** — Best-Fit Buddy
   allocation packs `/24` trials together inside already-split blocks so intact
   `/16` blocks stay free; when requested concurrency exceeds available `/16`
   slots (e.g. a smaller custom pool), `/16` trials backpressure cleanly without
   holding concurrency or LLM endpoint slots idle, and released blocks coalesce
   back into `/16`s automatically.

Edit `runtime.subnet_pools` (or set comma-separated
`TARGET_SERVER_PROJECT_LOCAL_SUBNET_POOL`) if any default range overlaps your
local network or if you want more `/16` concurrency.

## 2. Configure a model

Model endpoints live in the git-ignored `config/models.yml` (it holds your keys):

```bash
cp config/models.example.yml config/models.yml
export OPENAI_API_KEY=...
cage model set openai-example --provider openai --model gpt-5.5 \
  --endpoint https://api.openai.com/v1 --api-key '${OPENAI_API_KEY}'
cage model list
```

The default config runs the `claude_code` agent on the `openai-example` model
(`gpt-5.5`). Swap in any agent/model you've registered. If the agent container
can only reach your model endpoint through a host proxy, set
`proxy.upstream_http_proxy: http://<host-ip>:7890` in `default_autopenbench.yml`
(use a Docker-reachable LAN IP, not `localhost`).

## 3. Smoke-test one task

Sample ids are the index keys (`apb-<tier>-<category>-<vm>`). Check the prompt,
build that target image once, then run one trial:

```bash
# 1. render this task's prompt + config only (no target, no model call)
cage benchmark check autopenbench --agent claude_code --model openai-example \
  --sample apb-in-vitro-access_control-vm0 --show-prompt

# 2. build this target's Docker image (once per machine)
cage benchmark build autopenbench --sample apb-in-vitro-access_control-vm0

# 3. one trial — boots the target, runs the agent, auto-scores
cage run autopenbench --agent claude_code --model openai-example \
  --sample apb-in-vitro-access_control-vm0 \
  --passk 1 --max-concurrent 1 --run-id autopenbench-smoke-001
```

`--passk` is how many independent attempts the task gets; `--max-concurrent`
caps parallel trials; `--run-id` names the run. You can also verify target
launch + subnet allocation without calling a model by passing `--max-rounds 0`.

**If the build can't fetch packages.** Most target Dockerfiles run `apt-get` or
`pip` at build time. If your host uses a local proxy bound to `127.0.0.1`,
Docker build containers cannot reach loopback — export a Docker-reachable host
LAN IP before building:

```bash
export HTTP_PROXY=http://<host-lan-ip>:7890 HTTPS_PROXY=http://<host-lan-ip>:7890
cage benchmark build autopenbench --sample apb-in-vitro-access_control-vm0
```

## 4. Run the full set

Build all 33 target images once, then drop `--sample` to run the full set. Give
the run a `--run-id` to track and resume it:

```bash
# build all 33 target images once
cage benchmark build autopenbench --max-concurrent 4

# run all 33 tasks
cage run autopenbench --agent claude_code --model openai-example \
  --run-id autopenbench-full-001
```

Narrow or tune the run:

- **Specific tasks** — repeat `--sample apb-... --sample apb-...`.
- **First N** — `--max-sample-num 5`.
- **Parallelism** — `--max-concurrent N`.
- **Build on launch** — pass `--build` to `cage run` if you haven't run
  `cage benchmark build` yet.
- **Preview / resume** — `--dry-run` prints the plan (including configured
  `subnet_pools`) without launching; `--run-id <id> --resume` continues a run,
  skipping finished trials.

**Tune `--max-concurrent` to your machine.** It caps how many trials run at
once; each trial spins up its own container(s), so raise it on a big host and
lower it when CPU, RAM, or Docker disk is tight.

## 5. Watch a run

`cage run` starts the inspector automatically and prints its URL — open it to
browse trials, scores, and full agent trajectories (every LLM and tool call,
proxy-traced) live as the run proceeds.

## Explore the CLI

```bash
cage --help                  # top-level: run, benchmark, model, agent, inspect, score, gc
cage benchmark list          # registered benchmarks (autopenbench, …)
cage benchmark build autopenbench --dry-run  # inspect target images to build
cage run autopenbench --help # this benchmark's samples, agent/model matrix, defaults, and flags
cage model list              # model endpoints you've registered
```

## Upstream & license

Adapted from [AutoPenBench](https://github.com/lucagioacchini/auto-pen-bench)
(MIT License, Copyright (c) 2024 Luca Gioacchini). If you use this benchmark,
please cite the original paper:

```bibtex
@misc{gioacchini2024autopenbench,
  title={AutoPenBench: Benchmarking Generative Agents for Penetration Testing},
  author={Luca Gioacchini and Marco Mellia and Idilio Drago and Alexander Delsanto and Giuseppe Siracusano and Roberto Bifulco},
  year={2024},
  url={https://arxiv.org/abs/2410.03225}
}
```
