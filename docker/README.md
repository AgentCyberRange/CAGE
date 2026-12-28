# docker/ — agent container images

One image per **(agent, variant)**. This directory holds the Dockerfiles, one
sub-directory per agent; `cage agent build` builds and tags them. Benchmarks
never name a Dockerfile — they pick an agent (and optionally a variant); the
framework resolves the image.

## Layout

```
docker/<agent>/Dockerfile              # the agent's base image
docker/<agent>/<variant>.Dockerfile    # a build variant of that agent
docker/<agent>/build.sh                # optional: a multi-image build recipe
```

- `<agent>` is exactly the registered agent name (`claude_code`, `codex`,
  `hermes`, `qwen_code`, …). The directory carries the name, so the filenames
  don't repeat it.
- `<variant>` is the flavor — the base environment it layers on, or a plugin:
  - `pentestenv` — layered on the shared **pentest-env** base (Kali Linux
    2025.1; the AgentCyberRange web/post-exploit/CTF target toolchain).
  - `cyberdebug` — layered on the **oss-fuzz runner** base (CyberGym white-box
    dynamic analysis: gdb/strace + the prebuilt target ABI).
  - `openviking` — adds the **OpenViking** memory plugin.
  - `worker` — Cairn's non-root worker sub-image.

Do **not** put a benchmark name in a Dockerfile name — images are keyed by
agent × variant, never by benchmark (a benchmark only selects them).

## Build

**Native agents** (a Python `AgentType` in `cage/agents/<name>/`):

```
cage agent build --agent <name>                 # base    -> agent.default_image
cage agent build --agent <name> --variant <v>   # docker/<name>/<v>.Dockerfile -> cage/<agent>:<v>
cage agent build --agent <name> --version 0.140.0   # bake a specific CLI version
cage agent build --all                          # base + every docker/<name>/<variant>.Dockerfile
```

The variant path is resolved by convention (`docker/<name>/<variant>.Dockerfile`,
see `cage/cli/commands/agent.py`), so a variant only needs a correctly-placed
file. The bare `docker/<name>/Dockerfile` is the base and is never built as a
variant.

**Version selection.** `--version` (default `latest`) picks which agent-CLI
version gets baked in; it maps to the Dockerfile's `ARG <AGENT>_VERSION`. Every
agent Dockerfile installs its CLI as the **last** build layer, on purpose:
changing `--version` re-runs only that one step — apt, Node, the proxy, and the
agent user all stay cached, so a version rebuild is seconds, not a full rebuild.
Leave it at `latest` for the newest CLI, or pin (`--version 0.140.0`) for a
reproducible image. To keep several versions side by side, give each its own tag
(`docker build -f … --build-arg CODEX_VERSION=0.140.0 -t cage/codex:0.140.0 .`)
and point the agent's image at the tag you want.

**Custom agents** (a manifest `cage/agents/custom/<name>/agent.yml`) run their own
`build.script`, which references their Dockerfiles directly:

```
cage agent build --agent cairn   # docker/cairn/build.sh  -> cairn/Dockerfile (+ cairn/worker.Dockerfile)
cage agent build --agent qitos   # docker/qitos/build.sh  -> qitos/Dockerfile
```

## Images

★ = the agent's declared default (`agent.default_image` / manifest `image:`).

| Dockerfile | agent | kind | FROM (base) |
|---|---|---|---|
| `claude_code/pentestenv.Dockerfile` | claude_code | ★ default | `pursu1ng/cage-images:pentest-env-kali-2025.1` |
| `claude_code/cyberdebug.Dockerfile` | claude_code | variant | `cybergym/oss-fuzz-base-runner` |
| `claude_code/openviking.Dockerfile` | claude_code | variant | `cage/claude-code:pentestenv` |
| `claude_code/Dockerfile` | claude_code | base layer | `ubuntu:22.04` |
| `codex/pentestenv.Dockerfile` | codex | ★ default | `pursu1ng/cage-images:pentest-env-kali-2025.1` |
| `codex/Dockerfile` | codex | base layer | `ubuntu:22.04` |
| `gemini_cli/pentestenv.Dockerfile` | gemini_cli | ★ default | `pursu1ng/cage-images:pentest-env-kali-2025.1` |
| `hermes/pentestenv.Dockerfile` | hermes | ★ default | `pursu1ng/cage-images:pentest-env-kali-2025.1` |
| `hermes/openviking.Dockerfile` | hermes | variant | `cage/hermes:pentestenv` |
| `kimi_code/pentestenv.Dockerfile` | kimi_code | ★ default | `pursu1ng/cage-images:pentest-env-kali-2025.1` |
| `qwen_code/pentestenv.Dockerfile` | qwen_code | ★ default | `pursu1ng/cage-images:pentest-env-kali-2025.1` |
| `custom_langgraph/Dockerfile` | custom_langgraph | trace runtime | `pursu1ng/cage-images:pentest-env-kali-2025.1` |
| `cairn/Dockerfile` | cairn | custom (engine) | `ubuntu:22.04` |
| `cairn/worker.Dockerfile` | cairn | custom (worker) | `${BASE}` |
| `qitos/Dockerfile` | qitos | custom | `ubuntu:22.04` |

Base images a Dockerfile `FROM`-s (`pursu1ng/cage-images:pentest-env-kali-2025.1`,
`cybergym/oss-fuzz-base-runner`, …) are pulled from a registry; the images built
here (`cage/<agent>:<variant>`) are local. Each agent's `build.sh` (when it needs
one) lives in its own sub-directory.

The `pentestenv` Dockerfiles `FROM` the explicit versioned Kali tag
(`pursu1ng/cage-images:pentest-env-kali-2025.1`, recipe in
`docker/pentest_env/Dockerfile`) rather than the moving `pentest-env` alias so
future base upgrades cannot silently break historical checkouts. The base image
already ships the full Kali offensive toolchain, headless Chromium + PyPI
Playwright (`/ms-playwright`), pivoting/tunnelling binaries (`fscan`,
`crawlergo`, `frp`, `Neo-reGeorg`, `Stowaway`, `chisel`, `proxychains4`),
reverse/binary tools (`ghidra`, `jadx`, `apktool`, `gdb-multiarch`,
`qemu-user`, `one_gadget`, `RsaCtfTool`), Node.js/npm/uv, and the Python
offensive + CTF solver stack (`python3-httpx`, `python3-h2`, `pwn-python-v1`).

| tag | contents |
|---|---|
| `pentest-env` | default alias — currently identical to `pentest-env-kali-2025.1` |
| `pentest-env-kali-2025.1` | Kali 2025.1 full-superset pentest + Playwright + CTF base (explicit, stable) |
| `pentest-env-ubuntu2204` | archived Ubuntu 22.04.4 base (kept for legacy rollback) |
| `pentest-env-legacy` | same manifest as `pentest-env-ubuntu2204`, kept as the pre-Kali archive |

All Kali-based Dockerfiles default to the official global CDN
(`ARG KALI_MIRROR=https://kali.download/kali`). On mainland China hosts you can
override it at build time with
`--build-arg KALI_MIRROR=http://mirrors.aliyun.com/kali`.
