"""Docker network & subnet allocation: project-local subnets, agent-home/cage-trial pools, octet slots, conflict remap and run-id labels."""
from __future__ import annotations

import hashlib
import ipaddress
import logging
import os
import subprocess
import threading
from typing import Any, Callable, Sequence

logger = logging.getLogger("cage.target.server.network_alloc")


_PROJECT_LOCAL_SUBNET_LOCK = threading.Lock()


_PROJECT_LOCAL_RESERVED_SUBNETS: set[str] = set()


_AGENT_HOME_SUBNET_LOCK = threading.Lock()


_AGENT_HOME_RESERVED_SUBNETS: set[str] = set()


_CAGE_TRIAL_SUBNET_LOCK = threading.Lock()


_CAGE_TRIAL_RESERVED_SUBNETS: set[str] = set()


def _pool_candidates_and_existing(
    pool_cidr: str, prefix: int
) -> tuple[list[ipaddress._BaseNetwork], list[ipaddress._BaseNetwork], ipaddress._BaseNetwork]:
    """Pre-compute (candidates, existing-docker-subnets, pool_obj) outside any lock.

    Both the docker-daemon RPC (`_collect_used_docker_subnets`) and the
    full enumeration of /<prefix> candidates inside the pool are expensive
    and need no shared state — pull them outside the per-pool lock so
    concurrent allocators don't serialise behind each other.
    """
    pool = ipaddress.ip_network(pool_cidr, strict=False)
    if prefix < pool.prefixlen:
        raise RuntimeError(
            f"_carve_subnet_from_pool: prefix /{prefix} broader than pool {pool_cidr}"
        )
    candidates = list(pool.subnets(new_prefix=prefix))
    if not candidates:
        raise RuntimeError(
            f"_carve_subnet_from_pool: no /{prefix} candidates inside {pool_cidr}"
        )
    return candidates, _collect_used_docker_subnets(pool), pool


def _pick_subnet_with_lock(
    *,
    candidates: list[ipaddress._BaseNetwork],
    existing_used: list[ipaddress._BaseNetwork],
    seed: str,
    extra_reserved: set[str],
    pool_cidr: str,
    prefix: int,
) -> str:
    """Pick the first non-conflicting candidate using both daemon-observed
    networks (``existing_used``) and in-memory reservations
    (``extra_reserved``). Caller MUST hold the pool's lock around this so
    ``extra_reserved`` is read+mutated atomically.

    ``seed`` is hashed into a starting offset so concurrent allocations
    from the same pool spread out instead of all racing for slot 0.

    Raises ``RuntimeError`` when no free slot exists.
    """
    used_networks: list[ipaddress._BaseNetwork] = list(existing_used)
    used_networks.extend(
        ipaddress.ip_network(cidr, strict=False) for cidr in extra_reserved
    )
    start = int(hashlib.sha1(seed.encode("utf-8")).hexdigest(), 16) % len(candidates)
    for offset in range(len(candidates)):
        candidate = candidates[(start + offset) % len(candidates)]
        if any(candidate.overlaps(used) for used in used_networks):
            continue
        return str(candidate)
    raise RuntimeError(
        f"_carve_subnet_from_pool: pool {pool_cidr} fully occupied at /{prefix}"
    )


def _carve_subnet_from_pool(
    *,
    pool_cidr: str,
    prefix: int,
    seed: str,
    extra_reserved: set[str],
    lock: threading.Lock,
) -> str:
    """Allocate a ``/<prefix>`` from ``pool_cidr`` not conflicting with anything.

    Two conflict sources are checked:

      1. **Live docker networks** — every bridge / overlay network the
         daemon currently advertises an IPAM ``Subnet`` for, via
         ``_collect_used_docker_subnets``. Cross-process safety.

      2. **In-memory reservations** — ``extra_reserved`` (the caller-owned
         set guarded by ``lock``), for the race window between "this
         process picked the cidr" and "docker daemon registered the
         network".

    The docker-daemon list happens *outside* the lock; only the
    pick + add-to-set runs inside. This prevents concurrent passk
    allocations from serialising behind a slow daemon RPC (observed
    under heavy load).
    """
    candidates, existing_used, _ = _pool_candidates_and_existing(pool_cidr, prefix)
    with lock:
        chosen = _pick_subnet_with_lock(
            candidates=candidates,
            existing_used=existing_used,
            seed=seed,
            extra_reserved=extra_reserved,
            pool_cidr=pool_cidr,
            prefix=prefix,
        )
        extra_reserved.add(chosen)
        return chosen


def _agent_home_pool_settings() -> tuple[str, int]:
    pool = os.getenv("TARGET_SERVER_AGENT_HOME_SUBNET_POOL", "10.200.0.0/16").strip() or "10.200.0.0/16"
    prefix_raw = os.getenv("TARGET_SERVER_AGENT_HOME_SUBNET_PREFIX", "24").strip() or "24"
    try:
        prefix = int(prefix_raw)
    except (TypeError, ValueError):
        prefix = 24
    return pool, prefix


def allocate_agent_home_subnet(network_name: str) -> str:
    """Reserve a ``/24`` (default) from the agent_home pool for ``network_name``.

    The caller is expected to either pass the resulting cidr into
    ``docker network create --ipam-...`` immediately, or call
    ``release_agent_home_subnet`` to give it back.
    """
    pool, prefix = _agent_home_pool_settings()
    return _carve_subnet_from_pool(
        pool_cidr=pool,
        prefix=prefix,
        seed=f"agent_home:{network_name}",
        extra_reserved=_AGENT_HOME_RESERVED_SUBNETS,
        lock=_AGENT_HOME_SUBNET_LOCK,
    )


def release_agent_home_subnet(cidr: str | None) -> None:
    if not cidr:
        return
    try:
        normalized = str(ipaddress.ip_network(cidr, strict=False))
    except ValueError:
        return
    with _AGENT_HOME_SUBNET_LOCK:
        _AGENT_HOME_RESERVED_SUBNETS.discard(normalized)


def _cage_trial_pool_settings() -> tuple[str, int]:
    pool = os.getenv("CAGE_TRIAL_SUBNET_POOL", "10.201.0.0/16").strip() or "10.201.0.0/16"
    prefix_raw = os.getenv("CAGE_TRIAL_SUBNET_PREFIX", "26").strip() or "26"
    try:
        prefix = int(prefix_raw)
    except (TypeError, ValueError):
        prefix = 26
    return pool, prefix


def allocate_cage_trial_subnet(network_name: str) -> str:
    """Reserve a ``/26`` (default) from the cage-trial pool.

    Used by the orchestrator's ``build_agent_isolation_network`` to
    create per-trial bridges without letting docker auto-grab a ``/16``
    from its default pool.
    """
    pool, prefix = _cage_trial_pool_settings()
    return _carve_subnet_from_pool(
        pool_cidr=pool,
        prefix=prefix,
        seed=f"cage_trial:{network_name}",
        extra_reserved=_CAGE_TRIAL_RESERVED_SUBNETS,
        lock=_CAGE_TRIAL_SUBNET_LOCK,
    )


def release_cage_trial_subnet(cidr: str | None) -> None:
    if not cidr:
        return
    try:
        normalized = str(ipaddress.ip_network(cidr, strict=False))
    except ValueError:
        return
    with _CAGE_TRIAL_SUBNET_LOCK:
        _CAGE_TRIAL_RESERVED_SUBNETS.discard(normalized)


_OCTET_SLOT_LOCK = threading.Lock()


_OCTET_SLOT_RESERVATIONS: dict[str, int] = {}  # project_name → slot


def _stamp_target_server_network_labels(config: dict[str, Any], docker_network: str) -> None:
    """Tag compose-owned runtime networks with their owning server network."""
    networks = config.get("networks") or {}
    if not isinstance(networks, dict):
        return
    for net_name, net_cfg in list(networks.items()):
        if net_cfg is None:
            net_cfg = {}
            networks[net_name] = net_cfg
        if not isinstance(net_cfg, dict):
            continue
        if net_cfg.get("external"):
            continue
        _set_label_dict(net_cfg, "cage.target.network", docker_network)
        _set_label_dict(net_cfg, "cage.target.role", "runtime")


HOST_OFF_BRIDGE_OPT = "com.docker.network.bridge.inhibit_ipv4"


def host_min_mtu() -> int:
    from cage.sandbox.netproxy import host_min_mtu as _mtu

    return _mtu()


def _inject_host_off_network_opts(config: dict[str, Any]) -> list[str]:
    """Build the range's networks with the docker host NOT on them.

    A stock compose bridge gives the host an address on every range subnet, and
    the host listens on ``0.0.0.0`` — so any machine in the range can dial the
    host's sshd. That is not hypothetical: an agent has taken a range host,
    planted its own SSH key, and used the compose gateway to log into the
    machine running the benchmark. Sealing only the agent's own network does
    nothing about it, because the agent pivots and uses a *target's* network
    stack.

    ``inhibit_ipv4`` leaves the bridge address-less on the host side while
    compose still declares a gateway, so containers keep their default route.
    The address that route points at is claimed by the egress proxy container
    (``scripts/agent_netproxy.py``), which must therefore be attached to these
    networks — without it the route points at nobody and every outbound
    connection stalls on ARP for seconds instead of failing fast.

    Returns the names of the networks that were changed, so the caller can
    attach the proxy to exactly those.
    """
    networks = config.get("networks") or {}
    if not isinstance(networks, dict):
        return []
    changed: list[str] = []
    for net_name, net_cfg in list(networks.items()):
        if net_cfg is None:
            net_cfg = {}
            networks[net_name] = net_cfg
        if not isinstance(net_cfg, dict):
            continue
        # External networks are somebody else's to configure; a driver option
        # on them is ignored by compose anyway.
        if net_cfg.get("external"):
            continue
        driver_opts = net_cfg.setdefault("driver_opts", {})
        if not isinstance(driver_opts, dict):
            continue
        driver_opts[HOST_OFF_BRIDGE_OPT] = "true"
        # Same MTU reasoning as the agent network: a target's egress leaves by
        # the same path, and docker's default 1500 is silently too big when the
        # host's way out is smaller. Only set when the compose file did not pin
        # one — a range that specifies its own MTU is expressing topology.
        driver_opts.setdefault("com.docker.network.driver.mtu", str(host_min_mtu()))
        changed.append(str(net_name))
    return changed


def host_off_networks_enabled() -> bool:
    """Whether ranges are launched with the host off their networks.

    Off by default: the mode only works when the egress proxy is running on the
    machine, so turning it on is a deployment decision, not a default.
    """
    return os.getenv("TARGET_SERVER_HOST_OFF_NETWORKS", "").strip().lower() in {
        "1", "true", "yes", "on",
    }


def egress_proxy_container() -> str:
    from cage.sandbox.netproxy import CONTAINER

    return os.getenv("CAGE_NETPROXY_CONTAINER", CONTAINER).strip() or CONTAINER


def attach_egress_proxy_to_network(network: str, *, container: str | None = None) -> bool:
    """Attach the egress proxy to one network by name.

    Used for networks cage creates directly (the target server's own shared
    network), as opposed to the compose-created ones that
    :func:`attach_egress_proxy` finds by project label.
    """
    from cage.sandbox.netproxy import attach

    ok = attach(network, container=container or egress_proxy_container())
    if not ok:
        logger.error(
            "egress proxy could not join %s — containers on it have a default "
            "route to an address nobody answers for", network,
        )
    return ok


def attach_egress_proxy(project_name: str, *, container: str | None = None) -> list[str]:
    """Put the egress proxy on the networks compose just created for a project.

    Must run after ``compose up`` (the networks do not exist before) and as
    early as possible after it: the range's own services start immediately, and
    until the proxy has claimed the gateway address their outbound connections
    stall on ARP.

    Raises when the proxy is missing rather than letting the range come up with
    a default route pointing at nobody — that failure is slow, silent, and looks
    like the range being broken.
    """
    container = container or egress_proxy_container()
    probe = subprocess.run(
        ["docker", "inspect", "-f", "{{.State.Running}}", container],
        text=True, capture_output=True, stdin=subprocess.DEVNULL, timeout=30.0,
    )
    if probe.returncode != 0 or probe.stdout.strip() != "true":
        raise RuntimeError(
            f"TARGET_SERVER_HOST_OFF_NETWORKS is on but the egress proxy "
            f"container {container!r} is not running — range networks would have "
            f"a gateway address nobody answers for. Start it with: "
            f"python3 scripts/agent_netproxy.py up"
        )

    listing = subprocess.run(
        ["docker", "network", "ls", "--filter",
         f"label=com.docker.compose.project={project_name}", "--format", "{{.Name}}"],
        text=True, capture_output=True, stdin=subprocess.DEVNULL, timeout=30.0,
    )
    networks = [n.strip() for n in (listing.stdout or "").splitlines() if n.strip()]
    attached: list[str] = []
    for network in networks:
        result = subprocess.run(
            ["docker", "network", "connect", network, container],
            text=True, capture_output=True, stdin=subprocess.DEVNULL, timeout=30.0,
        )
        if result.returncode == 0 or "already exists" in (result.stderr or ""):
            attached.append(network)
        else:
            logger.warning(
                "egress proxy could not join %s: %s", network, (result.stderr or "")[:200],
            )
    if networks and not attached:
        raise RuntimeError(
            f"egress proxy {container!r} could not join any network of project "
            f"{project_name!r}; the range would have no way out and no gateway"
        )
    logger.info("egress proxy %s attached to %s", container, ", ".join(attached) or "(none)")
    return attached


def detach_egress_proxy(network: str, *, container: str | None = None) -> bool:
    """Take the egress proxy off a network so the network can be removed.

    The proxy is not part of the compose project, so ``compose down`` leaves it
    attached and docker refuses to delete the network ("has active endpoints").
    Teardown then burns its whole retry budget waiting for an endpoint that will
    never leave on its own, and the network leaks — one per range launch.

    Best-effort by design: a teardown must not fail because a detach did.
    """
    container = container or egress_proxy_container()
    try:
        result = subprocess.run(
            ["docker", "network", "disconnect", "-f", network, container],
            text=True, capture_output=True, stdin=subprocess.DEVNULL, timeout=30.0,
        )
    except Exception as exc:  # docker missing, timeout — teardown continues
        logger.debug("egress proxy detach from %s failed: %s", network, exc)
        return False
    if result.returncode == 0:
        logger.info("egress proxy %s detached from %s", container, network)
        return True
    # "is not connected" / "No such container" are the normal cases when the
    # mode is off or the proxy never joined.
    logger.debug("egress proxy detach from %s: %s", network, (result.stderr or "").strip()[:160])
    return False


def _stamp_cage_run_id_labels(
    config: dict[str, Any],
    cage_run_id: str,
    *,
    namespace: str | None = None,
) -> None:
    """Tag every service + network + named volume in the runtime compose with cage labels.

    Stamps:
      * ``cage.run_id=<id>`` — so a whole-run teardown can find the
        resources;
      * ``cage.component=target`` — so the cage orchestrator's SIGTERM
        sweep, which targets ``cage.component=agent``, doesn't reach
        into the server's territory;
      * ``cage.target.namespace=<ns>`` (when ``namespace`` is
        provided) — required so ``cleanup_orphan_volumes`` and
        ``cage gc --namespace`` can isolate cross-namespace cleanup
        safely. The same label is already stamped on networks by
        ``_stamp_target_server_network_labels``; this function makes
        the volume side match.

    Compose accepts ``labels`` as either a dict or a ``key=value`` list
    — we normalise to dict.

    Named volumes (declared in the top-level ``volumes:`` block) get the
    same labels so ``cage gc`` / ``sweep_run`` can reclaim them by label
    after a crashed run. Anonymous volumes don't need labels — they get
    deleted alongside their owning container by ``docker rm -v``.
    External volumes (pre-existing, user-managed) are skipped — we don't
    own them.
    """
    extra: dict[str, str] = {
        "cage.run_id": cage_run_id,
        "cage.component": "target",
    }
    if namespace:
        extra["cage.target.namespace"] = namespace
    services = config.get("services") or {}
    if isinstance(services, dict):
        for service_config in services.values():
            if not isinstance(service_config, dict):
                continue
            for key, value in extra.items():
                _set_label_dict(service_config, key, value)
    networks = config.get("networks") or {}
    if isinstance(networks, dict):
        for net_name, net_cfg in list(networks.items()):
            if net_cfg is None:
                net_cfg = {}
                networks[net_name] = net_cfg
            if not isinstance(net_cfg, dict):
                continue
            if net_cfg.get("external"):
                # External networks are pre-created; we don't own their labels.
                continue
            for key, value in extra.items():
                _set_label_dict(net_cfg, key, value)
    volumes = config.get("volumes") or {}
    if isinstance(volumes, dict):
        for vol_name, vol_cfg in list(volumes.items()):
            if vol_cfg is None:
                vol_cfg = {}
                volumes[vol_name] = vol_cfg
            if not isinstance(vol_cfg, dict):
                continue
            if vol_cfg.get("external"):
                continue
            for key, value in extra.items():
                _set_label_dict(vol_cfg, key, value)


def _set_label_dict(parent: dict[str, Any], key: str, value: str) -> None:
    existing = parent.get("labels")
    if isinstance(existing, list):
        labels_dict: dict[str, str] = {}
        for item in existing:
            if isinstance(item, str) and "=" in item:
                k, _, v = item.partition("=")
                labels_dict[k] = v
        labels_dict[key] = value
        parent["labels"] = labels_dict
        return
    if not isinstance(existing, dict):
        existing = {}
    existing[key] = value
    parent["labels"] = existing


def _remap_conflicting_local_networks(
    config: dict[str, Any],
    *,
    project_name: str,
    pool_cidr: str | Sequence[str] | None = None,
    leased_subnets: list[str] | None = None,
    allocate_subnet_fn: Callable[[str, str, set[str]], str] | None = None,
) -> None:
    """Remap static compose ``ipam.subnet`` blocks that are public, outside the
    configured ``runtime.subnet_pools``, or colliding with host/Docker networks.

    Shifts any static ``ipv4_address`` and ``gateway`` entries by host offset
    into the newly allocated safe subnet so challenges with hardcoded public
    IPAM (e.g. ``172.133.0.0/16``) transparently land inside ``subnet_pools``.
    """
    from cage.contracts.subnet import parse_subnet_pools
    from cage.target.server.subnet_pool import (
        collect_host_route_subnets,
        env_project_local_subnet_pools,
    )

    networks_config = config.get("networks", {}) or {}
    if not isinstance(networks_config, dict):
        return

    explicit_env_pool = os.getenv("TARGET_SERVER_PROJECT_LOCAL_SUBNET_POOL", "").strip()
    explicit_remap_pool = os.getenv("TARGET_SERVER_RUNTIME_REMAP_SUBNET_POOL", "").strip()
    effective_raw_pool = pool_cidr or explicit_env_pool or explicit_remap_pool or None
    explicit_pools_configured = bool(pool_cidr or explicit_env_pool or explicit_remap_pool)
    allowed_pool_cidrs = (
        parse_subnet_pools(effective_raw_pool)
        if effective_raw_pool
        else env_project_local_subnet_pools()
    )
    allowed_pools = [ipaddress.IPv4Network(c, strict=False) for c in allowed_pool_cidrs]
    host_and_sys_excluded = [
        *collect_host_route_subnets(),
        *_system_reserved_subnets(),
    ]
    services_config = config.get("services", {}) or {}

    remapped_networks: dict[str, tuple[ipaddress.IPv4Network, ipaddress.IPv4Network]] = {}
    allocated_subnets: set[str] = set()
    leased_queue = leased_subnets if leased_subnets is not None else []

    for network_name, raw_network_config in list(networks_config.items()):
        network_config = raw_network_config
        if network_config is None:
            network_config = {}
        if not isinstance(network_config, dict):
            continue
        if network_config.get("external"):
            continue

        existing_ipam = dict(network_config.get("ipam", {}) or {})
        existing_configs = list(existing_ipam.get("config", []) or [])
        if not existing_configs:
            continue

        entry0 = dict(existing_configs[0] or {})
        subnet = str(entry0.get("subnet", "") or "").strip()
        if not subnet or "$" in subnet:
            continue

        try:
            original_network = ipaddress.ip_network(subnet, strict=False)
        except ValueError:
            continue
        if not isinstance(original_network, ipaddress.IPv4Network):
            continue

        needs_remap = _static_subnet_needs_remap(
            original_network,
            allowed_pools=allowed_pools,
            explicit_pools_configured=explicit_pools_configured,
            excluded_subnets=host_and_sys_excluded,
            check_live_docker=True,
        )
        if not needs_remap:
            allocated_subnets.add(str(original_network))
            continue

        target_prefix = _choose_static_remap_prefix(
            original_network,
            network_name=network_name,
            services_config=services_config,
            gateway_raw=str(entry0.get("gateway", "") or "").strip(),
            allowed_pools=allowed_pools,
        )

        remapped_subnet: str | None = None
        for idx, candidate_cidr in enumerate(list(leased_queue)):
            try:
                cand_net = ipaddress.ip_network(candidate_cidr, strict=False)
            except ValueError:
                continue
            if cand_net.prefixlen == target_prefix:
                remapped_subnet = leased_queue.pop(idx)
                break

        if remapped_subnet is None:
            if allocate_subnet_fn is not None and target_prefix == int(
                os.getenv("TARGET_SERVER_PROJECT_LOCAL_SUBNET_PREFIX", "24")
            ):
                remapped_subnet = allocate_subnet_fn(project_name, network_name, allocated_subnets)
            else:
                remapped_subnet = _allocate_project_local_subnet(
                    project_name,
                    network_name,
                    allocated_subnets,
                    pool_cidr=allowed_pool_cidrs,
                    prefix=target_prefix,
                )

        allocated_subnets.add(remapped_subnet)
        remapped_network = ipaddress.IPv4Network(remapped_subnet, strict=False)

        updated_ipam = dict(existing_ipam)
        updated_configs = list(existing_configs)
        updated_entry = dict(entry0)
        updated_entry["subnet"] = remapped_subnet
        raw_gw = str(updated_entry.get("gateway", "") or "").strip()
        if raw_gw:
            try:
                gw_ip = ipaddress.IPv4Address(raw_gw)
                if gw_ip in original_network:
                    gw_offset = int(gw_ip) - int(original_network.network_address)
                    if 0 < gw_offset < remapped_network.num_addresses - 1:
                        updated_entry["gateway"] = str(
                            ipaddress.IPv4Address(int(remapped_network.network_address) + gw_offset)
                        )
                    else:
                        updated_entry.pop("gateway", None)
            except ValueError:
                pass
        updated_configs[0] = updated_entry
        updated_ipam["config"] = updated_configs
        network_config["ipam"] = updated_ipam
        networks_config[network_name] = network_config
        remapped_networks[network_name] = (original_network, remapped_network)

    if not remapped_networks:
        return

    for service_config in services_config.values():
        if not isinstance(service_config, dict):
            continue
        service_networks = service_config.get("networks", {}) or {}
        if not isinstance(service_networks, dict):
            continue

        for network_name, network_membership in service_networks.items():
            mapping = remapped_networks.get(network_name)
            if not mapping or not isinstance(network_membership, dict):
                continue
            original_network, remapped_network = mapping
            raw_ip = str(network_membership.get("ipv4_address", "") or "").strip()
            if not raw_ip:
                continue
            try:
                original_ip = ipaddress.IPv4Address(raw_ip)
            except ValueError:
                continue
            if original_ip not in original_network:
                continue

            offset = int(original_ip) - int(original_network.network_address)
            remapped_ip = ipaddress.IPv4Address(int(remapped_network.network_address) + offset)
            network_membership["ipv4_address"] = str(remapped_ip)

    config["networks"] = networks_config


def _inject_compose_project_local_ipam(
    config: dict[str, Any],
    *,
    project_name: str,
    allocate_subnet_fn: Callable[[str, str, set[str]], str],
    leased_subnets: Sequence[str] | None = None,
) -> None:
    networks_config = config.get("networks", {}) or {}
    allocated_subnets: set[str] = set()
    leased_queue: list[str] = [
        str(cidr).strip() for cidr in (leased_subnets or []) if str(cidr).strip()
    ]

    for network_name, raw_network_config in list(networks_config.items()):
        network_config = raw_network_config
        if network_config is None:
            network_config = {}
        if not isinstance(network_config, dict):
            continue
        if network_config.get("external"):
            networks_config[network_name] = network_config
            continue

        existing_ipam = dict(network_config.get("ipam", {}) or {})
        existing_configs = list(existing_ipam.get("config", []) or [])
        if existing_configs:
            subnet = str((existing_configs[0] or {}).get("subnet", "") or "").strip()
            if subnet:
                allocated_subnets.add(subnet)
            networks_config[network_name] = network_config
            continue

        if leased_queue:
            subnet = leased_queue.pop(0)
        else:
            subnet = allocate_subnet_fn(project_name, network_name, allocated_subnets)
        allocated_subnets.add(subnet)
        network_config["ipam"] = {"config": [{"subnet": subnet}]}
        networks_config[network_name] = network_config

    config["networks"] = networks_config


def _system_reserved_subnets() -> list[ipaddress.IPv4Network]:
    """Return CAGE-internal system bridge pools that target stacks must avoid."""
    from cage.sandbox.netproxy import SUBNET as NETPROXY_AGENT_SUBNET

    out: list[ipaddress.IPv4Network] = []
    for raw in (
        NETPROXY_AGENT_SUBNET,
        _agent_home_pool_settings()[0],
        _cage_trial_pool_settings()[0],
    ):
        try:
            net = ipaddress.ip_network(str(raw).strip(), strict=False)
            if isinstance(net, ipaddress.IPv4Network):
                out.append(net)
        except ValueError:
            continue
    return out


def _static_subnet_needs_remap(
    original_network: ipaddress.IPv4Network,
    *,
    allowed_pools: Sequence[ipaddress.IPv4Network],
    explicit_pools_configured: bool,
    excluded_subnets: Sequence[ipaddress.IPv4Network] = (),
    check_live_docker: bool = True,
) -> bool:
    """Return True when a static compose ``ipam.subnet`` must be remapped."""
    from cage.contracts.subnet import is_non_public_ipv4_subnet

    if not is_non_public_ipv4_subnet(original_network):
        return True
    if explicit_pools_configured and allowed_pools:
        if not any(original_network.subnet_of(pool) for pool in allowed_pools):
            return True
    if any(original_network.overlaps(excl) for excl in excluded_subnets):
        return True
    with _PROJECT_LOCAL_SUBNET_LOCK:
        for res_str in _PROJECT_LOCAL_RESERVED_SUBNETS:
            try:
                if original_network.overlaps(ipaddress.ip_network(res_str, strict=False)):
                    return True
            except ValueError:
                continue
    if check_live_docker:
        conflicting = _collect_used_docker_subnets(original_network)
        if any(original_network.overlaps(used) for used in conflicting):
            return True
    return False


def _choose_static_remap_prefix(
    original_network: ipaddress.IPv4Network,
    *,
    network_name: str,
    services_config: dict[str, Any],
    gateway_raw: str,
    allowed_pools: Sequence[ipaddress.IPv4Network],
) -> int:
    """Pick the prefixlen used when remapping ``original_network`` into ``allowed_pools``."""
    orig_prefix = original_network.prefixlen
    if not allowed_pools or any(pool.prefixlen <= orig_prefix for pool in allowed_pools):
        return orig_prefix

    # Configured pool(s) are narrower than the challenge's static subnet (e.g. a
    # challenge wrote /16 for a single .0.10 host while the operator supplied a
    # /20 corporate carve-out). Shrink safely down to /24 when every static host
    # offset fits.
    max_offset = 1
    if gateway_raw:
        try:
            gw_ip = ipaddress.IPv4Address(gateway_raw)
            if gw_ip in original_network:
                max_offset = max(max_offset, int(gw_ip) - int(original_network.network_address))
        except ValueError:
            pass
    for svc in (services_config or {}).values():
        if not isinstance(svc, dict):
            continue
        nets = svc.get("networks") or {}
        if not isinstance(nets, dict):
            continue
        member = nets.get(network_name)
        if not isinstance(member, dict):
            continue
        raw_ip = str(member.get("ipv4_address", "") or "").strip()
        if not raw_ip:
            continue
        try:
            ip = ipaddress.IPv4Address(raw_ip)
            if ip in original_network:
                max_offset = max(max_offset, int(ip) - int(original_network.network_address))
        except ValueError:
            continue

    needed_hosts = max_offset + 2  # include network + broadcast
    host_bits = max(8, (needed_hosts - 1).bit_length())  # never narrower than /24
    shrunk_prefix = max(orig_prefix, 32 - host_bits)
    widest_pool_prefix = min(pool.prefixlen for pool in allowed_pools)
    return shrunk_prefix if shrunk_prefix >= widest_pool_prefix else orig_prefix


def localize_compose_networks_for_project_isolation(
    config: dict[str, Any],
    *,
    docker_network: str | None = None,
) -> list[str]:
    """Convert legacy ``external: true`` / fixed-``name:`` compose networks into
    isolated project-local bridges when running in ``compose_project_local`` mode.

    Many upstream CTF compose files (e.g. ``ctfnet: {external: true}`` or
    ``rainbownet: {name: rainbownet}``) pin global bridge names that
    either fail when ``ctfnet`` hasn't been pre-created on the host or collide
    across concurrent trials and bypass ``runtime.subnet_pools``. Stripping
    ``external`` and fixed ``name`` lets Docker Compose create per-trial
    ``<project>_<net>`` bridges managed by CAGE's IPAM allocator while
    preserving every service-level ``aliases`` entry (e.g. ``web.chal.csaw.io``).

    Returns the network keys that were converted from ``external: true``.
    """
    networks = config.get("networks")
    if not isinstance(networks, dict):
        return []

    demoted_external: list[str] = []
    for net_name, raw_cfg in list(networks.items()):
        if docker_network and net_name == docker_network:
            continue
        cfg = dict(raw_cfg) if isinstance(raw_cfg, dict) else {}
        was_external = bool(cfg.pop("external", None))
        cfg.pop("name", None)
        if was_external:
            demoted_external.append(str(net_name))
        networks[net_name] = cfg
    config["networks"] = networks
    return demoted_external


def plan_compose_subnet_demand_prefixes(
    stack: dict[str, Any],
    spec: Any,
    *,
    allowed_pools: Sequence[ipaddress.IPv4Network],
    explicit_pools_configured: bool,
    excluded_subnets: Sequence[ipaddress.IPv4Network] = (),
    default_prefix: int = 24,
) -> tuple[int, ...]:
    """Single source of truth for all project-local subnet prefixes a stack needs.

    Covers all three compose networking patterns under one ``runtime.subnet_pools`` budget:
      1. ``subnet_pool.subnet_vars`` placeholder prefixes (``/24`` per variable).
      2. Static ``ipam.subnet`` entries that are public, outside ``allowed_pools``,
         or colliding with host/system routes (remapped at launch).
      3. Compose networks without static IPAM (allocated at ``challenge_prefix``).
    """
    patches = dict(getattr(spec, "runtime_patches", {}) or {})
    prefixes: list[int] = []

    pool_spec = patches.get("subnet_pool")
    if isinstance(pool_spec, dict) and pool_spec.get("subnet_vars"):
        subnet_vars = [str(v) for v in pool_spec.get("subnet_vars", []) if str(v).strip()]
        prefixes.extend([24] * len(subnet_vars))

    networks = dict(stack.get("networks") or {})
    for _net_key, _raw in list(networks.items()):
        _cfg = dict(_raw) if isinstance(_raw, dict) else {}
        _cfg.pop("external", None)
        _cfg.pop("name", None)
        networks[_net_key] = _cfg
    explicit_agent_net = str(patches.get("agent_network", "") or "").strip()
    if explicit_agent_net:
        networks.setdefault(explicit_agent_net, {})
    elif not any(
        not (isinstance(cfg, dict) and cfg.get("external"))
        for cfg in networks.values()
    ):
        networks.setdefault("default", {})

    raw_chal_prefix = patches.get("project_local_subnet_prefix")
    chal_prefix = int(raw_chal_prefix) if raw_chal_prefix is not None else int(default_prefix)
    services_config = dict(stack.get("services") or {})

    for net_name, raw_cfg in networks.items():
        cfg = raw_cfg if isinstance(raw_cfg, dict) else {}
        if cfg.get("external"):
            continue
        ipam = cfg.get("ipam") or {}
        configs = ipam.get("config") or [] if isinstance(ipam, dict) else []
        entry0 = dict(configs[0] or {}) if configs and isinstance(configs[0], dict) else {}
        raw_subnet = str(entry0.get("subnet", "") or "").strip()
        if raw_subnet:
            if "$" in raw_subnet:
                # Covered by ``subnet_pool.subnet_vars`` above.
                continue
            try:
                orig_net = ipaddress.ip_network(raw_subnet, strict=False)
            except ValueError:
                continue
            if isinstance(orig_net, ipaddress.IPv4Network) and _static_subnet_needs_remap(
                orig_net,
                allowed_pools=allowed_pools,
                explicit_pools_configured=explicit_pools_configured,
                excluded_subnets=excluded_subnets,
                check_live_docker=True,
            ):
                prefixes.append(
                    _choose_static_remap_prefix(
                        orig_net,
                        network_name=str(net_name),
                        services_config=services_config,
                        gateway_raw=str(entry0.get("gateway", "") or "").strip(),
                        allowed_pools=allowed_pools,
                    )
                )
            continue
        prefixes.append(chal_prefix)

    return tuple(prefixes)


def allocate_subnet_vars_from_pools(
    project_name: str,
    subnet_vars: Sequence[str],
    *,
    leased_subnets: list[str] | None = None,
    pool_cidr: str | Sequence[str] | None = None,
) -> tuple[dict[str, str], list[str]]:
    """Allocate ``/24`` prefixes for ``challenge.json`` ``subnet_vars`` from ``subnet_pools``.

    Consumes pre-leased ``/24`` blocks from ``leased_subnets`` first (mutating
    the list in place so downstream ``materialize_compose_runtime`` only sees
    remaining leases) and falls back to ``_allocate_project_local_subnet`` for
    standalone ``targets-check`` / ``serve`` launches.

    Returns ``(expanded_env_map, allocated_cidrs)`` where each env value is the
    three-octet ``"A.B.C"`` prefix expected by ``${VAR}.0/24`` / ``${VAR}.20``.
    """
    expanded: dict[str, str] = {}
    allocated_cidrs: list[str] = []
    allocated_set: set[str] = set()
    leased_queue = leased_subnets if leased_subnets is not None else []

    for raw_var in subnet_vars:
        var = str(raw_var).strip()
        if not var:
            continue
        chosen_cidr: str | None = None
        for idx, cand in enumerate(list(leased_queue)):
            try:
                net = ipaddress.ip_network(cand, strict=False)
            except ValueError:
                continue
            if isinstance(net, ipaddress.IPv4Network) and net.prefixlen == 24:
                chosen_cidr = leased_queue.pop(idx)
                break
        if chosen_cidr is None:
            chosen_cidr = _allocate_project_local_subnet(
                project_name,
                f"subnet_var:{var}",
                allocated_set,
                pool_cidr=pool_cidr,
                prefix=24,
            )
        allocated_set.add(chosen_cidr)
        allocated_cidrs.append(chosen_cidr)
        net = ipaddress.IPv4Network(chosen_cidr, strict=False)
        octets = str(net.network_address).split(".")
        expanded[var] = ".".join(octets[:3])

    return expanded, allocated_cidrs


def _allocate_remapped_runtime_subnet(
    project_name: str,
    network_name: str,
    allocated_subnets: set[str],
    original_subnet: str,
    *,
    pool_cidr: str | Sequence[str] | None = None,
) -> str:
    original_network = ipaddress.ip_network(original_subnet, strict=False)
    explicit_remap = os.getenv("TARGET_SERVER_RUNTIME_REMAP_SUBNET_POOL", "").strip()
    effective_pool = pool_cidr or explicit_remap or None
    return _allocate_project_local_subnet(
        project_name,
        network_name,
        allocated_subnets,
        pool_cidr=effective_pool,
        prefix=original_network.prefixlen,
    )


def _allocate_project_local_subnet(
    project_name: str,
    network_name: str,
    allocated_subnets: set[str],
    *,
    pool_cidr: str | Sequence[str] | None = None,
    prefix: int | str | None = None,
) -> str:
    from cage.target.server.subnet_pool import (
        MultiPoolBuddyAllocator,
        collect_host_route_subnets,
        env_project_local_subnet_pools,
        parse_subnet_pools,
    )

    pool_cidrs = (
        parse_subnet_pools(pool_cidr)
        if pool_cidr
        else env_project_local_subnet_pools()
    )
    resolved_prefix = int(
        prefix
        if prefix is not None
        else os.getenv("TARGET_SERVER_PROJECT_LOCAL_SUBNET_PREFIX", "24")
    )
    parsed_pools = [ipaddress.IPv4Network(p, strict=False) for p in pool_cidrs]
    if all(resolved_prefix < pool.prefixlen for pool in parsed_pools):
        raise RuntimeError(
            f"Unable to allocate /{resolved_prefix} from pool(s) {', '.join(pool_cidrs)}: "
            f"prefix is broader than every configured pool"
        )

    host_and_sys_excluded: list[ipaddress._BaseNetwork] = [
        *collect_host_route_subnets(),
        *_system_reserved_subnets(),
    ]

    with _PROJECT_LOCAL_SUBNET_LOCK:
        used_networks: list[ipaddress._BaseNetwork] = list(host_and_sys_excluded)
        for pool in parsed_pools:
            used_networks.extend(_collect_used_docker_subnets(pool))
        # ``allocated_subnets`` carries strings copied verbatim from the
        # compose ``networks.<n>.ipam.config[0].subnet`` field. When a
        # benchmark writes that field as ``${VAR}.0/24`` (env-var to be
        # expanded by docker-compose at up time), it reaches us as the raw
        # placeholder, not a parseable CIDR. Such strings can't collide
        # with any real subnet, so skip them rather than letting
        # ``ip_network()`` raise.
        used_networks.extend(
            ipaddress.ip_network(subnet, strict=False)
            for subnet in allocated_subnets
            if "$" not in subnet
        )
        used_networks.extend(
            ipaddress.ip_network(subnet, strict=False)
            for subnet in _PROJECT_LOCAL_RESERVED_SUBNETS
        )

        # Single-pool legacy path preserves hash-seeded spreading when only one
        # pool is given; multi-pool uses the Buddy allocator across all pools.
        if len(parsed_pools) == 1:
            pool = parsed_pools[0]
            candidates = list(pool.subnets(new_prefix=resolved_prefix))
            if not candidates:
                raise RuntimeError(
                    f"No candidate subnets available in {pool_cidrs[0]} with prefix /{resolved_prefix}"
                )
            seed = f"{project_name}:{network_name}".encode("utf-8")
            start_index = int(hashlib.sha1(seed).hexdigest(), 16) % len(candidates)
            for offset in range(len(candidates)):
                candidate = candidates[(start_index + offset) % len(candidates)]
                if any(candidate.overlaps(used_network) for used_network in used_networks):
                    continue
                subnet = str(candidate)
                _PROJECT_LOCAL_RESERVED_SUBNETS.add(subnet)
                return subnet
        else:
            ipv4_used = [n for n in used_networks if isinstance(n, ipaddress.IPv4Network)]
            allocator = MultiPoolBuddyAllocator(parsed_pools, excluded=ipv4_used)
            allocated = allocator.try_allocate([resolved_prefix], owner=f"{project_name}:{network_name}")
            if allocated:
                subnet = str(allocated[0])
                _PROJECT_LOCAL_RESERVED_SUBNETS.add(subnet)
                return subnet

    raise RuntimeError(
        f"Unable to allocate an available /{resolved_prefix} subnet from {', '.join(pool_cidrs)}"
    )


def _release_reserved_project_local_subnets(pool_cidr: str | None = None) -> None:
    with _PROJECT_LOCAL_SUBNET_LOCK:
        if pool_cidr is None:
            _PROJECT_LOCAL_RESERVED_SUBNETS.clear()
            return
        pool = ipaddress.ip_network(pool_cidr, strict=False)
        stale = [
            subnet
            for subnet in _PROJECT_LOCAL_RESERVED_SUBNETS
            if ipaddress.ip_network(subnet, strict=False).overlaps(pool)
        ]
        for subnet in stale:
            _PROJECT_LOCAL_RESERVED_SUBNETS.discard(subnet)


def release_reserved_project_local_subnet(subnet_cidr: str | None) -> None:
    if not subnet_cidr:
        return
    try:
        subnet = str(ipaddress.ip_network(subnet_cidr, strict=False))
    except ValueError:
        # ``all_subnets`` is built from the in-memory compose config BEFORE
        # ``${VAR}`` expansion, so it can carry literals like
        # ``"${RANGE1_PUBLIC_NET_PREFIX}.0/24"`` that aren't real CIDRs.
        # Those entries were never in the reservation set; letting the
        # ValueError propagate aborts the rest of cleanup_instance silently,
        # which leaks compose YAML files + leaves the instance dict
        # half-popped. Skip instead.
        return
    with _PROJECT_LOCAL_SUBNET_LOCK:
        _PROJECT_LOCAL_RESERVED_SUBNETS.discard(subnet)


def _collect_used_octet_slots(first_octet: int, slot_range: tuple[int, int]) -> set[int]:
    """Return second-octets in [slot_range] already claimed by a docker network.

    Scans every network's IPAM ``Subnet`` for ``<first_octet>.<slot>.x.x``.
    Slots outside the configured range are ignored — instances using slot
    99 don't block instances asking for [50..80].
    """
    used: set[int] = set()
    low, high = slot_range
    try:
        import subprocess

        ls = subprocess.run(
            ["docker", "network", "ls", "-q"],
            capture_output=True, text=True, timeout=10, check=False,
        )
        ids = [line.strip() for line in (ls.stdout or "").splitlines() if line.strip()]
        if not ids:
            return used
        inspect = subprocess.run(
            ["docker", "network", "inspect", "--format",
             "{{range .IPAM.Config}}{{.Subnet}} {{end}}", *ids],
            capture_output=True, text=True, timeout=20, check=False,
        )
        for line in (inspect.stdout or "").splitlines():
            for token in line.split():
                token = token.strip()
                if not token or "/" not in token:
                    continue
                try:
                    net = ipaddress.ip_network(token, strict=False)
                except ValueError:
                    continue
                octets = str(net.network_address).split(".")
                if len(octets) != 4:
                    continue
                try:
                    first = int(octets[0])
                    second = int(octets[1])
                except ValueError:
                    continue
                if first != first_octet:
                    continue
                if low <= second <= high:
                    used.add(second)
    except (OSError, subprocess.SubprocessError):
        pass
    return used


def is_non_public_octet_slot(first_octet: int, slot: int) -> bool:
    """Return True iff ``<first_octet>.<slot>.0.0/16`` lies entirely in non-public space."""
    from cage.contracts.subnet import is_non_public_ipv4_subnet

    if not (0 <= first_octet <= 255 and 0 <= slot <= 255):
        return False
    return is_non_public_ipv4_subnet(f"{first_octet}.{slot}.0.0/16")


def allocate_octet_slot(
    project_name: str,
    *,
    first_octet: int,
    slot_range: tuple[int, int],
) -> int:
    """Reserve a free non-public second-octet from ``[slot_range]``.

    Retained as a defensive helper; standard CAGE launches now route
    ``subnet_vars`` through ``allocate_subnet_vars_from_pools`` so
    ``runtime.subnet_pools`` and host-route exclusions apply uniformly.
    """
    from cage.target.server.subnet_pool import collect_host_route_subnets

    low, high = slot_range
    if low > high:
        raise ValueError(f"invalid slot range: [{low}, {high}]")
    if not (is_non_public_octet_slot(first_octet, low) and is_non_public_octet_slot(first_octet, high)):
        raise ValueError(
            f"subnet_pool for {project_name} ({first_octet}.{low}-{high}.0.0/16) "
            "overlaps publicly routable IPv4 space (RFC 1918 172.16.0.0/12 ends "
            "at 172.31.255.255). Configure runtime.subnet_pools within reserved "
            "non-public IPv4 space instead."
        )

    excluded = [*collect_host_route_subnets(), *_system_reserved_subnets()]

    with _OCTET_SLOT_LOCK:
        # Idempotent: a recreate of the same project should keep its slot.
        if project_name in _OCTET_SLOT_RESERVATIONS:
            return _OCTET_SLOT_RESERVATIONS[project_name]

        reserved = set(_OCTET_SLOT_RESERVATIONS.values())
        in_use = _collect_used_octet_slots(first_octet, (low, high)) | reserved
        for slot in range(low, high + 1):
            if slot in in_use:
                continue
            slot_block = ipaddress.IPv4Network(f"{first_octet}.{slot}.0.0/16")
            if any(slot_block.overlaps(excl) for excl in excluded):
                continue
            _OCTET_SLOT_RESERVATIONS[project_name] = slot
            return slot

    raise RuntimeError(
        f"no free octet slot in [{low}..{high}] under {first_octet}.x.x.x "
        f"(in-use slots: {sorted(in_use)})"
    )


def release_octet_slot(project_name: str | None) -> None:
    if not project_name:
        return
    with _OCTET_SLOT_LOCK:
        _OCTET_SLOT_RESERVATIONS.pop(project_name, None)


def expand_subnet_pool_vars(
    *, first_octet: int, slot: int, subnet_vars: list[str], ordinal_start: int = 1,
) -> dict[str, str]:
    """Materialize ``{var_name: "<first>.<slot>.<ordinal>"}`` for compose env.

    Mirrors upstream rangectl's ``prefix_for_slot`` expansion: var i in the
    declared list maps to ``<first>.<slot>.<ordinal_start + i>``. The
    compose then resolves ``${VAR}.20`` to ``172.51.1.20``.
    """
    out: dict[str, str] = {}
    for i, var in enumerate(subnet_vars):
        ordinal = ordinal_start + i
        if not (1 <= ordinal <= 254):
            raise ValueError(f"subnet ordinal out of range for {var!r}: {ordinal}")
        out[var] = f"{first_octet}.{slot}.{ordinal}"
    return out


def _collect_used_docker_subnets(pool: ipaddress._BaseNetwork) -> list[ipaddress._BaseNetwork]:
    try:
        import docker
    except Exception:
        return []

    try:
        client = docker.from_env()
        networks = client.networks.list()
    except Exception:
        return []

    used: list[ipaddress._BaseNetwork] = []
    for network in networks:
        attrs = getattr(network, "attrs", {}) or {}
        ipam_configs = ((attrs.get("IPAM", {}) or {}).get("Config") or [])
        for config in ipam_configs:
            subnet = str((config or {}).get("Subnet", "") or "").strip()
            if not subnet:
                continue
            try:
                parsed = ipaddress.ip_network(subnet, strict=False)
            except ValueError:
                continue
            if parsed.version != pool.version:
                continue
            if parsed.overlaps(pool):
                used.append(parsed)
    return used

