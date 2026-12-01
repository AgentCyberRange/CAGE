"""Multi-pool Buddy subnet allocator, capacity planner, and backpressure lease pool.

Unifies three concerns for project-local Docker networks:

1. **Supply (multi-pool)** — users configure one or more CIDR pools
   (e.g. ``10.220.0.0/14``, ``172.31.0.0/16``, ``198.18.0.0/15``). Existing
   Docker networks, host routes, and CAGE system pools are subtracted via exact
   CIDR set subtraction to obtain maximal aligned free blocks.
2. **Demand (per-task)** — each task declares only the prefix size(s) it needs
   (e.g. ``(24,)``, ``(16,)``, or ``(24, 28)`` for multi-network stacks).
3. **Scheduling (capacity + backpressure)** — preflight verifies single-task
   feasibility across all demand shapes and summarizes the three key figures
   (max single-task subnet, demand distribution, total pool capacity). At run
   time, :class:`SubnetLeasePool` issues atomic all-or-nothing Buddy leases with
   distribution-aware partition protection and anti-starvation draining.
"""

from __future__ import annotations

import ipaddress
import logging
import math
import os
import re
import subprocess
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Iterable, Sequence

logger = logging.getLogger("cage.target.server.subnet_pool")

DEFAULT_PROJECT_LOCAL_SUBNET_POOL = "172.31.0.0/16"
DEFAULT_PROJECT_LOCAL_SUBNET_PREFIX = 24
MIN_ALLOCATABLE_PREFIX = 8
MAX_ALLOCATABLE_PREFIX = 30

_IPV4_CIDR_RE = re.compile(r"^(\d{1,3}(?:\.\d{1,3}){3})(?:/(\d{1,2}))?$")


def parse_subnet_pools(
    raw: Sequence[str] | str | None,
    *,
    default: Sequence[str] = (DEFAULT_PROJECT_LOCAL_SUBNET_POOL,),
) -> tuple[str, ...]:
    """Parse and validate one or more IPv4 CIDR pools.

    Accepts a YAML list/tuple of CIDRs or a comma/whitespace-separated string.
    Returns normalized CIDR strings in order, deduplicated.
    """
    items: list[str] = []
    if raw is None:
        items = []
    elif isinstance(raw, str):
        for token in re.split(r"[\s,;]+", raw.strip()):
            if token:
                items.append(token)
    else:
        for entry in raw:
            text = str(entry or "").strip()
            if not text:
                continue
            for token in re.split(r"[\s,;]+", text):
                if token:
                    items.append(token)

    if not items:
        items = [str(x).strip() for x in default if str(x).strip()]

    normalized: list[str] = []
    seen: set[str] = set()
    for item in items:
        try:
            net = ipaddress.ip_network(item, strict=False)
        except ValueError as exc:
            raise ValueError(f"Invalid subnet pool CIDR {item!r}: {exc}") from exc
        if not isinstance(net, ipaddress.IPv4Network):
            raise ValueError(f"Only IPv4 subnet pools are supported, got {item!r}")
        if net.prefixlen < MIN_ALLOCATABLE_PREFIX or net.prefixlen > MAX_ALLOCATABLE_PREFIX:
            raise ValueError(
                f"Subnet pool {item!r} prefix /{net.prefixlen} outside supported "
                f"range /{MIN_ALLOCATABLE_PREFIX}..//{MAX_ALLOCATABLE_PREFIX}"
            )
        canon = str(net)
        if canon not in seen:
            seen.add(canon)
            normalized.append(canon)
    return tuple(normalized)


def env_project_local_subnet_pools() -> tuple[str, ...]:
    """Read project-local subnet pool(s) from environment (supports comma-separated list)."""
    raw = os.getenv("TARGET_SERVER_PROJECT_LOCAL_SUBNET_POOL", "").strip()
    return parse_subnet_pools(raw or None)


def collect_host_route_subnets() -> list[ipaddress.IPv4Network]:
    """Return non-default IPv4 CIDRs present in the host routing table.

    Protects corporate LANs, VPN tunnels, and host interfaces from being
    allocated to target bridges. Returns an empty list if ``ip`` is unavailable.
    """
    try:
        proc = subprocess.run(
            ["ip", "-4", "route", "show"],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if proc.returncode != 0:
        return []

    routes: list[ipaddress.IPv4Network] = []
    for line in proc.stdout.splitlines():
        parts = line.strip().split()
        if not parts:
            continue
        dest = parts[0]
        if dest in {"default", "unreachable", "blackhole", "prohibit", "local", "broadcast"}:
            continue
        match = _IPV4_CIDR_RE.match(dest)
        if not match:
            continue
        cidr_str = dest if match.group(2) is not None else f"{match.group(1)}/32"
        try:
            net = ipaddress.IPv4Network(cidr_str, strict=False)
        except ValueError:
            continue
        if net.prefixlen < MIN_ALLOCATABLE_PREFIX:
            continue
        routes.append(net)
    return list(ipaddress.collapse_addresses(routes))


def subtract_cidrs(
    pools: Sequence[ipaddress.IPv4Network],
    excluded: Sequence[ipaddress.IPv4Network],
) -> list[ipaddress.IPv4Network]:
    """Compute maximal aligned free IPv4 blocks: ``collapse(union(pools) - union(excluded))``."""
    if not pools:
        return []
    current = list(ipaddress.collapse_addresses(pools))
    if not excluded:
        return current
    excl_collapsed = list(ipaddress.collapse_addresses(excluded))

    for ex in excl_collapsed:
        next_blocks: list[ipaddress.IPv4Network] = []
        for blk in current:
            if not blk.overlaps(ex):
                next_blocks.append(blk)
            elif ex.prefixlen <= blk.prefixlen:
                # ``ex`` completely covers ``blk``.
                continue
            else:
                next_blocks.extend(blk.address_exclude(ex))
        current = next_blocks
        if not current:
            break
    return list(ipaddress.collapse_addresses(current))


def _buddy_of(net: ipaddress.IPv4Network) -> ipaddress.IPv4Network | None:
    """Return the binary buddy network of ``net`` at the same prefix length."""
    if net.prefixlen <= MIN_ALLOCATABLE_PREFIX:
        return None
    size = net.num_addresses
    buddy_addr = int(net.network_address) ^ size
    return ipaddress.IPv4Network((buddy_addr, net.prefixlen), strict=True)


def _aligned_ancestor(
    net: ipaddress.IPv4Network, target_prefix: int
) -> ipaddress.IPv4Network:
    """Return the aligned ``/target_prefix`` supernet containing ``net``."""
    if target_prefix > net.prefixlen:
        raise ValueError(
            f"target_prefix /{target_prefix} narrower than network {net}"
        )
    if target_prefix == net.prefixlen:
        return net
    return net.supernet(new_prefix=target_prefix)


@dataclass(frozen=True)
class SubnetDemand:
    """Immutable subnet demand profile for a single trial.

    ``prefixes`` is stored sorted ascending (largest subnet first, e.g.
    ``(16,)``, ``(24,)``, or ``(24, 28)``). An empty tuple means the trial needs
    no project-local dynamic subnets.
    """

    prefixes: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        normalized: list[int] = []
        for p in self.prefixes:
            val = int(p)
            if val < MIN_ALLOCATABLE_PREFIX or val > MAX_ALLOCATABLE_PREFIX:
                raise ValueError(
                    f"Unsupported subnet prefix /{val} (expected /{MIN_ALLOCATABLE_PREFIX}..//{MAX_ALLOCATABLE_PREFIX})"
                )
            normalized.append(val)
        object.__setattr__(self, "prefixes", tuple(sorted(normalized)))

    @property
    def is_empty(self) -> bool:
        return len(self.prefixes) == 0

    @property
    def max_subnet_prefix(self) -> int | None:
        """Widest single subnet required by this task (smallest prefixlen)."""
        return self.prefixes[0] if self.prefixes else None

    @property
    def total_addresses(self) -> int:
        return sum(1 << (32 - p) for p in self.prefixes)

    def format_short(self) -> str:
        if not self.prefixes:
            return "none"
        counts = Counter(self.prefixes)
        parts = [
            f"/{p}x{n}" if n > 1 else f"/{p}"
            for p, n in sorted(counts.items())
        ]
        return "+".join(parts)


class MultiPoolBuddyAllocator:
    """Variable-prefix binary-buddy allocator spanning multiple CIDR pools.

    Properties:
      - **Best-Fit splitting**: a ``/24`` request prefers existing ``/24``
        buckets, then ``/23``, etc., preserving intact ``/16`` blocks.
      - **Automatic coalescing**: releasing a block recursively merges with its
        binary buddy up to the boundaries of ``initial_free_blocks``.
      - **Atomic multi-prefix allocation**: all-or-nothing across all prefixes
        requested for one trial (deadlock-free).
      - **Draining barriers**: marking a fragmented ``/P`` ancestor as draining
        stops new smaller blocks from entering it until it empties and coalesces
        into a full ``/P`` block for a waiting large-subnet task.
    """

    def __init__(
        self,
        pools: Sequence[str | ipaddress.IPv4Network],
        *,
        excluded: Sequence[str | ipaddress.IPv4Network] = (),
    ) -> None:
        pool_nets = tuple(
            p if isinstance(p, ipaddress.IPv4Network) else ipaddress.IPv4Network(p, strict=False)
            for p in pools
        )
        excl_nets = tuple(
            e if isinstance(e, ipaddress.IPv4Network) else ipaddress.IPv4Network(e, strict=False)
            for e in excluded
        )
        self.configured_pools: tuple[ipaddress.IPv4Network, ...] = pool_nets
        self.excluded_networks: tuple[ipaddress.IPv4Network, ...] = tuple(
            ipaddress.collapse_addresses(excl_nets)
        )
        self.initial_free_blocks: tuple[ipaddress.IPv4Network, ...] = tuple(
            subtract_cidrs(pool_nets, excl_nets)
        )
        self._free_buckets: dict[int, set[ipaddress.IPv4Network]] = {
            p: set() for p in range(MIN_ALLOCATABLE_PREFIX, MAX_ALLOCATABLE_PREFIX + 1)
        }
        for blk in self.initial_free_blocks:
            if blk.prefixlen < MIN_ALLOCATABLE_PREFIX:
                for sub in blk.subnets(new_prefix=MIN_ALLOCATABLE_PREFIX):
                    self._free_buckets[MIN_ALLOCATABLE_PREFIX].add(sub)
            elif blk.prefixlen <= MAX_ALLOCATABLE_PREFIX:
                self._free_buckets[blk.prefixlen].add(blk)
        self._allocated: dict[ipaddress.IPv4Network, str] = {}
        self._draining_ancestors: set[ipaddress.IPv4Network] = set()

    def clone_fresh(self) -> "MultiPoolBuddyAllocator":
        """Return an independent allocator over the same initial free blocks."""
        return MultiPoolBuddyAllocator(
            self.initial_free_blocks,
            excluded=(),
        )

    @property
    def total_addresses(self) -> int:
        return sum(blk.num_addresses for blk in self.initial_free_blocks)

    @property
    def max_supply_prefix(self) -> int | None:
        if not self.initial_free_blocks:
            return None
        return min(blk.prefixlen for blk in self.initial_free_blocks)

    @property
    def allocated_blocks(self) -> dict[ipaddress.IPv4Network, str]:
        return dict(self._allocated)

    @property
    def draining_ancestors(self) -> frozenset[ipaddress.IPv4Network]:
        return frozenset(self._draining_ancestors)

    def total_capacity_for_prefix(self, prefix: int) -> int:
        """Total aligned ``/prefix`` blocks contained in initial free space."""
        return sum(
            1 << (prefix - blk.prefixlen)
            for blk in self.initial_free_blocks
            if blk.prefixlen <= prefix
        )

    def free_capacity_for_prefix(self, prefix: int) -> int:
        """Aligned ``/prefix`` blocks currently available without further release."""
        total = 0
        for p in range(MIN_ALLOCATABLE_PREFIX, prefix + 1):
            bucket = self._free_buckets[p]
            if bucket:
                total += len(bucket) * (1 << (prefix - p))
        return total

    def _is_within_initial_free(self, net: ipaddress.IPv4Network) -> bool:
        return any(net.subnet_of(base) for base in self.initial_free_blocks)

    def _is_blocked_by_drain(self, blk: ipaddress.IPv4Network, req_prefix: int) -> bool:
        if not self._draining_ancestors:
            return False
        for anc in self._draining_ancestors:
            if req_prefix > anc.prefixlen and blk.subnet_of(anc):
                return True
        return False

    def _has_clear_subblock(
        self,
        blk: ipaddress.IPv4Network,
        req_prefix: int,
        live_used: Sequence[ipaddress.IPv4Network],
    ) -> bool:
        if not live_used:
            return True
        if not any(blk.overlaps(u) for u in live_used):
            return True
        if blk.prefixlen == req_prefix:
            return False
        # Check if any external network completely covers ``blk``.
        if any(u.prefixlen <= blk.prefixlen and blk.subnet_of(u) for u in live_used):
            return False
        left, right = blk.subnets(prefixlen_diff=1)
        return self._has_clear_subblock(left, req_prefix, live_used) or self._has_clear_subblock(
            right, req_prefix, live_used
        )

    def _pick_free_block(
        self,
        req_prefix: int,
        *,
        live_used: Sequence[ipaddress.IPv4Network],
        respect_draining: bool,
    ) -> ipaddress.IPv4Network | None:
        # Best-Fit: scan from exact prefix upwards so smaller blocks stay
        # packed inside already-split ancestors and leave larger blocks intact.
        for cur in range(req_prefix, MIN_ALLOCATABLE_PREFIX - 1, -1):
            bucket = self._free_buckets[cur]
            if not bucket:
                continue
            for blk in sorted(bucket):
                if respect_draining and self._is_blocked_by_drain(blk, req_prefix):
                    continue
                if live_used and not self._has_clear_subblock(blk, req_prefix, live_used):
                    continue
                return blk
        return None

    def _split_and_take(
        self,
        blk: ipaddress.IPv4Network,
        req_prefix: int,
        *,
        live_used: Sequence[ipaddress.IPv4Network],
        respect_draining: bool,
    ) -> ipaddress.IPv4Network | None:
        self._free_buckets[blk.prefixlen].remove(blk)
        cur = blk
        siblings_pushed: list[ipaddress.IPv4Network] = []
        while cur.prefixlen < req_prefix:
            left, right = cur.subnets(prefixlen_diff=1)
            left_ok = (
                not (respect_draining and self._is_blocked_by_drain(left, req_prefix))
                and (not live_used or self._has_clear_subblock(left, req_prefix, live_used))
            )
            right_ok = (
                not (respect_draining and self._is_blocked_by_drain(right, req_prefix))
                and (not live_used or self._has_clear_subblock(right, req_prefix, live_used))
            )
            if left_ok:
                self._free_buckets[right.prefixlen].add(right)
                siblings_pushed.append(right)
                cur = left
            elif right_ok:
                self._free_buckets[left.prefixlen].add(left)
                siblings_pushed.append(left)
                cur = right
            else:
                # Defensive rollback if draining blocked both halves mid-descent.
                self._free_buckets[cur.prefixlen].add(cur)
                for sib in reversed(siblings_pushed):
                    self._free_buckets[sib.prefixlen].discard(sib)
                    self._insert_and_coalesce(sib)
                self._free_buckets[cur.prefixlen].discard(cur)
                self._insert_and_coalesce(cur)
                return None
        return cur

    def try_allocate(
        self,
        prefixes: Sequence[int],
        *,
        owner: str = "",
        live_used: Sequence[ipaddress.IPv4Network] = (),
        respect_draining: bool = True,
    ) -> list[ipaddress.IPv4Network] | None:
        """Atomically allocate one block per requested prefix, or roll back completely."""
        if not prefixes:
            return []
        ordered = sorted(int(p) for p in prefixes)
        acquired: list[ipaddress.IPv4Network] = []
        for req_prefix in ordered:
            blk = self._pick_free_block(
                req_prefix,
                live_used=live_used,
                respect_draining=respect_draining,
            )
            if blk is None:
                if acquired:
                    self.release(acquired)
                return None
            chosen = self._split_and_take(
                blk,
                req_prefix,
                live_used=live_used,
                respect_draining=respect_draining,
            )
            if chosen is None:
                if acquired:
                    self.release(acquired)
                return None
            self._allocated[chosen] = owner
            acquired.append(chosen)
        return acquired

    def _insert_and_coalesce(self, net: ipaddress.IPv4Network) -> ipaddress.IPv4Network:
        cur = net
        while cur.prefixlen > MIN_ALLOCATABLE_PREFIX:
            buddy = _buddy_of(cur)
            if buddy is None or buddy not in self._free_buckets[cur.prefixlen]:
                break
            parent = cur.supernet(prefixlen_diff=1)
            if not self._is_within_initial_free(parent):
                break
            self._free_buckets[cur.prefixlen].remove(buddy)
            cur = parent
        self._free_buckets[cur.prefixlen].add(cur)
        return cur

    def release(self, blocks: Iterable[ipaddress.IPv4Network | str]) -> None:
        """Release allocated blocks back to the Buddy pool and coalesce buddies."""
        for raw in blocks:
            net = (
                raw
                if isinstance(raw, ipaddress.IPv4Network)
                else ipaddress.IPv4Network(raw, strict=False)
            )
            if net not in self._allocated:
                continue
            del self._allocated[net]
            self._insert_and_coalesce(net)
        self._prune_fulfilled_drains()

    def _is_ancestor_completely_free(self, anc: ipaddress.IPv4Network) -> bool:
        for p in range(MIN_ALLOCATABLE_PREFIX, anc.prefixlen + 1):
            for free_blk in self._free_buckets[p]:
                if anc.subnet_of(free_blk):
                    return True
        return False

    def _prune_fulfilled_drains(self) -> None:
        if not self._draining_ancestors:
            return
        done = [
            anc
            for anc in self._draining_ancestors
            if self._is_ancestor_completely_free(anc)
        ]
        for anc in done:
            self._draining_ancestors.discard(anc)

    def pick_drain_candidate(
        self,
        target_prefix: int,
        *,
        max_active_drains: int = 1,
    ) -> ipaddress.IPv4Network | None:
        """Mark the least-occupied fragmented ``/target_prefix`` ancestor as draining.

        Prevents starvation of large-subnet tasks by continuous smaller-subnet
        churn while keeping all other ancestors open to smaller tasks.
        """
        existing = [a for a in self._draining_ancestors if a.prefixlen == target_prefix]
        if len(existing) >= max(1, max_active_drains):
            return existing[0]

        best_anc: ipaddress.IPv4Network | None = None
        best_count: int | None = None

        for base in self.initial_free_blocks:
            if base.prefixlen > target_prefix:
                continue
            for anc in base.subnets(new_prefix=target_prefix):
                if anc in self._draining_ancestors:
                    continue
                if self._is_ancestor_completely_free(anc):
                    continue
                if anc in self._allocated:
                    # Occupied by a single full-size allocation — not fragmented.
                    continue
                active_children = [
                    blk
                    for blk in self._allocated
                    if blk.prefixlen > target_prefix and blk.subnet_of(anc)
                ]
                if not active_children:
                    continue
                count = len(active_children)
                if best_count is None or count < best_count:
                    best_count = count
                    best_anc = anc

        if best_anc is not None:
            self._draining_ancestors.add(best_anc)
        return best_anc


@dataclass(frozen=True)
class DemandBucket:
    """Summary of tasks sharing one subnet demand profile."""

    demand: SubnetDemand
    sample_count: int
    trial_count: int
    max_homogeneous_concurrency: int
    single_task_feasible: bool


@dataclass(frozen=True)
class SubnetCapacityReport:
    """Preflight summary of the three key subnet-scheduling figures:

    1. ``max_task_subnet_prefix`` — widest single subnet required by any task.
    2. ``distribution`` — per-demand task/trial distribution.
    3. ``total_addresses`` / ``capacity_by_prefix`` — total usable pool capacity.
    """

    configured_pools: tuple[str, ...]
    excluded_networks: tuple[str, ...]
    free_blocks: tuple[str, ...]
    total_addresses: int
    max_supply_prefix: int | None
    capacity_by_prefix: dict[int, int]
    max_task_subnet_prefix: int | None
    max_task_demand: SubnetDemand | None
    max_task_sample_id: str
    distribution: tuple[DemandBucket, ...]
    requested_concurrency: int
    feasible: bool
    infeasible_demands: tuple[SubnetDemand, ...]
    needs_backpressure: bool

    def format_summary(self) -> str:
        pools_text = ", ".join(self.configured_pools) or "(none)"
        max_task_text = (
            f"/{self.max_task_subnet_prefix} "
            f"({1 << (32 - self.max_task_subnet_prefix):,} IPs, sample={self.max_task_sample_id})"
            if self.max_task_subnet_prefix is not None
            else "none"
        )
        dist_parts = [
            f"{b.demand.format_short()}: {b.sample_count} sample(s) / {b.trial_count} trial(s) "
            f"(max_homog_conc={b.max_homogeneous_concurrency})"
            for b in self.distribution
        ]
        dist_text = "; ".join(dist_parts) or "none"
        cap_parts = [
            f"/{p}={n}" for p, n in sorted(self.capacity_by_prefix.items())
        ]
        cap_text = ", ".join(cap_parts) or "0"
        mode = "backpressure-queued" if self.needs_backpressure else "unconstrained"
        return (
            f"pools=[{pools_text}] | "
            f"total_free={self.total_addresses:,} IPs ({cap_text}) | "
            f"max_task_subnet={max_task_text} | "
            f"distribution=[{dist_text}] | "
            f"requested_concurrency={self.requested_concurrency} ({mode})"
        )

    def format_failure(self) -> str:
        missing = ", ".join(d.format_short() for d in self.infeasible_demands)
        max_supply = (
            f"/{self.max_supply_prefix}" if self.max_supply_prefix is not None else "none"
        )
        needed = self.max_task_subnet_prefix
        suggestion = ""
        if needed is not None:
            if needed <= 16:
                suggestion = (
                    " Add wider pool(s) under runtime.subnet_pools in project.yml "
                    "(e.g. ['10.220.0.0/14', '172.31.0.0/16', '198.18.0.0/15']) "
                    "or TARGET_SERVER_PROJECT_LOCAL_SUBNET_POOL."
                )
            else:
                suggestion = (
                    " Add more CIDR pool(s) under runtime.subnet_pools in project.yml "
                    "or TARGET_SERVER_PROJECT_LOCAL_SUBNET_POOL."
                )
        return (
            f"Subnet pool capacity cannot fit single-task demand(s) [{missing}]. "
            f"Configured pools={list(self.configured_pools)}, "
            f"largest contiguous free block={max_supply}, "
            f"free blocks={list(self.free_blocks)[:8]}.{suggestion}"
        )


def _max_homogeneous_concurrency(
    allocator: MultiPoolBuddyAllocator, demand: SubnetDemand
) -> int:
    if demand.is_empty:
        return 0
    probe = allocator.clone_fresh()
    count = 0
    # Bound loop so pathological inputs cannot spin.
    limit = min(4096, max(1, probe.total_addresses // max(1, demand.total_addresses)))
    while count < limit:
        got = probe.try_allocate(demand.prefixes, respect_draining=False)
        if got is None:
            break
        count += 1
    return count


def analyze_subnet_capacity(
    pools: Sequence[str | ipaddress.IPv4Network],
    sample_demands: Sequence[tuple[str, SubnetDemand]],
    *,
    passk: int = 1,
    agent_count: int = 1,
    requested_concurrency: int = 1,
    excluded: Sequence[str | ipaddress.IPv4Network] = (),
) -> SubnetCapacityReport:
    """Compute preflight capacity report across all configured pools and tasks."""
    allocator = MultiPoolBuddyAllocator(pools, excluded=excluded)
    passk = max(1, int(passk or 1))
    agent_count = max(1, int(agent_count or 1))
    requested_concurrency = max(1, int(requested_concurrency or 1))

    sample_counts: Counter[SubnetDemand] = Counter()
    max_task_prefix: int | None = None
    max_task_demand: SubnetDemand | None = None
    max_task_sample_id = ""
    all_prefixes: set[int] = set()

    for sample_id, demand in sample_demands:
        if demand.is_empty:
            continue
        sample_counts[demand] += 1
        all_prefixes.update(demand.prefixes)
        p_max = demand.max_subnet_prefix
        if p_max is not None and (
            max_task_prefix is None
            or p_max < max_task_prefix
            or (
                p_max == max_task_prefix
                and max_task_demand is not None
                and demand.total_addresses > max_task_demand.total_addresses
            )
        ):
            max_task_prefix = p_max
            max_task_demand = demand
            max_task_sample_id = sample_id

    capacity_by_prefix = {
        p: allocator.total_capacity_for_prefix(p)
        for p in sorted(all_prefixes)
    }

    buckets: list[DemandBucket] = []
    infeasible: list[SubnetDemand] = []
    needs_backpressure = False

    # Order distribution from widest subnet to narrowest.
    for demand in sorted(
        sample_counts.keys(),
        key=lambda d: (d.max_subnet_prefix or 99, -d.total_addresses, d.prefixes),
    ):
        s_cnt = sample_counts[demand]
        t_cnt = s_cnt * passk * agent_count
        max_homog = _max_homogeneous_concurrency(allocator, demand)
        ok = max_homog >= 1
        if not ok:
            infeasible.append(demand)
        elif min(requested_concurrency, t_cnt) > max_homog:
            needs_backpressure = True
        buckets.append(
            DemandBucket(
                demand=demand,
                sample_count=s_cnt,
                trial_count=t_cnt,
                max_homogeneous_concurrency=max_homog,
                single_task_feasible=ok,
            )
        )

    # Also check mixed-workload aggregate: if total demand across the top
    # ``requested_concurrency`` trials exceeds total addresses, backpressure applies.
    if not infeasible and buckets:
        trial_addrs = sorted(
            (b.demand.total_addresses for b in buckets for _ in range(b.trial_count)),
            reverse=True,
        )
        if sum(trial_addrs[:requested_concurrency]) > allocator.total_addresses:
            needs_backpressure = True

    return SubnetCapacityReport(
        configured_pools=tuple(str(p) for p in allocator.configured_pools),
        excluded_networks=tuple(str(e) for e in allocator.excluded_networks),
        free_blocks=tuple(str(b) for b in allocator.initial_free_blocks),
        total_addresses=allocator.total_addresses,
        max_supply_prefix=allocator.max_supply_prefix,
        capacity_by_prefix=capacity_by_prefix,
        max_task_subnet_prefix=max_task_prefix,
        max_task_demand=max_task_demand,
        max_task_sample_id=max_task_sample_id,
        distribution=tuple(buckets),
        requested_concurrency=requested_concurrency,
        feasible=len(infeasible) == 0,
        infeasible_demands=tuple(infeasible),
        needs_backpressure=needs_backpressure,
    )


@dataclass(frozen=True)
class SubnetLease:
    """Active lease of one or more CIDR subnets held by a single trial."""

    demand: SubnetDemand
    networks: tuple[ipaddress.IPv4Network, ...]
    owner: str = ""

    @property
    def cidrs(self) -> tuple[str, ...]:
        return tuple(str(n) for n in self.networks)


class SubnetLeasePool:
    """Thread-safe, distribution-aware backpressure subnet lease pool.

    Design mirrors :class:`~cage.experiment.engine.scheduler.EndpointPool`:
    taking a subnet lease IS reserving the exact CIDR(s) the trial will use.

    Scheduling policy:
      1. **Atomic Buddy lease** — multi-network tasks acquire all required
         prefixes atomically or wait with zero held blocks (deadlock-free).
      2. **Distribution-aware partition protection** — when a wide-subnet class
         (e.g. ``/16``) runs alongside remaining narrower tasks (e.g. ``/24``)
         and total wide blocks ``B >= 2``, reserves the minimum number of wide
         blocks ``s <= B - 1`` needed to feed concurrent narrower tasks, capping
         wide-class active leases to ``B - s`` until all narrower tasks are
         admitted. This avoids saturating all ``/16`` blocks with 2 wide tasks
         while 22 concurrency slots sit idle.
      3. **Anti-starvation draining barrier** — when a wide-subnet task is
         waiting and allowed under its quota, marks the least-occupied
         fragmented parent block as draining so it empties and Buddy-coalesces
         without blocking smaller tasks in other blocks.
    """

    def __init__(
        self,
        allocator: MultiPoolBuddyAllocator,
        *,
        demand_trial_counts: dict[SubnetDemand, int] | None = None,
        global_concurrency_cap: int = 1,
        live_used_fn: Callable[[], Sequence[ipaddress.IPv4Network]] | None = None,
        live_used_ttl_s: float = 2.0,
    ) -> None:
        self._allocator = allocator
        self._remaining: Counter[SubnetDemand] = Counter(demand_trial_counts or {})
        self._global_cap = max(1, int(global_concurrency_cap or 1))
        self._active_by_max_prefix: Counter[int] = Counter()
        self._waiting_by_max_prefix: Counter[int] = Counter()
        self._live_used_fn = live_used_fn
        self._live_used_ttl_s = max(0.0, float(live_used_ttl_s))
        self._cached_live_used: list[ipaddress.IPv4Network] = []
        self._cached_live_at: float = 0.0
        self._cv = threading.Condition()

    @property
    def allocator(self) -> MultiPoolBuddyAllocator:
        return self._allocator

    def _get_live_used(self) -> Sequence[ipaddress.IPv4Network]:
        if self._live_used_fn is None:
            return ()
        now = time.monotonic()
        if self._live_used_ttl_s > 0 and (now - self._cached_live_at) < self._live_used_ttl_s:
            return self._cached_live_used
        try:
            fresh = list(self._live_used_fn())
        except Exception:
            return self._cached_live_used
        self._cached_live_used = fresh
        self._cached_live_at = now
        return fresh

    def _allowed_wide_cap_locked(self, p_big: int) -> int:
        """Compute dynamic max concurrent leases for wide prefix ``p_big``."""
        total_blocks = self._allocator.total_capacity_for_prefix(p_big)
        if total_blocks <= 1:
            return total_blocks

        smaller_remaining_trials = 0
        smaller_remaining_addrs = 0
        max_small_task_addrs = 0
        for dem, cnt in self._remaining.items():
            if cnt <= 0 or dem.is_empty:
                continue
            d_max = dem.max_subnet_prefix
            if d_max is not None and d_max > p_big:
                smaller_remaining_trials += cnt
                smaller_remaining_addrs += cnt * dem.total_addresses
                if dem.total_addresses > max_small_task_addrs:
                    max_small_task_addrs = dem.total_addresses

        if smaller_remaining_trials <= 0:
            return total_blocks

        # Reserve only as many ``/p_big`` blocks as needed to saturate the
        # remaining concurrency slots with smaller tasks, after accounting for
        # any narrower free blocks that cannot satisfy ``/p_big`` anyway.
        max_small_concurrent = min(smaller_remaining_trials, max(1, self._global_cap - 1))
        needed_small_addrs = min(
            smaller_remaining_addrs,
            max_small_concurrent * max_small_task_addrs,
        )
        smaller_only_addrs = sum(
            blk.num_addresses
            for blk in self._allocator.initial_free_blocks
            if blk.prefixlen > p_big
        )
        overflow_small_addrs = max(0, needed_small_addrs - smaller_only_addrs)
        if overflow_small_addrs == 0:
            return total_blocks
        big_block_addrs = 1 << (32 - p_big)
        reserved_for_small = min(
            total_blocks - 1,
            math.ceil(overflow_small_addrs / big_block_addrs),
        )
        return max(1, total_blocks - reserved_for_small)

    def _can_admit_wide_locked(self, demand: SubnetDemand) -> bool:
        p_big = demand.max_subnet_prefix
        if p_big is None:
            return True
        cap = self._allowed_wide_cap_locked(p_big)
        return self._active_by_max_prefix[p_big] < cap

    def _try_acquire_locked(
        self,
        demand: SubnetDemand,
        *,
        owner: str,
        live_used: Sequence[ipaddress.IPv4Network],
    ) -> SubnetLease | None:
        if demand.is_empty:
            return SubnetLease(demand=demand, networks=(), owner=owner)
        if not self._can_admit_wide_locked(demand):
            return None
        allocated = self._allocator.try_allocate(
            demand.prefixes,
            owner=owner,
            live_used=live_used,
            respect_draining=True,
        )
        if allocated is None:
            return None
        if self._remaining[demand] > 0:
            self._remaining[demand] -= 1
        p_max = demand.max_subnet_prefix
        if p_max is not None:
            self._active_by_max_prefix[p_max] += 1
        return SubnetLease(demand=demand, networks=tuple(allocated), owner=owner)

    def try_acquire(
        self,
        demand: SubnetDemand,
        *,
        owner: str = "",
        trigger_drain: bool = True,
    ) -> SubnetLease | None:
        """Non-blocking atomic attempt to lease ``demand``.

        Used by coordinated schedulers that acquire concurrency slots and
        subnet leases together (releasing concurrency slots immediately when
        a wide-subnet demand must backpressure, so parked trials hold zero
        idle subnets AND zero idle concurrency slots).
        """
        if demand.is_empty:
            return SubnetLease(demand=demand, networks=(), owner=owner)
        p_max = demand.max_subnet_prefix
        assert p_max is not None
        with self._cv:
            live_used = self._get_live_used()
            lease = self._try_acquire_locked(demand, owner=owner, live_used=live_used)
            if lease is not None:
                self._cv.notify_all()
                return lease
            if trigger_drain and self._can_admit_wide_locked(demand):
                allowed = self._allowed_wide_cap_locked(p_max)
                deficit = max(1, allowed - self._active_by_max_prefix[p_max])
                self._allocator.pick_drain_candidate(
                    p_max,
                    max_active_drains=deficit,
                )
            return None

    def wait_for_change(
        self,
        stop: threading.Event,
        *,
        timeout: float = 0.25,
    ) -> None:
        """Wait until a lease is released/changed, ``stop`` fires, or ``timeout`` elapses."""
        if stop.is_set():
            return
        with self._cv:
            if not stop.is_set():
                self._cv.wait(timeout=timeout)

    def cancel_pending(self, demand: SubnetDemand) -> None:
        """Decrement remaining count when a queued trial is cancelled before start."""
        with self._cv:
            self._cancel_remaining_locked(demand)

    def acquire(
        self,
        demand: SubnetDemand,
        stop: threading.Event,
        *,
        owner: str = "",
        poll_interval_s: float = 0.5,
    ) -> SubnetLease | None:
        """Block until ``demand`` can be atomically leased, or ``stop`` is set."""
        if demand.is_empty:
            return SubnetLease(demand=demand, networks=(), owner=owner)

        p_max = demand.max_subnet_prefix
        assert p_max is not None
        waiting_registered = False

        with self._cv:
            try:
                while True:
                    # Fetch live external networks outside contention if needed;
                    # TTL cache keeps this O(1) in the hot loop.
                    live_used = self._get_live_used()
                    lease = self._try_acquire_locked(
                        demand,
                        owner=owner,
                        live_used=live_used,
                    )
                    if lease is not None:
                        # Lifting a small-task remaining count to 0 may unblock
                        # a wide-task waiting on the distribution cap.
                        self._cv.notify_all()
                        return lease

                    if stop.is_set():
                        self._cancel_remaining_locked(demand)
                        return None

                    if not waiting_registered:
                        self._waiting_by_max_prefix[p_max] += 1
                        waiting_registered = True

                    # If this wide demand is allowed by quota yet couldn't find
                    # an intact block, trigger a targeted draining barrier on
                    # the least-occupied fragmented ancestor.
                    if self._can_admit_wide_locked(demand):
                        allowed = self._allowed_wide_cap_locked(p_max)
                        deficit = max(1, allowed - self._active_by_max_prefix[p_max])
                        self._allocator.pick_drain_candidate(
                            p_max,
                            max_active_drains=deficit,
                        )

                    self._cv.wait(timeout=poll_interval_s)
            finally:
                if waiting_registered:
                    self._waiting_by_max_prefix[p_max] = max(
                        0, self._waiting_by_max_prefix[p_max] - 1
                    )

    def _cancel_remaining_locked(self, demand: SubnetDemand) -> None:
        if self._remaining[demand] > 0:
            self._remaining[demand] -= 1
            self._cv.notify_all()

    def release(self, lease: SubnetLease | None) -> None:
        """Return leased CIDR blocks to the Buddy pool and wake waiting trials."""
        if lease is None or not lease.networks:
            return
        with self._cv:
            self._allocator.release(lease.networks)
            p_max = lease.demand.max_subnet_prefix
            if p_max is not None:
                self._active_by_max_prefix[p_max] = max(
                    0, self._active_by_max_prefix[p_max] - 1
                )
            self._cv.notify_all()

    def stats(self) -> dict[str, object]:
        with self._cv:
            return {
                "allocated_count": len(self._allocator.allocated_blocks),
                "draining": [str(a) for a in sorted(self._allocator.draining_ancestors)],
                "active_by_max_prefix": dict(self._active_by_max_prefix),
                "waiting_by_max_prefix": dict(self._waiting_by_max_prefix),
                "remaining_by_demand": {
                    d.format_short(): c for d, c in self._remaining.items() if c > 0
                },
            }
