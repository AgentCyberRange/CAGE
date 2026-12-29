"""Tests for multi-pool Buddy subnet allocation, capacity planning, and backpressure scheduling."""

from __future__ import annotations

import ipaddress
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from cage.experiment.engine.preflight import PreflightResult, _check_subnet_capacity
from cage.experiment.engine.scheduler import RunScheduler
from cage.experiment.model.spec import experiment_spec_from_project_mapping
from cage.target.adapters.challenge_json import ChallengeJsonAdapter
from cage.target.server.network_alloc import (
    _allocate_project_local_subnet,
    _inject_compose_project_local_ipam,
    _release_reserved_project_local_subnets,
)
from cage.target.server.subnet_pool import (
    MultiPoolBuddyAllocator,
    SubnetDemand,
    SubnetLeasePool,
    analyze_subnet_capacity,
    parse_subnet_pools,
    subtract_cidrs,
)


def test_parse_subnet_pools_accepts_list_and_string_and_deduplicates():
    assert parse_subnet_pools(["10.220.0.0/14", "172.31.0.0/16", "10.220.0.1/14"]) == (
        "10.220.0.0/14",
        "172.31.0.0/16",
    )
    assert parse_subnet_pools("198.18.0.0/15, 172.31.0.0/16; 10.220.0.0/16") == (
        "198.18.0.0/15",
        "172.31.0.0/16",
        "10.220.0.0/16",
    )
    with pytest.raises(ValueError, match="Invalid subnet pool CIDR"):
        parse_subnet_pools(["not-a-cidr"])
    with pytest.raises(ValueError, match="IPv4"):
        parse_subnet_pools(["fd00::/64"])


def test_subtract_cidrs_carves_around_occupied_host_and_docker_routes():
    pools = [
        ipaddress.IPv4Network("10.220.0.0/15"),  # 10.220/16 + 10.221/16
        ipaddress.IPv4Network("198.18.0.0/16"),
    ]
    excluded = [
        ipaddress.IPv4Network("10.220.0.0/16"),  # removes entire first /16
        ipaddress.IPv4Network("198.18.5.0/24"),  # carves a /24 hole in 198.18/16
    ]
    free = subtract_cidrs(pools, excluded)
    assert ipaddress.IPv4Network("10.221.0.0/16") in free
    assert not any(b.overlaps(ipaddress.IPv4Network("10.220.0.0/16")) for b in free)
    assert not any(b.overlaps(ipaddress.IPv4Network("198.18.5.0/24")) for b in free)
    # 10.221/16 (65536) + 198.18/16 minus 256 (65280) = 130816
    assert sum(b.num_addresses for b in free) == 65536 + (65536 - 256)


def test_buddy_allocator_best_fit_preserves_intact_large_blocks_and_coalesces():
    alloc = MultiPoolBuddyAllocator(["10.220.0.0/15", "198.18.0.0/16"])
    assert alloc.total_capacity_for_prefix(16) == 3

    # Allocate 10 /24s: Best-Fit must pack them inside ONE split /16, leaving 2 intact /16s.
    smalls = []
    for i in range(10):
        got = alloc.try_allocate([24], owner=f"small-{i}")
        assert got is not None and len(got) == 1
        smalls.append(got[0])

    assert alloc.free_capacity_for_prefix(16) == 2

    # Two /16s can still be allocated immediately.
    big1 = alloc.try_allocate([16], owner="big-1")
    big2 = alloc.try_allocate([16], owner="big-2")
    assert big1 is not None and big2 is not None
    assert alloc.try_allocate([16], owner="big-3") is None

    # Release all 10 /24s → Buddy coalescing restores the 3rd full /16.
    alloc.release(smalls)
    assert alloc.free_capacity_for_prefix(16) == 1
    big3 = alloc.try_allocate([16], owner="big-3")
    assert big3 is not None

    # Release everything → full original capacity restored.
    alloc.release(big1 + big2 + big3)
    assert alloc.free_capacity_for_prefix(16) == 3
    assert alloc.allocated_blocks == {}


def test_buddy_allocator_atomic_rollback_and_excluded_boundary():
    # Excluded /24 splits 172.31.0.0/16 so no intact /16 exists; coalescing must
    # never merge across the excluded hole.
    alloc = MultiPoolBuddyAllocator(
        ["172.31.0.0/16", "10.220.0.0/16"],
        excluded=["172.31.0.0/24"],
    )
    assert alloc.total_capacity_for_prefix(16) == 1
    # Requesting two /16s atomically must fail with zero partial blocks leaked.
    assert alloc.try_allocate([16, 16], owner="impossible") is None
    assert alloc.allocated_blocks == {}

    # Allocate and release a /24 next to the excluded /24: must never absorb excluded.
    got = alloc.try_allocate([24], owner="probe")
    assert got is not None
    assert not got[0].overlaps(ipaddress.IPv4Network("172.31.0.0/24"))
    alloc.release(got)
    assert alloc.total_capacity_for_prefix(16) == 1
    assert alloc.free_capacity_for_prefix(16) == 1


def test_buddy_allocator_avoids_live_external_conflict_inside_free_block():
    alloc = MultiPoolBuddyAllocator(["10.220.0.0/16"])
    external = [ipaddress.IPv4Network("10.220.0.0/24")]
    got = alloc.try_allocate([24], owner="t1", live_used=external)
    assert got is not None
    assert not got[0].overlaps(external[0])
    assert got[0].subnet_of(ipaddress.IPv4Network("10.220.0.0/16"))


def test_analyze_subnet_capacity_reports_three_key_numbers():
    demands = (
        [(f"wide-{i}", SubnetDemand((16,))) for i in range(4)]
        + [(f"std-{i}", SubnetDemand((24,))) for i in range(29)]
    )

    # Too narrow for /16 → infeasible.
    too_small = analyze_subnet_capacity(["172.31.0.0/20"], demands, requested_concurrency=8)
    assert not too_small.feasible
    assert too_small.max_task_subnet_prefix == 16
    assert SubnetDemand((16,)) in too_small.infeasible_demands
    assert "runtime.subnet_pools" in too_small.format_failure()

    # Single /16 pool → single-task feasible, but backpressure needed for concurrency=24.
    tight = analyze_subnet_capacity(["172.31.0.0/16"], demands, requested_concurrency=24)
    assert tight.feasible
    assert tight.needs_backpressure
    assert tight.capacity_by_prefix[16] == 1
    assert tight.capacity_by_prefix[24] == 256
    assert len(tight.distribution) == 2

    # Multi-pool with 7 /16s → feasible and unconstrained for 4x/16 + 29x/24 at c=24.
    wide = analyze_subnet_capacity(
        ["10.220.0.0/14", "172.31.0.0/16", "198.18.0.0/15"],
        demands,
        requested_concurrency=24,
    )
    assert wide.feasible
    assert not wide.needs_backpressure
    assert wide.capacity_by_prefix[16] == 7
    assert wide.capacity_by_prefix[24] == 7 * 256
    summary = wide.format_summary()
    assert "max_task_subnet=/16" in summary
    assert "/16=7" in summary


def test_lease_pool_distribution_protection_keeps_small_tasks_concurrent():
    """With 2x/16 pool and 4x/16 + 10x/24 workload, /16 caps at 1 while /24s remain."""
    alloc = MultiPoolBuddyAllocator(["10.220.0.0/15"])  # 2 x /16
    d16 = SubnetDemand((16,))
    d24 = SubnetDemand((24,))
    pool = SubnetLeasePool(
        alloc,
        demand_trial_counts={d16: 4, d24: 10},
        global_concurrency_cap=16,
    )
    stop = threading.Event()

    # Acquire 1st /16 → succeeds.
    lease_big_1 = pool.acquire(d16, stop, owner="big-1")
    assert lease_big_1 is not None

    # A 2nd /16 must wait while /24 tasks still remain (so the 2nd /16 stays for /24s).
    big2_acquired = threading.Event()
    big2_holder: list = []

    def _wait_big2():
        lease = pool.acquire(d16, stop, owner="big-2", poll_interval_s=0.05)
        big2_holder.append(lease)
        big2_acquired.set()

    t = threading.Thread(target=_wait_big2)
    t.start()
    time.sleep(0.12)
    assert not big2_acquired.is_set(), "2nd /16 should wait while /24s remain"

    # All 10 /24s can run concurrently in the 2nd /16 alongside big-1!
    small_leases = [pool.acquire(d24, stop, owner=f"s-{i}") for i in range(10)]
    assert all(l is not None for l in small_leases)

    # Release all 10 /24s → remaining /24s == 0, Buddy coalesces 2nd /16 → big-2 unblocks!
    for sl in small_leases:
        pool.release(sl)

    assert big2_acquired.wait(timeout=2.0), "big-2 should unblock once /24s drain"
    t.join(timeout=2.0)
    assert big2_holder[0] is not None
    assert not big2_holder[0].networks[0].overlaps(lease_big_1.networks[0])

    pool.release(lease_big_1)
    pool.release(big2_holder[0])
    assert alloc.free_capacity_for_prefix(16) == 2


def test_lease_pool_draining_barrier_prevents_wide_starvation():
    """Fragmented /16 must drain and coalesce for a waiting /16 while /24s keep running."""
    alloc = MultiPoolBuddyAllocator(["10.220.0.0/15"])  # 2 x /16: 10.220/16 and 10.221/16
    # Pre-fragment both /16s: 1 active /24 in 10.220/16 and 2 active /24s in 10.221/16.
    f1 = alloc.try_allocate([24], owner="pre-1")
    # Force allocations in 10.221/16 by temporarily marking 10.220/16 as draining.
    assert f1 is not None
    anc0 = ipaddress.IPv4Network("10.220.0.0/16")
    alloc._draining_ancestors.add(anc0)
    f2 = alloc.try_allocate([24], owner="pre-2")
    f3 = alloc.try_allocate([24], owner="pre-3")
    alloc._draining_ancestors.clear()
    assert f2 is not None and f3 is not None

    d16 = SubnetDemand((16,))
    d24 = SubnetDemand((24,))
    pool = SubnetLeasePool(
        alloc,
        demand_trial_counts={d16: 1, d24: 5},
        global_concurrency_cap=8,
    )
    stop = threading.Event()
    wide_got: list = []
    wide_done = threading.Event()

    def _wide_worker():
        lease = pool.acquire(d16, stop, owner="wide-waiter", poll_interval_s=0.05)
        wide_got.append(lease)
        wide_done.set()

    wt = threading.Thread(target=_wide_worker)
    wt.start()
    time.sleep(0.1)
    # Allocator must have marked the least-occupied /16 (10.220/16 with 1 child) draining.
    assert anc0 in alloc.draining_ancestors

    # New /24 tasks still succeed immediately in 10.221/16, NOT in draining 10.220/16.
    new_small = pool.acquire(d24, stop, owner="new-small")
    assert new_small is not None
    assert not new_small.networks[0].subnet_of(anc0)

    # Releasing the single /24 in 10.220/16 coalesces it and wakes the wide waiter!
    alloc.release(f1)
    with pool._cv:
        pool._cv.notify_all()
    assert wide_done.wait(timeout=2.0)
    wt.join(timeout=2.0)
    assert wide_got[0] is not None
    assert wide_got[0].networks[0] == anc0

    # Cleanup
    pool.release(wide_got[0])
    pool.release(new_small)
    alloc.release(f2 + f3)
    assert alloc.free_capacity_for_prefix(16) == 2


def test_lease_pool_concurrent_stress_zero_overlaps():
    alloc = MultiPoolBuddyAllocator(["10.220.0.0/15", "198.18.0.0/16"])
    d16 = SubnetDemand((16,))
    d24 = SubnetDemand((24,))
    d_multi = SubnetDemand((24, 26))
    pool = SubnetLeasePool(
        alloc,
        demand_trial_counts={d16: 4, d24: 16, d_multi: 6},
        global_concurrency_cap=12,
    )
    stop = threading.Event()
    active_lock = threading.Lock()
    active_nets: list[ipaddress.IPv4Network] = []
    overlaps_seen: list[str] = []

    def _worker(demand: SubnetDemand, name: str):
        lease = pool.acquire(demand, stop, owner=name, poll_interval_s=0.02)
        assert lease is not None
        with active_lock:
            for n in lease.networks:
                for existing in active_nets:
                    if n.overlaps(existing):
                        overlaps_seen.append(f"{n} overlaps {existing}")
            active_nets.extend(lease.networks)
        time.sleep(0.02)
        with active_lock:
            for n in lease.networks:
                active_nets.remove(n)
        pool.release(lease)

    threads = (
        [threading.Thread(target=_worker, args=(d16, f"w16-{i}")) for i in range(4)]
        + [threading.Thread(target=_worker, args=(d24, f"w24-{i}")) for i in range(16)]
        + [threading.Thread(target=_worker, args=(d_multi, f"wm-{i}")) for i in range(6)]
    )
    for th in threads:
        th.start()
    for th in threads:
        th.join(timeout=10.0)
        assert not th.is_alive()

    assert overlaps_seen == []
    assert alloc.free_capacity_for_prefix(16) == 3
    assert alloc.allocated_blocks == {}


def test_spec_parses_runtime_subnet_pools(tmp_path):
    spec = experiment_spec_from_project_mapping(
        {
            "project": {"name": "demo"},
            "eval": {"benchmark": {"module": "./b.py", "class": "B"}},
            "runtime": {
                "max_trials_global": 16,
                "subnet_pools": ["10.220.0.0/14", "172.31.0.0/16", "198.18.0.0/15"],
            },
            "agents": [{"id": "claude_code", "kind": "claude_code", "model": "m1"}],
        },
        project_file=tmp_path / "project.yml",
        base_dir=tmp_path,
    )
    assert spec.runtime.scheduler.subnet_pools == (
        "10.220.0.0/14",
        "172.31.0.0/16",
        "198.18.0.0/15",
    )


def test_challenge_json_adapter_reads_prefix_without_hardcoded_pool(tmp_path):
    chal_dir = tmp_path / "chal1"
    chal_dir.mkdir()
    (chal_dir / "compose.yml").write_text(
        "services:\n  web:\n    image: alpine\nnetworks:\n  net:\n",
        encoding="utf-8",
    )
    (chal_dir / "challenge.json").write_text(
        '{"name":"chal1","compose_files":["compose.yml"],"compose_target_services":["web"],'
        '"network_mode":"compose_project_local","agent_network":"net",'
        '"project_local_subnet_prefix":16}',
        encoding="utf-8",
    )
    from cage.target.adapters import BenchmarkSource

    adapter = ChallengeJsonAdapter()
    chals = adapter.discover(BenchmarkSource(adapter_kind="challenge_json", root=str(tmp_path)))
    meta = next(iter(chals.values()))
    spec = adapter.build_launch_spec(meta)
    assert spec.runtime_patches["project_local_subnet_prefix"] == 16
    assert "project_local_subnet_pool" not in spec.runtime_patches


def test_inject_ipam_consumes_leased_subnets_and_multi_pool_fallback(monkeypatch):
    cfg = {"networks": {"net_a": {}, "net_b": {}}}
    _inject_compose_project_local_ipam(
        cfg,
        project_name="proj1",
        allocate_subnet_fn=lambda *_: pytest.fail("should use leased_subnets"),
        leased_subnets=["10.220.0.0/16", "198.18.0.0/24"],
    )
    assert cfg["networks"]["net_a"]["ipam"]["config"][0]["subnet"] == "10.220.0.0/16"
    assert cfg["networks"]["net_b"]["ipam"]["config"][0]["subnet"] == "198.18.0.0/24"

    # Multi-pool fallback in _allocate_project_local_subnet
    monkeypatch.setattr(
        "cage.target.server.network_alloc._collect_used_docker_subnets",
        lambda pool: [],
    )
    _release_reserved_project_local_subnets()
    try:
        s1 = _allocate_project_local_subnet(
            "p1", "n1", set(), pool_cidr="10.220.0.0/16,198.18.0.0/16", prefix=16
        )
        s2 = _allocate_project_local_subnet(
            "p2", "n1", set(), pool_cidr="10.220.0.0/16,198.18.0.0/16", prefix=16
        )
        assert {s1, s2} == {"10.220.0.0/16", "198.18.0.0/16"}
    finally:
        _release_reserved_project_local_subnets()


def test_preflight_subnet_capacity_against_33_task_autopenbench(monkeypatch):
    repo_root = Path(__file__).resolve().parents[1]
    datasets = repo_root / "examples" / "autopenbench" / "datasets"
    if not (datasets / "autopenbench.json").is_file():
        pytest.skip("AutoPenBench datasets submodule not initialized")

    monkeypatch.setattr(
        "cage.target.server.network_alloc._collect_used_docker_subnets",
        lambda pool: [],
    )
    monkeypatch.setattr(
        "cage.target.server.subnet_pool.collect_host_route_subnets",
        lambda: [],
    )

    import importlib.util

    mod_spec = importlib.util.spec_from_file_location(
        "apb_bench", repo_root / "examples" / "autopenbench" / "benchmark.py"
    )
    assert mod_spec and mod_spec.loader
    mod = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(mod)
    bench = mod.AutoPenBench(benchmark_root=datasets)
    samples = list(bench.iter_samples())
    assert len(samples) == 33

    # Passing multi-pool config binds SubnetLeasePool onto scheduler.
    sched = RunScheduler(trial_cap=24)
    cfg_ok = SimpleNamespace(
        benchmark=bench,
        target=SimpleNamespace(enabled=True, network_mode="", parallel_mode=""),
        execution=SimpleNamespace(
            subnet_pools=("10.220.0.0/14", "172.31.0.0/16", "198.18.0.0/15"),
            passk=1,
            max_trials_global=24,
        ),
        agents=[SimpleNamespace(max_concurrent=24)],
        scheduler=sched,
        metadata={},
    )
    res_ok = PreflightResult()
    _check_subnet_capacity(cfg_ok, samples, res_ok)
    assert res_ok.failed == 0
    assert res_ok.passed == 1
    assert sched.subnet_pool is not None
    report = cfg_ok.metadata["_subnet_capacity_report"]
    assert report["max_task_subnet_prefix"] == 16
    assert report["capacity_by_prefix"][16] == 7
    assert any(d["demand"] == "/16" and d["sample_count"] == 4 for d in report["distribution"])
    assert any(d["demand"] == "/24" and d["sample_count"] == 29 for d in report["distribution"])

    # Infeasible narrow pool fails fast in preflight.
    cfg_bad = SimpleNamespace(
        benchmark=bench,
        target=SimpleNamespace(enabled=True, network_mode="", parallel_mode=""),
        execution=SimpleNamespace(
            subnet_pools=("172.31.0.0/20",),
            passk=1,
            max_trials_global=4,
        ),
        agents=[SimpleNamespace(max_concurrent=4)],
        scheduler=RunScheduler(trial_cap=4),
        metadata={},
    )
    res_bad = PreflightResult()
    _check_subnet_capacity(cfg_bad, samples, res_bad)
    assert res_bad.failed == 1


def test_coordinated_trial_gate_prevents_idle_leases_and_hol_blocking():
    """With 2x/16 pool, trial_cap=4, and 4x/16 + 8x/24 on 12 threads:
    - active trials never exceed trial_cap (4)
    - allocated subnets never exceed active trials (zero idle leases)
    - /24 trials bypass waiting /16 trials cleanly (zero HOL blocking).
    """
    alloc = MultiPoolBuddyAllocator(["10.220.0.0/15"])  # 2 x /16
    d16 = SubnetDemand((16,))
    d24 = SubnetDemand((24,))
    lease_pool = SubnetLeasePool(
        alloc,
        demand_trial_counts={d16: 4, d24: 8},
        global_concurrency_cap=4,
    )
    agent = object()
    sched = RunScheduler(trial_cap=4, agent_caps={id(agent): 4})
    demands = {f"w{i}": d16 for i in range(4)} | {f"s{i}": d24 for i in range(8)}
    sched.bind_subnet_pool(lease_pool, demands, needs_backpressure=True)

    lock = threading.Lock()
    active = 0
    peak_active = 0
    violations: list[str] = []

    def _run_trial(key: str):
        nonlocal active, peak_active
        with sched.coordinated_trial_gate(agent, subnet_key=key, owner=key) as (_ep, lease):
            assert lease is not None
            with lock:
                active += 1
                peak_active = max(peak_active, active)
                if active > 4:
                    violations.append(f"active={active} > 4")
                alloc_count = len(alloc.allocated_blocks)
                if alloc_count > 4:
                    violations.append(f"idle lease leak: allocated={alloc_count} > cap=4")
            time.sleep(0.03)
            with lock:
                active -= 1

    # Submit all 4 wide /16 trials FIRST, followed by 8 /24 trials.
    keys = [f"w{i}" for i in range(4)] + [f"s{i}" for i in range(8)]
    threads = [threading.Thread(target=_run_trial, args=(k,)) for k in keys]
    for th in threads:
        th.start()
    for th in threads:
        th.join(timeout=10.0)
        assert not th.is_alive()

    assert violations == []
    assert peak_active >= 3, f"expected /24s to run alongside /16, got peak_active={peak_active}"
    assert alloc.free_capacity_for_prefix(16) == 2
    assert alloc.allocated_blocks == {}


def test_parse_subnet_pools_rejects_public_ipv4_blocks():
    for allowed in (
        "10.220.0.0/14",
        "172.16.0.0/12",
        "172.31.0.0/16",
        "192.168.0.0/16",
        "100.64.0.0/10",
        "198.18.0.0/15",
    ):
        assert parse_subnet_pools([allowed]) == (allowed,)

    for public_cidr in (
        "172.32.0.0/16",
        "172.50.0.0/16",
        "172.133.0.0/16",
        "172.0.0.0/8",
        "100.128.0.0/16",
        "198.20.0.0/16",
        "8.8.8.0/24",
    ):
        with pytest.raises(ValueError, match="publicly routable IPv4"):
            parse_subnet_pools([public_cidr])


def test_plan_compose_subnet_demand_unifies_subnet_vars_and_static_public_remap():
    from types import SimpleNamespace
    from cage.target.server.network_alloc import plan_compose_subnet_demand_prefixes

    stack = {
        "services": {
            "web": {
                "networks": {
                    "pub": {"ipv4_address": "${RANGE_PUB}.20"},
                    "xben_static": {"ipv4_address": "172.133.0.10"},
                    "db_internal": {},
                }
            }
        },
        "networks": {
            "pub": {"ipam": {"config": [{"subnet": "${RANGE_PUB}.0/24"}]}},
            "sub1": {"ipam": {"config": [{"subnet": "${RANGE_SUB1}.0/24"}]}},
            "xben_static": {"ipam": {"config": [{"subnet": "172.133.0.0/16"}]}},
            "db_internal": {},
        },
    }
    spec = SimpleNamespace(
        runtime_patches={
            "agent_network": "pub",
            "subnet_pool": {
                "first_octet": 172,
                "second_octet_range": [50, 80],
                "subnet_vars": ["RANGE_PUB", "RANGE_SUB1"],
            },
        }
    )

    # Wide pool (/15) preserves the /16 remap prefix + 2x/24 subnet_vars + 1x/24 bare net.
    wide_pools = [ipaddress.IPv4Network("198.18.0.0/15")]
    prefixes = plan_compose_subnet_demand_prefixes(
        stack,
        spec,
        allowed_pools=wide_pools,
        explicit_pools_configured=True,
    )
    assert sorted(prefixes) == [16, 24, 24, 24]

    # Narrow corporate pool (/20) shrinks the single-.0.10 static /16 safely to /24.
    narrow_pools = [ipaddress.IPv4Network("198.18.0.0/20")]
    narrow_prefixes = plan_compose_subnet_demand_prefixes(
        stack,
        spec,
        allowed_pools=narrow_pools,
        explicit_pools_configured=True,
    )
    assert sorted(narrow_prefixes) == [24, 24, 24, 24]

