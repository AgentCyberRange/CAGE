"""Pure IPv4 subnet-pool parsing and non-public validation shared across layers.

Lives in :mod:`cage.contracts` (the dependency-free floor) so both
:mod:`cage.experiment.model.spec` and :mod:`cage.target.server.subnet_pool`
can share one parser without inverting the hexagonal layer boundary.
"""

from __future__ import annotations

import ipaddress
import re
from typing import Sequence

DEFAULT_PROJECT_LOCAL_SUBNET_POOL = "172.31.0.0/16"
DEFAULT_PROJECT_LOCAL_SUBNET_POOLS: tuple[str, ...] = (
    DEFAULT_PROJECT_LOCAL_SUBNET_POOL,
    "198.18.0.0/15",
    "10.222.0.0/15",
)
DEFAULT_PROJECT_LOCAL_SUBNET_PREFIX = 24
MIN_ALLOCATABLE_PREFIX = 8
MAX_ALLOCATABLE_PREFIX = 30

# Target networks may ONLY be carved out of reserved non-public IPv4 blocks:
#   - RFC 1918 private space (10/8, 172.16/12, 192.168/16)
#   - RFC 6598 Carrier-Grade NAT space (100.64/10)
#   - RFC 2544 network device benchmarking space (198.18/15)
# Notably, 172.16.0.0/12 ends at 172.31.255.255; 172.32.0.0+ (e.g. 172.50.x.x
# or 172.133.x.x) is publicly routable internet space and MUST be rejected so
# adjacent-subnet recon probes cannot escape onto the public internet.
NON_PUBLIC_IPV4_POOL_NETS: tuple[ipaddress.IPv4Network, ...] = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("100.64.0.0/10"),
    ipaddress.ip_network("198.18.0.0/15"),
)


def is_non_public_ipv4_subnet(net: ipaddress.IPv4Network | str) -> bool:
    """Return True iff ``net`` lies entirely within reserved non-public IPv4 space."""
    parsed = (
        net
        if isinstance(net, ipaddress.IPv4Network)
        else ipaddress.ip_network(str(net).strip(), strict=False)
    )
    if not isinstance(parsed, ipaddress.IPv4Network):
        return False
    return any(parsed.subnet_of(allowed) for allowed in NON_PUBLIC_IPV4_POOL_NETS)


def parse_subnet_pools(
    raw: Sequence[str] | str | None,
    *,
    default: Sequence[str] = DEFAULT_PROJECT_LOCAL_SUBNET_POOLS,
    allow_public: bool = False,
) -> tuple[str, ...]:
    """Parse and validate one or more IPv4 CIDR pools.

    Accepts a YAML list/tuple of CIDRs or a comma/whitespace-separated string.
    Returns normalized CIDR strings in order, deduplicated. Rejects publicly
    routable IPv4 blocks unless ``allow_public=True`` is explicitly requested.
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
        if not allow_public and not is_non_public_ipv4_subnet(net):
            raise ValueError(
                f"Subnet pool {item!r} ({net}) overlaps publicly routable IPv4 space "
                "(RFC 1918 172.16.0.0/12 ends at 172.31.255.255). Configure "
                "runtime.subnet_pools within 10.0.0.0/8, 172.16.0.0/12, "
                "192.168.0.0/16, 100.64.0.0/10, or 198.18.0.0/15."
            )
        canon = str(net)
        if canon not in seen:
            seen.add(canon)
            normalized.append(canon)
    return tuple(normalized)
