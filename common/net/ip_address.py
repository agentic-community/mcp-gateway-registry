"""Dependency-free IP address normalization shared across deployables."""

import ipaddress

_NAT64_PREFIX = ipaddress.IPv6Network("64:ff9b::/96")
_6TO4_PREFIX = ipaddress.IPv6Network("2002::/16")
_TEREDO_PREFIX = ipaddress.IPv6Network("2001::/32")


def unwrap_embedded_ipv4(
    ip: ipaddress.IPv4Address | ipaddress.IPv6Address,
) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    """Return IPv4 embedded in a recognized IPv6 wrapper, otherwise ``ip``.

    The function handles IPv4-mapped, well-known NAT64, 6to4, and Teredo
    addresses. It strips an IPv6 scope identifier before classification because
    the scope is a routing hint rather than part of the address identity.

    Args:
        ip: Parsed IPv4 or IPv6 address.

    Returns:
        The embedded IPv4 address for a recognized wrapper, or the normalized
        original address.
    """
    if not isinstance(ip, ipaddress.IPv6Address):
        return ip

    if ip.scope_id is not None:
        ip = ipaddress.IPv6Address(int(ip))

    if ip.ipv4_mapped is not None:
        return ip.ipv4_mapped
    if ip in _NAT64_PREFIX:
        return ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
    if ip in _6TO4_PREFIX:
        return ipaddress.IPv4Address((int(ip) >> 80) & 0xFFFFFFFF)
    if ip in _TEREDO_PREFIX:
        return ipaddress.IPv4Address((int(ip) & 0xFFFFFFFF) ^ 0xFFFFFFFF)
    return ip
