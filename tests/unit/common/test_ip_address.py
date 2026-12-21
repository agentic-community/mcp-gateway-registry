"""Tests for dependency-free embedded IPv4 normalization."""

import ipaddress

import pytest

from common.net import unwrap_embedded_ipv4

pytestmark = [pytest.mark.unit]


@pytest.mark.parametrize(
    ("wrapped", "expected"),
    [
        ("::ffff:169.254.169.254", "169.254.169.254"),
        ("64:ff9b::a9fe:a9fe", "169.254.169.254"),
        ("2002:a9fe:a9fe::", "169.254.169.254"),
        ("2001:0000:4136:e378:8000:63bf:3fff:fdd2", "192.0.2.45"),
    ],
)
def test_unwraps_recognized_ipv6_wrappers(
    wrapped: str,
    expected: str,
) -> None:
    assert unwrap_embedded_ipv4(ipaddress.ip_address(wrapped)) == ipaddress.ip_address(expected)


def test_strips_scope_identifier_before_returning_ipv6() -> None:
    wrapped = ipaddress.ip_address("fe80::1%eth0")

    result = unwrap_embedded_ipv4(wrapped)

    assert result == ipaddress.ip_address("fe80::1")
    assert isinstance(result, ipaddress.IPv6Address)
    assert result.scope_id is None


@pytest.mark.parametrize("literal", ["192.0.2.1", "2001:db8::1"])
def test_leaves_unwrapped_addresses_unchanged(literal: str) -> None:
    address = ipaddress.ip_address(literal)

    assert unwrap_embedded_ipv4(address) == address
