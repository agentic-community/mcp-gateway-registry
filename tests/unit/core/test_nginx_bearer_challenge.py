"""The base nginx configs add error="invalid_token" to the 401 challenge when the
request presented a bearer token (RFC 6750 section 3.1)."""

import re
from pathlib import Path

import pytest

PROJECT_ROOT: Path = Path(__file__).resolve().parents[3]
BASE_CONFIGS: tuple[str, ...] = (
    "docker/nginx_rev_proxy_http_only.conf",
    "docker/nginx_rev_proxy_http_and_https.conf",
)


def _bearer_error_map(
    text: str,
) -> tuple[str, str, str]:
    """Return the map's default value, its one pattern and that pattern's value."""
    match = re.search(
        r"map \$http_authorization \$mcp_bearer_error \{\n"
        r'    default "(?P<default>[^"]*)";\n'
        r'    "~\*(?P<pattern>[^"]+)" \'(?P<value>[^\']*)\';\n\}',
        text,
    )
    assert match, "map $mcp_bearer_error not found"
    return match["default"], match["pattern"], match["value"]


@pytest.mark.parametrize("config", BASE_CONFIGS)
def test_every_auth_error_challenge_carries_the_bearer_error(config):
    text = (PROJECT_ROOT / config).read_text()
    blocks = [part.split("\n    }\n", 1)[0] for part in text.split("location @auth_error {")[1:]]

    assert blocks
    for block in blocks:
        assert (
            'more_set_headers -s 401 \'WWW-Authenticate: Bearer realm="mcp", '
            'resource_metadata="$mcp_resource_metadata"$mcp_bearer_error\';'
        ) in block


@pytest.mark.parametrize("config", BASE_CONFIGS)
@pytest.mark.parametrize(
    ("authorization", "rejected_token"),
    [
        ("Bearer x.y.z", True),
        ("bearer x.y.z", True),
        ("", False),
        ("Bearer ", False),
        ("Basic dXNlcjpwYXNz", False),
    ],
)
def test_only_a_presented_bearer_token_is_reported_invalid(config, authorization, rejected_token):
    default, pattern, value = _bearer_error_map((PROJECT_ROOT / config).read_text())

    matched = re.search(pattern, authorization, re.IGNORECASE) is not None

    assert matched is rejected_token
    assert default == ""
    assert value.startswith(', error="invalid_token", error_description="')
