"""The egress-vend timing contract between the auth-server and the registry.

The registry's OpenBao/Vault client rides out a leader election or pod restart
with a bounded exponential backoff before it can answer an egress-credential
vend. The auth-server's HTTP call for that vend must outlast the same window,
or it abandons the request while the registry is still legitimately retrying.

Both sides therefore read the retry policy from here instead of hard-coding a
coupled magic number on either side of the hop.
"""

from __future__ import annotations

# Bounded backoff for transient Vault/OpenBao unavailability. A HA leader
# election or a pod restart clears within a few seconds, so a short exponential
# backoff (0.5, 1, 2, 4 -> ~7.5s total) rides through it without stranding the
# caller. Kept as module constants so tests can shrink the backoff.
TRANSIENT_RETRIES: int = 4
TRANSIENT_BACKOFF_BASE: float = 0.5


def transient_retry_budget_seconds() -> float:
    """Worst-case total time the store spends *sleeping* between transient
    retries (0.5 + 1 + 2 + 4 = 7.5s today), excluding per-attempt request time.

    The auth-server sizes its egress-vend HTTP timeout as this budget plus its
    own headroom (see ``auth_server.server._egress_vend_timeout_seconds``).
    """
    return sum(TRANSIENT_BACKOFF_BASE * (2**i) for i in range(TRANSIENT_RETRIES))
