"""Auto-discover a running BayouDraft server on the LAN / USB tether.

Strategy (cheap first → fancier later):

1. **Walk the Mac's route table for link-local IPv4 (169.254.x.x)
   entries on `en*` interfaces.** Those routes appear automatically
   when iOS pairs with a Mac over USB-C — the iPhone gets a 169.254.x.x
   address and the Mac learns its MAC via ARP. Probing each candidate's
   /health on the configured port (default 8717) gives us the right one
   without any user configuration.

2. **(Future) mDNS resolve `_bayou-draft._tcp.local.`** — works on
   friendly networks but not on corp Wi-Fi with client isolation.
   Bonjour publication is already enabled on the iPhone; the only
   missing piece is to wire `dns-sd -L` (or pyobjc Network.framework)
   into this module.

Returns the first responding URL, or None if nothing's reachable.
"""

from __future__ import annotations

import re
import subprocess
import sys
from typing import Optional


# A link-layer route has the gateway field as a MAC address (six
# colon-separated hex bytes). That's how netstat indicates "this IP
# is directly reachable via ARP on this interface" rather than "this
# IP needs to go through a gateway."
_MAC_RE = re.compile(r"^[0-9a-f]{1,2}(:[0-9a-f]{1,2}){5}$", re.IGNORECASE)


def _link_local_candidates() -> list[tuple[str, str]]:
    """Return [(ip, interface), ...] for every 169.254.x.x peer that the
    Mac has a direct link-layer route to. Empty list if no peers."""
    try:
        out = subprocess.check_output(
            ["netstat", "-rn", "-f", "inet"], timeout=5
        ).decode("utf-8", errors="replace")
    except (subprocess.SubprocessError, FileNotFoundError):
        return []
    out_list: list[tuple[str, str]] = []
    for line in out.splitlines():
        parts = line.split()
        if len(parts) < 4:
            continue
        dest = parts[0]
        gateway = parts[1]
        if not dest.startswith("169.254.") or "/" in dest:
            continue
        if not _MAC_RE.match(gateway):
            continue
        # Netif column is parts[3] (after Destination, Gateway, Flags).
        # netstat sometimes appends an Expire field, sometimes not — be
        # defensive and just scan for an en*-shaped token.
        iface = next((p for p in parts[2:] if p.startswith("en")), None)
        if iface is None:
            continue
        out_list.append((dest, iface))
    return out_list


def discover_remote_draft_url(
    port: int = 8717,
    timeout: float = 1.5,
    log=print,
) -> Optional[str]:
    """Probe likely BayouDraft locations on the LAN/USB tether.

    Returns the first responding `http://<ip>:<port>` URL whose /health
    looks legitimate, or None if nothing answers.
    """
    import httpx

    candidates = _link_local_candidates()
    if not candidates:
        log("[discover] no link-local USB peers found in route table")
        return None

    log(f"[discover] probing {len(candidates)} link-local candidate(s): "
        + ", ".join(f"{ip} via {iface}" for ip, iface in candidates))

    for ip, iface in candidates:
        url = f"http://{ip}:{port}"
        try:
            with httpx.Client(timeout=timeout) as client:
                r = client.get(f"{url}/health")
            if r.status_code != 200:
                continue
            data = r.json()
            if not data.get("ok"):
                continue
            log(
                f"[discover] found BayouDraft at {url}  (via {iface}, "
                f"model={data.get('model', '?')}, vocab={data.get('vocab_size', '?')})"
            )
            return url
        except Exception as e:
            log(f"[discover]   {url} unreachable: {type(e).__name__}: {e}")
    return None
