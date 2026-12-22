"""Is there a newer release on GitHub?  The repository is public, so no account is needed.

Only the release list is read (api.github.com); nothing about the user or their data is
sent.  At most one check a day, and the user can switch the check off."""

from __future__ import annotations

import json
import re
import sys

REPO = "BarthGrant/wormcolocAPP"
API = f"https://api.github.com/repos/{REPO}/releases/latest"
RELEASES = f"https://github.com/{REPO}/releases/latest"


def version_tuple(v: str) -> tuple:
    nums = re.findall(r"\d+", v or "")
    return tuple(int(x) for x in nums[:3]) + (0,) * (3 - len(nums[:3]))


def _context():
    import os
    import ssl
    if os.environ.get("SSL_CERT_FILE"):           # e.g. an institutional proxy's certificates
        return ssl.create_default_context(cafile=os.environ["SSL_CERT_FILE"])
    try:
        import certifi                       # the frozen app may lack system certificates
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


def latest_release(timeout: float = 6.0) -> dict:
    """{'version', 'tag', 'url' (release page), 'download' (this platform's asset or the
    release page), 'notes'}.  Raises on network errors."""
    import urllib.request
    req = urllib.request.Request(API, headers={"Accept": "application/vnd.github+json",
                                               "User-Agent": "wormcolocAPP-update-check"})
    with urllib.request.urlopen(req, timeout=timeout, context=_context()) as r:
        d = json.load(r)
    tag = d.get("tag_name", "")
    want = "mac" if sys.platform == "darwin" else ("windows" if sys.platform.startswith("win") else "")
    dl = d.get("html_url") or RELEASES
    for a in d.get("assets", []):
        if want and want in a.get("name", "").lower():
            dl = a.get("browser_download_url") or dl
            break
    return {"version": tag.lstrip("vV"), "tag": tag, "url": d.get("html_url") or RELEASES,
            "download": dl, "notes": (d.get("body") or "").strip()}


def newer_than(current: str, latest: str) -> bool:
    return version_tuple(latest) > version_tuple(current)
