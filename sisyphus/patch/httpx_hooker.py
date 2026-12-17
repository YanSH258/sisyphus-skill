import os
import httpx


def _sanitize_no_proxy() -> None:
    """Drop unbracketed IPv6 tokens (e.g. '::1') that crash httpx URL parsing on Windows."""
    for key in ("NO_PROXY", "no_proxy"):
        raw = os.environ.get(key)
        if not raw:
            continue
        cleaned = [part.strip() for part in raw.split(",") if part.strip() and "::" not in part]
        os.environ[key] = ",".join(cleaned)


_sanitize_no_proxy()

timeout = httpx.Timeout(10.0, connect=60.0, pool=30.0, read=120.0)
limits = httpx.Limits(max_keepalive_connections=None, max_connections=None)

achat_httpx_client = httpx.AsyncClient(timeout=timeout, limits=limits, verify=False)
aembed_httpx_client = httpx.AsyncClient(timeout=timeout, limits=limits, verify=False)
