"""Exit successfully when the server can serve: the model is ready, or it is deliberately unloaded and waiting."""
import json
import os
import sys
from urllib.request import ProxyHandler, build_opener


def healthy(payload):
    """`ready`, or warm standby: the container was started with start_unloaded, the model is not loaded (`unloaded`)
    and the last load did not fail. A failed load keeps `load_error` set until a load succeeds, so it stays unhealthy.
    A container without start_unloaded that is unloaded (a model-management unload, an idle unload) is not ready."""
    if not isinstance(payload, dict) or payload.get("load_error") is not None:
        return False
    if payload.get("ready") is True:
        return True
    return payload.get("status") == "ok" and payload.get("start_unloaded") is True and payload.get("unloaded") is True


def health_url(environ=os.environ):
    host = environ.get("TINTERO_HOST") or "0.0.0.0"
    if host == "0.0.0.0":
        host = "127.0.0.1"
    if host == "::":
        host = "::1"
    if ":" in host:
        host = f"[{host}]"
    return f"http://{host}:{environ.get('TINTERO_PORT') or '8080'}/health"


def probe(environ=os.environ, timeout=2):
    try:
        with build_opener(ProxyHandler({})).open(health_url(environ), timeout=timeout) as response:
            return response.status == 200 and healthy(json.load(response))
    except (OSError, ValueError):
        return False


if __name__ == "__main__":
    sys.exit(0 if probe() else 1)
