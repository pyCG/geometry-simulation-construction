"""The scan pages in a browser tab, from a notebook cell: explorer_link() makes sure the app server of the campaign runs
(python -m scanapp.app, its own process, detached so it outlives the kernel) and shows the links to the explorer and
to the full scan app. The server answers the browser directly, the kernel is not involved; stop_server() ends it."""
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from . import campaign as cp
from .app import _LAUNCH

PORT = 8772


def _state(port):
    """The campaign of the server on the port, or None when nothing answers."""
    try:
        with urllib.request.urlopen("http://127.0.0.1:%d/api/state" % port, timeout=1.0) as r:
            return json.loads(r.read().decode("utf-8")).get("campaign")
    except Exception:
        return None


def _files(port):
    d = cp.app_dir(cp.DEFAULT)
    return d / ("server_%d.log" % port), d / ("server_%d.pid" % port)


def ensure_server(campaign=None, port=PORT, wait=90):
    """The server of the campaign on the port: the one running, else a new detached one (a server of another
    campaign on the port is stopped first). Returns the base URL."""
    name = campaign or cp.last_campaign()
    if name not in cp.campaigns():
        raise ValueError("no campaign %s in %s (one with a raw/ folder)" % (name, cp.ROOT))
    running = _state(port)
    if running == name:
        return "http://127.0.0.1:%d/" % port
    if running is not None:
        stop_server(port)
    log, pid = _files(port)
    cmd = [sys.executable, "-m", "scanapp.app", "--campaign", name, "--port", str(port), "--no-browser"]
    subprocess.run([sys.executable, "-c", _LAUNCH, str(log), str(pid)] + cmd, cwd=cp.SCANS, check=True,
                   stdin=subprocess.DEVNULL, capture_output=True, timeout=60,
                   env=dict(os.environ, MPLBACKEND="Agg", PYTHONUNBUFFERED="1"))
    t0 = time.time()
    while _state(port) != name:
        if time.time() - t0 > wait:
            tail = log.read_text(encoding="utf-8", errors="replace")[-800:] if log.exists() else ""
            raise RuntimeError("the scan server did not start within %d s:\n%s" % (wait, tail))
        time.sleep(0.5)
    return "http://127.0.0.1:%d/" % port


def stop_server(port=PORT):
    """End the server this module started on the port (by its pid file)."""
    import signal
    _, pid = _files(port)
    try:
        os.killpg(os.getpgid(int(pid.read_text().strip())), signal.SIGTERM)
    except (OSError, ValueError):
        pass
    t0 = time.time()
    while _state(port) is not None and time.time() - t0 < 10:
        time.sleep(0.3)


def explorer_link(campaign=None, port=PORT):
    """Start (or find) the server and show the links: the cross-section explorer and the full scan app."""
    from IPython.display import HTML
    base = ensure_server(campaign, port)
    style = "font:13px -apple-system,Segoe UI,Roboto,sans-serif"
    return HTML(f'<div style="{style}">'
                f'<a href="{base}explorer" target="_blank"><b>Cross-section explorer</b></a> &nbsp; {base}explorer'
                f'<br><a href="{base}" target="_blank">Scan app</a> &nbsp; {base}</div>')
