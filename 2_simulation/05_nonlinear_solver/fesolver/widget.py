"""The setup page as a notebook widget that talks to the kernel, not to a socket.

A notebook renderer such as VS Code puts its outputs into a webview whose
content-security policy allows no request to http://127.0.0.1 (``connect-src
https:``, ``child-src https: data:``), so neither a ``srcdoc`` copy of the page
nor an ``<iframe src="http://127.0.0.1:8765/">`` can reach the server there.
The widget route needs no socket: the page runs inside an ``<iframe srcdoc>``
of an anywidget view, and every request the page would send over HTTP goes
through ``window.parent.__fe_comm`` to the widget's JS, from there as a comm
message to this Python object, which dispatches it into the same FastAPI app
in process (Starlette's ``TestClient``) and sends the answer back.  The page
code is the same, its transport ``api()`` picks the bridge when it exists.

    from fesolver.widget import FEPage
    FEPage()                                      # the unit TMSE; FEPage(kind="TMSEB", assembly={"n_x": 2, "n_y": 1})

The HTTP server of ``fesolver.server`` is not needed for the widget; the link
above the page opens the same page in a browser tab when a server runs.
"""
from __future__ import annotations

import json
import threading

import anywidget
import traitlets


_ESM = r"""
export function render({ model, el }) {
  const pending = new Map();
  let seq = 0;
  model.on("msg:custom", (msg) => {                              // an answer of the kernel: {id, status, json}
    const p = pending.get(msg.id); if (!p) return; pending.delete(msg.id); p(msg);
  });
  window.__fe_comm = (req) => new Promise((resolve) => {         // the page (same-origin srcdoc frame) calls window.parent.__fe_comm
    const id = ++seq; pending.set(id, resolve); model.send({ id, ...req });
  });
  const link = document.createElement("div");
  link.style.cssText = "font:12px sans-serif;color:#52514e;margin:0 0 4px";
  link.innerHTML = model.get("server") ? `served at <a href="${model.get("server")}/" target="_blank">${model.get("server")}/</a>` : "";
  const frame = document.createElement("iframe");
  frame.setAttribute("width", "100%"); frame.setAttribute("height", String(model.get("height"))); frame.setAttribute("title", "FE setup");
  frame.style.cssText = "border:1px solid #e6e5e1;border-radius:4px;background:#fcfcfb";
  frame.srcdoc = model.get("page");
  el.appendChild(link); el.appendChild(frame);
}
"""


class FEPage(anywidget.AnyWidget):
    """The setup page of an assembly, answered by the solver in this kernel."""
    _esm = _ESM
    page = traitlets.Unicode("").tag(sync=True)
    server = traitlets.Unicode("").tag(sync=True)
    height = traitlets.Int(1500).tag(sync=True)

    def __init__(self, kind="TMSE", assembly=None, out_dir="outputs", parameters=None, case=None, height=1500, server="", **kw):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")                           # starlette's note on httpx versions, nothing for the notebook
            from fastapi.testclient import TestClient
        from .server import create_app
        from .setup_page import build_setup_page, geometry_json

        super().__init__(height=height, server=server, **kw)
        self.app = create_app(out_dir, kind, assembly or {"n_x": 1, "n_y": 1})
        self.client = TestClient(self.app)
        self._lock = threading.Lock()
        geom = geometry_json(kind, parameters, assembly or {"n_x": 1, "n_y": 1})
        self.page = build_setup_page(geom, case, server="", path=None)   # SERVER "" and the bridge present: every request goes through the comm
        self.on_msg(self._handle)

    def _handle(self, widget, content, buffers):
        """One request of the page: {id, method, path, body} -> the app -> {id, status, json}."""
        rid, method, path, body = content.get("id"), content.get("method", "GET"), content.get("path", "/"), content.get("body")
        try:
            with self._lock:
                r = self.client.request(method, path, json=body) if body is not None else self.client.request(method, path)
            try:
                data = r.json()
            except Exception:
                data = r.text
            self.send(dict(id=rid, status=r.status_code, statusText=r.reason_phrase, json=data))
        except Exception as e:                                        # the page shows the message in its status line
            self.send(dict(id=rid, status=500, statusText=f"{type(e).__name__}: {e}", json=dict(error=f"{type(e).__name__}: {e}")))
