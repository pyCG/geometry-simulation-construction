"""The scan app as a notebook widget: ScanPage() in a cell.

A notebook renderer such as VS Code puts its outputs into a webview that allows no request to http://127.0.0.1, so the
page runs inside an <iframe srcdoc> of an anywidget view and every request it would send over HTTP goes through the
__scan_comm of its frame element to the widget's JS, from there as a comm message to this object, which passes it to
the FastAPI app in this kernel (Starlette's TestClient, no socket) and sends the answer back, as the module, spacer and
FE pages do. Binary data travels as base64 text, the same way as everything else.

The page polls and some requests take seconds (the first cuts of a scan, a mesh), so every request is answered in a
worker thread and the kernel stays free. ipykernel keeps the parent of a message in a context variable that a new
thread does not have, so each answer runs in a copy of the handler's context. The calculation is its own process,
detached from the kernel: it goes on through a restart or an interrupt, and the next ScanPage() finds it through its
status file.

scan_pipeline is configured for one campaign and one module per process, so a kernel shows one page: a new ScanPage()
closes the page before it.
"""
import base64
import concurrent.futures as cf
import contextvars
import json
import threading
import warnings

import anywidget
import traitlets

with warnings.catch_warnings():
    warnings.simplefilter("ignore")                               # starlette's note on httpx versions, nothing for the notebook
    from fastapi.testclient import TestClient

from . import campaign as cp
from .app import build_page, create_app

_ESM = r"""
function render({ model, el }) {
  const pending = new Map(), view = Math.random().toString(36).slice(2);    // one model can show in two views
  let seq = 0;
  const answer = (msg) => { const p = pending.get(msg.id); if (!p) return; pending.delete(msg.id); p(msg); };
  model.on("msg:custom", answer);
  const frame = document.createElement("iframe");
  frame.setAttribute("width", "100%"); frame.setAttribute("height", String(model.get("height"))); frame.setAttribute("title", "scan analysis");
  frame.style.cssText = "border:1px solid #e3e8ef;border-radius:6px;background:#f3f5f8;display:block";
  // on the frame: all outputs of a notebook share one window
  frame.__scan_comm = (req) => new Promise((resolve) => { const id = view + ":" + (++seq); pending.set(id, resolve); model.send({ id, ...req }); });
  frame.__scan_reload = () => { frame.srcdoc = model.get("page"); };
  frame.srcdoc = model.get("page");
  el.appendChild(frame);
  return () => model.off("msg:custom", answer);
}
export default { render };
"""


class ScanPage(anywidget.AnyWidget):
    """The page of a campaign (data/<campaign>), answered by this kernel; without a name the campaign of the last
    session, so the notebook comes back to a calculation running there."""
    _esm = _ESM
    page = traitlets.Unicode("").tag(sync=True)
    height = traitlets.Int(820).tag(sync=True)
    _live = None                                                  # the one page of this kernel

    _page = None                                                  # the file in page/, None: the scan app

    def __init__(self, campaign=None, height=820, **kw):
        name = campaign or cp.last_campaign()
        if name not in cp.campaigns():
            raise ValueError("no campaign %s in %s (one with a raw/ folder)" % (name, cp.ROOT))
        super().__init__(height=height, page=build_page(self._page), **kw)
        if ScanPage._live is not None:
            ScanPage._live.close()
        ScanPage._live = self
        self._tls = threading.local()
        self._switching = threading.Lock()
        self.app = None
        self._open(name)
        self._pool = cf.ThreadPoolExecutor(max_workers=4, thread_name_prefix="scan-page")
        self.on_msg(self._handle)

    def close(self):
        self._stop()
        if getattr(self, "_pool", None) is not None:
            self._pool.shutdown(wait=False)
        if ScanPage._live is self:
            ScanPage._live = None
        super().close()

    def _stop(self):
        if getattr(self, "app", None) is not None:
            self.app.state.stop.set()
            self.app.state.warm.join(timeout=20)                  # at most one ladder, it must not outlive its campaign
            self.app.state.sections.clear()

    def _open(self, name):
        from .views import LOCK
        self._stop()
        with LOCK:
            self.app = create_app(name, embedded=True)

    def _switch_if_asked(self):
        """The campaign a request asked for, opened once however many requests finish at that moment; the thread of
        the campaign before must be gone first, the pipeline then points at the new folders."""
        with self._switching:
            new, old = self.app.state.switch_to, self.app.state.name
            if not new:
                return
            self.app.state.switch_to = None
            try:
                self._open(new)
            except Exception:                                     # the page stays on its campaign and shows the message
                self._open(old)
                raise

    def _client(self):
        c = getattr(self._tls, "client", None)
        if c is None or c.app is not self.app:
            c = self._tls.client = TestClient(self.app)
        return c

    def _handle(self, widget, content, buffers):
        self._pool.submit(contextvars.copy_context().run, self._answer, content)

    def _answer(self, content):
        """One request of the page: {id, method, path, json or b64} -> the app -> {id, status, type, text or b64}."""
        msg = dict(id=content.get("id"))
        try:
            kw = {}
            if content.get("json") is not None:
                kw["json"] = content["json"]
            elif content.get("b64") is not None:
                kw["content"] = base64.b64decode(content["b64"])
            r = self._client().request(content.get("method", "GET"), content.get("path", "/"), **kw)
            ctype = r.headers.get("content-type", "")
            msg.update(status=r.status_code, statusText=r.reason_phrase or "", type=ctype)
            if ctype.startswith("application/octet-stream"):
                msg["b64"] = base64.b64encode(r.content).decode("ascii")
            else:
                msg["text"] = r.text
            self._switch_if_asked()                               # before the answer: the page reloads on it
        except Exception as e:                                    # the page shows the message
            text = "%s: %s" % (type(e).__name__, e)
            msg.update(status=500, statusText=text, type="application/json", text=json.dumps(dict(error=text)))
        self.send(msg)


class ExplorerPage(ScanPage):
    """The cross-section explorer of a campaign: the list of its scans (every STL of raw/ and of the inboxes,
    WB2-LC3/input_scans_stl for WB2-LC3, each with a Run button until it is calculated), the cut at x or y = const
    on a slider against the design as cast, and the top view with the thickness deviation and the cut. Same kernel
    rules as ScanPage: one page per kernel, a new one closes the one before."""
    _page = "explorer.html"

    def __init__(self, campaign=None, height=860, **kw):
        super().__init__(campaign=campaign, height=height, **kw)
