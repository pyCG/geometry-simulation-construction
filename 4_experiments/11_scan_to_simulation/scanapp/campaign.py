"""The scan campaign the app works on: its folders, its scans and the module they are compared against.

A campaign is a folder data/<name>/ with the raw scanner STLs in raw/ (the files the user puts there or
drops onto the page), the pipeline caches in cache/ and the app's own files in app/: module.json (the module of
the comparison), status.json and engine.log of the last calculation, and views/<set>/<scan>/ (the data the page
draws, derived from the caches). The pipeline results of WB2-LC3 stay where the notebook keeps them
(WB2-LC3/Output), so every scan the notebook computed is ready here too.

The process works on one campaign at a time, set in the environment before scan_pipeline is imported (`activate`),
so the pipeline, its isolated workers and the engine all read and write the same folders.
"""
from __future__ import annotations

import datetime as dt
import importlib
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCANS = HERE.parent                                              # 4_experiments/11_scan_to_simulation
REPO = SCANS.parents[1]
ROOT = Path(os.environ.get("SCAN_APP_ROOT") or SCANS / "data")      # the campaigns
DEFAULT = "WB2-LC3"
PIPELINE = SCANS / "WB2-LC3" / "scripts"
PRESETS = REPO / "1_geometry" / "01_differentiable_geometry" / "presets"      # the module presets of stage 01

#: the analytical parameters of the comparison, in page order, with unit and the pipeline key
PARAMS = [("a", "mm"), ("b", "mm"), ("c", "mm"), ("gamma", "rad"), ("e_x", "mm"), ("e_y", "mm"), ("h", "mm")]
KINDS = ("TMSEB", "TMSE", "TMS")


def folder(name=None):
    return ROOT / (name or DEFAULT)


def out_dir(name=None):
    """Where the pipeline writes its per-scan results (h arrays, as-built surfaces)."""
    name = name or DEFAULT
    return SCANS / "WB2-LC3" / "Output" if name == DEFAULT else folder(name) / "output"


def app_dir(name=None):
    d = folder(name) / "app"
    d.mkdir(parents=True, exist_ok=True)
    return d


def campaigns():
    return sorted(p.name for p in ROOT.iterdir() if (p / "raw").is_dir()) if ROOT.is_dir() else []


def create(name):
    name = re.sub(r"[^A-Za-z0-9_.+-]+", "_", (name or "").strip()).strip("_.")
    if not name:
        raise ValueError("a campaign needs a name")
    (folder(name) / "raw").mkdir(parents=True, exist_ok=True)
    return name


def last_campaign():
    """The campaign of the last session, so a plain ScanPage() comes back to it and to a calculation running there;
    WB2-LC3 the first time or when that folder is gone."""
    try:
        name = (ROOT / ".last_campaign").read_text(encoding="utf-8").strip()
    except OSError:
        return DEFAULT
    return name if name in campaigns() else DEFAULT


def remember_campaign(name):
    try:
        (ROOT / ".last_campaign").write_text(name, encoding="utf-8")
    except OSError:
        pass


def env(name=None):
    """The environment that points scan_pipeline at the campaign."""
    return {"SCAN_DATA_DIR": str(folder(name)), "SCAN_OUT_DIR": str(out_dir(name))}


def activate(name=None):
    """Point this process at the campaign and import the pipeline; returns scan_pipeline. The pipeline reads its
    folders when imported, so moving to another campaign imports it again (same module object, as the notebook
    widget does in its kernel; a server process starts again instead)."""
    os.environ.update(env(name))
    if str(PIPELINE) not in sys.path:
        sys.path.insert(0, str(PIPELINE))
    if "scan_pipeline" in sys.modules:
        sp = sys.modules["scan_pipeline"]
        if Path(sp.DATA_DIR) != folder(name):
            importlib.reload(sp)
        return sp
    import scan_pipeline as sp
    return sp


# ------------------------------------------------------------------ the module of the comparison

def presets(skipped=None):
    """{name: module} of the module-page presets (WB2.0, WB1.0 and the saved ones), as the comparison reads them. A file
    that does not read is left out, its name added to the list skipped."""
    res = {}
    files = sorted(PRESETS.glob("*.json"), key=lambda f: ({"WB2.0": 0, "WB1.0": 1}.get(f.stem, 2), f.stem.lower()))
    for f in files:
        try:
            m = from_preset(json.loads(f.read_text(encoding="utf-8")))
        except (OSError, ValueError, TypeError, AttributeError):
            if skipped is not None:
                skipped.append(f.name)
            continue
        m["preset"] = f.stem
        res[f.stem] = m
    return res


def from_preset(d):
    """A module-page preset as the comparison's module: the seven generating parameters, the stage as the kind (WB1.0
    is TMS: no extension without e_y)."""
    import scan_pipeline as sp
    m = {k: float(d.get(k, sp.DEFAULT_KWARGS[k])) for k, _ in PARAMS}
    stage = d.get("stage", "TMSEB")
    if stage not in KINDS or (stage != "TMS" and abs(m["e_y"]) < 1e-9):
        stage = "TMS"
    m["kind"] = stage
    return m


def save_preset(name, module, overwrite=False):
    """Write the module as a module-page preset (presets/<name>.json): the WB2.0 file with the module's
    parameters and stage, so the module page opens it too. An existing preset is replaced only when asked:
    FileExistsError otherwise."""
    name = re.sub(r"[^A-Za-z0-9_.+-]+", "_", (name or "").strip()).strip("_.")
    if not name:
        raise ValueError("a preset needs a name")
    if (PRESETS / ("%s.json" % name)).exists() and not overwrite:
        raise FileExistsError(name)
    base = PRESETS / "WB2.0.json"
    d = json.loads(base.read_text(encoding="utf-8")) if base.exists() else {}
    for k, _ in PARAMS:
        d[k] = float(module[k])
    d["gamma_map"] = float(module["gamma"])
    d["stage"] = module.get("kind", "TMSEB")
    d["name"] = name
    PRESETS.mkdir(parents=True, exist_ok=True)
    (PRESETS / ("%s.json" % name)).write_text(json.dumps(d, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return name


def load_module(name=None):
    f = app_dir(name) / "module.json"
    if f.exists():
        try:
            return clean_module(json.loads(f.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            pass
    p = presets()
    return clean_module(p.get("WB2.0") or next(iter(p.values()), {}))


def clean_module(m):
    import scan_pipeline as sp
    res = {k: float(m.get(k, sp.DEFAULT_KWARGS[k])) for k, _ in PARAMS}
    res["kind"] = m.get("kind") if m.get("kind") in KINDS else "TMSEB"
    res["preset"] = m.get("preset") or ""
    return res


def save_module(m, name=None):
    m = clean_module(m)
    (app_dir(name) / "module.json").write_text(json.dumps(m, indent=1) + "\n", encoding="utf-8")
    return m


def configure(m):
    """Configure scan_pipeline for the module; returns the pipeline's cache tag."""
    import scan_pipeline as sp
    kw = {k: m[k] for k, _ in PARAMS}
    # integral values as the campaign defaults write them, so the default design keeps its untagged caches
    for k, v in list(kw.items()):
        d = sp.DEFAULT_KWARGS[k]
        if isinstance(d, int) and float(v).is_integer():
            kw[k] = int(v)
    sp.configure(kind=m["kind"], verbose=False, **kw)
    return sp.CACHE_TAG


def set_name():
    """Folder name of the module's views: the kind plus the pipeline's cache tag, and _cast when the scans are
    compared with the cast module of the formwork (scan_pipeline.CAST: the dz layer, the slot, the openings)."""
    import scan_pipeline as sp
    return sp.KIND + sp.CACHE_TAG + ("_cast" if getattr(sp, "CAST", False) and sp.KIND == "TMSEB" else "")


# ------------------------------------------------------------------ scans

_TOKEN = re.compile(r"^([A-Za-z]{1,3})0*(\d{1,3})$")
#: words of letters and a number that do not name a specimen: project and mix (WB2, LC3), version and age (v2, r2, d7,
#: day5, Tag7)
_NOT_SPECIMEN = {"WB", "LC", "V", "R", "D", "DAY", "TAG"}


def _header_date(path):
    """The scan date the scanner writes into a binary STL header (VXelements_Binary_STL, version and yyyymmdd on
    lines of their own), or None."""
    try:
        with open(path, "rb") as f:
            head = f.read(80)
    except OSError:
        return None
    m = re.search(rb"STL[^0-9]+(?:\d+[^0-9]+)*?(20\d{6})(?!\d)", head)
    if not m:
        return None
    try:
        return dt.datetime.strptime(m.group(1).decode(), "%Y%m%d").date()
    except ValueError:
        return None


def _date(stem):
    """The scan date in a file name: the last group of 8 digits, yyyymmdd or ddmmyyyy."""
    for g in reversed(re.findall(r"(?<!\d)(\d{8})(?!\d)", stem)):
        for fmt in ("%Y%m%d", "%d%m%Y"):
            try:
                d = dt.datetime.strptime(g, fmt).date()
            except ValueError:
                continue
            if 2000 <= d.year <= 2100:
                return d
    return None


def derive(fname, campaign=None):
    """Registry entry and scan id of a file the registry does not know, from the naming of the campaign:
    E04_20261006.stl, E04-ausschalen-20261006.stl (scanned at demoulding), E04-8Tage-20261014.stl (8 days after),
    E06-K-20261002.stl (the Instron batch, EK06), WB2-LC3-M5.stl (project and mix in front, no date: M5).
    The specimen is the last word of letters and a number that is no project, mix, version or age and not part of the
    campaign's name; the id is <specimen>_<yyyymmdd>, the specimen alone without a date, the cleaned file name without
    a specimen. Corrections go into scan_registry.json by hand."""
    stem = Path(fname).stem
    d = _date(stem) or (_header_date(fname) if Path(fname).exists() else None)
    skip = {t.upper() for t in re.split(r"[ _-]+", campaign or DEFAULT)}
    spec = None
    for tok in reversed(re.split(r"[ _-]+|(?<=\d)(?=[A-Za-z])", stem)):         # E06day1: E06, day1
        m = _TOKEN.match(tok)
        if m and tok.upper() not in skip and m.group(1).upper() not in _NOT_SPECIMEN:
            letters, num = m.group(1).upper(), int(m.group(2))
            if letters == "E" and re.search(r"[ _-]K([ _-]|$)", stem):
                letters = "EK"
            spec = "%s%02d" % (letters, num) if letters != "M" else "M%d" % num
            break
    if spec and d:
        sid = "%s_%s" % (spec, d.strftime("%Y%m%d"))
    elif spec:
        sid = spec
    else:
        sid = re.sub(r"[^A-Za-z0-9_.+-]+", "_", stem).strip("_.") or "scan"
    demoulded = None
    if d is not None:
        low = stem.lower()
        days = (re.search(r"(?<![a-z0-9])(\d{1,3})[ _-]?(tage|tag|days|day)(?![a-z])", low)
                or re.search(r"(?<![a-z])(tage|tag|days|day)[ _-]?(\d{1,3})(?!\d)", low))
        if days:                                                 # a number of days stated in the name wins (8Tage, day5, Tag 7)
            n = next(g for g in days.groups() if g.isdigit())
            demoulded = d - dt.timedelta(days=int(n))
        elif "ausschal" in low or "demould" in low or "demold" in low:
            demoulded = d
    group = re.match(r"[A-Z]+", spec).group(0) if spec else "new"
    entry = dict(specimen=spec or sid, file=Path(fname).name, group=group,
                 date=d.isoformat() if d else None, demoulded=demoulded.isoformat() if demoulded else None)
    return sid, entry


def inboxes(name=None):
    """The folders new scanner files are dropped into for a campaign: <campaign>/inbox, and for WB2-LC3 the folder
    WB2-LC3/input_scans_stl next to the notebook."""
    name = name or DEFAULT
    out = [folder(name) / "inbox"]
    if name == DEFAULT and ROOT == SCANS / "data":
        out.append(SCANS / "WB2-LC3" / "input_scans_stl")
    return [d for d in out if d.is_dir()]


def _ignored(name=None):
    """File names of the inboxes left out (one per line in <campaign>/inbox_ignore.txt, # comments)."""
    f = folder(name) / "inbox_ignore.txt"
    if not f.exists():
        return set()
    return {ln.split("#")[0].strip() for ln in f.read_text(encoding="utf-8").splitlines()} - {""}


def _same_file(a, b):
    """Two STLs with the same size and the same first 64 kB: the same scan under another name."""
    try:
        if a.stat().st_size != b.stat().st_size:
            return False
        with open(a, "rb") as fa, open(b, "rb") as fb:
            return fa.read(65536) == fb.read(65536)
    except OSError:
        return False


def sync_inbox(name=None):
    """Every STL of the inboxes that raw/ does not hold yet, under its own name or as the same file under another
    name, is hard-linked into raw/ (the same file on disk, copied when the folders are on different disks). Returns
    the names added."""
    import shutil
    raw = folder(name) / "raw"
    if not raw.is_dir():
        return []
    have = {p.name: p for p in raw.iterdir() if p.suffix.lower() == ".stl"}
    skip, added = _ignored(name), []
    for box in inboxes(name):
        for p in sorted(box.iterdir()):
            if p.suffix.lower() != ".stl" or p.name.startswith(".") or p.name in have or p.name in skip:
                continue
            if any(_same_file(p, q) for q in have.values()):
                continue
            if stl_problem(p):                                   # still being written, or no STL
                continue
            try:
                os.link(p, raw / p.name)
            except OSError:
                shutil.copy2(p, raw / p.name)
            have[p.name] = raw / p.name
            added.append(p.name)
    return added


def stl_files(name=None):
    raw = folder(name) / "raw"
    if not raw.is_dir():
        return []
    return sorted((p for p in raw.iterdir() if p.suffix.lower() == ".stl" and not p.name.startswith(".")),
                  key=lambda p: p.name.lower())


def signature(name=None):
    """Changes when a file is added, removed or rewritten, a calculation writes its status, the module or the registry
    changes, or a process computes or deletes results, the notebook too: the page polls it."""
    a = app_dir(name)
    try:
        sync_inbox(name)
    except OSError:
        pass
    items = [(p.name, p.stat().st_size, int(p.stat().st_mtime)) for p in stl_files(name)]
    n = len(items)
    for p in (a / "status.json", a / "module.json", folder(name) / "scan_registry.json"):
        items.append((p.name, p.stat().st_mtime_ns if p.exists() else 0))
    for d, kinds in ((folder(name) / "cache", (".pkl", ".stl")), (out_dir(name), (".npy",))):
        newest, count = 0, 0
        try:
            with os.scandir(d) as it:
                for e in it:
                    if e.name.endswith(kinds):
                        newest, count = max(newest, e.stat().st_mtime_ns), count + 1
        except OSError:
            pass
        items.append((newest, count))
    return str(abs(hash(tuple(items)))), n


def register(name=None):
    """Bring the registry up to date with the raw folder: a file the pipeline's registry does not know gets an
    entry in the campaign's scan_registry.json (and in this process's registry); returns [(scan id, path)] of
    every STL in raw/."""
    import scan_pipeline as sp
    try:
        sync_inbox(name)
    except OSError:
        pass
    reload_registry()
    by_file = {s["file"]: sid for sid, s in sp.SCAN_REGISTRY.items()}
    extra_f = Path(sp.REGISTRY_FILE)
    res = []
    for p in stl_files(name):
        sid = by_file.get(p.name)
        if sid is None:
            sid, entry = derive(str(p), name)
            if entry["demoulded"] is None:                       # a later scan of a specimen already known
                entry["demoulded"] = next((s["demoulded"] for s in sp.SCAN_REGISTRY.values()
                                           if s.get("specimen") == entry["specimen"] and s.get("demoulded")), None)
            base, k = sid, 2
            while sid in sp.SCAN_REGISTRY and sp.SCAN_REGISTRY[sid]["file"] != p.name:
                sid, k = "%s_%d" % (base, k), k + 1
            sp.SCAN_REGISTRY[sid] = entry
            by_file[p.name] = sid
        sp.SCAN_PATHS[sid] = str(p)
        res.append((sid, p))
    try:                                                         # nothing is written over a hand edit that does not read
        raw = json.loads(extra_f.read_text(encoding="utf-8")) if extra_f.exists() else {}
    except (OSError, ValueError):
        return res
    missing = {sid: sp.SCAN_REGISTRY[sid] for sid, _ in res if sid not in sp.CODE_SCANS and sid not in raw}
    if isinstance(raw, dict) and missing:                        # in one step: the engine may read it at any moment
        tmp = extra_f.with_name("%s.%d.tmp" % (extra_f.name, os.getpid()))
        tmp.write_text(json.dumps({**raw, **missing}, indent=1) + "\n", encoding="utf-8")
        os.replace(tmp, extra_f)
    return res


def reload_registry():
    """This process's registry as scan_registry.json says now: entries the engine added, corrections made by hand. The
    lines of the code stay first; a file that does not read changes nothing. Returns the problems of the file."""
    import scan_pipeline as sp
    good, problems = sp.added_scans()
    if any(p.startswith("UNREADABLE") for p in problems):
        return problems
    for sid in [s for s in sp.SCAN_REGISTRY if s not in sp.CODE_SCANS and s not in good]:
        del sp.SCAN_REGISTRY[sid]
    for sid, s in good.items():
        if sid not in sp.CODE_SCANS:
            sp.SCAN_REGISTRY[sid] = s
    return problems


def stl_problem(path):
    """Why a file cannot be a scan, in a quick look before anything stored is deleted for it; None when it can: a binary
    STL of exactly its stated size (a copy cut short fails here), or an ASCII one with facets."""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        head = f.read(65536)
    if len(head) >= 84 and size == 84 + 50 * int.from_bytes(head[80:84], "little") and size > 84:
        return None
    if head[:5].lower() == b"solid" and b"facet" in head:
        return None
    return "%s does not read as an STL (empty, cut short or another kind of file)" % Path(path).name


def stl_stamp(path):
    """What identifies the contents of a file for the list: its size and modification time."""
    st = os.stat(path)
    return [st.st_size, int(st.st_mtime)]


def state_of(sid, path):
    """computed (every pipeline cache of the module there), partial, new, or stale (the STL is newer than the
    cached pipeline result)."""
    import scan_pipeline as sp
    files = sp.cache_files(sid)
    have = [os.path.exists(f) for f in files]
    if not have[0]:                      # the h arrays of the scan alone do not make a module's result
        return "new", 0
    if not all(have):
        return "partial", sum(have)
    if os.path.getmtime(path) > os.path.getmtime(files[0]) + 1:
        return "stale", len(have)
    return "computed", len(have)
