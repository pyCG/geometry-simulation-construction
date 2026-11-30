"""The test files of a calibration project: read, conditioned by fixed rules and averaged (no fitting).

A project folder holds tests/tension/, tests/bending/ and tests/module/; every table there is one specimen: a text export of the
testing machine (.txt, .asc, .csv, .tsv, .dat; testXpert and catman write a header line ``name [unit]`` per column,
tab separated, the decimal comma, a trailing tab per row) or a spreadsheet (.xlsx, .xls). Binary testXpert files
(.tsx) are listed and skipped.

read(path): the columns (name, unit) and the numbers. The delimiter is the one of tab, semicolon and comma that splits
the rows into the most fields, the decimal mark the comma when the numbers carry one and the delimiter is not the
comma, the header the last line above the first numeric row.

condition(table, kind, opt): the curve of one specimen, by the rules
  force    the force column (name Kraft/Force/Load/Last or unit N, kN, MN), in N;
  measure  tension: the mean of the transducer columns (every length column except the crosshead) over the gauge
           length, a strain; bending: the crosshead (Weg, Traverse, Position, Crosshead, Stroke, Deflection), in mm;
  sign     force and measure turned positive at the peak force;
  zero     the measure re-zeroed when its first value exceeds 0.1 per cent of its value at the peak force;
  branch   up to the peak force.
Each rule can be overridden per file (options in project.json, tests.<kind>.files.<file name>).

mean_curve(curves, k0): the curves made monotone in the measure (running maximum), a test that starts under a
preload above 2 per cent of its peak shifted by F_0/k0 (k0 the elastic stiffness of the specimen), the mean on one
grid of n points to the end of the shortest test, and a moving average of win points blended in between blend[0] and
blend[1] (the scatter of the cracked branch; the linear part and the first crack stay raw)."""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import numpy as np

TEXT = {".txt", ".asc", ".csv", ".tsv", ".dat", ".tx"}
SHEET = {".xlsx", ".xls"}
BINARY = {".tsx"}
KINDS = ("tension", "bending", "module")
FORCE_NAMES = re.compile(r"kraft|force|load|last", re.I)
CROSSHEAD_NAMES = re.compile(r"\bweg\b|traverse|crosshead|position|stroke|standardweg|deflection|durchbiegung|displacement", re.I)
FORCE_UNITS = {"n": 1.0, "kn": 1e3, "mn": 1e6}
LENGTH_UNITS = {"mm": 1.0, "m": 1e3, "cm": 10.0, "µm": 1e-3, "um": 1e-3}
STRAIN_UNITS = {"%": 1e-2, "‰": 1e-3, "-": 1.0, "mm/mm": 1.0, "µm/m": 1e-6, "um/m": 1e-6}


def _split_header(field):
    """'Kraft [kN]' -> ('Kraft', 'kN'); 'Zeit  1 - Langsame Messrate [s]' -> ('Zeit  1 - Langsame Messrate', 's')."""
    f = field.strip().strip('"')
    m = re.match(r"^(.*?)\s*[\[(]([^\])]*)[\])]\s*$", f)
    return (m.group(1).strip(), m.group(2).strip()) if m else (f, "")


def _num(s, dec):
    s = s.strip().strip('"')
    if not s:
        return np.nan
    if dec == ",":
        s = s.replace(".", "").replace(",", ".") if s.count(",") == 1 and s.count(".") >= 1 else s.replace(",", ".")
    return float(s)


def _is_num(s, dec):
    try:
        _num(s, dec); return bool(s.strip())
    except ValueError:
        return False


@lru_cache(maxsize=64)
def _read(path, mtime):
    p = Path(path); ext = p.suffix.lower()
    if ext in SHEET:
        import pandas as pd
        df = pd.read_excel(p, header=None)
        rows = [[("" if v != v else str(v)) for v in r] for r in df.itertuples(index=False)]
        dec, delim = ".", None
    else:
        raw = p.read_bytes()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = raw.decode("latin-1")
        lines = [ln for ln in text.splitlines()]
        sample = [ln for ln in lines[:400] if ln.strip()]
        delim = max(("\t", ";", ","), key=lambda d: np.median([len(ln.split(d)) for ln in sample]) if sample else 0)
        body = " ".join(sample[-100:])
        dec = "," if delim != "," and re.search(r"\d,\d", body) else "."
        rows = [ln.split(delim) for ln in lines]
    i0 = next((i for i, r in enumerate(rows) if sum(1 for f in r if f.strip()) >= 2 and all(_is_num(f, dec) for f in r if f.strip())), None)
    if i0 is None:
        raise ValueError("no numeric rows found")
    head = next((rows[i] for i in range(i0 - 1, -1, -1) if sum(1 for f in rows[i] if str(f).strip()) >= 2), None)
    ncol = max(len([f for f in rows[i0] if f.strip()]), len([f for f in (head or []) if str(f).strip()]))
    names = [_split_header(str(f)) for f in (head or [])][:ncol] if head else []
    names += [("column %d" % (k + 1), "") for k in range(len(names), ncol)]
    data = []
    for r in rows[i0:]:
        f = [x for x in r]
        while f and not str(f[-1]).strip():                 # the trailing delimiter of testXpert rows
            f.pop()
        if not f:
            continue
        try:
            v = [_num(str(x), dec) for x in f[:ncol]]
        except ValueError:
            break                                           # a footer
        data.append(v + [np.nan] * (ncol - len(v)))
    return [dict(name=n, unit=u) for n, u in names], np.array(data, float), dict(delimiter={"\t": "tab", ";": "semicolon", ",": "comma", None: "sheet"}[delim], decimal=dec)


def read(path):
    """columns [{name, unit}], data (rows, columns), format {delimiter, decimal} of a test file."""
    p = Path(path)
    return _read(str(p), p.stat().st_mtime)


def guess(columns, kind):
    """The default force column and measure columns of a test file of kind tension or bending (indices)."""
    force = next((i for i, c in enumerate(columns) if c["unit"].lower() in FORCE_UNITS), None)
    if force is None:
        force = next((i for i, c in enumerate(columns) if FORCE_NAMES.search(c["name"])), None)
    length = [i for i, c in enumerate(columns) if c["unit"].lower() in LENGTH_UNITS or c["unit"] in STRAIN_UNITS and c["unit"] != "-"]
    cross = [i for i in length if CROSSHEAD_NAMES.search(columns[i]["name"])]
    other = [i for i in length if i not in cross]
    if kind == "tension":
        measure = other or cross[:1]
    else:
        measure = cross[:1] or other
    return force, measure


def _scale(unit, table):
    u = unit.strip()
    return table.get(u.lower(), table.get(u, None))


def condition(path, kind, opt=None, gauge=None):
    """The conditioned curve of one test file: x (strain for tension, mm for bending), F [N] up to the peak, and what
    the rules did. opt: force (column name), measure (list of names), sign_force / sign_measure / zero ('auto', 'on',
    'off'), include."""
    opt = opt or {}
    cols, data, fmt = read(path)
    names = [c["name"] for c in cols]
    gf, gm = guess(cols, kind)
    iF = names.index(opt["force"]) if opt.get("force") in names else gf
    iM = [names.index(n) for n in opt.get("measure", []) if n in names] or gm
    if iF is None or not iM:
        raise ValueError("no force or no measure column recognised; choose them for this file")
    sF = _scale(cols[iF]["unit"], FORCE_UNITS) or 1.0
    F = data[:, iF] * sF
    units = [cols[i]["unit"] for i in iM]
    strain = all(u in STRAIN_UNITS and u != "" for u in units) and kind == "tension"
    sM = [(_scale(u, STRAIN_UNITS) if strain else _scale(u, LENGTH_UNITS)) or 1.0 for u in units]
    X = np.column_stack([data[:, i] * s for i, s in zip(iM, sM)])
    ok = np.isfinite(F) & np.all(np.isfinite(X), axis=1)
    F, X = F[ok], X[ok]
    x = X.mean(axis=1)
    notes = []
    ip = int(np.argmax(np.abs(F)))
    if (opt.get("sign_force", "auto") == "auto" and F[ip] < 0) or opt.get("sign_force") == "on":
        F = -F; notes.append("force sign turned")
    ip = int(np.argmax(F))
    if (opt.get("sign_measure", "auto") == "auto" and x[ip] < x[0]) or opt.get("sign_measure") == "on":
        x = -x; notes.append("measure sign turned")
    zero = opt.get("zero", "auto")
    if (zero == "auto" and abs(x[0]) > 1e-3 * abs(x[ip])) or zero == "on":
        x = x - x[0]; notes.append("measure re-zeroed")
    x, F = x[: ip + 1], F[: ip + 1]
    if kind == "tension" and not strain:
        x = x / float(gauge or 1.0)
    preload = float(F[0]) if F[0] > 0.02 * F[-1] else 0.0
    if preload:
        notes.append("preload %.0f N" % preload)
    return dict(x=x, F=F, F_max=float(F[-1]), x_peak=float(np.maximum.accumulate(x)[-1]), preload=preload, n_rows=int(len(data)),
                force=names[iF], measure=[names[i] for i in iM], columns=cols, format=fmt, notes=notes)


def files(folder):
    """The test files of one kind folder, sorted by name: (path, supported)."""
    folder = Path(folder)
    if not folder.exists():
        return []
    out = []
    for p in sorted(folder.iterdir(), key=lambda q: q.name.lower()):
        if p.name.startswith(".") or p.is_dir():
            continue
        ext = p.suffix.lower()
        if ext in TEXT | SHEET | BINARY:
            out.append((p, ext not in BINARY))
    return out


def mean_curve(curves, k0, n=400, blend=None, win=21):
    """The mean of the curves [(x, F, preload)] on one grid to the end of the shortest; a preload F_0 becomes the shift
    F_0/k0 of the measure; win-point moving average blended in over blend = (from, to). Returns grid, mean, raw mean."""
    xs, ys = [], []
    for x, F, pre in curves:
        x = np.maximum.accumulate(np.asarray(x, float))
        if pre:
            x = x + pre / k0
        xs.append(x); ys.append(np.asarray(F, float))
    grid = np.linspace(0.0, min(x.max() for x in xs), n)
    m = np.array([np.interp(grid, x, y) for x, y in zip(xs, ys)]).mean(0)
    if not blend:
        return grid, m, m
    k = np.ones(win) / win
    sm = np.convolve(np.pad(m, (win // 2, win // 2), mode="edge"), k, mode="valid")
    t = np.clip((grid - blend[0]) / (blend[1] - blend[0]), 0.0, 1.0)
    return grid, (1 - t) * m + t * sm, m


def secant(curves):
    """The elastic stiffness of a specimen without a formula (a module), from its tests: force over measure at a fifth of
    the peak, the median of the tests."""
    k = []
    for x, F, pre in curves:
        x, F = np.maximum.accumulate(np.asarray(x, float)), np.asarray(F, float)
        i = int(np.argmax(F >= 0.2 * F.max()))
        if x[i] > 0:
            k.append(float((F[i] - pre) / x[i]))
    return float(np.median(k)) if k else 1.0


def failure_points(curves, k0):
    """The measure at the peak force of each curve (a preload shifted as in the mean)."""
    return [float(np.maximum.accumulate(np.asarray(x, float))[-1] + (pre / k0 if pre else 0.0)) for x, F, pre in curves]


def decimate(x, y, n=600):
    """At most n points of a curve for the page, the peak kept."""
    x, y = np.asarray(x), np.asarray(y)
    if len(x) <= n:
        return x.tolist(), y.tolist()
    idx = np.unique(np.r_[np.linspace(0, len(x) - 1, n).astype(int), len(x) - 1])
    return x[idx].tolist(), y[idx].tolist()
