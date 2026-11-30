"""
Folding drawing — the technical drawings of the folding table of the module E, two A3 sheets of the upper-right
quarter at one standard scale (ISO 5455), and the CSV of their points, from the rows of folding_table.py.

    sheet 1  flat state on the table: the facet domains of the lower face (the plates), their corner points P with
             ordinate dimensions, the lengths of the inclined edges, the openings H with their diameter, a
             coordinate table
    sheet 2  centroids: C of every facet domain flat, C' folded and projected onto the table, M the midpoint of C
             and C', the folded plates projected, ordinate dimensions of M, a table of all three, and an isometric
             of both states overlapped with the path of every centroid while the module folds

Colours: blue the flat state, red the folded state projected onto the table, black the midpoints M and the
dimensions.  The module is symmetric about x = 0 and y = 0, so the upper-right quarter is drawn and a key plan places
it in the module.  Coordinates are in the frame of the module (origin at its centre, x along a, y along b) and lengths
in mm, rounded to 0.1 mm on the sheets.  Sheets print at 100 % on A3.

    drawing_pages(table, date)        the two pdf_sheet.Page objects
    drawing_bytes(table, date)        the PDF document
    write_drawing(table, path, date)  ... written to path
    points_csv(table)                 the points of the sheets (P, H, C, C', M) as CSV text, flat and folded
"""
import csv
import datetime
import io
import math

from .pdf_sheet import CAP, Page, pdf_bytes, write_pdf

A3 = (420.0, 297.0)
SCALES = (1, 2, 2.5, 4, 5, 10, 20, 50, 100)               # ISO 5455 reduction scales 1:n
FRAME = (20.0, 10.0, 410.0, 287.0)                        # ISO 5457: 20 mm filing margin on the left
TITLE = (230.0, 10.0, 410.0, 48.0)
VIEW = (24.0, 14.0, 252.0, 283.0)                         # main view with its dimensions
RIGHT = (258.0, 52.0, 406.0, 283.0)                       # notes, tables, key plan
BAND = 24.0                                               # room for the ordinate dimensions above and right
W_THICK, W_THIN, W_FINE = 0.5, 0.25, 0.18
BLACK, GREY, LIGHT = (0.0, 0.0, 0.0), (0.45, 0.45, 0.45), (0.86, 0.86, 0.86)
DIM = (0.55, 0.55, 0.55)                                  # extension lines of the ordinates, lighter than the plates
BLUE, RED = (0.0, 0.329, 0.624), (0.8, 0.027, 0.118)      # house blue #00549f flat, house red #cc071e folded
CHAIN, DASHED = (6.0, 1.2, 0.8, 1.2), (2.0, 1.2)
T_DIM, T_LABEL, T_TABLE, T_NOTE = 2.5, 2.8, 2.4, 2.5
SHEETS = ("Flat state on the table, facet domains, points and openings",
          "Centroids C flat, C' folded, midpoints M, plan and isometric")


def _f(v):
    v = round(float(v), 1)
    return "%.1f" % (v if v != 0 else 0.0)


# -------------------------------------------------------------------- data --
def _point(r):
    return (r["x_flat"], r["y_flat"], r["x_folded"], r["y_folded"], r["z_folded"])


def _simplify(loop, eps=1e-4):
    """The loop without the corners that lie on the line of their two neighbours (in the flat plan)."""
    changed = True
    while changed and len(loop) > 3:
        changed = False
        for i in range(len(loop)):
            a, p, b = loop[i - 1], loop[i], loop[(i + 1) % len(loop)]
            ux, uy = b[0] - a[0], b[1] - a[1]
            L = math.hypot(ux, uy)
            if L > 0 and abs(ux * (p[1] - a[1]) - uy * (p[0] - a[0])) / L < eps:
                loop = loop[:i] + loop[i + 1:]
                changed = True
                break
    return loop


def _outline(faces):
    """Boundary loops of a facet domain from the outer loops of its faces: the edges used by one face only, joined
    in the direction of the faces."""
    key = lambda p: (round(p[0], 4), round(p[1], 4))
    count, directed, pts = {}, [], {}
    for loop in faces:
        keys = [key(p) for p in loop]
        for p, k in zip(loop, keys):
            pts[k] = p
        for i in range(len(keys)):
            a, b = keys[i], keys[(i + 1) % len(keys)]
            if a != b:
                e = (min(a, b), max(a, b))
                count[e] = count.get(e, 0) + 1
                directed.append((a, b))
    succ = {}
    for a, b in directed:
        if count[(min(a, b), max(a, b))] == 1:
            succ.setdefault(a, []).append(b)
    loops = []
    while succ:
        start = next(iter(succ))
        loop, cur = [start], start
        while cur in succ:
            nxt = succ[cur].pop()
            if not succ[cur]:
                del succ[cur]
            if nxt == start:
                break
            loop.append(nxt)
            cur = nxt
        if len(loop) >= 3:
            loops.append(_simplify([pts[k] for k in loop]))
    return loops


def _newell(P):
    n = [0.0, 0.0, 0.0]
    for i in range(len(P)):
        (x0, y0, z0), (x1, y1, z1) = P[i], P[(i + 1) % len(P)]
        n[0] += (y0 - y1) * (z0 + z1)
        n[1] += (z0 - z1) * (x0 + x1)
        n[2] += (x0 - x1) * (y0 + y1)
    L = math.sqrt(sum(c * c for c in n)) or 1.0
    return [c / L for c in n]


def quarter(table):
    """The upper-right quarter of the folding table: facet domains (outline loops and openings, every point as
    (x_flat, y_flat, x_folded, y_folded, z_folded)), the numbered points P, the openings H, the centroids and the
    facets whose plate continues across x = 0 or y = 0."""
    faces, centroids, corners = {}, {}, {}
    for r in table["rows"]:
        if r["quarter"] != "ur":
            continue
        if r["kind"] == "surface":
            faces.setdefault((r["facet"], r["face"], r["loop"]), []).append(_point(r))
        elif r["kind"] == "centroid":
            centroids[r["facet"]] = r
        elif r["kind"] == "facet":
            corners.setdefault(r["facet"], []).append((r["x_folded"], r["y_folded"], r["z_folded"]))
    domains = {}
    for (k, f, l), loop in sorted(faces.items(), key=lambda e: (_roman(e[0][0]), e[0][1], e[0][2])):
        d = domains.setdefault(k, {"faces": [], "holes": []})
        (d["faces"] if l == 0 else d["holes"]).append(loop)
    for d in domains.values():
        d["outline"] = _outline(d["faces"])
    found = {}
    for k in sorted(domains, key=_roman):
        for loop in domains[k]["outline"]:
            for p in loop:
                found.setdefault(tuple(round(v, 2) for v in p), p)
    points = sorted(found.values(), key=lambda p: (round(p[1], 1), p[0]))
    holes = []
    for k in sorted(domains, key=_roman):
        for ring in domains[k]["holes"]:
            n = float(len(ring))
            holes.append(dict(facet=k, ring=ring, centre=tuple(sum(p[i] for p in ring) / n for i in range(5))))
    holes.sort(key=lambda h: (round(h["centre"][1], 1), h["centre"][0]))
    across = {"x": [], "y": []}
    for k, d in domains.items():
        n = _newell(corners[k]) if k in corners else [1.0, 1.0, 0.0]
        pts = [p for loop in d["outline"] for p in loop]
        if abs(n[0]) < 1e-9 and min(p[0] for p in pts) < 1e-6:
            across["x"].append(k)
        if abs(n[1]) < 1e-9 and min(p[1] for p in pts) < 1e-6:
            across["y"].append(k)
    return dict(domains=domains, points=points, holes=holes, centroids=centroids,
                across={a: sorted(v, key=_roman) for a, v in across.items()})


def _roman(k):
    return ("I", "II", "III", "IV", "V", "VI", "VII").index(k)


# ------------------------------------------------------------------- view --
class View:
    """Model (mm) to paper (mm): p = origin + model / scale."""

    def __init__(self, q):
        xs, ys = [0.0], [0.0]
        for d in q["domains"].values():
            for loop in d["outline"]:
                for p in loop:
                    xs += [p[0], p[2]]
                    ys += [p[1], p[3]]
        self.box = (min(xs), min(ys), max(xs), max(ys))
        x0, y0, x1, y1 = VIEW
        w, h = x1 - x0 - 14.0 - BAND, y1 - y0 - 14.0 - BAND
        need = max((self.box[2] - self.box[0]) / w, (self.box[3] - self.box[1]) / h)
        self.scale = next((s for s in SCALES if s >= need - 1e-9), SCALES[-1])
        mw, mh = (self.box[2] - self.box[0]) / self.scale, (self.box[3] - self.box[1]) / self.scale
        self.ox = x0 + 14.0 + 0.5 * (w - mw) - self.box[0] / self.scale
        self.oy = y0 + 14.0 + 0.5 * (h - mh) - self.box[1] / self.scale

    def __call__(self, x, y):
        return (self.ox + x / self.scale, self.oy + y / self.scale)


# ----------------------------------------------------------- annotations --
def _seg_hits_box(p, q, box):
    """Does the segment pq cross the axis-aligned box (x0, y0, x1, y1)?"""
    x0, y0, x1, y1 = box
    t0, t1 = 0.0, 1.0
    dx, dy = q[0] - p[0], q[1] - p[1]
    for pv, qv in ((-dx, p[0] - x0), (dx, x1 - p[0]), (-dy, p[1] - y0), (dy, y1 - p[1])):
        if abs(pv) < 1e-12:
            if qv < 0:
                return False
        else:
            t = qv / pv
            if pv < 0:
                t0 = max(t0, t)
            else:
                t1 = min(t1, t)
            if t0 > t1:
                return False
    return True


def _aabb(corners):
    xs, ys = [c[0] for c in corners], [c[1] for c in corners]
    return (min(xs), min(ys), max(xs), max(ys))


def _overlap(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


class Annotator:
    """Lines and texts drawn on a page, with the segments and text boxes already used, so that labels find a free
    place."""

    def __init__(self, page):
        self.page, self.segs, self.boxes = page, [], []

    def line(self, p, q, record=True, **kw):
        self.page.line(p, q, **kw)
        if record:
            self.segs.append((p, q))

    def polyline(self, pts, closed=False, record=True, **kw):
        self.page.polyline(pts, closed=closed, **kw)
        if record:
            n = len(pts)
            self.segs += [(pts[i], pts[(i + 1) % n]) for i in range(n if closed else n - 1)]

    def text(self, p, s, record=True, **kw):
        self.page.text(p, s, **kw)
        if record:
            self.boxes.append(_aabb(self.page.text_box(p, s, **{k: v for k, v in kw.items() if k != "color"})))

    def label(self, p, s, size=T_LABEL, r=1.3, bold=False, region=VIEW):
        """Place s next to p where it crosses the fewest lines and no text."""
        c = 0.7071
        cands = [((r, 0.0), "left", "middle"), ((c * r, c * r), "left", "base"), ((c * r, -c * r), "left", "top"),
                 ((-r, 0.0), "right", "middle"), ((-c * r, c * r), "right", "base"), ((-c * r, -c * r), "right", "top"),
                 ((0.0, r), "center", "base"), ((0.0, -r), "center", "top")]
        best = None
        for scale_r in (1.0, 2.2):
            for i, ((dx, dy), anchor, valign) in enumerate(cands):
                q = (p[0] + dx * scale_r, p[1] + dy * scale_r)
                box = _aabb(self.page.text_box(q, s, size, anchor, valign, bold=bold, pad=0.3))
                score = 20 * sum(_overlap(box, b) for b in self.boxes)
                score += 4 * sum(_seg_hits_box(a, b, box) for a, b in self.segs)
                score += 50 * (box[0] < region[0] or box[2] > region[2] or box[1] < region[1] or box[3] > region[3])
                score += 0.1 * i + 3 * (scale_r > 1.0)
                if best is None or score < best[0]:
                    best = (score, q, anchor, valign, box, scale_r, (dx, dy))
        _, q, anchor, valign, box, scale_r, (dx, dy) = best
        if scale_r > 1.0:                                     # a short leader to a label set further out
            self.page.line((p[0] + 0.25 * dx, p[1] + 0.25 * dy), (p[0] + 0.8 * dx * scale_r, p[1] + 0.8 * dy * scale_r),
                           w=W_FINE, color=GREY)
        self.page.text(q, s, size=size, anchor=anchor, valign=valign, bold=bold)
        self.boxes.append(box)


def _spread(desired, gap):
    """Positions as close as possible to the sorted desired ones, at least gap apart, in the same order."""
    blocks = []
    for i, d in enumerate(desired):
        blocks.append([i, i, d])
        while len(blocks) > 1 and blocks[-1][2] < blocks[-2][2] + (blocks[-2][1] - blocks[-2][0] + 1) * gap:
            (i0, _, _), (_, i1, _) = blocks[-2], blocks[-1]
            first = sum(desired[k] - (k - i0) * gap for k in range(i0, i1 + 1)) / (i1 - i0 + 1)
            blocks[-2:] = [[i0, i1, first]]
    return [first + (k - i0) * gap for i0, i1, first in blocks for k in range(i0, i1 + 1)]


def _ordinates(an, view, feats, axis, level):
    """Ordinate dimensions from the datum 0 (the symmetry axis). feats = [(value, model point of the feature)];
    axis "x": extension lines up to the band above the view at paper height level, text upright; axis "y": lines to
    the right up to paper x = level."""
    best = {}
    for v, (x, y) in feats:
        k = round(v, 1)
        far = y if axis == "x" else x
        if k not in best or far > best[k][1]:
            best[k] = ((x, y), far)
    values = sorted(best)
    paper = [view(*best[v][0]) for v in values]
    along = [p[0] if axis == "x" else p[1] for p in paper]
    slots = _spread(along, T_DIM * 1.25)
    for v, p, a, t in zip(values, paper, along, slots):
        if axis == "x":
            start, knee = (p[0], p[1] + 0.8), (a, level)
            pts = [start, knee, (t, level + 3.0), (t, level + 5.0)]
            an.polyline(pts, w=W_FINE, color=DIM)
            an.text((t, level + 5.6), _f(v), size=T_DIM, anchor="left", valign="middle", angle=90.0)
        else:
            start, knee = (p[0] + 0.8, p[1]), (level, a)
            pts = [start, knee, (level + 3.0, t), (level + 5.0, t)]
            an.polyline(pts, w=W_FINE, color=DIM)
            an.text((level + 5.6, t), _f(v), size=T_DIM, anchor="left", valign="middle")


def _arrow(page, tip, d, length=2.5, half=0.45):
    """Filled arrow head at tip pointing along the unit vector d."""
    nx, ny = -d[1], d[0]
    b = (tip[0] - length * d[0], tip[1] - length * d[1])
    page.polyline([tip, (b[0] + half * nx, b[1] + half * ny), (b[0] - half * nx, b[1] - half * ny)],
                  w=W_FINE, fill=BLACK, closed=True)


def _linear(an, p, q, axis, at, text):
    """Linear dimension of the distance along x (axis "x") or y between the paper points p and q, the dimension
    line at paper y = at (axis "x") or x = at, the value above the line (left of a vertical one)."""
    if axis == "x":
        a, b = (p[0], at), (q[0], at)
    else:
        a, b = (at, p[1]), (at, q[1])
    for s, e in ((p, a), (q, b)):
        L = math.hypot(e[0] - s[0], e[1] - s[1])
        if L > 1e-9:
            n = ((e[0] - s[0]) / L, (e[1] - s[1]) / L)
            an.line((s[0] + n[0] * 1.0, s[1] + n[1] * 1.0), (e[0] + n[0] * 1.5, e[1] + n[1] * 1.5), w=W_FINE)
    an.line(a, b, w=W_FINE)
    L = math.hypot(b[0] - a[0], b[1] - a[1])
    d = ((b[0] - a[0]) / L, (b[1] - a[1]) / L)
    _arrow(an.page, a, (-d[0], -d[1]))
    _arrow(an.page, b, d)
    ang = 0.0 if axis == "x" else 90.0
    up = (0.0, 0.8) if axis == "x" else (-0.8, 0.0)
    an.text((0.5 * (a[0] + b[0]) + up[0], 0.5 * (a[1] + b[1]) + up[1]), text, size=T_DIM, anchor="center",
            valign="base", angle=ang)


def _symmetry_axis(an, p, q):
    """Chain line of a symmetry axis with the symmetry mark (two short parallel lines) at both ends."""
    an.line(p, q, w=W_FINE, dash=CHAIN, record=False)
    L = math.hypot(q[0] - p[0], q[1] - p[1])
    d = ((q[0] - p[0]) / L, (q[1] - p[1]) / L)
    n = (-d[1], d[0])
    for e, s in ((p, 1.0), (q, -1.0)):
        for off in (0.9, 1.9):
            c = (e[0] + s * d[0] * off, e[1] + s * d[1] * off)
            an.line((c[0] - 1.6 * n[0], c[1] - 1.6 * n[1]), (c[0] + 1.6 * n[0], c[1] + 1.6 * n[1]), w=W_THIN,
                    record=False)


# ------------------------------------------------------------------ sheet --
def _table(page, x, y_top, header, rows, aligns, size=T_TABLE, row_h=4.0, y_min=RIGHT[1], x_max=RIGHT[2],
           colors=None):
    """A table with a bold header row, split into blocks side by side when it is longer than y_top - y_min.
    Returns (x of its right edge, y of its lowest edge)."""
    widths = [max([Page.text_width(h, size, True)] + [Page.text_width(r[i], size) for r in rows]) + 2.4
              for i, h in enumerate(header)]
    W = sum(widths)
    per_block = max(1, int((y_top - y_min) / row_h) - 1)
    blocks = [rows[i:i + per_block] for i in range(0, len(rows), per_block)] or [[]]
    bottom = y_top
    for bi, block in enumerate(blocks):
        x0 = x + bi * (W + 4.0)
        if x0 + W > x_max:
            raise ValueError("the table does not fit on the sheet")
        y = y_top
        for r, line in enumerate([header] + block):
            cx = x0
            for i, (text, w) in enumerate(zip(line, widths)):
                tx = {"l": cx + 1.2, "c": cx + 0.5 * w, "r": cx + w - 1.2}[aligns[i]]
                page.text((tx, y - 0.5 * row_h), text, size=size, anchor={"l": "left", "c": "center", "r": "right"}[
                    aligns[i]], valign="middle", bold=(r == 0), color=(colors[i] if colors else BLACK))
                cx += w
            y -= row_h
            page.line((x0, y), (x0 + W, y), w=W_THIN if r == 0 else W_FINE)
        page.polyline([(x0, y_top), (x0 + W, y_top), (x0 + W, y), (x0, y)], w=W_THIN, closed=True)
        cx = x0
        for w in widths[:-1]:
            cx += w
            page.line((cx, y_top), (cx, y), w=W_FINE)
        bottom = min(bottom, y)
    return x + len(blocks) * (W + 4.0) - 4.0, bottom


def _notes(page, x, y, lines, size=T_NOTE, width=RIGHT[2] - RIGHT[0]):
    """Notes as wrapped lines from the top y; returns the y under them."""
    page.text((x, y), "Notes", size=size + 0.5, valign="top", bold=True)
    y -= 1.9 * size
    for n, text in enumerate(lines, 1):
        words, line, first = text.split(), "", True
        for w in words + [None]:
            trial = (line + " " + w).strip() if w else line
            if w is not None and Page.text_width(trial, size) <= width - 6.0:
                line = trial
                continue
            page.text((x + 5.0, y), line, size=size, valign="top")
            if first:
                page.text((x, y), "%d" % n, size=size, valign="top")
                first = False
            y -= 1.45 * size
            line = w or ""
        y -= 0.4 * size
    return y


def _frame(page, sheet, n_sheets, table, scale, date):
    x0, y0, x1, y1 = FRAME
    page.polyline([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], w=0.7, closed=True)
    xc, yc = page.width / 2.0, page.height / 2.0                         # centring marks, ISO 5457
    page.line((xc, page.height), (xc, y1 - 5.0), w=0.7)
    page.line((xc, 0.0), (xc, y0 + 5.0), w=0.7)
    page.line((0.0, yc), (x0 + 5.0, yc), w=0.7)
    page.line((page.width, yc), (x1 - 5.0, yc), w=0.7)
    tx0, ty0, tx1, ty1 = TITLE
    page.polyline([(tx0, ty0), (tx1, ty0), (tx1, ty1), (tx0, ty1)], w=0.7, closed=True, fill=(1.0, 1.0, 1.0))
    page.line((tx0, ty0 + 9.0), (tx1, ty0 + 9.0), w=W_THIN)
    page.line((tx0, ty0 + 17.0), (tx1, ty0 + 17.0), w=W_THIN)
    d = table["design"]
    page.text((tx0 + 2.0, ty1 - 2.0), "Folding table of the symmetric waterbomb module E", size=4.6, valign="top",
              bold=True)
    page.text((tx0 + 2.0, ty1 - 9.5), SHEETS[sheet - 1], size=3.5, valign="top")
    page.text((tx0 + 2.0, ty0 + 14.6), "a %s   b %s   c %s   \\gamma %.4f rad   e_x %s   e_y %s   h %s" % (
        _f(d["a"]), _f(d["b"]), _f(d["c"]), d["gamma"], _f(d["e_x"]), _f(d["e_y"]), _f(d["h"])), size=2.4,
        valign="middle")
    bolts = [(e[3] if len(e) > 3 and e[3] is not None else d["e_b"], e[4] if len(e) > 4 and e[4] is not None else d["d1"],
              e[5] if len(e) > 5 and e[5] is not None else d["d2"]) for e in d.get("bolt_config") or []]
    g = lambda v: ("%.3f" % v).rstrip("0").rstrip(".")
    text = "bolts %s\u00d8%s, e_b / d_1 / d_2 " % (d["bolt"] + ", " if d.get("bolt") else "", _f(d["d_b"])) + ", ".join("%s / %s / %s" % tuple(g(v) for v in b)
                                                                      for b in bolts) if bolts else \
        "bolts d_b %s   e_b %s   d_1 %s   d_2 %s" % (_f(d["d_b"]), _f(d["e_b"]), _f(d["d1"]), _f(d["d2"]))
    page.text((tx0 + 2.0, ty0 + 11.2), text, size=2.4, valign="middle")
    cells = [("stage", table["stage"]), ("scale", "1:%g" % scale), ("unit", "mm"), ("date", date),
             ("sheet", "%d / %d" % (sheet, n_sheets)), ("drawn", "C. Gomes")]
    w = (tx1 - tx0) / len(cells)
    for i, (head, value) in enumerate(cells):
        cx = tx0 + i * w
        if i:
            page.line((cx, ty0), (cx, ty0 + 9.0), w=W_THIN)
        page.text((cx + 1.5, ty0 + 7.6), head, size=1.9, valign="top", color=GREY)
        page.text((cx + 1.5, ty0 + 1.6), value, size=3.0, valign="base", bold=(head in ("scale", "sheet")))


def _key_plan(page, q, state, x0, y0, w, h):
    """The whole module in the plan of the state, the upper-right quarter filled, in the box (x0, y0, w, h)."""
    loops = [loop for d in q["domains"].values() for loop in d["outline"]]
    i, j = (0, 1) if state == "flat" else (2, 3)
    X = max(max(abs(p[i]) for p in loop) for loop in loops)
    Y = max(max(abs(p[j]) for p in loop) for loop in loops)
    s = max(2.0 * X / (w - 6.0), 2.0 * Y / (h - 9.0))
    cx, cy = x0 + 0.5 * w, y0 + 3.0 + 0.5 * (h - 9.0)
    for sx in (1.0, -1.0):
        for sy in (1.0, -1.0):
            for loop in loops:
                P = [(cx + sx * p[i] / s, cy + sy * p[j] / s) for p in loop]
                page.polyline(P, w=W_FINE, closed=True, fill=LIGHT if sx > 0 and sy > 0 else None)
    page.line((cx, cy - Y / s - 2.0), (cx, cy + Y / s + 2.0), w=W_FINE, dash=CHAIN)
    page.line((cx - X / s - 2.0, cy), (cx + X / s + 2.0, cy), w=W_FINE, dash=CHAIN)
    page.text((cx + X / s + 1.0, cy + 0.6), "x", size=2.2)
    page.text((cx + 0.8, cy + Y / s + 1.0), "y", size=2.2)
    page.text((x0 + 0.5 * w, y0 + 0.5), "Key plan, quadrant ur filled", size=2.3, anchor="center", valign="base")


def _plates(an, view, q, state, w=W_THICK, color=BLACK, dash=None, record=True):
    """The outlines of the facet domains; an edge on a symmetry axis is left to the axis when the plate continues
    across it."""
    i, j = (0, 1) if state == "flat" else (2, 3)
    for k, d in q["domains"].items():
        for loop in d["outline"]:
            for a, b in zip(loop, loop[1:] + loop[:1]):
                on_x = abs(a[0]) < 1e-6 and abs(b[0]) < 1e-6
                on_y = abs(a[1]) < 1e-6 and abs(b[1]) < 1e-6
                if (on_x and k in q["across"]["x"]) or (on_y and k in q["across"]["y"]):
                    continue
                an.line(view(a[i], a[j]), view(b[i], b[j]), w=w, color=color, dash=dash, record=record)


def _axes(an, view, state, q):
    x0, y0, x1, y1 = view.box
    _symmetry_axis(an, view(0.0, y0 - 6.0 * view.scale), view(0.0, y1 + 4.0 * view.scale))
    _symmetry_axis(an, view(x0 - 6.0 * view.scale, 0.0), view(x1 + 4.0 * view.scale, 0.0))


def _holes(an, view, q, state, color=BLACK):
    i, j = (0, 1) if state == "flat" else (2, 3)
    for n, hole in enumerate(q["holes"], 1):
        an.polyline([view(p[i], p[j]) for p in hole["ring"]], closed=True, w=W_THIN, color=color)
        c = view(hole["centre"][i], hole["centre"][j])
        for dx, dy in ((1, 0), (0, 1)):
            an.line((c[0] - 2.2 * dx, c[1] - 2.2 * dy), (c[0] + 2.2 * dx, c[1] + 2.2 * dy), w=W_FINE, dash=(1.6, 0.5, 0.3, 0.5),
                    record=False)


def _overall(an, view, q, state):
    """Overall dimensions of the quarter from the symmetry axes: its width below, its height left."""
    i, j = (0, 1) if state == "flat" else (2, 3)
    pts = [p for d in q["domains"].values() for loop in d["outline"] for p in loop]
    px = max(pts, key=lambda p: p[i])
    py = max(pts, key=lambda p: p[j])
    left, bottom = view(view.box[0], view.box[1])
    _linear(an, view(0.0, view.box[1]), view(px[i], px[j]), "x", bottom - 8.0, _f(px[i]))
    _linear(an, view(view.box[0], 0.0), view(py[i], py[j]), "y", left - 8.0, _f(py[j]))


def _point_names(q):
    return {tuple(round(v, 2) for v in p): "P%d" % n for n, p in enumerate(q["points"], 1)}


def _labels_at(an, items, size=T_LABEL):
    """Labels of points, several names at one place joined."""
    at = {}
    for p, name in items:
        at.setdefault((round(p[0], 2), round(p[1], 2)), []).append(name)
    for (x, y), names in at.items():
        an.label((x, y), ", ".join(names), size=size)


def _diameter(an, view, q, d_b, bolt=""):
    """Name and diameter of every opening, "H1 \u00d8 d_b" at a leader from the rim pointing away from the centre of
    the quarter."""
    cx, cy = 0.5 * (view.box[0] + view.box[2]), 0.5 * (view.box[1] + view.box[3])
    for n, hole in enumerate(q["holes"], 1):
        x, y = hole["centre"][0], hole["centre"][1]
        u = (x - cx, y - cy)
        L = math.hypot(*u) or 1.0
        u = (u[0] / L, u[1] / L)
        c = view(x, y)
        r = 0.5 * d_b / view.scale
        a = (c[0] + r * u[0], c[1] + r * u[1])
        b = (c[0] + (r + 4.0) * u[0], c[1] + (r + 4.0) * u[1])
        _arrow(an.page, a, (-u[0], -u[1]), length=1.6, half=0.35)
        right = u[0] >= 0
        e = (b[0] + (3.0 if right else -3.0), b[1])
        an.polyline([a, b, e], w=W_FINE)
        an.text((e[0] + (0.6 if right else -0.6), e[1]), "H%d  %s\u00d8%s" % (n, bolt + ", " if bolt else "",
                                                                             _f(d_b)), size=T_DIM,
                anchor="left" if right else "right", valign="middle")


def _bolt_rows(q, d):
    """Rows of the bolt table: per bolt of the quarter its plate, reference corner, e_b, d_1, d_2, size, diameter and
    the openings it makes (its own and the neighbour's), matched to the openings H by their folded positions."""
    bolts = d.get("bolts") or []
    if not bolts or not q["holes"]:
        return []
    centres = [h["centre"][2:5] for h in q["holes"]]

    def nearest(points):
        return min(range(len(centres)), key=lambda n: min(math.dist(centres[n], p) for p in points))
    own = [nearest(b["outer"]) for b in bolts]
    other = [nearest(b["inner"]) for b in bolts]
    g = lambda v: "%.3f" % v
    rows = [["plate"] + [q["holes"][n]["facet"] for n in own],
            ["corner node, facet"] + ["%d, %d" % (b["node"], b["facet"]) for b in bolts],
            ["e_b"] + [g(b["e_b"]) for b in bolts], ["d_1"] + [g(b["d1"]) for b in bolts],
            ["d_2"] + [g(b["d2"]) for b in bolts],
            ["size"] + [d.get("bolt") or "-" for _ in bolts], ["Ø d_b"] + [_f(d["d_b"]) for _ in bolts],
            ["openings"] + ["H%d, H%d" % (n + 1, m + 1) for n, m in zip(own, other)]]
    return rows


def _sheet_flat(q, view, table, date):
    page = Page(*A3)
    an = Annotator(page)
    d = table["design"]
    _axes(an, view, "flat", q)
    _plates(an, view, q, "flat", color=BLUE)
    _holes(an, view, q, "flat", color=BLUE)
    _diameter(an, view, q, d["d_b"], d.get("bolt", ""))
    top = view(0.0, view.box[3])[1] + 4.0
    right = view(view.box[2], 0.0)[0] + 4.0
    centres = [(h["centre"][0], h["centre"][1]) for h in q["holes"]]       # the openings at their centres
    feats_x = [(p[0], (p[0], p[1])) for p in q["points"]] + [(x, (x, y)) for x, y in centres] + [(0.0, (0.0, view.box[3]))]
    feats_y = [(p[1], (p[0], p[1])) for p in q["points"]] + [(y, (x, y)) for x, y in centres] + [(0.0, (view.box[2], 0.0))]
    _ordinates(an, view, feats_x, "x", top)
    _ordinates(an, view, feats_y, "y", right)
    _overall(an, view, q, "flat")
    for k in q["domains"]:                                        # facet names in the plates
        c = q["centroids"][k]
        an.text(view(c["x_flat"], c["y_flat"]), k, size=4.2, anchor="center", valign="middle", bold=True, color=BLUE)
    seen = set()                                                  # lengths of the inclined edges
    for k, dom in q["domains"].items():
        c = q["centroids"][k]
        cc = view(c["x_flat"], c["y_flat"])
        for loop in dom["outline"]:
            for a, b in zip(loop, loop[1:] + loop[:1]):
                if abs(a[0] - b[0]) < 1e-3 or abs(a[1] - b[1]) < 1e-3:
                    continue
                e = tuple(sorted(((round(a[0], 2), round(a[1], 2)), (round(b[0], 2), round(b[1], 2)))))
                if e in seen:
                    continue
                seen.add(e)
                pa, pb = view(a[0], a[1]), view(b[0], b[1])
                text = _f(math.hypot(b[0] - a[0], b[1] - a[1]))
                L = math.hypot(pb[0] - pa[0], pb[1] - pa[1])
                if L < Page.text_width(text, 2.2) + 2.0:
                    continue
                ang = math.degrees(math.atan2(pb[1] - pa[1], pb[0] - pa[0]))
                ang = ang - 180.0 if ang > 90.0 else ang + 180.0 if ang <= -90.0 else ang
                n = (-(pb[1] - pa[1]) / L, (pb[0] - pa[0]) / L)
                mid = (0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1]))
                if n[0] * (cc[0] - mid[0]) + n[1] * (cc[1] - mid[1]) < 0:
                    n = (-n[0], -n[1])
                up = (-math.sin(math.radians(ang)), math.cos(math.radians(ang)))
                an.text((mid[0] + 0.7 * n[0], mid[1] + 0.7 * n[1]), text, size=2.2, anchor="center",
                        valign="bottom" if up[0] * n[0] + up[1] * n[1] > 0 else "top", angle=ang)
    names = _point_names(q)
    for p in q["points"]:
        page.circle(view(p[0], p[1]), 0.45, w=W_FINE, fill=BLUE, color=BLUE)
    _labels_at(an, [(view(p[0], p[1]), names[tuple(round(v, 2) for v in p)]) for p in q["points"]])

    # right column: notes, table, key plan
    notes = ["Quadrant ur (upper right, x > 0, y > 0) of the module E, the reference of every value of these sheets. "
             "The module is symmetric about x = 0 and y = 0.",
             "Flat state on the table plane z = 0, drawn blue. Origin at the module centre, x along a, y along b.",
             "The facet domains I to VII of the lower face are the plates of the folding table. Plate I stays "
             "in place. Plates %s continue across x = 0, plates %s across y = 0."
             % (", ".join(q["across"]["x"]) or "none", ", ".join(q["across"]["y"]) or "none"),
             ("Inclined edges carry their length. Openings H1 to H%d of the %s bolts, \u00d8%s, located at their "
              "centres by the ordinate dimensions."
              % (len(q["holes"]), d["bolt"], _f(d["d_b"]))) if d.get("bolt") else
             ("Inclined edges carry their length. Openings H1 to H%d of the bolts, diameter \u00d8%s, located at "
              "their centres by the ordinate dimensions." % (len(q["holes"]), _f(d["d_b"]))),
             "The points of both sheets, flat and folded, are in the CSV of the same name."]
    y = _notes(page, RIGHT[0], RIGHT[3], notes)
    rows = [[names[tuple(round(v, 2) for v in p)], _f(p[0]), _f(p[1]), ""] for p in q["points"]]
    rows = [r + [""] for r in rows]
    rows += [["H%d" % n, _f(h["centre"][0]), _f(h["centre"][1]), d.get("bolt") or "", "\u00d8" + _f(d["d_b"])]
             for n, h in enumerate(q["holes"], 1)]
    xr, _ = _table(page, RIGHT[0], y - 3.0, ["point", "x", "y", "bolt", "\u00d8"], rows, "lrrcr", y_min=RIGHT[1] + 62.0,
                   colors=[BLACK, BLUE, BLUE, BLACK, BLACK])
    _, yb = _table(page, xr + 5.0, y - 3.0, ["module", "mm"], [
        ["a", _f(d["a"])], ["b", _f(d["b"])], ["c", _f(d["c"])], ["\\gamma", "%.4f rad" % d["gamma"]],
        ["e_x", _f(d["e_x"])], ["e_y", _f(d["e_y"])], ["h", _f(d["h"])]], "lr")
    bolts = _bolt_rows(q, d)
    if bolts:
        _table(page, xr + 5.0, yb - 4.0, ["bolt"] + [str(n) for n in range(1, len(bolts[0]))], bolts,
               "l" + "r" * (len(bolts[0]) - 1))
    _key_plan(page, q, "flat", RIGHT[0], RIGHT[1], 70.0, 58.0)
    _frame(page, 1, len(SHEETS), table, view.scale, date)
    return page


def _triangle(page, p, t, color, fill=(1.0, 1.0, 1.0)):
    page.polyline([(p[0], p[1] + t), (p[0] - 0.95 * t, p[1] - 0.55 * t), (p[0] + 0.95 * t, p[1] - 0.55 * t)],
                  w=W_THIN, closed=True, fill=fill, color=color)


def _sheet_centroids(q, view, table, date):
    page = Page(*A3)
    an = Annotator(page)
    _axes(an, view, "flat", q)
    _plates(an, view, q, "folded", w=W_FINE, color=RED, dash=DASHED, record=False)
    _plates(an, view, q, "flat", w=W_THIN, color=BLUE)
    for k in q["domains"]:
        c = q["centroids"][k]
        C, Cp, M = view(c["x_flat"], c["y_flat"]), view(c["x_folded"], c["y_folded"]), view(c["x_mid"], c["y_mid"])
        an.line(C, Cp, w=W_FINE, color=GREY)
        page.circle(C, 0.9, w=W_THIN, fill=(1.0, 1.0, 1.0), color=BLUE)
        _triangle(page, Cp, 1.1, RED)
        page.circle(M, 0.7, w=W_FINE, fill=BLACK)
        an.boxes += [(C[0] - 1, C[1] - 1, C[0] + 1, C[1] + 1), (Cp[0] - 1.2, Cp[1] - 1, Cp[0] + 1.2, Cp[1] + 1.2)]
    top = view(0.0, view.box[3])[1] + 4.0
    right = view(view.box[2], 0.0)[0] + 4.0
    mids = [(c["x_mid"], c["y_mid"]) for c in q["centroids"].values()]
    _ordinates(an, view, [(x, (x, y)) for x, y in mids] + [(0.0, (0.0, view.box[3]))], "x", top)
    _ordinates(an, view, [(y, (x, y)) for x, y in mids] + [(0.0, (view.box[2], 0.0))], "y", right)
    for k in sorted(q["domains"], key=_roman):
        c = q["centroids"][k]
        an.label(view(c["x_mid"], c["y_mid"]), "M_{%s}" % k, size=T_LABEL)
    notes = ["Quadrant ur of the module E on the table plane z = 0, as on sheet 1. The other quadrants are mirror "
             "images in x = 0 and y = 0.",
             "Blue, the flat state: the plates and C, the area centroid of each facet domain. Red, the folded "
             "state at \\gamma = %.4f rad (%.1f°): the plates and C', the centroid of each folded facet domain, "
             "in the plan projected onto the table." % (table["gamma"], math.degrees(table["gamma"])),
             "Black, M, the midpoint of C and the projection of C', located by the ordinate dimensions.",
             "The isometric shows both states overlapped and the path of each centroid while the module folds. "
             "z_{C'} is the height of C' above the table, d the distance from C to C' in plan, s the length of the path."]
    y = _notes(page, RIGHT[0], RIGHT[3], notes)
    y -= 2.0                                                      # legend
    for n, (text, color) in enumerate((("C, centroid flat", BLUE), ("C', centroid folded", RED),
                                       ("C' projected onto the table", RED), ("M, midpoint of C and C' projected", BLACK),
                                       ("path of the centroid while folding", BLACK))):
        pt = (RIGHT[0] + 3.0, y - 4.0 * n)
        if n == 0:
            page.circle(pt, 0.9, w=W_THIN, color=BLUE)
        elif n == 1:
            _triangle(page, pt, 1.1, RED, fill=RED)
        elif n == 2:
            _triangle(page, pt, 1.1, RED)
        elif n == 3:
            page.circle(pt, 0.7, w=W_FINE, fill=BLACK)
        else:
            page.line((pt[0] - 2.0, pt[1]), (pt[0] + 2.0, pt[1]), w=W_THIN)
        page.text((pt[0] + 3.0, pt[1]), text, size=T_NOTE, valign="middle", color=color)
    y -= 20.0
    rows = []
    for k in sorted(q["centroids"], key=_roman):
        c = q["centroids"][k]
        P = c.get("path") or []
        rows.append([k, _f(c["x_flat"]), _f(c["y_flat"]), _f(c["x_folded"]), _f(c["y_folded"]), _f(c["z_folded"]),
                     _f(c["x_mid"]), _f(c["y_mid"]),
                     _f(math.hypot(c["x_folded"] - c["x_flat"], c["y_folded"] - c["y_flat"])),
                     _f(sum(math.dist(P[n], P[n + 1]) for n in range(len(P) - 1)))])
    _, bottom = _table(page, RIGHT[0], y, ["facet", "x_C", "y_C", "x_{C'}", "y_{C'}", "z_{C'}", "x_M", "y_M", "d", "s"],
                       rows, "lrrrrrrrrr", y_min=RIGHT[1], colors=[BLACK, BLUE, BLUE, RED, RED, RED, BLACK, BLACK,
                                                                     BLACK, BLACK])
    scale = _iso_overlay(an, q, (RIGHT[0] + 2.0, RIGHT[1] + 6.0, RIGHT[2] - 2.0, bottom - 8.0))
    page.text((RIGHT[0], bottom - 4.0), "Isometric 1:%g, flat and folded overlapped" % scale, size=2.6, bold=True)
    _frame(page, 2, len(SHEETS), table, view.scale, date)
    return page


# -------------------------------------------------------------- isometric --
C30, S30 = math.cos(math.radians(30.0)), 0.5


def _iso(p):
    """Isometric projection, viewed from (1, 1, 1): x to the lower right, y to the lower left, z up."""
    return ((p[0] - p[1]) * C30, p[2] - (p[0] + p[1]) * S30)


def _shade(color, P):
    """The colour lightened by the angle between the polygon and the view, so that the folds show."""
    n = _newell(P)
    k = abs(n[0] + n[1] + n[2]) / math.sqrt(3.0)
    return tuple(c + (1.0 - c) * (0.45 + 0.35 * k) for c in color)


def _iso_box(q, state):
    sel = (lambda p: (p[0], p[1], 0.0)) if state == "flat" else (lambda p: (p[2], p[3], p[4]))
    P = [_iso(sel(p)) for d in q["domains"].values() for loop in d["outline"] for p in loop]
    return (min(u for u, _ in P), min(v for _, v in P), max(u for u, _ in P), max(v for _, v in P))


def _iso_overlay(an, q, region):
    """The isometric of the quarter with the plates flat (blue) and folded (red) overlapped, transparent and drawn back
    to front, the centroids C, C', the projection of C' and M, and the path of each centroid while folding, fitted
    into region (x0, y0, x1, y1) at a standard scale, which it returns."""
    page = an.page
    flat, folded = _iso_box(q, "flat"), _iso_box(q, "folded")
    paths = [_iso(v) for c in q["centroids"].values() for v in c.get("path", [])]
    box = (min([flat[0], folded[0]] + [u for u, _ in paths]), min([flat[1], folded[1]] + [v for _, v in paths]),
           max([flat[2], folded[2]] + [u for u, _ in paths]), max([flat[3], folded[3]] + [v for _, v in paths]))
    x0, y0, x1, y1 = region
    w, h = x1 - x0, y1 - y0
    scale = next((sc for sc in SCALES if sc >= max((box[2] - box[0]) / w, (box[3] - box[1]) / h) - 1e-9), SCALES[-1])
    at = (x0 + 0.5 * (w - (box[2] - box[0]) / scale) - box[0] / scale,
          y0 + 0.5 * (h - (box[3] - box[1]) / scale) - box[1] / scale)
    paper = lambda v: (at[0] + _iso(v)[0] / scale, at[1] + _iso(v)[1] / scale)
    polys = []
    for state, color in (("flat", BLUE), ("folded", RED)):
        for d in q["domains"].values():
            for loop in d["outline"]:
                P = [(v[0], v[1], 0.0) if state == "flat" else (v[2], v[3], v[4]) for v in loop]
                polys.append((sum(v[0] + v[1] + v[2] for v in P) / len(P), P, color))
    for _, P, color in sorted(polys, key=lambda e: e[0]):
        an.polyline([paper(v) for v in P], closed=True, w=W_FINE, color=color, fill=_shade(color, P), alpha=0.45)
    for v, name in (((60.0, 0.0, 0.0), "x"), ((0.0, 60.0, 0.0), "y"), ((0.0, 0.0, 60.0), "z")):
        e = paper(v)
        page.line(at, e, w=W_FINE, color=GREY)
        page.text((e[0] + 0.6, e[1] + 0.3), name, size=2.0, color=GREY)
    r = 0.6 if scale > 2.5 else 0.9
    for k in sorted(q["centroids"], key=_roman):
        c = q["centroids"][k]
        C, Cf = (c["x_flat"], c["y_flat"], 0.0), (c["x_folded"], c["y_folded"], c["z_folded"])
        Cp, M = (c["x_folded"], c["y_folded"], 0.0), (c["x_mid"], c["y_mid"], 0.0)
        if c.get("path"):
            an.polyline([paper(v) for v in c["path"]], w=W_THIN, color=BLACK)
        an.line(paper(Cf), paper(Cp), w=W_FINE, color=RED, dash=DASHED)
        an.line(paper(C), paper(Cp), w=W_FINE, color=GREY, dash=DASHED)
        page.circle(paper(C), r, w=W_FINE, fill=(1.0, 1.0, 1.0), color=BLUE)
        _triangle(page, paper(Cf), 1.2 * r, RED, fill=RED)
        _triangle(page, paper(Cp), 1.2 * r, RED)
        page.circle(paper(M), 0.8 * r, w=W_FINE, fill=BLACK)
    for k in sorted(q["centroids"], key=_roman):
        c = q["centroids"][k]
        an.label(paper((c["x_folded"], c["y_folded"], c["z_folded"])), k, size=2.4, bold=True, region=RIGHT)
    return scale


# ----------------------------------------------------------------- output --
def drawing_pages(table, date=None):
    """The two sheets of the folding table as pdf_sheet pages."""
    date = date or datetime.date.today().isoformat()
    q = quarter(table)
    view = View(q)
    return [_sheet_flat(q, view, table, date), _sheet_centroids(q, view, table, date)]


def drawing_bytes(table, date=None):
    """The drawings as one PDF document."""
    return pdf_bytes(drawing_pages(table, date), "Folding table of the symmetric waterbomb module E")


def write_drawing(table, path, date=None):
    """Write the drawings to path (folders made), return the path."""
    return write_pdf(drawing_pages(table, date), path, "Folding table of the symmetric waterbomb module E")


CSV_COLUMNS = ("name", "kind", "facet", "x_flat", "y_flat", "z_flat", "x_folded", "y_folded", "z_folded",
               "x_mid", "y_mid", "bolt", "diameter")


def points_csv(table):
    """The points of the sheets as CSV text, the names of the drawings: P plate corners and H openings (centre on
    the lower face, the bolt and the opening diameter d_b) flat and folded, and per facet the centroid C flat, C' folded (the folded columns)
    and M (the mid columns). Upper-right quarter, module frame, mm."""
    q = quarter(table)
    d = table["design"]
    names = _point_names(q)
    facets = {}
    for k, dom in q["domains"].items():
        for loop in dom["outline"]:
            for p in loop:
                facets.setdefault(tuple(round(v, 2) for v in p), set()).add(k)
    fmt = lambda v: "%.3f" % (round(v, 3) + 0.0) if v != "" else ""
    out = io.StringIO()
    out.write("# Folding table of the symmetric waterbomb module E, stage %s, upper-right quarter, mm\n" % table["stage"])
    out.write("# design a %s b %s c %s gamma %.6f rad e_x %s e_y %s h %s, bolts %s, diameter %s mm\n" % (
        _f(d["a"]), _f(d["b"]), _f(d["c"]), d["gamma"], _f(d["e_x"]), _f(d["e_y"]), _f(d["h"]), d.get("bolt") or "-",
        _f(d["d_b"])))
    out.write("# flat on the table plane z = 0, folded at gamma = %.6f rad, origin at the module centre; the other "
              "quarters mirror in x = 0 and y = 0\n" % table["gamma"])
    w = csv.writer(out, lineterminator="\n")
    w.writerow(CSV_COLUMNS)
    for p in q["points"]:
        key = tuple(round(v, 2) for v in p)
        w.writerow([names[key], "corner", " ".join(sorted(facets.get(key, ()), key=_roman)), fmt(p[0]), fmt(p[1]),
                    fmt(0.0), fmt(p[2]), fmt(p[3]), fmt(p[4]), "", "", "", ""])
    for n, h in enumerate(q["holes"], 1):
        c = h["centre"]
        w.writerow(["H%d" % n, "opening", h["facet"], fmt(c[0]), fmt(c[1]), fmt(0.0), fmt(c[2]), fmt(c[3]), fmt(c[4]),
                    "", "", d.get("bolt", ""), fmt(d["d_b"])])
    for k in sorted(q["centroids"], key=_roman):
        c = q["centroids"][k]
        w.writerow(["C_%s" % k, "centroid", k, fmt(c["x_flat"]), fmt(c["y_flat"]), fmt(0.0), fmt(c["x_folded"]),
                    fmt(c["y_folded"]), fmt(c["z_folded"]), fmt(c["x_mid"]), fmt(c["y_mid"]), "", ""])
    return out.getvalue()


def write_csv(table, path):
    """Write points_csv to path (folders made), return the path."""
    import os
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="") as fh:
        fh.write(points_csv(table))
    return path
