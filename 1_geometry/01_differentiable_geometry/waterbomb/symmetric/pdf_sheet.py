"""
PDF sheet — a minimal vector PDF writer for technical drawings.  It needs the standard library only, so Rhino's
Python writes the same drawings as the notebooks.

Coordinates, line widths and text sizes are in millimetres on the paper, the origin at the lower-left corner of the
sheet.  The text uses the PDF base fonts Helvetica and Helvetica-Bold (WinAnsi encoding) and Symbol for gamma, so no
font is embedded.  A short markup sets subscripts and Greek letters: "e_x", "M_{IV}", "\\gamma".

    Page(width, height)          line, polyline, circle, text, text_width, text_box
    pdf_bytes(pages, title)      the pages as one PDF document
    write_pdf(pages, path)       ... written to path
"""
import math
import os
import zlib

MM = 72.0 / 25.4                       # PDF points per millimetre
CAP = 0.718                            # cap height of Helvetica per unit of font size

# advance widths of the characters 32 to 126 (WinAnsi), per 1000 units of font size, from the Adobe AFM files
_W = {
    "F1": [278, 278, 355, 556, 556, 889, 667, 191, 333, 333, 389, 584, 278, 333, 278, 278, 556, 556, 556, 556, 556,
           556, 556, 556, 556, 556, 278, 278, 584, 584, 584, 556, 1015, 667, 667, 722, 722, 667, 611, 778, 722, 278,
           500, 667, 556, 833, 722, 778, 667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611, 278, 278, 278, 469,
           556, 333, 556, 556, 500, 556, 556, 278, 556, 556, 222, 222, 500, 222, 833, 556, 556, 556, 556, 333, 500,
           278, 556, 500, 722, 500, 500, 500, 334, 260, 334, 584],
    "F2": [278, 333, 474, 556, 556, 889, 722, 238, 333, 333, 389, 584, 278, 333, 278, 278, 556, 556, 556, 556, 556,
           556, 556, 556, 556, 556, 333, 333, 584, 584, 584, 611, 975, 722, 722, 722, 722, 667, 611, 778, 722, 278,
           556, 722, 611, 833, 722, 778, 667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611, 333, 278, 333, 584,
           556, 333, 556, 611, 556, 611, 556, 333, 611, 611, 278, 278, 556, 278, 889, 611, 611, 611, 611, 389, 556,
           333, 611, 556, 778, 556, 556, 500, 389, 280, 389, 584],
}
_EXTRA = {"°": (176, 400), "±": (177, 584), "×": (215, 584), "Ø": (216, 778), "–": (150, 556)}
_GREEK = {"gamma": ("g", 411)}                                   # Symbol font: character and width
FONTS = (("F1", "Helvetica"), ("F2", "Helvetica-Bold"), ("F3", "Symbol"))


def _runs(s, bold=False):
    """[(text, font, scale, rise)] of a markup string: "_x" or "_{..}" a subscript, "\\gamma" a Greek letter."""
    base = "F2" if bold else "F1"
    runs, i, buf = [], 0, ""

    def flush():
        if buf:
            runs.append((buf, base, 1.0, 0.0))
        return ""
    while i < len(s):
        ch = s[i]
        if ch == "\\":
            name = ""
            i += 1
            while i < len(s) and s[i].isalpha():
                name += s[i]
                i += 1
            buf = flush()
            runs.append((_GREEK[name][0], "F3", 1.0, 0.0))
            continue
        if ch == "_" and i + 1 < len(s):
            buf = flush()
            if s[i + 1] == "{":
                j = s.index("}", i)
                sub, i = s[i + 2:j], j + 1
            else:
                sub, i = s[i + 1], i + 2
            for text, font, _, _ in _runs(sub, bold):
                runs.append((text, font, 0.7, -0.22))
            continue
        buf += ch
        i += 1
    flush()
    return runs


def _width(text, font):
    if font == "F3":
        return sum(w for c, w in _GREEK.values() if c in text) / 1000.0
    return sum((_W[font][ord(c) - 32] if 32 <= ord(c) <= 126 else _EXTRA.get(c, (0, 556))[1]) for c in text) / 1000.0


def _escape(text, font):
    out = []
    for c in text:
        code = ord(c) if 32 <= ord(c) <= 126 or font == "F3" else _EXTRA.get(c, (63, 0))[0]
        out.append("\\" + c if c in "()\\" else (c if code < 127 else "\\%03o" % code))
    return "".join(out)


class Page:
    """One sheet: drawing operations in millimetres."""

    def __init__(self, width=420.0, height=297.0):
        self.width, self.height = float(width), float(height)
        self.ops = []
        self.alphas = set()                                     # fill transparencies used, A<percent>

    # ---------------------------------------------------------------- paths --
    def _style(self, w, color, dash, fill):
        r, g, b = color
        self.ops.append("%.3f w %.3f %.3f %.3f RG" % (w, r, g, b))
        self.ops.append("[%s] 0 d" % " ".join("%.2f" % d for d in dash) if dash else "[] 0 d")
        if fill is not None:
            self.ops.append("%.3f %.3f %.3f rg" % tuple(fill))

    def polyline(self, pts, w=0.25, color=(0, 0, 0), dash=None, closed=False, fill=None, stroke=True, alpha=None):
        """A polyline, closed and filled with fill when given; alpha (0..1) makes the fill transparent."""
        pts = [(float(x), float(y)) for x, y in pts]
        if len(pts) < 2:
            return
        if alpha is not None and fill is not None:
            key = "A%02d" % int(round(100 * alpha))
            self.alphas.add(key)
            self.ops.append("q /%s gs" % key)
        self._style(w, color, dash, fill)
        path = ["%.3f %.3f m" % pts[0]] + ["%.3f %.3f l" % p for p in pts[1:]]
        if closed or fill is not None:
            path.append("h")
        self.ops.append(" ".join(path) + (" B" if fill is not None and stroke else " f" if fill is not None else " S"))
        if alpha is not None and fill is not None:
            self.ops.append("Q")

    def line(self, p, q, **kw):
        self.polyline([p, q], **kw)

    def circle(self, c, r, w=0.25, color=(0, 0, 0), fill=None, stroke=True):
        k = 0.5523 * r
        x, y = float(c[0]), float(c[1])
        self._style(w, color, None, fill)
        self.ops.append(
            "%.3f %.3f m %.3f %.3f %.3f %.3f %.3f %.3f c %.3f %.3f %.3f %.3f %.3f %.3f c "
            "%.3f %.3f %.3f %.3f %.3f %.3f c %.3f %.3f %.3f %.3f %.3f %.3f c h %s" % (
                x + r, y, x + r, y + k, x + k, y + r, x, y + r, x - k, y + r, x - r, y + k, x - r, y,
                x - r, y - k, x - k, y - r, x, y - r, x + k, y - r, x + r, y - k, x + r, y,
                "B" if fill is not None and stroke else "f" if fill is not None else "S"))

    # ----------------------------------------------------------------- text --
    @staticmethod
    def text_width(s, size=3.5, bold=False):
        return sum(_width(t, f) * size * sc for t, f, sc, _ in _runs(s, bold))

    @staticmethod
    def _offset(s, size, anchor, valign, bold):
        w = Page.text_width(s, size, bold)
        dx = {"left": 0.0, "center": -0.5 * w, "right": -w}[anchor]
        dy = {"base": 0.0, "middle": -0.5 * CAP * size, "top": -CAP * size, "bottom": 0.25 * size}[valign]
        return w, dx, dy

    def text_box(self, p, s, size=3.5, anchor="left", valign="base", angle=0.0, bold=False, pad=0.4):
        """Corners of the box around a text, as text() places it."""
        w, dx, dy = self._offset(s, size, anchor, valign, bold)
        c, sn = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        box = [(dx - pad, dy - 0.25 * size - pad), (dx + w + pad, dy - 0.25 * size - pad),
               (dx + w + pad, dy + CAP * size + pad), (dx - pad, dy + CAP * size + pad)]
        return [(p[0] + c * u - sn * v, p[1] + sn * u + c * v) for u, v in box]

    def text(self, p, s, size=3.5, anchor="left", valign="base", angle=0.0, bold=False, color=(0, 0, 0)):
        """Text at p: anchor left, center or right along the text, valign base, middle (of the capitals), top or
        bottom (of the descenders); angle in degrees."""
        _, dx, dy = self._offset(s, size, anchor, valign, bold)
        c, sn = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        x, y = p[0] + c * dx - sn * dy, p[1] + sn * dx + c * dy
        ops = ["BT %.3f %.3f %.3f rg %.5f %.5f %.5f %.5f %.3f %.3f Tm" % (tuple(color) + (c, sn, -sn, c, x, y))]
        for t, font, sc, rise in _runs(s, bold):
            ops.append("/%s %.3f Tf %.3f Ts (%s) Tj" % (font, size * sc, rise * size, _escape(t, font)))
        self.ops.append(" ".join(ops) + " 0 Ts ET")


def pdf_bytes(pages, title=""):
    """The pages as a PDF document (no time stamp, so equal drawings give equal bytes)."""
    objs = ["<< /Type /Catalog /Pages 2 0 R >>", None]
    fonts = {}
    for key, name in FONTS:
        fonts[key] = len(objs) + 1
        enc = "" if name == "Symbol" else " /Encoding /WinAnsiEncoding"
        objs.append("<< /Type /Font /Subtype /Type1 /BaseFont /%s%s >>" % (name, enc))
    kids = []
    for page in pages:
        states = " ".join("/%s << /ca %.2f >>" % (k, int(k[1:]) / 100.0) for k in sorted(page.alphas))
        res = "<< /Font << %s >>%s >>" % (" ".join("/%s %d 0 R" % (k, n) for k, n in fonts.items()),
                                          " /ExtGState << %s >>" % states if states else "")
        content = ("%.6f 0 0 %.6f 0 0 cm 1 J 1 j\n" % (MM, MM) + "\n".join(page.ops)).encode("latin-1")
        data = zlib.compress(content, 9)
        objs.append(b"<< /Length %d /Filter /FlateDecode >>\nstream\n" % len(data) + data + b"\nendstream")
        objs.append("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 %.3f %.3f] /Resources %s /Contents %d 0 R >>"
                    % (page.width * MM, page.height * MM, res, len(objs)))
        kids.append(len(objs))
    objs[1] = "<< /Type /Pages /Kids [%s] /Count %d >>" % (" ".join("%d 0 R" % k for k in kids), len(kids))
    info = len(objs) + 1
    objs.append("<< /Title (%s) /Producer (waterbomb.symmetric.pdf_sheet) >>" % _escape(title, "F1"))
    out, offsets = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n"), []
    for n, obj in enumerate(objs, 1):
        offsets.append(len(out))
        body = obj if isinstance(obj, bytes) else obj.encode("latin-1")
        out += b"%d 0 obj\n" % n + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    out += b"".join(b"%010d 00000 n \n" % o for o in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R /Info %d 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, info, xref)
    return bytes(out)


def write_pdf(pages, path, title=""):
    """Write the pages to path (folders made), return the path."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(pdf_bytes(pages, title))
    return path
