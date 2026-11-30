"""Forward-mode dual numbers for parameter derivatives of the closed-form geometry.

A ``Dual(v, g)`` carries a value v and its gradient g = dv/dp over the chosen parameters p (a NumPy vector).
Arithmetic propagates g by the chain rule, so running the unchanged construction on Dual parameters returns
every node together with its exact derivative (forward mode of automatic differentiation; Griewank and Walther,
Evaluating Derivatives, SIAM 2008, ch. 3).  Comparisons use the value only, so the branches of the construction
are the ones of the float run; a derivative is therefore the derivative of the branch taken, which is the
derivative of the geometry wherever the construction is smooth.

NumPy object arrays of Duals work with the ufuncs used by the package: a ufunc on an object array calls the
method of the same name (``np.cos(x)`` -> ``x.cos()``), so ``cos``, ``sin``, ``sqrt``, ``arctan2``, ... are methods.
``Dual`` has no ``__float__`` on purpose: a silent float() would drop the derivative, so every place that
casts to float fails loudly and is handled by ``asarr`` or ``primal``.

Helpers for the package code (float input -> the former float64 path, bit for bit):
    has_dual(x)   any Dual inside x
    asarr(x)      np.asarray(x, float64) for plain numbers, an object array when x holds a Dual
    norm(v)       np.linalg.norm for floats, sqrt(sum v*v) for Duals
    primal(x)     the values (float64 array or float) of x
    xm            math-like namespace (sin, cos, acos, atan2, ...) for scalars, floats via math
"""
from __future__ import annotations

import math

import numpy as np


class Dual:
    __slots__ = ("v", "g")

    def __init__(self, v, g):
        self.v = float(v)
        self.g = np.asarray(g, dtype=float)

    # ── construction ────────────────────────────────────────────────────────────
    @staticmethod
    def const(v, n):
        return Dual(v, np.zeros(n))

    def _lift(self, o):
        if isinstance(o, Dual):
            return o
        if isinstance(o, (int, float, np.integer, np.floating)):
            return Dual(o, np.zeros_like(self.g))
        return None

    def __repr__(self):
        return f"Dual({self.v!r}, {self.g!r})"

    # ── arithmetic ──────────────────────────────────────────────────────────────
    def __add__(self, o):
        o = self._lift(o)
        return NotImplemented if o is None else Dual(self.v + o.v, self.g + o.g)

    __radd__ = __add__

    def __sub__(self, o):
        o = self._lift(o)
        return NotImplemented if o is None else Dual(self.v - o.v, self.g - o.g)

    def __rsub__(self, o):
        o = self._lift(o)
        return NotImplemented if o is None else Dual(o.v - self.v, o.g - self.g)

    def __mul__(self, o):
        o = self._lift(o)
        return NotImplemented if o is None else Dual(self.v * o.v, self.g * o.v + o.g * self.v)

    __rmul__ = __mul__

    def __truediv__(self, o):
        o = self._lift(o)
        if o is None:
            return NotImplemented
        return Dual(self.v / o.v, (self.g * o.v - o.g * self.v) / (o.v * o.v))

    def __rtruediv__(self, o):
        o = self._lift(o)
        return NotImplemented if o is None else o.__truediv__(self)

    def __pow__(self, o):
        if isinstance(o, Dual):
            return (self.log() * o).exp()
        if o == 0:
            return Dual(1.0, np.zeros_like(self.g))
        return Dual(self.v ** o, o * self.v ** (o - 1) * self.g)

    def __rpow__(self, o):
        return (self * math.log(o)).exp()

    def __neg__(self):
        return Dual(-self.v, -self.g)

    def __pos__(self):
        return self

    def __abs__(self):
        return Dual(abs(self.v), (1.0 if self.v >= 0 else -1.0) * self.g)

    # ── comparisons on the value ────────────────────────────────────────────────
    def _val(self, o):
        return o.v if isinstance(o, Dual) else o

    def __lt__(self, o): return self.v < self._val(o)
    def __le__(self, o): return self.v <= self._val(o)
    def __gt__(self, o): return self.v > self._val(o)
    def __ge__(self, o): return self.v >= self._val(o)
    def __eq__(self, o): return self.v == self._val(o)
    def __ne__(self, o): return self.v != self._val(o)
    __hash__ = None

    def __bool__(self):
        return self.v != 0.0

    # ── elementary functions (NumPy ufuncs on object arrays call these) ─────────
    def sin(self): return Dual(np.sin(self.v), np.cos(self.v) * self.g)
    def cos(self): return Dual(np.cos(self.v), -np.sin(self.v) * self.g)
    def tan(self):
        t = np.tan(self.v)
        return Dual(t, (1.0 + t * t) * self.g)
    def arcsin(self): return Dual(np.arcsin(self.v), self.g / np.sqrt(1.0 - self.v * self.v))
    def arccos(self): return Dual(np.arccos(self.v), -self.g / np.sqrt(1.0 - self.v * self.v))
    def arctan(self): return Dual(np.arctan(self.v), self.g / (1.0 + self.v * self.v))
    def sqrt(self):
        s = np.sqrt(self.v)
        with np.errstate(invalid="ignore", divide="ignore"):       # |0|: the construction tests the length first
            return Dual(s, 0.5 * self.g / s)
    def exp(self):
        e = np.exp(self.v)
        return Dual(e, e * self.g)
    def log(self): return Dual(np.log(self.v), self.g / self.v)
    def absolute(self): return abs(self)
    def fabs(self): return abs(self)
    def conjugate(self): return self

    def arctan2(self, x):
        """atan2(self, x): d = (x dy - y dx) / (x^2 + y^2)."""
        y = self
        x = y._lift(x) if not isinstance(x, Dual) else x
        r2 = y.v * y.v + x.v * x.v
        return Dual(np.arctan2(y.v, x.v), (x.v * y.g - y.v * x.g) / r2)

    def hypot(self, o):
        o = self._lift(o)
        h = np.hypot(self.v, o.v)
        return Dual(h, (self.v * self.g + o.v * o.g) / h)

    def maximum(self, o):
        return self if self >= o else (o if isinstance(o, Dual) else self._lift(o))

    def minimum(self, o):
        return self if self <= o else (o if isinstance(o, Dual) else self._lift(o))


def _rarctan2(y, x):
    """atan2(y, x) with a plain y and a Dual x (NumPy calls y.arctan2(x) only when y is the object)."""
    return x._lift(y).arctan2(x)


# ── helpers for the package code ───────────────────────────────────────────────
def has_dual(x):
    if isinstance(x, Dual):
        return True
    if isinstance(x, np.ndarray):
        return x.dtype == object and any(isinstance(e, Dual) for e in x.ravel())
    if isinstance(x, (list, tuple)):
        return any(has_dual(e) for e in x)
    return False


def asarr(x):
    """np.asarray(x, dtype=float64) unless x holds a Dual, then an object array (values kept)."""
    if has_dual(x):
        return np.array(x, dtype=object)
    return np.asarray(x, dtype=np.float64)


def norm(v):
    v = np.asarray(v, dtype=object) if has_dual(v) else v
    if isinstance(v, np.ndarray) and v.dtype == object:
        s = 0.0
        for e in v.ravel():
            s = s + e * e
        return s.sqrt() if isinstance(s, Dual) else math.sqrt(s)
    return np.linalg.norm(v)


def primal(x):
    if isinstance(x, Dual):
        return x.v
    if isinstance(x, np.ndarray) and x.dtype == object:
        return np.vectorize(lambda e: e.v if isinstance(e, Dual) else float(e), otypes=[float])(x)
    if isinstance(x, (list, tuple)) and has_dual(x):
        return primal(np.array(x, dtype=object))
    return x


def seed(values, names):
    """Duals for the parameters `names` of the dict `values`: unit gradient e_i for names[i]."""
    n = len(names)
    out = dict(values)
    for i, k in enumerate(names):
        g = np.zeros(n)
        g[i] = 1.0
        out[k] = Dual(float(values[k]), g)
    return out


def jacobian(x, n):
    """(values, gradients) of an array of Duals/numbers: shapes x.shape and x.shape + (n,)."""
    x = np.asarray(x, dtype=object)
    val = np.empty(x.shape)
    jac = np.zeros(x.shape + (n,))
    for idx, e in np.ndenumerate(x):
        if isinstance(e, Dual):
            val[idx] = e.v
            jac[idx] = e.g
        else:
            val[idx] = float(e)
    return val, jac


class _XM:
    """math-like functions for scalars: floats go to math (bit for bit), Duals to their methods."""

    @staticmethod
    def sin(x): return x.sin() if isinstance(x, Dual) else math.sin(x)
    @staticmethod
    def cos(x): return x.cos() if isinstance(x, Dual) else math.cos(x)
    @staticmethod
    def tan(x): return x.tan() if isinstance(x, Dual) else math.tan(x)
    @staticmethod
    def asin(x): return x.arcsin() if isinstance(x, Dual) else math.asin(x)
    @staticmethod
    def acos(x): return x.arccos() if isinstance(x, Dual) else math.acos(x)
    @staticmethod
    def atan(x): return x.arctan() if isinstance(x, Dual) else math.atan(x)
    @staticmethod
    def sqrt(x): return x.sqrt() if isinstance(x, Dual) else math.sqrt(x)
    @staticmethod
    def exp(x): return x.exp() if isinstance(x, Dual) else math.exp(x)
    @staticmethod
    def log(x): return x.log() if isinstance(x, Dual) else math.log(x)

    @staticmethod
    def atan2(y, x):
        if isinstance(y, Dual):
            return y.arctan2(x)
        if isinstance(x, Dual):
            return _rarctan2(y, x)
        return math.atan2(y, x)

    @staticmethod
    def hypot(x, y):
        if isinstance(x, Dual):
            return x.hypot(y)
        if isinstance(y, Dual):
            return y.hypot(x)
        return math.hypot(x, y)

    @staticmethod
    def copysign(x, y):
        s = math.copysign(1.0, y.v if isinstance(y, Dual) else y)
        xv = x.v if isinstance(x, Dual) else x
        return x * (s * (1.0 if xv >= 0 else -1.0)) if isinstance(x, Dual) else math.copysign(x, s)

    pi = math.pi


xm = _XM()
