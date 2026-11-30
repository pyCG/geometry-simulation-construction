"""Designs: the free variables, the derived c, the identity of a design and the sampling plan."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

import numpy as np
from scipy.stats import qmc

from .config import DesignSpace

REFERENCE = dict(a=120.0, b=330.0, gamma=0.524)        # WB2.0 (01_Symmetric_Waterbomb/WB2.0/wb20_parameters.json)


def c_from_a_gamma(a, gamma):
    """Flat-dihedral condition of every FE module (12_MDO 0000_MAIN_CONTROL.c_from_a_gamma): fold height
    a (1 - sin g) / cos g equal to ridge height c cos g, so c = a (1 - sin g) / cos^2 g."""
    return a * (1.0 - np.sin(gamma)) / np.cos(gamma) ** 2


@dataclass(frozen=True)
class Design:
    a: float
    b: float
    gamma: float
    e_x: float
    e_y: float
    h: float

    @property
    def c(self) -> float:
        return float(c_from_a_gamma(self.a, self.gamma))

    def parameters(self) -> dict:
        """The keys of waterbomb.build_module / fesolver cases."""
        return dict(a=float(self.a), b=float(self.b), c=round(self.c, 6), e_x=float(self.e_x), e_y=float(self.e_y),
                    gamma=float(self.gamma), h=float(self.h))     # floats: 40 and 40.0 are the same design

    @property
    def uid(self) -> str:
        """Content identity: the same parameters give the same id in every run, so a solver result is reused."""
        return hashlib.sha256(json.dumps(self.parameters(), sort_keys=True).encode()).hexdigest()[:10]

    def row(self) -> dict:
        return dict(asdict(self), c=self.c, uid=self.uid)


def sample(space: DesignSpace) -> list[Design]:
    """Scrambled Sobol points in (a, b, gamma), rounded to 0.1 mm and 0.001 rad (what a formwork can hold), WB2.0 first."""
    n = space.n_designs - int(space.include_reference)
    m = int(np.ceil(np.log2(max(n, 2))))
    u = qmc.Sobol(d=3, scramble=True, seed=space.seed).random_base2(m)[:n]
    lo = np.array([space.a.lo, space.b.lo, space.gamma.lo]); hi = np.array([space.a.hi, space.b.hi, space.gamma.hi])
    x = qmc.scale(u, lo, hi)
    fixed = dict(e_x=space.e_x, e_y=space.e_y, h=space.h)
    out = [Design(a=round(float(a), 1), b=round(float(b), 1), gamma=round(float(g), 3), **fixed) for a, b, g in x]
    if space.include_reference:
        out.insert(0, Design(**REFERENCE, **fixed))
    return out


def design_name(a: float, b: float, gamma: float) -> str:
    """The standard name of a design from its free parameters: a and b in mm, gamma in degrees, e.g. a146-b286-γ28.0
    (c follows from a and gamma; e_x, e_y, h are those of the run). WB2.0 keeps its name with the code."""
    code = f"a{a:.0f}-b{b:.0f}-γ{np.degrees(gamma):.1f}"
    is_wb20 = abs(a - REFERENCE["a"]) < 1e-6 and abs(b - REFERENCE["b"]) < 1e-6 and abs(gamma - REFERENCE["gamma"]) < 1e-9
    return f"WB2.0 ({code})" if is_wb20 else code
