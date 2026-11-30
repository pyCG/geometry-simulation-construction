"""The crack spacing of a section from the N-M interaction of the concrete between two cracks, and the softening it gives (user, 4 Nov 2026: "so we have the tension coupon, calibrate on it, then use N-M to transfer it to the bending coupon"; "do it"). The derivation is in the markdown of cg_solver_fe.ipynb, the equations are numbered as there.

lever(...): the lever arm a_r of the cracked section, Eq. (5). ratio(...): the spacing over that of the tension coupons, Eq. (18) with the depth as its lower bound, Eq. (20). envelope(...): the traction over f_t, Eq. (21). Elements: the ratio of every wedge from its stresses, kept at its lowest, since a crack once formed stays."""
import numpy as np

C1, C2 = 3.0, 6.93


def hordijk(x):
    """The softening of [Hordijk 1991] at x = w / w_c, Eq. (9)."""
    x = np.clip(x, 0.0, 1.0)
    return (1.0 + (C1 * x) ** 3) * np.exp(-C2 * x) - x * (1.0 + C1 ** 3) * np.exp(-C2)


def envelope(w, wc, wcf, sr):
    """The traction over f_t at the opening w: the crack itself over w_cf = 5.14 G_c / f_t, and the stiffening of the spacing ratio sr, sr g(sr w / w_c). At sr = 1 this is g(w / w_c), for w_cf <= w_c [derived here]."""
    return np.maximum(hordijk(w / wcf), sr * hordijk(sr * w / wc))


def lever(h, z_r, A_f, b, E, E_r):
    """The lever arm of the cracked section with no concrete in tension, the textile at the height z_r above the tension face, Eq. (5)."""
    d = h - z_r; k = A_f * E_r; c = (-k + np.sqrt(k * k + 2.0 * b * E * k * d)) / (b * E)
    return d - c / 3.0


def ratio(m, f_t, h, e_r, a_r, s_T):
    """The spacing over s_T at the moment m per unit width about mid-depth, with the rovings at e_r from mid-depth to the tension face: Eq. (18) in general, within the lower bound h / s_T of Eq. (20) and 1. With e_r < -h/6 the bond of the rovings does not load the tension face, there is no stiffening to keep and the ratio is 0 [derived here]."""
    m = np.abs(np.asarray(m, float)); W, A = h * h / 6.0, h; K = 1.0 / A + e_r / W
    if K <= 1e-9:
        return np.zeros_like(m)
    return np.clip((f_t - m / W + m / a_r * K) / (f_t * A * K), h / s_T, 1.0)


class Elements:
    """The ratio of the wedges of a flat plate, from the stresses of their points: the moment tensor per unit width about mid-depth, with the rovings' share at N = 0, its largest principal value."""

    def __init__(self, X, tets, Z, dV, f_t, h, z_r, a_r, s_T):
        self.dV = dV; self.y = (X[:, 2].min() + X[:, 2].max()) / 2.0 - Z; self.area = dV.sum(axis=1) / h; self.f_t, self.h, self.a_r, self.s_T = f_t, h, a_r, s_T
        self.e_r = h / 2.0 - z_r; self.now = np.ones(len(tets))

    def moment(self, sig):
        """The largest principal moment per unit width (T,), with its sign; sig (T, g, 6) in the order xx, yy, zz, xy, yz, zx."""
        n = np.einsum("tgc,tg->tc", sig[:, :, [0, 1, 3]], self.dV) / self.area[:, None]; m = np.einsum("tgc,tg->tc", sig[:, :, [0, 1, 3]], self.dV * self.y) / self.area[:, None] - n * self.e_r
        c = 0.5 * (m[:, 0] + m[:, 1]); r = np.sqrt((0.5 * (m[:, 0] - m[:, 1])) ** 2 + m[:, 2] ** 2)
        return np.where(np.abs(c + r) >= np.abs(c - r), c + r, c - r)

    def update(self, sig):
        self.now = np.minimum(self.now, ratio(self.moment(sig), self.f_t, self.h, self.e_r, self.a_r, self.s_T))
        return self.now
