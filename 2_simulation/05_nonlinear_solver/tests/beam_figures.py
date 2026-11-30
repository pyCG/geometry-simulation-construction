"""Figures and LaTeX tables of the beam validation (used by beam_validation.py).

Model sketches with the boundary conditions and loads, the force-displacement
curves (analytical lines, finite-element points at four load levels) and the
convergence and locking plots; the tables of docs/derivation.tex.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

RED, BLUE, GREY = "#cc071e", "#00549f", "#52514e"


def figures(cant, ss, lock, figdir, calib=None, rec=None, prof=None):
    from beam_validation import E_STEEL, NU_STEEL, calibration_cantilever, cantilever, homogenised, kappa, simply_supported
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Polygon, Rectangle
    plt.rcParams.update({"font.family": "serif", "font.size": 9, "mathtext.fontset": "cm", "axes.spines.top": False, "axes.spines.right": False})
    figdir = Path(figdir)
    figdir.mkdir(parents=True, exist_ok=True)

    # ---- model sketches (x-z plane, to scale) --------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.4))
    L, h = 200.0, 20.0
    for ax, kind in zip(axes, ("cantilever", "simply supported")):
        ax.add_patch(Rectangle((0, 0), L, h, facecolor="#e9e9e5", edgecolor="black", lw=1.0))
        ax.set_aspect("equal"); ax.axis("off"); ax.set_xlim(-30, L + 34); ax.set_ylim(-66, h + 44)
        yd = -24 if kind == "cantilever" else -22
        ax.annotate("", xy=(L, yd), xytext=(0, yd), arrowprops=dict(arrowstyle="<->", lw=0.7, color="black"))
        ax.text(L / 2, yd - 3, r"$L = 10h$  (also $5h$, $20h$, $40h$)" if kind == "cantilever" else r"$L = 10h$  (also $20h$)", ha="center", va="top", fontsize=8)
        ax.annotate("", xy=(L + 12, h), xytext=(L + 12, 0), arrowprops=dict(arrowstyle="<->", lw=0.7, color="black"))
        ax.text(L + 15, h / 2, r"$h = 20$ mm", va="center", fontsize=8)
        ax.text(L + 15, h + 12, r"$b = 20$ mm", va="center", fontsize=8)
        if kind == "cantilever":
            for z in np.linspace(0, h, 6):
                ax.plot([0, -6], [z, z - 5], color=BLUE, lw=0.8)
            ax.plot([0, 0], [0, h], color=BLUE, lw=2.2)
            ax.text(-6, h + 10, "$u_x = u_y = u_z = 0$ on the end face", ha="left", va="bottom", fontsize=8, color=BLUE)
            for z in np.linspace(2, h - 2, 4):
                ax.annotate("", xy=(L + 1, z - 7), xytext=(L + 1, z + 7), arrowprops=dict(arrowstyle="-|>", lw=0.9, color=RED, mutation_scale=7))
            ax.text(L - 2, h + 22, r"traction $p_z = -P/(b\,h)$ on the end face, $P = 1$ kN", ha="right", va="bottom", fontsize=8, color=RED)
            ax.set_title("cantilever: clamped face, end traction", fontsize=9, loc="left")
        else:
            for x, roller in ((0, False), (L, True)):
                ax.add_patch(Polygon([[x, 0], [x - 7, -11], [x + 7, -11]], closed=True, facecolor="white", edgecolor=BLUE, lw=1.2))
                if roller:
                    for xc in (x - 4, x + 4):
                        ax.add_patch(Circle((xc, -14), 2.2, facecolor="white", edgecolor=BLUE, lw=1.0))
                y0 = -17 if roller else -11
                ax.plot([x - 10, x + 10], [y0, y0], color=BLUE, lw=1.0)
            ax.text(-4, -40, "bottom edge $x = 0$: $u_x = u_y = u_z = 0$ (pin)", ha="left", va="top", fontsize=8, color=BLUE)
            ax.text(-4, -54, "bottom edge $x = L$: $u_y = u_z = 0$ (roller)", ha="left", va="top", fontsize=8, color=BLUE)
            for x in np.linspace(8, L - 8, 11):
                ax.annotate("", xy=(x, h + 1), xytext=(x, h + 13), arrowprops=dict(arrowstyle="-|>", lw=0.8, color=RED, mutation_scale=6))
            ax.plot([4, L - 4], [h + 13, h + 13], color=RED, lw=0.8)
            ax.text(L / 2, h + 22, r"pressure $p = 0.1$ MPa on the top face, $q = p\,b$ per length", ha="center", va="bottom", fontsize=8, color=RED)
            ax.set_title("simply supported: pinned and roller edges, top pressure", fontsize=9, loc="left")
    fig.text(0.5, -0.04, r"steel, $E = 210000$ MPa, $\nu = 0.3$;  ten-node tetrahedra, $l_e = h,\ h/2,\ h/4$ (one, two, four elements through the depth)",
             ha="center", fontsize=8, color=GREY)
    fig.savefig(figdir / "beam_models.pdf", bbox_inches="tight")
    plt.close(fig)

    # ---- force-displacement curves ------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0))
    E, nu, b, h = E_STEEL, NU_STEEL, 20.0, 20.0
    I, G, A = b * h ** 3 / 12, E / (2 * (1 + nu)), b * h
    L = 200.0
    ax = axes[0]
    Ps = np.array([0.25, 0.5, 0.75, 1.0]) * 1000
    k_eb = 3 * E * I / L ** 3
    k_t = 1 / (L ** 3 / (3 * E * I) + L / (kappa(nu) * G * A))
    wmax = 1000 / k_t * 1.08
    ax.plot([0, wmax], [0, k_eb * wmax / 1000], color="black", ls="--", lw=1.0, label="Euler–Bernoulli")
    ax.plot([0, wmax], [0, k_t * wmax / 1000], color="black", lw=1.0, label=r"Timoshenko, Cowper $\kappa$")
    for leh, col, mk in ((1.0, BLUE, "o"), (0.25, RED, "s")):
        ws = np.array([cantilever(L, b, h, P, h * leh, mid_stress=False)["w"] for P in Ps])
        err = ws[-1] * k_t / 1000 - 1
        ax.plot(ws, Ps / 1000, color=col, marker=mk, ms=4, lw=0.8, label=f"FE, $l_e/h = {leh:g}$  ({100 * err:+.1f} % at 1 kN)")
    ax.set_xlabel("tip deflection $w$ [mm]"); ax.set_ylabel("tip load $P$ [kN]"); ax.set_xlim(0, wmax); ax.set_ylim(0, 1.1)
    ax.set_title("cantilever, $L/h = 10$", fontsize=9, loc="left"); ax.legend(fontsize=7.5, frameon=False, loc="lower right")
    ax = axes[1]
    ps = np.array([0.025, 0.05, 0.075, 0.1])
    c_eb = 5 * L ** 4 / (384 * E * I)                                  # w = c q
    c_t = c_eb + L ** 2 / (8 * kappa(nu) * G * A)
    Fmax = 0.1 * b * L / 1000
    wmax = c_t * 0.1 * b * 1.08
    ax.plot([0, wmax], [0, wmax / c_eb * L / 1000], color="black", ls="--", lw=1.0, label="Euler–Bernoulli")
    ax.plot([0, wmax], [0, wmax / c_t * L / 1000], color="black", lw=1.0, label=r"Timoshenko, Cowper $\kappa$")
    for leh, col, mk in ((1.0, BLUE, "o"), (0.5, RED, "s")):
        ws = np.array([simply_supported(L, b, h, p_, h * leh)["w"] for p_ in ps])
        err = ws[-1] / (c_t * 0.1 * b) - 1
        ax.plot(ws, ps * b * L / 1000, color=col, marker=mk, ms=4, lw=0.8, label=f"FE, $l_e/h = {leh:g}$  ({100 * err:+.1f} % at {Fmax:.1f} kN)")
    ax.set_xlabel("midspan deflection $w$ [mm]"); ax.set_ylabel("total load $F = q\\,L$ [kN]"); ax.set_xlim(0, wmax); ax.set_ylim(0, Fmax * 1.1)
    ax.set_xticks([0, 0.005, 0.010, 0.015]); ax.set_xticklabels(["0", "0.005", "0.010", "0.015"])
    ax.set_title("simply supported, $L/h = 10$", fontsize=9, loc="left"); ax.legend(fontsize=7.5, frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(figdir / "beam_Fw.pdf", bbox_inches="tight")
    plt.close(fig)

    # ---- convergence and locking ---------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.8))
    ax = axes[0]
    for Lh, col in ((5, "black"), (10, BLUE), (20, RED), (40, GREY)):
        rs = [r for r in cant if abs(r["L"] / r["h"] - Lh) < 1e-9]
        ax.plot([r["h"] / r["l_e"] for r in rs], [100 * r["err_t"] for r in rs], color=col, marker="o", ms=4, lw=0.9, label=f"$L/h = {Lh}$")
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xlabel("elements through the depth $h/l_e$"); ax.set_ylabel("$w/w_T - 1$ [%]"); ax.set_xticks([1, 2, 4])
    ax.set_title("cantilever against Timoshenko", fontsize=9, loc="left"); ax.legend(fontsize=7.5, frameon=False)
    ax = axes[1]
    nus = sorted({r["nu"] for r in lock}); pos = {nu: i for i, nu in enumerate(nus)}                     # equal spacing, the values as labels
    for leh, col, mk in ((1.0, BLUE, "o"), (0.5, RED, "s"), (0.25, "black", "^")):
        rs = [r for r in lock if abs(r["l_e"] / r["h"] - leh) < 1e-9]
        ax.plot([pos[r["nu"]] for r in rs], [100 * r["err_t"] for r in rs], color=col, marker=mk, ms=4, lw=0.9 if len(rs) > 1 else 0, label=f"$l_e/h = {leh:g}$")
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xlabel(r"Poisson's ratio $\nu$"); ax.set_ylabel("$w/w_T - 1$ [%]"); ax.set_xticks(list(pos.values())); ax.set_xticklabels([f"{nu:g}" for nu in nus])
    ax.set_title("cantilever $L/h = 10$ towards incompressibility", fontsize=9, loc="left"); ax.legend(fontsize=7.5, frameon=False)
    fig.tight_layout(); fig.savefig(figdir / "beam_convergence.pdf", bbox_inches="tight")
    plt.close(fig)
    # ---- the cantilever with the calibration record: F-w line and the end of the linear branch ---------------
    if calib:
        fig, ax = plt.subplots(1, 1, figsize=(4.6, 3.0))
        r0 = next(r for r in calib if r["textile"] and abs(r["l_e"] / r["h"] - 0.5) < 1e-9)
        L, b, h = r0["L"], r0["b"], r0["h"]
        m = homogenised(rec, h, True)
        E, nu = m["E"], m["nu"]
        I, G, A = b * h ** 3 / 12, E / (2 * (1 + nu)), b * h
        k_t = 1 / (L ** 3 / (3 * E * I) + L / (kappa(nu) * G * A))
        F_an = r0["F_cr_an"]
        wmax = F_an / k_t * 1.25
        ax.plot([0, wmax], [0, k_t * wmax], color="black", lw=1.0, label=r"Timoshenko, $E$ of the rule of mixtures")
        Ps = np.array([0.25, 0.5, 0.75, 1.0]) * F_an
        for leh, col, mk in ((1.0, BLUE, "o"), (0.5, RED, "s")):
            ws = np.array([cantilever(L, b, h, P, h * leh, E=E, nu=nu, mid_stress=False)["w"] for P in Ps])
            rr = next(r for r in calib if r["textile"] and abs(r["l_e"] / r["h"] - leh) < 1e-9)
            ax.plot(ws, Ps, color=col, marker=mk, ms=4, lw=0.8, label=f"FE, $l_e/h = {leh:g}$  ({100 * rr['err_t']:+.1f} %)")
            ax.axhline(rr["F_cr_fe"], color=col, lw=0.8, ls=":")
            ax.text(wmax * 0.02, rr["F_cr_fe"], f"$F_{{cr}}$ FE, $l_e/h = {leh:g}$: {rr['F_cr_fe']:.1f} N", fontsize=7, color=col, va="bottom")
        ax.axhline(F_an, color="black", lw=0.8, ls="--")
        ax.text(wmax * 0.02, F_an, f"$F_{{cr}} = f_{{ct}} b h^2 / (6L)$ = {F_an:.1f} N", fontsize=7, color="black", va="bottom")
        ax.set_xlim(0, wmax); ax.set_ylim(0, F_an * 1.3)
        ax.set_xlabel("tip deflection $w$ [mm]"); ax.set_ylabel("tip load $P$ [N]")
        ax.set_title(f"calibration record, $b = {b:.0f}$, $h = {h:.0f}$, $L = {L:.0f}$ mm, $V_f$ = {100 * m['V_f']:.2f} %", fontsize=9, loc="left")
        ax.legend(fontsize=7.5, frameon=False, loc="lower right")
        fig.tight_layout(); fig.savefig(figdir / "beam_calibration.pdf", bbox_inches="tight")
        plt.close(fig)
    # ---- stresses and strains of the cantilever: profiles through the depth at L/2 and along the top fibre -----
    if prof:
        r = prof[-1]; B = r["band"]; h = r["h"]
        fig, axes = plt.subplots(1, 4, figsize=(7.6, 2.8))
        order = np.argsort(B["z"])
        zz = np.linspace(-h / 2, h / 2, 101)
        I, A = r["b"] * h ** 3 / 12, r["b"] * h
        M = r["P"] * (r["L"] / 2)
        ax = axes[0]
        ax.plot(M * zz / I, zz, color="black", lw=1.0, label="$M z'/I$")
        ax.plot(B["sxx"], B["z"], ".", color=RED, ms=3, label="FE nodes")
        ax.set_xlabel(r"$\sigma_{xx}$ [MPa]"); ax.set_ylabel("$z'$ [mm]"); ax.set_title("bending stress", fontsize=9, loc="left"); ax.legend(fontsize=7, frameon=False)
        ax = axes[1]
        ax.plot(-(3 * r["P"] / (2 * A)) * (1 - (2 * zz / h) ** 2), zz, color="black", lw=1.0, label="Jourawski (mean over $b$)")
        ax.plot(B["txz"], B["z"], ".", color="#f0a0a8", ms=2.5, label="FE nodes, all $y$")
        ax.plot(r["gauss"]["txz"], r["gauss"]["z"], ".", color=BLUE, ms=2.5, label="FE Gauss points")
        ax.plot(r["txz_mean"], r["txz_levels"], "s-", color=RED, ms=3, lw=0.8, label="FE nodes, mean over $b$")
        ax.set_xlabel(r"$\tau_{xz}$ [MPa]"); ax.set_title("shear stress", fontsize=9, loc="left"); shear_handles = ax.get_legend_handles_labels()
        ax = axes[2]
        ax.plot(1000 * M * zz / (I * r["E"]), zz, color="black", lw=1.0, label=r"$\varepsilon_{xx} = \sigma_{xx}/E$")
        ax.plot(1000 * B["exx"], B["z"], ".", color=RED, ms=3)
        ax.plot(-1000 * r["nu"] * M * zz / (I * r["E"]), zz, color="black", lw=1.0, ls="--", label=r"$\varepsilon_{yy} = -\nu\,\varepsilon_{xx}$")
        ax.plot(1000 * B["eyy"], B["z"], ".", color=BLUE, ms=3)
        ax.set_xlabel(r"strain [‰]"); ax.set_title("strains", fontsize=9, loc="left"); ax.legend(fontsize=6.5, frameon=False, loc="upper left")
        ax = axes[3]
        Fb = r["fibre"]
        ax.plot(Fb["x"], Fb["sxx_an"], color="black", lw=1.0, label=r"$P(L - x)\,c/I$")
        ax.plot(Fb["x"], Fb["sxx"], ".", color=RED, ms=3, label="FE, top fibre")
        ax.set_xlabel("$x$ [mm]"); ax.set_ylabel(r"$\sigma_{xx}$ [MPa]"); ax.set_title("top fibre along the beam", fontsize=9, loc="left"); ax.legend(fontsize=7, frameon=False)
        for ax in axes[:3]:
            ax.axhline(0, color="#aaaaaa", lw=0.5); ax.set_ylim(-h / 2 * 1.05, h / 2 * 1.05)
        fig.suptitle(f"steel cantilever $L/h = {r['L'] / h:.0f}$, $l_e/h = {r['l_e'] / h:g}$, section $x = L/2$ (left three panels)", fontsize=9, x=0.02, ha="left")
        fig.tight_layout(rect=(0, 0.1, 1, 1))
        fig.legend(*shear_handles, loc="lower center", ncol=4, fontsize=7, frameon=False, title="shear stress panel", title_fontsize=7)
        fig.savefig(figdir / "beam_stress.pdf", bbox_inches="tight")
        plt.close(fig)
    print("wrote", figdir / "beam_models.pdf", figdir / "beam_Fw.pdf", figdir / "beam_convergence.pdf", figdir / "beam_calibration.pdf", figdir / "beam_stress.pdf")


def latex_tables(cant, ss, lock, eig, path, calib=None, rec=None, prof=None, patch=None):
    """The tables of the derivation (booktabs), input by derivation.tex."""
    pc = lambda v: f"${100 * v:+.2f}$"
    sci = lambda v: (lambda m, e: f"${m:.2f} \\cdot 10^{{{e}}}$")(v / 10 ** int(np.floor(np.log10(v))), int(np.floor(np.log10(v))))
    L = [r"% generated by tests/beam_validation.py", r"\begin{table}[htbp]\centering\footnotesize\setlength{\tabcolsep}{4pt}",
         r"\caption{Steel cantilever, $b = h = 20$ mm, tip load $P = 1$ kN. Tip deflection $w$ against Timoshenko $w_T$ (Cowper's shear coefficient) and Euler--Bernoulli $w_{EB}$, bending stress $\sigma_{xx}$ at $x = L/2$ on the top face against $Mc/I$.}\label{tab:beam_cant}",
         r"\begin{tabular}{@{}rrrrrrrrrr@{}}\toprule",
         r"$L/h$ & $l_e/h$ & dofs & $w$ [mm] & $w_T$ [mm] & $w/w_T - 1$ [\%] & $w/w_{EB} - 1$ [\%] & $\sigma_{xx}$ [MPa] & $Mc/I$ [MPa] & [\%] \\ \midrule"]
    for r in cant:
        L.append(f"{r['L'] / r['h']:.0f} & {r['l_e'] / r['h']:.2f} & {r['dofs']} & {r['w']:.5f} & {r['w_t']:.5f} & {pc(r['err_t'])} & {pc(r['err_eb'])} & {r['sig_mid']:.2f} & {r['sig_ref']:.2f} & {pc(r['err_sig'])} \\\\")
    L += [r"\bottomrule\end{tabular}\end{table}", "", r"\begin{table}[htbp]\centering\small",
          r"\caption{Steel beam on two knife-edge lines, pinned at $x = 0$ and on a roller at $x = L$, pressure $p = 0.1$ MPa on the top face. Midspan deflection against Timoshenko and Euler--Bernoulli, sum of the vertical reactions against the load $F = p\,b\,L$.}\label{tab:beam_ss}",
          r"\begin{tabular}{@{}rrrrrrrr@{}}\toprule",
          r"$L/h$ & $l_e/h$ & dofs & $w$ [mm] & $w_T$ [mm] & $w/w_T - 1$ [\%] & $w/w_{EB} - 1$ [\%] & $\sum R_z / F$ \\ \midrule"]
    for r in ss:
        L.append(f"{r['L'] / r['h']:.0f} & {r['l_e'] / r['h']:.2f} & {r['dofs']} & {r['w']:.5f} & {r['w_t']:.5f} & {pc(r['err_t'])} & {pc(r['err_eb'])} & {r['R'][2] / r['F']:.6f} \\\\")
    L += [r"\bottomrule\end{tabular}\end{table}", "", r"\begin{table}[htbp]\centering\small",
          r"\caption{Cantilever $L/h = 10$ towards incompressibility (volumetric locking) and the eigenvalues of one element stiffness matrix (spurious modes).}\label{tab:beam_lock}",
          r"\begin{tabular}{@{}rrrrr@{}}\toprule", r"$\nu$ & $l_e/h$ & $w$ [mm] & $w_T$ [mm] & $w/w_T - 1$ [\%] \\ \midrule"]
    for r in lock:
        L.append(f"{r['nu']} & {r['l_e'] / r['h']:.2f} & {r['w']:.5f} & {r['w_t']:.5f} & {pc(r['err_t'])} \\\\")
    L += [r"\midrule", r"element & \multicolumn{2}{l}{zero eigenvalues of 30} & \multicolumn{2}{l}{smallest positive / largest} \\ \midrule"]
    for name, e in eig.items():
        L.append(f"{name} & \\multicolumn{{2}}{{l}}{{{e['zero']}}} & \\multicolumn{{2}}{{l}}{{{sci(e['ratio'])}}} \\\\")
    L += [r"\bottomrule\end{tabular}\end{table}", ""]
    if calib:
        L += [r"\begin{table}[htbp]\centering\footnotesize\setlength{\tabcolsep}{4pt}",
              r"\caption{Cantilever strip $b = 50$ mm, $h = 15$ mm, $L = 300$ mm, tip load $P = 100$ N, with the calibration record of WB1.0, concrete alone and homogenised with the textile by the rule of mixtures. $\Delta w = w/w_T - 1$ against Timoshenko with the homogenised modulus $E$, $\Delta\sigma = \sigma_{xx}/(Mc/I) - 1$ at $L/2$ on the top face, and the cracking tip load of the solver $F_{cr,FE} = P f_{ct}/\sigma_{1,\max}$ against the analytical $F_{cr} = f_{ct}\,b h^2/(6L) = 14.4$ N.}\label{tab:beam_calib}",
              r"\begin{tabular}{@{}lrrrrrrrrrr@{}}\toprule",
              r"textile & $l_e/h$ & $V_f$ [\%] & $E$ [MPa] & $w$ [mm] & $w_T$ [mm] & $\Delta w$ [\%] & $\Delta\sigma$ [\%] & $\sigma_{1,\max}$ [MPa] & $F_{cr,FE}$ [N] & $F_{cr,FE}/F_{cr}$ \\ \midrule"]
        for r in calib:
            L.append(f"{'yes' if r['textile'] else 'no'} & {r['l_e'] / r['h']:.2f} & {100 * r['V_f']:.2f} & {r['E']:.0f} & {r['w']:.5f} & {r['w_t']:.5f} & {pc(r['err_t'])} & {pc(r['err_sig'])} & {r['s1max']:.3f} & {r['F_cr_fe']:.1f} & {r['F_cr_ratio']:.3f} \\\\")
        L += [r"\bottomrule\end{tabular}\end{table}", ""]
    if prof:
        L += [r"\begin{table}[htbp]\centering\scriptsize\setlength{\tabcolsep}{3.5pt}",
              r"\caption{Stresses and strains of the steel cantilever $L/h = 20$ at the section $x = L/2$ against beam theory, pointwise at the nodes of a band of one quarter element size (the meshes of Table~\ref{tab:beam_cant}): least-squares factor FE/analytical minus one in percent, RMS residual in percent of the largest analytical value; $\nu_{FE}$ from $-\varepsilon_{yy}/\varepsilon_{xx}$ in the outer halves; $\bar\tau_{xz}$ the nodal shear stress averaged over the width at every node level against Jourawski's parabola, and the same at the Gauss points, where the stress is computed; $\sigma_1$ and $\sigma_{vM}$ on the top fibre against $Mc/I$."
              + (f" Patch block under a uniform traction: largest strain error ${patch['gauss_err']:.1e}$ at the Gauss points and ${patch['nodal_err']:.1e}$ at the nodes." if patch else "") + r"}\label{tab:beam_stress}",
              r"\begin{tabular}{@{}rrrrrrrrrrrr@{}}\toprule",
              r"$l_e/h$ & $\sigma_{xx}$ & RMS & $\varepsilon_{xx}$ & $\varepsilon_{yy}$ & $\nu_{FE}$ & $\bar\tau_{xz}$ nodes & RMS & $\tau_{xz}$ Gauss & RMS & $\sigma_1$ top & $\sigma_{vM}$ top \\ \midrule"]
        for r in prof:
            L.append(f"{r['l_e'] / r['h']:.2f} & {pc(r['sxx_ratio'] - 1)} & {100 * r['sxx_rms']:.2f} & {pc(r['exx_ratio'] - 1)} & {pc(r['eyy_ratio'] - 1)} & {r['poisson_fe']:.3f} & {pc(r['txz_mean_ratio'] - 1)} & {100 * r['txz_mean_rms']:.2f} & {pc(r['txz_gauss_ratio'] - 1)} & {100 * r['txz_gauss_rms']:.2f} & {pc(r['s1_top_ratio'] - 1)} & {pc(r['vm_top_ratio'] - 1)} \\\\")
        L += [r"\bottomrule\end{tabular}\end{table}", ""]
    Path(path).write_text("\n".join(L), encoding="utf-8")
    print("wrote", path)
