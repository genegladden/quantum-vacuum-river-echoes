#!/usr/bin/env python3
"""
Spin-2 Gravitational Waves and the Rotating Kerr River Extension
of the Quantum Vacuum River Hypothesis

Author: Gene Eliot Gladden
Date:   December 20, 2026

Contents
  1. Rotating Kerr river in Doran coordinates: Doran river speed
     v(r, theta)/c = sqrt(2 M r / (r^2 + a^2 cos^2 theta)), the
     Hamilton-Lisle radial river speed beta(r) = sqrt(2 M r)/R,
     horizons r_+/-, ergosphere r_ergo(theta), horizon angular velocity,
     and the axial river-twist integral zeta(r).
  2. Einstein-aether / khronometric coupling of a unit timelike river
     four-velocity: spin-0, spin-1 and spin-2 mode speeds, PPN
     preferred-frame parameters alpha_1, alpha_2, the GW170817 bound on
     c_13, and the surviving (c_1, c_2, c_14) parameter space.

Usage
  python3 spin2_kerr_river.py          # numerical verification (stdlib only)
  python3 spin2_kerr_river.py --plot   # also write figures/figure_9_spin2_kerr_extension.png
"""

import argparse
import math
import os

# Physical constants (SI, CODATA 2018/2022)
C = 299_792_458.0
G = 6.67430e-11
M_SUN = 1.98847e30
GM_SUN_KM = G * M_SUN / C ** 2 / 1000.0     # km per solar mass

# GW150914 remnant and a near-extremal comparison
M_REM_MSUN = 62.0
A_REM = 0.67
A_EXT = 0.99

# GW170817 / GRB 170817A tensor-speed window (Oost, Mukohyama & Wang 2018)
CT_MIN = 1.0 - 3.0e-15
CT_MAX = 1.0 + 7.0e-16

# PPN preferred-frame bounds
ALPHA1_MAX = 1.0e-4       # solar system
ALPHA2_SS_MAX = 1.0e-7    # solar system (Oost et al. 2018 use 1e-7; 4e-7 is also quoted)
ALPHA2_STRONG_MAX = 1.0e-9  # strong-field generalisation from isolated millisecond pulsars

CASES = [(M_REM_MSUN, A_REM), (M_REM_MSUN, A_EXT)]


# ---------------------------------------------------------------------------
# 1. Kerr river
# ---------------------------------------------------------------------------
def mass_km(m_msun):
    return m_msun * GM_SUN_KM


def r_plus(a):
    return 1.0 + math.sqrt(1.0 - a * a)


def r_minus(a):
    return 1.0 - math.sqrt(1.0 - a * a)


def r_ergo(a, theta):
    return 1.0 + math.sqrt(1.0 - a * a * math.cos(theta) ** 2)


def beta_hl(r, a):
    """Hamilton-Lisle radial river speed (units of c), function of r only."""
    return math.sqrt(2.0 * r) / math.sqrt(r * r + a * a)


def v_doran(r, a, theta):
    """Doran river speed magnitude (units of c)."""
    return math.sqrt(2.0 * r / (r * r + a * a * math.cos(theta) ** 2))


def omega_horizon(a):
    """Horizon angular velocity in units of c^3 / (G M)."""
    rp = r_plus(a)
    return a / (rp * rp + a * a)


def zeta_twist(r, a, n=20000):
    """Axial twist zeta(r) = a * int_r^inf beta(r') dr' / R'^2 (Hamilton & Lisle Eq. 73),
    with the substitution r' = r / u^2, integrated by composite Simpson."""
    if a == 0.0:
        return 0.0
    # u from 0 to 1; integrand a*sqrt(2 r'/R'^2)/R'^2 * dr' = a*sqrt(2r) * 2 u^4 / (r^2 + a^2 u^4)^{3/2} * ... 
    # dr' = -2 r / u^3 du ; integrand in r': a sqrt(2 r') / (r'^2 + a^2)^{3/2}
    def f(u):
        if u == 0.0:
            return 0.0
        rp = r / (u * u)
        return a * math.sqrt(2.0 * rp) / (rp * rp + a * a) ** 1.5 * (2.0 * r / u ** 3)
    h = 1.0 / n
    s = f(0.0) + f(1.0)
    for i in range(1, n):
        s += (4.0 if i % 2 else 2.0) * f(i * h)
    return s * h / 3.0


def kerr_case(m_msun, a):
    M = mass_km(m_msun)
    rp, rm = r_plus(a), r_minus(a)
    out = {
        "M_km": M,
        "r_plus_M": rp,
        "r_minus_M": rm,
        "r_plus_km": rp * M,
        "r_minus_km": rm * M,
        "r_ergo_eq_km": r_ergo(a, math.pi / 2) * M,
        "r_ergo_pole_km": r_ergo(a, 0.0) * M,
        "beta_at_r_plus": beta_hl(rp, a),
        "beta_at_r_minus": beta_hl(rm, a),
        "v_doran_ergo_eq": v_doran(r_ergo(a, math.pi / 2), a, math.pi / 2),
        "v_doran_ergo_mid": v_doran(r_ergo(a, math.pi / 4), a, math.pi / 4),
        "v_doran_rplus_pole": v_doran(rp, a, 0.0),
        "v_doran_rplus_eq": v_doran(rp, a, math.pi / 2),
        "omega_H": omega_horizon(a),
        "zeta_r_plus": zeta_twist(rp, a),
    }
    # ergosphere area factor: equatorial radius 2M vs r_+
    out["ergo_eq_over_rplus"] = 2.0 / rp
    return out


# ---------------------------------------------------------------------------
# 2. Einstein-aether
# ---------------------------------------------------------------------------
def c13_from_cT(cT):
    return 1.0 - 1.0 / (cT * cT)


def cT_from_c13(c13):
    return 1.0 / math.sqrt(1.0 - c13)


def cT_minus_1(c13):
    """c_T/c - 1 evaluated without cancellation for |c13| ~ 1e-15."""
    q = math.sqrt(1.0 - c13)
    return c13 / (q * (1.0 + q))


def alpha1(c1, c2, c3, c4):
    c14 = c1 + c4
    den = 2.0 * c1 - c1 * c1 + c3 * c3
    return -8.0 * (c3 * c3 + c1 * c4) / den


def alpha2(c1, c2, c3, c4):
    """Jacobson (2008) form: alpha2 = alpha1/2 - (c1 + 2 c3 - c4)(2 c1 + 3 c2 + c3 + c4) / (c123 (2 - c14))."""
    a1 = alpha1(c1, c2, c3, c4)
    c14 = c1 + c4
    c123 = c1 + c2 + c3
    return a1 / 2.0 - (c1 + 2.0 * c3 - c4) * (2.0 * c1 + 3.0 * c2 + c3 + c4) / (c123 * (2.0 - c14))


def alpha2_fj(c1, c2, c3, c4):
    """Foster & Jacobson (2006) Eq. (11) form, used as an independent cross-check."""
    c13 = c1 + c3
    c14 = c1 + c4
    c123 = c1 + c2 + c3
    term1 = (2.0 * c13 - c14) ** 2 / (c123 * (2.0 - c14))
    term2 = (12.0 * c3 * c13 + 2.0 * c1 * c14 * (1.0 - 2.0 * c14)
             + (c1 * c1 - c3 * c3) * (4.0 - 6.0 * c13 + 7.0 * c14)) / ((2.0 - c14) * (2.0 * c1 - c1 * c1 + c3 * c3))
    return term1 - term2


def alpha2_c13_zero(c2, c14):
    return c14 * (c14 + 2.0 * c2 * c14 - c2) / (c2 * (2.0 - c14))


def speeds(c1, c2, c3, c4):
    c13 = c1 + c3
    c14 = c1 + c4
    c123 = c1 + c2 + c3
    cminus = c1 - c3
    cS2 = c123 * (2.0 - c14) / (c14 * (1.0 - c13) * (2.0 + c13 + 3.0 * c2))
    cV2 = (2.0 * c1 - c13 * cminus) / (2.0 * c14 * (1.0 - c13))
    cT2 = 1.0 / (1.0 - c13)
    return cS2, cV2, cT2


def aether_from_reduced(c1, c2, c14, c13=0.0):
    c3 = c13 - c1
    c4 = c14 - c1
    return c1, c2, c3, c4


def solve_alpha2_c2(c14, target):
    """Solve alpha2_c13_zero(c2, c14) = target for c2 (linear in c2)."""
    # target * c2 * (2 - c14) = c14^2 + 2 c2 c14^2 - c2 c14
    # c2 [ target (2 - c14) - 2 c14^2 + c14 ] = c14^2
    den = target * (2.0 - c14) - 2.0 * c14 * c14 + c14
    return c14 * c14 / den


def surviving_region():
    out = {}
    # GW170817 window on c13
    out["c13_upper"] = c13_from_cT(CT_MAX)     # c_T > 1 -> c13 > 0
    out["c13_lower"] = c13_from_cT(CT_MIN)     # c_T < 1 -> c13 < 0
    # c14 from alpha1 ~ -4 c14 and c_V^2 = c1/c14 >= 1
    out["c14_max_alpha1"] = ALPHA1_MAX / 4.0
    out["c14_max_vector"] = 2.5e-5             # Oost et al. Eq. (3.13) with |alpha1| <= 1e-4
    # BBN band for c2 (small c14)
    out["c2_bbn_min"] = -2.0 / 27.0
    out["c2_bbn_max"] = 2.0 / 21.0
    # scalar Cherenkov limit c2 ~< 0.095
    out["c2_scalar_max"] = 0.095
    # exact upper c2 from c_S^2 >= 1 at c14 -> 0: c2 (2) / (c14 (2 + 3 c2)) ... use limit c2/(c14)...
    # alpha2 bounds in the (c2, c14) plane (c13 = 0), Oost et al. Eq. (3.23)
    out["branch1_c14_max"] = 2.0e-7
    out["branch2_c14_min"] = 2.0e-6
    out["branch2_c14_max"] = 2.5e-5
    # c2 at which alpha2 = +|alpha2|max and alpha2 = -|alpha2|max, for representative c14
    for c14 in (1.0e-7, 2.0e-6, 1.0e-5, 2.5e-5):
        tag = f"{c14:.1e}"
        out[f"c2_alpha2_plus_at_c14_{tag}"] = solve_alpha2_c2(c14, +ALPHA2_SS_MAX)
        out[f"c2_alpha2_minus_at_c14_{tag}"] = solve_alpha2_c2(c14, -ALPHA2_SS_MAX)
        out[f"c2_alpha2_zero_at_c14_{tag}"] = c14 / (1.0 - 2.0 * c14)
    for c14 in (1.0e-5, 2.5e-5):
        tag = f"{c14:.1e}"
        lo = max(c14, solve_alpha2_c2(c14, +ALPHA2_SS_MAX))
        hi = solve_alpha2_c2(c14, -ALPHA2_SS_MAX)
        out[f"branch2_width_c2_{tag}"] = hi - lo
        out[f"branch2_relwidth_c2_{tag}"] = (hi - lo) / c14
    # illustrative strong-field level |alpha2| <= 1e-9: alpha2 -> -c14/2 for c2 >> c14
    out["strong_branch1_c14_max"] = 2.0 * ALPHA2_STRONG_MAX
    return out


def consistency_checks():
    checks = {}
    # alpha2 forms agree
    worst = 0.0
    for (c1, c2, c3, c4) in [(0.01, 0.02, -0.01, -0.00999), (0.3, 0.1, -0.2, -0.25),
                             (0.05, 0.004, -0.05, -0.04999), (-0.1, 0.05, 0.1, 0.1)]:
        a = alpha2(c1, c2, c3, c4)
        b = alpha2_fj(c1, c2, c3, c4)
        worst = max(worst, abs(a - b) / max(abs(a), abs(b), 1e-300))
    checks["alpha2_two_forms_max_rel"] = worst
    # c13 = 0 limit of alpha2 equals reduced expression
    worst = 0.0
    for c1, c2, c14 in [(0.01, 0.03, 1e-6), (0.2, 0.05, 1e-5), (0.001, 1e-6, 5e-7)]:
        p = aether_from_reduced(c1, c2, c14)
        a = alpha2(*p)
        b = alpha2_c13_zero(c2, c14)
        worst = max(worst, abs(a - b) / abs(b))
    checks["alpha2_c13zero_limit_max_rel"] = worst
    # alpha1 -> -4 c14 at c13 = 0
    worst = 0.0
    for c1, c2, c14 in [(0.01, 0.03, 1e-6), (0.2, 0.05, 1e-5)]:
        a = alpha1(*aether_from_reduced(c1, c2, c14))
        worst = max(worst, abs(a / (-4.0 * c14) - 1.0))
    checks["alpha1_limit_max_rel"] = worst
    # Doran speed = beta * R / rho
    worst = 0.0
    for a in (0.67, 0.99):
        for r in (0.5, 1.0, 1.7, 3.0, 10.0):
            for th in (0.0, 0.7, math.pi / 2):
                R = math.sqrt(r * r + a * a)
                rho = math.sqrt(r * r + a * a * math.cos(th) ** 2)
                worst = max(worst, abs(v_doran(r, a, th) - beta_hl(r, a) * R / rho) / v_doran(r, a, th))
    checks["doran_vs_hl_relation_max_rel"] = worst
    # twist integral vs direct large-radius quadrature check (a = 0 limit and scaling)
    return checks


def representative_points():
    pts = [
        ("branch (i)", 0.005, 1.0e-7),
        ("branch (i)", 0.05, 1.0e-7),
        ("branch (ii)", 1.0e-5 + 1.0e-7, 1.0e-5),
        ("excluded: c2 << c14", 1.0e-6, 1.0e-5),
    ]
    rows = []
    for label, c2, c14 in pts:
        c1 = 0.5 * (c14 + 1.0)  # any c1 >= c14 keeps c_V^2 = c1/c14 >= 1; choose moderate c1
        c1 = max(c1, 2.0 * c14)
        p = aether_from_reduced(c1, c2, c14)
        cS2, cV2, cT2 = speeds(*p)
        rows.append((label, c1, c2, c14, alpha1(*p), alpha2(*p), math.sqrt(cS2), math.sqrt(cV2), math.sqrt(cT2)))
    return rows


def collect():
    res = {}
    for m, a in CASES:
        res[(m, a)] = kerr_case(m, a)
    res["region"] = surviving_region()
    res["checks"] = consistency_checks()
    res["points"] = representative_points()
    return res


def flat_results(res):
    flat = {}
    for m, a in CASES:
        tag = f"a{a:.2f}"
        for k, v in res[(m, a)].items():
            flat[f"{tag}.{k}"] = v
    for k, v in res["region"].items():
        flat[f"region.{k}"] = v
    for k, v in res["checks"].items():
        flat[f"check.{k}"] = v
    names = ["c1", "c2", "c14", "alpha1", "alpha2", "c_S", "c_V", "c_T"]
    for i, row in enumerate(res["points"]):
        for nm, v in zip(names, row[1:]):
            flat[f"point{i+1}.{nm}"] = v
    return flat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--dump", metavar="FILE", help="write key value pairs for cross-checking")
    args = ap.parse_args()
    res = collect()
    print("Spin-2 Gravitational Waves and the Rotating Kerr River Extension")
    print("Gene Eliot Gladden - December 20, 2026")
    print(f"GM_sun/c^2 = {GM_SUN_KM:.6f} km")
    for m, a in CASES:
        d = res[(m, a)]
        print(f"\nKerr river, M = {m:.0f} M_sun, a_* = {a:.2f}  (M = {d['M_km']:.4f} km)")
        print(f"  outer horizon r_+            = {d['r_plus_M']:.6f} M = {d['r_plus_km']:.4f} km")
        print(f"  inner horizon r_-            = {d['r_minus_M']:.6f} M = {d['r_minus_km']:.4f} km")
        print(f"  ergosphere equator           = 2.000000 M = {d['r_ergo_eq_km']:.4f} km")
        print(f"  ergosphere pole              = {d['r_plus_M']:.6f} M = {d['r_ergo_pole_km']:.4f} km")
        print(f"  beta(r_+) , beta(r_-)        = {d['beta_at_r_plus']:.12f} , {d['beta_at_r_minus']:.12f}")
        print(f"  Doran v/c on ergosphere (eq) = {d['v_doran_ergo_eq']:.12f}")
        print(f"  Doran v/c on ergosphere (45) = {d['v_doran_ergo_mid']:.12f}")
        print(f"  Doran v/c at r_+ equator     = {d['v_doran_rplus_eq']:.12f}")
        print(f"  Doran v/c at r_+ pole        = {d['v_doran_rplus_pole']:.12f}")
        print(f"  horizon angular velocity     = {d['omega_H']:.6f} c^3/(GM)")
        print(f"  axial twist zeta(r_+)        = {d['zeta_r_plus']:.6f}")
    rg = res["region"]
    print("\nEinstein-aether constraints")
    print(f"  GW170817 window on c13       = [{rg['c13_lower']:.4e}, {rg['c13_upper']:.4e}]")
    for k in rg:
        if k in ("c13_lower", "c13_upper"):
            continue
        print(f"  {k:29s}= {rg[k]:.6e}")
    print("\nRepresentative points: label, c1, c2, c14, alpha1, alpha2, c_S, c_V, c_T")
    for row in res["points"]:
        print("  " + " | ".join([row[0]] + [f"{x:.6e}" for x in row[1:]]))
    print("\nConsistency checks")
    for k, v in res["checks"].items():
        print(f"  {k:35s}= {v:.3e}")
    if args.dump:
        with open(args.dump, "w") as fh:
            for k, v in flat_results(res).items():
                fh.write(f"{k} {v:.17g}\n")
    if args.plot:
        make_figure(res)


def make_figure(res):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    here = os.path.dirname(os.path.abspath(__file__))
    outdir = os.path.join(here, "figures")
    os.makedirs(outdir, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 10.4), dpi=170)
    fig.suptitle("Spin-2 Gravitational Waves and the Rotating Kerr River Extension",
                 fontsize=14, fontweight="bold", color="#0f172a")

    # Panel 1: meridional cross-section, a_* = 0.67 (left half) and 0.99 (right half)
    ax = axes[0, 0]
    n = 500
    xs = np.linspace(-3.2, 3.2, n)
    zs = np.linspace(-3.2, 3.2, n)
    X, Z = np.meshgrid(xs, zs)
    Rsph = np.sqrt(X ** 2 + Z ** 2)
    for side, a in (("left", A_REM), ("right", A_EXT)):
        # oblate spheroidal radius from x^2/(r^2+a^2) + z^2/r^2 = 1
        rho2 = X ** 2 + Z ** 2 - a * a
        r2 = 0.5 * (rho2 + np.sqrt(rho2 ** 2 + 4 * a * a * Z ** 2))
        r2 = np.maximum(r2, 1e-12)
        r = np.sqrt(r2)
        costh2 = Z ** 2 / r2
        v = np.sqrt(2.0 * r / (r2 + a * a * costh2))
        mask = (X < 0) if side == "left" else (X >= 0)
        vv = np.where(mask, v, np.nan)
        rm = r_minus(a)
        inner = mask & (r < rm)
        vv = np.where(r < rm, np.nan, vv)
        pcm = ax.pcolormesh(X, Z, np.clip(vv, 0, 2.0), cmap="magma", shading="auto", vmin=0, vmax=2.0)
        th = np.linspace(0, 2 * np.pi, 721)
        for rr, col, ls, lw in ((r_plus(a), "cyan", "-", 1.6), (r_minus(a), "white", ":", 1.3)):
            xx = np.sqrt(rr ** 2 + a ** 2) * np.sin(th)
            zz = rr * np.cos(th)
            sel = (xx <= 0) if side == "left" else (xx >= 0)
            ax.plot(np.where(sel, xx, np.nan), np.where(sel, zz, np.nan), color=col, ls=ls, lw=lw)
        re = 1.0 + np.sqrt(1.0 - a * a * np.cos(th) ** 2)
        xx = np.sqrt(re ** 2 + a ** 2) * np.sin(th)
        zz = re * np.cos(th)
        sel = (xx <= 0) if side == "left" else (xx >= 0)
        ax.plot(np.where(sel, xx, np.nan), np.where(sel, zz, np.nan), color="#22c55e", ls="--", lw=1.6)
        ax.contourf(X, Z, np.where(inner, 1.0, 0.0), levels=[0.5, 1.5], colors=["#f8fafc"])
    ax.axvline(0, color="white", lw=0.6, alpha=0.6)
    ax.plot([-A_REM, A_REM], [0, 0], color="#334155", lw=2.2, solid_capstyle="butt")
    ax.text(-0.62, -0.36, "ring", color="#334155", fontsize=7)
    ax.text(0.20, -0.78, "r < r-\n(inner\nregion)", color="#334155", fontsize=7.2, ha="left")
    ax.text(-3.05, 3.05, "a* = 0.67\n(GW150914 remnant)", color="white", fontsize=9, va="top", fontweight="bold")
    ax.text(3.05, 3.05, "a* = 0.99\n(near-extremal)", color="white", fontsize=9, va="top", ha="right", fontweight="bold")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color="cyan", lw=1.6, label="outer horizon r+  (beta = 1)"),
               Line2D([], [], color="#94a3b8", lw=1.6, ls=":", label="inner horizon r-  (beta = 1)"),
               Line2D([], [], color="#22c55e", lw=1.6, ls="--", label="ergosphere (Doran v = c)")]
    ax.legend(handles=handles, loc="lower left", fontsize=7.4, framealpha=0.85)
    cb = fig.colorbar(pcm, ax=ax, fraction=0.046, pad=0.02)
    cb.set_label("Doran river speed v(r, theta) / c  (clipped at 2)")
    ax.set_xlabel("x / M   (equatorial plane)")
    ax.set_ylabel("z / M   (spin axis)")
    ax.set_aspect("equal")
    ax.set_xlim(-3.2, 3.2)
    ax.set_ylim(-3.2, 3.2)
    ax.set_title("1. Doran-Kerr River Speed and Ergosphere Cross-Section", color="#1e3a8a", fontweight="bold")

    # Panel 2: horizons and ergosphere vs a_*
    ax = axes[0, 1]
    aa = np.linspace(0, 0.9999, 600)
    ax.plot(aa, [r_plus(a) for a in aa], color="#0284c7", lw=2, label="outer horizon r+")
    ax.plot(aa, [r_minus(a) for a in aa], color="#0284c7", lw=2, ls=":", label="inner horizon r-")
    ax.plot(aa, [2.0 for a in aa], color="#16a34a", lw=2, ls="--", label="ergosphere, equator (2M)")
    ax.plot(aa, [r_ergo(a, math.pi / 4) for a in aa], color="#65a30d", lw=1.6, ls="-.", label="ergosphere, theta = 45 deg")
    for a, col in ((A_REM, "#b91c1c"), (A_EXT, "#7c3aed")):
        ax.axvline(a, color=col, lw=1, alpha=0.7)
        ax.plot([a], [r_plus(a)], "o", color=col, ms=5)
        ax.annotate(f"a* = {a:.2f}\nr+ = {r_plus(a):.4f} M\nr- = {r_minus(a):.4f} M",
                    xy=(a, r_plus(a)), xytext=(0.30, 0.62) if a < 0.9 else (0.30, 1.12),
                    fontsize=8, color=col, arrowprops=dict(arrowstyle="->", color=col, lw=0.8))
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 2.15)
    ax.set_xlabel("dimensionless spin a* = a / M")
    ax.set_ylabel("Boyer-Lindquist radius / M")
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(alpha=0.3)
    ax.set_title("2. Kerr Horizons and Ergosphere vs Spin", color="#1e3a8a", fontweight="bold")

    # Panel 3: surviving parameter space in the (c14, c2) plane
    ax = axes[1, 0]
    c14 = np.logspace(-9.5, np.log10(4e-5), 700)
    c2 = np.logspace(-9.5, np.log10(0.3), 700)
    C14, C2 = np.meshgrid(c14, c2)
    A2 = alpha2_c13_zero(C2, C14)
    ok = (np.abs(A2) <= ALPHA2_SS_MAX) & (C2 >= C14) & (C2 <= 0.095) & (C14 <= 2.5e-5)
    ax.pcolormesh(C14, C2, np.where(ok, 1.0, np.nan), cmap=matplotlib.colors.ListedColormap(["#86efac"]), shading="nearest", alpha=0.85)
    strong = (np.abs(A2) <= ALPHA2_STRONG_MAX) & (C2 >= C14) & (C2 <= 0.095) & (C14 <= 2.5e-5)
    ax.pcolormesh(C14, C2, np.where(strong, 1.0, np.nan), cmap=matplotlib.colors.ListedColormap(["#15803d"]), shading="nearest", alpha=0.6)
    ax.contour(C14, C2, A2, levels=[-1e-7, 1e-7], colors=["#166534"], linewidths=1.0)
    ax.plot(c14, c14, color="#1d4ed8", lw=1.4, ls="--", label="c2 = c14  (spin-0 speed c_S = c)")
    ax.axhline(0.095, color="#b45309", lw=1.4, ls="-.", label="c2 = 0.095  (scalar Cherenkov limit)")
    ax.axvline(2.5e-5, color="#b91c1c", lw=1.4, ls=":", label="c14 = 2.5e-5  (|alpha1| <= 1e-4)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(c14[0], c14[-1])
    ax.set_ylim(c2[0], c2[-1])
    ax.set_xlabel("c14 = c1 + c4")
    ax.set_ylabel("c2")
    hs, ls_ = ax.get_legend_handles_labels()
    hs += [Patch(facecolor="#86efac", label="survives |alpha2| <= 1e-7 (solar system)"),
           Patch(facecolor="#15803d", alpha=0.55, label="also |alpha2| <= 1e-9 (illustrative)")]
    ax.legend(handles=hs, loc="lower right", fontsize=7.2)
    ax.text(2e-9, 3e-9 * 3, "GW170817: |c13| <= 1e-15\n(applies to every point)", fontsize=8,
            color="#0f172a", bbox=dict(facecolor="white", alpha=0.8, edgecolor="#94a3b8"))
    ax.set_title("3. Einstein-Aether Surviving Region (c13 = 0 slice)", color="#1e3a8a", fontweight="bold")

    # Panel 4: mode speeds
    ax = axes[1, 1]
    x = np.linspace(-6e-15, 6e-15, 400)
    ax.plot(x / 1e-15, [cT_minus_1(xx) / 1e-15 for xx in x], color="#7c3aed", lw=2,
            label="(c_T/c - 1) vs c13   [left axis, units 1e-15]")
    ax.axhspan((CT_MIN - 1) / 1e-15, (CT_MAX - 1) / 1e-15, color="#ddd6fe", alpha=0.7,
               label="GW170817 window")
    ax.set_xlabel("c13 = c1 + c3   (units of 1e-15)")
    ax.set_ylabel("spin-2 speed deviation (c_T/c - 1)   (units of 1e-15)", color="#6d28d9")
    ax.set_ylim(-6, 6)
    ax.grid(alpha=0.3)
    ax2 = ax.twinx()
    c14r = 1.0e-7
    ratio = np.logspace(0, 6, 400)   # c2 / c14
    cS = np.sqrt(ratio * (2.0 - c14r) / (2.0 + 3.0 * c14r * ratio))
    ax2.plot(np.interp(np.log10(ratio), [0, 6], [-6, 6]), cS, color="#ea580c", lw=2,
             label="spin-0 speed c_S / c; c2/c14 = 1 ... 1e6 left to right (c14 = 1e-7)")
    ax2.axhline(1.0, color="#ea580c", lw=0.8, ls=":")
    for c1_over_c14, col in ((1.0, "#0891b2"), (4.0, "#0e7490")):
        ax2.axhline(math.sqrt(c1_over_c14), color=col, lw=1.4, ls="--",
                    label=f"spin-1 speed c_V / c = sqrt(c1/c14), c1/c14 = {c1_over_c14:.0f}")
    ax2.set_yscale("log")
    ax2.set_ylabel("spin-0 and spin-1 mode speeds / c", color="#9a3412")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.2)
    ax.set_title("4. Spin-2, Spin-0 and Spin-1 Mode Speeds", color="#1e3a8a", fontweight="bold", pad=6)

    fig.text(0.5, 0.005, "Gene Eliot Gladden  |  December 20, 2026", ha="center", fontsize=8.5, color="#475569")
    fig.tight_layout(rect=(0, 0.015, 1, 0.965))
    path = os.path.join(outdir, "figure_9_spin2_kerr_extension.png")
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)


if __name__ == "__main__":
    main()
