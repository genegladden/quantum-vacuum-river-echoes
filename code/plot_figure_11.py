"""
Publication Figure 11: Exact Kerr Sasaki-Nakamura Barrier & 12-Event Bayesian Echo Analysis
Author: Gene Eliot Gladden
Date:   December 21, 2026
"""

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_FIG_DIR = os.path.join(os.path.dirname(BASE_DIR), "figures")


def locate_summary():
    """Kerr/Bayesian summary: repository name first, then the name written by kerr_sn_bayesian_echo.py."""
    for name in ("kerr_bayes_results_summary.json", "results_summary.json"):
        path = os.path.join(BASE_DIR, name)
        if os.path.isfile(path):
            with open(path) as f:
                data = json.load(f)
            if "bayesian_results" in data:
                return data
    raise SystemExit("ERROR: kerr_bayes_results_summary.json not found in " + BASE_DIR)


S = locate_summary()
npz_path = os.path.join(BASE_DIR, "plot_data.npz")
if not os.path.isfile(npz_path):
    raise SystemExit("ERROR: " + npz_path + " not found. Run kerr_sn_bayesian_echo.py first.")
D = np.load(npz_path)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.0,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.4), dpi=300)
fig.subplots_adjust(left=0.065, right=0.925, top=0.91, bottom=0.08, wspace=0.34, hspace=0.33)

fig.suptitle(
    "Exact Kerr Teukolsky / Sasaki–Nakamura (l=2, m=2) Barrier & 12-Event GWTC-1/2.1/3 Bayesian Echo Analysis",
    fontsize=12.5, fontweight="bold", y=0.965, color="#111827"
)

# ================= PANEL A =================
ax = axes[0, 0]
w = D["w_plot"]
ax.axhspan(1.0, 1.72, color="#FEF3C7", alpha=0.55, zorder=0)
ax.axhline(1.0, color="#6B7280", ls="--", lw=1.0, zorder=1)

ax.plot(w, D["Rsq_a0"], color="#1F2937", lw=2.0, ls="--", label=r"Schwarzschild RW ($a_* = 0$)")
ax.plot(w, D["Rsq_a067"], color="#2563EB", lw=2.1, label=r"Kerr SN ($a_* = 0.67$, GW150914)")
ax.plot(w, D["Rsq_a090"], color="#059669", lw=2.1, label=r"Kerr SN ($a_* = 0.90$)")
ax.plot(w, D["Rsq_a099"], color="#DC2626", lw=2.3, label=r"Kerr SN ($a_* = 0.99$, peak $+55.4\%$)")

# Mark GW150914 QNM
ax.axvline(0.5227, color="#2563EB", ls=":", lw=1.2, alpha=0.8)
ax.annotate(
    "GW150914 QNM\n($M\\omega=0.523$)\nRW: $|R|^2=0.008$\nKerr: $|R|^2=0.497$",
    xy=(0.5227, 0.497), xytext=(0.14, 0.25),
    fontsize=7.6, color="#1E3A8A",
    bbox=dict(boxstyle="round,pad=0.3", fc="#EFF6FF", ec="#93C5FD", lw=0.8),
    arrowprops=dict(arrowstyle="->", color="#2563EB", lw=1.0)
)
ax.text(0.08, 1.56, "Superradiant Regime ($|R_{\\mathrm{BH}}|^2 > 1$, $\\omega < m\\Omega_H$)",
        fontsize=8.0, fontweight="bold", color="#92400E")

ax.set_xlim(0.05, 1.25)
ax.set_ylim(0.0, 1.70)
ax.set_xlabel(r"Dimensionless Frequency $M\omega$")
ax.set_ylabel(r"Energy Reflection Coefficient $|R_{\mathrm{BH}}^{\mathrm{Kerr}}|^2$")
ax.set_title("A. Exact Kerr Sasaki–Nakamura Barrier & Superradiance")
ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.36), frameon=True, framealpha=0.94, edgecolor="#E5E7EB")
ax.grid(True, alpha=0.22)

# ================= PANEL B =================
ax = axes[0, 1]
evs = S["events_12"]
short_names = [e["name"].replace("_", "\n") if len(e["name"]) > 10 else e["name"] for e in evs]
# Even cleaner short labels
lbls = []
for e in evs:
    nm = e["name"]
    if nm == "GW190521_074359":
        lbls.append("GW190521a")
    elif "_" in nm:
        lbls.append(nm.split("_")[0])
    else:
        lbls.append(nm)

x_idx = np.arange(len(evs))
a1_rw = np.array([e["a1_a0_boltz_schw"] for e in evs])
a1_kr = np.array([e["a1_a0_boltz_kerr"] for e in evs])
g_rw = np.array([e["cav_gain_schw"] for e in evs])
g_kr = np.array([e["cav_gain_kerr"] for e in evs])

w_bar = 0.36
b1 = ax.bar(x_idx - w_bar/2, a1_rw, width=w_bar, color="#93C5FD", edgecolor="#1D4ED8", lw=0.8, label=r"Schwarzschild RW $A_1/A_0$ (Boltzmann)")
b2 = ax.bar(x_idx + w_bar/2, a1_kr, width=w_bar, color="#1D4ED8", edgecolor="#1E3A8A", lw=0.8, label=r"Exact Kerr SN $A_1/A_0$ (Boltzmann)")

ax2 = ax.twinx()
ax2.spines["top"].set_visible(False)
ax2.plot(x_idx, g_kr, "o-", color="#DC2626", lw=1.6, ms=4.5, label=r"Kerr Cavity Gain $|R_{\mathrm{BH}}^{\mathrm{Kerr}} R_H|$")
ax2.plot(x_idx, g_rw, "s--", color="#F59E0B", lw=1.3, ms=4.0, label=r"RW Cavity Gain $|R_{\mathrm{BH}}^{\mathrm{RW}} R_H|$")
ax2.set_ylabel(r"Cavity Bounce Gain $|R_{\mathrm{BH}} R_H|$ at $\omega_{\mathrm{QNM}}$", color="#991B1B")
ax2.tick_params(axis="y", colors="#991B1B")
ax2.set_ylim(0.0, 0.22)

ax.set_xticks(x_idx)
ax.set_xticklabels(lbls, rotation=38, ha="right", fontsize=7.6)
ax.set_ylabel(r"Predicted First-Echo Ratio $A_1 / A_0$", color="#1E3A8A")
ax.set_ylim(0.0, 0.25)
ax.set_title("B. 12 GWTC-1/2.1/3 Remnants: RW vs. Exact Kerr SN")
ax.grid(True, axis="y", alpha=0.22)

# Combined legend
h1, l1 = ax.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.3, frameon=True, framealpha=0.92, edgecolor="#E5E7EB")

# ================= PANEL C =================
ax = axes[1, 0]
rh = D["rh_grid"]
B = S["bayesian_results"]
ax.plot(rh, D["post_rh_pl"], color="#1D4ED8", lw=2.2,
        label=f"12-Event Planck ($|R_H|_{{90}} < {B['rh_uni_90_pl']:.3f}$, $\\ln\\mathcal{{B}}={B['lnB_uni_pl']:+.2f}$)")
ax.plot(rh, D["post_rh_lh"], color="#059669", lw=2.0,
        label=f"12-Event LHAASO ($|R_H|_{{90}} < {B['rh_uni_90_lh']:.3f}$, $\\ln\\mathcal{{B}}={B['lnB_uni_lh']:+.2f}$)")
ax.plot(rh, D["post_rh_bl"], color="#7C3AED", lw=2.0,
        label=f"12-Event Blind ($|R_H|_{{90}} < {B['rh_uni_90_blind']:.3f}$, $\\ln\\mathcal{{B}}={B['lnB_uni_blind']:+.2f}$)")
ax.plot(rh, D["post_rh_150914_pl"], color="#6B7280", lw=1.6, ls="--",
        label=f"GW150914 Only ($|R_H|_{{90}} < {B['rh_uni_90_gw150914_pl']:.3f}$)")

ax.fill_between(rh, 0, D["post_rh_pl"], where=(rh <= B["rh_uni_90_pl"]), color="#BFDBFE", alpha=0.45)
ax.axvline(B["rh_uni_90_pl"], color="#1D4ED8", ls=":", lw=1.3)
ax.axvline(B["rh_uni_90_blind"], color="#7C3AED", ls=":", lw=1.3)

ax.set_xlim(0.0, 0.70)
ax.set_ylim(0.0, max(D["post_rh_pl"]) * 1.38)
ax.set_xlabel(r"Universal Horizon Reflectivity $|R_H|$ (Exact Kerr SN Barrier)")
ax.set_ylabel(r"Posterior Density $p(|R_H| \mid d)$")
ax.set_title("C. 12-Event Bayesian Posterior on $|R_H|$ & Kerr–Boltzmann $\\alpha_{\\mathrm{Boltz}}$")
ax.legend(loc="upper right", fontsize=7.4, frameon=True, framealpha=0.92, edgecolor="#E5E7EB")
ax.grid(True, alpha=0.22)

# Inset: Kerr-Boltzmann alpha_Boltz posterior
ax_in = inset_axes(ax, width="43%", height="42%", loc="center right", borderpad=1.2)
ag = D["alpha_grid"]
ax_in.plot(ag, D["post_a_pl"], color="#1D4ED8", lw=1.5, label=f"12-ev Pl (<{B['alpha_boltz_90_pl']:.2f})")
ax_in.plot(ag, D["post_a_bl"], color="#7C3AED", lw=1.3, label=f"12-ev Bl (<{B['alpha_boltz_90_blind']:.2f})")
ax_in.plot(ag, D["post_a_150914_pl"], color="#6B7280", lw=1.2, ls="--", label="GW150914")
ax_in.axvline(1.0, color="#DC2626", ls=":", lw=1.1)
ax_in.set_xlim(0.0, 4.5)
ax_in.set_xlabel(r"$\alpha_{\mathrm{Boltz}}$", fontsize=7.5, labelpad=1)
ax_in.set_ylabel(r"$p(\alpha \mid d)$", fontsize=7.5, labelpad=1)
ax_in.set_title(r"Kerr–Boltzmann $\alpha_{\mathrm{Boltz}}$", fontsize=7.8, fontweight="bold", pad=2)
ax_in.tick_params(labelsize=6.8)
ax_in.legend(loc="upper right", fontsize=6.2, frameon=False)
ax_in.grid(True, alpha=0.2)

# ================= PANEL D =================
ax = axes[1, 1]
xg = D["x_grid"]
logL_rx = D["logL_u_rx"]  # shape (401, 301)
mask_r = rh <= 0.60
rh_sub = rh[mask_r]
Z = logL_rx[mask_r, :]

# Clip floor for clean visualization of log-likelihood ratio ln L(|R_H|, x)
Z_clip = np.clip(Z, -12.0, np.max(Z))
im = ax.pcolormesh(xg, rh_sub, Z_clip, shading="auto", cmap="RdYlBu_r", vmin=-10.0, vmax=2.5)
cbar = fig.colorbar(im, ax=ax, pad=0.02, fraction=0.046)
cbar.set_label(r"12-Event $\ln\mathcal{L}(|R_H|, x)$ vs. Pure GR", fontsize=8.5)

# 68% and 90% 2D credible contours
P2 = np.exp(Z - np.max(Z))
P2 /= np.sum(P2)
p_flat = np.sort(P2.ravel())[::-1]
cdf_flat = np.cumsum(p_flat)
lev90 = p_flat[np.searchsorted(cdf_flat, 0.90)]
lev68 = p_flat[np.searchsorted(cdf_flat, 0.68)]
cs = ax.contour(xg, rh_sub, P2, levels=[lev90, lev68], colors=["#111827", "#111827"],
                linestyles=["--", "-"], linewidths=[1.3, 1.5])
ax.axvline(1.0, color="#111827", ls=":", lw=1.1, alpha=0.8)
ax.text(0.985, 0.535, "Planck\n($x=1$)", fontsize=7.4, color="#111827", fontweight="bold", ha="right", bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#9CA3AF", alpha=0.9))

ax.set_xlim(0.70, 1.30)
ax.set_ylim(0.0, 0.60)
ax.set_xlabel(r"Dimensionless Echo Delay $x = \Delta t / \Delta t_{\mathrm{Pl}}$")
ax.set_ylabel(r"Universal Horizon Reflectivity $|R_H|$")
ax.set_title("D. 2D Log-Likelihood Surface $(|R_H|, x)$ & Effective $T_{\\mathrm{eff}}/T_H$")

# Inset: Effective quantum-horizon temperature T_eff / T_H posterior
ax_t = inset_axes(ax, width="45%", height="42%", loc="upper right", borderpad=0.9)
ax_t.patch.set_alpha(0.96)
tg = D["t_grid"]
ax_t.set_facecolor("white")
ax_t.plot(tg, D["post_t_pl"], color="#1D4ED8", lw=1.5, label=f"Pl (<{B['teff_over_th_90_pl']:.2f})")
ax_t.plot(tg, D["post_t_lh"], color="#059669", lw=1.3, label=f"LH (<{B['teff_over_th_90_lh']:.2f})")
ax_t.plot(tg, D["post_t_bl"], color="#7C3AED", lw=1.3, label=f"Bl (<{B['teff_over_th_90_blind']:.2f})")
ax_t.axvline(1.0, color="#DC2626", ls=":", lw=1.2)
ax_t.text(1.04, max(D["post_t_pl"]) * 0.82, "$T_{\\mathrm{eff}}=T_H$", fontsize=6.6, color="#DC2626", fontweight="bold")
ax_t.set_xlim(0.0, 2.5)
ax_t.set_xlabel(r"$T_{\mathrm{eff}} / T_H$", fontsize=7.4, labelpad=1)
ax_t.set_ylabel(r"$p(T_{\mathrm{eff}}/T_H \mid d)$", fontsize=7.2, labelpad=1)
ax_t.text(0.97, 0.94, r"$T_{\mathrm{eff}}/T_H$ Posterior", transform=ax_t.transAxes, ha="right", va="top", fontsize=7.4, fontweight="bold", color="#111827")
ax_t.tick_params(labelsize=6.6)
ax_t.legend(loc="center right", fontsize=6.0, frameon=False)
ax_t.grid(True, alpha=0.2)

fig.text(
    0.065, 0.015,
    "Gene Eliot Gladden (December 21, 2026)  |  Official 4 kHz GWOSC H1+L1 Strain (N = 12 BBH Mergers, GWTC-1/2.1/3)  |  Python 3 & GNU Octave 9.4.0 Parity: 6.23e-12",
    fontsize=8.0, color="#4B5563"
)

out_dir = REPO_FIG_DIR if os.path.isdir(REPO_FIG_DIR) else os.path.join(BASE_DIR, "figures")
os.makedirs(out_dir, exist_ok=True)
out_path = os.path.join(out_dir, "figure_11_kerr_teukolsky_bayesian.png")
fig.savefig(out_path, dpi=300)
plt.close(fig)
print("Saved:", out_path)
