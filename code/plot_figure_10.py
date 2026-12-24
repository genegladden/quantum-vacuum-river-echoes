"""
Generate Figure 10: GWTC-1/2.1/3 Multi-Event Coherent Echo Stack Dashboard
Author: Gene Eliot Gladden
Date:   December 21, 2026
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_FIG_DIR = os.path.join(os.path.dirname(BASE_DIR), "figures")


def locate_summary():
    """GWTC-3 stack summary: repository name first, then the name written by gwtc3_echo_stack.py."""
    for name in ("gwtc3_results_summary.json", "results_summary.json"):
        path = os.path.join(BASE_DIR, name)
        if os.path.isfile(path):
            with open(path) as f:
                data = json.load(f)
            if "events_included" in data and "injections" in data:
                return data
    raise SystemExit("ERROR: gwtc3_results_summary.json not found in " + BASE_DIR)


res = locate_summary()

npz_path = os.path.join(BASE_DIR, "data", "stack_plot_data.npz")
if not os.path.isfile(npz_path):
    raise SystemExit("ERROR: " + npz_path + " not found. Run gwtc3_echo_stack.py first.")
arr = np.load(npz_path)
x_grid = arr["x_grid"]
s_on = arr["s_boltz_opt_on"]
s_med = arr["s_boltz_opt_bg_med"]
s_95 = arr["s_boltz_opt_bg_95"]
s_99 = arr["s_boltz_opt_bg_99"]
s_bg_pl = arr["s_boltz_opt_bg_pl"]
s_bg_max = arr["s_boltz_opt_bg_max"]

evs = res["events_included"]
inj_b = res["injections"]["boltz_opt"]
inj_b_unw = res["injections"]["boltz_unw"]
inj_gw15_b = res["injections"]["gw150914_boltz"]
inj_d = res["injections"]["disp_opt"]
inj_gw15_d = res["injections"]["gw150914_disp"]
st_b = res["stacks"]["boltz_opt"]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.alpha": 0.25,
})

fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=300)
fig.patch.set_facecolor("white")

# Panel A: Per-event ringdown SNR & Optimal Weight
ax = axes[0, 0]
names = [e["name"].replace("_", "\n") if len(e["name"]) > 10 else e["name"] for e in evs]
short_names = [e["name"].split("_")[0] + ("*" if "_" in e["name"] and e["name"].startswith("GW190521_") else "") for e in evs]
y_pos = np.arange(len(evs))
rho0_vals = [e["rho_ring_0"] for e in evs]
w_vals = [e["w_opt_boltz"] for e in evs]
a1a0_vals = [e["a1_a0_boltz"] for e in evs]

bars = ax.barh(y_pos, rho0_vals, height=0.62, color="#1f4e79", alpha=0.88, label="Coherent Ringdown SNR $\\rho_0$")
ax.set_yticks(y_pos)
ax.set_yticklabels(short_names, fontsize=8.5)
ax.invert_yaxis()
ax.set_xlabel("Coherent H1+L1 Ringdown SNR $\\rho_0$ (at $t_m + 3\\,\\mathrm{ms}$)")
ax.set_title("A. 12 GWTC-1/2.1/3 BBH Mergers: Ringdown Recovery & Weights")
ax.set_xlim(0, 16.0)
ax.grid(axis="x")
for i, (r0, w, a1) in enumerate(zip(rho0_vals, w_vals, a1a0_vals)):
    ax.text(r0 + 0.18, i, f"$\\rho_0={r0:.1f}$  ($w={w:.2f}$, $A_1/A_0={a1:.3f}$)", va="center", fontsize=7.5, color="#1a2634")

# Panel B: Stacked Coherent Echo Statistic vs Dimensionless Scaled Delay
ax = axes[0, 1]
ax.fill_between(x_grid, s_med, s_95, color="#b0c4de", alpha=0.40, label="Real-Noise 50%–95% Band")
ax.fill_between(x_grid, s_95, s_99, color="#f4c2c2", alpha=0.35, label="Real-Noise 95%–99% Band")
ax.plot(x_grid, s_med, color="#556b82", ls="--", lw=1.1, label="Off-Source Median")
ax.plot(x_grid, s_on, color="#0d3b66", lw=1.6, label="Observed 12-Event Stack $S_{\\mathrm{opt}}(x)$")
ax.axvline(1.0, color="#c0392b", ls=":", lw=1.4, label=f"Planck Scale ($x=1.00$, $p={st_b['p_pl']:.2f}$)")
ax.axvline(0.821, color="#2e7d32", ls="-.", lw=1.3, label=f"LHAASO Scale ($x\\approx 0.82$, $p={st_b['p_lh']:.2f}$)")
ax.scatter([st_b["x_on_max"]], [st_b["s_on_max"]], color="#d35400", s=45, zorder=5,
           label=f"Blind Max ($S={st_b['s_on_max']:.1f}$, $p={st_b['p_blind']:.2f}$)")
ax.set_xlabel("Dimensionless Echo Delay $x = \\Delta t / \\Delta t_{\\mathrm{Pl},i}$")
ax.set_ylabel("Optimal-Weighted Quadrature Stack $S_{\\mathrm{opt}}(x)$")
ax.set_title("B. Coherent 12-Event Boltzmann Stack vs. Real LIGO Noise")
ax.set_xlim(0.70, 1.30)
ax.set_ylim(0, max(np.max(s_99) * 1.25, 78))
ax.legend(fontsize=7.6, loc="upper right", frameon=True, framealpha=0.92)
ax.grid(True)

# Panel C: Empirical Off-Source Background Distribution (N_bg = 500)
ax = axes[1, 0]
bins_pl = np.linspace(0, 120, 36)
bins_bl = np.linspace(0, 120, 36)
n_gl_bl = int(np.sum(s_bg_max > 120))
ax.hist(s_bg_pl[s_bg_pl <= 120], bins=bins_pl, density=True, color="#3b7ea1", alpha=0.58, edgecolor="white",
        label=f"Off-Source Fixed $x=1$ ($N_{{\\mathrm{{bg}}}}=500$)")
ax.hist(s_bg_max[s_bg_max <= 120], bins=bins_bl, density=True, color="#e07a5f", alpha=0.48, edgecolor="white",
        label=f"Off-Source Blind Max ({n_gl_bl} glitch trials >120)")
ax.set_xlim(0, 120)
ax.axvline(st_b["s_on_pl"], color="#0d3b66", lw=2.0, ls="-",
           label=f"Observed Planck $S={st_b['s_on_pl']:.1f}$ ($p={st_b['p_pl']:.3f}$)")
ax.axvline(st_b["s_on_max"], color="#a93226", lw=2.0, ls="--",
           label=f"Observed Blind Max $S={st_b['s_on_max']:.1f}$ ($p={st_b['p_blind']:.3f}$)")
ax.set_xlabel("Stacked Quadrature Statistic $S_{\\mathrm{opt}}$")
ax.set_ylabel("Empirical Probability Density")
ax.set_title("C. Empirical Off-Source Real-Noise Distributions")
ax.legend(fontsize=7.8, loc="upper right", frameon=True, framealpha=0.92)
ax.grid(True)

# Panel D: Real-Noise Injection-Calibrated 90% CL Upper Limits
ax = axes[1, 1]
a_b = np.array(inj_b["alpha_grid"])
ax.plot(a_b, np.array(inj_b["eff_pl"]) * 100, color="#0d3b66", lw=2.0,
        label=f"12-Event Boltzmann (Planck): $\\alpha_{{90}} < {inj_b['ul90_pl']:.2f}$")
ax.plot(a_b, np.array(inj_b["eff_blind"]) * 100, color="#2980b9", lw=1.7, ls="--",
        label=f"12-Event Boltzmann (Blind): $\\alpha_{{90}} < {inj_b['ul90_blind']:.2f}$")
a_gw = np.array(inj_gw15_b["alpha_grid"])
ax.plot(a_gw, np.array(inj_gw15_b["eff_pl"]) * 100, color="#7f8c8d", lw=1.6, ls=":",
        label=f"Single GW150914 Boltzmann (Planck): $\\alpha_{{90}} < {inj_gw15_b['ul90_pl']:.2f}$")
a_d = np.array(inj_d["alpha_grid"])
ax.plot(a_d, np.array(inj_d["eff_pl"]) * 100, color="#c0392b", lw=2.0,
        label=f"12-Event Lossless Core (Planck): $\\alpha_{{90}} < {inj_d['ul90_pl']:.2f}$")
ax.axhline(90.0, color="#2c3e50", ls="-.", lw=1.1, label="90% CL Exclusion Threshold")
ax.axvline(1.0, color="#27ae60", ls="-", lw=1.6, alpha=0.85, label="Exact v7 Model Prediction ($\\alpha = 1.0$)")
ax.axvspan(1.0, 2.0, color="#fadbd8", alpha=0.22)
ax.set_xlabel("Global Echo Amplitude Scale $\\alpha = (A_1/A_0) / (A_1/A_0)_{\\mathrm{model}}$")
ax.set_ylabel("Real-Noise Recovery Fraction (%)")
ax.set_title("D. Real-Noise 90% CL Upper Limits: GW150914 vs. 12-Event Stack")
ax.set_xlim(0.0, 1.80)
ax.set_ylim(0, 105)
ax.legend(fontsize=7.5, loc="lower right", frameon=True, framealpha=0.94)
ax.grid(True)

fig.suptitle(
    "Quantum Vacuum River Hypothesis (v7): GWTC-1/2.1/3 12-Event Coherent LIGO Echo Stack\n"
    "Official GWOSC 4096 Hz H1+L1 Data  |  Author: Gene Eliot Gladden  |  December 21, 2026",
    fontsize=12.0, fontweight="bold", y=0.98
)
plt.tight_layout(rect=[0, 0.01, 1, 0.935])
out_dir = REPO_FIG_DIR if os.path.isdir(REPO_FIG_DIR) else os.path.join(BASE_DIR, "figures")
os.makedirs(out_dir, exist_ok=True)
out_path = os.path.join(out_dir, "figure_10_gwtc3_echo_stack.png")
plt.savefig(out_path, dpi=300)
plt.close(fig)
print("Saved Figure 10:", out_path)
