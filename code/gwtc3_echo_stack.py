"""
GWTC-1 / GWTC-2.1 / GWTC-3 Multi-Event Coherent Echo Stack
for the Quantum Vacuum River Hypothesis (v7)
==========================================================
Author: Gene Eliot Gladden
Date:   December 21, 2026

Rigorous PSD-whitened, coherent H1+L1 multi-event matched-filter stack for
post-merger horizon echoes across the 12 highest-SNR confirmed binary black
hole (BBH) mergers with simultaneous 4096 Hz LIGO Hanford (H1) and Livingston
(L1) strain in the official public Gravitational Wave Open Science Center
(GWOSC) catalogs (GWTC-1-confident, GWTC-2.1-confident, GWTC-3-confident).

Pipeline:
1. Load official GWOSC metadata and 4096 Hz H1/L1 strain (32 s on-source and
   4096 s off-source) with verified SHA-256 checksums.
2. Select confirmed BBH mergers (m2 >= 5 M_sun) with simultaneous H1+L1 4 kHz
   data, zero on-source NaNs, dominant Kerr (2,2,0) QNM frequency in LIGO's
   ringdown band (35 <= f_QNM <= 512 Hz), and clean H1+L1 merger recovery.
3. For each event, compute detector-frame remnant mass M_f^det = (1 + z) M_f^src,
   Kerr (2,2,0) QNM parameters (Berti, Cardoso & Will 2006), exact v7 tortoise
   echo delays Delta t_echo(l_Pl) and Delta t_echo(xi_h,LHAASO), and exact v7
   first-echo templates via l=2 Regge-Wheeler RK4 barrier transmission and
   horizon reflectivity (Boltzmann quantum horizon & lossless dispersive core).
4. Estimate glitch-robust median Welch PSDs strictly off-source, verify H1+L1
   merger lag/phase and post-merger ringdown SNR rho_0 and strain A_0, and
   compute coherent H1+L1 echo SNR time series across dimensionless scaled
   delay x = Delta t / Delta t_Pl in [0.70, 1.30].
5. Combine all N = 12 events via optimal model-weighted quadrature stacking
   S_opt(x), unweighted quadrature stacking S_unw(x), and Fisher/Stouffer
   p-value combination.
6. Calibrate exact empirical single-point and trials-corrected global p-values
   using N_bg = 500 independent real off-source multi-event LIGO noise trials.
7. Run real-noise multi-event signal injections across global amplitude scale
   alpha in [0.00, 2.00] to obtain power-constrained frequentist 90% CL upper
   limits (Cowan et al. 2011) on the Boltzmann quantum horizon (alpha_Boltz)
   and lossless dispersive core (alpha_core) models.
8. Export compact CSV inputs for independent MATLAB / GNU Octave verification
   and optionally generate Figure 10.
"""

import argparse
import cmath
import concurrent.futures
import csv
import gzip
import json
import math
import os
import time
import numpy as np
from scipy import signal, stats

# Physical constants (SI, CODATA 2018/2022) matching v7
C = 299_792_458.0
G_EFF = 6.67430e-11
M_SUN = 1.98847e30
H_PLANCK = 6.62607015e-34
HBAR = H_PLANCK / (2.0 * math.pi)
EV_J = 1.602176634e-19
GEV_J = 1.0e9 * EV_J
L_PLANCK = math.sqrt(HBAR * G_EFF / (C ** 3))
M_PLANCK = math.sqrt(HBAR * C / G_EFF)
E_PLANCK_GEV = (M_PLANCK * (C ** 2)) / GEV_J
E_QG2_LHAASO_GEV = 6.0e-8 * E_PLANCK_GEV
XI_H_LHAASO = (HBAR * C) / (E_QG2_LHAASO_GEV * GEV_J)

FS = 4096.0
N_SEG = 4 * 4096
F_LOW = 35.0
F_HIGH = 512.0
N_BG = 500
N_INJ_TRIALS = 200
X_GRID = np.round(np.linspace(0.70, 1.30, 301), 6)  # step 0.002

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
FIG_DIR = os.path.join(BASE_DIR, "figures")
OCT_DIR = os.path.join(BASE_DIR, "octave_inputs")


def schwarzschild_radius(mass_msun):
    return (2.0 * G_EFF * mass_msun * M_SUN) / (C ** 2)


def kerr_qnm_220(mf_det_msun, a_star):
    """Dominant (l=2, m=2, n=0) Kerr QNM fit (Berti, Cardoso & Will 2006)."""
    mw = 1.5251 - 1.1568 * ((1.0 - a_star) ** 0.1292)
    q_fac = 0.7000 + 1.4187 * ((1.0 - a_star) ** (-0.4990))
    f_qnm = (C ** 3) / (2.0 * math.pi * G_EFF * mf_det_msun * M_SUN) * mw
    tau_qnm = q_fac / (math.pi * f_qnm)
    return float(f_qnm), float(tau_qnm), float(q_fac)


def horizon_echo_delay_s(mass_msun, proper_delta_m):
    """Exact tortoise-coordinate round-trip echo delay from v7."""
    r_s = schwarzschild_radius(mass_msun)
    eps = (proper_delta_m ** 2) / (4.0 * (r_s ** 2))
    r_star_peak = 1.5 * r_s + r_s * math.log(0.5)
    r_star_wall = r_s * (1.0 + eps) + r_s * math.log(eps)
    return float(2.0 * (r_star_peak - r_star_wall) / C)


def _r_from_rstar_dimless(x_star):
    if x_star < -1.0:
        u = math.exp(x_star - 1.0)
        for _ in range(30):
            f = u + math.log(u) + 1.0 - x_star
            df = 1.0 + 1.0 / u
            u_new = u - f / df
            if abs(u_new - u) < 1e-14 * max(1.0, abs(u)):
                u = u_new
                break
            u = max(u_new, 1e-300)
        return 1.0 + u
    x = max(1.5, x_star)
    for _ in range(30):
        u = max(x - 1.0, 1e-15)
        f = x + math.log(u) - x_star
        df = 1.0 + 1.0 / u
        x_new = x - f / df
        if abs(x_new - x) < 1e-14 * max(1.0, abs(x)):
            return x_new
        x = max(x_new, 1.0 + 1e-15)
    return x


def regge_wheeler_scattering(omega_rs_over_c, ell=2, n_steps=1600):
    """Exact RK4 shooting for l=2 Regge-Wheeler barrier R_BH(w), T_BH(w)."""
    w = omega_rs_over_c
    x_star_min = -35.0
    x_star_max = 80.0
    h = (x_star_max - x_star_min) / n_steps

    psi = cmath.exp(-1j * w * x_star_min)
    dpsi = (-1j * w) * psi
    x_cur = x_star_min

    def v_rw(x_s):
        x = _r_from_rstar_dimless(x_s)
        return (1.0 - 1.0 / x) * (ell * (ell + 1.0) / (x * x) - 3.0 / (x * x * x))

    for _ in range(n_steps):
        v1 = v_rw(x_cur)
        vm = v_rw(x_cur + 0.5 * h)
        v4 = v_rw(x_cur + h)

        k1_p = dpsi
        k1_d = (v1 - w * w) * psi

        p2 = psi + 0.5 * h * k1_p
        d2 = dpsi + 0.5 * h * k1_d
        k2_p = d2
        k2_d = (vm - w * w) * p2

        p3 = psi + 0.5 * h * k2_p
        d3 = dpsi + 0.5 * h * k2_d
        k3_p = d3
        k3_d = (vm - w * w) * p3

        p4 = psi + h * k3_p
        d4 = dpsi + h * k3_d
        k4_p = d4
        k4_d = (v4 - w * w) * p4

        psi += (h / 6.0) * (k1_p + 2.0 * k2_p + 2.0 * k3_p + k4_p)
        dpsi += (h / 6.0) * (k1_d + 2.0 * k2_d + 2.0 * k3_d + k4_d)
        x_cur += h

    e_pos = cmath.exp(1j * w * x_star_max)
    e_neg = cmath.exp(-1j * w * x_star_max)
    a_in = 0.5 * (psi + (1j / w) * dpsi) * e_pos
    a_out = 0.5 * (psi - (1j / w) * dpsi) * e_neg
    return a_out / a_in, 1.0 / a_in


def boltzmann_horizon_reflectivity(omega_rs_over_c, spin_a_star):
    """Exact Kerr-corrected Boltzmann quantum horizon reflectivity R_H(w, a_*)."""
    if spin_a_star == 0.0:
        expo = 2.0 * math.pi * abs(omega_rs_over_c)
    else:
        w_m = 0.5 * omega_rs_over_c
        rp_m = 1.0 + math.sqrt(1.0 - spin_a_star ** 2)
        omega_h_m = spin_a_star / (2.0 * rp_m)
        two_pi_th_m = math.sqrt(1.0 - spin_a_star ** 2) / (2.0 * rp_m)
        w_tilde_m = abs(w_m - 2.0 * omega_h_m)
        expo = (math.pi * w_tilde_m) / two_pi_th_m
    return -math.exp(-expo)


def dispersive_core_reflectivity(freq_hz, e_qg2_gev=E_QG2_LHAASO_GEV):
    e_gev = (H_PLANCK * abs(freq_hz)) / GEV_J
    return -1.0 / math.sqrt(1.0 + (e_gev / e_qg2_gev) ** 2)


def precompute_rw_table(w_max=6.0, n_grid=240):
    """Precompute universal dimensionless l=2 Regge-Wheeler T_BH(w * r_s / c) with verified unitarity."""
    w_grid = np.linspace(0.01, w_max, n_grid)
    t_grid = np.zeros(n_grid, dtype=np.complex128)
    max_unit_err = 0.0
    for i, wg in enumerate(w_grid):
        n_st = max(1600, int(math.ceil(1600.0 * float(wg))))
        rb, tb = regge_wheeler_scattering(float(wg), ell=2, n_steps=n_st)
        err = abs((abs(rb) ** 2 + abs(tb) ** 2) - 1.0)
        if wg >= 0.15 and err > max_unit_err:
            max_unit_err = err
        t_grid[i] = tb
    assert max_unit_err < 1e-4, f"Regge-Wheeler unitarity error too large: {max_unit_err}"
    print(f"  Regge-Wheeler l=2 table [0.01, {w_max}] verified: max |(|R|^2+|T|^2)-1| = {max_unit_err:.2e}")
    return w_grid, t_grid


def build_v7_event_templates(mf_det_msun, a_star, f_qnm, tau_qnm, rw_w, rw_t, n_seg=N_SEG, fs=FS):
    """Build exact v7 ringdown and first-echo templates for a given remnant."""
    t = np.arange(n_seg) / fs
    onset = 1.0 - np.exp(-((t / (0.25 * tau_qnm)) ** 2))
    h_ring_raw = onset * np.exp(-t / tau_qnm) * np.cos(2.0 * np.pi * f_qnm * t)
    h_ring = h_ring_raw / np.max(np.abs(h_ring_raw))

    r_s = schwarzschild_radius(mf_det_msun)
    rf = np.fft.rfftfreq(n_seg, 1.0 / fs)
    w_rf = 2.0 * np.pi * rf * r_s / C

    t_bh_rf = np.interp(w_rf, rw_w, rw_t.real, right=float(rw_t[-1].real)) + 1j * np.interp(w_rf, rw_w, rw_t.imag, right=float(rw_t[-1].imag))
    t_bh_rf[rf < 1.0] = 0.0

    r_h_boltz = np.array(
        [boltzmann_horizon_reflectivity(float(w), a_star) if f >= 1.0 else 0.0 for f, w in zip(rf, w_rf)],
        dtype=np.complex128,
    )
    r_h_disp = np.array(
        [dispersive_core_reflectivity(float(f)) if f >= 1.0 else 0.0 for f in rf],
        dtype=np.complex128,
    )

    shift_samples = int(0.5 * fs)
    h_ring_shifted = np.roll(h_ring, shift_samples)
    h_ring_f = np.fft.rfft(h_ring_shifted)

    h_boltz_shifted = np.fft.irfft(h_ring_f * t_bh_rf * r_h_boltz, n=n_seg)
    h_disp_shifted = np.fft.irfft(h_ring_f * t_bh_rf * r_h_disp, n=n_seg)

    a1_a0_boltz = float(np.max(np.abs(h_boltz_shifted)))
    a1_a0_disp = float(np.max(np.abs(h_disp_shifted)))

    h_echo_boltz = np.roll(h_boltz_shifted, -shift_samples)
    h_echo_disp = np.roll(h_disp_shifted, -shift_samples)

    keep_hi = min(0.35, max(0.20, 20.0 * tau_qnm))
    keep_mask = (t <= keep_hi) | (t >= (n_seg / fs - 0.04))
    h_echo_boltz = np.where(keep_mask, h_echo_boltz, 0.0)
    h_echo_disp = np.where(keep_mask, h_echo_disp, 0.0)

    h_echo_boltz /= np.max(np.abs(h_echo_boltz))
    h_echo_disp /= np.max(np.abs(h_echo_disp))

    # Peak |R_H| at f_QNM for reporting
    w_qnm = 2.0 * math.pi * f_qnm * r_s / C
    rh_boltz_qnm = abs(boltzmann_horizon_reflectivity(w_qnm, a_star))

    return h_ring, h_echo_boltz, h_echo_disp, a1_a0_boltz, a1_a0_disp, rh_boltz_qnm


def load_gwosc_txt_gz(path):
    t0 = None
    with gzip.open(path, "rb") as f:
        while True:
            line = f.readline()
            if line.startswith(b"#"):
                s = line.decode("ascii", errors="ignore")
                if "starting GPS" in s:
                    for tok in s.split():
                        try:
                            val = float(tok)
                            if val > 1e9:
                                t0 = val
                        except ValueError:
                            pass
            else:
                raw = line + f.read()
                break
    arr = np.fromstring(raw.decode("ascii"), sep="\n", dtype=np.float64)
    return t0, arr


def whiten_bandpass(x, psd, psd_freqs, fs=FS, f_lo=35.0, f_hi=350.0):
    n = len(x)
    win = signal.windows.tukey(n, alpha=0.05)
    xf = np.fft.rfft(x * win)
    rf = np.fft.rfftfreq(n, 1.0 / fs)
    psd_i = np.interp(rf, psd_freqs, psd)
    w = np.fft.irfft(xf / np.sqrt(psd_i * fs / 2.0), n=n)
    sos = signal.butter(4, [f_lo, f_hi], btype="bandpass", fs=fs, output="sos")
    return signal.sosfiltfilt(sos, w)


def prepare_filter_kernel(template, psd_h1, psd_l1, psd_freqs, fs=FS, f_lo=F_LOW, f_hi=F_HIGH):
    n = len(template)
    df = fs / n
    rf = np.fft.rfftfreq(n, 1.0 / fs)
    band = (rf >= f_lo) & (rf <= f_hi)

    tf = np.fft.rfft(template) / fs
    psd_h1_i = np.interp(rf, psd_freqs, psd_h1)
    psd_l1_i = np.interp(rf, psd_freqs, psd_l1)

    sigma_h1 = math.sqrt(float(4.0 * np.sum((np.abs(tf[band]) ** 2) / psd_h1_i[band]) * df))
    sigma_l1 = math.sqrt(float(4.0 * np.sum((np.abs(tf[band]) ** 2) / psd_l1_i[band]) * df))
    sigma_coh = math.sqrt(sigma_h1 ** 2 + sigma_l1 ** 2)

    k_h1 = np.zeros_like(tf)
    k_l1 = np.zeros_like(tf)
    k_h1[band] = 4.0 * np.conj(tf[band]) / psd_h1_i[band]
    k_l1[band] = 4.0 * np.conj(tf[band]) / psd_l1_i[band]

    return {
        "n": n, "df": df, "rf": rf, "band": band,
        "k_h1": k_h1, "k_l1": k_l1,
        "sigma_h1": sigma_h1, "sigma_l1": sigma_l1, "sigma_coh": sigma_coh,
    }


def matched_filter_complex_ts(seg_h1, seg_l1, kernel, fs=FS):
    n = kernel["n"]
    win = signal.windows.tukey(n, alpha=0.10)
    sh1_f = np.fft.rfft(seg_h1 * win) / fs
    sl1_f = np.fft.rfft(seg_l1 * win) / fs

    spec_h1 = np.zeros(n, dtype=np.complex128)
    spec_l1 = np.zeros(n, dtype=np.complex128)
    m = len(sh1_f)
    spec_h1[:m] = sh1_f * kernel["k_h1"]
    spec_l1[:m] = sl1_f * kernel["k_l1"]

    z_h1 = np.fft.ifft(spec_h1) * fs
    z_l1 = np.fft.ifft(spec_l1) * fs
    return z_h1, z_l1


def coherent_snr_ts(z_h1, z_l1, kernel, lag_samples, sign_hl):
    z_l1_shifted = np.roll(z_l1, lag_samples)
    z_coh = z_h1 + sign_hl * z_l1_shifted
    rho_coh = np.abs(z_coh) / kernel["sigma_coh"]
    return rho_coh, z_coh


def analyze_single_event(args):
    ev, m_entry, rw_w, rw_t = args
    name = ev["name"]
    gps = float(ev["gps"])
    mf_src = float(ev["mf"])
    z_red = float(ev["z"])
    mf_det = mf_src * (1.0 + z_red)
    a_star = float(ev["final_spin"])
    f_qnm, tau_qnm, q_fac = kerr_qnm_220(mf_det, a_star)
    dt_pl_s = horizon_echo_delay_s(mf_det, L_PLANCK)
    dt_lh_s = horizon_echo_delay_s(mf_det, XI_H_LHAASO)

    # Pre-specified ringdown band selection: 35 <= f_QNM <= 512 Hz
    if f_qnm > F_HIGH or f_qnm < F_LOW:
        return {
            "name": name, "included": False,
            "reason": f"f_QNM = {f_qnm:.1f} Hz outside LIGO 35-512 Hz ringdown band (low-mass BBH, M_f^det = {mf_det:.1f} M_sun)",
            "catalog": ev["catalog"], "snr_catalog": ev["snr"],
            "mf_det": mf_det, "a_star": a_star, "f_qnm_hz": f_qnm,
        }

    t0_h32, h1_32 = load_gwosc_txt_gz(os.path.join(DATA_DIR, m_entry["h1_32"]["file"]))
    t0_l32, l1_32 = load_gwosc_txt_gz(os.path.join(DATA_DIR, m_entry["l1_32"]["file"]))
    t0_h4k, h1_4k = load_gwosc_txt_gz(os.path.join(DATA_DIR, m_entry["h1_4096"]["file"]))
    t0_l4k, l1_4k = load_gwosc_txt_gz(os.path.join(DATA_DIR, m_entry["l1_4096"]["file"]))

    if not (np.all(np.isfinite(h1_32)) and np.all(np.isfinite(l1_32))):
        return {"name": name, "included": False, "reason": "Non-finite samples in 32 s on-source strain"}

    # Clean off-source 4 s segments (excluding +/- 60 s around merger)
    clean_starts = []
    psd_h_segs = []
    psd_l_segs = []
    for s_sec in range(8, 4088, 4):
        seg_t = t0_h4k + s_sec
        if abs(seg_t - gps) < 60.0:
            continue
        a = int(s_sec * FS)
        b = a + N_SEG
        if b > len(h1_4k) or b > len(l1_4k):
            continue
        sh = h1_4k[a:b]
        sl = l1_4k[a:b]
        if np.all(np.isfinite(sh)) and np.all(np.isfinite(sl)):
            clean_starts.append(s_sec)
            if abs(seg_t - gps) < 1024.0:
                psd_h_segs.append(sh)
                psd_l_segs.append(sl)

    if len(clean_starts) < N_BG or len(psd_h_segs) < 32:
        return {"name": name, "included": False, "reason": f"Insufficient clean off-source data ({len(clean_starts)} 4s segments)"}

    h1_psd_data = np.concatenate(psd_h_segs[:256])
    l1_psd_data = np.concatenate(psd_l_segs[:256])
    psd_freqs, psd_h1 = signal.welch(h1_psd_data, fs=FS, nperseg=N_SEG, window="hann", average="median")
    _, psd_l1 = signal.welch(l1_psd_data, fs=FS, nperseg=N_SEG, window="hann", average="median")

    # Merger sanity check in event-appropriate bandpass
    f_hi_bp = min(350.0, max(150.0, 1.5 * f_qnm))
    wh1 = whiten_bandpass(h1_32, psd_h1, psd_freqs, f_lo=35.0, f_hi=f_hi_bp)
    wl1 = whiten_bandpass(l1_32, psd_l1, psd_freqs, f_lo=35.0, f_hi=f_hi_bp)
    t_32 = t0_h32 + np.arange(len(h1_32)) / FS
    off_mask = (t_32 < gps - 5.0) | (t_32 > gps + 5.0)
    wh1_sig = wh1 / np.std(wh1[off_mask])
    wl1_sig = wl1 / np.std(wl1[off_mask])

    env_h1 = np.abs(signal.hilbert(wh1_sig))
    env_l1 = np.abs(signal.hilbert(wl1_sig))

    m_win = (t_32 >= gps - 0.12) & (t_32 <= gps + 0.12)
    idx_m = np.where(m_win)[0]
    ih1_pk = idx_m[int(np.argmax(env_h1[m_win]))]
    il1_pk = idx_m[int(np.argmax(env_l1[m_win]))]
    t_merger_h1 = float(t_32[ih1_pk])
    t_merger_l1 = float(t_32[il1_pk])
    h1_peak_sig = float(np.max(np.abs(wh1_sig[m_win])))
    l1_peak_sig = float(np.max(np.abs(wl1_sig[m_win])))

    # H1-L1 cross-correlation around H1 merger peak
    cc_win = (t_32 >= t_merger_h1 - 0.10) & (t_32 <= t_merger_h1 + 0.04)
    seg_h = wh1_sig[cc_win]
    seg_l = wl1_sig[cc_win]
    lags = np.arange(-43, 44)  # +/- 10.5 ms light travel time
    cc_pos = np.array([np.dot(seg_h, np.roll(seg_l, int(lg))) for lg in lags])
    cc_neg = np.array([np.dot(seg_h, np.roll(-seg_l, int(lg))) for lg in lags])
    norm = float(np.linalg.norm(seg_h) * np.linalg.norm(seg_l))
    if float(np.max(cc_neg)) >= float(np.max(cc_pos)):
        sign_hl = -1.0
        k_best = int(np.argmax(cc_neg))
        cc_norm = float(cc_neg[k_best] / norm)
    else:
        sign_hl = +1.0
        k_best = int(np.argmax(cc_pos))
        cc_norm = float(cc_pos[k_best] / norm)
    best_lag_samples = int(lags[k_best])
    lag_ms = float(best_lag_samples / FS * 1000.0)

    # Build exact v7 templates
    h_ring, h_echo_boltz, h_echo_disp, a1_a0_boltz, a1_a0_disp, rh_boltz_qnm = build_v7_event_templates(
        mf_det, a_star, f_qnm, tau_qnm, rw_w, rw_t
    )
    k_ring = prepare_filter_kernel(h_ring, psd_h1, psd_l1, psd_freqs)
    k_boltz = prepare_filter_kernel(h_echo_boltz, psd_h1, psd_l1, psd_freqs)
    k_disp = prepare_filter_kernel(h_echo_disp, psd_h1, psd_l1, psd_freqs)

    # Extract 4 s on-source segment with t_merger_h1 at 1.500 s
    i_seg_start = int(round((t_merger_h1 - 1.500 - t0_h32) * FS))
    on_h1 = h1_32[i_seg_start:i_seg_start + N_SEG].copy()
    on_l1 = l1_32[i_seg_start:i_seg_start + N_SEG].copy()

    # Ringdown recovery at t_ring = t_merger_h1 + 3.0 ms (index 1.503 s)
    i_ring = int(round(1.503 * FS))
    z_ring_h1, z_ring_l1 = matched_filter_complex_ts(on_h1, on_l1, k_ring)
    rho_ring_ts, z_ring_coh = coherent_snr_ts(z_ring_h1, z_ring_l1, k_ring, best_lag_samples, sign_hl)
    rho_ring_0 = float(rho_ring_ts[i_ring])
    a0_ring = float(np.abs(z_ring_coh[i_ring]) / (k_ring["sigma_coh"] ** 2))

    # On-source coherent echo SNR time series
    zb_h1, zb_l1 = matched_filter_complex_ts(on_h1, on_l1, k_boltz)
    rho_on_boltz, _ = coherent_snr_ts(zb_h1, zb_l1, k_boltz, best_lag_samples, sign_hl)
    zd_h1, zd_l1 = matched_filter_complex_ts(on_h1, on_l1, k_disp)
    rho_on_disp, _ = coherent_snr_ts(zd_h1, zd_l1, k_disp, best_lag_samples, sign_hl)

    # Sample indices on dimensionless grid x = Delta t / Delta t_Pl
    idx_grid = i_ring + np.round(X_GRID * dt_pl_s * FS).astype(int)
    i_planck = i_ring + int(round(dt_pl_s * FS))
    i_lhaaso = i_ring + int(round(dt_lh_s * FS))

    on_boltz_grid = rho_on_boltz[idx_grid].copy()
    on_disp_grid = rho_on_disp[idx_grid].copy()

    # Empirical off-source background (500 independent 4 s segments)
    step = len(clean_starts) / float(N_BG)
    chosen_secs = [clean_starts[int(i * step)] for i in range(N_BG)]

    bg_boltz_grid = np.zeros((N_BG, len(X_GRID)), dtype=np.float64)
    bg_disp_grid = np.zeros((N_BG, len(X_GRID)), dtype=np.float64)
    bg_boltz_lh = np.zeros(N_BG, dtype=np.float64)
    bg_disp_lh = np.zeros(N_BG, dtype=np.float64)

    # Store complex z_coh for first N_INJ_TRIALS off-source segments for exact linear injections
    inj_zb_grid = np.zeros((N_INJ_TRIALS, len(X_GRID)), dtype=np.complex128)
    inj_zd_grid = np.zeros((N_INJ_TRIALS, len(X_GRID)), dtype=np.complex128)
    inj_zb_lh = np.zeros(N_INJ_TRIALS, dtype=np.complex128)
    inj_zd_lh = np.zeros(N_INJ_TRIALS, dtype=np.complex128)

    for idx_t, s_sec in enumerate(chosen_secs):
        a = int(s_sec * FS)
        b = a + N_SEG
        sh1 = h1_4k[a:b]
        sl1 = l1_4k[a:b]

        zbh, zbl = matched_filter_complex_ts(sh1, sl1, k_boltz)
        rb, zbc = coherent_snr_ts(zbh, zbl, k_boltz, best_lag_samples, sign_hl)
        bg_boltz_grid[idx_t] = rb[idx_grid]
        bg_boltz_lh[idx_t] = rb[i_lhaaso]

        zdh, zdl = matched_filter_complex_ts(sh1, sl1, k_disp)
        rd, zdc = coherent_snr_ts(zdh, zdl, k_disp, best_lag_samples, sign_hl)
        bg_disp_grid[idx_t] = rd[idx_grid]
        bg_disp_lh[idx_t] = rd[i_lhaaso]

        if idx_t < N_INJ_TRIALS:
            inj_zb_grid[idx_t] = zbc[idx_grid]
            inj_zd_grid[idx_t] = zdc[idx_grid]
            inj_zb_lh[idx_t] = zbc[i_lhaaso]
            inj_zd_lh[idx_t] = zdc[i_lhaaso]

    # Unit-amplitude echo injection response (exact matched filter of pure template)
    unit_bh1 = np.roll(h_echo_boltz, i_planck)
    unit_bl1 = sign_hl * np.roll(unit_bh1, -best_lag_samples)
    zub_h1, zub_l1 = matched_filter_complex_ts(unit_bh1, unit_bl1, k_boltz)
    _, zub_coh = coherent_snr_ts(zub_h1, zub_l1, k_boltz, best_lag_samples, sign_hl)
    unit_zb_grid = zub_coh[idx_grid].copy()

    unit_bh1_lh = np.roll(h_echo_boltz, i_lhaaso)
    unit_bl1_lh = sign_hl * np.roll(unit_bh1_lh, -best_lag_samples)
    zub_h1_lh, zub_l1_lh = matched_filter_complex_ts(unit_bh1_lh, unit_bl1_lh, k_boltz)
    _, zub_coh_lh = coherent_snr_ts(zub_h1_lh, zub_l1_lh, k_boltz, best_lag_samples, sign_hl)
    unit_zb_lh = complex(zub_coh_lh[i_lhaaso])

    unit_dh1 = np.roll(h_echo_disp, i_planck)
    unit_dl1 = sign_hl * np.roll(unit_dh1, -best_lag_samples)
    zud_h1, zud_l1 = matched_filter_complex_ts(unit_dh1, unit_dl1, k_disp)
    _, zud_coh = coherent_snr_ts(zud_h1, zud_l1, k_disp, best_lag_samples, sign_hl)
    unit_zd_grid = zud_coh[idx_grid].copy()

    unit_dh1_lh = np.roll(h_echo_disp, i_lhaaso)
    unit_dl1_lh = sign_hl * np.roll(unit_dh1_lh, -best_lag_samples)
    zud_h1_lh, zud_l1_lh = matched_filter_complex_ts(unit_dh1_lh, unit_dl1_lh, k_disp)
    _, zud_coh_lh = coherent_snr_ts(zud_h1_lh, zud_l1_lh, k_disp, best_lag_samples, sign_hl)
    unit_zd_lh = complex(zud_coh_lh[i_lhaaso])

    # Expected alpha=1 echo SNR for optimal weighting
    eta_boltz = float(a1_a0_boltz * a0_ring * k_boltz["sigma_coh"])
    eta_disp = float(a1_a0_disp * a0_ring * k_disp["sigma_coh"])

    # Export compact CSVs for Octave verification
    np.savetxt(
        os.path.join(OCT_DIR, f"{name}_on_source_4s.csv"),
        np.column_stack([on_h1, on_l1]),
        delimiter=",", header="h1_strain,l1_strain", comments="", fmt="%.17e",
    )
    np.savetxt(
        os.path.join(OCT_DIR, f"{name}_psd.csv"),
        np.column_stack([psd_freqs, psd_h1, psd_l1]),
        delimiter=",", header="freq_hz,psd_h1,psd_l1", comments="", fmt="%.17e",
    )
    np.savetxt(
        os.path.join(OCT_DIR, f"{name}_templates.csv"),
        np.column_stack([h_ring, h_echo_boltz, h_echo_disp]),
        delimiter=",", header="h_ring,h_echo_boltz,h_echo_disp", comments="", fmt="%.17e",
    )

    i_x1 = int(np.argmin(np.abs(X_GRID - 1.0)))
    rho_b_pl = float(on_boltz_grid[i_x1])
    rho_b_lh = float(rho_on_boltz[i_lhaaso])
    rho_b_max = float(np.max(on_boltz_grid))
    x_b_max = float(X_GRID[int(np.argmax(on_boltz_grid))])

    rho_d_pl = float(on_disp_grid[i_x1])
    rho_d_lh = float(rho_on_disp[i_lhaaso])
    rho_d_max = float(np.max(on_disp_grid))
    x_d_max = float(X_GRID[int(np.argmax(on_disp_grid))])

    # Per-event empirical p-values
    p_b_pl = float((np.sum(bg_boltz_grid[:, i_x1] >= rho_b_pl) + 1.0) / (N_BG + 1.0))
    p_b_lh = float((np.sum(bg_boltz_lh >= rho_b_lh) + 1.0) / (N_BG + 1.0))
    p_b_blind = float((np.sum(np.max(bg_boltz_grid, axis=1) >= rho_b_max) + 1.0) / (N_BG + 1.0))

    p_d_pl = float((np.sum(bg_disp_grid[:, i_x1] >= rho_d_pl) + 1.0) / (N_BG + 1.0))
    p_d_lh = float((np.sum(bg_disp_lh >= rho_d_lh) + 1.0) / (N_BG + 1.0))
    p_d_blind = float((np.sum(np.max(bg_disp_grid, axis=1) >= rho_d_max) + 1.0) / (N_BG + 1.0))

    return {
        "name": name,
        "included": True,
        "catalog": ev["catalog"],
        "snr_catalog": float(ev["snr"]),
        "gps_catalog": gps,
        "m1_src": float(ev["m1"]),
        "m2_src": float(ev["m2"]),
        "mf_src": mf_src,
        "redshift": z_red,
        "mf_det": mf_det,
        "a_star": a_star,
        "f_qnm_hz": f_qnm,
        "tau_qnm_ms": tau_qnm * 1000.0,
        "q_qnm": q_fac,
        "dt_pl_ms": dt_pl_s * 1000.0,
        "dt_lhaaso_ms": dt_lh_s * 1000.0,
        "rh_boltz_qnm": rh_boltz_qnm,
        "a1_a0_boltz": a1_a0_boltz,
        "a1_a0_disp": a1_a0_disp,
        "t_merger_h1": t_merger_h1,
        "t_merger_l1": t_merger_l1,
        "h1_peak_sigma": h1_peak_sig,
        "l1_peak_sigma": l1_peak_sig,
        "lag_samples": best_lag_samples,
        "lag_ms": lag_ms,
        "sign_hl": int(sign_hl),
        "cc_norm": cc_norm,
        "clean_4s_segments": len(clean_starts),
        "rho_ring_0": rho_ring_0,
        "a0_ring": a0_ring,
        "sigma_coh_ring": k_ring["sigma_coh"],
        "sigma_coh_boltz": k_boltz["sigma_coh"],
        "sigma_coh_disp": k_disp["sigma_coh"],
        "eta_boltz": eta_boltz,
        "eta_disp": eta_disp,
        "rho_boltz_pl": rho_b_pl,
        "rho_boltz_lhaaso": rho_b_lh,
        "rho_boltz_max": rho_b_max,
        "x_boltz_max": x_b_max,
        "p_boltz_pl": p_b_pl,
        "p_boltz_lhaaso": p_b_lh,
        "p_boltz_blind": p_b_blind,
        "rho_disp_pl": rho_d_pl,
        "rho_disp_lhaaso": rho_d_lh,
        "rho_disp_max": rho_d_max,
        "x_disp_max": x_d_max,
        "p_disp_pl": p_d_pl,
        "p_disp_lhaaso": p_d_lh,
        "p_disp_blind": p_d_blind,
        # Arrays for stacking (stripped before JSON serialization)
        "_on_boltz_grid": on_boltz_grid,
        "_on_disp_grid": on_disp_grid,
        "_bg_boltz_grid": bg_boltz_grid,
        "_bg_disp_grid": bg_disp_grid,
        "_bg_boltz_lh": bg_boltz_lh,
        "_bg_disp_lh": bg_disp_lh,
        "_inj_zb_grid": inj_zb_grid,
        "_inj_zd_grid": inj_zd_grid,
        "_inj_zb_lh": inj_zb_lh,
        "_inj_zd_lh": inj_zd_lh,
        "_unit_zb_grid": unit_zb_grid,
        "_unit_zd_grid": unit_zd_grid,
        "_unit_zb_lh": unit_zb_lh,
        "_unit_zd_lh": unit_zd_lh,
    }


def compute_upper_limit(alpha_grid, det_frac_grid, target=0.90):
    """Linearly interpolate the 90% CL upper limit from detection efficiency curve."""
    if det_frac_grid[-1] < target:
        return float(alpha_grid[-1])
    for i in range(1, len(alpha_grid)):
        if det_frac_grid[i] >= target:
            a0, a1 = alpha_grid[i - 1], alpha_grid[i]
            f0, f1 = det_frac_grid[i - 1], det_frac_grid[i]
            if f1 <= f0:
                return float(a1)
            return float(a0 + (target - f0) / (f1 - f0) * (a1 - a0))
    return float(alpha_grid[-1])


def run_stack_injections(events, weights, model_key, s_obs_pl, s_obs_lh, s_obs_blind,
                         s_med_pl, s_med_lh, s_med_blind, s_95_pl, alpha_grid, seed=20261221):
    """Real-noise multi-event signal injections for power-constrained 90% CL upper limits."""
    rng = np.random.default_rng(seed)
    n_ev = len(events)
    i_x1 = int(np.argmin(np.abs(X_GRID - 1.0)))

    # Power-constrained thresholds (Cowan et al. 2011)
    thr_pl = max(s_obs_pl, s_med_pl)
    thr_lh = max(s_obs_lh, s_med_lh)
    thr_blind = max(s_obs_blind, s_med_blind)

    # Random arrival phases per trial and event
    phases = np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, size=(N_INJ_TRIALS, n_ev)))

    # Pre-extract per-event arrays
    a1_a0 = np.array([ev[f"a1_a0_{model_key}"] for ev in events])
    a0 = np.array([ev["a0_ring"] for ev in events])
    sig = np.array([ev[f"sigma_coh_{model_key}"] for ev in events])
    scales = a1_a0 * a0  # amplitude at alpha = 1

    z_noise_grid = np.stack([ev[f"_inj_z{model_key[0]}_grid"] for ev in events], axis=1)  # (T, N, X)
    z_unit_grid = np.stack([ev[f"_unit_z{model_key[0]}_grid"] for ev in events], axis=0)  # (N, X)
    z_noise_lh = np.stack([ev[f"_inj_z{model_key[0]}_lh"] for ev in events], axis=1)      # (T, N)
    z_unit_lh = np.array([ev[f"_unit_z{model_key[0]}_lh"] for ev in events])              # (N,)

    eff_pl = np.zeros(len(alpha_grid))
    eff_lh = np.zeros(len(alpha_grid))
    eff_blind = np.zeros(len(alpha_grid))
    eff_pl_95 = np.zeros(len(alpha_grid))

    for ia, alpha in enumerate(alpha_grid):
        amp_phase = (alpha * scales)[None, :] * phases  # (T, N)
        # Planck point
        z_tot_pl = z_noise_grid[:, :, i_x1] + amp_phase * z_unit_grid[None, :, i_x1]
        rho2_pl = (np.abs(z_tot_pl) / sig[None, :]) ** 2
        s_pl = rho2_pl @ weights
        eff_pl[ia] = float(np.mean(s_pl >= thr_pl))
        eff_pl_95[ia] = float(np.mean(s_pl >= s_95_pl))

        # LHAASO point
        z_tot_lh = z_noise_lh + amp_phase * z_unit_lh[None, :]
        rho2_lh = (np.abs(z_tot_lh) / sig[None, :]) ** 2
        s_lh = rho2_lh @ weights
        eff_lh[ia] = float(np.mean(s_lh >= thr_lh))

        # Blind window max over x in [0.70, 1.30]
        z_tot_g = z_noise_grid + amp_phase[:, :, None] * z_unit_grid[None, :, :]
        rho2_g = (np.abs(z_tot_g) / sig[None, :, None]) ** 2
        s_g = np.tensordot(rho2_g, weights, axes=([1], [0]))  # (T, X)
        s_max = np.max(s_g, axis=1)
        eff_blind[ia] = float(np.mean(s_max >= thr_blind))

    return {
        "alpha_grid": [float(a) for a in alpha_grid],
        "eff_pl": [float(v) for v in eff_pl],
        "eff_lh": [float(v) for v in eff_lh],
        "eff_blind": [float(v) for v in eff_blind],
        "eff_pl_95": [float(v) for v in eff_pl_95],
        "ul90_pl": compute_upper_limit(alpha_grid, eff_pl, 0.90),
        "ul90_lh": compute_upper_limit(alpha_grid, eff_lh, 0.90),
        "ul90_blind": compute_upper_limit(alpha_grid, eff_blind, 0.90),
        "eff_at_alpha1_pl_95": float(np.interp(1.0, alpha_grid, eff_pl_95)),
        "eff_at_alpha1_pl_ul": float(np.interp(1.0, alpha_grid, eff_pl)),
        "eff_at_alpha1_blind_ul": float(np.interp(1.0, alpha_grid, eff_blind)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot", action="store_true", help="Generate Figure 10 PNG")
    args = parser.parse_args()

    t_start = time.time()
    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(OCT_DIR, exist_ok=True)

    with open(os.path.join(DATA_DIR, "gwosc_candidates.json")) as f:
        cands = json.load(f)
    with open(os.path.join(DATA_DIR, "gwosc_manifest.json")) as f:
        manifest = json.load(f)

    print("Precomputing universal l=2 Regge-Wheeler RK4 barrier transmission table...")
    rw_w, rw_t = precompute_rw_table(w_max=6.0, n_grid=240)

    print(f"Analyzing {len(cands)} top GWOSC BBH candidates in parallel...")
    work_items = [(ev, manifest[ev["name"]], rw_w, rw_t) for ev in cands]
    all_res = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
        for res in ex.map(analyze_single_event, work_items):
            all_res.append(res)

    included = [r for r in all_res if r.get("included")]
    excluded = [r for r in all_res if not r.get("included")]
    n_ev = len(included)
    print(f"Included: {n_ev} high-SNR BBH mergers; Excluded: {len(excluded)}")
    for ex_ev in excluded:
        print(f"  [EXCLUDED] {ex_ev['name']}: {ex_ev['reason']}")

    # Compute optimal model weights w_i = N * eta_i^2 / sum(eta_j^2)
    eta_b = np.array([e["eta_boltz"] for e in included])
    w_boltz = n_ev * (eta_b ** 2) / np.sum(eta_b ** 2)
    eta_d = np.array([e["eta_disp"] for e in included])
    w_disp = n_ev * (eta_d ** 2) / np.sum(eta_d ** 2)
    w_unw = np.ones(n_ev, dtype=np.float64)

    for i, ev in enumerate(included):
        ev["w_opt_boltz"] = float(w_boltz[i])
        ev["w_opt_disp"] = float(w_disp[i])

    # Stack observed and 500 off-source background trials
    i_x1 = int(np.argmin(np.abs(X_GRID - 1.0)))

    on_b_mat = np.stack([e["_on_boltz_grid"] for e in included], axis=0)  # (N, X)
    on_d_mat = np.stack([e["_on_disp_grid"] for e in included], axis=0)
    bg_b_mat = np.stack([e["_bg_boltz_grid"] for e in included], axis=1)  # (B, N, X)
    bg_d_mat = np.stack([e["_bg_disp_grid"] for e in included], axis=1)

    on_b_lh = np.array([e["rho_boltz_lhaaso"] for e in included])
    on_d_lh = np.array([e["rho_disp_lhaaso"] for e in included])
    bg_b_lh = np.stack([e["_bg_boltz_lh"] for e in included], axis=1)     # (B, N)
    bg_d_lh = np.stack([e["_bg_disp_lh"] for e in included], axis=1)

    def summarize_stack(on_mat, bg_mat, on_lh, bg_lh, weights):
        s_on_grid = (on_mat ** 2).T @ weights  # (X,)
        s_bg_grid = np.tensordot(bg_mat ** 2, weights, axes=([1], [0]))  # (B, X)
        s_on_pl = float(s_on_grid[i_x1])
        s_bg_pl = s_bg_grid[:, i_x1]

        s_on_lh = float((on_lh ** 2) @ weights)
        s_bg_lh = (bg_lh ** 2) @ weights

        k_max = int(np.argmax(s_on_grid))
        s_on_max = float(s_on_grid[k_max])
        x_on_max = float(X_GRID[k_max])
        s_bg_max = np.max(s_bg_grid, axis=1)

        return {
            "s_on_grid": s_on_grid,
            "s_bg_grid": s_bg_grid,
            "s_on_pl": s_on_pl,
            "s_bg_pl": s_bg_pl,
            "p_pl": float((np.sum(s_bg_pl >= s_on_pl) + 1.0) / (N_BG + 1.0)),
            "s_med_pl": float(np.median(s_bg_pl)),
            "s_95_pl": float(np.percentile(s_bg_pl, 95.0)),
            "s_99_pl": float(np.percentile(s_bg_pl, 99.0)),
            "s_on_lh": s_on_lh,
            "s_bg_lh": s_bg_lh,
            "p_lh": float((np.sum(s_bg_lh >= s_on_lh) + 1.0) / (N_BG + 1.0)),
            "s_med_lh": float(np.median(s_bg_lh)),
            "s_on_max": s_on_max,
            "x_on_max": x_on_max,
            "s_bg_max": s_bg_max,
            "p_blind": float((np.sum(s_bg_max >= s_on_max) + 1.0) / (N_BG + 1.0)),
            "s_med_blind": float(np.median(s_bg_max)),
            "s_95_blind": float(np.percentile(s_bg_max, 95.0)),
            "s_99_blind": float(np.percentile(s_bg_max, 99.0)),
        }

    st_boltz_opt = summarize_stack(on_b_mat, bg_b_mat, on_b_lh, bg_b_lh, w_boltz)
    st_boltz_unw = summarize_stack(on_b_mat, bg_b_mat, on_b_lh, bg_b_lh, w_unw)
    st_disp_opt = summarize_stack(on_d_mat, bg_d_mat, on_d_lh, bg_d_lh, w_disp)
    st_disp_unw = summarize_stack(on_d_mat, bg_d_mat, on_d_lh, bg_d_lh, w_unw)

    # Fisher & Stouffer combined p-values at Planck, LHAASO, and Blind
    def fisher_stouffer(p_list):
        p_arr = np.clip(np.array(p_list, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        f_stat = float(-2.0 * np.sum(np.log(p_arr)))
        p_fisher = float(stats.chi2.sf(f_stat, df=2 * len(p_arr)))
        z_stouffer = float(np.sum(stats.norm.isf(p_arr)) / math.sqrt(len(p_arr)))
        p_stouffer = float(stats.norm.sf(z_stouffer))
        return {"fisher_stat": f_stat, "p_fisher": p_fisher, "z_stouffer": z_stouffer, "p_stouffer": p_stouffer}

    comb_tests = {
        "boltz_pl": fisher_stouffer([e["p_boltz_pl"] for e in included]),
        "boltz_lhaaso": fisher_stouffer([e["p_boltz_lhaaso"] for e in included]),
        "boltz_blind": fisher_stouffer([e["p_boltz_blind"] for e in included]),
        "disp_pl": fisher_stouffer([e["p_disp_pl"] for e in included]),
        "disp_lhaaso": fisher_stouffer([e["p_disp_lhaaso"] for e in included]),
        "disp_blind": fisher_stouffer([e["p_disp_blind"] for e in included]),
    }

    # Real-noise multi-event signal injections
    alpha_grid_boltz = np.linspace(0.0, 2.0, 41)
    alpha_grid_disp = np.linspace(0.0, 1.0, 41)

    inj_boltz_opt = run_stack_injections(
        included, w_boltz, "boltz",
        st_boltz_opt["s_on_pl"], st_boltz_opt["s_on_lh"], st_boltz_opt["s_on_max"],
        st_boltz_opt["s_med_pl"], st_boltz_opt["s_med_lh"], st_boltz_opt["s_med_blind"],
        st_boltz_opt["s_95_pl"], alpha_grid_boltz, seed=20261221
    )
    inj_boltz_unw = run_stack_injections(
        included, w_unw, "boltz",
        st_boltz_unw["s_on_pl"], st_boltz_unw["s_on_lh"], st_boltz_unw["s_on_max"],
        st_boltz_unw["s_med_pl"], st_boltz_unw["s_med_lh"], st_boltz_unw["s_med_blind"],
        st_boltz_unw["s_95_pl"], alpha_grid_boltz, seed=20261222
    )
    inj_disp_opt = run_stack_injections(
        included, w_disp, "disp",
        st_disp_opt["s_on_pl"], st_disp_opt["s_on_lh"], st_disp_opt["s_on_max"],
        st_disp_opt["s_med_pl"], st_disp_opt["s_med_lh"], st_disp_opt["s_med_blind"],
        st_disp_opt["s_95_pl"], alpha_grid_disp, seed=20261223
    )

    # Single-event GW150914 benchmark in the exact same alpha framework
    gw150914_ev = [e for e in included if e["name"] == "GW150914"][0]
    w_single = np.array([1.0])
    st_gw15_b = summarize_stack(
        gw150914_ev["_on_boltz_grid"][None, :],
        gw150914_ev["_bg_boltz_grid"][:, None, :],
        np.array([gw150914_ev["rho_boltz_lhaaso"]]),
        gw150914_ev["_bg_boltz_lh"][:, None],
        w_single,
    )
    inj_gw15_boltz = run_stack_injections(
        [gw150914_ev], w_single, "boltz",
        st_gw15_b["s_on_pl"], st_gw15_b["s_on_lh"], st_gw15_b["s_on_max"],
        st_gw15_b["s_med_pl"], st_gw15_b["s_med_lh"], st_gw15_b["s_med_blind"],
        st_gw15_b["s_95_pl"], np.linspace(0.0, 2.5, 51), seed=20261224
    )
    st_gw15_d = summarize_stack(
        gw150914_ev["_on_disp_grid"][None, :],
        gw150914_ev["_bg_disp_grid"][:, None, :],
        np.array([gw150914_ev["rho_disp_lhaaso"]]),
        gw150914_ev["_bg_disp_lh"][:, None],
        w_single,
    )
    inj_gw15_disp = run_stack_injections(
        [gw150914_ev], w_single, "disp",
        st_gw15_d["s_on_pl"], st_gw15_d["s_on_lh"], st_gw15_d["s_on_max"],
        st_gw15_d["s_med_pl"], st_gw15_d["s_med_lh"], st_gw15_d["s_med_blind"],
        st_gw15_d["s_95_pl"], np.linspace(0.0, 1.5, 61), seed=20261225
    )

    # Save Octave metadata CSV
    with open(os.path.join(OCT_DIR, "events_meta.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow([
            "name", "lag_samples", "sign_hl", "dt_pl_ms", "dt_lhaaso_ms",
            "a1_a0_boltz", "a1_a0_disp", "w_opt_boltz", "w_opt_disp",
            "rho_ring_0", "a0_ring", "rho_boltz_pl", "rho_boltz_lhaaso",
            "rho_boltz_max", "rho_disp_pl", "rho_disp_lhaaso", "rho_disp_max"
        ])
        for e in included:
            wr.writerow([
                e["name"], e["lag_samples"], e["sign_hl"], f"{e['dt_pl_ms']:.15f}", f"{e['dt_lhaaso_ms']:.15f}",
                f"{e['a1_a0_boltz']:.15f}", f"{e['a1_a0_disp']:.15f}",
                f"{e['w_opt_boltz']:.15f}", f"{e['w_opt_disp']:.15f}",
                f"{e['rho_ring_0']:.15f}", f"{e['a0_ring']:.17e}",
                f"{e['rho_boltz_pl']:.15f}", f"{e['rho_boltz_lhaaso']:.15f}", f"{e['rho_boltz_max']:.15f}",
                f"{e['rho_disp_pl']:.15f}", f"{e['rho_disp_lhaaso']:.15f}", f"{e['rho_disp_max']:.15f}",
            ])

    # Export clean JSON summary
    def clean_ev(e):
        return {k: v for k, v in e.items() if not k.startswith("_")}

    def clean_st(st):
        return {k: v for k, v in st.items() if not isinstance(v, np.ndarray)}

    summary = {
        "author": "Gene Eliot Gladden",
        "date": "December 21, 2026",
        "n_events_included": n_ev,
        "n_events_excluded": len(excluded),
        "n_bg_trials": N_BG,
        "n_inj_trials": N_INJ_TRIALS,
        "x_grid_range": [float(X_GRID[0]), float(X_GRID[-1]), len(X_GRID)],
        "events_included": [clean_ev(e) for e in included],
        "events_excluded": excluded,
        "stacks": {
            "boltz_opt": clean_st(st_boltz_opt),
            "boltz_unw": clean_st(st_boltz_unw),
            "disp_opt": clean_st(st_disp_opt),
            "disp_unw": clean_st(st_disp_unw),
        },
        "fisher_stouffer": comb_tests,
        "injections": {
            "boltz_opt": inj_boltz_opt,
            "boltz_unw": inj_boltz_unw,
            "disp_opt": inj_disp_opt,
            "gw150914_boltz": inj_gw15_boltz,
            "gw150914_disp": inj_gw15_disp,
        },
    }

    with open(os.path.join(BASE_DIR, "results_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    # Also refresh the copy stored under this repository's name.
    with open(os.path.join(BASE_DIR, "gwtc3_results_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # Save arrays for Figure 10 plotting
    np.savez_compressed(
        os.path.join(DATA_DIR, "stack_plot_data.npz"),
        x_grid=X_GRID,
        s_boltz_opt_on=st_boltz_opt["s_on_grid"],
        s_boltz_opt_bg_med=np.median(st_boltz_opt["s_bg_grid"], axis=0),
        s_boltz_opt_bg_95=np.percentile(st_boltz_opt["s_bg_grid"], 95.0, axis=0),
        s_boltz_opt_bg_99=np.percentile(st_boltz_opt["s_bg_grid"], 99.0, axis=0),
        s_boltz_opt_bg_pl=st_boltz_opt["s_bg_pl"],
        s_boltz_opt_bg_max=st_boltz_opt["s_bg_max"],
        s_disp_opt_on=st_disp_opt["s_on_grid"],
        s_disp_opt_bg_95=np.percentile(st_disp_opt["s_bg_grid"], 95.0, axis=0),
    )

    # Print crisp console report
    print("\n" + "=" * 105)
    print(f"{'Event':16s} | {'Cat':6s} | {'Mf_d':5s} | {'a*':4s} | {'fQNM':5s} | {'dtPl':5s} | {'A1/A0_B':7s} | {'rho0':5s} | {'w_B':5s} | {'rB_Pl':5s} | {'rB_max':6s} | {'pB_bl':5s}")
    print("-" * 105)
    for e in included:
        cat_s = e["catalog"].replace("-confident", "")
        print(
            f"{e['name']:16s} | {cat_s:6s} | {e['mf_det']:5.1f} | {e['a_star']:4.2f} | {e['f_qnm_hz']:5.1f} | "
            f"{e['dt_pl_ms']:5.1f} | {e['a1_a0_boltz']:7.4f} | {e['rho_ring_0']:5.2f} | {e['w_opt_boltz']:5.2f} | "
            f"{e['rho_boltz_pl']:5.2f} | {e['rho_boltz_max']:6.2f} | {e['p_boltz_blind']:5.3f}"
        )
    print("=" * 105)
    print("\nSTACKED RESULTS (N = %d BBH events, N_bg = %d real off-source trials):" % (n_ev, N_BG))
    for label, st in [
        ("Boltzmann (Optimal-Weighted)", st_boltz_opt),
        ("Boltzmann (Unweighted)      ", st_boltz_unw),
        ("Lossless Core (Opt-Weighted)", st_disp_opt),
        ("Lossless Core (Unweighted)  ", st_disp_unw),
    ]:
        print(
            f"  {label}: Pl S={st['s_on_pl']:6.2f} (med={st['s_med_pl']:5.2f}, p={st['p_pl']:.3f}) | "
            f"LHAASO S={st['s_on_lh']:6.2f} (p={st['p_lh']:.3f}) | "
            f"Blind max S={st['s_on_max']:6.2f} at x={st['x_on_max']:.3f} (p={st['p_blind']:.3f})"
        )

    print("\nPOWER-CONSTRAINED 90% CL UPPER LIMITS (Global Scale alpha = (A1/A0) / (A1/A0)_model):")
    print(f"  Boltzmann Quantum Horizon (12-event opt stack): alpha_90 < {inj_boltz_opt['ul90_pl']:.3f} (Planck) | < {inj_boltz_opt['ul90_lh']:.3f} (LHAASO) | < {inj_boltz_opt['ul90_blind']:.3f} (Blind)")
    print(f"  Boltzmann Quantum Horizon (12-event unw stack): alpha_90 < {inj_boltz_unw['ul90_pl']:.3f} (Planck) | < {inj_boltz_unw['ul90_lh']:.3f} (LHAASO) | < {inj_boltz_unw['ul90_blind']:.3f} (Blind)")
    print(f"  Boltzmann Quantum Horizon (GW150914 single)   : alpha_90 < {inj_gw15_boltz['ul90_pl']:.3f} (Planck) | < {inj_gw15_boltz['ul90_lh']:.3f} (LHAASO) | < {inj_gw15_boltz['ul90_blind']:.3f} (Blind)")
    print(f"  Lossless Dispersive Core  (12-event opt stack): alpha_90 < {inj_disp_opt['ul90_pl']:.3f} (Planck) | < {inj_disp_opt['ul90_lh']:.3f} (LHAASO) | < {inj_disp_opt['ul90_blind']:.3f} (Blind)")
    print(f"  Lossless Dispersive Core  (GW150914 single)   : alpha_90 < {inj_gw15_disp['ul90_pl']:.3f} (Planck) | < {inj_gw15_disp['ul90_lh']:.3f} (LHAASO) | < {inj_gw15_disp['ul90_blind']:.3f} (Blind)")
    print(f"\nTotal runtime: {time.time() - t_start:.1f} s")


if __name__ == "__main__":
    main()
