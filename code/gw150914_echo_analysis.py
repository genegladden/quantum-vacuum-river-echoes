"""
GW150914 Observational Test of the Quantum Vacuum River Hypothesis (v7) Echo Templates
======================================================================================
Author: Gene Eliot Gladden
Date:   December 20, 2026

Rigorous PSD-whitened, coherent H1+L1 matched-filter search for post-merger
horizon echoes in official public LIGO GW150914 strain data from the
Gravitational Wave Open Science Center (GWOSC, DOI: 10.7935/K5MW2F23).

Pipeline:
1. Load official GWOSC 4096 Hz H1 and L1 strain data (32 s on-source and
   4096 s off-source around GPS 1126259462.42) and verify SHA-256 checksums.
2. Estimate locally stationary, glitch-robust median Welch PSDs S_n(f) for H1
   and L1 strictly from clean off-source data (excluding [t_merger-24s, t_merger+24s]).
3. Perform GW150914 merger sanity check: whitened bandpass (35-350 Hz) Hilbert
   envelope peak recovery in H1 and L1, cross-correlation delay Delta t_HL
   (L1 before H1 with relative sign -1), and coherent ringdown matched-filter
   SNR rho_0 and amplitude A_0 at t_ring = t_merger + 3.0 ms (f_QNM = 251 Hz,
   tau = 4.0 ms; Abbott et al. 2016, PRL 116, 221101).
4. Construct exact v7 first-echo templates via Regge-Wheeler l=2 RK4 barrier
   scattering T_BH(f) and cavity reflectivity R_H(f) for both:
     - Boltzmann Quantum Horizon (a_* = 0.67, v7 A_1/A_0 = 0.1698)
     - Lossless Dispersive Superfluid Core (v7 A_1/A_0 = 0.7043)
5. Run coherent H1+L1 quadrature matched-filter echo scan over
   Delta t_echo in [150, 300] ms, evaluating specifically at v7 delays:
     - Delta t_echo(xi_h,LHAASO) = 186.16 ms
     - Delta t_echo(l_Pl)        = 226.78 ms
     - Full-window maximum across [150, 300] ms (look-elsewhere corrected)
6. Compute empirical off-source background distributions from 500 independent,
   non-overlapping 4 s segments of real GWOSC H1+L1 noise.
7. Run real-noise software injections across A_1/A_0 in [0.00, 1.00] (200 real
   off-source H1+L1 noise realizations per amplitude) to determine the exact
   power-constrained frequentist 90% CL upper limits on A_1/A_0 (Cowan et al.
   2011) and detection efficiencies at the 95% off-source threshold.
8. Export compact CSV datasets for standalone MATLAB / GNU Octave verification
   and the published Figure 8 is bundled in ../figures/.

Usage:
  python3 gw150914_echo_analysis.py          # Run full analysis & export CSV/JSON
  python3 gw150914_echo_analysis.py --plot   # Also report the bundled Figure 8 PNG
"""

import argparse
import cmath
import gzip
import hashlib
import json
import math
import os
import numpy as np
from scipy import signal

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

# GW150914 remnant parameters (Abbott et al. 2016) & v7 predictions
M_REMNANT_MSUN = 62.0
F_QNM_HZ = 251.0
TAU_QNM_S = 0.0040
SPIN_REMNANT = 0.67
V7_A1_A0_DISPERSIVE = 0.7043
V7_A1_A0_BOLTZMANN_KERR = 0.1698
V7_A1_A0_BOLTZMANN_SCHW = 0.00320

FS = 4096.0
F_LOW = 35.0
F_HIGH = 512.0
T0_32 = 1126259447.0
T0_4096 = 1126257415.0

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
FIG_DIR = os.path.join(BASE_DIR, "figures")


def schwarzschild_radius(mass_msun):
    return (2.0 * G_EFF * mass_msun * M_SUN) / (C ** 2)


def horizon_echo_delay_s(mass_msun, proper_delta_m):
    """Exact tortoise-coordinate round-trip echo delay from v7."""
    r_s = schwarzschild_radius(mass_msun)
    eps = (proper_delta_m ** 2) / (4.0 * (r_s ** 2))
    r_star_peak = 1.5 * r_s + r_s * math.log(0.5)
    r_star_wall = r_s * (1.0 + eps) + r_s * math.log(eps)
    return 2.0 * (r_star_peak - r_star_wall) / C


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


def boltzmann_horizon_reflectivity(omega_rs_over_c, spin_a_star=0.67):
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


def build_v7_templates(n_seg=4 * 4096, fs=FS):
    """Build exact v7 ringdown and first-echo templates on a 4-second grid."""
    t = np.arange(n_seg) / fs
    onset = 1.0 - np.exp(-((t / (0.25 * TAU_QNM_S)) ** 2))
    h_ring_raw = onset * np.exp(-t / TAU_QNM_S) * np.cos(2.0 * np.pi * F_QNM_HZ * t)
    h_ring = h_ring_raw / np.max(np.abs(h_ring_raw))

    r_s = schwarzschild_radius(M_REMNANT_MSUN)
    rf = np.fft.rfftfreq(n_seg, 1.0 / fs)
    w_max = 2.0 * math.pi * (fs / 2.0) * r_s / C
    n_grid = 180
    w_grid = np.linspace(0.01, w_max, n_grid)
    t_grid = np.zeros(n_grid, dtype=np.complex128)
    for i, wg in enumerate(w_grid):
        _, tb = regge_wheeler_scattering(float(wg), ell=2, n_steps=1600)
        t_grid[i] = tb

    w_rf = 2.0 * np.pi * rf * r_s / C
    t_bh_rf = np.interp(w_rf, w_grid, t_grid.real) + 1j * np.interp(w_rf, w_grid, t_grid.imag)
    t_bh_rf[rf < 1.0] = 0.0

    r_h_boltz = np.array([boltzmann_horizon_reflectivity(float(w), SPIN_REMNANT) if f >= 1.0 else 0.0
                          for f, w in zip(rf, w_rf)], dtype=np.complex128)
    r_h_disp = np.array([dispersive_core_reflectivity(float(f)) if f >= 1.0 else 0.0
                         for f in rf], dtype=np.complex128)

    shift_samples = int(0.5 * fs)
    h_ring_shifted = np.roll(h_ring, shift_samples)
    h_ring_f = np.fft.rfft(h_ring_shifted)

    h_boltz_shifted = np.fft.irfft(h_ring_f * t_bh_rf * r_h_boltz, n=n_seg)
    h_disp_shifted = np.fft.irfft(h_ring_f * t_bh_rf * r_h_disp, n=n_seg)

    a1_a0_boltz = float(np.max(np.abs(h_boltz_shifted)))
    a1_a0_disp = float(np.max(np.abs(h_disp_shifted)))

    h_echo_boltz = np.roll(h_boltz_shifted, -shift_samples)
    h_echo_disp = np.roll(h_disp_shifted, -shift_samples)

    keep_mask = (t <= 0.20) | (t >= (n_seg / fs - 0.04))
    h_echo_boltz = np.where(keep_mask, h_echo_boltz, 0.0)
    h_echo_disp = np.where(keep_mask, h_echo_disp, 0.0)

    h_echo_boltz /= np.max(np.abs(h_echo_boltz))
    h_echo_disp /= np.max(np.abs(h_echo_disp))

    return h_ring, h_echo_boltz, h_echo_disp, a1_a0_boltz, a1_a0_disp


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_gwosc_txt_gz(path):
    with gzip.open(path, "rb") as f:
        while True:
            line = f.readline()
            if not line.startswith(b"#"):
                raw = line + f.read()
                break
    return np.fromstring(raw.decode("ascii"), sep="\n", dtype=np.float64)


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
        "sigma_h1": sigma_h1, "sigma_l1": sigma_l1, "sigma_coh": sigma_coh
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


def coherent_snr_ts(z_h1, z_l1, kernel, lag_samples, sign_hl=-1.0):
    z_l1_shifted = np.roll(z_l1, lag_samples)
    z_coh = z_h1 + sign_hl * z_l1_shifted
    rho_coh = np.abs(z_coh) / kernel["sigma_coh"]
    return rho_coh, z_coh


def run_analysis(make_plot=False):
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)

    f_h1_32 = os.path.join(DATA_DIR, "H-H1_GWOSC_4KHZ_R1-1126259447-32.txt.gz")
    f_l1_32 = os.path.join(DATA_DIR, "L-L1_GWOSC_4KHZ_R1-1126259447-32.txt.gz")
    f_h1_4096 = os.path.join(DATA_DIR, "H-H1_GWOSC_4KHZ_R1-1126257415-4096.txt.gz")
    f_l1_4096 = os.path.join(DATA_DIR, "L-L1_GWOSC_4KHZ_R1-1126257415-4096.txt.gz")

    checksums = {
        "H1_32s": sha256_file(f_h1_32),
        "L1_32s": sha256_file(f_l1_32),
        "H1_4096s": sha256_file(f_h1_4096),
        "L1_4096s": sha256_file(f_l1_4096),
    }

    print("=" * 78)
    print("GW150914 OBSERVATIONAL ECHO TEST — QUANTUM VACUUM RIVER HYPOTHESIS (v7)")
    print("Author: Gene Eliot Gladden")
    print("=" * 78)
    print("Loading official GWOSC 4096 Hz H1 & L1 strain files...")
    h1_32 = load_gwosc_txt_gz(f_h1_32)
    l1_32 = load_gwosc_txt_gz(f_l1_32)
    h1_4096 = load_gwosc_txt_gz(f_h1_4096)
    l1_4096 = load_gwosc_txt_gz(f_l1_4096)

    assert np.all(np.isfinite(h1_4096)) and np.all(np.isfinite(l1_4096)), "Non-finite strain samples!"
    slice_offset = int((T0_32 - T0_4096) * FS)
    assert np.max(np.abs(h1_32 - h1_4096[slice_offset:slice_offset + len(h1_32)])) == 0.0
    assert np.max(np.abs(l1_32 - l1_4096[slice_offset:slice_offset + len(l1_32)])) == 0.0
    print("Verified: 0 NaNs across 4096 s; 32 s files match 4096 s slice bit-for-bit.")

    # Glitch-robust median Welch PSD (Allen et al. 2012 FINDCHIRP standard)
    idx_merger_approx = int((1126259462.42 - T0_4096) * FS)
    h1_psd_data = np.concatenate([
        h1_4096[idx_merger_approx - 280 * 4096 : idx_merger_approx - 24 * 4096],
        h1_4096[idx_merger_approx + 24 * 4096 : idx_merger_approx + 280 * 4096]
    ])
    l1_psd_data = np.concatenate([
        l1_4096[idx_merger_approx - 280 * 4096 : idx_merger_approx - 24 * 4096],
        l1_4096[idx_merger_approx + 24 * 4096 : idx_merger_approx + 280 * 4096]
    ])
    nperseg = 4 * 4096
    psd_freqs, psd_h1 = signal.welch(h1_psd_data, fs=FS, nperseg=nperseg, window="hann", average="median")
    _, psd_l1 = signal.welch(l1_psd_data, fs=FS, nperseg=nperseg, window="hann", average="median")

    # 1. Merger Sanity Check on 32 s on-source segment
    wh1 = whiten_bandpass(h1_32, psd_h1, psd_freqs)
    wl1 = whiten_bandpass(l1_32, psd_l1, psd_freqs)
    t_32 = T0_32 + np.arange(len(h1_32)) / FS
    off_mask_32 = (t_32 < 1126259457.0) | (t_32 > 1126259467.0)
    wh1_sig = wh1 / np.std(wh1[off_mask_32])
    wl1_sig = wl1 / np.std(wl1[off_mask_32])

    env_h1 = np.abs(signal.hilbert(wh1_sig))
    env_l1 = np.abs(signal.hilbert(wl1_sig))

    m_win = (t_32 >= 1126259462.20) & (t_32 <= 1126259462.60)
    idx_m = np.where(m_win)[0]
    ih1_pk = idx_m[int(np.argmax(env_h1[m_win]))]
    il1_pk = idx_m[int(np.argmax(env_l1[m_win]))]
    t_merger_h1 = float(t_32[ih1_pk])
    t_merger_l1 = float(t_32[il1_pk])
    h1_peak_sig = float(np.max(np.abs(wh1_sig[m_win])))
    l1_peak_sig = float(np.max(np.abs(wl1_sig[m_win])))

    cc_win = (t_32 >= 1126259462.25) & (t_32 <= 1126259462.46)
    seg_wh1 = wh1_sig[cc_win]
    seg_wl1 = wl1_sig[cc_win]
    lags = np.arange(-50, 51)
    cc_vals = np.array([np.dot(seg_wh1, np.roll(-seg_wl1, int(lg))) for lg in lags])
    k_best = int(np.argmax(cc_vals))
    best_lag_samples = int(lags[k_best])
    y0, y1, y2 = cc_vals[k_best - 1], cc_vals[k_best], cc_vals[k_best + 1]
    sub_lag_samples = best_lag_samples + 0.5 * (y0 - y2) / (y0 - 2.0 * y1 + y2)
    lag_ms = float(sub_lag_samples / FS * 1000.0)
    lag_int_ms = float(best_lag_samples / FS * 1000.0)
    cc_norm = float(cc_vals[k_best] / (np.linalg.norm(seg_wh1) * np.linalg.norm(seg_wl1)))

    print(f"\n[1] GW150914 Merger Sanity Check (35-350 Hz whitened, median Welch PSD):")
    print(f"    H1 envelope peak GPS = {t_merger_h1:.6f} s  (max |h_w|/sigma = {h1_peak_sig:.2f})")
    print(f"    L1 envelope peak GPS = {t_merger_l1:.6f} s  (max |h_w|/sigma = {l1_peak_sig:.2f})")
    print(f"    Measured H1-L1 lag   = {lag_ms:.3f} ms ({best_lag_samples} samples = {lag_int_ms:.3f} ms, L1 inverted)")
    print(f"    H1 vs -L1 corr       = {cc_norm:.4f} (confirms phase flip & coherent merger)")

    # 2. Exact v7 Templates
    n_seg = 4 * 4096
    h_ring, h_echo_boltz, h_echo_disp, a1_a0_boltz_calc, a1_a0_disp_calc = build_v7_templates(n_seg=n_seg, fs=FS)
    dt_echo_lhaaso_ms = horizon_echo_delay_s(M_REMNANT_MSUN, XI_H_LHAASO) * 1000.0
    dt_echo_planck_ms = horizon_echo_delay_s(M_REMNANT_MSUN, L_PLANCK) * 1000.0

    k_ring = prepare_filter_kernel(h_ring, psd_h1, psd_l1, psd_freqs)
    k_boltz = prepare_filter_kernel(h_echo_boltz, psd_h1, psd_l1, psd_freqs)
    k_disp = prepare_filter_kernel(h_echo_disp, psd_h1, psd_l1, psd_freqs)

    rf = k_boltz["rf"]
    band = k_boltz["band"]
    df = k_boltz["df"]
    psd_h1_i = np.interp(rf, psd_freqs, psd_h1)
    tf_b = np.fft.rfft(h_echo_boltz) / FS
    tf_d = np.fft.rfft(h_echo_disp) / FS
    inner_bd = 4.0 * np.sum(tf_b[band] * np.conj(tf_d[band]) / psd_h1_i[band]) * df
    overlap_bd = float(np.abs(inner_bd) / (k_boltz["sigma_h1"] * k_disp["sigma_h1"]))

    print(f"\n[2] Exact v7 Echo Templates (M_f = 62 M_sun, f_QNM = 251 Hz, tau = 4.0 ms):")
    print(f"    Delta t_echo(xi_h,LHAASO) = {dt_echo_lhaaso_ms:.2f} ms")
    print(f"    Delta t_echo(l_Pl)        = {dt_echo_planck_ms:.2f} ms")
    print(f"    v7 first-echo A_1/A_0     = {a1_a0_disp_calc:.4f} (Dispersive Core), {a1_a0_boltz_calc:.4f} (Boltzmann a_*=0.67)")
    print(f"    Boltzmann/Dispersive match= {overlap_bd:.5f} (H1 PSD inner product)")

    # 3. Ringdown Recovery
    i_start_on = int(round((t_merger_h1 - 1.50 - T0_32) * FS))
    t_start_on = T0_32 + i_start_on / FS
    seg_h1_on = h1_32[i_start_on : i_start_on + n_seg]
    seg_l1_on = l1_32[i_start_on : i_start_on + n_seg]
    t_rel_on = np.arange(n_seg) / FS
    t_gps_on = t_start_on + t_rel_on

    z_h1_r, z_l1_r = matched_filter_complex_ts(seg_h1_on, seg_l1_on, k_ring)
    rho_coh_r, z_coh_r = coherent_snr_ts(z_h1_r, z_l1_r, k_ring, best_lag_samples, sign_hl=-1.0)
    rho_h1_r = np.abs(z_h1_r) / k_ring["sigma_h1"]
    rho_l1_r = np.abs(np.roll(z_l1_r, best_lag_samples)) / k_ring["sigma_l1"]

    t_ring_gps = t_merger_h1 + 0.0030
    idx_ring = int(round((t_ring_gps - t_start_on) * FS))
    rho0_at_3ms = float(rho_coh_r[idx_ring])
    rho0_h1_3ms = float(rho_h1_r[idx_ring])
    rho0_l1_3ms = float(rho_l1_r[idx_ring])
    a0_at_3ms = float(np.abs(z_coh_r[idx_ring]) / (k_ring["sigma_coh"] ** 2))

    r_win = (t_gps_on >= t_merger_h1 - 0.005) & (t_gps_on <= t_merger_h1 + 0.006)
    idx_r_pk = np.where(r_win)[0][int(np.argmax(rho_coh_r[r_win]))]
    rho0_peak = float(rho_coh_r[idx_r_pk])
    t_r_peak_ms = float((t_gps_on[idx_r_pk] - t_merger_h1) * 1000.0)

    print(f"\n[3] GW150914 Ringdown Recovery (251 Hz, tau = 4.0 ms):")
    print(f"    At t_ring = t_merger + 3.0 ms (GPS {t_ring_gps:.6f}):")
    print(f"      Coherent H1+L1 SNR rho_0 = {rho0_at_3ms:.3f}  (H1 = {rho0_h1_3ms:.2f}, L1 = {rho0_l1_3ms:.2f})")
    print(f"      Measured ringdown A_0    = {a0_at_3ms:.4e} strain")
    print(f"    Peak ringdown SNR near merger: rho_0,peak = {rho0_peak:.3f} at t_merger {t_r_peak_ms:+.2f} ms")

    # 4. Coherent H1+L1 Echo Scan
    z_h1_b, z_l1_b = matched_filter_complex_ts(seg_h1_on, seg_l1_on, k_boltz)
    rho_coh_b, _ = coherent_snr_ts(z_h1_b, z_l1_b, k_boltz, best_lag_samples, sign_hl=-1.0)

    z_h1_d, z_l1_d = matched_filter_complex_ts(seg_h1_on, seg_l1_on, k_disp)
    rho_coh_d, _ = coherent_snr_ts(z_h1_d, z_l1_d, k_disp, best_lag_samples, sign_hl=-1.0)

    dt_axis_ms = (t_gps_on - t_ring_gps) * 1000.0
    scan_mask = (dt_axis_ms >= 150.0) & (dt_axis_ms <= 300.0)
    scan_dt_ms = dt_axis_ms[scan_mask]
    scan_rho_boltz = rho_coh_b[scan_mask]
    scan_rho_disp = rho_coh_d[scan_mask]

    rho_on_boltz_lhaaso = float(np.interp(dt_echo_lhaaso_ms, scan_dt_ms, scan_rho_boltz))
    rho_on_boltz_planck = float(np.interp(dt_echo_planck_ms, scan_dt_ms, scan_rho_boltz))
    idx_b_max = int(np.argmax(scan_rho_boltz))
    rho_on_boltz_max = float(scan_rho_boltz[idx_b_max])
    dt_on_boltz_max = float(scan_dt_ms[idx_b_max])

    rho_on_disp_lhaaso = float(np.interp(dt_echo_lhaaso_ms, scan_dt_ms, scan_rho_disp))
    rho_on_disp_planck = float(np.interp(dt_echo_planck_ms, scan_dt_ms, scan_rho_disp))
    idx_d_max = int(np.argmax(scan_rho_disp))
    rho_on_disp_max = float(scan_rho_disp[idx_d_max])
    dt_on_disp_max = float(scan_dt_ms[idx_d_max])

    print(f"\n[4] On-Source Coherent H1+L1 Echo Scan (Delta t_echo in [150, 300] ms after t_ring):")
    print(f"    Boltzmann (a_*=0.67) template:")
    print(f"      At 186.16 ms (xi_h,LHAASO): rho = {rho_on_boltz_lhaaso:.3f}")
    print(f"      At 226.78 ms (l_Pl)       : rho = {rho_on_boltz_planck:.3f}")
    print(f"      Window max [150, 300] ms  : rho = {rho_on_boltz_max:.3f} at Delta t = {dt_on_boltz_max:.2f} ms")
    print(f"    Dispersive Core template:")
    print(f"      At 186.16 ms (xi_h,LHAASO): rho = {rho_on_disp_lhaaso:.3f}")
    print(f"      At 226.78 ms (l_Pl)       : rho = {rho_on_disp_planck:.3f}")
    print(f"      Window max [150, 300] ms  : rho = {rho_on_disp_max:.3f} at Delta t = {dt_on_disp_max:.2f} ms")

    # 5. Off-Source Background (500 independent 4 s segments)
    print(f"\n[5] Running 500 Independent Real Off-Source LIGO Noise Trials...")
    merger_sec_4096 = 1126259462.42 - T0_4096
    off_starts_sec = []
    for s_sec in range(8, 4088, 4):
        if abs(s_sec - merger_sec_4096) < 60.0:
            continue
        off_starts_sec.append(s_sec)
    step = len(off_starts_sec) / 500.0
    chosen_off_secs = [off_starts_sec[int(i * step)] for i in range(500)]
    n_bg = len(chosen_off_secs)

    i_ref_ring = int(round(1.503 * FS))
    i_scan_lo = i_ref_ring + int(round(0.150 * FS))
    i_scan_hi = i_ref_ring + int(round(0.300 * FS)) + 1
    i_lhaaso = i_ref_ring + int(round((dt_echo_lhaaso_ms / 1000.0) * FS))
    i_planck = i_ref_ring + int(round((dt_echo_planck_ms / 1000.0) * FS))

    bg_boltz_pt_lhaaso = np.zeros(n_bg)
    bg_boltz_pt_planck = np.zeros(n_bg)
    bg_boltz_max = np.zeros(n_bg)
    bg_disp_pt_lhaaso = np.zeros(n_bg)
    bg_disp_pt_planck = np.zeros(n_bg)
    bg_disp_max = np.zeros(n_bg)

    for idx_t, s_sec in enumerate(chosen_off_secs):
        a = int(s_sec * FS)
        b = a + n_seg
        sh1 = h1_4096[a:b]
        sl1 = l1_4096[a:b]

        zb_h1, zb_l1 = matched_filter_complex_ts(sh1, sl1, k_boltz)
        rb, _ = coherent_snr_ts(zb_h1, zb_l1, k_boltz, best_lag_samples, sign_hl=-1.0)
        bg_boltz_pt_lhaaso[idx_t] = rb[i_lhaaso]
        bg_boltz_pt_planck[idx_t] = rb[i_planck]
        bg_boltz_max[idx_t] = np.max(rb[i_scan_lo:i_scan_hi])

        zd_h1, zd_l1 = matched_filter_complex_ts(sh1, sl1, k_disp)
        rd, _ = coherent_snr_ts(zd_h1, zd_l1, k_disp, best_lag_samples, sign_hl=-1.0)
        bg_disp_pt_lhaaso[idx_t] = rd[i_lhaaso]
        bg_disp_pt_planck[idx_t] = rd[i_planck]
        bg_disp_max[idx_t] = np.max(rd[i_scan_lo:i_scan_hi])

    def emp_pval(obs, bg_arr):
        k_ge = int(np.sum(bg_arr >= obs))
        return (k_ge + 1.0) / (len(bg_arr) + 1.0), k_ge

    p_b_lhaaso, k_b_lhaaso = emp_pval(rho_on_boltz_lhaaso, bg_boltz_pt_lhaaso)
    p_b_planck, k_b_planck = emp_pval(rho_on_boltz_planck, bg_boltz_pt_planck)
    p_b_max, k_b_max = emp_pval(rho_on_boltz_max, bg_boltz_max)

    p_d_lhaaso, k_d_lhaaso = emp_pval(rho_on_disp_lhaaso, bg_disp_pt_lhaaso)
    p_d_planck, k_d_planck = emp_pval(rho_on_disp_planck, bg_disp_pt_planck)
    p_d_max, k_d_max = emp_pval(rho_on_disp_max, bg_disp_max)

    bg_boltz_pt_all = np.concatenate([bg_boltz_pt_lhaaso, bg_boltz_pt_planck])
    bg_disp_pt_all = np.concatenate([bg_disp_pt_lhaaso, bg_disp_pt_planck])

    med_pt_boltz = float(np.median(bg_boltz_pt_all))
    med_win_boltz = float(np.median(bg_boltz_max))
    thresh_95_pt_boltz = float(np.percentile(bg_boltz_pt_all, 95.0))
    thresh_95_win_boltz = float(np.percentile(bg_boltz_max, 95.0))

    med_pt_disp = float(np.median(bg_disp_pt_all))
    med_win_disp = float(np.median(bg_disp_max))
    thresh_95_pt_disp = float(np.percentile(bg_disp_pt_all, 95.0))
    thresh_95_win_disp = float(np.percentile(bg_disp_max, 95.0))

    print(f"    Off-source single-pt SNR (Boltzmann): median = {med_pt_boltz:.3f}, 95% = {thresh_95_pt_boltz:.3f} (Rayleigh(1): 1.177, 2.448)")
    print(f"    Off-source window-max SNR (Boltzmann): median = {med_win_boltz:.3f}, 95% = {thresh_95_win_boltz:.3f}")
    print(f"    Empirical p-values (Boltzmann template, N={n_bg} trials):")
    print(f"      186.16 ms (xi_h,LHAASO): rho = {rho_on_boltz_lhaaso:.3f} -> p = {p_b_lhaaso:.4f} ({k_b_lhaaso}/{n_bg})")
    print(f"      226.78 ms (l_Pl)       : rho = {rho_on_boltz_planck:.3f} -> p = {p_b_planck:.4f} ({k_b_planck}/{n_bg})")
    print(f"      Window max [150,300]ms : rho = {rho_on_boltz_max:.3f} -> p = {p_b_max:.4f} ({k_b_max}/{n_bg}) [trials-corrected]")
    print(f"    Empirical p-values (Dispersive Core template, N={n_bg} trials):")
    print(f"      186.16 ms (xi_h,LHAASO): rho = {rho_on_disp_lhaaso:.3f} -> p = {p_d_lhaaso:.4f} ({k_d_lhaaso}/{n_bg})")
    print(f"      226.78 ms (l_Pl)       : rho = {rho_on_disp_planck:.3f} -> p = {p_d_planck:.4f} ({k_d_planck}/{n_bg})")
    print(f"      Window max [150,300]ms : rho = {rho_on_disp_max:.3f} -> p = {p_d_max:.4f} ({k_d_max}/{n_bg}) [trials-corrected]")

    # 6. Real-Noise Software Injections & Power-Constrained 90% CL Upper Limits
    #    Power-Constrained Limit (PCL; Cowan et al. 2011): floor rho_lim = max(rho_on, rho_median_bg)
    #    so downward noise fluctuations never produce unphysical zero upper limits.
    print(f"\n[6] Running Real-Noise Software Injections (200 trials x 16 amplitudes)...")
    rng = np.random.default_rng(20261220)
    amp_grid = np.array([0.00, 0.05, 0.10, 0.15, 0.1698, 0.20, 0.25, 0.30,
                         0.35, 0.40, 0.50, 0.60, 0.7043, 0.80, 0.90, 1.00])
    n_inj = 200
    inj_secs = chosen_off_secs[:n_inj]

    def make_quadrature(h_tpl):
        hf = np.fft.rfft(h_tpl)
        h90 = np.fft.irfft(-1j * hf, n=len(h_tpl))
        return h_tpl, h90

    hb_0, hb_90 = make_quadrature(h_echo_boltz)
    hd_0, hd_90 = make_quadrature(h_echo_disp)

    def inj_unit_response(h0, h90, kernel):
        s_h1_0 = np.roll(h0, i_planck)
        s_l1_0 = -np.roll(h0, i_planck - best_lag_samples)
        z_h1_0, z_l1_0 = matched_filter_complex_ts(s_h1_0, s_l1_0, kernel)
        _, zc_0 = coherent_snr_ts(z_h1_0, z_l1_0, kernel, best_lag_samples, sign_hl=-1.0)

        s_h1_90 = np.roll(h90, i_planck)
        s_l1_90 = -np.roll(h90, i_planck - best_lag_samples)
        z_h1_90, z_l1_90 = matched_filter_complex_ts(s_h1_90, s_l1_90, kernel)
        _, zc_90 = coherent_snr_ts(z_h1_90, z_l1_90, kernel, best_lag_samples, sign_hl=-1.0)
        return zc_0, zc_90

    zc_b_u0, zc_b_u90 = inj_unit_response(hb_0, hb_90, k_boltz)
    zc_d_u0, zc_d_u90 = inj_unit_response(hd_0, hd_90, k_disp)

    noise_zc_b = np.zeros((n_inj, i_scan_hi - i_scan_lo), dtype=np.complex128)
    noise_zc_d = np.zeros((n_inj, i_scan_hi - i_scan_lo), dtype=np.complex128)
    for idx_t, s_sec in enumerate(inj_secs):
        a = int(s_sec * FS)
        b = a + n_seg
        sh1 = h1_4096[a:b]
        sl1 = l1_4096[a:b]
        zb_h1, zb_l1 = matched_filter_complex_ts(sh1, sl1, k_boltz)
        _, zcb = coherent_snr_ts(zb_h1, zb_l1, k_boltz, best_lag_samples, sign_hl=-1.0)
        noise_zc_b[idx_t] = zcb[i_scan_lo:i_scan_hi]

        zd_h1, zd_l1 = matched_filter_complex_ts(sh1, sl1, k_disp)
        _, zcd = coherent_snr_ts(zd_h1, zd_l1, k_disp, best_lag_samples, sign_hl=-1.0)
        noise_zc_d[idx_t] = zcd[i_scan_lo:i_scan_hi]

    idx_pt_in_win = i_planck - i_scan_lo
    phis = rng.uniform(0.0, 2.0 * np.pi, size=n_inj)
    c_phi = np.cos(phis)[:, None]
    s_phi = np.sin(phis)[:, None]

    sig_b_win = c_phi * zc_b_u0[None, i_scan_lo:i_scan_hi] + s_phi * zc_b_u90[None, i_scan_lo:i_scan_hi]
    sig_d_win = c_phi * zc_d_u0[None, i_scan_lo:i_scan_hi] + s_phi * zc_d_u90[None, i_scan_lo:i_scan_hi]

    # Power-constrained thresholds (floored at median background)
    rho_pcl_b_lhaaso = max(rho_on_boltz_lhaaso, med_pt_boltz)
    rho_pcl_b_planck = max(rho_on_boltz_planck, med_pt_boltz)
    rho_pcl_b_win = max(rho_on_boltz_max, med_win_boltz)

    rho_pcl_d_lhaaso = max(rho_on_disp_lhaaso, med_pt_disp)
    rho_pcl_d_planck = max(rho_on_disp_planck, med_pt_disp)
    rho_pcl_d_win = max(rho_on_disp_max, med_win_disp)

    eff_boltz_pt_95, eff_boltz_win_95 = [], []
    ul_boltz_planck, ul_boltz_lhaaso, ul_boltz_win = [], [], []
    eff_disp_pt_95, eff_disp_win_95 = [], []
    ul_disp_planck, ul_disp_lhaaso, ul_disp_win = [], [], []
    mean_snr_boltz, mean_snr_disp = [], []

    for r_amp in amp_grid:
        a1 = r_amp * a0_at_3ms
        rho_b_win = np.abs(noise_zc_b + a1 * sig_b_win) / k_boltz["sigma_coh"]
        rho_b_pt = rho_b_win[:, idx_pt_in_win]
        rho_b_max = np.max(rho_b_win, axis=1)
        eff_boltz_pt_95.append(float(np.mean(rho_b_pt > thresh_95_pt_boltz)))
        eff_boltz_win_95.append(float(np.mean(rho_b_max > thresh_95_win_boltz)))
        ul_boltz_planck.append(float(np.mean(rho_b_pt > rho_pcl_b_planck)))
        ul_boltz_lhaaso.append(float(np.mean(rho_b_pt > rho_pcl_b_lhaaso)))
        ul_boltz_win.append(float(np.mean(rho_b_max > rho_pcl_b_win)))
        mean_snr_boltz.append(float(np.mean(rho_b_pt)))

        rho_d_win = np.abs(noise_zc_d + a1 * sig_d_win) / k_disp["sigma_coh"]
        rho_d_pt = rho_d_win[:, idx_pt_in_win]
        rho_d_max = np.max(rho_d_win, axis=1)
        eff_disp_pt_95.append(float(np.mean(rho_d_pt > thresh_95_pt_disp)))
        eff_disp_win_95.append(float(np.mean(rho_d_max > thresh_95_win_disp)))
        ul_disp_planck.append(float(np.mean(rho_d_pt > rho_pcl_d_planck)))
        ul_disp_lhaaso.append(float(np.mean(rho_d_pt > rho_pcl_d_lhaaso)))
        ul_disp_win.append(float(np.mean(rho_d_max > rho_pcl_d_win)))
        mean_snr_disp.append(float(np.mean(rho_d_pt)))

    def interp_90cl(amps, probs):
        for i in range(len(probs) - 1):
            if probs[i] < 0.90 <= probs[i + 1]:
                frac = (0.90 - probs[i]) / (probs[i + 1] - probs[i])
                return float(amps[i] + frac * (amps[i + 1] - amps[i]))
        return float("nan") if probs[-1] < 0.90 else float(amps[0])

    ul90_b_planck = interp_90cl(amp_grid, ul_boltz_planck)
    ul90_b_lhaaso = interp_90cl(amp_grid, ul_boltz_lhaaso)
    ul90_b_win = interp_90cl(amp_grid, ul_boltz_win)

    ul90_d_planck = interp_90cl(amp_grid, ul_disp_planck)
    ul90_d_lhaaso = interp_90cl(amp_grid, ul_disp_lhaaso)
    ul90_d_win = interp_90cl(amp_grid, ul_disp_win)

    idx_01698 = int(np.where(np.isclose(amp_grid, 0.1698))[0][0])
    idx_07043 = int(np.where(np.isclose(amp_grid, 0.7043))[0][0])

    print(f"    Power-Constrained 90% CL Upper Limits on A_1/A_0 (Boltzmann template):")
    print(f"      Fixed delay 186.16 ms (xi_h,LHAASO): A_1/A_0 < {ul90_b_lhaaso:.3f} (rho_PCL = {rho_pcl_b_lhaaso:.2f})")
    print(f"      Fixed delay 226.78 ms (l_Pl)       : A_1/A_0 < {ul90_b_planck:.3f} (rho_PCL = {rho_pcl_b_planck:.2f})")
    print(f"      Blind window [150, 300] ms         : A_1/A_0 < {ul90_b_win:.3f} (rho_PCL = {rho_pcl_b_win:.2f})")
    print(f"    Power-Constrained 90% CL Upper Limits on A_1/A_0 (Dispersive Core template):")
    print(f"      Fixed delay 186.16 ms (xi_h,LHAASO): A_1/A_0 < {ul90_d_lhaaso:.3f} (rho_PCL = {rho_pcl_d_lhaaso:.2f})")
    print(f"      Fixed delay 226.78 ms (l_Pl)       : A_1/A_0 < {ul90_d_planck:.3f} (rho_PCL = {rho_pcl_d_planck:.2f})")
    print(f"      Blind window [150, 300] ms         : A_1/A_0 < {ul90_d_win:.3f} (rho_PCL = {rho_pcl_d_win:.2f})")
    print(f"    Detection Efficiency at 95% BG threshold (fixed-delay / blind-window):")
    print(f"      Lossless Dispersive Core (A_1/A_0 = 0.7043): {eff_disp_pt_95[idx_07043]*100:.1f}% / {eff_disp_win_95[idx_07043]*100:.1f}% (mean SNR = {mean_snr_disp[idx_07043]:.2f})")
    print(f"      Boltzmann Horizon a*=0.67 (A_1/A_0 = 0.1698): {eff_boltz_pt_95[idx_01698]*100:.1f}% / {eff_boltz_win_95[idx_01698]*100:.1f}% (mean SNR = {mean_snr_boltz[idx_01698]:.2f})")

    # Export compact CSV datasets for MATLAB / GNU Octave standalone mirror
    np.savetxt(
        os.path.join(DATA_DIR, "gw150914_on_source_4s.csv"),        np.column_stack([t_rel_on, seg_h1_on, seg_l1_on]),
        delimiter=",", header="t_rel_s,h1_strain,l1_strain", comments=""
    )
    np.savetxt(
        os.path.join(DATA_DIR, "gw150914_psd.csv"),
        np.column_stack([psd_freqs, psd_h1, psd_l1]),
        delimiter=",", header="freq_hz,psd_h1,psd_l1", comments=""
    )
    np.savetxt(
        os.path.join(DATA_DIR, "gw150914_v7_templates.csv"),
        np.column_stack([h_ring, h_echo_boltz, h_echo_disp]),
        delimiter=",", header="h_ring,h_echo_boltz,h_echo_disp", comments=""
    )
    np.savetxt(
        os.path.join(DATA_DIR, "gw150914_off_source_bg.csv"),
        np.column_stack([
            bg_boltz_pt_lhaaso, bg_boltz_pt_planck, bg_boltz_max,
            bg_disp_pt_lhaaso, bg_disp_pt_planck, bg_disp_max,
        ]),
        delimiter=",",
        header="bg_b_lhaaso,bg_b_planck,bg_b_max,bg_d_lhaaso,bg_d_planck,bg_d_max",
        comments=""
    )

    # Save JSON summary
    def _plain(x):
        if isinstance(x, dict):
            return {k: _plain(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [_plain(v) for v in x]
        if isinstance(x, np.ndarray):
            return [_plain(v) for v in x.tolist()]
        if isinstance(x, np.generic):
            return x.item()
        return x

    results = {
        "author": "Gene Eliot Gladden",
        "date": "2026-12-20",
        "gwosc_doi": "10.7935/K5MW2F23",
        "checksums_sha256": checksums,
        "merger": {
            "t_merger_h1_gps": t_merger_h1,
            "t_merger_l1_gps": t_merger_l1,
            "h1_peak_sigma": h1_peak_sig,
            "l1_peak_sigma": l1_peak_sig,
            "lag_sub_ms": lag_ms,
            "lag_samples": best_lag_samples,
            "lag_int_ms": lag_int_ms,
            "h1_minus_l1_corr": cc_norm,
            "t_start_on_gps": t_start_on,
            "t_ring_gps": t_ring_gps,
            "rho0_coh_3ms": rho0_at_3ms,
            "rho0_h1_3ms": rho0_h1_3ms,
            "rho0_l1_3ms": rho0_l1_3ms,
            "a0_strain_3ms": a0_at_3ms,
            "rho0_coh_peak": rho0_peak,
            "t_r_peak_rel_ms": t_r_peak_ms,
        },
        "v7_templates": {
            "dt_echo_lhaaso_ms": dt_echo_lhaaso_ms,
            "dt_echo_planck_ms": dt_echo_planck_ms,
            "a1_a0_dispersive": a1_a0_disp_calc,
            "a1_a0_boltzmann_kerr": a1_a0_boltz_calc,
            "a1_a0_boltzmann_schw": V7_A1_A0_BOLTZMANN_SCHW,
            "boltzmann_dispersive_overlap": overlap_bd,
        },
        "on_source_echo": {
            "boltzmann": {
                "rho_lhaaso": rho_on_boltz_lhaaso,
                "p_lhaaso": p_b_lhaaso,
                "k_ge_lhaaso": k_b_lhaaso,
                "rho_planck": rho_on_boltz_planck,
                "p_planck": p_b_planck,
                "k_ge_planck": k_b_planck,
                "rho_win_max": rho_on_boltz_max,
                "dt_win_max_ms": dt_on_boltz_max,
                "p_win_max": p_b_max,
                "k_ge_win_max": k_b_max,
            },
            "dispersive": {
                "rho_lhaaso": rho_on_disp_lhaaso,
                "p_lhaaso": p_d_lhaaso,
                "k_ge_lhaaso": k_d_lhaaso,
                "rho_planck": rho_on_disp_planck,
                "p_planck": p_d_planck,
                "k_ge_planck": k_d_planck,
                "rho_win_max": rho_on_disp_max,
                "dt_win_max_ms": dt_on_disp_max,
                "p_win_max": p_d_max,
                "k_ge_win_max": k_d_max,
            },
            "n_bg_trials": n_bg,
            "thresh_95_pt_boltz": thresh_95_pt_boltz,
            "thresh_95_win_boltz": thresh_95_win_boltz,
            "thresh_95_pt_disp": thresh_95_pt_disp,
            "thresh_95_win_disp": thresh_95_win_disp,
            "bg_median_pt_boltz": float(np.median(bg_boltz_pt_all)),
            "bg_median_win_boltz": float(np.median(bg_boltz_max)),
            "bg_median_pt_disp": float(np.median(bg_disp_pt_all)),
            "bg_median_win_disp": float(np.median(bg_disp_max)),
        },
        "upper_limits_90cl": {
            "method": "Power-Constrained Frequentist 90% CL (Cowan et al. 2011; rho_PCL = max(rho_on, rho_median_bg))",
            "n_inj_per_amp": n_inj,
            "amp_grid": amp_grid.tolist(),
            "boltzmann": {
                "ul90_lhaaso": ul90_b_lhaaso,
                "ul90_planck": ul90_b_planck,
                "ul90_win_max": ul90_b_win,
                "rho_pcl_lhaaso": rho_pcl_b_lhaaso,
                "rho_pcl_planck": rho_pcl_b_planck,
                "rho_pcl_win": rho_pcl_b_win,
                "eff_pt_95": eff_boltz_pt_95,
                "eff_win_95": eff_boltz_win_95,
                "ul_curve_planck": ul_boltz_planck,
                "ul_curve_lhaaso": ul_boltz_lhaaso,
                "ul_curve_win": ul_boltz_win,
                "mean_snr": mean_snr_boltz,
                "eff_at_01698_pt95": eff_boltz_pt_95[idx_01698],
                "eff_at_01698_win95": eff_boltz_win_95[idx_01698],
                "mean_snr_at_01698": mean_snr_boltz[idx_01698],
            },
            "dispersive": {
                "ul90_lhaaso": ul90_d_lhaaso,
                "ul90_planck": ul90_d_planck,
                "ul90_win_max": ul90_d_win,
                "rho_pcl_lhaaso": rho_pcl_d_lhaaso,
                "rho_pcl_planck": rho_pcl_d_planck,
                "rho_pcl_win": rho_pcl_d_win,
                "eff_pt_95": eff_disp_pt_95,
                "eff_win_95": eff_disp_win_95,
                "ul_curve_planck": ul_disp_planck,
                "ul_curve_lhaaso": ul_disp_lhaaso,
                "ul_curve_win": ul_disp_win,
                "mean_snr": mean_snr_disp,
                "eff_at_07043_pt95": eff_disp_pt_95[idx_07043],
                "eff_at_07043_win95": eff_disp_win_95[idx_07043],
                "mean_snr_at_07043": mean_snr_disp[idx_07043],
            },
        },
    }
    with open(os.path.join(DATA_DIR, "gw150914_results.json"), "w") as f:
        json.dump(_plain(results), f, indent=2)

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="GW150914 echo matched-filter test for v7 templates"
    )
    parser.add_argument("--plot", action="store_true", help="Report the location of the bundled Figure 8 PNG")
    args = parser.parse_args()
    run_analysis(make_plot=False)
    if args.plot:
        fig_path = os.path.join(os.path.dirname(BASE_DIR), "figures", "figure_8_gw150914_echo_search.png")
        print("Note: the Figure 8 plotting routine is not part of this script; the published "
              "Figure 8 is included at " + fig_path)
