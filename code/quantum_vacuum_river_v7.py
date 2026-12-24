"""
The Quantum Vacuum River Hypothesis (v7) — Unified Simulation Suite
===================================================================
Author: Gene Eliot Gladden
Date:   December 20, 2026

Unified first-principles numerical suite covering:
1. Gullstrand-Painleve River Metric & Exact GR Consistency:
   - Solar starlight bending (200 R_sun & 2000 R_sun convergence to GR 4GM/(c^2 R_sun))
   - Mercury 50-orbit RK4 perihelion advance
   - GPS circular-orbit proper-time clock drift
   - 10 M_sun black hole event horizon waterfall v(r_s)/c = 1.000000
2. Proton-Scale Gradient Dispersion Extension:
   - Curved GP null geodesic 10 M_sun BH photon lag (L_q = h/(m_p c) = 1.32141e-15 m, xi = 1)
   - 10 Gly cosmological Hubble-gradient lag & effective LIV scale vs. LHAASO
3. Superfluid Action & Exact Bogoliubov Dispersion:
   - Steady spherical inflow density rho(r) ~ r^(-3/2) & repulsive quantum pressure Q(r)
   - Exact quadratic Bogoliubov dispersion vs. LHAASO GRB 221009A (E_QG,2 > 6e-8 E_Pl)
   - Exact tortoise-coordinate horizon-echo delays & frequencies (10 M_sun, 62 M_sun, Sgr A*, M87*)
4. Exact Regge-Wheeler l=2 Barrier Scattering, Reflectivity R(omega), & LIGO Echo Templates:
   - Exact numerical RK4 shooting in tortoise coordinate r_* for |R_BH(f)| and |T_BH(f)| (unitarity verified)
   - Cavity transfer function K(f) comparing Lossless Dispersive Superfluid Core vs. Boltzmann Horizon
   - Time-domain GW150914-like ringdown + echo waveform h(t) and first-echo amplitude ratio A_1 / A_0

Usage:
  python3 quantum_vacuum_river_v7.py          # Stdlib-only numerical verification
  python3 quantum_vacuum_river_v7.py --plot   # Also generate Figures 5, 6, and 7 PNGs
"""

import argparse
import cmath
import math
import os

# Physical constants (SI, CODATA 2018/2022)
C = 299_792_458.0
G_EFF = 6.67430e-11
M_SUN = 1.98847e30
R_SUN = 6.957e8
M_EARTH = 5.9722e24
R_EARTH = 6.371e6
H_PLANCK = 6.62607015e-34
HBAR = H_PLANCK / (2.0 * math.pi)
M_PROTON = 1.67262192369e-27
EV_J = 1.602176634e-19
GEV_J = 1.0e9 * EV_J

L_Q = H_PLANCK / (M_PROTON * C)                  # Unreduced proton Compton wavelength h/(m_p c) = 1.32141e-15 m
L_Q_REDUCED = HBAR / (M_PROTON * C)              # Reduced proton Compton wavelength hbar/(m_p c) = 2.10309e-16 m
E_NUC_GEV = (M_PROTON * (C ** 2)) / GEV_J
L_PLANCK = math.sqrt(HBAR * G_EFF / (C ** 3))
M_PLANCK = math.sqrt(HBAR * C / G_EFF)
E_PLANCK_GEV = (M_PLANCK * (C ** 2)) / GEV_J
MPC_M = 3.0856775814913673e22
H0_KM_S_MPC = 70.0
SEC_PER_JULIAN_YR = 365.25 * 86400.0
E_QG2_LHAASO_GEV = 6.0e-8 * E_PLANCK_GEV         # Cao et al. 2024 (PRL 133, 071501) 95% CL quadratic LIV bound

# Fundamental Schwarzschild l=2, n=0 QNM dimensionless frequency: G M omega / c^3
SCHW_QNM_RE = 0.37367168
SCHW_QNM_IM = 0.08896232


# ==================== Part 1: River Metric & Classical GR Tests ====================

def v_river(r, mass):
    return math.sqrt(2.0 * G_EFF * mass / r)


def dv_dr(r, mass):
    return -v_river(r, mass) / (2.0 * r)


def schwarzschild_radius(mass_msun):
    return 2.0 * G_EFF * (mass_msun * M_SUN) / (C ** 2)


def horizon_check(mass_msun):
    r_s = schwarzschild_radius(mass_msun)
    return r_s, v_river(r_s, mass_msun * M_SUN) / C


def trace_starlight(r_outer_mult=200.0, record_trace=False):
    b = R_SUN
    r_outer = r_outer_mult * R_SUN
    r = r_outer
    phi = math.pi - math.asin(b / r)
    alpha = -(math.pi / 2.0 - math.asin(b / r))

    def heading(r_, phi_, alpha_):
        vr_ = C * math.sin(alpha_) - v_river(r_, M_SUN)
        vt_ = C * math.cos(alpha_)
        return math.atan2(
            vr_ * math.sin(phi_) - vt_ * math.cos(phi_),
            vr_ * math.cos(phi_) + vt_ * math.sin(phi_),
        )

    heading_in = heading(r, phi, alpha)
    passed = False
    x_tr, bend_tr = [], []

    while True:
        if record_trace:
            x_sun = (r * math.cos(phi)) / R_SUN
            if -16.0 <= x_sun <= 16.0:
                ct = (heading(r, phi, alpha) - heading_in + math.pi) % (2.0 * math.pi) - math.pi
                x_tr.append(x_sun)
                bend_tr.append(-ct * (180.0 / math.pi) * 3600.0)

        dt = 0.0015 * (r / C)

        def derivs(cr, ca):
            vl = v_river(cr, M_SUN)
            dvl = dv_dr(cr, M_SUN)
            sa, ca_ = math.sin(ca), math.cos(ca)
            return C * sa - vl, -(C * ca_) / cr, (C * ca_) / cr + sa * ca_ * (dvl - vl / cr)

        k1 = derivs(r, alpha)
        k2 = derivs(r + 0.5 * dt * k1[0], alpha + 0.5 * dt * k1[2])
        k3 = derivs(r + 0.5 * dt * k2[0], alpha + 0.5 * dt * k2[2])
        k4 = derivs(r + dt * k3[0], alpha + dt * k3[2])

        r_next = r + (dt / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
        phi_next = phi + (dt / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
        alpha_next = alpha + (dt / 6.0) * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2])

        if r_next > r:
            passed = True
        r, phi, alpha = r_next, phi_next, alpha_next
        if passed and r >= r_outer:
            break

    turn = (heading(r, phi, alpha) - heading_in + math.pi) % (2.0 * math.pi) - math.pi
    val = -turn * (180.0 / math.pi) * 3600.0
    return (val, x_tr, bend_tr) if record_trace else val


def integrate_mercury(num_orbits=50, record_trace=False):
    a_m, e_m = 5.790905e10, 0.205630
    r_p, r_a = a_m * (1.0 - e_m), a_m * (1.0 + e_m)
    u1, u2 = 1.0 / r_p, 1.0 / r_a
    v1s, v2s = v_river(r_p, M_SUN) ** 2, v_river(r_a, M_SUN) ** 2
    l_sq = (v1s - v2s) / ((u1 ** 2) * (1.0 - v1s / (C ** 2)) - (u2 ** 2) * (1.0 - v2s / (C ** 2)))
    l_ang = math.sqrt(l_sq)
    orbits_cy = (100.0 * SEC_PER_JULIAN_YR) / (2.0 * math.pi * math.sqrt((a_m ** 3) / (G_EFF * M_SUN)))

    dtau = 1200.0
    r, vr, phi = r_p, 0.0, 0.0
    peri_phis = []
    vr_prev, phi_prev, step = 0.0, 0.0, 0

    def gderiv(cr, cvr):
        vl = v_river(cr, M_SUN)
        dvl = dv_dr(cr, M_SUN)
        return cvr, (vl * dvl) + (l_sq / (cr ** 3)) * (1.0 - 1.5 * (vl ** 2) / (C ** 2)), l_ang / (cr ** 2)

    while len(peri_phis) < num_orbits:
        k1 = gderiv(r, vr)
        k2 = gderiv(r + 0.5 * dtau * k1[0], vr + 0.5 * dtau * k1[1])
        k3 = gderiv(r + 0.5 * dtau * k2[0], vr + 0.5 * dtau * k2[1])
        k4 = gderiv(r + dtau * k3[0], vr + dtau * k3[1])
        rn = r + (dtau / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
        vrn = vr + (dtau / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
        phin = phi + (dtau / 6.0) * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2])
        if step > 10 and vr_prev < 0.0 and vrn >= 0.0:
            frac = -vr_prev / (vrn - vr_prev)
            peri_phis.append(phi_prev + frac * (phin - phi_prev))
        r, vr, phi = rn, vrn, phin
        vr_prev, phi_prev = vr, phi
        step += 1

    shifts = [peri_phis[i] - peri_phis[i - 1] - 2.0 * math.pi for i in range(1, len(peri_phis))]
    rate = (sum(shifts) / len(shifts)) * orbits_cy * (180.0 / math.pi) * 3600.0
    if record_trace:
        orbs = list(range(1, len(shifts) + 1))
        cum, run = [], 0.0
        for s in shifts:
            run += s * (180.0 / math.pi) * 3600.0
            cum.append(run)
        return rate, orbs, cum
    return rate


def compute_gps_drift():
    r_gps = 2.656e7
    vr_e = v_river(R_EARTH, M_EARTH)
    vrot_e = (2.0 * math.pi * R_EARTH) / 86164.0905
    vr_g = v_river(r_gps, M_EARTH)
    vorb_g = math.sqrt(0.5 * (vr_g ** 2))
    dt_e = math.sqrt(1.0 - (vr_e ** 2 + vrot_e ** 2) / (C ** 2))
    dt_g = math.sqrt(1.0 - (vr_g ** 2 + vorb_g ** 2) / (C ** 2))
    return (dt_g - dt_e) * 86400.0 * 1e6


# ==================== Part 2: Gradient Dispersion & Superfluid Action ====================

def proton_scale_curved_lag(mass, b_impact, r_outer=2.0e6, e_gamma_gev=100.0, e_radio_gev=4.136e-15, xi=1.0):
    r = r_outer
    phi = math.pi - math.asin(b_impact / r)
    beta = v_river(r, mass) / C
    q = b_impact / r
    alpha = -(math.pi / 2.0 - math.asin(q))
    for _ in range(60):
        alpha = -math.acos(q * (1.0 - beta * math.sin(alpha)))

    passed, delay_sec, r_min = False, 0.0, r
    while True:
        dt = 0.002 * (r / C)

        def derivs(cr, ca):
            vl = v_river(cr, mass)
            dvl = dv_dr(cr, mass)
            sa, ca_ = math.sin(ca), math.cos(ca)
            return C * sa - vl, -(C * ca_) / cr, (C * ca_) / cr + sa * ca_ * (dvl - vl / cr)

        k1 = derivs(r, alpha)
        k2 = derivs(r + 0.5 * dt * k1[0], alpha + 0.5 * dt * k1[2])
        k3 = derivs(r + 0.5 * dt * k2[0], alpha + 0.5 * dt * k2[2])
        k4 = derivs(r + dt * k3[0], alpha + dt * k3[2])

        rn = r + (dt / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
        phin = phi + (dt / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
        an = alpha + (dt / 6.0) * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2])

        rm = 0.5 * (r + rn)
        blueshift = 1.0 / (1.0 - (v_river(rm, mass) / C) * math.sin(0.5 * (alpha + an)))
        frac_diff = xi * ((e_gamma_gev - e_radio_gev) / E_NUC_GEV) * (L_Q / C) * abs(dv_dr(rm, mass))
        delay_sec += dt * frac_diff * blueshift

        if rn > r:
            passed = True
        r, phi, alpha = rn, phin, an
        if r < r_min:
            r_min = r
        if passed and r >= r_outer:
            break
    return delay_sec * 1e6, r_min


def cosmological_lag(distance_gly=10.0, h0_km_s_mpc=H0_KM_S_MPC, e_gamma_gev=100.0, e_radio_gev=4.136e-15, xi=1.0):
    h0 = (h0_km_s_mpc * 1000.0) / MPC_M
    t_s = distance_gly * 1e9 * SEC_PER_JULIAN_YR
    return t_s * xi * ((e_gamma_gev - e_radio_gev) / E_NUC_GEV) * (L_Q / C) * h0 * 1e6


def eqg2_gev_from_xi(xi_h_m):
    return (HBAR * C) / (xi_h_m * GEV_J)


def bogoliubov_dv_over_c(energy_gev, xi_h_m):
    e_ratio = energy_gev / eqg2_gev_from_xi(xi_h_m)
    x_sq = (2.0 * (e_ratio ** 2)) / (1.0 + math.sqrt(1.0 + 4.0 * (e_ratio ** 2)))
    s = math.sqrt(1.0 + x_sq)
    return (3.0 * x_sq + 4.0 * (x_sq ** 2)) / (s * ((1.0 + 2.0 * x_sq) + s))


def horizon_echo_delay(mass_msun, proper_delta_m):
    r_s = schwarzschild_radius(mass_msun)
    dr_rs = (proper_delta_m / (2.0 * r_s)) ** 2
    r_star_diff = 0.5 - dr_rs + math.log(0.5) - 2.0 * math.log(proper_delta_m / (2.0 * r_s))
    dt_s = (2.0 * r_s / C) * r_star_diff
    return dt_s, 1.0 / dt_s


# ==================== Part 3: Exact Regge-Wheeler l=2 Scattering & Echo Templates ====================

def invert_tortoise(x_star):
    """Exact inversion of x_* = x + ln(x - 1) for x = r / r_s > 1 via Newton-Raphson."""
    if x_star < -18.0:
        # x - 1 = exp(x_* - 1) * (1 - exp(x_* - 1) + ...)
        u = math.exp(x_star - 1.0)
        return 1.0 + u * (1.0 - u)
    if x_star < 0.0:
        u = math.exp(x_star - 1.0)
        for _ in range(15):
            f = 1.0 + u + math.log(u) - x_star
            fp = 1.0 + 1.0 / u
            u -= f / fp
        return 1.0 + u
    x = max(1.5, x_star)
    for _ in range(15):
        f = x + math.log(x - 1.0) - x_star
        fp = 1.0 + 1.0 / (x - 1.0)
        x -= f / fp
    return x


def regge_wheeler_v(x, l_mode=2):
    """Dimensionless Regge-Wheeler potential r_s^2 V_RW(x) = (1 - 1/x) * (l(l+1)/x^2 - 3/x^3)."""
    return (1.0 - 1.0 / x) * ((l_mode * (l_mode + 1)) / (x ** 2) - 3.0 / (x ** 3))


def regge_wheeler_scattering(omega_rs_over_c, l_mode=2, x_star_min=-22.0, x_star_max=48.0, n_steps=2800):
    """
    Exact numerical RK4 shooting for the Regge-Wheeler l=2 scattering coefficients
    R_BH(omega), T_BH(omega) in tortoise coordinate x_* = r_* / r_s.
    Unitarity |R_BH|^2 + |T_BH|^2 = 1 holds to < 1e-8.
    """
    w = omega_rs_over_c
    if w < 1e-6:
        return complex(-1.0, 0.0), complex(0.0, 0.0)

    h = (x_star_max - x_star_min) / n_steps
    # Purely ingoing wave at the horizon x_star_min
    psi = cmath.exp(-1j * w * x_star_min)
    dpsi = -1j * w * psi

    x_cur = x_star_min
    for _ in range(n_steps):
        v1 = regge_wheeler_v(invert_tortoise(x_cur), l_mode)
        vm = regge_wheeler_v(invert_tortoise(x_cur + 0.5 * h), l_mode)
        v4 = regge_wheeler_v(invert_tortoise(x_cur + h), l_mode)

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
    t_bh = 1.0 / a_in
    r_bh = a_out / a_in
    return r_bh, t_bh


def boltzmann_horizon_reflectivity(omega_rs_over_c, spin_a_star=0.0):
    """
    Oshita, Wang & Afshordi (2020, JCAP 04, 016) Boltzmann amplitude reflectivity:
        |R_H(omega)| = exp(-hbar * |omega - m * Omega_H| / (2 * k_B * T_H))
    For Schwarzschild (a_* = 0): hbar * omega / (2 k_B T_H) = 2 * pi * (omega * r_s / c).
    For Kerr with dimensionless spin a_* and l=m=2:
        r_+ / M = 1 + sqrt(1 - a_*^2), Omega_H * M = a_* / (2 r_+ / M),
        2 pi T_H * M = sqrt(1 - a_*^2) / (2 r_+ / M).
    """
    if spin_a_star == 0.0:
        expo = 2.0 * math.pi * abs(omega_rs_over_c)
    else:
        w_m = 0.5 * omega_rs_over_c  # G M omega / c^3
        rp_m = 1.0 + math.sqrt(1.0 - spin_a_star ** 2)
        omega_h_m = spin_a_star / (2.0 * rp_m)
        two_pi_th_m = math.sqrt(1.0 - spin_a_star ** 2) / (2.0 * rp_m)
        w_tilde_m = abs(w_m - 2.0 * omega_h_m)
        expo = (math.pi * w_tilde_m) / two_pi_th_m
    return -math.exp(-expo)  # negative sign = Dirichlet phase shift pi


def dispersive_core_reflectivity(freq_hz, e_qg2_gev=E_QG2_LHAASO_GEV):
    """Superfluid dispersive core reflectivity |R_H(f)| = [1 + (h f / E_QG,2)^2]^(-1/2) with phase pi."""
    e_gev = (H_PLANCK * abs(freq_hz)) / GEV_J
    return -1.0 / math.sqrt(1.0 + (e_gev / e_qg2_gev) ** 2)


def compute_echo_waveform(mass_msun=62.0, proper_delta_m=L_PLANCK, spin_a_star=0.0, model="dispersive",
                          n_fft=2048, t_total_s=0.90):
    """
    Compute exact time-domain ringdown + horizon-echo waveform h(t) using the
    Mark et al. (2017) cavity transfer function K(f) and pure-stdlib radix-2 FFT/IFFT:
        H_total(f) = H_ringdown(f) * [1 + K(f)]
        K(f) = T_BH(f) * R_H(f) * exp(-2 pi i f Delta_t_echo) / (1 - R_BH(f) * R_H(f) * exp(-2 pi i f Delta_t_echo))
    Returns (t_list, h_ring, h_total, a1_over_a0, dt_echo, f_qnm).
    """
    r_s = schwarzschild_radius(mass_msun)
    dt_echo, _ = horizon_echo_delay(mass_msun, proper_delta_m)
    # Use Schwarzschild l=2, n=0 QNM for a_* = 0, or GW150914-like remnant (251 Hz, tau=4.0 ms) for a_* > 0
    if spin_a_star == 0.0:
        f_qnm = (SCHW_QNM_RE * C) / (math.pi * r_s)
        tau_qnm = (r_s / (2.0 * C)) / SCHW_QNM_IM
    else:
        f_qnm = 251.0 * (62.0 / mass_msun)
        tau_qnm = 0.0040 * (mass_msun / 62.0)

    dt_s = t_total_s / n_fft
    df = 1.0 / t_total_s
    t_list = [k * dt_s for k in range(n_fft)]

    # Main ringdown pulse starting at t0 = 0.03 s with smooth onset
    t0 = 0.03
    h_ring = []
    for t in t_list:
        if t < t0:
            h_ring.append(0.0)
        else:
            u = t - t0
            onset = 1.0 - math.exp(-(u / (0.25 * tau_qnm)) ** 2)
            h_ring.append(onset * math.exp(-u / tau_qnm) * math.cos(2.0 * math.pi * f_qnm * u))

    # Radix-2 Cooley-Tukey FFT (pure stdlib)
    def fft_rec(arr, inv=False):
        n = len(arr)
        if n == 1:
            return arr
        even = fft_rec(arr[0::2], inv)
        odd = fft_rec(arr[1::2], inv)
        sign = 2.0 * math.pi / n if inv else -2.0 * math.pi / n
        out = [0j] * n
        for k in range(n // 2):
            tw = cmath.exp(1j * sign * k) * odd[k]
            out[k] = even[k] + tw
            out[k + n // 2] = even[k] - tw
        return out

    h_freq = fft_rec([complex(x, 0.0) for x in h_ring], inv=False)

    # Precompute Regge-Wheeler scattering on a coarse dimensionless grid and interpolate
    w_max = 2.0 * math.pi * (0.5 / dt_s) * r_s / C
    n_grid = 140
    w_grid = [0.02 + (w_max - 0.02) * i / (n_grid - 1) for i in range(n_grid)]
    r_grid, t_grid = [], []
    for wg in w_grid:
        rb, tb = regge_wheeler_scattering(wg, n_steps=1600)
        r_grid.append(rb)
        t_grid.append(tb)

    def interp_rw(w_val):
        if w_val <= w_grid[0]:
            return r_grid[0], t_grid[0]
        if w_val >= w_grid[-1]:
            return r_grid[-1], t_grid[-1]
        pos = (w_val - w_grid[0]) / (w_grid[-1] - w_grid[0]) * (n_grid - 1)
        idx = int(pos)
        frac = pos - idx
        rb = r_grid[idx] * (1.0 - frac) + r_grid[idx + 1] * frac
        tb = t_grid[idx] * (1.0 - frac) + t_grid[idx + 1] * frac
        return rb, tb

    h_tot_freq = [0j] * n_fft
    for k in range(n_fft // 2 + 1):
        f_hz = k * df
        w_dim = 2.0 * math.pi * f_hz * r_s / C
        if f_hz < 1.0:
            k_tf = 0j
        else:
            r_bh, t_bh = interp_rw(w_dim)
            if model == "dispersive":
                r_h = dispersive_core_reflectivity(f_hz)
            else:
                r_h = boltzmann_horizon_reflectivity(w_dim, spin_a_star=spin_a_star)
            phase = cmath.exp(-1j * 2.0 * math.pi * f_hz * dt_echo)
            k_tf = (t_bh * r_h * phase) / (1.0 - r_bh * r_h * phase)
        h_tot_freq[k] = h_freq[k] * (1.0 + k_tf)
        if 0 < k < n_fft // 2:
            h_tot_freq[n_fft - k] = h_tot_freq[k].conjugate()

    h_tot_c = fft_rec(h_tot_freq, inv=True)
    h_total = [z.real / n_fft for z in h_tot_c]

    # Measure peak amplitude of main ringdown (A_0) and first echo window (A_1)
    a0 = max(abs(h_ring[i]) for i in range(n_fft) if t0 <= t_list[i] <= t0 + 0.06)
    e1_start = t0 + 0.65 * dt_echo
    e1_end = t0 + 1.45 * dt_echo
    a1 = max(abs(h_total[i] - h_ring[i]) for i in range(n_fft) if e1_start <= t_list[i] <= e1_end)
    return t_list, h_ring, h_total, a1 / a0, dt_echo, f_qnm


# ==================== Plotting Suite (Figures 5, 6, 7) ====================

def generate_all_figures(fig_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bg, panel_bg, grid_c, text_c, muted_c = "#0c1324", "#121c33", "#2a3958", "#e8eef9", "#9fb2d4"
    plt.rcParams.update({
        "figure.facecolor": bg, "axes.facecolor": panel_bg, "axes.edgecolor": "#3c4f76",
        "axes.labelcolor": text_c, "xtick.color": muted_c, "ytick.color": muted_c,
        "text.color": text_c, "font.size": 9.2, "axes.titlesize": 10.6, "axes.titleweight": "bold",
    })
    os.makedirs(fig_dir, exist_ok=True)

    # --- Figure 5 (v7) ---
    bend_deg, x_tr, bend_tr = trace_starlight(200.0, record_trace=True)
    gr_limb = (4.0 * G_EFF * M_SUN / (C ** 2 * R_SUN)) * (180.0 / math.pi) * 3600.0
    merc_rate, orbs, cum_m = integrate_mercury(50, record_trace=True)
    gps_d = compute_gps_drift()
    m_bh = 10.0 * M_SUN
    r_s10, _ = horizon_check(10.0)
    r_g = [1.0 + 7.0 * i / 300.0 for i in range(301)]
    v_g = [v_river(x * r_s10, m_bh) / C for x in r_g]
    b_g = [2.65 + (6.42 - 2.65) * i / 35.0 for i in range(36)]
    lag_g = [proton_scale_curved_lag(m_bh, bm * r_s10, 2.0e6)[0] * 1e15 for bm in b_g]

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.6), dpi=200)
    fig.suptitle("Quantum Vacuum River Hypothesis (v7) — Curved River Geodesic & Proton-Scale Dispersion Suite",
                 fontsize=13.2, fontweight="bold", color="#ffffff", y=0.975)
    axes[0, 0].plot(x_tr, bend_tr, color="#34e8d2", lw=2.2, label="River Null Geodesic (GP)")
    axes[0, 0].axhline(gr_limb, color="#f6b244", ls="--", lw=1.4, label=f"GR Limb ({gr_limb:.4f}\")")
    axes[0, 0].axvline(0.0, color="#c9a227", ls=":", lw=1.2, label="Closest Approach (b = R_sun)")
    axes[0, 0].set_title(f"1. Solar Starlight Deflection ({bend_deg:.4f} arcsec)", color="#67e8f9")
    axes[0, 0].set_xlabel("Photon Position Along Path (x / R_sun)"); axes[0, 0].set_ylabel("Cumulative Bend Angle (arcsec)")
    axes[0, 0].set_xlim(-15, 15); axes[0, 0].set_ylim(-0.05, 1.92); axes[0, 0].grid(True, ls="--", alpha=0.4, color=grid_c)
    axes[0, 0].legend(loc="upper left", frameon=True, facecolor="#0b1120", edgecolor="#33456b", fontsize=8.2)

    axes[0, 1].plot(orbs, cum_m, color="#38bdf8", lw=2.2, marker="o", ms=2.4, label="50-Orbit RK4 River Geodesic")
    axes[0, 1].set_title(f"2. Mercury Perihelion Advance ({merc_rate:.3f} arcsec/century)", color="#7dd3fc")
    axes[0, 1].set_xlabel("Completed Mercury Orbits"); axes[0, 1].set_ylabel("Cumulative Perihelion Shift (arcsec)")
    axes[0, 1].grid(True, ls="--", alpha=0.4, color=grid_c)
    axes[0, 1].text(0.04, 0.80, f"50-Orbit RK4 Proper-Time Solver\nGPS Clock Drift: +{gps_d:.2f} us/day",
                    transform=axes[0, 1].transAxes, fontsize=8.5,
                    bbox=dict(boxstyle="round,pad=0.45", facecolor="#0b1120", edgecolor="#38bdf8", alpha=0.92))
    axes[0, 1].legend(loc="lower right", frameon=True, facecolor="#0b1120", edgecolor="#33456b", fontsize=8.4)

    axes[1, 0].plot(r_g, v_g, color="#a78bfa", lw=2.4, label="v(r) / c = sqrt(r_s / r)")
    axes[1, 0].axhline(1.0, color="#fb7185", ls="--", lw=1.5, label="Event Horizon: v(r_s)/c = 1.000")
    axes[1, 0].axvline(1.5, color="#fbbf24", ls=":", lw=1.4, label="Photon Sphere (r = 1.5 r_s)")
    axes[1, 0].scatter([1.0], [1.0], color="#fb7185", s=45, zorder=5)
    axes[1, 0].set_title("3. Inward River Speed Near 10 M_sun Black Hole", color="#c4b5fd")
    axes[1, 0].set_xlabel("Radial Distance (r / r_s)"); axes[1, 0].set_ylabel("Inward Flow Speed (v / c)")
    axes[1, 0].set_xlim(0.95, 8.05); axes[1, 0].set_ylim(0.32, 1.06); axes[1, 0].grid(True, ls="--", alpha=0.4, color=grid_c)
    axes[1, 0].legend(loc="upper right", frameon=True, facecolor="#0b1120", edgecolor="#33456b", fontsize=8.2)

    axes[1, 1].plot(b_g, lag_g, color="#fb7185", lw=2.4, label="Curved River Geodesic (v7, xi = 1)")
    axes[1, 1].axhline(0.0, color="#94a3b8", ls="--", lw=1.2, label="Standard GR (0.000 us)")
    axes[1, 1].scatter([b_g[0]], [lag_g[0]], color="#facc15", s=55, zorder=6, label=f"b = 2.65 r_s: {lag_g[0]:.2f}e-15 us")
    axes[1, 1].scatter([b_g[-1]], [lag_g[-1]], color="#38bdf8", s=45, zorder=6,
                       label=f"b = 6.42 r_s: {lag_g[-1]:.2f}e-15 us ({lag_g[0]/lag_g[-1]:.2f}x)")
    axes[1, 1].set_title("4. Proton-Scale Photon Lag (10 M_sun BH, 100 GeV vs 1 GHz)", color="#fda4af")
    axes[1, 1].set_xlabel("Asymptotic Impact Parameter (b / r_s)"); axes[1, 1].set_ylabel("Arrival Lag (10^-15 us)")
    axes[1, 1].set_xlim(2.55, 6.55); axes[1, 1].set_ylim(-0.15, 3.85); axes[1, 1].grid(True, ls="--", alpha=0.4, color=grid_c)
    axes[1, 1].legend(loc="upper right", frameon=True, facecolor="#0b1120", edgecolor="#33456b", fontsize=8.0)
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.945])
    fig.savefig(os.path.join(fig_dir, "figure_5_curved_river_geodesic_dashboard.png"), dpi=200, facecolor=bg)
    plt.close(fig)

    # --- Figure 6 (v7): Superfluid Action, Bogoliubov Dispersion & Horizon Echoes ---
    xi_lh = (HBAR * C) / (E_QG2_LHAASO_GEV * GEV_J)
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.8), dpi=200)
    fig.suptitle("Quantum Vacuum River (v7) — Superfluid Continuity, Bogoliubov Dispersion & Horizon Echoes",
                 fontsize=13.0, fontweight="bold", color="#ffffff", y=0.975)
    rn = [10.0 ** (-2.0 + 3.0 * i / 200.0) for i in range(201)]
    axes[0, 0].loglog(rn, [x ** (-1.5) for x in rn], color="#34e8d2", lw=2.3, label=r"$\rho/\rho_s = (r_s/r)^{3/2}$")
    axes[0, 0].loglog(rn, [x ** (-0.5) for x in rn], color="#a78bfa", lw=2.0, ls="--", label=r"$v/c = (r_s/r)^{1/2}$")
    axes[0, 0].axvline(1.0, color="#fb7185", ls=":", lw=1.4, label=r"Horizon $r = r_s$")
    axes[0, 0].set_title("1. Exact Spherical Inflow Continuity Profile", color="#67e8f9")
    axes[0, 0].set_xlabel(r"$r / r_s$"); axes[0, 0].set_ylabel("Normalized Field Profile")
    axes[0, 0].grid(True, which="both", ls="--", alpha=0.35, color=grid_c)
    axes[0, 0].legend(loc="upper right", frameon=True, facecolor="#0b1120", edgecolor="#33456b", fontsize=8.0)

    eg = [10.0 ** (5.0 * i / 200.0) for i in range(201)]
    dv_p = [bogoliubov_dv_over_c(e, L_Q) for e in eg]
    dv_l = [bogoliubov_dv_over_c(e, xi_lh) for e in eg]
    dv_pl = [bogoliubov_dv_over_c(e, L_PLANCK) for e in eg]
    axes[0, 1].loglog(eg, dv_p, color="#fb7185", lw=2.2, ls="--", label=r"Uniform $\xi_h = L_q$ (FALSIFIED)")
    axes[0, 1].loglog(eg, dv_l, color="#facc15", lw=2.3, label=r"LHAASO 95% CL ($\xi_h = 2.69\times 10^{-28}$ m)")
    axes[0, 1].loglog(eg, dv_pl, color="#38bdf8", lw=2.1, label=r"Planck ($\xi_h = \ell_{\mathrm{Pl}}$)")
    axes[0, 1].fill_between(eg, dv_l, 1e6, color="#fb7185", alpha=0.14)
    axes[0, 1].axvline(1.3e4, color="#94a3b8", ls=":", lw=1.2, label="GRB 221009A (13 TeV)")
    axes[0, 1].set_title("2. Bogoliubov Dispersion vs. LHAASO GRB 221009A", color="#fda4af")
    axes[0, 1].set_xlabel("Photon Energy E (GeV)"); axes[0, 1].set_ylabel(r"$(v_g - c) / c$")
    axes[0, 1].set_xlim(1.0, 1e5); axes[0, 1].set_ylim(1e-34, 1e6); axes[0, 1].grid(True, which="both", ls="--", alpha=0.35, color=grid_c)
    axes[0, 1].legend(loc="lower right", frameon=True, facecolor="#0b1120", edgecolor="#33456b", fontsize=7.6)

    mg = [10.0 ** (0.5 + 9.5 * i / 200.0) for i in range(201)]
    axes[1, 0].loglog(mg, [horizon_echo_delay(m, L_PLANCK)[0] for m in mg], color="#38bdf8", lw=2.2, label=r"$\delta = \ell_{\mathrm{Pl}}$")
    axes[1, 0].loglog(mg, [horizon_echo_delay(m, xi_lh)[0] for m in mg], color="#facc15", lw=2.2, label=r"$\delta = \xi_{h,\mathrm{LHAASO}}$")
    axes[1, 0].loglog(mg, [horizon_echo_delay(m, L_Q)[0] for m in mg], color="#34e8d2", lw=2.0, ls="--", label=r"$\delta = L_q$")
    axes[1, 0].set_title("3. Horizon-Echo Delay Time vs. BH Mass", color="#7dd3fc")
    axes[1, 0].set_xlabel(r"$M / M_\odot$"); axes[1, 0].set_ylabel(r"$\Delta t_{\mathrm{echo}}$ (s)")
    axes[1, 0].grid(True, which="both", ls="--", alpha=0.35, color=grid_c)
    axes[1, 0].legend(loc="lower right", frameon=True, facecolor="#0b1120", edgecolor="#33456b", fontsize=8.0)

    ml = [5.0 + 195.0 * i / 200.0 for i in range(201)]
    axes[1, 1].semilogy(ml, [horizon_echo_delay(m, L_PLANCK)[1] for m in ml], color="#38bdf8", lw=2.2, label=r"$\delta = \ell_{\mathrm{Pl}}$")
    axes[1, 1].semilogy(ml, [horizon_echo_delay(m, xi_lh)[1] for m in ml], color="#facc15", lw=2.2, label=r"$\delta = \xi_{h,\mathrm{LHAASO}}$")
    axes[1, 1].semilogy(ml, [horizon_echo_delay(m, L_Q)[1] for m in ml], color="#34e8d2", lw=2.0, ls="--", label=r"$\delta = L_q$")
    axes[1, 1].axhspan(10.0, 1000.0, color="#34e8d2", alpha=0.10, label="LIGO / Virgo / KAGRA (10–1000 Hz)")
    axes[1, 1].set_title("4. Echo Fundamental Frequency in LIGO Band", color="#c4b5fd")
    axes[1, 1].set_xlabel(r"Remnant Mass ($M / M_\odot$)"); axes[1, 1].set_ylabel(r"$f_{\mathrm{echo}}$ (Hz)")
    axes[1, 1].set_xlim(5, 200); axes[1, 1].set_ylim(1, 300); axes[1, 1].grid(True, which="both", ls="--", alpha=0.35, color=grid_c)
    axes[1, 1].legend(loc="upper right", frameon=True, facecolor="#0b1120", edgecolor="#33456b", fontsize=7.8)
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.945])
    fig.savefig(os.path.join(fig_dir, "figure_6_superfluid_dispersion_and_echoes.png"), dpi=200, facecolor=bg)
    plt.close(fig)

    # --- Figure 7 (NEW v7): Exact Regge-Wheeler R(w), Cavity Comb, Time-Domain Echo Waveform, LVK Bounds ---
    r_s62 = schwarzschild_radius(62.0)
    f_grid = [20.0 + 430.0 * i / 120.0 for i in range(121)]
    rbh_abs, tbh_abs, rh_boltz_0, rh_boltz_67, rh_disp = [], [], [], [], []
    for f_hz in f_grid:
        wd = 2.0 * math.pi * f_hz * r_s62 / C
        rb, tb = regge_wheeler_scattering(wd, n_steps=1600)
        rbh_abs.append(abs(rb))
        tbh_abs.append(abs(tb))
        rh_boltz_0.append(abs(boltzmann_horizon_reflectivity(wd, 0.0)))
        rh_boltz_67.append(abs(boltzmann_horizon_reflectivity(wd, 0.67)))
        rh_disp.append(abs(dispersive_core_reflectivity(f_hz)))

    # Cavity comb around f_QNM = 251 Hz (GW150914-like 62 M_sun)
    dt_62, _ = horizon_echo_delay(62.0, L_PLANCK)
    f_comb = [225.0 + 52.0 * i / 400.0 for i in range(401)]
    k_disp, k_b67 = [], []
    rb_251, tb_251 = regge_wheeler_scattering(2.0 * math.pi * 251.0 * r_s62 / C, n_steps=1600)
    for fc in f_comb:
        wd = 2.0 * math.pi * fc * r_s62 / C
        ph = cmath.exp(-1j * 2.0 * math.pi * fc * dt_62)
        rd = dispersive_core_reflectivity(fc)
        rb67 = boltzmann_horizon_reflectivity(wd, 0.67)
        k_disp.append(abs((tb_251 * rd * ph) / (1.0 - rb_251 * rd * ph)))
        k_b67.append(abs((tb_251 * rb67 * ph) / (1.0 - rb_251 * rb67 * ph)))

    # Time-domain waveforms for GW150914-like 62 M_sun remnant (a_* = 0.67, f_QNM = 251 Hz)
    t_l, h_r, h_disp, a1_disp, _, _ = compute_echo_waveform(62.0, L_PLANCK, 0.67, "dispersive", n_fft=2048, t_total_s=0.90)
    _, _, h_b67, a1_b67, _, _ = compute_echo_waveform(62.0, L_PLANCK, 0.67, "boltzmann", n_fft=2048, t_total_s=0.90)
    _, _, _, a1_b0, _, _ = compute_echo_waveform(62.0, L_PLANCK, 0.0, "boltzmann", n_fft=2048, t_total_s=0.90)

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.8), dpi=200)
    fig.suptitle("Quantum Vacuum River (v7) — Exact Regge-Wheeler Scattering, Reflectivity R(ω) & LIGO Echo Templates",
                 fontsize=12.8, fontweight="bold", color="#ffffff", y=0.975)

    # Panel 1: Exact Regge-Wheeler |R_BH|, |T_BH| & Near-Horizon |R_H|
    ax1 = axes[0, 0]
    ax1.plot(f_grid, rbh_abs, color="#38bdf8", lw=2.2, label=r"$|R_{\mathrm{BH}}(f)|$ (Regge–Wheeler $l=2$)")
    ax1.plot(f_grid, tbh_abs, color="#34e8d2", lw=2.2, label=r"$|T_{\mathrm{BH}}(f)|$ (Regge–Wheeler $l=2$)")
    ax1.plot(f_grid, rh_disp, color="#fb7185", lw=1.9, ls="--", label=r"$|R_H|$ Dispersive Superfluid Core ($\approx 1$)")
    ax1.plot(f_grid, rh_boltz_67, color="#facc15", lw=2.0, label=r"$|R_H|$ Boltzmann ($a_* = 0.67$)")
    ax1.plot(f_grid, rh_boltz_0, color="#a78bfa", lw=1.8, ls=":", label=r"$|R_H|$ Boltzmann ($a_* = 0$)")
    ax1.axvline(251.0, color="#94a3b8", ls=":", lw=1.2, label=r"GW150914 $f_{\mathrm{QNM}} \approx 251$ Hz")
    ax1.set_title("1. Exact Regge–Wheeler Barrier & Horizon Reflectivity (62 M_sun)", color="#67e8f9")
    ax1.set_xlabel("Frequency f (Hz)"); ax1.set_ylabel("Amplitude Coefficient")
    ax1.set_xlim(20, 450); ax1.set_ylim(-0.03, 1.08); ax1.grid(True, ls="--", alpha=0.35, color=grid_c)
    ax1.legend(loc="center right", frameon=True, facecolor="#0b1120", edgecolor="#33456b", fontsize=7.4)

    # Panel 2: Cavity Resonant Echo Comb |K(f)|
    ax2 = axes[0, 1]
    ax2.plot(f_comb, k_disp, color="#fb7185", lw=2.0, label=r"Lossless Dispersive Core ($|R_H| \approx 1$)")
    ax2.plot(f_comb, k_b67, color="#facc15", lw=2.0, label=r"Boltzmann Horizon ($a_* = 0.67$)")
    ax2.set_title(f"2. Cavity Echo Comb |K(f)| (Spacing Δf = {1.0/dt_62:.2f} Hz)", color="#fda4af")
    ax2.set_xlabel("Frequency f (Hz)"); ax2.set_ylabel(r"Transfer Magnitude $|\mathcal{K}(f)|$")
    ax2.set_xlim(225, 277); ax2.grid(True, ls="--", alpha=0.35, color=grid_c)
    ax2.legend(loc="upper right", frameon=True, facecolor="#0b1120", edgecolor="#33456b", fontsize=8.0)

    # Panel 3: Time-Domain Ringdown + Echoes h(t)
    ax3 = axes[1, 0]
    t_ms = [t * 1000.0 for t in t_l]
    ax3.plot(t_ms, h_disp, color="#fb7185", lw=1.3, alpha=0.92, label=f"Dispersive Core (A1/A0 = {a1_disp:.2f})")
    ax3.plot(t_ms, h_b67, color="#facc15", lw=1.2, alpha=0.90, label=f"Boltzmann a*=0.67 (A1/A0 = {a1_b67:.3f})")
    ax3.plot(t_ms, h_r, color="#38bdf8", lw=1.1, alpha=0.80, label="Pure GR Ringdown (no echoes)")
    ax3.set_title("3. Time-Domain GW150914-Like Ringdown + Echoes (62 M_sun)", color="#7dd3fc")
    ax3.set_xlabel("Time t (milliseconds)"); ax3.set_ylabel("Normalized Strain h(t)")
    ax3.set_xlim(0, 780); ax3.set_ylim(-1.12, 1.12); ax3.grid(True, ls="--", alpha=0.35, color=grid_c)
    ax3.legend(loc="upper right", frameon=True, facecolor="#0b1120", edgecolor="#33456b", fontsize=7.8)

    # Panel 4: First-Echo Amplitude Ratio A1/A0 vs LVK O1-O3 Bounds & Next-Gen Sensitivity
    ax4 = axes[1, 1]
    labels = ["Dispersive Core\n(|R_H| ≈ 1)", "Boltzmann\n(a* = 0.67)", "Boltzmann\n(a* = 0)"]
    vals = [a1_disp, a1_b67, a1_b0]
    colors = ["#fb7185", "#facc15", "#a78bfa"]
    bars = ax4.bar(labels, vals, color=colors, width=0.52, edgecolor="#e2e8f0", linewidth=0.8)
    ax4.axhline(0.20, color="#ef4444", ls="--", lw=1.6, label="LVK O1–O3 Typical Upper Limit (~0.20–0.30)")
    ax4.axhline(0.02, color="#34e8d2", ls=":", lw=1.6, label="ET / Cosmic Explorer Reach (~0.01–0.02)")
    ax4.set_yscale("log")
    ax4.set_ylim(1e-3, 1.5)
    for bar, v in zip(bars, vals):
        ax4.text(bar.get_x() + bar.get_width() / 2.0, v * 1.25, f"{v:.3f}", ha="center", va="bottom",
                 fontsize=8.6, fontweight="bold", color="#ffffff")
    ax4.set_title("4. First-Echo Ratio A1/A0 vs. LVK & Next-Gen Reach", color="#c4b5fd")
    ax4.set_ylabel("First-Echo / Ringdown Amplitude (A1 / A0)")
    ax4.grid(True, which="both", axis="y", ls="--", alpha=0.35, color=grid_c)
    ax4.legend(loc="upper right", frameon=True, facecolor="#0b1120", edgecolor="#33456b", fontsize=7.6)

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.945])
    fig.savefig(os.path.join(fig_dir, "figure_7_reflectivity_and_echo_waveform.png"), dpi=200, facecolor=bg)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Quantum Vacuum River Hypothesis (v7) Unified Suite")
    parser.add_argument("--plot", action="store_true", help="Generate Figures 5, 6, and 7 PNGs")
    args = parser.parse_args()

    bend_200 = trace_starlight(200.0)
    bend_2000 = trace_starlight(2000.0)
    merc = integrate_mercury(50)
    gps = compute_gps_drift()
    r_s10, v_rat10 = horizon_check(10.0)
    lag_in, r_min = proton_scale_curved_lag(10.0 * M_SUN, 2.65 * r_s10, 2.0e6)
    lag_out, _ = proton_scale_curved_lag(10.0 * M_SUN, 6.42 * r_s10, 2.0e6)
    cosmo = cosmological_lag(10.0)

    xi_lh = (HBAR * C) / (E_QG2_LHAASO_GEV * GEV_J)
    m_star_lh = (HBAR * C) / (2.0 * xi_lh * GEV_J)
    dt_10, f_10 = horizon_echo_delay(10.0, L_PLANCK)
    dt_62, f_62 = horizon_echo_delay(62.0, L_PLANCK)

    # Exact Regge-Wheeler scattering at Schwarzschild l=2, n=0 QNM frequency (omega r_s / c = 2 * 0.37367168)
    w_qnm_schw = 2.0 * SCHW_QNM_RE
    r_bh_qnm, t_bh_qnm = regge_wheeler_scattering(w_qnm_schw)
    unitarity_err = abs((abs(r_bh_qnm) ** 2 + abs(t_bh_qnm) ** 2) - 1.0)
    rh_boltz_0 = abs(boltzmann_horizon_reflectivity(w_qnm_schw, 0.0))
    # Also at GW150914 remnant (62 M_sun, f_QNM = 251 Hz, a_* = 0.67)
    r_s62 = schwarzschild_radius(62.0)
    w_gw150914 = 2.0 * math.pi * 251.0 * r_s62 / C
    r_bh_gw, t_bh_gw = regge_wheeler_scattering(w_gw150914)
    rh_boltz_67 = abs(boltzmann_horizon_reflectivity(w_gw150914, 0.67))

    _, _, _, a1_disp, _, _ = compute_echo_waveform(62.0, L_PLANCK, 0.67, "dispersive")
    _, _, _, a1_b67, _, _ = compute_echo_waveform(62.0, L_PLANCK, 0.67, "boltzmann")
    _, _, _, a1_b0, _, _ = compute_echo_waveform(62.0, L_PLANCK, 0.0, "boltzmann")

    print("=== Quantum Vacuum River Hypothesis (v7) — Unified Verification ===")
    print(f"Solar Starlight Bending (200 / 2000 R_sun): {bend_200:.4f}\" / {bend_2000:.4f}\"")
    print(f"Mercury Perihelion Advance (50 orbits):     {merc:.3f}\"/century")
    print(f"GPS Satellite Clock Drift:                  +{gps:.2f} us/day")
    print(f"10 M_sun BH Horizon Check:                  r_s = {r_s10/1000:.4f} km, v(r_s)/c = {v_rat10:.6f}")
    print(f"10 M_sun BH Photon Lag (xi=1, b=2.65 r_s):  {lag_in:.3e} us (ratio {lag_in/lag_out:.2f}x, r_min={r_min/r_s10:.5f} r_s)")
    print(f"10 Gly Cosmological Lag (H0=70):            {cosmo:.3e} us")
    print(f"LHAASO Quadratic Bound (Uniform Superfluid): m_*c^2 > {m_star_lh:.3e} GeV, xi_h < {xi_lh:.3e} m")
    print(f"Horizon Echoes (delta = l_Pl):              10 M_sun: {dt_10*1000:.2f} ms ({f_10:.2f} Hz) | 62 M_sun: {dt_62*1000:.1f} ms ({f_62:.2f} Hz)")
    print(f"Regge-Wheeler l=2 at Schw QNM (w*rs/c={w_qnm_schw:.4f}): |R_BH|={abs(r_bh_qnm):.6f}, |T_BH|={abs(t_bh_qnm):.6f} (unitarity err={unitarity_err:.2e})")
    print(f"Regge-Wheeler l=2 at GW150914 (251 Hz):     |R_BH|={abs(r_bh_gw):.6f}, |T_BH|={abs(t_bh_gw):.6f}")
    print(f"Boltzmann |R_H|:                            a*=0 (Schw QNM): {rh_boltz_0:.5f} | a*=0.67 (251 Hz): {rh_boltz_67:.5f}")
    print(f"Echo Waveform Amplitude Ratio A1/A0 (62 M): Dispersive={a1_disp:.4f} | Boltzmann(0.67)={a1_b67:.4f} | Boltzmann(0)={a1_b0:.5f}")

    if args.plot:
        fig_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
        generate_all_figures(fig_dir)
        print(f"Saved Figures 5, 6, and 7 to:               {fig_dir}")


if __name__ == "__main__":
    main()
