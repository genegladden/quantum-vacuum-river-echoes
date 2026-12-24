function results = quantum_vacuum_river_v7(varargin)
% QUANTUM_VACUUM_RIVER_V7 Unified MATLAB simulation suite for The Quantum Vacuum River Hypothesis (v7)
%
% Author: Gene Eliot Gladden
% Date:   December 20, 2026
%
% Covers:
%   1. Gullstrand-Painleve river metric & classical GR tests (Starlight, Mercury, GPS, Horizon)
%   2. Proton-scale gradient dispersion extension (10 M_sun BH lag & 10 Gly cosmological lag)
%   3. Superfluid action, Bogoliubov dispersion vs. LHAASO GRB 221009A, & horizon echoes
%   4. Exact Regge-Wheeler l=2 RK4 shooting scattering |R_BH|, |T_BH| & LIGO echo waveforms
%
% Usage:
%   results = quantum_vacuum_river_v7();

    % Physical constants (SI, CODATA 2018/2022)
    P.C = 299792458.0;
    P.G_EFF = 6.67430e-11;
    P.M_SUN = 1.98847e30;
    P.R_SUN = 6.957e8;
    P.M_EARTH = 5.9722e24;
    P.R_EARTH = 6.371e6;
    P.H_PLANCK = 6.62607015e-34;
    P.HBAR = P.H_PLANCK / (2.0 * pi);
    P.M_PROTON = 1.67262192369e-27;
    P.EV_J = 1.602176634e-19;
    P.GEV_J = 1.0e9 * P.EV_J;

    P.L_Q = P.H_PLANCK / (P.M_PROTON * P.C);
    P.E_NUC_GEV = (P.M_PROTON * (P.C^2)) / P.GEV_J;
    P.L_PLANCK = sqrt(P.HBAR * P.G_EFF / (P.C^3));
    P.M_PLANCK = sqrt(P.HBAR * P.C / P.G_EFF);
    P.E_PLANCK_GEV = (P.M_PLANCK * (P.C^2)) / P.GEV_J;
    P.MPC_M = 3.0856775814913673e22;
    P.H0_KM_S_MPC = 70.0;
    P.SEC_PER_JULIAN_YR = 365.25 * 86400.0;
    P.E_QG2_LHAASO_GEV = 6.0e-8 * P.E_PLANCK_GEV;
    P.SCHW_QNM_RE = 0.37367168;
    P.SCHW_QNM_IM = 0.08896232;

    % 1. Classical GR consistency
    bend_200 = trace_starlight(P, 200.0);
    bend_2000 = trace_starlight(P, 2000.0);
    merc = integrate_mercury(P, 50);
    gps = compute_gps_drift(P);
    [r_s10, v_rat10] = horizon_check(P, 10.0);

    % 2. Gradient dispersion
    [lag_in, r_min] = proton_scale_curved_lag(P, 10.0 * P.M_SUN, 2.65 * r_s10, 2.0e6, 100.0, 4.136e-15, 1.0);
    lag_out = proton_scale_curved_lag(P, 10.0 * P.M_SUN, 6.42 * r_s10, 2.0e6, 100.0, 4.136e-15, 1.0);
    path_ratio = lag_in / lag_out;
    cosmo = cosmological_lag(P, 10.0, P.H0_KM_S_MPC, 100.0, 4.136e-15, 1.0);

    % 3. Superfluid action & echoes
    xi_lh = (P.HBAR * P.C) / (P.E_QG2_LHAASO_GEV * P.GEV_J);
    m_star_lh = (P.HBAR * P.C) / (2.0 * xi_lh * P.GEV_J);
    [dt_10, f_10] = horizon_echo_delay(P, 10.0, P.L_PLANCK);
    [dt_62, f_62] = horizon_echo_delay(P, 62.0, P.L_PLANCK);

    % 4. Exact Regge-Wheeler l=2 scattering & echo waveforms
    w_qnm_schw = 2.0 * P.SCHW_QNM_RE;
    [r_bh_qnm, t_bh_qnm] = regge_wheeler_scattering(w_qnm_schw, 2, -22.0, 48.0, 2800);
    unitarity_err = abs((abs(r_bh_qnm)^2 + abs(t_bh_qnm)^2) - 1.0);
    rh_boltz_0 = abs(boltzmann_horizon_reflectivity(w_qnm_schw, 0.0));

    r_s62 = schwarzschild_radius(P, 62.0);
    w_gw150914 = 2.0 * pi * 251.0 * r_s62 / P.C;
    [r_bh_gw, t_bh_gw] = regge_wheeler_scattering(w_gw150914, 2, -22.0, 48.0, 2800);
    rh_boltz_67 = abs(boltzmann_horizon_reflectivity(w_gw150914, 0.67));

    a1_disp = compute_echo_ratio(P, 62.0, P.L_PLANCK, 0.67, 'dispersive');
    a1_b67 = compute_echo_ratio(P, 62.0, P.L_PLANCK, 0.67, 'boltzmann');
    a1_b0 = compute_echo_ratio(P, 62.0, P.L_PLANCK, 0.0, 'boltzmann');

    fprintf('=== Quantum Vacuum River Hypothesis (v7) — MATLAB Unified Verification ===\n');
    fprintf('Solar Starlight Bending (200 / 2000 R_sun): %.4f" / %.4f"\n', bend_200, bend_2000);
    fprintf('Mercury Perihelion Advance (50 orbits):     %.3f"/century\n', merc);
    fprintf('GPS Satellite Clock Drift:                  +%.2f us/day\n', gps);
    fprintf('10 M_sun BH Horizon Check:                  r_s = %.4f km, v(r_s)/c = %.6f\n', r_s10/1000.0, v_rat10);
    fprintf('10 M_sun BH Photon Lag (xi=1, b=2.65 r_s):  %.3e us (ratio %.2fx, r_min=%.5f r_s)\n', lag_in, path_ratio, r_min/r_s10);
    fprintf('10 Gly Cosmological Lag (H0=70):            %.3e us\n', cosmo);
    fprintf('LHAASO Quadratic Bound (Uniform Superfluid): m_*c^2 > %.3e GeV, xi_h < %.3e m\n', m_star_lh, xi_lh);
    fprintf('Horizon Echoes (delta = l_Pl):              10 M_sun: %.2f ms (%.2f Hz) | 62 M_sun: %.1f ms (%.2f Hz)\n', dt_10*1000, f_10, dt_62*1000, f_62);
    fprintf('Regge-Wheeler l=2 at Schw QNM:              |R_BH|=%.6f, |T_BH|=%.6f (unitarity err=%.2e)\n', abs(r_bh_qnm), abs(t_bh_qnm), unitarity_err);
    fprintf('Regge-Wheeler l=2 at GW150914 (251 Hz):     |R_BH|=%.6f, |T_BH|=%.6f\n', abs(r_bh_gw), abs(t_bh_gw));
    fprintf('Boltzmann |R_H|:                            a*=0: %.5f | a*=0.67 (251 Hz): %.5f\n', rh_boltz_0, rh_boltz_67);
    fprintf('Echo Waveform Ratio A1/A0 (62 M_sun):       Dispersive=%.4f | Boltzmann(0.67)=%.4f | Boltzmann(0)=%.5f\n', a1_disp, a1_b67, a1_b0);

    results = struct( ...
        'starlight_200', bend_200, 'mercury', merc, 'gps', gps, ...
        'bh_v_over_c', v_rat10, 'bh_lag_us', lag_in, 'bh_path_ratio', path_ratio, ...
        'cosmo_us', cosmo, 'xi_lhaaso_m', xi_lh, 'dt_10_pl_s', dt_10, 'dt_62_pl_s', dt_62, ...
        'rw_rbh_qnm', abs(r_bh_qnm), 'rw_tbh_qnm', abs(t_bh_qnm), ...
        'rh_boltz_0', rh_boltz_0, 'rh_boltz_67', rh_boltz_67, ...
        'a1_disp', a1_disp, 'a1_b67', a1_b67, 'a1_b0', a1_b0 ...
    );
end

function v = v_river(P, r, m); v = sqrt(2.0 * P.G_EFF * m ./ r); end
function g = dv_dr(P, r, m); g = -v_river(P, r, m) ./ (2.0 * r); end
function r_s = schwarzschild_radius(P, m_msun); r_s = 2.0 * P.G_EFF * (m_msun * P.M_SUN) / (P.C^2); end
function [r_s, vr] = horizon_check(P, m_msun); r_s = schwarzschild_radius(P, m_msun); vr = v_river(P, r_s, m_msun * P.M_SUN) / P.C; end

function h = ray_heading(P, r_, phi_, alpha_, m)
    vr_ = P.C * sin(alpha_) - v_river(P, r_, m);
    vt_ = P.C * cos(alpha_);
    h = atan2(vr_ * sin(phi_) - vt_ * cos(phi_), vr_ * cos(phi_) + vt_ * sin(phi_));
end

function [dr, dp, da] = null_derivs(P, cr, ca, m)
    vl = v_river(P, cr, m); dvl = dv_dr(P, cr, m);
    sa = sin(ca); ca_ = cos(ca);
    dr = P.C * sa - vl; dp = -(P.C * ca_) / cr; da = (P.C * ca_) / cr + sa * ca_ * (dvl - vl / cr);
end

function val = trace_starlight(P, r_outer_mult)
    b = P.R_SUN; r_outer = r_outer_mult * P.R_SUN;
    r = r_outer; phi = pi - asin(b / r); alpha = -(pi/2.0 - asin(b / r));
    h_in = ray_heading(P, r, phi, alpha, P.M_SUN); passed = false;
    while true
        dt = 0.0015 * (r / P.C);
        [k1r, k1p, k1a] = null_derivs(P, r, alpha, P.M_SUN);
        [k2r, k2p, k2a] = null_derivs(P, r + 0.5*dt*k1r, alpha + 0.5*dt*k1a, P.M_SUN);
        [k3r, k3p, k3a] = null_derivs(P, r + 0.5*dt*k2r, alpha + 0.5*dt*k2a, P.M_SUN);
        [k4r, k4p, k4a] = null_derivs(P, r + dt*k3r, alpha + dt*k3a, P.M_SUN);
        rn = r + (dt/6.0)*(k1r+2*k2r+2*k3r+k4r);
        pn = phi + (dt/6.0)*(k1p+2*k2p+2*k3p+k4p);
        an = alpha + (dt/6.0)*(k1a+2*k2a+2*k3a+k4a);
        if rn > r; passed = true; end
        r = rn; phi = pn; alpha = an;
        if passed && r >= r_outer; break; end
    end
    turn = mod(ray_heading(P, r, phi, alpha, P.M_SUN) - h_in + pi, 2*pi) - pi;
    val = -turn * (180.0 / pi) * 3600.0;
end

function rate = integrate_mercury(P, num_orbits)
    a_m = 5.790905e10; e_m = 0.205630;
    rp = a_m*(1-e_m); ra = a_m*(1+e_m); u1 = 1/rp; u2 = 1/ra;
    v1s = v_river(P, rp, P.M_SUN)^2; v2s = v_river(P, ra, P.M_SUN)^2;
    l_sq = (v1s - v2s) / ((u1^2)*(1 - v1s/P.C^2) - (u2^2)*(1 - v2s/P.C^2));
    l_ang = sqrt(l_sq);
    orbs_cy = (100.0 * P.SEC_PER_JULIAN_YR) / (2*pi*sqrt(a_m^3/(P.G_EFF*P.M_SUN)));
    dtau = 1200.0; r = rp; vr = 0.0; phi = 0.0;
    peri_phis = zeros(1, num_orbits); np = 0; vr_prev = 0.0; phi_prev = 0.0; st = 0;
    while np < num_orbits
        [k1r, k1v, k1p] = tl_derivs(P, r, vr, l_ang, l_sq);
        [k2r, k2v, k2p] = tl_derivs(P, r+0.5*dtau*k1r, vr+0.5*dtau*k1v, l_ang, l_sq);
        [k3r, k3v, k3p] = tl_derivs(P, r+0.5*dtau*k2r, vr+0.5*dtau*k2v, l_ang, l_sq);
        [k4r, k4v, k4p] = tl_derivs(P, r+dtau*k3r, vr+dtau*k3v, l_ang, l_sq);
        rn = r + (dtau/6)*(k1r+2*k2r+2*k3r+k4r);
        vrn = vr + (dtau/6)*(k1v+2*k2v+2*k3v+k4v);
        pn = phi + (dtau/6)*(k1p+2*k2p+2*k3p+k4p);
        if st > 10 && vr_prev < 0 && vrn >= 0
            frac = -vr_prev / (vrn - vr_prev);
            np = np + 1; peri_phis(np) = phi_prev + frac*(pn - phi_prev);
        end
        r = rn; vr = vrn; phi = pn; vr_prev = vr; phi_prev = phi; st = st + 1;
    end
    rate = mean(diff(peri_phis) - 2*pi) * orbs_cy * (180/pi) * 3600;
end

function [dr, dv, dp] = tl_derivs(P, cr, cvr, l_ang, l_sq)
    vl = v_river(P, cr, P.M_SUN); dvl = dv_dr(P, cr, P.M_SUN);
    dr = cvr; dv = vl*dvl + (l_sq/cr^3)*(1 - 1.5*vl^2/P.C^2); dp = l_ang/cr^2;
end

function d = compute_gps_drift(P)
    rg = 2.656e7; vre = v_river(P, P.R_EARTH, P.M_EARTH);
    vrot = (2*pi*P.R_EARTH)/86164.0905; vrg = v_river(P, rg, P.M_EARTH); vorb = sqrt(0.5*vrg^2);
    d = (sqrt(1-(vrg^2+vorb^2)/P.C^2) - sqrt(1-(vre^2+vrot^2)/P.C^2)) * 86400 * 1e6;
end

function [lag_us, r_min] = proton_scale_curved_lag(P, mass, b_imp, r_outer, eg, er, xi)
    r = r_outer; phi = pi - asin(b_imp/r); beta = v_river(P, r, mass)/P.C; q = b_imp/r;
    alpha = -(pi/2 - asin(q));
    for k = 1:60; alpha = -acos(q*(1 - beta*sin(alpha))); end %#ok<FXUP>
    passed = false; dsec = 0.0; r_min = r;
    while true
        dt = 0.002*(r/P.C);
        [k1r, k1p, k1a] = null_derivs(P, r, alpha, mass);
        [k2r, k2p, k2a] = null_derivs(P, r+0.5*dt*k1r, alpha+0.5*dt*k1a, mass);
        [k3r, k3p, k3a] = null_derivs(P, r+0.5*dt*k2r, alpha+0.5*dt*k2a, mass);
        [k4r, k4p, k4a] = null_derivs(P, r+dt*k3r, alpha+dt*k3a, mass);
        rn = r + (dt/6)*(k1r+2*k2r+2*k3r+k4r);
        pn = phi + (dt/6)*(k1p+2*k2p+2*k3p+k4p);
        an = alpha + (dt/6)*(k1a+2*k2a+2*k3a+k4a);
        rm = 0.5*(r + rn);
        bs = 1.0 / (1.0 - (v_river(P, rm, mass)/P.C)*sin(0.5*(alpha+an)));
        fd = xi*((eg - er)/P.E_NUC_GEV)*(P.L_Q/P.C)*abs(dv_dr(P, rm, mass));
        dsec = dsec + dt * fd * bs;
        if rn > r; passed = true; end
        r = rn; phi = pn; alpha = an;
        if r < r_min; r_min = r; end
        if passed && r >= r_outer; break; end
    end
    lag_us = dsec * 1e6;
end

function lag_us = cosmological_lag(P, d_gly, h0_ksm, eg, er, xi)
    h0 = (h0_ksm * 1000.0) / P.MPC_M;
    lag_us = (d_gly * 1e9 * P.SEC_PER_JULIAN_YR) * xi * ((eg - er)/P.E_NUC_GEV) * (P.L_Q/P.C) * h0 * 1e6;
end

function [dt_s, f_hz] = horizon_echo_delay(P, m_msun, delta_m)
    r_s = schwarzschild_radius(P, m_msun);
    dr_rs = (delta_m / (2*r_s))^2;
    dt_s = (2*r_s/P.C) * (0.5 - dr_rs + log(0.5) - 2*log(delta_m/(2*r_s)));
    f_hz = 1.0 / dt_s;
end

function x = invert_tortoise(x_star)
    if x_star < -18.0
        u = exp(x_star - 1.0); x = 1.0 + u*(1.0 - u); return;
    end
    if x_star < 0.0
        u = exp(x_star - 1.0);
        for k = 1:15; u = u - (1.0 + u + log(u) - x_star)/(1.0 + 1.0/u); end %#ok<FXUP>
        x = 1.0 + u; return;
    end
    x = max(1.5, x_star);
    for k = 1:15; x = x - (x + log(x - 1.0) - x_star)/(1.0 + 1.0/(x - 1.0)); end %#ok<FXUP>
end

function v = rw_v(x, l_mode)
    v = (1.0 - 1.0/x) * (l_mode*(l_mode+1)/(x^2) - 3.0/(x^3));
end

function [r_bh, t_bh] = regge_wheeler_scattering(w, l_mode, xmin, xmax, n_steps)
    h = (xmax - xmin) / n_steps;
    psi = exp(-1i * w * xmin);
    dpsi = -1i * w * psi;
    xc = xmin;
    for k = 1:n_steps %#ok<FXUP>
        v1 = rw_v(invert_tortoise(xc), l_mode);
        vm = rw_v(invert_tortoise(xc + 0.5*h), l_mode);
        v4 = rw_v(invert_tortoise(xc + h), l_mode);
        k1p = dpsi; k1d = (v1 - w^2)*psi;
        p2 = psi + 0.5*h*k1p; d2 = dpsi + 0.5*h*k1d; k2p = d2; k2d = (vm - w^2)*p2;
        p3 = psi + 0.5*h*k2p; d3 = dpsi + 0.5*h*k2d; k3p = d3; k3d = (vm - w^2)*p3;
        p4 = psi + h*k3p; d4 = dpsi + h*k3d; k4p = d4; k4d = (v4 - w^2)*p4;
        psi = psi + (h/6)*(k1p + 2*k2p + 2*k3p + k4p);
        dpsi = dpsi + (h/6)*(k1d + 2*k2d + 2*k3d + k4d);
        xc = xc + h;
    end
    a_in = 0.5 * (psi + (1i/w)*dpsi) * exp(1i*w*xmax);
    a_out = 0.5 * (psi - (1i/w)*dpsi) * exp(-1i*w*xmax);
    t_bh = 1.0 / a_in;
    r_bh = a_out / a_in;
end

function rh = boltzmann_horizon_reflectivity(w_rs_c, a_star)
    if a_star == 0.0
        expo = 2.0 * pi * abs(w_rs_c);
    else
        wm = 0.5 * w_rs_c;
        rpm = 1.0 + sqrt(1.0 - a_star^2);
        ohm = a_star / (2.0 * rpm);
        tpthm = sqrt(1.0 - a_star^2) / (2.0 * rpm);
        expo = (pi * abs(wm - 2.0 * ohm)) / tpthm;
    end
    rh = -exp(-expo);
end

function rh = dispersive_core_reflectivity(P, f_hz)
    e_gev = (P.H_PLANCK * abs(f_hz)) / P.GEV_J;
    rh = -1.0 / sqrt(1.0 + (e_gev / P.E_QG2_LHAASO_GEV)^2);
end

function ratio = compute_echo_ratio(P, m_msun, delta_m, a_star, model)
    r_s = schwarzschild_radius(P, m_msun);
    dt_echo = horizon_echo_delay(P, m_msun, delta_m);
    if a_star == 0.0
        f_qnm = (P.SCHW_QNM_RE * P.C) / (pi * r_s);
        tau_qnm = (r_s / (2.0 * P.C)) / P.SCHW_QNM_IM;
    else
        f_qnm = 251.0 * (62.0 / m_msun);
        tau_qnm = 0.0040 * (m_msun / 62.0);
    end
    n_fft = 2048; t_tot = 0.90; dt_s = t_tot / n_fft; df = 1.0 / t_tot;
    t_list = (0:n_fft-1) * dt_s; t0 = 0.03;
    h_ring = zeros(1, n_fft);
    mask = t_list >= t0; u = t_list(mask) - t0;
    h_ring(mask) = (1.0 - exp(-(u ./ (0.25*tau_qnm)).^2)) .* exp(-u ./ tau_qnm) .* cos(2*pi*f_qnm*u);
    h_freq = fft(h_ring);

    w_max = 2*pi*(0.5/dt_s)*r_s/P.C; n_grid = 140;
    w_grid = linspace(0.02, w_max, n_grid);
    r_grid = zeros(1, n_grid); t_grid = zeros(1, n_grid);
    for g = 1:n_grid
        [r_grid(g), t_grid(g)] = regge_wheeler_scattering(w_grid(g), 2, -22.0, 48.0, 1600);
    end

    h_tot_f = zeros(1, n_fft);
    for k = 0:(n_fft/2)
        f_hz = k * df;
        w_dim = 2*pi*f_hz*r_s/P.C;
        if f_hz < 1.0
            ktf = 0.0;
        else
            rb = interp1(w_grid, r_grid, min(max(w_dim, w_grid(1)), w_grid(end)), 'linear');
            tb = interp1(w_grid, t_grid, min(max(w_dim, w_grid(1)), w_grid(end)), 'linear');
            if strcmp(model, 'dispersive')
                rh = dispersive_core_reflectivity(P, f_hz);
            else
                rh = boltzmann_horizon_reflectivity(w_dim, a_star);
            end
            ph = exp(-1i * 2*pi*f_hz*dt_echo);
            ktf = (tb * rh * ph) / (1.0 - rb * rh * ph);
        end
        h_tot_f(k + 1) = h_freq(k + 1) * (1.0 + ktf);
        if k > 0 && k < n_fft/2
            h_tot_f(n_fft - k + 1) = conj(h_tot_f(k + 1));
        end
    end
    h_tot = real(ifft(h_tot_f));
    a0 = max(abs(h_ring(t_list >= t0 & t_list <= t0 + 0.06)));
    a1 = max(abs(h_tot(t_list >= t0 + 0.65*dt_echo & t_list <= t0 + 1.45*dt_echo) - ...
                 h_ring(t_list >= t0 + 0.65*dt_echo & t_list <= t0 + 1.45*dt_echo)));
    ratio = a1 / a0;
end
