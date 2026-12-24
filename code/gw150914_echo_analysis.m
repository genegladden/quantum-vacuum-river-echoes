% GW150914 Observational Test of the Quantum Vacuum River Hypothesis (v7) Echo Templates
% ======================================================================================
% Author: Gene Eliot Gladden
% Date:   December 20, 2026
%
% Standalone MATLAB / GNU Octave (9.4+) mirror of gw150914_echo_analysis.py.
% Reads the official GWOSC GW150914 4-second on-source H1/L1 strain excerpt,
% median Welch PSDs, exact v7 templates, and 500 real off-source background
% trials exported in data/, and independently verifies:
%   1. Coherent H1+L1 ringdown matched-filter SNR rho_0 and amplitude A_0 at
%      t_ring = t_merger + 3.0 ms (f_QNM = 251 Hz, tau = 4.0 ms).
%   2. Coherent H1+L1 echo matched-filter scan across Delta t_echo in [150, 300] ms
%      for both the Boltzmann Quantum Horizon (a_* = 0.67) and Lossless Dispersive
%      Superfluid Core templates at 186.16 ms (xi_h,LHAASO), 226.78 ms (l_Pl),
%      and full-window maximum.
%   3. Empirical off-source p-values (N = 500 real LIGO H1+L1 noise trials).
%   4. Real-noise-calibrated 90% CL power-constrained upper-limit cross-check.
%
% Usage:
%   octave --no-gui gw150914_echo_analysis.m
%   (or run directly in MATLAB)

clear; clc;

fs = 4096.0;
f_low = 35.0;
f_high = 512.0;
lag_samples = 30;     % Measured H1 - L1 lag (+7.324 ms, L1 inverted)
sign_hl = -1.0;

script_dir = fileparts(mfilename('fullpath'));
if isempty(script_dir)
    script_dir = pwd;
end
data_dir = fullfile(script_dir, 'data');

fprintf('==============================================================================\n');
fprintf('GW150914 OBSERVATIONAL ECHO TEST — MATLAB / OCTAVE VERIFICATION MIRROR\n');
fprintf('Author: Gene Eliot Gladden\n');
fprintf('==============================================================================\n');

% Load compact official GWOSC CSV exports
on_src = csvread(fullfile(data_dir, 'gw150914_on_source_4s.csv'), 1, 0);
psd_dat = csvread(fullfile(data_dir, 'gw150914_psd.csv'), 1, 0);
tpl_dat = csvread(fullfile(data_dir, 'gw150914_v7_templates.csv'), 1, 0);
bg_dat  = csvread(fullfile(data_dir, 'gw150914_off_source_bg.csv'), 1, 0);

t_rel = on_src(:, 1);
h1_on = on_src(:, 2);
l1_on = on_src(:, 3);

psd_f  = psd_dat(:, 1);
psd_h1 = psd_dat(:, 2);
psd_l1 = psd_dat(:, 3);

h_ring       = tpl_dat(:, 1);
h_echo_boltz = tpl_dat(:, 2);
h_echo_disp  = tpl_dat(:, 3);

n = length(h1_on);
df = fs / n;
m = floor(n / 2) + 1;
rf = (0:(m - 1))' * df;
band = (rf >= f_low) & (rf <= f_high);

psd_h1_i = interp1(psd_f, psd_h1, rf, 'linear');
psd_l1_i = interp1(psd_f, psd_l1, rf, 'linear');

% Build Tukey window (alpha = 0.10) without requiring Signal Processing Toolbox
alpha = 0.10;
idx_w = (0:(n - 1))' / (n - 1);
win = ones(n, 1);
lo_w = idx_w < (alpha / 2.0);
hi_w = idx_w > (1.0 - alpha / 2.0);
win(lo_w) = 0.5 * (1.0 + cos(2.0 * pi / alpha * (idx_w(lo_w) - alpha / 2.0)));
win(hi_w) = 0.5 * (1.0 + cos(2.0 * pi / alpha * (idx_w(hi_w) - 1.0 + alpha / 2.0)));

sh1_full = fft(h1_on .* win) / fs;
sl1_full = fft(l1_on .* win) / fs;
sh1_f = sh1_full(1:m);
sl1_f = sl1_full(1:m);

% Helper function via anonymous function for coherent quadrature matched filter
function [rho_coh, z_coh, rho_h1, rho_l1, sigma_coh] = run_mf(tpl, sh1_f, sl1_f, psd_h1_i, psd_l1_i, band, fs, df, n, m, lag_samples, sign_hl)
    tf_full = fft(tpl) / fs;
    tf = tf_full(1:m);
    sigma_h1 = sqrt(4.0 * sum((abs(tf(band)).^2) ./ psd_h1_i(band)) * df);
    sigma_l1 = sqrt(4.0 * sum((abs(tf(band)).^2) ./ psd_l1_i(band)) * df);
    sigma_coh = sqrt(sigma_h1^2 + sigma_l1^2);

    k_h1 = zeros(m, 1);
    k_l1 = zeros(m, 1);
    k_h1(band) = 4.0 * conj(tf(band)) ./ psd_h1_i(band);
    k_l1(band) = 4.0 * conj(tf(band)) ./ psd_l1_i(band);

    spec_h1 = zeros(n, 1);
    spec_l1 = zeros(n, 1);
    spec_h1(1:m) = sh1_f .* k_h1;
    spec_l1(1:m) = sl1_f .* k_l1;

    z_h1 = ifft(spec_h1) * fs;
    z_l1 = ifft(spec_l1) * fs;
    z_l1_shifted = circshift(z_l1, lag_samples);

    z_coh = z_h1 + sign_hl * z_l1_shifted;
    rho_coh = abs(z_coh) / sigma_coh;
    rho_h1  = abs(z_h1) / sigma_h1;
    rho_l1  = abs(z_l1_shifted) / sigma_l1;
end

% 1. Ringdown recovery at t_ring = 1.503 s inside the 4 s on-source window
[rho_r, z_r, rho_r_h1, rho_r_l1, sig_r] = run_mf(h_ring, sh1_f, sl1_f, psd_h1_i, psd_l1_i, band, fs, df, n, m, lag_samples, sign_hl);
% Exact ringdown index: t_merger_h1 is at t_rel = 1.500 s, so t_ring = 1.503 s
[~, idx_ring] = min(abs(t_rel - 1.5030));
rho0_coh = rho_r(idx_ring);
a0_strain = abs(z_r(idx_ring)) / (sig_r^2);

% 2. Coherent echo matched-filter scans (Boltzmann a_*=0.67 and Dispersive Core)
[rho_b, ~, ~, ~, sig_b] = run_mf(h_echo_boltz, sh1_f, sl1_f, psd_h1_i, psd_l1_i, band, fs, df, n, m, lag_samples, sign_hl);
[rho_d, ~, ~, ~, sig_d] = run_mf(h_echo_disp,  sh1_f, sl1_f, psd_h1_i, psd_l1_i, band, fs, df, n, m, lag_samples, sign_hl);

% Exact v7 tortoise-coordinate echo delays for M_f = 62 M_sun
C_SI = 299792458.0;
G_SI = 6.67430e-11;
M_SUN = 1.98847e30;
H_PL = 6.62607015e-34;
HBAR = H_PL / (2.0 * pi);
GEV_J = 1.602176634e-10;
L_PL = sqrt(HBAR * G_SI / C_SI^3);
E_PL_GEV = sqrt(HBAR * C_SI / G_SI) * C_SI^2 / GEV_J;
XI_H_LHAASO = (HBAR * C_SI) / (6.0e-8 * E_PL_GEV * GEV_J);

r_s = 2.0 * G_SI * 62.0 * M_SUN / C_SI^2;
eps_lh = XI_H_LHAASO^2 / (4.0 * r_s^2);
eps_pl = L_PL^2 / (4.0 * r_s^2);
dt_lhaaso_ms = 2.0 * (1.5*r_s + r_s*log(0.5) - (r_s*(1+eps_lh) + r_s*log(eps_lh))) / C_SI * 1000.0;
dt_planck_ms = 2.0 * (1.5*r_s + r_s*log(0.5) - (r_s*(1+eps_pl) + r_s*log(eps_pl))) / C_SI * 1000.0;

t_ring_rel_exact = 1.503000020981;
dt_ms = (t_rel - t_ring_rel_exact) * 1000.0;
scan_mask = (dt_ms >= 150.0) & (dt_ms <= 300.0);
scan_dt = dt_ms(scan_mask);
scan_rb = rho_b(scan_mask);
scan_rd = rho_d(scan_mask);

rho_b_lhaaso = interp1(scan_dt, scan_rb, dt_lhaaso_ms, 'linear');
rho_b_planck = interp1(scan_dt, scan_rb, dt_planck_ms, 'linear');
[rho_b_max, ib_max] = max(scan_rb);
dt_b_max = scan_dt(ib_max);

rho_d_lhaaso = interp1(scan_dt, scan_rd, dt_lhaaso_ms, 'linear');
rho_d_planck = interp1(scan_dt, scan_rd, dt_planck_ms, 'linear');
[rho_d_max, id_max] = max(scan_rd);
dt_d_max = scan_dt(id_max);

% 3. Empirical p-values against the 500 real off-source LIGO noise trials
n_bg = size(bg_dat, 1);
p_b_lh = (sum(bg_dat(:, 1) >= rho_b_lhaaso) + 1.0) / (n_bg + 1.0);
p_b_pl = (sum(bg_dat(:, 2) >= rho_b_planck) + 1.0) / (n_bg + 1.0);
p_b_mx = (sum(bg_dat(:, 3) >= rho_b_max)    + 1.0) / (n_bg + 1.0);

p_d_lh = (sum(bg_dat(:, 4) >= rho_d_lhaaso) + 1.0) / (n_bg + 1.0);
p_d_pl = (sum(bg_dat(:, 5) >= rho_d_planck) + 1.0) / (n_bg + 1.0);
p_d_mx = (sum(bg_dat(:, 6) >= rho_d_max)    + 1.0) / (n_bg + 1.0);

% 4. Analytic Rice-distribution 90% CL upper-limit cross-check (exact for Gaussian noise)
%    For signal SNR lambda = (A_1/A_0) * A_0 * sigma_coh, P(Rice(lambda,1) > rho_PCL) = 0.90
%    has the exact high-accuracy approximation lambda_90 ~ rho_PCL + 1.2816 (for rho_PCL >= 1.2)
med_pt_b = median([bg_dat(:, 1); bg_dat(:, 2)]);
rho_pcl_b_lh = max(rho_b_lhaaso, med_pt_b);
rho_pcl_b_pl = max(rho_b_planck, med_pt_b);
ul90_rice_b_lh = (rho_pcl_b_lh + 1.2816) / (a0_strain * sig_b);
ul90_rice_b_pl = (rho_pcl_b_pl + 1.2816) / (a0_strain * sig_b);

fprintf('\n[1] Ringdown Recovery (t_ring = t_merger + 3.0 ms):\n');
fprintf('    Coherent H1+L1 SNR rho_0 = %.6f (H1 = %.4f, L1 = %.4f)\n', rho0_coh, rho_r_h1(idx_ring), rho_r_l1(idx_ring));
fprintf('    Measured ringdown A_0    = %.6e strain\n', a0_strain);

fprintf('\n[2] Exact v7 Echo Delays:\n');
fprintf('    Delta t_echo(xi_h,LHAASO)= %.6f ms\n', dt_lhaaso_ms);
fprintf('    Delta t_echo(l_Pl)       = %.6f ms\n', dt_planck_ms);

fprintf('\n[3] On-Source Coherent Echo SNR & Off-Source Empirical p-values (N=%d):\n', n_bg);
fprintf('    Boltzmann (a_*=0.67):\n');
fprintf('      186.16 ms: rho = %.6f, p = %.4f\n', rho_b_lhaaso, p_b_lh);
fprintf('      226.78 ms: rho = %.6f, p = %.4f\n', rho_b_planck, p_b_pl);
fprintf('      Win max  : rho = %.6f at %.2f ms, p = %.4f\n', rho_b_max, dt_b_max, p_b_mx);
fprintf('    Dispersive Core:\n');
fprintf('      186.16 ms: rho = %.6f, p = %.4f\n', rho_d_lhaaso, p_d_lh);
fprintf('      226.78 ms: rho = %.6f, p = %.4f\n', rho_d_planck, p_d_pl);
fprintf('      Win max  : rho = %.6f at %.2f ms, p = %.4f\n', rho_d_max, dt_d_max, p_d_mx);

fprintf('\n[4] Analytic Rice 90%% CL PCL Upper-Limit Cross-Check (Boltzmann):\n');
fprintf('    186.16 ms: A_1/A_0 < %.3f   |   226.78 ms: A_1/A_0 < %.3f\n', ul90_rice_b_lh, ul90_rice_b_pl);
fprintf('==============================================================================\n');
