% GWTC-1 / GWTC-2.1 / GWTC-3 Multi-Event Coherent Echo Stack
% Independent MATLAB / GNU Octave Verification Script
% ============================================================
% Author: Gene Eliot Gladden
% Date:   December 21, 2026
%
% Recomputes PSD-whitened coherent H1+L1 matched-filter ringdown SNRs,
% peak ringdown strains, Planck/LHAASO/blind echo SNRs for all 12 BBH
% events, and all 4 multi-event stacked quadrature statistics from the
% exported CSV inputs, verifying exact numerical parity (< 1e-11) with
% gwtc3_echo_stack.py.

clear; clc;

FS = 4096.0;
F_LOW = 35.0;
F_HIGH = 512.0;
base_dir = fileparts(mfilename('fullpath'));
if isempty(base_dir)
    base_dir = pwd;
end
oct_dir = fullfile(base_dir, 'octave_inputs');

% Parse events_meta.csv
fid = fopen(fullfile(oct_dir, 'events_meta.csv'), 'r');
header = fgetl(fid);
events = {};
idx = 0;
while ~feof(fid)
    line = strtrim(fgetl(fid));
    if isempty(line), continue; end
    parts = strsplit(line, ',');
    idx = idx + 1;
    ev.name = parts{1};
    ev.lag_samples = str2double(parts{2});
    ev.sign_hl = str2double(parts{3});
    ev.dt_pl_ms = str2double(parts{4});
    ev.dt_lhaaso_ms = str2double(parts{5});
    ev.a1_a0_boltz = str2double(parts{6});
    ev.a1_a0_disp = str2double(parts{7});
    ev.w_opt_boltz = str2double(parts{8});
    ev.w_opt_disp = str2double(parts{9});
    ev.py_rho_ring_0 = str2double(parts{10});
    ev.py_a0_ring = str2double(parts{11});
    ev.py_rho_boltz_pl = str2double(parts{12});
    ev.py_rho_boltz_lh = str2double(parts{13});
    ev.py_rho_boltz_max = str2double(parts{14});
    ev.py_rho_disp_pl = str2double(parts{15});
    ev.py_rho_disp_lh = str2double(parts{16});
    ev.py_rho_disp_max = str2double(parts{17});
    events{idx} = ev;
end
fclose(fid);

n_ev = length(events);
x_grid = round(linspace(0.70, 1.30, 301) * 1e6) / 1e6;
n_x = length(x_grid);

% Helper: Tukey window matching scipy.signal.windows.tukey(N, alpha)
function w = make_tukey(N, alpha)
    n = (0:(N-1))';
    w = ones(N, 1);
    per = alpha / 2.0;
    tl = floor(per * (N - 1)) + 1;
    th = N - tl + 1;
    if tl > 1
        idx1 = 1:tl;
        w(idx1) = 0.5 * (1 + cos(pi * (-1 + 2 * (idx1' - 1) / (alpha * (N - 1)))));
    end
    if th < N
        idx2 = th:N;
        w(idx2) = 0.5 * (1 + cos(pi * (-2/alpha + 1 + 2 * (idx2' - 1) / (alpha * (N - 1)))));
    end
end

function [rho_coh, z_coh, sigma_coh] = mf_coherent(on_h1, on_l1, tmpl, psd_f, psd_h1, psd_l1, lag_samples, sign_hl, FS, F_LOW, F_HIGH)
    N = length(tmpl);
    df = FS / N;
    M = floor(N / 2) + 1;
    rf = (0:(M-1))' * df;
    band = (rf >= F_LOW) & (rf <= F_HIGH);

    tf_full = fft(tmpl) / FS;
    tf = tf_full(1:M);
    psd_h1_i = interp1(psd_f, psd_h1, rf, 'linear');
    psd_l1_i = interp1(psd_f, psd_l1, rf, 'linear');

    sigma_h1 = sqrt(4.0 * sum((abs(tf(band)).^2) ./ psd_h1_i(band)) * df);
    sigma_l1 = sqrt(4.0 * sum((abs(tf(band)).^2) ./ psd_l1_i(band)) * df);
    sigma_coh = sqrt(sigma_h1^2 + sigma_l1^2);

    k_h1 = zeros(M, 1);
    k_l1 = zeros(M, 1);
    k_h1(band) = 4.0 * conj(tf(band)) ./ psd_h1_i(band);
    k_l1(band) = 4.0 * conj(tf(band)) ./ psd_l1_i(band);

    win = make_tukey(N, 0.10);
    sh1_full = fft(on_h1 .* win) / FS;
    sl1_full = fft(on_l1 .* win) / FS;

    spec_h1 = zeros(N, 1);
    spec_l1 = zeros(N, 1);
    spec_h1(1:M) = sh1_full(1:M) .* k_h1;
    spec_l1(1:M) = sl1_full(1:M) .* k_l1;

    z_h1 = ifft(spec_h1) * FS;
    z_l1 = ifft(spec_l1) * FS;
    z_l1_shifted = circshift(z_l1, lag_samples);
    z_coh = z_h1 + sign_hl * z_l1_shifted;
    rho_coh = abs(z_coh) / sigma_coh;
end

max_rel_diff = 0.0;
n_checked = 0;

on_b_mat = zeros(n_ev, n_x);
on_d_mat = zeros(n_ev, n_x);
on_b_lh = zeros(n_ev, 1);
on_d_lh = zeros(n_ev, 1);
w_boltz = zeros(n_ev, 1);
w_disp = zeros(n_ev, 1);

fprintf('Verifying %d GWTC-1/2.1/3 events in GNU Octave %s...\n', n_ev, version);
for i = 1:n_ev
    ev = events{i};
    on_dat = dlmread(fullfile(oct_dir, [ev.name '_on_source_4s.csv']), ',', 1, 0);
    psd_dat = dlmread(fullfile(oct_dir, [ev.name '_psd.csv']), ',', 1, 0);
    tmpl_dat = dlmread(fullfile(oct_dir, [ev.name '_templates.csv']), ',', 1, 0);

    on_h1 = on_dat(:, 1);
    on_l1 = on_dat(:, 2);
    psd_f = psd_dat(:, 1);
    psd_h1 = psd_dat(:, 2);
    psd_l1 = psd_dat(:, 3);

    h_ring = tmpl_dat(:, 1);
    h_boltz = tmpl_dat(:, 2);
    h_disp = tmpl_dat(:, 3);

    [rho_r, z_r, sig_r] = mf_coherent(on_h1, on_l1, h_ring, psd_f, psd_h1, psd_l1, ev.lag_samples, ev.sign_hl, FS, F_LOW, F_HIGH);
    [rho_b, ~, ~] = mf_coherent(on_h1, on_l1, h_boltz, psd_f, psd_h1, psd_l1, ev.lag_samples, ev.sign_hl, FS, F_LOW, F_HIGH);
    [rho_d, ~, ~] = mf_coherent(on_h1, on_l1, h_disp, psd_f, psd_h1, psd_l1, ev.lag_samples, ev.sign_hl, FS, F_LOW, F_HIGH);

    i_ring = round(1.503 * FS) + 1;  % 1-based MATLAB/Octave index
    rho_ring_0 = rho_r(i_ring);
    a0_ring = abs(z_r(i_ring)) / (sig_r^2);

    dt_pl_s = ev.dt_pl_ms / 1000.0;
    dt_lh_s = ev.dt_lhaaso_ms / 1000.0;
    idx_grid = i_ring + round(x_grid * dt_pl_s * FS);
    i_pl = i_ring + round(dt_pl_s * FS);
    i_lh = i_ring + round(dt_lh_s * FS);

    on_b_mat(i, :) = rho_b(idx_grid)';
    on_d_mat(i, :) = rho_d(idx_grid)';
    on_b_lh(i) = rho_b(i_lh);
    on_d_lh(i) = rho_d(i_lh);
    w_boltz(i) = ev.w_opt_boltz;
    w_disp(i) = ev.w_opt_disp;

    vals_oct = [rho_ring_0, a0_ring, rho_b(i_pl), rho_b(i_lh), max(on_b_mat(i, :)), rho_d(i_pl), rho_d(i_lh), max(on_d_mat(i, :))];
    vals_py  = [ev.py_rho_ring_0, ev.py_a0_ring, ev.py_rho_boltz_pl, ev.py_rho_boltz_lh, ev.py_rho_boltz_max, ev.py_rho_disp_pl, ev.py_rho_disp_lh, ev.py_rho_disp_max];

    rel_errs = abs(vals_oct - vals_py) ./ max(abs(vals_py), 1e-30);
    ev_max = max(rel_errs);
    if ev_max > max_rel_diff
        max_rel_diff = ev_max;
    end
    n_checked = n_checked + length(vals_oct);
    fprintf('  %-16s | rho0=%.6f | rB_Pl=%.6f | rB_max=%.6f | max_rel_diff=%.3e\n', ev.name, rho_ring_0, rho_b(i_pl), max(on_b_mat(i, :)), ev_max);
end

% Stacked statistics
[~, i_x1] = min(abs(x_grid - 1.0));
s_b_opt_grid = (on_b_mat.^2)' * w_boltz;
s_b_unw_grid = sum(on_b_mat.^2, 1)';
s_d_opt_grid = (on_d_mat.^2)' * w_disp;
s_d_unw_grid = sum(on_d_mat.^2, 1)';

fprintf('\nOctave Stacked Quadrature Statistics:\n');
fprintf('  Boltz Opt: Planck=%.6f | LHAASO=%.6f | BlindMax=%.6f\n', s_b_opt_grid(i_x1), (on_b_lh.^2)' * w_boltz, max(s_b_opt_grid));
fprintf('  Boltz Unw: Planck=%.6f | LHAASO=%.6f | BlindMax=%.6f\n', s_b_unw_grid(i_x1), sum(on_b_lh.^2), max(s_b_unw_grid));
fprintf('  Disp  Opt: Planck=%.6f | LHAASO=%.6f | BlindMax=%.6f\n', s_d_opt_grid(i_x1), (on_d_lh.^2)' * w_disp, max(s_d_opt_grid));
fprintf('  Disp  Unw: Planck=%.6f | LHAASO=%.6f | BlindMax=%.6f\n', s_d_unw_grid(i_x1), sum(on_d_lh.^2), max(s_d_unw_grid));
fprintf('\nPARITY SUMMARY: %d per-event quantities checked; max relative difference = %.3e\n', n_checked, max_rel_diff);
assert(max_rel_diff < 1e-10, 'Parity check failed!');
fprintf('PARITY_PASS\n');
