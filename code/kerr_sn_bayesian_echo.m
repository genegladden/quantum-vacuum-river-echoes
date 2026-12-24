% Exact Kerr Teukolsky / Sasaki-Nakamura (l=2, m=2, s=-2) Barrier &
% Full 12-Event GWTC-1/2.1/3 Real-Data Bayesian Echo Verification
% =================================================================
% Author: Gene Eliot Gladden
% Date:   December 21, 2026
%
% Independent GNU Octave 9.4.0 / MATLAB verification of:
% 1. Spin-weighted spheroidal eigenvalue _{-2}lambda_{22}(a*omega)
% 2. Exact Kerr Sasaki-Nakamura (1982) RK4 scattering solver & Teukolsky-Press
%    flux conservation across all 12 GWTC-1/2.1/3 remnants + Schwarzschild limit
% 3. Exact phase-marginalized Gaussian matched-filter Bayesian evidence
%    ln B_{echo/GR} and 90% credible upper bounds on alpha_Boltz, |R_H|, T_eff/T_H

function kerr_sn_bayesian_echo()
  fprintf('=== GNU Octave Independent Verification: Kerr SN + 12-Event Bayesian Echoes ===\n');

  base_dir = fileparts(mfilename('fullpath'));
  oct_dir = fullfile(base_dir, 'octave_inputs');

  % 1. Verify Schwarzschild limit & superradiance benchmark points
  bench = [
    0.00, 0.37365;
    0.67, 0.52270;
    0.90, 0.55000;
    0.99, 0.83631
  ];
  max_flux_err = 0.0;
  for k = 1:rows(bench)
    a_v = bench(k, 1);
    w_v = bench(k, 2);
    [R_sq, T_flux, flux_err, lam] = kerr_sn_scattering(w_v, a_v, true);
    max_flux_err = max(max_flux_err, flux_err);
    fprintf('  Bench (a=%.2f, Mw=%.5f): lam=%.8f, |R|=%.8f, |R|^2=%.8f, T_flux=%+.8f, err=%.2e\n', ...
            a_v, w_v, lam, sqrt(R_sq), R_sq, T_flux, flux_err);
  end

  % 2. Load 12-event metadata & on-source matched-filter SNR grids
  fid = fopen(fullfile(oct_dir, 'events_kerr_meta.csv'), 'r');
  hdr = fgetl(fid);
  names = {};
  M = [];
  while ~feof(fid)
    ln = fgetl(fid);
    if ~ischar(ln) || isempty(strtrim(ln)), continue; end
    parts = strsplit(ln, ',');
    names{end+1} = parts{1};
    row = zeros(1, numel(parts)-1);
    for j = 2:numel(parts)
      row(j-1) = str2double(parts{j});
    end
    M = [M; row];
  end
  fclose(fid);

  % Columns of M:
  % 1:a_star, 2:mf_det, 3:f_qnm_hz, 4:Mw_qnm, 5:rh_boltz_qnm,
  % 6:R_bh_schw_qnm, 7:T_bh_schw_qnm, 8:R_bh_kerr_qnm, 9:T_bh_kerr_qnm,
  % 10:a1_a0_boltz_schw, 11:a1_a0_boltz_kerr, 12:a1_a0_uni_kerr_unit,
  % 13:eta_kerr_boltz, 14:eta_kerr_uni,
  % 15:rho_kerr_boltz_pl, 16:rho_kerr_boltz_lh, 17:rho_kerr_uni_pl, 18:rho_kerr_uni_lh

  n_ev = rows(M);
  max_rel_sn = 0.0;
  for i = 1:n_ev
    a_s = M(i, 1);
    mw = M(i, 4);
    [R2_k, Tf_k, ~, ~] = kerr_sn_scattering(mw, a_s, true);
    [R2_s, Tf_s, ~, ~] = kerr_sn_scattering(mw, 0.0, true);
    Rk = sqrt(R2_k); Tk = sqrt(abs(Tf_k));
    Rs = sqrt(R2_s); Ts = sqrt(abs(Tf_s));

    errs = [
      abs(Rk - M(i, 8)) / max(abs(M(i, 8)), 1e-15),
      abs(Tk - M(i, 9)) / max(abs(M(i, 9)), 1e-15),
      abs(Rs - M(i, 6)) / max(abs(M(i, 6)), 1e-15),
      abs(Ts - M(i, 7)) / max(abs(M(i, 7)), 1e-15)
    ];
    max_rel_sn = max(max_rel_sn, max(errs));
  end
  fprintf('  12-event Kerr-SN + Schwarzschild-RW (48 quantities) max rel diff vs Python: %.3e\n', max_rel_sn);

  % 3. Independent 12-event Bayesian evidence & 90% credible bounds
  on_b_grid = csvread(fullfile(oct_dir, 'on_boltz_grid.csv'));
  on_u_grid = csvread(fullfile(oct_dir, 'on_uni_grid.csv'));
  x_grid = csvread(fullfile(oct_dir, 'x_grid.csv'))';
  if rows(x_grid) > 1, x_grid = x_grid'; end

  eta_b = M(:, 13);
  eta_u = M(:, 14);
  rh0   = M(:, 5);
  rho_b_pl = M(:, 15);
  rho_b_lh = M(:, 16);
  rho_u_pl = M(:, 17);
  rho_u_lh = M(:, 18);

  alpha_grid = linspace(0.0, 5.0, 501)';
  rh_grid    = linspace(0.0, 1.0, 401)';
  t_grid     = linspace(0.01, 3.0, 300)';

  % Point alpha = 1
  lnB_b_pt_pl = sum(log_pm_lik(eta_b, rho_b_pl));
  lnB_b_pt_lh = sum(log_pm_lik(eta_b, rho_b_lh));
  l_pt_x = sum(log_pm_lik(repmat(eta_b, 1, columns(on_b_grid)), on_b_grid), 1);
  lnB_b_pt_bl = log_trapz(l_pt_x, x_grid) - log(0.60);

  % Marginalized alpha in [0, 5] and [0, 2]
  logL_ba_pl = sum(log_pm_lik(alpha_grid * eta_b', repmat(rho_b_pl', rows(alpha_grid), 1)), 2);
  logL_ba_lh = sum(log_pm_lik(alpha_grid * eta_b', repmat(rho_b_lh', rows(alpha_grid), 1)), 2);
  lnB_b_m5_pl = log_trapz(logL_ba_pl, alpha_grid) - log(5.0);
  lnB_b_m5_lh = log_trapz(logL_ba_lh, alpha_grid) - log(5.0);
  m2 = alpha_grid <= 2.0 + 1e-12;
  lnB_b_m2_pl = log_trapz(logL_ba_pl(m2), alpha_grid(m2)) - log(2.0);
  lnB_b_m2_lh = log_trapz(logL_ba_lh(m2), alpha_grid(m2)) - log(2.0);

  logL_b_ax = zeros(rows(alpha_grid), columns(x_grid));
  for i = 1:n_ev
    logL_b_ax = logL_b_ax + log_pm_lik(alpha_grid * eta_b(i), repmat(on_b_grid(i, :), rows(alpha_grid), 1));
  end
  logL_ba_bl = zeros(rows(alpha_grid), 1);
  for k = 1:rows(alpha_grid)
    logL_ba_bl(k) = log_trapz(logL_b_ax(k, :), x_grid) - log(0.60);
  end
  lnB_b_m5_bl = log_trapz(logL_ba_bl, alpha_grid) - log(5.0);
  lnB_b_m2_bl = log_trapz(logL_ba_bl(m2), alpha_grid(m2)) - log(2.0);

  a90_pl = ci_upper(alpha_grid, logL_ba_pl, 0.90);
  a90_lh = ci_upper(alpha_grid, logL_ba_lh, 0.90);
  a90_bl = ci_upper(alpha_grid, logL_ba_bl, 0.90);

  % Universal |R_H| in [0, 1]
  logL_u_pl = sum(log_pm_lik(rh_grid * eta_u', repmat(rho_u_pl', rows(rh_grid), 1)), 2);
  logL_u_lh = sum(log_pm_lik(rh_grid * eta_u', repmat(rho_u_lh', rows(rh_grid), 1)), 2);
  lnB_u_pl = log_trapz(logL_u_pl, rh_grid);
  lnB_u_lh = log_trapz(logL_u_lh, rh_grid);

  logL_u_rx = zeros(rows(rh_grid), columns(x_grid));
  for i = 1:n_ev
    logL_u_rx = logL_u_rx + log_pm_lik(rh_grid * eta_u(i), repmat(on_u_grid(i, :), rows(rh_grid), 1));
  end
  logL_u_bl = zeros(rows(rh_grid), 1);
  for k = 1:rows(rh_grid)
    logL_u_bl(k) = log_trapz(logL_u_rx(k, :), x_grid) - log(0.60);
  end
  lnB_u_bl = log_trapz(logL_u_bl, rh_grid);

  rh90_pl = ci_upper(rh_grid, logL_u_pl, 0.90);
  rh90_lh = ci_upper(rh_grid, logL_u_lh, 0.90);
  rh90_bl = ci_upper(rh_grid, logL_u_bl, 0.90);

  % Effective horizon temperature T_eff / T_H in [0.01, 3.0]
  rh_tau = repmat(rh0', rows(t_grid), 1) .^ repmat(1.0 ./ t_grid, 1, n_ev);
  eta_tau = rh_tau .* repmat(eta_u', rows(t_grid), 1);
  logL_t_pl = sum(log_pm_lik(eta_tau, repmat(rho_u_pl', rows(t_grid), 1)), 2);
  logL_t_lh = sum(log_pm_lik(eta_tau, repmat(rho_u_lh', rows(t_grid), 1)), 2);
  logL_t_tx = zeros(rows(t_grid), columns(x_grid));
  for i = 1:n_ev
    logL_t_tx = logL_t_tx + log_pm_lik(repmat(eta_tau(:, i), 1, columns(x_grid)), repmat(on_u_grid(i, :), rows(t_grid), 1));
  end
  logL_t_bl = zeros(rows(t_grid), 1);
  for k = 1:rows(t_grid)
    logL_t_bl(k) = log_trapz(logL_t_tx(k, :), x_grid) - log(0.60);
  end
  lnB_t_pl = log_trapz(logL_t_pl, t_grid) - log(t_grid(end) - t_grid(1));
  lnB_t_lh = log_trapz(logL_t_lh, t_grid) - log(t_grid(end) - t_grid(1));
  lnB_t_bl = log_trapz(logL_t_bl, t_grid) - log(t_grid(end) - t_grid(1));

  t90_pl = ci_upper(t_grid, logL_t_pl, 0.90);
  t90_lh = ci_upper(t_grid, logL_t_lh, 0.90);
  t90_bl = ci_upper(t_grid, logL_t_bl, 0.90);

  fprintf('  OCTAVE_BAYES_JSON: {"max_rel_sn": %.6e, "lnB_boltz_pt_pl": %.12f, "lnB_boltz_pt_lh": %.12f, "lnB_boltz_pt_blind": %.12f, "lnB_boltz_marg2_pl": %.12f, "lnB_boltz_marg2_lh": %.12f, "lnB_boltz_marg2_blind": %.12f, "lnB_boltz_marg5_pl": %.12f, "lnB_boltz_marg5_lh": %.12f, "lnB_boltz_marg5_blind": %.12f, "alpha_boltz_90_pl": %.12f, "alpha_boltz_90_lh": %.12f, "alpha_boltz_90_blind": %.12f, "lnB_uni_pl": %.12f, "lnB_uni_lh": %.12f, "lnB_uni_blind": %.12f, "rh_uni_90_pl": %.12f, "rh_uni_90_lh": %.12f, "rh_uni_90_blind": %.12f, "lnB_teff_pl": %.12f, "lnB_teff_lh": %.12f, "lnB_teff_blind": %.12f, "teff_over_th_90_pl": %.12f, "teff_over_th_90_lh": %.12f, "teff_over_th_90_blind": %.12f}\n', ...
          max_rel_sn, lnB_b_pt_pl, lnB_b_pt_lh, lnB_b_pt_bl, ...
          lnB_b_m2_pl, lnB_b_m2_lh, lnB_b_m2_bl, ...
          lnB_b_m5_pl, lnB_b_m5_lh, lnB_b_m5_bl, ...
          a90_pl, a90_lh, a90_bl, ...
          lnB_u_pl, lnB_u_lh, lnB_u_bl, ...
          rh90_pl, rh90_lh, rh90_bl, ...
          lnB_t_pl, lnB_t_lh, lnB_t_bl, ...
          t90_pl, t90_lh, t90_bl);
end

function [lam, A] = spheroidal_lambda(s, l, m, c)
  n_modes = 30;
  j_min = max(abs(m), abs(s));
  N = n_modes + 2;
  js = (j_min:(j_min + N - 1))';
  X = zeros(N, N);
  for i = 1:N
    j = js(i);
    if j > 0
      X(i, i) = -m * s / (j * (j + 1.0));
    end
    if i < N
      jp = j + 1.0;
      val = sqrt(((jp*jp - m*m) * (jp*jp - s*s)) / (jp*jp * (2*j + 1.0) * (2*j + 3.0)));
      X(i, i+1) = val;
      X(i+1, i) = val;
    end
  end
  X2 = X * X;
  X2 = X2(1:n_modes, 1:n_modes);
  X1 = X(1:n_modes, 1:n_modes);
  j_sub = js(1:n_modes);
  H = diag(j_sub .* (j_sub + 1.0) - s * (s + 1.0)) - (c * c) * X2 + (2.0 * s * c) * X1;
  evals = sort(eig(H));
  A = evals(l - j_min + 1);
  lam = A + c * c - 2.0 * m * c;
end

function u = u_from_rstar_vec(rstar_arr, a)
  rp = 1.0 + sqrt(1.0 - a*a);
  rm = 1.0 - sqrt(1.0 - a*a);
  c_p = 2.0 * rp / (rp - rm);
  c_m = 2.0 * rm / (rp - rm);
  u = zeros(size(rstar_arr));

  mask_lo = rstar_arr < (rp - 2.0);
  if any(mask_lo)
    rs = rstar_arr(mask_lo);
    ln_u = (rs - rp + c_m * log((rp - rm) / 2.0)) / c_p + log(2.0);
    ul = exp(min(ln_u, 20.0));
    for it = 1:30
      r = rp + ul;
      f = r + c_p * log(ul / 2.0) - c_m * log((ul + rp - rm) / 2.0) - rs;
      df = (r .* r + a*a) ./ (ul .* (ul + rp - rm));
      du = -f ./ df;
      ul_new = ul + du;
      ul = (ul_new > 0) .* ul_new + (ul_new <= 0) .* (0.5 * ul);
      if max(abs(du) ./ max(ul, 1e-300)) < 1e-14, break; end
    end
    u(mask_lo) = ul;
  end

  mask_hi = ~mask_lo;
  if any(mask_hi)
    rs = rstar_arr(mask_hi);
    uh = max(0.5, rs - rp);
    for it = 1:30
      r = rp + uh;
      f = r + c_p * log(uh / 2.0) - c_m * log((uh + rp - rm) / 2.0) - rs;
      df = (r .* r + a*a) ./ (uh .* (uh + rp - rm));
      du = -f ./ df;
      uh_new = uh + du;
      uh = (uh_new > 0) .* uh_new + (uh_new <= 0) .* (0.5 * uh);
      if max(abs(du) ./ max(uh, 1.0)) < 1e-14, break; end
    end
    u(mask_hi) = uh;
  end
end

function [F, U, c0] = sn_coeffs_u_vec(u, w, a, m, lam)
  rp = 1.0 + sqrt(1.0 - a*a);
  rm = 1.0 - sqrt(1.0 - a*a);
  r = rp + u;
  Delta = u .* (u + rp - rm);
  dDelta = 2.0 * r - 2.0;
  K = (r .* r + a*a) * w - a * m;
  dK = 2.0 * r * w;
  am_w = a * w - m;

  c0 = -12i * w + lam * (lam + 2.0) - 12.0 * a * w * am_w;
  c1 = 8i * a * (3.0 * a * w - lam * am_w);
  c2 = -24i * a * am_w + 12.0 * a * a * (1.0 - 2.0 * am_w * am_w);
  c3 = 24i * (a^3) * am_w - 24.0 * a * a;
  c4 = 12.0 * (a^4);

  r2 = r .* r; r3 = r2 .* r; r4 = r3 .* r; r5 = r4 .* r;
  eta = c0 + c1 ./ r + c2 ./ r2 + c3 ./ r3 + c4 ./ r4;
  deta = -c1 ./ r2 - 2.0 * c2 ./ r3 - 3.0 * c3 ./ r4 - 4.0 * c4 ./ r5;

  r2a2 = r2 + a*a;
  F = (deta ./ eta) .* (Delta ./ r2a2);

  f_b = -1i * K + r - 1.0 - 2.0 * Delta ./ r;
  df_b = -1i * dK + 1.0 - 2.0 * (1.0 - a*a ./ r2);
  d2f_b = -2i * w - 4.0 * a * a ./ r3;

  Delta_VT = -(K .* K + 4i * (r - 1.0) .* K) + Delta .* (8i * w * r + lam);
  Delta2_2dalpha = 2.0 * ( ...
    -2i * (dK .* Delta - K .* dDelta) .* f_b ...
    - 2i * K .* Delta .* df_b ...
    + (Delta .* Delta) .* (6i * w + 6.0 * (2.0 ./ r2 - 2.0 * a * a ./ r3)) ...
  );
  Delta2_dbpD = 2.0 * (2.0 * Delta - dDelta .* dDelta) .* f_b + 2.0 * dDelta .* Delta .* df_b + 2.0 * (Delta .* Delta) .* d2f_b;
  Delta2_alpha_bpD = Delta .* ( ...
    -2i * K .* f_b + Delta .* (3i * dK + lam + 6.0 * Delta ./ r2) ...
    + 2.0 * dDelta .* f_b + 2.0 * Delta .* df_b ...
  );
  Delta_U1 = Delta_VT + (Delta2_2dalpha + Delta2_dbpD - (deta ./ eta) .* Delta2_alpha_bpD) ./ (2.0 * f_b);

  G = -2.0 * (r - 1.0) ./ r2a2 + r .* Delta ./ (r2a2 .* r2a2);
  dG_dr = (-2.0 * r2a2 + 4.0 * r .* (r - 1.0)) ./ (r2a2 .* r2a2) + ((Delta + r .* dDelta) .* r2a2 - 4.0 * r .* r .* Delta) ./ (r2a2 .^ 3);
  dG_drstar = (Delta ./ r2a2) .* dG_dr;
  U = Delta_U1 ./ (r2a2 .* r2a2) + G .* G + dG_drstar - F .* G;
end

function [R_sq, T_flux, flux_err, lam] = kerr_sn_scattering(w, a, high_acc)
  m = 2; l = 2;
  [lam, ~] = spheroidal_lambda(-2, l, m, a * w);
  rp = 1.0 + sqrt(1.0 - a*a);
  rm = 1.0 - sqrt(1.0 - a*a);
  c_p = 2.0 * rp / (rp - rm);
  Omega_H = a / (2.0 * rp);
  k_H = w - m * Omega_H;

  if high_acc
    rmin = -max(60.0, 28.0 * c_p);
    rmax = max(2500.0, 600.0 / max(w, 0.04));
    h_target = 0.035 / max([1.0, abs(w), abs(k_H)]);
    n_steps = max(6000, ceil((rmax - rmin) / h_target));
  else
    rmin = -max(50.0, 24.0 * c_p);
    rmax = max(600.0, 240.0 / max(w, 0.04));
    h_target = 0.06 / max([1.0, abs(w), abs(k_H)]);
    n_steps = max(3500, ceil((rmax - rmin) / h_target));
  end

  h = (rmax - rmin) / n_steps;
  rs_grid = linspace(rmin, rmax, 2 * n_steps + 1);
  u_grid = u_from_rstar_vec(rs_grid, a);
  [F_grid, U_grid, c0] = sn_coeffs_u_vec(u_grid, w, a, m, lam);

  X = exp(-1i * k_H * rmin);
  dX = (-1i * k_H) * X;
  h2 = 0.5 * h;
  h6 = h / 6.0;

  for i = 1:n_steps
    j = 2 * i - 1;
    F1 = F_grid(j); U1 = U_grid(j);
    Fm = F_grid(j + 1); Um = U_grid(j + 1);
    F4 = F_grid(j + 2); U4 = U_grid(j + 2);

    k1x = dX; k1dx = F1 * dX + U1 * X;
    x2 = X + h2 * k1x; dx2 = dX + h2 * k1dx;
    k2x = dx2; k2dx = Fm * dx2 + Um * x2;
    x3 = X + h2 * k2x; dx3 = dX + h2 * k2dx;
    k3x = dx3; k3dx = Fm * dx3 + Um * x3;
    x4 = X + h * k3x; dx4 = dX + h * k3dx;
    k4x = dx4; k4dx = F4 * dx4 + U4 * x4;

    X = X + h6 * (k1x + 2.0 * k2x + 2.0 * k3x + k4x);
    dX = dX + h6 * (k1dx + 2.0 * k2dx + 2.0 * k3dx + k4dx);
  end

  u_end = u_grid(end);
  r_end = rp + u_end;
  R1 = 1e4; R2 = 2e4;
  [F_a, U_a, ~] = sn_coeffs_u_vec([R1 - rp, R2 - rp], w, a, m, lam);
  f2 = (R2 * (R2 * R2 * F_a(2)) - R1 * (R1 * R1 * F_a(1))) / (R2 - R1);
  f3 = (R1 * R1 * F_a(1) - f2) * R1;
  y1 = R1 * R1 * (U_a(1) + w * w);
  y2 = R2 * R2 * (U_a(2) + w * w);
  u2 = (R2 * y2 - R1 * y1) / (R2 - R1);
  u3 = (y1 - u2) * R1;

  Delta_end = u_end * (u_end + rp - rm);
  dr_drstar = Delta_end / (r_end * r_end + a * a);

  [phi_in, dphi_in]   = asymp_basis(-1.0, w, rmax, r_end, dr_drstar, f2, f3, u2, u3);
  [phi_out, dphi_out] = asymp_basis(+1.0, w, rmax, r_end, dr_drstar, f2, f3, u2, u3);
  det_v = phi_in * dphi_out - phi_out * dphi_in;
  A_in = (X * dphi_out - dX * phi_out) / det_v;
  A_out = (phi_in * dX - dphi_in * X) / det_v;

  C2 = ((lam + 2.0)^2 + 4.0 * a * w * m - 4.0 * (a * w)^2) * (lam^2 + 36.0 * a * w * m - 36.0 * (a * w)^2) ...
       + (2.0 * lam + 3.0) * (96.0 * (a * w)^2 - 48.0 * a * w * m) + 144.0 * (w^2) * (1.0 - a * a);

  R_sq = (C2 / (abs(c0)^2)) * (abs(A_out / A_in)^2);
  T_flux = (k_H / w) / (abs(A_in)^2);
  flux_err = abs(R_sq + T_flux - 1.0);
end

function [phi, dphi] = asymp_basis(sigma, w, rmax, r_end, dr_drstar, f2, f3, u2, u3)
  s_iw = 1i * sigma * w;
  a1 = -0.5 * f2 - u2 / (2.0 * s_iw);
  a2 = a1 + (2.0 * a1 - s_iw * (f2 * a1 + f3) - (u2 * a1 + u3)) / (4.0 * s_iw);
  P = 1.0 + a1 / r_end + a2 / (r_end * r_end);
  dP_drstar = dr_drstar * (-a1 / (r_end * r_end) - 2.0 * a2 / (r_end^3));
  e = exp(s_iw * rmax);
  phi = e * P;
  dphi = e * (s_iw * P + dP_drstar);
end

function ll = log_pm_lik(rho_opt, rho_obs)
  u = rho_opt .* rho_obs;
  ll = -0.5 * (rho_opt .^ 2) + log(besseli(0, u, 1)) + u;
end

function lt = log_trapz(log_y, x)
  m = max(log_y);
  lt = m + log(trapz(x, exp(log_y - m)));
end

function q = ci_upper(grid, log_post, level)
  m = max(log_post);
  p = exp(log_post - m);
  cdf = zeros(size(grid));
  cdf(2:end) = cumsum(0.5 * (p(1:end-1) + p(2:end)) .* diff(grid));
  cdf = cdf / cdf(end);
  q = interp1(cdf, grid, level);
end
