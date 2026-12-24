% Spin-2 Gravitational Waves and the Rotating Kerr River Extension
% of the Quantum Vacuum River Hypothesis
%
% Author: Gene Eliot Gladden
% Date:   December 20, 2026
%
% MATLAB / GNU Octave mirror of spin2_kerr_river.py.
%   results = spin2_kerr_river();            % numerical verification
%   results = spin2_kerr_river('m.txt');     % also write key/value dump
%
% 1. Rotating Kerr river in Doran coordinates: Doran river speed
%    v(r,theta)/c = sqrt(2 M r / (r^2 + a^2 cos^2 theta)), Hamilton-Lisle
%    radial river speed beta(r) = sqrt(2 M r)/R, horizons r_+/- and
%    ergosphere r_ergo(theta), horizon angular velocity, axial twist zeta(r).
% 2. Einstein-aether coupling of a unit timelike river four-velocity:
%    spin-0, spin-1, spin-2 mode speeds, PPN alpha_1 and alpha_2, the
%    GW170817 bound on c_13, and the surviving parameter space.

function results = spin2_kerr_river(dumpfile)
  if nargin < 1
    dumpfile = '';
  end
  K.C = 299792458.0;
  K.G = 6.67430e-11;
  K.M_SUN = 1.98847e30;
  K.GM_SUN_KM = K.G * K.M_SUN / K.C^2 / 1000.0;
  K.CT_MIN = 1.0 - 3.0e-15;
  K.CT_MAX = 1.0 + 7.0e-16;
  K.ALPHA1_MAX = 1.0e-4;
  K.ALPHA2_SS_MAX = 1.0e-7;
  K.ALPHA2_STRONG_MAX = 1.0e-9;

  spins = [0.67, 0.99];
  results = struct();
  keys = {};
  vals = [];

  fprintf('Spin-2 Gravitational Waves and the Rotating Kerr River Extension\n');
  fprintf('Gene Eliot Gladden - December 20, 2026\n');
  fprintf('GM_sun/c^2 = %.6f km\n', K.GM_SUN_KM);

  for j = 1:numel(spins)
    a = spins(j);
    d = kerr_case(62.0, a, K);
    tag = sprintf('a%.2f', a);
    fprintf('\nKerr river, M = 62 M_sun, a_* = %.2f  (M = %.4f km)\n', a, d.M_km);
    fprintf('  outer horizon r_+            = %.6f M = %.4f km\n', d.r_plus_M, d.r_plus_km);
    fprintf('  inner horizon r_-            = %.6f M = %.4f km\n', d.r_minus_M, d.r_minus_km);
    fprintf('  ergosphere equator           = 2.000000 M = %.4f km\n', d.r_ergo_eq_km);
    fprintf('  ergosphere pole              = %.6f M = %.4f km\n', d.r_plus_M, d.r_ergo_pole_km);
    fprintf('  beta(r_+) , beta(r_-)        = %.12f , %.12f\n', d.beta_at_r_plus, d.beta_at_r_minus);
    fprintf('  Doran v/c on ergosphere (eq) = %.12f\n', d.v_doran_ergo_eq);
    fprintf('  Doran v/c on ergosphere (45) = %.12f\n', d.v_doran_ergo_mid);
    fprintf('  Doran v/c at r_+ equator     = %.12f\n', d.v_doran_rplus_eq);
    fprintf('  Doran v/c at r_+ pole        = %.12f\n', d.v_doran_rplus_pole);
    fprintf('  horizon angular velocity     = %.6f c^3/(GM)\n', d.omega_H);
    fprintf('  axial twist zeta(r_+)        = %.6f\n', d.zeta_r_plus);
    f = fieldnames(d);
    for i = 1:numel(f)
      keys{end+1} = [tag '.' f{i}];
      vals(end+1) = d.(f{i});
    end
    results.(tag) = d;
  end

  rg = surviving_region(K);
  fprintf('\nEinstein-aether constraints\n');
  fprintf('  GW170817 window on c13       = [%.4e, %.4e]\n', rg.c13_lower, rg.c13_upper);
  f = fieldnames(rg);
  for i = 1:numel(f)
    if ~strcmp(f{i}, 'c13_lower') && ~strcmp(f{i}, 'c13_upper')
      fprintf('  %-29s= %.6e\n', f{i}, rg.(f{i}));
    end
    keys{end+1} = ['region.' f{i}];
    vals(end+1) = rg.(f{i});
  end
  results.region = rg;

  pts = representative_points();
  fprintf('\nRepresentative points: label, c1, c2, c14, alpha1, alpha2, c_S, c_V, c_T\n');
  names = {'c1', 'c2', 'c14', 'alpha1', 'alpha2', 'c_S', 'c_V', 'c_T'};
  for i = 1:size(pts, 1)
    fprintf('  %s', pts{i, 1});
    for q = 2:9
      fprintf(' | %.6e', pts{i, q});
    end
    fprintf('\n');
    for q = 1:8
      keys{end+1} = sprintf('point%d.%s', i, names{q});
      vals(end+1) = pts{i, q + 1};
    end
  end

  ck = consistency_checks();
  fprintf('\nConsistency checks\n');
  f = fieldnames(ck);
  for i = 1:numel(f)
    fprintf('  %-35s= %.3e\n', f{i}, ck.(f{i}));
    keys{end+1} = ['check.' f{i}];
    vals(end+1) = ck.(f{i});
  end
  results.checks = ck;
  results.keys = keys;
  results.vals = vals;

  if ~isempty(dumpfile)
    fh = fopen(dumpfile, 'w');
    for i = 1:numel(keys)
      fprintf(fh, '%s %.17g\n', keys{i}, vals(i));
    end
    fclose(fh);
  end
end

function M = mass_km(m_msun, K)
  M = m_msun * K.GM_SUN_KM;
end

function rp = r_plus(a)
  rp = 1.0 + sqrt(1.0 - a * a);
end

function rm = r_minus(a)
  rm = 1.0 - sqrt(1.0 - a * a);
end

function re = r_ergo(a, theta)
  re = 1.0 + sqrt(1.0 - a * a * cos(theta)^2);
end

function b = beta_hl(r, a)
  b = sqrt(2.0 * r) / sqrt(r * r + a * a);
end

function v = v_doran(r, a, theta)
  v = sqrt(2.0 * r / (r * r + a * a * cos(theta)^2));
end

function w = omega_horizon(a)
  rp = r_plus(a);
  w = a / (rp * rp + a * a);
end

function z = zeta_twist(r, a, n)
  % zeta(r) = a * int_r^inf beta(r') dr' / R'^2, substitution r' = r / u^2,
  % composite Simpson rule (same as the Python implementation).
  if nargin < 3
    n = 20000;
  end
  if a == 0.0
    z = 0.0;
    return;
  end
  h = 1.0 / n;
  s = fzeta(0.0, r, a) + fzeta(1.0, r, a);
  for i = 1:(n - 1)
    if mod(i, 2) == 1
      w = 4.0;
    else
      w = 2.0;
    end
    s = s + w * fzeta(i * h, r, a);
  end
  z = s * h / 3.0;
end

function y = fzeta(u, r, a)
  if u == 0.0
    y = 0.0;
    return;
  end
  rp = r / (u * u);
  y = a * sqrt(2.0 * rp) / (rp * rp + a * a)^1.5 * (2.0 * r / u^3);
end

function out = kerr_case(m_msun, a, K)
  M = mass_km(m_msun, K);
  rp = r_plus(a);
  rm = r_minus(a);
  out = struct();
  out.M_km = M;
  out.r_plus_M = rp;
  out.r_minus_M = rm;
  out.r_plus_km = rp * M;
  out.r_minus_km = rm * M;
  out.r_ergo_eq_km = r_ergo(a, pi / 2) * M;
  out.r_ergo_pole_km = r_ergo(a, 0.0) * M;
  out.beta_at_r_plus = beta_hl(rp, a);
  out.beta_at_r_minus = beta_hl(rm, a);
  out.v_doran_ergo_eq = v_doran(r_ergo(a, pi / 2), a, pi / 2);
  out.v_doran_ergo_mid = v_doran(r_ergo(a, pi / 4), a, pi / 4);
  out.v_doran_rplus_pole = v_doran(rp, a, 0.0);
  out.v_doran_rplus_eq = v_doran(rp, a, pi / 2);
  out.omega_H = omega_horizon(a);
  out.zeta_r_plus = zeta_twist(rp, a);
  out.ergo_eq_over_rplus = 2.0 / rp;
end

function c13 = c13_from_cT(cT)
  c13 = 1.0 - 1.0 / (cT * cT);
end

function a1 = alpha1(c1, c2, c3, c4)
  den = 2.0 * c1 - c1 * c1 + c3 * c3;
  a1 = -8.0 * (c3 * c3 + c1 * c4) / den;
end

function a2 = alpha2(c1, c2, c3, c4)
  % Jacobson (2008) form
  a1 = alpha1(c1, c2, c3, c4);
  c14 = c1 + c4;
  c123 = c1 + c2 + c3;
  a2 = a1 / 2.0 - (c1 + 2.0 * c3 - c4) * (2.0 * c1 + 3.0 * c2 + c3 + c4) / (c123 * (2.0 - c14));
end

function a2 = alpha2_fj(c1, c2, c3, c4)
  % Foster & Jacobson (2006) Eq. (11) form, independent cross-check
  c13 = c1 + c3;
  c14 = c1 + c4;
  c123 = c1 + c2 + c3;
  term1 = (2.0 * c13 - c14)^2 / (c123 * (2.0 - c14));
  term2 = (12.0 * c3 * c13 + 2.0 * c1 * c14 * (1.0 - 2.0 * c14) + (c1 * c1 - c3 * c3) * (4.0 - 6.0 * c13 + 7.0 * c14)) / ((2.0 - c14) * (2.0 * c1 - c1 * c1 + c3 * c3));
  a2 = term1 - term2;
end

function a2 = alpha2_c13_zero(c2, c14)
  a2 = c14 * (c14 + 2.0 * c2 * c14 - c2) / (c2 * (2.0 - c14));
end

function [cS2, cV2, cT2] = speeds(c1, c2, c3, c4)
  c13 = c1 + c3;
  c14 = c1 + c4;
  c123 = c1 + c2 + c3;
  cminus = c1 - c3;
  cS2 = c123 * (2.0 - c14) / (c14 * (1.0 - c13) * (2.0 + c13 + 3.0 * c2));
  cV2 = (2.0 * c1 - c13 * cminus) / (2.0 * c14 * (1.0 - c13));
  cT2 = 1.0 / (1.0 - c13);
end

function c2 = solve_alpha2_c2(c14, target)
  den = target * (2.0 - c14) - 2.0 * c14 * c14 + c14;
  c2 = c14 * c14 / den;
end

function out = surviving_region(K)
  out = struct();
  out.c13_upper = c13_from_cT(K.CT_MAX);
  out.c13_lower = c13_from_cT(K.CT_MIN);
  out.c14_max_alpha1 = K.ALPHA1_MAX / 4.0;
  out.c14_max_vector = 2.5e-5;
  out.c2_bbn_min = -2.0 / 27.0;
  out.c2_bbn_max = 2.0 / 21.0;
  out.c2_scalar_max = 0.095;
  out.branch1_c14_max = 2.0e-7;
  out.branch2_c14_min = 2.0e-6;
  out.branch2_c14_max = 2.5e-5;
  for c14 = [1.0e-7, 2.0e-6, 1.0e-5, 2.5e-5]
    tag = pyexp(c14);
    out.(['c2_alpha2_plus_at_c14_' tag]) = solve_alpha2_c2(c14, +K.ALPHA2_SS_MAX);
    out.(['c2_alpha2_minus_at_c14_' tag]) = solve_alpha2_c2(c14, -K.ALPHA2_SS_MAX);
    out.(['c2_alpha2_zero_at_c14_' tag]) = c14 / (1.0 - 2.0 * c14);
  end
  for c14 = [1.0e-5, 2.5e-5]
    tag = pyexp(c14);
    lo = max(c14, solve_alpha2_c2(c14, +K.ALPHA2_SS_MAX));
    hi = solve_alpha2_c2(c14, -K.ALPHA2_SS_MAX);
    out.(['branch2_width_c2_' tag]) = hi - lo;
    out.(['branch2_relwidth_c2_' tag]) = (hi - lo) / c14;
  end
  out.strong_branch1_c14_max = 2.0 * K.ALPHA2_STRONG_MAX;
end

function t = pyexp(x)
  % format like Python f"{x:.1e}", e.g. 1.0e-07
  e = floor(log10(x) + 1e-12);
  mant = x / 10^e;
  t = sprintf('%.1fe%s%02d', mant, ternary(e < 0, '-', '+'), abs(e));
end

function y = ternary(c, a, b)
  if c
    y = a;
  else
    y = b;
  end
end

function checks = consistency_checks()
  checks = struct();
  P = [0.01, 0.02, -0.01, -0.00999; 0.3, 0.1, -0.2, -0.25; 0.05, 0.004, -0.05, -0.04999; -0.1, 0.05, 0.1, 0.1];
  worst = 0.0;
  for i = 1:size(P, 1)
    a = alpha2(P(i, 1), P(i, 2), P(i, 3), P(i, 4));
    b = alpha2_fj(P(i, 1), P(i, 2), P(i, 3), P(i, 4));
    worst = max(worst, abs(a - b) / max([abs(a), abs(b), 1e-300]));
  end
  checks.alpha2_two_forms_max_rel = worst;

  Q = [0.01, 0.03, 1e-6; 0.2, 0.05, 1e-5; 0.001, 1e-6, 5e-7];
  worst = 0.0;
  for i = 1:size(Q, 1)
    c1 = Q(i, 1); c2 = Q(i, 2); c14 = Q(i, 3);
    a = alpha2(c1, c2, -c1, c14 - c1);
    b = alpha2_c13_zero(c2, c14);
    worst = max(worst, abs(a - b) / abs(b));
  end
  checks.alpha2_c13zero_limit_max_rel = worst;

  Q2 = [0.01, 0.03, 1e-6; 0.2, 0.05, 1e-5];
  worst = 0.0;
  for i = 1:size(Q2, 1)
    c1 = Q2(i, 1); c2 = Q2(i, 2); c14 = Q2(i, 3);
    a = alpha1(c1, c2, -c1, c14 - c1);
    worst = max(worst, abs(a / (-4.0 * c14) - 1.0));
  end
  checks.alpha1_limit_max_rel = worst;

  worst = 0.0;
  for a = [0.67, 0.99]
    for r = [0.5, 1.0, 1.7, 3.0, 10.0]
      for th = [0.0, 0.7, pi / 2]
        R = sqrt(r * r + a * a);
        rho = sqrt(r * r + a * a * cos(th)^2);
        worst = max(worst, abs(v_doran(r, a, th) - beta_hl(r, a) * R / rho) / v_doran(r, a, th));
      end
    end
  end
  checks.doran_vs_hl_relation_max_rel = worst;
end

function rows = representative_points()
  labels = {'branch (i)', 'branch (i)', 'branch (ii)', 'excluded: c2 << c14'};
  c2s = [0.005, 0.05, 1.0e-5 + 1.0e-7, 1.0e-6];
  c14s = [1.0e-7, 1.0e-7, 1.0e-5, 1.0e-5];
  rows = cell(4, 9);
  for i = 1:4
    c2 = c2s(i); c14 = c14s(i);
    c1 = max(0.5 * (c14 + 1.0), 2.0 * c14);
    c3 = -c1; c4 = c14 - c1;
    [cS2, cV2, cT2] = speeds(c1, c2, c3, c4);
    rows(i, :) = {labels{i}, c1, c2, c14, alpha1(c1, c2, c3, c4), alpha2(c1, c2, c3, c4), sqrt(cS2), sqrt(cV2), sqrt(cT2)};
  end
end
