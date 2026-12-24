# Superfluid Acoustic-Metric River Model: Kerr Scattering, LHAASO Dispersion Bounds, and Multi-Event LIGO Echo Constraints

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25613822.svg)](https://doi.org/10.5281/zenodo.25613822)

**Author:** Gene Eliot Gladden (Independent Researcher, Issaquah, WA, USA)
**Date:** December 23, 2026
**Version:** 1.0.0
**Format:** Two-column REVTeX 4-2 preprint (`aps,prd,twocolumn`), 14 pages. The compiled paper is `main.pdf`.
**Archive DOI:** [10.5281/zenodo.25613823](https://doi.org/10.5281/zenodo.25613823) (v1.0.0) · [10.5281/zenodo.25613822](https://doi.org/10.5281/zenodo.25613822) (all versions)

## Summary

This preprint treats the Quantum Vacuum River Hypothesis as an effective theory: its predictions must reproduce general relativity (GR) wherever GR is tested, and its distinctive near-horizon consequences are confronted with public data. The Gullstrand–Painlevé river metric and its superfluid Gross–Pitaevskii / Madelung acoustic-metric foundation reproduce Schwarzschild GR by coordinate identity. The Bogoliubov dispersion is confronted with LHAASO GRB 221009A. The rotating case is written as the Doran–Kerr river with a six-component Lorentz bivector, and an Einstein–aether coupling supplies spin-2 gravitational waves. Ringdown echo templates are computed with the Schwarzschild Regge–Wheeler barrier and with the exact Kerr Sasaki–Nakamura (l = 2, m = 2, s = −2) barrier, and are tested on public GWOSC LIGO strain for GW150914 and for a 12-event GWTC-1/2.1/3 stack, including a Bayesian evidence and posterior analysis.

## Falsified, excluded, and surviving branches

| Branch | Constraint | Status |
| --- | --- | --- |
| Uniform proton-scale condensate | LHAASO GRB 221009A | Falsified by 4.91 × 10^12; requires m\* c² > 3.663 × 10^11 GeV or gradient-suppressed dispersion |
| Lossless dispersive core | GW150914: A₁/A₀ < 0.255 fixed, < 0.400 blind; 12-event stack: α₉₀ < 0.165 (Planck) | Excluded (> 99.5% CL in the stack) |
| Boltzmann horizon, Schwarzschild-barrier templates | 12-event stack: α_Boltz,90 < 0.475 (Planck), < 0.670 (blind) | Excluded at > 99% CL for these templates |
| Exact Kerr–Boltzmann horizon (T_eff = T_H) | 12-event Bayesian: α_Boltz,90 < 2.33 (Planck), < 1.86 (LHAASO), < 2.25 (blind) | Survives; needs O4/O5 or ET/CE |
| Super-Hawking reflection T_eff > 1.5 T_H | T_eff/T_H < 1.08 (Planck), < 1.14 (LHAASO), < 1.47 (blind) | Excluded |
| Universal frequency-independent \|R_H\| | \|R_H\|₉₀ < 0.203 (Planck), < 0.219 (LHAASO), < 0.298 (blind) | Strongly constrained; ln B = −1.72 (Planck) |
| Einstein–aether spin-2 coupling | −5.995 × 10^−15 < c₁₃ < +1.332 × 10^−15; 0 < c₁₄ ≤ 2.5 × 10^−5 | Surviving window; microscopic origin open |

The LHAASO value \|R_H\|₉₀ < 0.219 is the three-decimal rounding of the computed 0.21845.

## Repository contents

| Path | Description |
| --- | --- |
| `main.tex`, `references.bib` | REVTeX 4-2 source and BibTeX database (44 references) |
| `main.pdf` | Compiled preprint (tracked) |
| `figures/` | Fig. 1 (Panels 1–4) and Figs. 2–8 |
| `code/quantum_vacuum_river_v7.py`, `.m` | River metric, superfluid dispersion, Regge–Wheeler echoes |
| `code/spin2_kerr_river.py`, `.m` | Rotating Kerr river and Einstein–aether spin-2 constraints |
| `code/gw150914_echo_analysis.py`, `.m` | Single-event GW150914 coherent echo search |
| `code/gwtc3_echo_stack.py`, `.m` | 12-event GWTC-1/2.1/3 coherent echo stack |
| `code/kerr_sn_bayesian_echo.py`, `.m` | Exact Kerr Sasaki–Nakamura barrier and 12-event Bayesian analysis |
| `code/plot_figure_10.py`, `code/plot_figure_11.py` | Plotting scripts for Fig. 7 and Fig. 8 of the paper |
| `code/fetch_gwosc_data.py` | Downloads missing public GWOSC strain files into `code/data/` and checks SHA-256 |
| `code/data/` | All 28 GWOSC 32 s strain files used (14 events × H1, L1), GW150914 CSV/JSON exports, candidate list with GWOSC URLs, manifest with SHA-256 checksums, and `stack_plot_data.npz` |
| `code/octave_inputs/` | Exported per-event segments, PSDs, templates, and grids used by the Octave mirrors |
| `code/gwtc3_results_summary.json`, `code/kerr_bayes_results_summary.json`, `code/plot_data.npz` | Saved numerical results and Fig. 8 plot arrays |
| `Makefile` | Build and verification commands |
| `CITATION.cff`, `.zenodo.json` | Citation and Zenodo metadata |
| `LICENSE` | MIT (code) and CC BY 4.0 (paper, figures, documentation) |

Figure file names keep their historical labels (`figure_5_…` to `figure_11_…`); in the paper these images are Figs. 2–8 in order of appearance.

## Reproduce in one command

```bash
make            # build main.pdf, run the v7 and spin-2/Kerr Python suites, run all five Octave mirrors
```

Requirements: a TeX distribution with REVTeX 4-2 (for example TeX Live `texlive-publishers`), Python 3 with NumPy and SciPy (matplotlib only to regenerate figures), and GNU Octave or MATLAB.

```bash
make pdf        # pdflatex + bibtex + pdflatex x2
make verify     # Python suites that need no external strain
make octave     # all five MATLAB/GNU Octave mirrors
make data       # download and checksum-verify the GWOSC strain files
make clean      # remove LaTeX auxiliary files
```

All scripts locate their inputs relative to their own location, so they can be run from any working directory.

### Full Python LIGO pipelines

The Octave mirrors and the plotting scripts use only bundled files. The full Python pipelines `gw150914_echo_analysis.py`, `gwtc3_echo_stack.py`, and `kerr_sn_bayesian_echo.py` also read the public 4096 s GWOSC strain files, which are 120–175 MB each (about 4.6 GB for all 28 files) and are not bundled.

```bash
cd code
python3 fetch_gwosc_data.py     # downloads missing files from GWOSC and verifies SHA-256
python3 gw150914_echo_analysis.py
python3 gwtc3_echo_stack.py     # writes results_summary.json and gwtc3_results_summary.json
python3 kerr_sn_bayesian_echo.py  # reads gwtc3_results_summary.json; writes kerr_bayes_results_summary.json
python3 plot_figure_10.py
python3 plot_figure_11.py
```

If a required 4096 s file is missing, `kerr_sn_bayesian_echo.py` stops with a message listing the missing files.

## Data

GWOSC data release DOIs: GW150914 `10.7935/K5MW2F23`; O3 open data `10.7935/gt1w-fz16`. Strain is the 4096 Hz GWOSC release. Every file name, byte size, and SHA-256 checksum is recorded in `code/data/gwosc_manifest.json`; download URLs are in `code/data/gwosc_candidates.json`.

| GW150914 GWOSC file (4096 Hz) | SHA-256 |
| --- | --- |
| `H-H1_GWOSC_4KHZ_R1-1126259447-32.txt.gz` | `fefe8717306109460b6c9cff74da6beb9e80ee624824b4b09bdd2c54ce9b4dfc` |
| `L-L1_GWOSC_4KHZ_R1-1126259447-32.txt.gz` | `43d30a710d6ed4a8f27d13f45182f3825cbe99f87287b518618c8ff0e25e0d7c` |
| `H-H1_GWOSC_4KHZ_R1-1126257415-4096.txt.gz` | `5097fe337fbf7fb2ce4873689981b34e4e6c5bdd91dfa728f9a6c3b858396a6b` |
| `L-L1_GWOSC_4KHZ_R1-1126257415-4096.txt.gz` | `30d3359c856b8d2a54b2fa75912d8a274bc0da46ff0be1ef9f4929feeedb9e23` |

## License

Code (all files in `code/` and the `Makefile`) is released under the MIT License. The paper, figures, and documentation (`main.tex`, `main.pdf`, `references.bib`, `figures/`, `README.md`, `CITATION.cff`, `.zenodo.json`) are released under CC BY 4.0. See `LICENSE`.

## How to cite

```bibtex
@misc{gladden2026riverechoes,
  author    = {Gladden, Gene Eliot},
  title     = {Superfluid Acoustic-Metric River Model: Kerr Scattering, LHAASO Dispersion Bounds, and Multi-Event LIGO Echo Constraints},
  year      = {2026},
  month     = dec,
  version   = {1.0.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25613823},
  url       = {https://doi.org/10.5281/zenodo.25613823},
  note      = {Preprint, version 1.0.0}
}
```

To cite all versions (always resolving to the latest release), use DOI [10.5281/zenodo.25613822](https://doi.org/10.5281/zenodo.25613822).
