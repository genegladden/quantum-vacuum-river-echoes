# Makefile for the unified REVTeX 4-2 preprint and numerical verification.
# Author: Gene Eliot Gladden
#
#   make            build main.pdf, run the Python suites that need no external strain,
#                   and run all five MATLAB/GNU Octave mirrors
#   make pdf        build main.pdf (pdflatex + bibtex + pdflatex x2)
#   make verify     run the Python verification suites that need no external strain
#   make octave     run all five MATLAB/GNU Octave mirrors
#   make data       download missing public GWOSC strain files and verify SHA-256 checksums
#   make clean      remove LaTeX auxiliary files and Python caches
#
# The GW150914, GWTC-3 stack, and Kerr/Bayesian Python pipelines also read the
# public 4096 s GWOSC strain files, which are not bundled; see README.md.

LATEX   ?= pdflatex
BIBTEX  ?= bibtex
PYTHON  ?= python3
OCTAVE  ?= octave

.PHONY: all pdf verify octave data clean

all: pdf verify octave

pdf: main.pdf

main.pdf: main.tex references.bib $(wildcard figures/*.png)
	$(LATEX) -interaction=nonstopmode -halt-on-error main.tex
	$(BIBTEX) main
	$(LATEX) -interaction=nonstopmode -halt-on-error main.tex
	$(LATEX) -interaction=nonstopmode -halt-on-error main.tex

verify:
	cd code && $(PYTHON) quantum_vacuum_river_v7.py
	cd code && $(PYTHON) spin2_kerr_river.py

octave:
	cd code && $(OCTAVE) --no-gui --eval "quantum_vacuum_river_v7();"
	cd code && $(OCTAVE) --no-gui --eval "spin2_kerr_river();"
	cd code && $(OCTAVE) --no-gui --eval "gw150914_echo_analysis();"
	cd code && $(OCTAVE) --no-gui --eval "gwtc3_echo_stack();"
	cd code && $(OCTAVE) --no-gui --eval "kerr_sn_bayesian_echo();"

data:
	cd code && $(PYTHON) fetch_gwosc_data.py

clean:
	rm -f main.aux main.bbl main.blg main.log main.out mainNotes.bib
	rm -rf code/__pycache__
