#!/bin/bash
# Portuguese figures -> paper/figures_pt/ (the English figures are not touched)
cd "$(dirname "$0")/.."
run() { python3 -c "import sys; sys.path.insert(0,'scripts'); import pt_figs, runpy; sys.argv=['$1']+sys.argv[1:]; runpy.run_path('$1', run_name='__main__')" "${@:2}"; }
run scripts/make_paper_figures.py theory,main,calib,budget,seq,hw
run scripts/make_rev2.py
run scripts/make_rev4.py
run scripts/make_measured.py
