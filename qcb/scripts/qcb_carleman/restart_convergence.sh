#!/bin/sh
# Convergence of restarted Carleman in level K, interval and mode number (4 jobs at a time).
# TAU=adapt:c means interval = c * h_min.
export OMP_NUM_THREADS=1
D=../../data/qcb_carleman/conv; mkdir -p $D
for M in 4 8; do for K in 1 2 3; do for c in 1.0 0.5 0.25; do echo "$M $K $c"; done; done; done |
xargs -P 4 -L 1 sh -c 'M=$0 K=$1 TAU=adapt:$2 OUT='$D'/M$0_K$1_c$2.json python3 -W ignore carleman_restart.py >/dev/null'
