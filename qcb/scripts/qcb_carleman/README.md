# Carleman linearisation (Section 3.5)

Run these from this folder. Outputs go to `../../data/qcb_carleman/`. The paper's level J is `K` in the code.

| File | Purpose |
|---|---|
| `carleman_test.py` | One expansion about h = 1, levels 1 to 5. Settings come from the environment variables M, KMAX, AMP, T and OUT. |
| `carleman_restart.py` | Restarted scheme without shot noise. |
| `restart_convergence.sh` | The 18 restarted cases of Figure 6(b), about 2 minutes. |
| `carleman_gate.py` | Compiled circuit with finite shots: 12 seeds at 4 shot counts, about 1 minute on 4 cores. |
| `carleman_cost.py` | Circuit runs, CNOTs and classical work. |
| `fig_carleman.py` | Figure 6 and `gate_stats.json`. |
| `carleman_tb.py`, `readouts.py`, `rate_readout_60.py` | A breakup-time readout based on how fast the neck thins. |

The last three are not used in the paper. That readout helped on single-mode disturbances, but on the 60 random cases it gave 2.4% rms against 2.7% for the fixed shift under the same fit, too small a gain to justify the extra step.
