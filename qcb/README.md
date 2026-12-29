# Quantum compressed breakup (QCB)

Code and data for *A quantum algorithm for capillary breakup and its end-to-end cost* by Kantipudi Charan Sai Sree.

## Layout

```
qcb/
  requirements.txt          Python packages and the versions used
  supplementary.pdf         what every file does, with the central code printed
  scripts/
    figstyle.py             plotting style shared by the figures
    fig_circuits.tex        Figure 1 (LaTeX, quantikz package)
    graphical_abstract.py   graphical abstract
    qcb_1d/                 slender-jet solver, linear circuit, 1-D compression
    qcb_ext/                amplitude estimation, noise, 60-case study, variational step
    qcb_carleman/           Carleman linearisation, single expansion and restarted
    qcb_3d/                 3-D Navier-Stokes runs, bond dimensions, cost comparison
    qcb_ft/                 checks of the error bounds, fault-tolerant cost, statistics
  data/                     stored outputs, one folder per script folder
  figures/                  every figure as PDF and PNG
```

Each script folder has a short README with its commands.

## Which script makes what

| Result | Script |
|---|---|
| Figure 1 | `scripts/fig_circuits.tex` |
| Figures 2 and 4 | `scripts/qcb_1d/fig_qcb.py` |
| Figures 3 and 5 | `scripts/qcb_ext/fig_ext.py` |
| Figure 6 | `scripts/qcb_carleman/fig_carleman.py` |
| Figures 7 and 8 | `scripts/qcb_3d/fig_3d.py` |
| Figure 9 | `scripts/qcb_ft/fig_ft.py` |
| Table 1 | `scripts/qcb_1d/run_reference.py`, `run_qtt.py` |
| Table 2 | `scripts/qcb_3d/cost_model.py` |
| Table 3 | `scripts/qcb_ft/ft_estimate.py` |

## Running

The code was run with Python 3.13.

```
pip install -r requirements.txt
cd scripts/qcb_1d
python qcb_linear_circuit.py
python fig_qcb.py .. ../../data/qcb_1d
```

Run each script from its own folder. Most take about a minute or less. The slow ones are the reference run at N = 2048 (about 25 minutes), the 60 nonlinear runs in `qcb_calib.py` (about an hour) and the fine three-dimensional runs (about 1.5 hours each). Their results are stored in `data/`, so Figures 2 to 6 and 9 can be redrawn straight away.

Figure 1 is drawn in LaTeX. From `scripts/`, run

```
pdflatex -output-directory=../figures -jobname=fig1_qcb_circuits fig_circuits.tex
```

Figures 7 and 8 and the graphical abstract need the full three-dimensional fields. These take about 370 MB, so they are not in the repository; `modelh3d.py` recreates them. Four key frames per configuration are in `data/qcb_3d/fields_3d_fine_keyframes.npz`.

## Names that differ from the paper

The Carleman level is J in the paper and `K` in the code. The success probability is p in the paper and `a` in the amplitude-estimation scripts.
