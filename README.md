# Physics-Informed Deep Kernel Learning for Traffic State Reconstruction (NGSIM US-101)

Reconstruct the traffic density field of a freeway segment from a small fraction of observed space-time cells, using a
**physics-informed deep kernel Gaussian process (PI-DKL)**: a GP whose kernel acts on features learned by a neural network,
trained with the Lighthill-Whitham-Richards (LWR) conservation law as an extra loss. The repository contains two notebooks:

1. a **macroscopic physics model** (Edie aggregation, fundamental-diagram calibration, Godunov/CTM solver), and
2. the **reconstruction experiment** comparing PI-DKL against GP, deep-kernel GP, MLP and physics-informed MLP baselines,
   with calibrated uncertainty.

> **Status: research prototype.** Results come from a single 14-minute NGSIM US-101 segment and 3 random observation masks per
> setting. Treat differences of a point or two as within noise. Novelty relative to existing physics-informed GP work has not
> been verified; see "Limitations" and "Related work".

## Key results (NGSIM US-101, 07:50-08:05)

Task: hide most cells of a 16 x 28 density grid (40 m x 30 s cells, 5 mainline lanes) and reconstruct them from the observed ones.
Metric: relative L2 error on the hidden cells, mean ± std over 3 random masks (lower is better).

| Model | 10% observed | 20% observed | 40% observed |
|---|---|---|---|
| mean | 26.2 ± 0.2 | 26.2 ± 0.7 | 26.9 ± 1.1 |
| interp | 22.4 ± 3.0 | 19.7 ± 1.3 | 18.4 ± 1.6 |
| NN | 25.8 ± 5.4 | 18.2 ± 3.8 | 14.5 ± 1.6 |
| PIDL-NN (MLP + LWR loss) | 17.9 ± 1.2 | 14.2 ± 0.5 | 13.5 ± 0.8 |
| GP | 21.8 ± 4.4 | 16.9 ± 2.2 | 13.0 ± 0.7 |
| DKL | 27.8 ± 6.3 | 17.0 ± 3.0 | 13.4 ± 2.1 |
| **PI-DKL** | **17.8 ± 1.1** | **14.0 ± 0.3** | **12.8 ± 1.9** |

Uncertainty quality, 95% interval coverage / CRPS in veh/km, before → after variance recalibration (target coverage 0.95):

| Model | 10% | 20% | 40% |
|---|---|---|---|
| GP | 0.90 → 0.95 / 23.6 → 24.0 | 0.94 → 0.97 / 18.1 → 18.6 | 0.93 → 0.95 / 13.8 → 14.0 |
| DKL | 0.34 → 0.96 / 35.0 → 32.2 | 0.63 → 0.98 / 20.1 → 19.8 | 0.77 → 0.95 / 14.7 → 14.9 |
| PI-DKL | 0.86 → 0.92 / 20.3 → 25.3 | 0.82 → 0.98 / 15.9 → 17.4 | 0.89 → 0.95 / 14.2 → 14.4 |

What these numbers say:

- The LWR residual loss helps substantially on real data (PI-DKL vs DKL, PIDL-NN vs NN), but only at a small weight
  (about 0.1); weights of 10 or more hurt.
- The deep kernel alone does not beat a plain GP here, and is badly over-confident without recalibration.
- PI-DKL is about as accurate as the physics-informed MLP but additionally provides uncertainty estimates. At 40% observed,
  GP, PI-DKL and PIDL-NN are within noise of each other.
- Physics-only reference: the CTM solver with fully observed boundary cells reaches 19.0% (density), 19.4% (speed) and
  10.6% (flow) relative L2 error. This is a different, easier problem and is not directly comparable to the table above.

Full numbers: `results/ngsim_us101_performance_table.csv`.

## Repository layout

```
.
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── data/
│   └── README.md                      # how to obtain NGSIM (data itself is NOT committed)
├── notebooks/
│   ├── ngsim_physics_model_lwr_ctm.ipynb      # step 1: aggregation, fundamental diagram, CTM solver
│   └── ngsim_pidkl_reconstruction.ipynb       # step 2: PI-DKL reconstruction experiment
└── results/
    ├── ngsim_us101_performance_table.csv
    ├── ngsim_physics_model_US101_run.ipynb    # executed on the real file (with outputs)
    └── ngsim_pidkl_reconstruction_US101_run.ipynb
```

## Setup

Tested with Python 3.12 on CPU only.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Get the data (see `data/README.md`) and place the raw NGSIM US-101 file, for example
`trajectories-0750am-0805am.txt`, in `data/`.

## How to run

Run the notebooks **in this order, from the `notebooks/` folder** (they exchange files through a local `outputs/` folder):

1. Open `ngsim_physics_model_lwr_ctm.ipynb`. In the config cell set
   `DATA_PATH = "../data/trajectories-0750am-0805am.txt"` and run all cells (about 1-2 minutes). It runs its built-in
   tests, trims the start-up and drain-down edges of the recording, calibrates a fundamental diagram, runs the CTM solver and
   writes `outputs/ngsim_physics_fields.npz` and `outputs/fundamental_diagram.json`.
2. Open `ngsim_pidkl_reconstruction.ipynb` and run all cells (about 10 minutes on one CPU thread). It runs its tests, then the
   experiment over 10/20/40% observed cells and 3 random masks, and writes `outputs/reconstruction_results.csv`.

If `DATA_PATH` is missing, the physics notebook falls back to synthetic IDM traffic in NGSIM format. This is only a check that
the pipeline runs, not a result.

Useful switches in the config cells: `FD_KIND` (`"trapezoid"` or `"greenshields"`), `OBS_FRACTIONS`, `N_SEEDS`,
`RECALIBRATE`, `RECAL_METHOD` (`"quantile"` or `"rms"`), `LAMBDAS` (physics-weight candidates), `TRIM_EDGES`.

## Method in brief

- **Aggregation.** Trajectories are converted to SI units and binned into density, flow and speed with Edie's generalized
  definitions (cell = 40 m x 30 s, all mainline lanes summed).
- **Physics.** LWR conservation law, rho_t + d/dx q(rho) = 0, with a trapezoidal (or Greenshields) fundamental diagram fitted
  by robust least squares. A Godunov/CTM solver is used for the physics-only baseline.
- **PI-DKL.** Exact GP with kernel on features phi(x) = x/ell + net(x), trained on the marginal likelihood plus
  `lambda * mean((LWR residual / scale)^2)`, where the residual of the posterior mean is computed by automatic differentiation at
  all grid-cell centers.
- **Leak-free protocol.** Hidden cells are used only for the final scores. Standardization, the fundamental diagram, the residual
  scale, the physics weight (chosen on held-out observed cells) and the variance recalibration all use observed cells only.
- **Variance recalibration.** A scale factor for the predictive standard deviation is estimated by K-fold cross-validation over
  the observed cells and applied post hoc (`+cal` rows). It repairs the intervals but not the cause of the over-confidence.

## Tests

Each notebook runs its own tests at start-up (analytical checks of the solver, shock speed against Rankine-Hugoniot, mass
conservation, Edie aggregation, autograd LWR residual on exact solutions, closed-form GP formulas, metric formulas, data-split
and file-format checks). Execution stops if any test fails.

## Data note: edge trimming

The raw NGSIM file only tracks vehicles from the start of recording, so the section is almost empty at t = 0 and drains after
the end. Left in, those intervals look like falsely low density. For real files the physics notebook keeps the window where the
number of vehicles present is at least 90% of the median (`TRIM_EDGES`, `TRIM_FRAC`) and prints the kept window.

## Limitations

- One 14-minute segment (448 cells) and 3 masks per setting; no confidence intervals beyond the std over masks.
- Plain LWR without ramp source terms, although US-101 has ramps (the data's own conservation residual is large).
- "Truth" is the Edie-aggregated field, which contains sampling noise.
- Random cell masks only; no structured sensor masks, no forecasting experiment with the deep kernel yet.
- The physics term penalizes the posterior mean only; the GP variance itself is not physics-informed.
- Novelty has not been verified against the physics-embedded GP literature (see below).

## Roadmap

- Ramp source term estimated from the time-mean conservation residual.
- More masks and the other two US-101 periods (08:05-08:20, 08:20-08:35) as an independent check.
- Root-cause fixes for deep-kernel over-confidence (noise floor, weight decay, early stopping).
- Physics-embedded GP baseline; forecasting setting; structured masks.

## Related work

Please verify these citations before publishing.

- A. J. Huang and S. Agarwal, "Physics-Informed Deep Learning for Traffic State Estimation: Illustrations With LWR and CTM
  Models," IEEE Open Journal of Intelligent Transportation Systems, vol. 3, pp. 503-518, 2022.
- Y. Li, R. Yu, C. Shahabi, and Y. Liu, "Diffusion Convolutional Recurrent Neural Network: Data-Driven Traffic Forecasting,"
  ICLR 2018.
- "Physics-Embedded Gaussian Process for Traffic State Estimation," arXiv:2512.04004.
- "Physics Informed Deep Kernel Learning," arXiv:2006.04976 (general method, not traffic-specific).
- NGSIM: U.S. Federal Highway Administration, Next Generation Simulation program (US-101 dataset).
