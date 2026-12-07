# Reproducibility guide

Article: "Physics-informed identification of electro-thermal parameters in
phase change material jacketed lithium-ion cells, benchmarked against the
Cramér–Rao limit", Applied Thermal Engineering, article reference ATE 134375.

The archive holds the code, the synthetic datasets and the stored outputs
behind every table and data figure of the article. Table and figure numbers
below are those of the published article.

## 1. Layout

    code/      35 files: generator, trainers, classical estimators, Fisher analysis, figure scripts
    data/      the five main campaigns, the replicate campaigns and the bias-sweep campaigns
    runs/      stored outputs of the training runs and of the per-point baselines
    results/   tables written by the analysis scripts
    figdata/   frozen numbers behind Figure 5
    SHA256SUMS.txt, requirements.txt

Every script finds these folders through `code/paths.py`, so a script can be
started from any working directory. Figures are written to `figs/`, which is
created on demand.

## 2. Requirements

| Purpose | Packages |
|---|---|
| Classical estimators, Fisher analysis, statistics | Python 3, NumPy, pandas, SciPy |
| `gp_interp.py` | scikit-learn in addition |
| Figure scripts | Matplotlib in addition |
| Training, `verify_equivalence.py`, `midre_from_weights.py`, `gradient_diagnostic.py` | PyTorch and DeepXDE in addition (`DDE_BACKEND=pytorch`) |

The repeat runs of the article used Python 3.13, NumPy 2.5, SciPy 1.18,
PyTorch 2.15 and DeepXDE 1.15 (Table 4). Before release the archive was run
again from empty result folders on a second platform (Windows 11, Python 3.14,
NumPy 2.5.3, pandas 3.0.6, SciPy 1.18.1, scikit-learn 1.9.1, Matplotlib 3.11.2,
PyTorch 2.14.1 on CPU, DeepXDE 1.15.1). Section 7 gives the agreement found.
No GPU is needed. `requirements.txt` lists the packages.

## 3. Three levels of use

### 3.1 Check the reported numbers from the stored outputs (seconds)

    cd code
    python audit_numbers.py     # means, 95 % intervals and ratios of Tables 14 and 18
    python collect.py           # replicate runs, classical study, Monte Carlo and basis study in one report
    python fill_results.py      # rows of Tables 10, 21 and 22, route summaries of Table 11

Every interval uses the t quantile on one less than the sample size.

### 3.2 Regenerate every analysis result without training (about one hour and a half)

The scripts overwrite the files in `results/` and `figdata/` and the `nls.json`
files of the per-point baselines. They can be run one after another in this
order. Wall times are for one thread on a desktop CPU.

    cd code
    python fisher.py                 # 30 s
    python table_corr.py
    python identifiability.py
    python figdata_ident3d.py
    python spline_readout.py         # 1.5 min
    python fused_floor.py
    python efficiency.py             # 2 min
    python basis_sensitivity.py      # 1.5 min
    python factorial.py 15           # 3 min
    python mismatch_joint.py
    python classical_study.py        # 20 min
    python monte_carlo.py            # 28 min
    python bias_sweep.py             # 10 min
    for t in camp camp_ocv camp_rc2 camp_t2n camp_bias; do
      python battwin_ext.py --nls --csv ../data/$t.csv --outdir ../runs/nls_$t   # 1 to 3 min each
    done
    python gp_interp.py
    python paired_and_factors.py
    python matched_compare.py
    python make_figs.py
    python make_figs_rev.py
    python make_fig_ident3d.py

Three checks need PyTorch and DeepXDE. The last two use the stored network
weights.

    python verify_equivalence.py     # fast trainer against the DeepXDE reference, 20 Adam steps
    python midre_from_weights.py     # read-out of h at Re = 150 and 300, compared with the stored files
    python gradient_diagnostic.py    # Table 12

### 3.3 Retrain (hours)

One training run is 20,000 Adam and 5,000 L-BFGS iterations and took about
107 minutes on two CPU cores.

    cd code
    bash run_all.sh            # the twelve named runs and the five per-point baselines
    python make_campaigns.py   # the fifty replicate campaigns (already present in data/campaigns)
    bash run_replicates.sh     # the seventeen replicate and control runs

Both shell scripts skip a run whose `summary.json` exists. To retrain a run,
move its folder away first. `battwin_fast.py` is the trainer used for the
reported runs. `battwin_ext.py --train` is the DeepXDE reference path, and
`battwin_fast_rev.py` adds the data-only control (`--data-only`). The
generator and both training paths are seeded. A retrained run is
bit-reproducible within one software and hardware environment. On another CPU
generation it can move within the seed spread of Table 21, as `runs/s42full`
shows.

## 4. Datasets (`data/`)

| File | Content |
|---|---|
| `camp.csv` | main campaign, 36 operating conditions with 120 samples each, 4320 rows, generator seed 42 |
| `camp_ocv.csv`, `camp_rc2.csv`, `camp_t2n.csv` | the same campaign generated with a nonlinear open-circuit voltage, a second RC branch and a two-node thermal model |
| `camp_bias.csv` | main campaign with a +0.5 K temperature-sensor bias |
| `campaign_spec.json` | density, sampling seed and noise seed of the fifty replicate campaigns |
| `campaigns/camp_n{8,15,30,60,120}_D{1..10}.csv` | the replicate campaigns, five densities with ten independent draws each |
| `bias_sweep/camp_b{0.0,0.1,0.2,0.3,0.5,1.0}.csv` | main campaign with a constant temperature bias of the given size in K |

Columns: `time` (s), `C_rate`, `Reynolds`, `thickness` (jacket thickness, mm),
`Tavg` and `V_term` (noisy temperature in °C and terminal voltage in V),
`Tavg_clean` and `V_term_clean` (the same without noise), `V1_true`
(polarisation voltage, V), `SOC`, the ground-truth parameters `R0_true` (Ω),
`R1_true` (Ω), `C1_true` (F) and `h_true` (W m⁻² K⁻¹), `C_th` (J K⁻¹) and
`A_out` (m²). The noise is Gaussian with 0.30 K and 5 mV standard deviation.

The five main campaigns are the files the reported runs were trained on. The
replicate and bias-sweep campaigns are written by `make_campaigns.py` and
`bias_sweep.py` from the stored seeds. The generator is deterministic.
Regenerated on the second platform, the five main campaigns agree with the
stored files to 5e-13 relative, and `camp_b0.0.csv` and `camp_b0.5.csv` agree
with `camp.csv` and `camp_bias.csv` to the same level.

## 5. Runs (`runs/`)

Twelve named training runs, all on the full-density campaigns:

| Run | Configuration |
|---|---|
| `s42` | baseline, seed 42. This is the run of record |
| `s1`, `s2`, `s3`, `s7` | baseline with training seeds 1, 2, 3 and 7 |
| `s42full` | rerun of the seed-42 baseline on other hardware (Section 4.10) |
| `ocv_nl`, `rc2`, `t2n`, `bias05` | seed 42 on `camp_ocv.csv`, `camp_rc2.csv`, `camp_t2n.csv` and `camp_bias.csv` |
| `w100` | physics residuals weighted a hundredfold |
| `invhard` | split architecture with the invariances built in |

Each folder holds

- `summary.json`: configuration, wall time, root-mean-square errors of temperature and voltage on the held-out samples, and the mean and worst absolute percentage error of each parameter for the direct heads (`_direct`) and the two-stage read-out (`_readout`);
- `identification.csv`: true, direct and read-out value of each parameter at the 36 design points, with signed errors in percent;
- `loss_history.csv`: the unweighted loss components every 1000 iterations. `c0` is the energy balance, `c1` the Thévenin equation, `c2` to `c5` the four invariance residuals starting with R0, `c6` the temperature data and `c7` the voltage data;
- `dense_fields.json`: reconstructed temperature and polarisation voltage on a dense time grid at Re = 200 and a 6 mm jacket, for the four discharge rates;
- `parity.csv`: measured and predicted temperature and voltage on the held-out 20 percent;
- `midre_readout.csv`: read-out of h at Re = 150 and 300;
- `weights.pt`: the network weights (PyTorch state dictionary).

`nls_camp`, `nls_camp_ocv`, `nls_camp_rc2`, `nls_camp_t2n` and `nls_camp_bias`
hold `nls.json`, the per-point nonlinear least-squares fit of each main
campaign.

`replicates/` holds the seventeen replicate and control runs, each with
`summary.json`, `identification.csv` and `loss_history.csv`:

| Runs | Content |
|---|---|
| `pinn_n30_D{j}N{j}`, `pinn_n15_D{j}N{j}`, j = 1 to 5 | five replicates at 30 and at 15 samples per condition. Sampling times, noise and network initialisation are redrawn together |
| `pinn_n15_D1N2` | campaign draw 1 with the network seed of replicate 2, which separates initialisation variance from data variance |
| `data_n15_D{j}N{j}`, j = 1 to 5, and `data_n30_D1N1` | data-only controls with every physics residual off |

Replicate j uses campaign draw j and network seed 10 + j. The `csv` field of a
replicate `summary.json` keeps the path of the original run. The file
`work/camp/camp_n15_D1.csv` named there is `data/campaigns/camp_n15_D1.csv`
in this archive, and likewise for the other draws.

## 6. Where each table and figure comes from

| Item | Script | Stored file |
|---|---|---|
| Tables 1, 4, 5 | constants in `battwin_ext.py` (`CFG`, loss weights) | |
| Table 3 | `battwin_ext.py --generate` | `data/camp.csv` |
| Tables 6, 7 | `fisher.py` | `results/fisher_crlb.csv` |
| Table 8 | `table_corr.py` | `results/corr_by_rate.csv` |
| Table 9 | `fused_floor.py` | `results/fused_floor.json`, `fused_floor.csv` |
| Tables 10, 21 | `fill_results.py` | `runs/{s42,s1,s2,s3,s7}` |
| Table 11, routes 1 and 3 | `fill_results.py` | `runs/s42/summary.json` |
| Table 11, route 2 | `fill_results.py` | `runs/w100/summary.json` |
| Table 11, route 4 | `spline_readout.py` | `results/spline_readout_gcv.json` |
| Table 11, route 5 | `battwin_ext.py --nls` | `runs/nls_camp/nls.json` |
| Table 12 | `gradient_diagnostic.py` | `results/gradient_diagnostic.json` |
| Tables 13, 15 | `classical_study.py`, printed by `collect.py` | `results/classical_study.csv` |
| Tables 14, 18 | `audit_numbers.py`, `collect.py` | `runs/replicates`, `results/classical_study.csv`, `results/fused_floor.json` |
| Table 16 | `basis_sensitivity.py` | `results/basis_sensitivity.csv`, `basis_sensitivity_raw.csv` |
| Table 17 | `monte_carlo.py` | `results/monte_carlo.json` and the eight `monte_carlo_*.csv` files |
| Table 19 | `factorial.py 15` | `results/factorial_n15.json`, `factorial_raw_n15.csv` |
| Table 20 | `efficiency.py` | `results/efficiency.json`, `efficiency.csv` |
| Table 22 | `fill_results.py` | `runs/{s42,ocv_nl,rc2,t2n,bias05}` and `runs/nls_camp*` |
| Table 23 | `mismatch_joint.py` | `results/mismatch_joint.json` |
| Table 24 | `bias_sweep.py` | `results/bias_sweep/summary.json` |
| Paired sign tests and one-factor spreads, Sections 4.7 and 4.8 | `paired_and_factors.py`, `matched_compare.py` | `results/paired.json`, `factors.json`, `matched_compare.json` |
| Structural rank, conditioning, flatness and profile of the objective, Sections 4.3 and 4.5 | `identifiability.py` | `results/identifiability.json`, `structural_rank.csv`, `crlb_campaign.csv`, `flatness.csv`, `profile_likelihood.csv` |
| Interpolation at unseen Reynolds numbers, Section 4.10 | `gp_interp.py`, `midre_from_weights.py`, printed by `fill_results.py` | `results/gp_interp.csv`, `runs/*/midre_readout.csv` |
| Round-off agreement of the two trainers, Section 3 | `verify_equivalence.py` | printed |
| Figures 2, 3, 4, 7, 8, 9, 10 | `make_figs.py` | `data/camp.csv`, `runs/s42` |
| Figure 5 | `figdata_ident3d.py`, then `make_fig_ident3d.py` | `figdata/*.csv` |
| Figures 6, 11 | `make_figs_rev.py` | `results/`, `runs/replicates` |

Figure 1 is a hand-drawn schematic and is not generated. `make_figs.py`
names its outputs `fig2_dataset.png` to `fig8_hmap.png`. The header of the
script gives the figure number of each file. `make_fig_ident3d.py` writes the
two panels of Figure 5 as `f11a_crlbh` and `f11b_cond`, and a third panel,
`f11x_hlaw_check`, which checks the surface of the heat-transfer law against
the grid points and is not part of the article. `make_figures.m` draws the
same two panels in MATLAB from the same `figdata` files. `fig3d.py`,
`revlib.py` and `paths.py` are helper modules. The Cramér–Rao bounds are
relative standard deviations. The floors quoted as mean absolute error are
the bounds multiplied by 0.798.

## 7. Notes on provenance and reproducibility

**Run of record.** `runs/s42` is the run behind Table 11, the baseline row of
Table 22 and Figures 3, 4 and 7 to 10, and it is one of the five seeds of
Tables 10 and 21. Its
`weights.pt`, `parity.csv` and `midre_readout.csv` were stored by a second
execution of the same configuration, whose `identification.csv`,
`dense_fields.json` and `loss_history.csv` are byte-identical to those of the
run of record. Scoring these weights reproduces `runs/s42/summary.json` to
round-off.

**Rerun on other hardware.** `runs/s42full` repeats the seed-42 baseline on a
different machine. Its accuracy differs from the run of record within the
seed spread, as Section 4.10 states. The stored `gradient_diagnostic.json`
behind Table 12 was computed from the weights of `runs/s42full`.
`python gradient_diagnostic.py s42` evaluates the run of record instead and
writes `results/gradient_diagnostic_s42.json`.

**Smoothing spline.** `spline_readout.py` writes two variants. The article
reports `spline_readout_gcv.json`, with the smoothing chosen by generalised
cross-validation. `spline_readout_sigma.json` sets the smoothing from the
known noise level and is not used in the article.

**Agreement on a second platform.** The saved weights of all twelve named
runs reproduce their `summary.json` to 7e-12 relative and their
`identification.csv` to 5e-8 percentage points. The deterministic analyses
(`fisher.py`, `identifiability.py`, `fused_floor.py`,
`figdata_ident3d.py`, `gradient_diagnostic.py`, `spline_readout.py`,
`gp_interp.py`, `mismatch_joint.py`) reproduce the stored files to between
round-off and 2e-6 relative. The studies built on bounded nonlinear
least-squares fits reproduce every reported mean, interval and ratio to
between 2e-5 and 2e-3 relative: the table means of `classical_study.csv` to
3e-5, `monte_carlo.json` to 1.2e-4, `efficiency.json` to 3e-4, the
bias-sweep and baseline aggregates to 7e-5, and the variance shares of
`factorial_n15.json` to about 2e-3. Single fits in the raw per-realisation files
(`monte_carlo_*_n15.csv`, `efficiency.csv`) can differ by more, because an
ill-conditioned fit at 8 or 15 samples can stop at a different point under
another SciPy or BLAS build. The summary statistics are not affected at the
level given above.

**Not repeated for this release.** The training runs were not retrained. The
stored weights were re-scored instead, as described above.

**Printed values.** `NOTES_ON_PRINTED_VALUES.md`, next to this file, lists the table
entries of the article that differ from the stored outputs in the last printed
digit, and the quoted values that have no stored script.
