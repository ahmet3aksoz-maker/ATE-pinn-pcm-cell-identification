# Notes on printed values

The stored outputs in `results/` and `runs/` are the record of the study.
They were not edited to match the printed article. This file lists the table
entries of the article that differ from the stored outputs, and the quoted
values that have no stored script. None of them changes a conclusion of the
article. The list covers the numerical entries of the tables and the items
named below. It is not a line-by-line review of the text.

## 1. Last printed digit

These entries differ from the stored value by one unit in the last printed
digit.

| Place in the article | Printed | Stored value | File |
|---|---|---|---|
| Table 6, 7C, *h* | 3.51 | 3.5045 | `results/fisher_crlb.csv` |
| Table 7, 4 mm jacket, Re = 400 | 1.34 | 1.3348 | `results/fisher_crlb.csv` |
| Table 8, 3C, condition number | 1701 | 1701.53 | `results/corr_by_rate.csv` |
| Table 9, 120 samples, fused floor, *C*<sub>1</sub> | 1.13 | 1.1248 | `results/fused_floor.json` |
| Table 16, 15 samples, cubic basis, *R*<sub>0</sub> | 0.81 | 0.80497 | `results/basis_sensitivity_raw.csv` |
| Table 17, standard deviation, *R*<sub>0</sub> and *h* | 0.689 and 3.842 | 0.68847 and 3.84147 | `results/monte_carlo.json` |
| Table 24, 0.3 K bias, *C*<sub>1</sub> | 2.81 | 2.8047 | `results/bias_sweep/summary.json` |
| Section 4.3, largest bound of *h* on the grid | 6.03 % | 6.021 % | `results/fisher_crlb.csv` |

## 2. Table 17, Cramér–Rao row

The article prints 0.691, 1.257, 3.244 and 3.828 for *R*<sub>0</sub>,
*R*<sub>1</sub>, *C*<sub>1</sub> and *h*. The field `crlb_mean` of
`results/monte_carlo.json` holds 0.693, 1.261, 3.234 and 3.830. The ratio of
the scatter to the bound is 1.00 for every parameter with either row
(`std_over_crlb`: 0.997, 0.995, 1.001 and 1.003).

## 3. Table 12, weights of the gradient diagnostic

The stored `results/gradient_diagnostic.json`, and with it Table 12, was
computed from the weights of `runs/s42full`, the rerun of the seed-42
baseline on other hardware. `python gradient_diagnostic.py s42` evaluates the
run of record instead.

| Weights | *R*<sub>0</sub> | *R*<sub>1</sub> | *C*<sub>1</sub> | *h* | Ratios to *R*<sub>0</sub> |
|---|---|---|---|---|---|
| `runs/s42full` (Table 12) | 32.4 | 0.431 | 0.0155 | 0.0143 | 1/75, 1/2099, 1/2268 |
| `runs/s42` (run of record) | 32.3 | 0.429 | 0.0156 | 0.0132 | 1/75, 1/2077, 1/2444 |

The imbalance quoted in the text as 21 (20.7 stored) is 27.5 with the
weights of the run of record. The factor above two thousand between *h* and
the ohmic resistance holds with both sets of weights.

## 4. Quoted values without a stored script

- **Section 4.3, 50-realisation Monte Carlo check** (0.58, 1.05, 2.67 and 3.08 %). The script and the seeds of this check were not kept. A repetition with fresh seeds gave 0.57, 1.04, 2.64 and 3.04 %, which is within the sampling scatter. `monte_carlo.py` holds the 200-realisation study of Table 17.
- **Section 4.5, second of the four checks quoted with Table 12** (29.1, 0.370, 0.0127 and 0.0160). The script variant behind these four numbers is not part of the archive. `gradient_diagnostic.py` reproduces Table 12 itself.
- **Wall time of the per-point fits** (52 s for the 36 fits, Table 11 and Section 4.5). The time belongs to the original two-core runs and is not recorded in `nls.json`. On the machine of the release check the same fits took 77 to 109 s on one thread.

## 5. Figure 5(a)

The axis label of panel (a) shows a backslash before the percent sign. It
comes from line 68 of `make_fig_ident3d.py`. The script was left unchanged so
that it reproduces the printed figure.
