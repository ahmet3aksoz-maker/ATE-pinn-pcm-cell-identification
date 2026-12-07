"""Temperature-sensor bias sweep of the per-point least-squares baseline.

The campaign is regenerated with the same generator seed and a constant bias
of 0.0, 0.1, 0.2, 0.3, 0.5 and 1.0 K added to the measured temperature, and
the per-point nonlinear least-squares baseline is scored on each.

Writes data/bias_sweep/camp_b<bias>.csv, results/bias_sweep/nls_b<bias>.json
and results/bias_sweep/summary.json.
"""
import json
import os

import battwin_ext as B
import paths as P

CAMP = os.path.join(P.DATA, "bias_sweep")
OUT = P.result("bias_sweep")
os.makedirs(CAMP, exist_ok=True)
os.makedirs(OUT, exist_ok=True)

BIASES = (0.0, 0.1, 0.2, 0.3, 0.5, 1.0)

out = {}
for bias in BIASES:
    csv = os.path.join(CAMP, f"camp_b{bias}.csv")
    B.generate_dataset(n_samples=4320, seed=42, path=csv, variant="paper",
                       bias_t=bias)
    _, agg = B.nls_baseline(csv, os.path.join(OUT, f"nls_b{bias}.json"))
    out[str(bias)] = agg
    print(f"ROW bias={bias:.1f} K  NLS {agg['mape_R0']:.2f} "
          f"{agg['mape_R1']:.2f} {agg['mape_C1']:.2f} {agg['mape_h']:.2f}",
          flush=True)
json.dump(out, open(os.path.join(OUT, "summary.json"), "w"), indent=2)
