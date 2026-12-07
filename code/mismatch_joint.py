"""The joint classical estimator under model mismatch.

It can be objected that the joint estimator wins because the ground-truth
parameter maps of this campaign are low-order in the discharge rate, so the
quadratic basis contains them. Two answers are given.

The first is structural and is stated in the article. The campaign has four
discharge-rate levels, so a quadratic in rate carries three free coefficients
and can interpolate any four values closely whatever the underlying law. The
advantage therefore comes from pooling 36 conditions into 40 coefficients
rather than from guessing the functional form.

The second is empirical and is what this script measures. The paper already
carries a mismatch suite in which the generator breaks assumptions the
identification model makes, and the per-point baselines on those campaigns are
published. Running the joint estimator on the same records shows whether its
advantage survives when the identification model is wrong.

  camp_ocv   cubic open-circuit voltage against the linear surrogate
  camp_rc2   a second RC branch the one-branch model cannot represent
  camp_t2n   a two-node thermal generator read at the surface
  camp_bias  a 0.5 K temperature sensor bias

Writes results/mismatch_joint.json (Table 23).
"""

from __future__ import annotations

import json
import os
import sys

import pandas as pd

import paths as P  # noqa: E402

import revlib as R  # noqa: E402
from revlib import PARAM_NAMES  # noqa: E402

RES = P.RESULTS

CASES = [
    ("paper", "camp.csv", "runs/nls_camp/nls.json"),
    ("ocv_nl", "camp_ocv.csv", "runs/nls_camp_ocv/nls.json"),
    ("rc2", "camp_rc2.csv", "runs/nls_camp_rc2/nls.json"),
    ("thermal2n", "camp_t2n.csv", "runs/nls_camp_t2n/nls.json"),
    ("bias05", "camp_bias.csv", "runs/nls_camp_bias/nls.json"),
]


def main():
    out = {}
    print(f"{'case':11s} {'route':16s} " +
          " ".join(f"{k:>7s}" for k in PARAM_NAMES))
    for name, csv, nls_json in CASES:
        path = P.data(csv)
        if not os.path.exists(path):
            print(f"{name:11s} campaign missing, skipped")
            continue
        df = pd.read_csv(path)
        _, agg_j = R.joint_nls(df, order="quad")
        rec = dict(joint={k: agg_j[f"mape_{k}"] for k in PARAM_NAMES})

        ref = os.path.join(P.ROOT, nls_json)
        if os.path.exists(ref):
            pub = json.load(open(ref))["aggregate"]
            rec["nls_published"] = {k: pub[f"mape_{k}"] for k in PARAM_NAMES}
        else:
            _, agg_n = R.pointwise_nls(df)
            rec["nls_published"] = {k: agg_n[f"mape_{k}"] for k in PARAM_NAMES}
        rec["ratio_nls_over_joint"] = {
            k: rec["nls_published"][k] / rec["joint"][k] for k in PARAM_NAMES}
        out[name] = rec

        print(f"{name:11s} {'per-point NLS':16s} " +
              " ".join(f"{rec['nls_published'][k]:7.2f}" for k in PARAM_NAMES))
        print(f"{'':11s} {'joint classical':16s} " +
              " ".join(f"{rec['joint'][k]:7.2f}" for k in PARAM_NAMES))
        print(f"{'':11s} {'ratio':16s} " +
              " ".join(f"{rec['ratio_nls_over_joint'][k]:7.2f}"
                       for k in PARAM_NAMES), flush=True)

    with open(os.path.join(RES, "mismatch_joint.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print("\nwritten", os.path.join(RES, "mismatch_joint.json"))


if __name__ == "__main__":
    main()
