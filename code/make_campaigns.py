"""Write the fifty replicate campaigns listed in data/campaign_spec.json.

Five densities (8, 15, 30, 60 and 120 samples per operating condition) times
ten draws. Each draw has its own sampling-time seed and measurement-noise
seed, recorded in the specification, and revlib.generate_campaign is
deterministic in those two seeds.

Usage: python make_campaigns.py
"""

from __future__ import annotations

import json
import os

import paths as P
import revlib as R


def main():
    with open(P.data("campaign_spec.json")) as fh:
        spec = json.load(fh)
    os.makedirs(P.CAMPAIGNS, exist_ok=True)
    for key, rec in spec.items():
        path = os.path.join(P.CAMPAIGNS, f"camp_{key}.csv")
        df = R.generate_campaign(n_per=rec["n_per"],
                                 sample_seed=rec["sample_seed"],
                                 noise_seed=rec["noise_seed"], path=path)
        print(f"{key:9s} {len(df):5d} rows -> {os.path.basename(path)}")


if __name__ == "__main__":
    main()
