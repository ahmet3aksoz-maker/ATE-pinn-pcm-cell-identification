"""Locations of the data, run and result folders of this archive.

Every script resolves its inputs and outputs through this module, so the
scripts can be started from any working directory.

    ROOT/code      scripts
    ROOT/data      main campaigns (camp*.csv), campaign_spec.json,
                   campaigns/ (replicates) and bias_sweep/
    ROOT/runs      training runs and per-point baselines; replicates/
    ROOT/results   tables written by the analysis scripts
    ROOT/figdata   frozen numbers behind the three-dimensional figure
    ROOT/figs      figures, created on demand
"""

from __future__ import annotations

import json
import os

CODE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(CODE)
DATA = os.path.join(ROOT, "data")
RUNS = os.path.join(ROOT, "runs")
REPLICATES = os.path.join(RUNS, "replicates")
RESULTS = os.path.join(ROOT, "results")
FIGDATA = os.path.join(ROOT, "figdata")
FIGS = os.path.join(ROOT, "figs")
CAMPAIGNS = os.path.join(DATA, "campaigns")


def data(name):
    return os.path.join(DATA, name)


def run(*parts):
    return os.path.join(RUNS, *parts)


def result(*parts):
    return os.path.join(RESULTS, *parts)


def load_spec():
    """Replicate-campaign specification with absolute CSV paths.

    data/campaign_spec.json records the density and the two seeds of each of
    the fifty replicate campaigns. The CSV files themselves are written by
    make_campaigns.py into data/campaigns/.
    """
    with open(os.path.join(DATA, "campaign_spec.json")) as fh:
        spec = json.load(fh)
    for key, rec in spec.items():
        rec["csv"] = os.path.join(CAMPAIGNS, f"camp_{key}.csv")
        if not os.path.exists(rec["csv"]):
            raise FileNotFoundError(
                f"{rec['csv']} is missing; run make_campaigns.py first")
    return spec
