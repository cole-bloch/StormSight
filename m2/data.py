"""Data for the Milestone 2 prototype (Mark): scenario-based probabilistic outage forecasting.

The fragility network is trained on BEST-TRACK hazard (what each county actually experienced) for the
training storms. At test time the same hazard features are recomputed from simulated forecast tracks
(m2/simulate.py), so the network only ever sees forecast-time information for test storms.

Hazard features have the same definition in both places:
  wind_peak_kt, wind_peak_max_kt, hrs_ge34kt, hrs_ge50kt, hrs_ge64kt  (Holland model, county sample points)
  dist_km                                                              (centroid to the >=34 kt track)
  rain_mm                                                              (observed IMERG max | WPC QPF x error)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INP = ROOT / "data/processed/inputs"
OUT = ROOT / "m2/out"
OUT.mkdir(parents=True, exist_ok=True)

HAZARD = ["wind_peak_kt", "wind_peak_max_kt", "hrs_ge34kt", "hrs_ge50kt", "hrs_ge64kt", "dist_km", "rain_mm"]
STATIC = ["tree_canopy_pct", "canopy_height_m", "nlcd_forest_pct", "nlcd_developed_pct", "nlcd_wetland_pct",
          "pct_mobile_homes", "median_year_built", "pop_density_per_km2", "median_hh_income", "svi_overall",
          "pct_age65plus", "saidi_noMED", "saifi_noMED", "util_share_iou", "util_share_coop", "util_share_public",
          "pct_below_3m", "elev_mean_m", "tx_line_km_per_km2", "road_km_per_km2", "coastal"]
LOG_COLS = {"hrs_ge34kt", "hrs_ge50kt", "hrs_ge64kt", "dist_km", "rain_mm", "pop_density_per_km2",
            "median_hh_income", "saidi_noMED", "saifi_noMED", "tx_line_km_per_km2", "road_km_per_km2"}
EPS = 1e-3            # hurdle threshold: y <= EPS counts as "no outage"
SEVERE = 0.20
TIMING_MIN_Y = 0.05   # peak timing is learned / scored only where the outage is meaningful
LEADS = [72, 48, 24, 12]


def pairs():
    p = pd.read_parquet(INP / "inputs_pairs.parquet")
    p = p.rename(columns={c + "_bt": c for c in ["wind_peak_kt", "wind_peak_max_kt", "hrs_ge34kt", "hrs_ge50kt",
                                                 "hrs_ge64kt", "dist_km"]})
    p["rain_mm"] = p.rain_obs_mm_max
    p["coastal"] = p.coastal.astype(float)
    p["y"] = p.peak_frac_clipped
    # hours from the county's own wind arrival (best track) to the outage peak
    p["delay_h"] = (p.peak_time - p.ref_time_bt) / pd.Timedelta(hours=1)
    return p


def split():
    f = json.load(open(ROOT / "data/processed/folds.json"))["temporal_holdout"]
    return set(f["train_storms"]), set(f["test_storms"])


class Scaler:
    """log1p on skewed columns, median imputation and z-scoring, fit on training rows only."""

    def fit(self, df, cols):
        self.cols = cols
        X = self._raw(df)
        self.med = X.median()
        X = X.fillna(self.med)
        self.mu, self.sd = X.mean(), X.std().replace(0, 1)
        return self

    def _raw(self, df):
        X = df[self.cols].astype(float).copy()
        for c in self.cols:
            if c in LOG_COLS:
                X[c] = np.log1p(X[c].clip(lower=0))
        return X

    def transform(self, df):
        X = self._raw(df).fillna(self.med)
        return ((X - self.mu) / self.sd).to_numpy(np.float32)
