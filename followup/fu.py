"""Shared loader for the follow-up analyses (XGBoost side; never import this in a PyTorch script).

final()  the exact table, simulated paths and input list behind the poster's headline model
         (homemade/run.py, version pictures_global_unet, 12 h before landfall), so every new run is paired with it.
run()    leave-one-storm-out predictions of the outage model (average of four XGBoost versions, 5 seeds each);
         identical settings to the headline, so the headline rows come straight from best_model/cache/.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "best_model"), str(ROOT / "homemade")]
import bench as lab  # noqa: E402
from finalists import FINAL  # noqa: E402

V = "pictures_global_unet"
FOUR = FINAL["mean of four"]
NHC = ["rc_vmax_now_kt", "rc_pmin_now_mb", "rc_lead_h", "rc_notice_h", "rc_p34", "rc_p50", "rc_p64"]
GEO = ["own_dist_km", "own_signed_km", "own_speed_kmh", "own_vmax_near", "own_track_vmax"]
NOW, CHANCE = ["o_vmax_now", "o_mslp_now"], ["o_p34", "o_p50", "o_p64", "o_spread_km"]
LAND = [f"land_u_{c}" for c in ("tree_frac", "tree_h", "tall_frac", "built_frac", "built_near_tree", "built_near_tall",
                                "trees_near_built", "water_frac", "crop_frac")]
T = f"hm2_{V}"
G = lab.G
# readable groups of the model's inputs (Z = the weather and county inputs kept from the base model)
GROUPS = {
    "County size": ["log_customers", "log_pop_density", "log_housing_density"],
    "Utilities": ["n_utilities", "frac_coop", "frac_public", "iou_present", "log_max_utility_customers", "saidi_nomed", "saifi_nomed"],
    "Social vulnerability": ["svi_overall", "pct_mobile_homes", "pct_poverty150", "pct_age65", "pct_no_vehicle"],
    "Power lines": ["tx_km_per_100km2", "tx_hv_km_per_100km2"],
    "Coast and elevation": ["coast_km", "elev_mean_m", "elev_min_m", "frac_below_10m"],
    "Outage history": ["h_days_01", "h_days_1", "h_days_5", "h_p99", "h_max", "h_mean", "h2_evt_mean", "h2_evt_max", "h2_evt_rel",
                       "h2_quiet_mean", "h2_corr", "h2_persist", "h2_mean_1y", "h2_recent90", "h2_mean_all", "h2_ndays"],
    "Soil moisture": ["fc_soil_moisture"],
    "Gust forecast (weather model)": ["ge_gust_max", "ge_gust_max9", "ge_h15", "ge_h20", "ge_h25", "ge_t_max"],
    "Storm path (5 track measures)": G,
    "Storm strength now": NOW,
    "Chance of strong wind": CHANCE,
    "County U-Net land measures": LAND,
}


def county_land():
    t = pd.read_parquet(ROOT / "data/processed/cnn/land_tiles.parquet")
    u = [c.replace("land_", "") for c in LAND]
    return t[t.u_valid > 0.5].groupby("fips")[u].mean().add_prefix("land_").reset_index()


def final():
    """-> d (one row per storm-county pair), tracks (storm -> [200, counties, 5]), Z (weather + county inputs, NHC removed)"""
    d, _, Z = lab.load("L12")
    own = pd.read_parquet(ROOT / f"homemade/data/own_{V}.parquet")
    assert (own.storm_id.values == d.storm_id.values).all() and (own.fips.values == d.fips.values).all()
    d = pd.concat([d.reset_index(drop=True), own.drop(columns=["storm_id", "fips"])], axis=1)
    assert d.own_dist_km.notna().all()
    z = np.load(ROOT / f"homemade/data/tracks_{V}.npz")
    tracks = {k: z[k] for k in z.files}
    d = d.merge(county_land(), on="fips", how="left", validate="many_to_one")
    assert d[LAND[0]].notna().all()
    d[lab.G_FC] = d[GEO].to_numpy()             # our single path stands where NHC's track geometry stood
    return d, tracks, Z


def run(d, Z, tracks, table, extra=(), drop=(), mode="own", seeds=range(5), specs=None, **over):
    """mode "own": NHC inputs removed, track measures from `tracks` (Monte Carlo) or the single path if tracks is {};
    "weather": no track measures at all; "noaa": the NOAA-fed model. Returns the predicted share per row of d."""
    ps = []
    for s in (specs or FOUR):
        s = dict(s)
        dr = list(drop)
        if mode != "noaa":
            dr += [c for c in NHC if c in Z]
        if dr:
            s["drop"] = dr
        if mode == "weather":
            s["no_track"] = True
        if extra:
            s["extra"] = list(extra)
        s.update(over)
        ps.append(lab.bag(lab.loso(d, Z, tracks, s, seeds, table)).pred.to_numpy())
    return np.mean(ps, axis=0)


def headline(d, Z, tracks):
    """The poster's three rows, from cache: weather only, StormSight (final), and StormSight without land measures."""
    n = d.storm_id.nunique()
    return {"weather": run(d, Z, {}, f"hm2_all{n}", mode="weather"),
            "final": run(d, Z, tracks, T + "_mc", NOW + CHANCE + LAND),
            "no_land": run(d, Z, tracks, T + "_mc", NOW + CHANCE)}


def score_row(sc, p, ref=None, **tag):
    r = dict(tag, mae_w=100 * np.average(np.abs(p - sc.y), weights=sc.w), **sc.full(p))
    if ref is not None:
        v = sc.versus(p, ref)
        r.update({k: v[k] for k in ("d_removed_w", "d_removed_w_lo", "d_removed_w_hi", "d_hit_w", "d_hit_w_lo", "d_hit_w_hi", "storms_better")})
    return r
