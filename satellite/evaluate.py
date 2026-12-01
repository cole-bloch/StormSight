"""Score the satellite-only analysis on the 2018-2025 storms.

Truth: NOAA's post-season record. Compared, all on storms the network never saw:
    network            train.py, following each storm on its own (tracking); starting frames are left out of position scores
    simple model       baseline.py: boosted trees on hand-made picture summaries, given the true centre
    Dvorak (analyst)   NOAA analysts reading the satellite pictures at the time (TAFB, SAB)
    ADT (automatic)    the operational automatic satellite method (CIMSS)
The last two are scored at their own times, with the truth and the network's analysis interpolated to that time, on
the fixes they made ("same cases"). "Aircraft" rows keep only times within 3 h of a reconnaissance fix, where the
truth is measured rather than itself inferred from satellite.

Storms count once each; differences come with a 95% interval from resampling storms.

    .venv/bin/python satellite/evaluate.py   -> data/satellite/scores.csv, scores_benchmarks.csv
"""
import numpy as np
import pandas as pd

from common import DATA, QUADS, RADII, WINDS, samples

KM = 111.19
BINS = {"depression (<34 kt)": (0, 34), "tropical storm (34-63)": (34, 64), "hurricane cat 1-2 (64-95)": (64, 96), "major hurricane (96+)": (96, 999)}


def km(lat1, lon1, lat2, lon2):
    return np.hypot((lat1 - lat2) * KM, (lon1 - lon2) * KM * np.cos(np.radians((lat1 + lat2) / 2)))


def per_storm(x, sid):
    return x.groupby(sid).mean()


def ci(x, rng):
    x = x.dropna().to_numpy()
    bs = rng.choice(x, (5000, len(x))).mean(1)
    return f"{x.mean():+.2f} [{np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}], better in {np.mean(x < 0):.0%} of {len(x)} storms"


def at_times(g, t, cols):
    """Linear interpolation of columns of one storm's 6-hourly table to times t (NaN outside a 6-h bracket)."""
    x = g.time.astype("int64").to_numpy() / 3.6e12
    q = t.astype("int64").to_numpy() / 3.6e12
    k = np.clip(np.searchsorted(x, q), 1, len(x) - 1) if len(x) > 1 else np.zeros(len(q), int)
    ok = (len(x) > 1) & (q >= x[k - 1]) & (q <= x[k]) & (x[k] - x[k - 1] <= 6.01)
    return {c: np.where(ok, np.interp(q, x, g[c].to_numpy(float)), np.nan) for c in cols}


def main():
    rng = np.random.default_rng(0)
    s = samples()
    p = pd.read_parquet(DATA / "test_predictions.parquet").merge(s, on=["storm_id", "time"], suffixes=("", "_true"))
    b = pd.read_parquet(DATA / "baseline_predictions.parquet").merge(s, on=["storm_id", "time"], suffixes=("", "_true"))
    p = p.merge(b[["storm_id", "time", "vmax_kt", "mslp_mb", *RADII]].rename(columns=lambda c: c if c in ("storm_id", "time") else "b_" + c), on=["storm_id", "time"])
    sid = p.storm_id
    p["pos_km"] = km(p.lat, p.lon, p.lat_true, p.lon_true).where(~p.seeded)
    rows = []

    def add(name, net, base=None, mask=None):
        m = slice(None) if mask is None else mask
        r = {"measure": name, "cases": int(net[m].notna().sum()), "network": per_storm(net[m], sid[m]).mean()}
        if base is not None:
            r["simple model"] = per_storm(base[m], sid[m]).mean()
            r["network minus simple"] = ci(per_storm(net[m] - base[m], sid[m]), rng)
        rows.append(r)

    add("position error (km)", p.pos_km)
    add("peak wind error (kt)", (p.vmax_kt - p.vmax_kt_true).abs(), (p.b_vmax_kt - p.vmax_kt_true).abs())
    for name, (lo, hi) in BINS.items():
        m = (p.vmax_kt_true >= lo) & (p.vmax_kt_true < hi)
        add(f"  peak wind error, {name}", (p.vmax_kt - p.vmax_kt_true).abs(), (p.b_vmax_kt - p.vmax_kt_true).abs(), m)
    add("central pressure error (mb)", (p.mslp_mb - p.mslp_mb_true).abs(), (p.b_mslp_mb - p.mslp_mb_true).abs())
    for kt in WINDS:
        cols = [f"r{kt}_{q}" for q in QUADS]
        e_n = (p[cols].to_numpy() - p[[c + "_true" for c in cols]].to_numpy())
        e_b = (p[["b_" + c for c in cols]].to_numpy() - p[[c + "_true" for c in cols]].to_numpy())
        add(f"{kt}-kt radius error (nm)", pd.Series(np.abs(e_n).mean(1), p.index), pd.Series(np.abs(e_b).mean(1), p.index))
    tab = pd.DataFrame(rows)
    tab.to_csv(DATA / "scores.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_colwidth", 80):
        print(f"{len(p)} analyses of {sid.nunique()} test storms; storm lost by the tracker in {p.lost.mean():.1%} of analyses; "
              f"peak wind bias {(p.vmax_kt - p.vmax_kt_true).mean():+.1f} kt, RMSE {np.sqrt(((p.vmax_kt - p.vmax_kt_true) ** 2).mean()):.1f} kt")
        print(tab.round(2).to_string(index=False))

    fx = pd.read_parquet(DATA / "fixes.parquet")
    fx = fx[fx.storm_id.isin(sid.unique())]
    air = {k: np.sort(g.time.astype("int64").to_numpy()) for k, g in fx[fx.kind == "AIRC"].groupby("storm_id")}
    out = []
    for k, g in fx[fx.kind != "AIRC"].groupby("storm_id"):
        gs, gp = s[s.storm_id == k].sort_values("time"), p[p.storm_id == k].sort_values("time")
        tr = at_times(gs, g.time, ["lat", "lon", "vmax_kt"])
        pr = at_times(gp, g.time, ["lat", "lon", "vmax_kt"])
        a = air.get(k, np.array([], "int64"))
        tt = g.time.astype("int64").to_numpy()
        near = np.array([len(a) > 0 and np.abs(a - v).min() <= 3 * 3.6e12 for v in tt])
        out.append(pd.DataFrame({"storm_id": k, "who": np.where(g.kind == "DVTO", "ADT (automatic)", "Dvorak (analyst), " + g.site), "aircraft": near,
                                 "wind_them": np.abs(g.vmax_kt.to_numpy(float) - tr["vmax_kt"]), "wind_net": np.abs(pr["vmax_kt"] - tr["vmax_kt"]),
                                 "pos_them": km(g.lat.to_numpy(float), g.lon.to_numpy(float), tr["lat"], tr["lon"]),
                                 "pos_net": km(pr["lat"], pr["lon"], tr["lat"], tr["lon"])}))
    f = pd.concat(out)
    f = f[f.who.isin(["ADT (automatic)", "Dvorak (analyst), TAFB", "Dvorak (analyst), SAB"])]
    rows = []
    for (who, sub), g in [((w, "all"), g) for w, g in f.groupby("who")] + [((w, "aircraft"), g[g.aircraft]) for w, g in f.groupby("who")]:
        for what in ("wind", "pos"):
            h = g.dropna(subset=[f"{what}_them", f"{what}_net"])
            if h.storm_id.nunique() < 5:
                continue
            rows.append({"benchmark": who, "cases": sub, "measure": "peak wind (kt)" if what == "wind" else "position (km)", "fixes": len(h),
                         "storms": h.storm_id.nunique(), "benchmark error": per_storm(h[f"{what}_them"], h.storm_id).mean(),
                         "network error": per_storm(h[f"{what}_net"], h.storm_id).mean(),
                         "network minus benchmark": ci(per_storm(h[f"{what}_net"] - h[f"{what}_them"], h.storm_id), rng)})
    bt = pd.DataFrame(rows)
    bt.to_csv(DATA / "scores_benchmarks.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_colwidth", 80):
        print("\nAgainst the satellite benchmarks, same cases:")
        print(bt.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
