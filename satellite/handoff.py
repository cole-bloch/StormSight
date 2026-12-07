"""The two models as one pipeline: the U-Net finds each storm, the satellite network takes over and measures it.

No NOAA analysis is used to run it. For each storm the U-Net was tested on (2018+, never seen by either model):
    1. The U-Net's centre map of the whole basin lists every storm centre it sees (boundary/refine.py candidates).
    2. The first sighting of the storm starts the satellite network there.
    3. From then on the satellite network follows the storm alone, cutting each new picture where its own previous
       fixes say the storm should be.

NOAA's record is used only to keep score: to say which U-Net sighting is which named storm (the nearest sighting,
within MATCH_KM), and to measure errors. Reported alongside: how often the U-Net sees a centre where no storm is.

    .venv/bin/python satellite/handoff.py   -> data/satellite/handoff_predictions.parquet, handoff.csv
"""
import numpy as np
import pandas as pd
import torch
from scipy import ndimage as ndi

from common import DATA, ROOT, STEP
from train import DEV, StormNet, load, track

PRED = ROOT / "data/processed/boundary/pred_v4"
MATCH_KM = 300.0
STRONG = 128                                          # centre probability 0.5: a confident sighting
FLOOR = 32                                            # weakest centre the U-Net tracker counts (boundary/refine.py)
_glat, _glon = -70.0 + STEP * np.arange(2000), -180.0 + STEP * np.arange(5143)
LAT0 = _glat[np.searchsorted(_glat, 50.0) - 1]        # north-west corner of the U-Net's frame (boundary/common.py grid)
LON0 = _glon[np.searchsorted(_glon, -110.0)]


def km(a, b):
    p1, p2 = np.radians(a[0]), np.radians(b[0])
    h = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(b[1] - a[1]) / 2) ** 2
    return float(2 * 6371.0 * np.arcsin(np.sqrt(h)))


def candidates(c, win=5):
    """Peaks of the U-Net's centre map as (lat, lon, strength); same rule as boundary/refine.py."""
    c = ndi.gaussian_filter(c.astype(np.float32), 1.0)
    out = []
    for i, j in np.argwhere((c == ndi.maximum_filter(c, size=21)) & (c >= FLOOR)):
        i0, i1, j0, j1 = max(i - win, 0), i + win + 1, max(j - win, 0), j + win + 1
        w = c[i0:i1, j0:j1]
        ii, jj = np.mgrid[i0:i0 + w.shape[0], j0:j0 + w.shape[1]]
        out.append((float(LAT0 - STEP * (ii * w).sum() / w.sum()), float(LON0 + STEP * (jj * w).sum() / w.sum()), float(c[i, j])))
    return out


def main():
    ck = torch.load(DATA / "model.pt", map_location=DEV)
    s, x = load(ck.get("frames", 1))
    net = StormNet(cin=2 * ck.get("frames", 1)).to(DEV)
    net.load_state_dict(ck["state"])
    test = (s.time.dt.year >= ck["test_from"]).to_numpy()
    unet_storms = set(pd.read_csv(ROOT / "boundary/storms.csv").storm_id)
    seeds, rows, sight = {}, [], []
    cache = {}
    for sid, g in s[test & s.storm_id.isin(unet_storms).to_numpy()].groupby("storm_id"):
        g = g.sort_values("time")
        first_frame = None
        for r in g.itertuples():
            f = PRED / f"{r.time:%Y%m%d%H}.npz"
            if not f.exists():
                continue
            first_frame = first_frame or r.time
            if r.time not in cache:
                cache[r.time] = candidates(np.load(f)["centre"])
            near = [(km((r.lat, r.lon), c[:2]), c) for c in cache[r.time]]
            near = [v for v in near if v[0] <= MATCH_KM]
            if near:
                d, c = min(near, key=lambda v: v[0])
                seeds[sid] = (r.time, c[0], c[1])
                rows.append({"storm_id": sid, "name": r.name, "seed_time": r.time, "seed_error_km": d, "wind_at_seed_kt": r.vmax_kt,
                             "hours_until_seen": (r.time - first_frame).total_seconds() / 3600})
                break
        else:
            rows.append({"storm_id": sid, "name": g.name.iat[0], "seed_time": pd.NaT})
    # how many confident sightings are not any storm in the record (every storm alive, not only the 46)
    allstorms = s
    for t, cs in cache.items():
        alive = allstorms[allstorms.time == t]
        for c in cs:
            d = min([km((a.lat, a.lon), c[:2]) for a in alive.itertuples()], default=np.inf)
            sight.append({"time": t, "strength": c[2], "real": d <= MATCH_KM})
    sight = pd.DataFrame(sight)
    seed_tab = pd.DataFrame(rows)
    seen = seed_tab.dropna(subset=["seed_time"])
    print(f"{len(seed_tab)} storms; U-Net saw {len(seen)}; first sighting {seen.seed_error_km.mean():.0f} km off (median {seen.seed_error_km.median():.0f}), "
          f"{seen.hours_until_seen.mean():.1f} h after its first frame on average")
    strong = sight[sight.strength >= STRONG]
    print(f"U-Net sightings in the frames checked: {len(sight)}, of which {1 - sight.real.mean():.0%} are not a recorded Atlantic storm; "
          f"confident ones: {len(strong)}, {1 - strong.real.mean():.0%} not a recorded storm")

    ours = track(net, x, s, test, seeds)
    ours.to_parquet(DATA / "handoff_predictions.parquet", index=False)
    ref = pd.read_parquet(DATA / "test_predictions.parquet")           # same network, started from NOAA's first position
    truth = s[["storm_id", "time", "lat", "lon", "vmax_kt", "mslp_mb"]]
    d = ours.merge(ref, on=["storm_id", "time"], suffixes=("", "_ref")).merge(truth, on=["storm_id", "time"], suffixes=("", "_true"))
    dist = lambda a, b: np.hypot((d[a] - d.lat_true) * 111.19, (d[b] - d.lon_true) * 111.19 * np.cos(np.radians(d.lat_true)))
    d["pos"], d["pos_ref"] = dist("lat", "lon"), dist("lat_ref", "lon_ref")
    d["wind"], d["wind_ref"] = (d.vmax_kt - d.vmax_kt_true).abs(), (d.vmax_kt_ref - d.vmax_kt_true).abs()
    d["pres"], d["pres_ref"] = (d.mslp_mb - d.mslp_mb_true).abs(), (d.mslp_mb_ref - d.mslp_mb_true).abs()
    rng, out = np.random.default_rng(0), []
    for label, c in [("position error, km", "pos"), ("peak wind error, kt", "wind"), ("pressure error, mb", "pres")]:
        per = d.groupby("storm_id")[[c, c + "_ref"]].mean()
        diff = (per[c] - per[c + "_ref"]).to_numpy()
        boot = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(5000)]
        out.append({"measure": label, "storms": len(per), "analyses": len(d), "started_by_unet": per[c].mean(), "started_from_noaa_record": per[c + "_ref"].mean(),
                    "difference": diff.mean(), "lo": np.percentile(boot, 2.5), "hi": np.percentile(boot, 97.5)})
    out = pd.DataFrame(out)
    out.to_csv(DATA / "handoff.csv", index=False)
    seed_tab.to_csv(DATA / "handoff_seeds.csv", index=False)
    print(f"storm lost after a U-Net start in {d.lost.mean():.1%} of analyses ({d.lost_ref.mean():.1%} from NOAA's start)")
    print(out.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
