"""Head to head: the satellite network against the U-Net boundary tracker, on the frames both were scored on.

Common ground is the 2018+ storms that are also among the U-Net's 46 landfalling storms, at the times both have.
Both were run without being told where the storm is after the first frame, and neither saw these storms in
training (the U-Net by leaving folds of storms out, the satellite network by year).

    position     distance from the best-track centre, km
    wind areas   overlap (intersection over union) of the 34 / 50 / 64 kt area with the best-track area. The
                 satellite network's twelve radii are drawn the way the U-Net's answer key was drawn (radius
                 interpolated around the compass between the four quadrants), around its own predicted centre.

    .venv/bin/python satellite/compare.py   -> data/satellite/compare.csv
"""
import numpy as np
import pandas as pd

from common import DATA, QUADS, ROOT, WINDS, samples

NM = 1.852
G = np.arange(-900, 901, 6.0)                       # km grid around the true centre
X, Y = np.meshgrid(G, G)


def area(r, dx=0.0, dy=0.0):
    """Mask of the wind area with quadrant radii r (nm; NE, SE, SW, NW) centred dx km east, dy km north."""
    r = np.nan_to_num(np.asarray(r, float)) * NM
    x, y = X - dx, Y - dy
    brg = np.degrees(np.arctan2(x, y)) % 360
    rad = np.interp(brg, [-45, 45, 135, 225, 315, 405], [r[3], r[0], r[1], r[2], r[3], r[0]])
    return np.hypot(x, y) <= rad


def main():
    s = samples()
    p = pd.read_parquet(DATA / "test_predictions.parquet")
    u = pd.read_parquet(ROOT / "data/processed/boundary/metrics_v4.parquet")
    d = p.merge(s, on=["storm_id", "time"], suffixes=("", "_true")).merge(
        u[["storm_id", "name", "time", "track_err_km", "wind34_iou", "wind50_iou", "wind64_iou"]], on=["storm_id", "time"])
    dy = (d.lat - d.lat_true) * 111.19
    dx = (d.lon - d.lon_true) * 111.19 * np.cos(np.radians(d.lat_true))
    d["net_err_km"] = np.hypot(dx, dy)
    for w in WINDS:
        iou = []
        for i in range(len(d)):
            t = area([d[f"r{w}_{q}_true"].iat[i] for q in QUADS])
            a = area([max(d[f"r{w}_{q}"].iat[i], 0) for q in QUADS], dx.iat[i], dy.iat[i])
            n = (t | a).sum()
            # same rule as the U-Net's score: no area in the record and none predicted is not scored
            iou.append(np.nan if n == 0 or d[f"r{w}_ne_true"].isna().iat[i] else (t & a).sum() / n)
        d[f"net_wind{w}_iou"] = iou
    rows = []
    pairs = [("position error, km", "net_err_km", "track_err_km")] + [(f"wind {w} kt overlap", f"net_wind{w}_iou", f"wind{w}_iou") for w in WINDS]
    rng = np.random.default_rng(0)
    for label, a, b in pairs:
        k = d.dropna(subset=[a, b])
        per = k.groupby("storm_id")[[a, b]].mean()
        diff = (per[a] - per[b]).to_numpy()
        boot = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(5000)]
        rows.append({"measure": label, "storms": len(per), "frames": len(k), "satellite_network": per[a].mean(), "unet_tracker": per[b].mean(),
                     "difference": diff.mean(), "lo": np.percentile(boot, 2.5), "hi": np.percentile(boot, 97.5),
                     "unet_no_fix_frames": int(d[b].isna().sum()) if b == "track_err_km" else np.nan})
    out = pd.DataFrame(rows)
    out.to_csv(DATA / "compare.csv", index=False)
    print(f"{d.storm_id.nunique()} storms, {len(d)} common frames; satellite network lost the storm in {d.lost.mean():.1%}")
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
