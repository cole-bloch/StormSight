"""What the U-Net's wind-area maps say about the storm the satellite network is following.

For every test-storm analysis time that has a U-Net map (boundary/predict.py: 46 landfalling storms, each mapped by
the fold model that never saw it), the 34 / 50 / 64 kt areas are measured around the satellite network's own centre,
not NOAA's:

    u_r34_ne ...   farthest reach of the area in each quadrant, nautical miles (0 if there is no area)
    u_a34 ...      size of the area, 1000 km2
    u_p34 ...      highest map value (0-1) within NEAR_KM of the centre
    u_shield       size of the cloud shield, 1000 km2

Only the parts of an area that come within NEAR_KM of our centre count, so another storm in the basin is left out.

    .venv/bin/python satellite/unet_features.py   -> data/satellite/unet_features.parquet
"""
import numpy as np
import pandas as pd
from scipy import ndimage

from common import DATA, QUADS, ROOT, STEP, WINDS

PRED = ROOT / "data/processed/boundary/pred_v4"
_glat, _glon = -70.0 + STEP * np.arange(2000), -180.0 + STEP * np.arange(5143)
LAT0 = _glat[np.searchsorted(_glat, 50.0) - 1]        # north-west corner of the U-Net's frame (boundary/common.py grid)
LON0 = _glon[np.searchsorted(_glon, -110.0)]
NEAR_KM, REACH_KM, NM = 150.0, 900.0, 1.852


def measure(p, lat, lon):
    """Features of one time's maps around (lat, lon)."""
    H, W = p["wind34"].shape
    glat, glon = LAT0 - STEP * np.arange(H), LON0 + STEP * np.arange(W)
    y = (glat[:, None] - lat) * 111.19
    x = (glon[None, :] - lon) * 111.19 * np.cos(np.radians(lat))
    dist = np.hypot(x, y)
    brg = np.degrees(np.arctan2(x, y)) % 360
    cell = (STEP * 111.19) ** 2 * np.cos(np.radians(glat))[:, None] * np.ones((1, W))
    out = {}
    for head in ("shield",) + tuple(f"wind{w}" for w in WINDS):
        lab, _ = ndimage.label((p[head] >= 128) & (dist <= REACH_KM))
        keep = np.isin(lab, np.unique(lab[(dist <= NEAR_KM) & (lab > 0)]))
        if head == "shield":
            out["u_shield"] = cell[keep].sum() / 1e3
            continue
        w = head[4:]
        out[f"u_a{w}"] = cell[keep].sum() / 1e3
        out[f"u_p{w}"] = p[head][dist <= NEAR_KM].max() / 255 if (dist <= NEAR_KM).any() else 0.0
        for k, q in enumerate(QUADS):                                # NE, SE, SW, NW
            m = keep & (brg >= 90 * k) & (brg < 90 * (k + 1))
            out[f"u_r{w}_{q}"] = dist[m].max() / NM if m.any() else 0.0
    return out


def main():
    ours = pd.read_parquet(DATA / "test_predictions.parquet")
    # a basin-wide map also shows other storms; only the 46 the U-Net was scored on are guaranteed never seen by their fold's model
    ours = ours[ours.storm_id.isin(pd.read_csv(ROOT / "boundary/storms.csv").storm_id)]
    rows = []
    for r in ours.itertuples():
        f = PRED / f"{r.time:%Y%m%d%H}.npz"
        if f.exists():
            rows.append({"storm_id": r.storm_id, "time": r.time, **measure(np.load(f), r.lat, r.lon)})
    d = pd.DataFrame(rows)
    d.to_parquet(DATA / "unet_features.parquet", index=False)
    print(f"{len(d)} analysis times of {d.storm_id.nunique()} storms")
    print(d.describe().T.round(1).to_string())


if __name__ == "__main__":
    main()
