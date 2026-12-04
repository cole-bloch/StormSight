"""Phase 0: rebuild the small inputs that Anthony's deleted caches used to hold.

    .venv/bin/python short_lead/phase0.py grid        HRRR lat/lon grid   -> data/processed/cnn/hrrr/grid.npz
    .venv/bin/python short_lead/phase0.py advisories  NHC 5-day advisory zips for all 46 storms -> data/raw/nhc_fcst/
    .venv/bin/python short_lead/phase0.py gefs-plan   list the GEFS 00 UTC runs every lead / version needs (no download)
    .venv/bin/python short_lead/phase0.py gefs        download them into data/processed/cnn/gefs_cache/ (cached, resumable)

Only Anthony's own download functions are used (cnn/forecast_features.py, cnn/gefs_features.py), so the files are the
same ones his pipeline wrote.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "cnn"))
import outage_pipeline as op  # noqa: E402

CNN = op.PROC / "cnn"
HERE = Path(__file__).resolve().parent
GEFS_PLAN = HERE / "data/gefs_inits.csv"


def grid():
    out = CNN / "hrrr/grid.npz"
    if out.exists():
        print("grid exists", out)
        return
    from herbie import Herbie
    out.parent.mkdir(parents=True, exist_ok=True)
    # A 2016 file: older HRRR GRIBs encode the grid ~70 m differently, which moves edge cells between counties.
    # Anthony's grid.npz came from a 2016 file; with it, fc_soil_moisture is reproduced exactly (Phase 1 check 2).
    H = Herbie("2016-06-06 12:00", model="hrrr", product="sfc", fxx=1, verbose=False, save_dir=op.RAW / "hrrr")
    ds = H.xarray(":GUST:surface", remove_grib=True)
    ds = ds[0] if isinstance(ds, list) else ds
    np.savez_compressed(out, lat=ds.latitude.values.astype(np.float32), lon=ds.longitude.values.astype(np.float32))
    print("grid", ds.latitude.shape, "->", out)


def advisories():
    import forecast_features as FF
    d = pd.read_parquet(op.PROC / "modeling_table.parquet", columns=["storm_id"])
    t0 = time.time()
    for i, sid in enumerate(sorted(d.storm_id.unique())):
        adv = FF.advisories(sid)
        print(f"{i + 1:2d}/46 {sid}: {len(adv)} advisories ({time.time() - t0:.0f} s)", flush=True)


def _storm_advisories():
    """storm -> list of (issue time, synoptic time) from the local zips."""
    from rolling_features import all_advisories
    d = pd.read_parquet(op.PROC / "modeling_table.parquet", columns=["storm_id", "landfall_time", "win_end"])
    out = {}
    for sid, g in d.groupby("storm_id"):
        out[sid] = (pd.Timestamp(g.landfall_time.iloc[0]), pd.Timestamp(g.win_end.iloc[0]),
                    [(a[0], (a[0] - pd.Timedelta(hours=3)).floor("6h")) for a in all_advisories(sid)])
    return out


def gefs_plan():
    """Every 00 UTC GEFS run an advisory up to 96 h before landfall (storm lead) or before the end of the label window
    (per-county lead) can point to. A superset: runs that end up unused cost only their download."""
    from gefs_features import OPER_START, init_for
    rows = []
    for sid, (lf, end, adv) in _storm_advisories().items():
        for issued, syn in adv:
            if lf - pd.Timedelta(hours=96) <= issued < end:
                rows.append((sid, init_for(syn)))
    p = pd.DataFrame(rows, columns=["storm_id", "init"]).drop_duplicates()
    p["source"] = np.where(p.init.dt.year <= 2019, "reforecast", np.where(p.init >= OPER_START, "operational", "none"))
    GEFS_PLAN.parent.mkdir(parents=True, exist_ok=True)
    p.to_csv(GEFS_PLAN, index=False)
    u = p.drop_duplicates("init")
    print(u.source.value_counts().to_string())
    cached = sum((CNN / "gefs_cache" / f"{t:%Y%m%d}.npz").exists() for t in u.init)
    print(f"{len(u)} distinct runs, {cached} already cached")
    return u


def gefs():
    from gefs_features import run_maps
    u = pd.read_csv(GEFS_PLAN, parse_dates=["init"]).drop_duplicates("init")
    u = u[u.source != "none"].sort_values("init")
    t0, done = time.time(), 0
    for i, t in enumerate(u.init):
        hit = (CNN / "gefs_cache" / f"{t:%Y%m%d}.npz").exists() or (CNN / "gefs_cache" / f"{t:%Y%m%d}.none").exists()
        m = run_maps(t)
        done += not hit
        el = time.time() - t0
        left = (len(u) - i - 1) * el / max(done, 1) if done else float("nan")
        print(f"{i + 1}/{len(u)} {t:%Y-%m-%d} {'ok' if m is not None else 'none'}  "
              f"elapsed {el / 60:.1f} min, ~{left / 60:.0f} min left", flush=True)


if __name__ == "__main__":
    {"grid": grid, "advisories": advisories, "gefs-plan": gefs_plan, "gefs": gefs}[sys.argv[1]]()
