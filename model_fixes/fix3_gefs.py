"""Fix 3: fill the missing GEFS gust inputs (PLAN.md section 6, fix 3).

Missing in every table: the 8 storms of Jan - 22 Sep 2020 (GEFSv12 reforecast ends 2019 - its 2020 folder holds one
stray 2010 file - and operational GEFSv12 starts 23 Sep 2020), and Colin (AL032022) in the storm-lead (A) tables
only: no NHC advisory existed before its recorded landfall, and Anthony's rule keys the GEFS run to the advisory.

Outcome of the source search (see results/fix3_consistency.csv): GEFS v11 failed the consistency check (county
ge_gust_max r = 0.77 vs GEFSv12 on 6 storms of 2018-19), so the 2020 storms are filled from GFS 0.25 degree
(gfs_source.py; r = 0.94, bias +3% vs operational GEFSv12 on 19 storms of 2021-25: no correction).

Sources tried:
  Colin, A tables   operational GEFSv12 (Anthony's run_maps / county_features), issue time = landfall - L (no advisory
                    existed; the GEFS run did), 00 UTC run >= 6 h before the synoptic time (init_for), as everywhere.
  2020 storms       operational GEFS v11 control (noaa-gefs-pds pgrb2b, surface GUST, 1 degree, every 6 h to 120 h;
                    on AWS from mid-2018), bilinearly regridded to the GEFSv12 0.25 degree grid and linearly
                    interpolated to 3-hourly steps, then the same county_features().
Consistency check (PLAN): v11 vs GEFSv12 where both exist. They never overlap operationally, so the check uses the
2018-2019 storms (v11 operational vs the v12 reforecast already in the tables), all storm leads: county ge_gust_max
correlation >= 0.9; if the mean bias is > 10%, a linear correction of the gust field fitted on those storms only.

    .venv/bin/python model_fixes/fix3_gefs.py download | check | patch | run
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from common import HERE, KEY, LEADS, ROOT, SL, evaluate, features, load, loso_splits, ref, run_C, run_split, save_rows, show

sys.path.insert(0, str(ROOT / "cnn"))
import gefs_features as gf  # noqa: E402
from radii_features import county_latlon  # noqa: E402

V11 = "https://noaa-gefs-pds.s3.amazonaws.com/gefs.{d}/00/pgrb2b/gec00.t00z.pgrb2bf{h:02d}"
C11 = HERE / "data/cache/gefs11"
C11.mkdir(parents=True, exist_ok=True)
UA = {"User-Agent": "research-client"}
MISSING_2020 = ["AL022020", "AL032020", "AL062020", "AL082020", "AL092020", "AL132020", "AL192020", "AL222020"]
COLIN = "AL032022"
FILLED = MISSING_2020 + [COLIN]
GE = gf.GE
_GRID = None


def v12_grid():
    global _GRID
    if _GRID is None:
        z = np.load(sorted(gf.CACHE.glob("2016*.npz"))[0])
        _GRID = z["lat"], z["lon"]
    return _GRID


def _req(url, headers, tries=5):
    for i in range(tries):
        try:
            return requests.get(url, headers=headers, timeout=120)
        except requests.exceptions.RequestException:
            if i == tries - 1:
                raise
            time.sleep(5 * (i + 1))


def _hour(day, h):
    """GUST field (lat, lon), lats, lons of the v11 control run `day` 00 UTC at forecast hour h, or None."""
    url = V11.format(d=day, h=h)
    r = _req(url + ".idx", UA)
    if r.status_code != 200:
        return None
    lines = r.text.strip().split("\n")
    k = next((i for i, l in enumerate(lines) if ":GUST:surface:" in l), None)
    if k is None:
        return None
    a = int(lines[k].split(":")[1])
    b = int(lines[k + 1].split(":")[1]) - 1 if k + 1 < len(lines) else ""
    g = _req(url, {**UA, "Range": f"bytes={a}-{b}"})
    p = C11 / f"tmp_{day}_{h}.grib2"
    p.write_bytes(g.content)
    import xarray as xr
    try:
        ds = xr.open_dataset(p, engine="cfgrib", backend_kwargs={"indexpath": ""})
        v = ds[list(ds.data_vars)[0]]
        out = v.values.astype(np.float32), v.latitude.values, v.longitude.values
    finally:
        p.unlink(missing_ok=True)
    return out


def v11_maps(init):
    """GEFSv12-like maps (gust (40, lat, lon) every 3 h to 120 h, hours, lat, lon) from the v11 run, cached."""
    from scipy.interpolate import RegularGridInterpolator
    day = f"{init:%Y%m%d}"
    f = C11 / f"{day}.npz"
    if f.exists():
        z = np.load(f)
        return z["gust"], z["hours"], z["lat"], z["lon"]
    if (C11 / f"{day}.none").exists():
        return None
    hrs = list(range(6, 121, 6))
    with ThreadPoolExecutor(4) as ex:
        res = list(ex.map(lambda h: _hour(day, h), hrs))
    if sum(r is not None for r in res) < 0.75 * len(hrs):
        (C11 / f"{day}.none").write_text("")
        return None
    la12, lo12 = v12_grid()
    la, lo = res[next(i for i, r in enumerate(res) if r is not None)][1:]
    asc = np.argsort(la)
    LA, LO = np.meshgrid(la12, lo12, indexing="ij")
    fields = []
    for r in res:
        if r is None:
            fields.append(np.full(LA.shape, np.nan, np.float32))
            continue
        it = RegularGridInterpolator((la[asc], lo), r[0][asc], bounds_error=False, fill_value=np.nan)
        fields.append(it(np.c_[LA.ravel(), LO.ravel()]).reshape(LA.shape).astype(np.float32))
    F6 = np.array(fields)
    ok = np.isfinite(F6).all((1, 2))
    h6 = np.array(hrs)[ok]
    hours = np.arange(3, 121, 3)
    # linear in time between the 6-hourly fields; hour 3 takes hour 6's value
    idx = np.clip(np.searchsorted(h6, hours), 1, len(h6) - 1)
    h0, h1 = h6[idx - 1], h6[idx]
    t = np.clip((hours - h0) / (h1 - h0), 0, 1)[:, None, None]
    G = F6[ok][idx - 1] * (1 - t) + F6[ok][idx] * t
    np.savez_compressed(f, gust=G.astype(np.float32), hours=hours, lat=la12, lon=lo12)
    return G, hours, la12, lo12


def syn_for(d, L):
    """Synoptic time per row: the table's (advisory-based) one, or for Colin in A tables landfall - L."""
    s = pd.to_datetime(d.syn)
    mt = pd.read_parquet(ROOT / "data/processed/modeling_table.parquet", columns=KEY + ["landfall_time"])
    lf = d[KEY].merge(mt, on=KEY, how="left").landfall_time
    lf.index = d.index                                         # d may be a subset: keep its index for the where()
    fill = (pd.to_datetime(lf) - pd.Timedelta(hours=L)).dt.floor("6h")
    return s.where(s.notna() | (d.storm_id != COLIN), fill)


def needed():
    """(source, init) pairs for all tables: v11 for 2018-09+ .. 2019 (check) and the 2020 storms; v12 for Colin."""
    want = set()
    for L in LEADS:
        for nm in (f"L{L}", f"L{L}_pc"):
            d = pd.read_parquet(SL / f"data/table_{nm}.parquet", columns=KEY + ["syn", "year"])
            syn = syn_for(d, L)
            for sid, y, s in zip(d.storm_id, d.year, syn):
                if pd.isna(s):
                    continue
                init = gf.init_for(s)
                if sid in MISSING_2020 or (y in (2018, 2019) and init >= pd.Timestamp("2018-06-01")):
                    want.add(("v11", init))
                elif sid == COLIN:
                    want.add(("v12", init))
    return sorted(want)


def gfs_inits(kind):
    """GFS runs needed: 'check' = 2021+ storms with GEFSv12 at storm leads 36/12/3 h; 'fill' = the 2020 storms, all tables."""
    want = set()
    for L in (LEADS if kind == "fill" else [36, 12, 3]):
        for nm in ((f"L{L}", f"L{L}_pc") if kind == "fill" else (f"L{L}",)):
            d = pd.read_parquet(SL / f"data/table_{nm}.parquet", columns=KEY + ["syn", "year", "ge_gust_max"])
            if kind == "fill":
                d = d[d.storm_id.isin(MISSING_2020)]
            else:
                d = d[(d.year >= 2021) & d.ge_gust_max.notna()]
            want |= {gf.init_for(s) for s in pd.to_datetime(d.syn).dropna().unique()}
    return sorted(want)


def download_gfs(kind):
    from gfs_source import gfs_maps
    t0 = time.time()
    w = gfs_inits(kind)
    print(f"GFS {kind}: {len(w)} runs", flush=True)
    for i, init in enumerate(w):
        m = gfs_maps(init)
        print(f"[{i + 1}/{len(w)}] gfs {init:%Y-%m-%d}: {'ok' if m is not None else 'MISSING'} ({time.time() - t0:.0f} s)",
              flush=True)


def check_gfs():
    """GFS vs operational GEFSv12 on 2021+ storms (both exist), storm leads 36/12/3 h, county ge_gust_max."""
    from gfs_source import gfs_maps
    rows = []
    for L in (36, 12, 3):
        d = pd.read_parquet(SL / f"data/table_L{L}.parquet")
        d = d[(d.year >= 2021) & d.ge_gust_max.notna()]
        clat, clon = county_latlon(d.fips.to_numpy())
        syn = pd.to_datetime(d.syn)
        for s in syn.dropna().unique():
            sel = (syn == s).to_numpy()
            m = gfs_maps(gf.init_for(s))
            if m is None:
                continue
            f = gf.county_features(m, clat[sel], clon[sel])
            rows.append(pd.DataFrame({"lead": L, "storm_id": d.storm_id.values[sel], "v12": d.ge_gust_max.values[sel],
                                      "gfs": f[:, 0], "v12_h20": d.ge_h20.values[sel], "gfs_h20": f[:, 3]}))
    c = pd.concat(rows, ignore_index=True).dropna()
    r = np.corrcoef(c.gfs, c.v12)[0, 1]
    bias = c.gfs.mean() / c.v12.mean() - 1
    b, a = np.polyfit(c.gfs, c.v12, 1)
    per = c.groupby("storm_id").apply(lambda g: pd.Series({"r": np.corrcoef(g.gfs, g.v12)[0, 1],
                                                           "bias": g.gfs.mean() / g.v12.mean() - 1, "n": len(g)}))
    res = dict(source="gfs", pairs=len(c), storms=c.storm_id.nunique(), r=r, bias=bias, a=a, b=b,
               r_h20=np.corrcoef(c.gfs_h20, c.v12_h20)[0, 1], passes_r=r >= 0.9, correct=abs(bias) > 0.10)
    old = pd.read_csv(HERE / "results/fix3_consistency.csv")
    if "source" not in old:
        old["source"] = "gefs v11"
    pd.concat([old[old.source != "gfs"], pd.DataFrame([res])]).to_csv(HERE / "results/fix3_consistency.csv", index=False)
    per.to_csv(HERE / "results/fix3_consistency_storms_gfs.csv")
    print(res, flush=True)
    print(per.round(3).to_string(), flush=True)


def download():
    t0 = time.time()
    w = needed()
    print(f"{len(w)} runs to fetch ({sum(s == 'v11' for s, _ in w)} v11, {sum(s == 'v12' for s, _ in w)} v12)", flush=True)
    for i, (src, init) in enumerate(w):
        m = v11_maps(init) if src == "v11" else gf.run_maps(init)
        print(f"[{i + 1}/{len(w)}] {src} {init:%Y-%m-%d}: {'ok' if m is not None else 'MISSING'} "
              f"({time.time() - t0:.0f} s)", flush=True)


def features_for(d, L, source, corr=None):
    """ge_* (+ ge_run_age_h) for the rows of d from `source` maps; corr = (a, b) applied to the gust field."""
    syn = syn_for(d, L)
    out = np.full((len(d), len(GE)), np.nan)
    age = np.full(len(d), np.nan)
    clat, clon = county_latlon(d.fips.to_numpy())
    for s in syn.dropna().unique():
        sel = (syn == s).to_numpy()
        init = gf.init_for(s)
        assert init <= pd.Timestamp(s) - pd.Timedelta(hours=6)
        if source == "gfs":
            from gfs_source import gfs_maps
            m = gfs_maps(init)
        else:
            m = v11_maps(init) if source == "v11" else gf.run_maps(init)
        if m is None:
            continue
        if corr is not None:
            m = (corr[0] + corr[1] * m[0],) + tuple(m[1:])
        out[sel] = gf.county_features(m, clat[sel], clon[sel])
        age[sel] = (pd.Timestamp(s) - init).total_seconds() / 3600
    return out, age


def check():
    rows = []
    for L in LEADS:
        d = pd.read_parquet(SL / f"data/table_L{L}.parquet")
        d = d[d.year.isin([2018, 2019]) & d.ge_gust_max.notna()]
        d = d[pd.to_datetime(d.syn).map(lambda s: gf.init_for(s) >= pd.Timestamp("2018-06-01") if pd.notna(s) else False)]
        v11, _ = features_for(d, L, "v11")
        rows.append(pd.DataFrame({"lead": L, "storm_id": d.storm_id.values, "fips": d.fips.values,
                                  "v12": d.ge_gust_max.values, "v11": v11[:, 0]}))
    c = pd.concat(rows, ignore_index=True).dropna()
    r = np.corrcoef(c.v11, c.v12)[0, 1]
    bias = c.v11.mean() / c.v12.mean() - 1
    b, a = np.polyfit(c.v11, c.v12, 1)
    per = c.groupby("storm_id").apply(lambda g: pd.Series({"r": np.corrcoef(g.v11, g.v12)[0, 1],
                                                           "bias": g.v11.mean() / g.v12.mean() - 1, "n": len(g)}))
    res = dict(pairs=len(c), storms=c.storm_id.nunique(), r=r, bias=bias, a=a, b=b,
               passes_r=r >= 0.9, correct=abs(bias) > 0.10)
    pd.DataFrame([res]).to_csv(HERE / "results/fix3_consistency.csv", index=False)
    per.to_csv(HERE / "results/fix3_consistency_storms.csv")
    print(res, flush=True)
    print(per.round(3).to_string(), flush=True)
    return res


def patch():
    cons = pd.read_csv(HERE / "results/fix3_consistency.csv")
    cons = cons[cons.source == "gfs"].iloc[0]                 # GEFS v11 failed (r 0.77); GFS passed (r 0.94)
    assert cons.passes_r
    corr = (cons.a, cons.b) if cons.correct else None
    rng = np.random.default_rng(0)
    (HERE / "data").mkdir(exist_ok=True)
    rep = []
    for L in LEADS:
        for nm in (f"L{L}", f"L{L}_pc"):
            d = pd.read_parquet(SL / f"data/table_{nm}.parquet")
            for src, storms in (("gfs", MISSING_2020), ("v12", [COLIN])):
                m = (d.storm_id.isin(storms) & d.ge_gust_max.isna()).to_numpy()
                if not m.any():
                    continue
                vals, age = features_for(d[m], L, src, corr if src == "gfs" else None)
                d.loc[m, GE] = vals
                d.loc[m, "ge_run_age_h"] = age
            filled = d.storm_id.isin(FILLED).to_numpy()
            rep.append(dict(table=nm, filled_pairs=int((filled & d.ge_gust_max.notna()).sum()),
                            still_missing=int(d.ge_gust_max.isna().sum())))
            d.to_parquet(HERE / f"data/table_{nm}.parquet", index=False)
            # placebo: the new values shuffled among counties within each filled storm (rows of GE jointly)
            dp = d.copy()
            for sid in FILLED:
                ii = np.flatnonzero((dp.storm_id == sid).to_numpy())
                dp.loc[dp.index[ii], GE] = dp.loc[dp.index[ii[rng.permutation(len(ii))]], GE].to_numpy()
            dp.to_parquet(HERE / f"data/table_{nm}_placebo.parquet", index=False)
            print(rep[-1], flush=True)
    pd.DataFrame(rep).to_csv(HERE / "results/fix3_patch.csv", index=False)


def run():
    rows = []
    for v, L in (("A", 36), ("A", 3), ("B", 3)):
        nm = f"L{L}" + ("_pc" if v == "B" else "")
        preds = {}
        for kind in ("", "_placebo"):
            d, tracks = load(nm, table_dir=HERE / "data", suffix=kind)
            preds[kind] = run_split(d, features(v == "B"), tracks, loso_splits(d.storm_id.unique()))
            preds[kind].to_parquet(HERE / f"results/pred_fix3_{v}{L}{kind}.parquet", index=False)
        for lab, mask in (("all storms", None), ("the 9 filled storms", "filled")):
            mk = preds[""].storm_id.isin(FILLED).to_numpy() if mask else None
            r = evaluate(preds[""], ref(v, L), f"fix3 {v} {L} h, {lab}", mask=mk, placebo=preds["_placebo"])
            rows.append(r)
            print(show(r), flush=True)
        save_rows(rows, "fix3")
    for kind in ("", "_placebo"):
        d, tracks = load("L3_pc", table_dir=HERE / "data", suffix=kind)
        p, _ = run_C(3, loso_splits(d.storm_id.unique()), table=(d, tracks), tag=f" fix3{kind}")
        p.to_parquet(HERE / f"results/pred_fix3_C3{kind}.parquet", index=False)
    pc, pp = (pd.read_parquet(HERE / f"results/pred_fix3_C3{k}.parquet") for k in ("", "_placebo"))
    for lab, mask in (("all storms", None), ("the 9 filled storms", "filled")):
        mk = pc.storm_id.isin(FILLED).to_numpy() if mask else None
        r = evaluate(pc, ref("C", 3), f"fix3 C 3 h, {lab}", mask=mk, placebo=pp)
        rows.append(r)
        print(show(r), flush=True)
    save_rows(rows, "fix3")


if __name__ == "__main__":
    {"download": download, "check": check, "patch": patch, "run": run, "gfs_fill": lambda: download_gfs("fill"),
     "gfs_check": lambda: (download_gfs("check"), check_gfs())}[sys.argv[1]]()
