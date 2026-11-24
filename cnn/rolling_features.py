"""Honest forecast features with a lead time per county instead of per storm.

The main honest features (cnn/forecast_features.py) use one advisory per storm, issued about 36 hours
before the first US landfall. For counties the storm reaches a day or two after landfall (Isaias in the
Northeast, Helene in the Carolinas) that is really a 60-90 hour forecast, and for counties it passes
before landfall (Matthew along Florida) it is later than a 36-hour warning would have been.

Here every county gets the LATEST advisory that, by its own forecast, still expected the storm's closest
approach to that county to be at least 36 hours away. Nothing from after that advisory is used: the rule
"act when the forecast says the storm is 36 hours from you" can be followed in real time. Counties that
never had 36 hours of notice use the storm's first advisory, as before.

Outputs: data/processed/cnn/rolling_storm_county.parquet (rc_* columns mirroring fc_*), rolling_tracks.pkl

    .venv/bin/python cnn/rolling_features.py [--lead 36]
"""
import argparse
import pickle
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import outage_pipeline as op
from extra_data import wsp_archive, wsp_probs
from forecast_features import RAW, forecast_track, parse_advdate

CNN = op.PROC / "cnn"


def all_advisories(sid):
    def load(f):
        try:
            with zipfile.ZipFile(f) as zf:
                shp = [n for n in zf.namelist() if n.endswith("pts.shp")]
            pts = gpd.read_file(f"zip://{f}!{shp[0]}")
            return parse_advdate(pts.ADVDATE.iloc[0]), pts.sort_values("TAU")
        except Exception:
            return None
    with ThreadPoolExecutor(8) as ex:
        return sorted([a for a in ex.map(load, sorted(RAW.glob(f"{sid.lower()}_5day_*.zip"))) if a], key=lambda a: a[0])


def main(lead_h=36):
    tag = "" if lead_h == 36 else f"_L{lead_h}"
    d = pd.read_parquet(op.PROC / "modeling_table.parquet")
    counties = op.load_counties().set_index("fips")
    wsp = wsp_archive()
    wsp_times = sorted(wsp)
    rows, tracks = [], {}
    for sid, g in d.groupby("storm_id"):
        lf, end = pd.Timestamp(g.landfall_time.iloc[0]), pd.Timestamp(g.win_end.iloc[0])
        adv = [a for a in all_advisories(sid) if a[0] < end]
        fips = g.fips.to_numpy()
        if not adv:
            rows += [{"storm_id": sid, "fips": f} for f in fips]
            continue
        P = counties.loc[fips, ["cx", "cy"]].to_numpy()
        geo = []
        for issued, pts in adv:
            F, vmax, T, syn = forecast_track(pts, issued)
            keep = vmax >= 34 if (vmax >= 34).sum() >= 2 else np.ones(len(vmax), bool)
            dist, side, A, speed, tnear = op._nearest_on_track(P, F, vmax[:, None], T, keep)
            # closest approach to the whole forecast track (also its weak, inland part): used for the notice
            # time, so a forecast of "below 34 kt by then" does not make an inland county look already passed
            dfull, sfull, Afull, _, tfull = op._nearest_on_track(P, F, vmax[:, None], T, np.ones(len(vmax), bool))
            notice = (tfull - np.datetime64(issued)) / np.timedelta64(1, "h")
            geo.append(dict(issued=issued, syn=syn, F=F, vmax=vmax, T=T, tau=pts.TAU.astype(float).to_numpy(),
                            dist=dist / 1000, signed=side * dist / 1000, speed=speed, vnear=A[:, 0],
                            tvmax=vmax[keep].max(), dfull=dfull / 1000, sfull=sfull * dfull / 1000, vfull=Afull[:, 0], vnow=vmax[0], pnow=float(pts.MSLP.astype(float).iloc[0]), notice=notice))
        N = np.stack([a["notice"] for a in geo])                       # advisories x counties
        ok = N >= lead_h
        pick = np.where(ok.any(0), len(geo) - 1 - ok[::-1].argmax(0), 0)
        cen = gpd.GeoSeries(counties.loc[fips].geometry.centroid, crs=op.CRS_M).to_crs(4326).values
        probs = {}
        for k in np.unique(pick):
            tt = max([t for t in wsp_times if t <= geo[k]["syn"].strftime("%Y%m%d%H")], default=None)
            try:
                z = op.download(f"https://www.nhc.noaa.gov/gis/forecast/archive/{tt}_wsp_120hr{wsp[tt]}.zip",
                                op.RAW / f"nhc_wsp/{tt}_wsp_120hr{wsp[tt]}.zip")
                probs[k] = {kt: wsp_probs(z, tt, wsp[tt], kt, cen) for kt in (34, 50, 64)}
            except Exception as e:
                print(f"  {sid} wsp {tt}: {e!r}"[:150], flush=True)
                probs[k] = {kt: np.full(len(fips), np.nan) for kt in (34, 50, 64)}
        for i, f in enumerate(fips):
            a = geo[pick[i]]
            rows.append({"storm_id": sid, "fips": f, "rc_issued": a["issued"], "rc_adv": int(pick[i]),
                         "rc_notice_h": a["notice"][i], "rc_had_notice": bool(ok[:, i].any()),
                         "rc_dist_km": a["dist"][i], "rc_distfull_km": a["dfull"][i], "rc_signedfull_km": a["sfull"][i], "rc_vfull_kt": a["vfull"][i], "rc_signed_dist_km": a["signed"][i], "rc_speed_kmh": a["speed"][i],
                         "rc_vmax_near_kt": a["vnear"][i], "rc_track_vmax_kt": a["tvmax"], "rc_vmax_now_kt": a["vnow"],
                         "rc_pmin_now_mb": a["pnow"], "rc_lead_h": (lf - a["issued"]).total_seconds() / 3600,
                         "rc_p34": probs[pick[i]][34][i], "rc_p50": probs[pick[i]][50][i], "rc_p64": probs[pick[i]][64][i]})
        tracks[sid] = dict(adv=[{k: a[k] for k in ("issued", "syn", "F", "vmax", "T", "tau")} for a in geo],
                           pick=pick, fips=fips)
        print(f"{sid} {g.name.iloc[0]}: {len(adv)} advisories, {len(np.unique(pick))} used, "
              f"{ok.any(0).mean():.0%} of counties had {lead_h} h notice", flush=True)
    pd.DataFrame(rows).to_parquet(CNN / f"rolling_storm_county{tag}.parquet", index=False)
    (CNN / f"rolling_tracks{tag}.pkl").write_bytes(pickle.dumps(tracks))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lead", type=int, default=36)
    main(ap.parse_args().lead)
