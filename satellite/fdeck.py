"""Benchmarks: what satellite analysts and the operational automatic method said about each storm at the time.

NOAA's "fix" files (f-deck, public) list every estimate made of a storm while it was happening. Three kinds are kept:
    DVTS   Dvorak technique by a human analyst looking at satellite pictures (NOAA's TAFB and SAB offices):
           position, and peak wind where given
    DVTO   the automatic version (ADT, from the University of Wisconsin's CIMSS), from the same kind of pictures
    AIRC   aircraft reconnaissance: used only to mark the times when the truth is well measured

    .venv/bin/python satellite/fdeck.py   -> data/satellite/fixes.parquet
"""
import gzip
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

from common import DATA, samples

URL = "https://ftp.nhc.noaa.gov/atcf/archive/{y}/fal{n}{y}.dat.gz"
KEEP = {"DVTS", "DVTO", "AIRC"}


def one(sid):
    y, n = sid[4:], sid[2:4]
    try:
        r = requests.get(URL.format(y=y, n=n), timeout=120)
        if r.status_code != 200:
            return []
        text = gzip.decompress(r.content).decode(errors="ignore")
    except Exception:
        return []
    rows = []
    for line in text.splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) < 32 or p[4] not in KEEP or len(p[2]) != 12:
            continue
        try:
            lat = float(p[7][:-1]) / 100 * (1 if p[7][-1] == "N" else -1) if p[7] else None
            lon = float(p[8][:-1]) / 100 * (-1 if p[8][-1] == "W" else 1) if p[8] else None
            rows.append({"storm_id": sid, "time": pd.Timestamp(f"{p[2][:8]} {p[2][8:10]}:{p[2][10:12]}"), "kind": p[4], "site": p[30],
                         "lat": lat, "lon": lon, "vmax_kt": float(p[11]) if p[11] else None})
        except ValueError:
            continue
    return rows


def main():
    sids = sorted(samples().storm_id.unique())
    with ThreadPoolExecutor(8) as ex:
        rows = [r for part in ex.map(one, sids) for r in part]
    df = pd.DataFrame(rows)
    df.to_parquet(DATA / "fixes.parquet", index=False)
    print(f"{len(df)} fixes for {df.storm_id.nunique()} of {len(sids)} storms")
    print(df.groupby(["kind", df.time.dt.year // 5 * 5]).agg(fixes=("time", "size"), with_wind=("vmax_kt", "count"), storms=("storm_id", "nunique")).to_string())


if __name__ == "__main__":
    main()
