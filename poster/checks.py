"""Confidence intervals for the poster (storm bootstrap), and the 6 h vs 12 h comparison.
    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python poster/checks.py   -> poster/data/ci.csv, ci_leads.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "best_model"))
import bench as lab  # noqa: E402

RES = ROOT / "homemade/results"
W, OURS, NOAA = "weather only (no storm information)", "+ county U-Net land measures (final)", "NOAA's hurricane forecast (recommended model)"
NB = 4000


def boot(sc, p):
    """Point value and 95% storm-bootstrap interval of (hit_w, removed_w)."""
    b = np.array([sc.point(p, ii)[:2] for ii in sc.draws])
    return sc.point(p)[:2], np.percentile(b, [2.5, 97.5], axis=0)


def diff(sc, p, r):
    b = np.array([(sc.point(p, ii) - sc.point(r, ii))[:2] for ii in sc.draws])
    return (sc.point(p) - sc.point(r))[:2], np.percentile(b, [2.5, 97.5], axis=0), (b > 0).mean(0)


def main():
    rows, P = [], {}
    for lead, sfx in ((6, "_L6"), (12, ""), (24, "_L24"), (36, "_L36"), (48, "_L48")):
        d = pd.read_parquet(RES / f"pred2_pictures_global_unet{sfx}.parquet")
        sc = lab.Scorer(d, n_boot=NB)
        P[lead] = (d, sc)
        for name, col in (("weather", W), ("stormsight", OURS), ("noaa", NOAA)):
            pt, ci = boot(sc, d[col].to_numpy())
            rows.append(dict(lead=lead, model=name, hit=pt[0], hit_lo=ci[0, 0], hit_hi=ci[1, 0], removed=pt[1], removed_lo=ci[0, 1], removed_hi=ci[1, 1]))
        for name, a, b in (("stormsight-noaa", OURS, NOAA), ("stormsight-weather", OURS, W), ("noaa-weather", NOAA, W)):
            pt, ci, pos = diff(sc, d[a].to_numpy(), d[b].to_numpy())
            mae = lambda q, i: np.average(np.abs(q[i] - sc.y[i]), weights=sc.w[i])
            better = sum(mae(d[a].to_numpy(), i) < mae(d[b].to_numpy(), i) for i in sc.idx)
            rows.append(dict(lead=lead, model=name, hit=pt[0], hit_lo=ci[0, 0], hit_hi=ci[1, 0], removed=pt[1], removed_lo=ci[0, 1], removed_hi=ci[1, 1],
                             share_boot_hit_pos=pos[0], share_boot_removed_pos=pos[1], storms_better=better, storms=len(sc.idx)))
    t = pd.DataFrame(rows)
    t.to_csv(ROOT / "poster/data/ci.csv", index=False)
    print(t.round(2).to_string(index=False))
    # 6 h minus 12 h, same storm-county pairs, paired over storms
    (d12, sc), (d6, _) = P[12], P[6]
    assert (d12.storm_id.values == d6.storm_id.values).all() and (d12.fips.values == d6.fips.values).all()
    for col in (W, OURS, NOAA):
        pt, ci, pos = diff(sc, d6[col].to_numpy(), d12[col].to_numpy())
        print(f"6 h minus 12 h, {col[:30]:30s} removed {pt[1]:+.2f} [{ci[0,1]:+.2f}, {ci[1,1]:+.2f}]  hit {pt[0]:+.2f} [{ci[0,0]:+.2f}, {ci[1,0]:+.2f}]")
    mae = lambda q, i: np.average(np.abs(q[i] - sc.y[i]), weights=sc.w[i])
    per = pd.DataFrame({"storm": [d12.storm_id.iloc[i[0]] for i in sc.idx], "w_abs_err": [np.sum(sc.w[i] * np.abs(sc.naive[i] - sc.y[i])) for i in sc.idx],
                        "d_mae_6_minus_12": [100 * (mae(d6[OURS].to_numpy(), i) - mae(d12[OURS].to_numpy(), i)) for i in sc.idx],
                        "contrib": [np.sum(sc.w[i] * (np.abs(d6[OURS].to_numpy()[i] - sc.y[i]) - np.abs(d12[OURS].to_numpy()[i] - sc.y[i]))) for i in sc.idx]})
    per["contrib_pts"] = 100 * per.contrib / np.sum(sc.w * np.abs(sc.naive - sc.y))
    print(per.sort_values("contrib_pts").round(3).drop(columns="contrib").to_string(index=False))
    print("storms where 6 h is better:", int((per.contrib < 0).sum()), "of", len(per))


if __name__ == "__main__":
    main()
