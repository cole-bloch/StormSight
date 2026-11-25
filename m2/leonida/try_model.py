"""Feed generated Leonida rows to the Milestone 2 fragility model and print inputs next to outputs.
Usage (repo root, after synthetic_seasons.py):  python m2/leonida/try_model.py [storm name] [offset_km]
With no arguments it shows three cases: a direct hit, a near miss and a far miss by Ian."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from m2.data import pairs, split, HAZARD, STATIC, SEVERE       # noqa: E402
from m2.run import train_ensemble, draw                       # noqa: E402

HERE = Path(__file__).parent
rows = pd.read_parquet(HERE / "synthetic_seasons_rows.parquet")
lib = pd.read_csv(HERE / "synthetic_seasons_library.csv")     # one line per event, same order as rows.event
lib["event"] = np.arange(len(lib))
cases = [(sys.argv[1], float(sys.argv[2]))] if len(sys.argv) > 2 else [("Ian", 0), ("Ian", 100), ("Ian", 300)]

rng = np.random.default_rng(0)
train, _ = split(); P = pairs(); nets, sc = train_ensemble(P, train)
assert list(rows[HAZARD + STATIC].columns) == HAZARD + STATIC and not rows[HAZARD + STATIC].isna().any().any()
print(f"generated table: {len(rows)} rows x {len(HAZARD + STATIC)} model inputs, no missing values\n")
for name, off in cases:
    e = lib[(lib.name.str.lower() == name.lower()) & (lib.offset_km == off)]
    if e.empty:
        print(f"no case {name} at {off} km; names: {sorted(lib.name.unique())}; offsets: -300..300 in steps of 20"); continue
    f = rows[rows.event == e.event.iloc[0]].reset_index(drop=True)
    S, _, _ = draw(nets, sc, [f[HAZARD + STATIC]] * 400, np.array(["x"] * len(f)), rng)      # 400 draws x 6 regions
    out = pd.DataFrame({"region": f.region, "wind_peak_kt": f.wind_peak_kt.round(0), "hrs_ge34kt": f.hrs_ge34kt.round(1),
                        "dist_km": f.dist_km.round(0), "rain_mm": f.rain_mm.round(0), "tree_canopy_pct": f.tree_canopy_pct.round(0),
                        "| outage median": np.median(S, 0).round(3), "low (10%)": np.quantile(S, .1, 0).round(3),
                        "high (90%)": np.quantile(S, .9, 0).round(3), "P(20%+ out)": (S >= SEVERE).mean(0).round(2)})
    print(f"=== {name}, Leonida placed {off:+.0f} km across the track from landfall ===")
    print(out.to_string(index=False))
    m = S.mean(1)
    print(f"whole state: median {np.median(m):.1%}, 80% interval {np.quantile(m, .1):.1%} to {np.quantile(m, .9):.1%}\n")
