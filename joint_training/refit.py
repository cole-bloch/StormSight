"""XGBoost side of the joint training: after each run, put XGBoost back (README "After training") and score.
Never import PyTorch here.

    refit.py rebuild                  the original pipeline rebuilt on this laptop (2016-17 readings from the retrained
                                      2000-2015 copy, 2018-25 from model.pt, Anthony's U-Net features and land measures):
                                      does it reproduce the final model (69.3% / 71.2%)?
    refit.py run CONFIG GROUP [LEAD]  one run's refit: its network outputs -> storm-forecast trees -> 200 paths ->
                                      four-XGBoost average, predicting the group's held-out storms only
                                      (CONFIG control also writes the table, points and cases the joint run reads)
    refit.py score CONFIG [LEAD]      all 10 groups together, against the matching control and the saved final model

Outputs: joint_training/data/runs/<config>_L<lead>_g<group>/ (cases, paths, own, tracks, table, pred.parquet)
         joint_training/results/<config>_L<lead>.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pipeline as P  # noqa: E402
from groups import load as load_groups  # noqa: E402

HERE = P.HERE
RUNS, RES = HERE / "data/runs", HERE / "results"
RES.mkdir(exist_ok=True)
STORM2 = P.GEO + ["o_vmax_now", "o_mslp_now", "o_p34", "o_p50", "o_p64", "o_spread_km"]
ANTHONY_LAND = P.ROOT / "data/processed/cnn/land_tiles.parquet"           # in git: the county U-Net Anthony trained
RETRAINED_LAND = RUNS / "land_base/land_tiles.parquet"                    # the same network retrained here


def land_for(config, run_dir):
    if config in ("county", "all"):
        return P.land_from_tiles(pd.read_parquet(run_dir / "land_tiles.parquet"))
    if config == "controlR":
        return P.land_from_tiles(pd.read_parquet(RETRAINED_LAND))
    return P.land_from_tiles(pd.read_parquet(ANTHONY_LAND))


def pipeline_outputs(src, lead):
    """cases -> trees -> own path inputs + 200 paths, from the readings and U-Net features in folder src (cached there)."""
    rd = pd.read_parquet(src / "readings.parquet")
    rd["time"] = pd.to_datetime(rd.time)
    c, p = P.trees(src)
    own, tracks = P.own(p, c, rd, lead, src / f"own_L{lead}.parquet", src / f"tracks_L{lead}.npz", src / f"points_L{lead}.pkl")
    return own, tracks


def run(config, group, lead=12):
    lead = int(lead)
    name = f"{config}_L{lead}_g{group}"
    d_run = RUNS / name
    held = sorted(load_groups().query("group == @group").storm_id)
    # where the path comes from: the run's own readings if its satellite / boundary networks were trained, else the control's
    src = d_run if config in ("control", "sat", "satbnd", "all") else RUNS / f"control_L{lead}_g{group}"
    if config == "controlR":
        d_run.mkdir(parents=True, exist_ok=True)
    own, tracks = pipeline_outputs(src, lead)
    d, Z = P.table(own, land_for(config, d_run), lead)
    if config == "control":                      # what the joint runs read
        cols = ["storm_id", "fips", "y", "pop_density_per_km2"] + [c for c in Z if c in d] + P.LAND + STORM2
        d[list(dict.fromkeys(cols))].to_parquet(d_run / "table.parquet", index=False)
        (d_run / "Z.txt").write_text("\n".join(Z))
        (d_run / "points.pkl").write_bytes((src / f"points_L{lead}.pkl").read_bytes())   # written by P.own
    pred = P.refit(d, Z, tracks, f"jt_{name}", storms=held)
    out = d[["storm_id", "fips", "y"]].assign(pred=pred)
    out = out[out.storm_id.isin(held)]
    assert out.pred.notna().all() and out.storm_id.nunique() == len(held)
    out.to_parquet(d_run / "pred.parquet", index=False)
    print(f"{name}: predicted {len(out)} pairs of {len(held)} storms", flush=True)


def collect(config, lead):
    parts = []
    for g in range(10):
        f = RUNS / f"{config}_L{lead}_g{g}/pred.parquet"
        if not f.exists():
            return None
        parts.append(pd.read_parquet(f))
    return pd.concat(parts, ignore_index=True)


def score(config, lead=12):
    lead = int(lead)
    lab = P.lab
    d_ref, hp = P.headline() if lead == 12 else (None, None)
    base_d, _, _ = lab.load(f"L{lead}")
    sc = lab.Scorer(base_d)
    key = base_d[["storm_id", "fips"]]
    vec = lambda q: key.merge(q, on=["storm_id", "fips"], how="left").pred.to_numpy()
    p = collect(config, lead)
    if p is None:
        print(f"{config} L{lead}: not all 10 groups done")
        return
    rows = []
    refs = {}
    ctl = "controlR" if config in ("county", "all") else "control"
    c = collect(ctl, lead)
    if c is not None and config != ctl:
        refs[f"vs {ctl}"] = vec(c)
    if config in ("all",) and collect("control", lead) is not None:
        refs["vs control (Anthony's land)"] = vec(collect("control", lead))
    if hp is not None:
        assert (d_ref.storm_id.values == base_d.storm_id.values).all()
        refs["vs saved final model"] = hp.stormsight.to_numpy()
    x = vec(p)
    r = {"config": config, "lead": lead, **sc.full(x)}
    for k, ref in refs.items():
        v = sc.versus(x, ref)
        r.update({f"{k}: {a}": b for a, b in v.items() if a in ("d_removed_w", "d_removed_w_lo", "d_removed_w_hi", "d_hit_w",
                                                                   "d_hit_w_lo", "d_hit_w_hi", "storms_better")})
        keep = v["d_removed_w_hi"] >= 0 and v["d_hit_w"] >= -1.0
        r[f"{k}: keep rule"] = "pass" if keep else "fail"
    rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(RES / f"{config}_L{lead}.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 50):
        print(out.T.to_string())
    return out


def rebuild(lead=12):
    """The original pipeline on this laptop's rebuilt pieces (reproduction check, not part of the joint training)."""
    src = RUNS / "rebuild"
    src.mkdir(parents=True, exist_ok=True)
    if not (src / "readings.parquet").exists():
        P.base_readings().to_parquet(src / "readings.parquet", index=False)
        pd.read_parquet(P.ROOT / "data/satellite/unet_features.parquet").to_parquet(src / "ufeat_hard.parquet", index=False)
    own, tracks = pipeline_outputs(src, lead)
    d, Z = P.table(own, P.land_from_tiles(pd.read_parquet(ANTHONY_LAND)), lead)
    pred = P.refit(d, Z, tracks, f"jt_rebuild_L{lead}")
    sc = P.lab.Scorer(d)
    d_ref, hp = P.headline()
    r = {**sc.full(pred), **{f"vs saved final: {a}": b for a, b in sc.versus(pred, hp.stormsight.to_numpy()).items()}}
    own_ref = d_ref[P.GEO + ["o_p34", "o_p50", "o_p64", "o_vmax_now"]]
    r["own_dist_km mean abs diff vs saved"] = float(np.abs(d.own_dist_km.to_numpy() - d_ref.own_dist_km.to_numpy()).mean())
    r["o_p34 mean abs diff vs saved"] = float(np.abs(d.o_p34.to_numpy() - d_ref.o_p34.to_numpy()).mean())
    d[["storm_id", "fips", "y"]].assign(pred=pred).to_parquet(src / "pred.parquet", index=False)
    (RES / "rebuild.json").write_text(json.dumps(r, indent=1, default=float))
    print(json.dumps({k: round(float(v), 3) for k, v in r.items()}, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "rebuild":
        rebuild(*sys.argv[2:])
    elif cmd == "run":
        run(sys.argv[2], int(sys.argv[3]), *sys.argv[4:])
    elif cmd == "score":
        score(*sys.argv[2:])
