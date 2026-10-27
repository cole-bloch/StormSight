"""Prototype: Black Marble (VNP46A2) light-loss outage label vs. EAGLE-I peak_frac, per county."""
import json, sys, warnings
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, ee
from scipy.stats import spearmanr, pearsonr

warnings.filterwarnings("ignore")
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
import outage_pipeline as op

ee.Initialize(project="cole-stat4243")
OUT = op.PROC / "ntl_proto_v2"
OUT.mkdir(exist_ok=True)

LIT = 5.0          # nW/cm2/sr: baseline radiance for a pixel to count as "lit"
DARK = 0.5         # post-storm radiance below 50% of baseline = dark
MIN_VALID = 0.5    # a night counts for a county only if >=50% of its baseline light is observed clear

hurdat, _ = op.parse_hurdat2(op.latest_hurdat2())
counties = op.load_counties(); fixes = op.track_fixes(hurdat)
storms = op.select_storms(fixes, counties, range(2016, 2026))
pairs = op.build_pairs(storms, fixes, counties, min_kt=34)

# EAGLE-I labels via the shared pipeline (scans are cached)
files = op.eaglei_files()
den, _ = op.load_denominators()
rows, seen, rng = [], {}, {}
for y in sorted(set(storms.year)):
    ys, yp = storms[storms.year == y], pairs[pairs.year == y]
    r, meta = op.scan_eaglei(y, files[y], set(yp.fips), list(zip(ys.win_start, ys.win_end)))
    rows.append(r); seen[y] = set(meta["fips_seen"]); rng[y] = (meta["first_time"], meta["last_time"])
lab = op.build_labels(pairs, pd.concat(rows), seen, rng, den)
lab = lab[lab.label_status.isin(["observed", "likely_zero"])]

COL = ee.ImageCollection("NASA/VIIRS/002/VNP46A2")

def good(img):
    ntl = img.select("DNB_BRDF_Corrected_NTL")
    # highest-quality retrievals only, and VIIRS cloud mask bits 6-7 = confident/probably clear
    clear = img.select("QF_Cloud_Mask").rightShift(6).bitwiseAnd(3).lte(1)
    ok = img.select("Mandatory_Quality_Flag").eq(0).And(clear)
    return ee.Image(ntl.updateMask(ok).rename("ntl").copyProperties(img, ["system:time_start"]))

def ntl_storm(sid):
    out = OUT / f"{sid}.parquet"
    if out.exists():
        return pd.read_parquet(out)
    s = storms.loc[sid]
    L = s.landfall_time.normalize()
    geo = counties[counties.fips.isin(lab.loc[lab.storm_id == sid, "fips"])].to_crs("EPSG:4326")
    geo = geo.assign(geometry=geo.geometry.simplify(0.01))[["fips", "geometry"]]
    fc = ee.FeatureCollection(json.loads(geo.to_json()))
    base = COL.filterDate((L - pd.Timedelta(days=45)).strftime("%Y-%m-%d"),
                          (L - pd.Timedelta(days=3)).strftime("%Y-%m-%d")).map(good).median()
    lit = base.gte(LIT)
    w = base.updateMask(lit)                                   # brightness weight, lit pixels only
    lit_total = w.rename("w_lit")
    recs = []
    for d in list(range(-12, -7)) + list(range(0, 5)):    # 5 control nights before, 5 nights after
        day = L + pd.Timedelta(days=d)
        night = COL.filterDate(day.strftime("%Y-%m-%d"), (day + pd.Timedelta(days=1)).strftime("%Y-%m-%d"))
        if night.size().getInfo() == 0:
            continue
        n = good(night.first())
        valid = n.mask().And(lit)
        dark = n.divide(base).lt(DARK).And(valid)
        stack = (w.updateMask(valid).rename("w_valid")
                 .addBands(w.updateMask(dark).rename("w_dark"))
                 .addBands(lit_total))
        res = stack.unmask(0).reduceRegions(collection=fc, reducer=ee.Reducer.sum(), scale=500, tileScale=4).getInfo()
        df = pd.DataFrame([f["properties"] for f in res["features"]])
        df["day"] = d
        recs.append(df)
    df = pd.concat(recs, ignore_index=True)
    df["valid_share"] = df.w_valid / df.w_lit.replace(0, np.nan)
    df["dark_frac"] = df.w_dark / df.w_valid.replace(0, np.nan)
    ok = df[df.valid_share >= MIN_VALID]
    post, ctrl = ok[ok.day >= 0], ok[ok.day < 0]
    agg = (post.sort_values("dark_frac", ascending=False).groupby("fips").first()[["dark_frac", "day", "valid_share"]]
             .rename(columns={"dark_frac": "ntl_post_dark", "day": "ntl_peak_day"}))
    agg["ntl_ctrl_dark"] = ctrl.groupby("fips").dark_frac.max()
    agg["ntl_peak_dark"] = (agg.ntl_post_dark - agg.ntl_ctrl_dark.fillna(agg.ntl_ctrl_dark.median())).clip(lower=0)
    agg["n_clear_nights"] = post.groupby("fips").size()
    allf = pd.DataFrame({"fips": geo.fips}).merge(agg.reset_index(), on="fips", how="left")
    allf["storm_id"] = sid
    allf.to_parquet(out, index=False)
    return allf

TEST = ["Ian", "Michael", "Laura", "Ida", "Helene", "Milton", "Isaias", "Zeta",
        "Elsa", "Fay", "Fred", "Henri", "Claudette", "Alberto"]
sids = [sid for sid in storms.index if storms.loc[sid, "name"] in TEST and storms.loc[sid, "year"] >= 2017]
with ThreadPoolExecutor(max_workers=7) as ex:
    ntl = pd.concat(list(ex.map(ntl_storm, sids)), ignore_index=True)

m = ntl.merge(lab[["storm_id", "fips", "name", "year", "landfall_vmax_kt", "peak_frac"]], on=["storm_id", "fips"])
m["peak_frac"] = m.peak_frac.clip(0, 1)
m.to_parquet(OUT / "ntl_vs_eaglei.parquet", index=False)

def stats(g):
    g2 = g.dropna(subset=["ntl_peak_dark"])
    r = spearmanr(g2.peak_frac, g2.ntl_peak_dark).statistic if len(g2) >= 5 else np.nan
    return pd.Series({"counties": len(g), "with_clear_night": len(g2), "coverage": len(g2) / len(g),
                      "spearman": r, "eaglei_median": g.peak_frac.median(), "ntl_median": g2.ntl_peak_dark.median(),
                      "eaglei_gt20": int((g.peak_frac > .2).sum()), "ntl_gt20": int((g2.ntl_peak_dark > .2).sum())})

per = m.groupby(["name", "year", "landfall_vmax_kt"]).apply(stats, include_groups=False).sort_values("landfall_vmax_kt", ascending=False)
print(per.round(3).to_string())
a = m.dropna(subset=["ntl_peak_dark"])
print(f"\nALL: {len(a)}/{len(m)} pairs with a clear night; Spearman {spearmanr(a.peak_frac, a.ntl_peak_dark).statistic:.3f}, "
      f"Pearson {pearsonr(a.peak_frac, a.ntl_peak_dark).statistic:.3f}")
hu, ts = a[a.landfall_vmax_kt >= 64], a[a.landfall_vmax_kt < 64]
print(f"hurricanes: Spearman {spearmanr(hu.peak_frac, hu.ntl_peak_dark).statistic:.3f} (n={len(hu)}); "
      f"tropical storms: Spearman {spearmanr(ts.peak_frac, ts.ntl_peak_dark).statistic:.3f} (n={len(ts)})")
sev = a.peak_frac > .2
print(f"detect EAGLE-I severe (>20%) with NTL dark>20%: recall {(a.ntl_peak_dark[sev] > .2).mean():.2f}, "
      f"precision {(a.peak_frac[a.ntl_peak_dark > .2] > .2).mean():.2f}")
print(f"control-night false-dark rate: median {a.ntl_ctrl_dark.median():.3f}; post-storm raw dark median {a.ntl_post_dark.median():.3f}")
lee = m[(m.fips == "12071") & (m.name == "Ian")]
print("Lee County / Ian:", lee[["peak_frac", "ntl_post_dark", "ntl_ctrl_dark", "ntl_peak_dark", "ntl_peak_day"]].round(3).to_dict("records"))
print("peak night distribution (days after landfall):\n" + a.ntl_peak_day.value_counts().sort_index().to_string())
