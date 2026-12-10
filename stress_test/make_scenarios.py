"""Build the stress-test file: made-up storms given to the final outage model, to find where it behaves and where it breaks.

    .venv/bin/python stress_test/make_scenarios.py          -> stress_test/scenarios.csv

Every row is one county in one made-up situation, with all 64 inputs of the final outage model filled in (column
names exactly as the model uses them). The county's own inputs (size, utilities, outage history, terrain, county U-Net
land measures, soil) are real; the storm inputs are made up by the test. Ten tests:

    T1  calm day                 no storm at all                             -> should be ~0 outages
    T2  absurd wind              up to 10,000 mph, direct hit                -> should be ~100%
    T3  category ladder          tropical depression ... Cat 5 ... 230 mph   -> should rise with category
    T4  distance ladder          Cat 3 passing 0 ... 1,000 km away           -> should fall with distance
    T5  right vs left side       Cat 3 passing 60 km on either side          -> right side should be worse
    T6  slow vs fast storm       Cat 2 at 5 ... 60 km/h                      -> slow (longer winds) should be worse
    T7  conflicting inputs       gust forecast and storm path disagree       -> which one does the model believe?
    T8  fragile vs sturdy county same Cat 2, county traits swapped           -> trees, bad history, wet soil worse
    T9  real storm scaled        Michael 2018 x0.5 ... x2                    -> should rise with strength
    T10 broken inputs            missing and impossible values               -> no crash, sensible fallback

Storm inputs are made consistent with each other by a small storm generator fitted on the 10,567 real storm-county
pairs: county gust forecast from storm wind and distance, hours of strong gusts from the gust and forward speed, wind
chances from the distance, wind radii and a path spread. Each county row keeps the storm it was taken from
(template_storm); run_stress.py trains the model without that storm, so the model has never seen the county's real
outcome in that storm.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TABLE = pd.read_parquet(ROOT / "followup/data/table.parquet")
Z = (ROOT / "followup/data/Z.txt").read_text().split()

NHC = ["rc_vmax_now_kt", "rc_pmin_now_mb", "rc_lead_h", "rc_notice_h", "rc_p34", "rc_p50", "rc_p64"]
NOW, CHANCE = ["o_vmax_now", "o_mslp_now"], ["o_p34", "o_p50", "o_p64", "o_spread_km"]
LAND = [f"land_u_{c}" for c in ("tree_frac", "tree_h", "tall_frac", "built_frac", "built_near_tree", "built_near_tall",
                                "trees_near_built", "water_frac", "crop_frac")]
G = ["g_dist_km", "g_signed_km", "g_speed_kmh", "g_vmax_near", "g_track_vmax"]   # storm path (the model's names)
G_FC = ["rc_dist_km", "rc_signed_dist_km", "rc_speed_kmh", "rc_vmax_near_kt", "rc_track_vmax_kt"]  # = our own path in the table
GE = ["ge_gust_max", "ge_gust_max9", "ge_h15", "ge_h20", "ge_h25", "ge_t_max"]
HIST = ["h_days_01", "h_days_1", "h_days_5", "h_p99", "h_max", "h_mean", "h2_evt_mean", "h2_evt_max", "h2_evt_rel",
        "h2_quiet_mean", "h2_corr", "h2_persist", "h2_mean_1y", "h2_recent90", "h2_mean_all", "h2_ndays"]
INPUTS = [c for c in Z if c not in NHC] + NOW + CHANCE + LAND + G
STORM_INPUTS = GE + NOW + CHANCE + G
assert len(INPUTS) == 64

KT_PER_MPH, MS_PER_MPH = 1 / 1.15078, 0.44704
PANEL_STORMS = {"AL092024": "Helene 2024", "AL092021": "Ida 2021"}
SCALE_STORM = ("AL142018", "Michael 2018")
STATE = {"01": "AL", "05": "AR", "09": "CT", "10": "DE", "11": "DC", "12": "FL", "13": "GA", "17": "IL", "18": "IN",
         "19": "IA", "21": "KY", "22": "LA", "23": "ME", "24": "MD", "25": "MA", "26": "MI", "28": "MS", "29": "MO",
         "33": "NH", "34": "NJ", "36": "NY", "37": "NC", "39": "OH", "40": "OK", "42": "PA", "44": "RI", "45": "SC",
         "47": "TN", "48": "TX", "50": "VT", "51": "VA", "54": "WV"}


# ---------------------------------------------------------------- storm generator (fitted on the real pairs)

def _gust(X, a, b, L):
    V, r = X
    return a + b * V * np.exp(-r / L)


def _hours(X, D, p, q):
    g, s, k = X
    return D * (30 / s) ** q * np.clip(1 - k / g, 0, None) ** p


GUST_P, _ = curve_fit(_gust, (TABLE.vmax_kt_near.to_numpy(), TABLE.dist_km.to_numpy()), TABLE.ge_gust_max.to_numpy(),
                      p0=(8, 0.24, 200))
_g = np.tile(TABLE.ge_gust_max.to_numpy(), 3)
_s = np.tile(TABLE.speed_kmh.to_numpy(), 3)
_k = np.repeat([15.0, 20.0, 25.0], len(TABLE))
_h = np.concatenate([TABLE.ge_h15, TABLE.ge_h20, TABLE.ge_h25])
HOURS_P, _ = curve_fit(_hours, (_g, _s, _k), _h, p0=(55, 1.5, 0.5), bounds=([1, 0.3, 0], [500, 5, 2]))
GUST9 = float((TABLE.ge_gust_max9 / TABLE.ge_gust_max).median())
SPREAD = 70.0          # km, spread of the simulated paths at a 12 h forecast (the model's o_spread_km)


def gust_ms(V, r):
    """County peak gust forecast (m/s) for a storm of V kt passing r km away (fitted: real GEFS gusts)."""
    return float(_gust((V, r), *GUST_P))


def hours(g, speed, k):
    """Hours with gusts >= k m/s: longer for a stronger gust and a slower storm; 3-hourly steps, at most 120 h."""
    return float(min(120, 3 * np.round(_hours((g, speed, k), *HOURS_P) / 3)))


def radius_km(V, k):
    """Typical 34 / 50 / 64 kt wind radius (km) of a storm with peak wind V kt."""
    if V < k:
        return 0.0
    return {34: min(400, 60 + 1.2 * V), 50: min(250, 40 + 0.8 * (V - 50)), 64: min(150, 25 + 0.5 * (V - 64))}[k]


def chance(V, r, k):
    """Share of simulated paths (path error ~ normal, SPREAD km) that put the county inside the k kt radius."""
    R = radius_km(V, k)
    return 0.0 if R == 0 else float(norm.cdf((R - r) / SPREAD) - norm.cdf((-R - r) / SPREAD))


def pressure(V):
    """Central pressure (mb) that goes with peak wind V kt (standard wind-pressure relation)."""
    return float(np.clip(1010 - (max(V, 0) / 6.7) ** (1 / 0.644), 870, 1012))


def storm(V, r, side=1, speed=20.0, gust=None, t_max=24):
    """All 21 storm inputs for a storm of V kt passing r km from the county (side +1 = county right of the track)."""
    g = gust_ms(V, r) if gust is None else gust
    return {"ge_gust_max": g, "ge_gust_max9": GUST9 * g, "ge_h15": hours(g, speed, 15), "ge_h20": hours(g, speed, 20),
            "ge_h25": hours(g, speed, 25), "ge_t_max": t_max,
            "o_vmax_now": V, "o_mslp_now": pressure(V),
            "o_p34": chance(V, r, 34), "o_p50": chance(V, r, 50), "o_p64": chance(V, r, 64), "o_spread_km": SPREAD,
            "g_dist_km": r, "g_signed_km": side * r, "g_speed_kmh": speed, "g_vmax_near": V, "g_track_vmax": V}


CAT = {"tropical depression (35 mph)": 30, "tropical storm (50 mph)": 45, "Cat 1 (80 mph)": 70, "Cat 2 (105 mph)": 90,
       "Cat 3 (120 mph)": 105, "Cat 4 (145 mph)": 125, "Cat 5 (175 mph)": 150, "beyond any record (230 mph)": 200}


# ---------------------------------------------------------------- what really happened in similar real situations

VB, DB = [34, 50, 64, 83, 96, 113, 160], [-1, 25, 50, 100, 150, 200, 300]
_cell = TABLE.assign(vb=pd.cut(TABLE.vmax_kt_near, VB), db=pd.cut(TABLE.dist_km, DB))
REAL = _cell.groupby(["vb", "db"], observed=False).y.agg(["median", "size"])


def real_similar(V, r):
    """Median real outage share of the real pairs with similar storm wind near the county and distance to the true
    track (NaN when fewer than 5 real pairs are that close, or the storm is outside anything in the data)."""
    if not (VB[0] < V <= VB[-1] and DB[0] < r <= DB[-1]):
        return np.nan, 0
    m, n = REAL.loc[(pd.cut([V], VB)[0], pd.cut([r], DB)[0])]
    return (float(m), int(n)) if n >= 5 else (np.nan, int(n))


# ---------------------------------------------------------------- counties

def panel(sid, n=10):
    """n real counties of one storm spread from sturdy (city, few trees, reliable) to fragile (rural, forested, outage-prone)."""
    g = TABLE[TABLE.storm_id == sid].copy()
    z = lambda c: (g[c] - g[c].mean()) / g[c].std()
    g["fragility"] = z("land_u_tree_frac") + z("h2_evt_mean") - z("log_pop_density")
    g = g.sort_values("fragility").reset_index(drop=True)
    return g.iloc[np.round(np.linspace(0, len(g) - 1, n)).astype(int)]


def base_rows(g):
    """The template rows' inputs: real county inputs and real storm inputs (our own single forecast path in G)."""
    out = g[[c for c in INPUTS if c not in G]].copy()
    out[G] = g[G_FC].to_numpy()
    meta = pd.DataFrame({"template_storm": g.storm_id.values, "template_storm_name": g.storm_id.map(STORMNAME).values,
                         "fips": g.fips.values, "state": g.fips.str[:2].map(STATE).values,
                         "customers": np.round(10 ** g.log_customers.to_numpy()), "density_per_km2": g.pop_density_per_km2.values,
                         "county_ordinary_day": g.h_mean.values, "county_bad_ordinary_day": g.h_p99.values,
                         "actual_in_template_storm": g.y.values}, index=g.index)
    return meta.join(out)


STORMNAME = {**PANEL_STORMS, SCALE_STORM[0]: SCALE_STORM[1]}
PANEL = pd.concat([panel(s) for s in PANEL_STORMS], ignore_index=True)
PANEL_BASE = base_rows(PANEL).reset_index(drop=True)


def donor(block, col, q):
    """Inputs of one real county (the one at quantile q of `col` among all real pairs), to swap a whole block at once."""
    t = TABLE.sort_values(col).reset_index(drop=True)
    return t.loc[int(q * (len(t) - 1)), block]


ROWS = []


def add(test, name, variant, step, over, base=None, expect=None, physical=None):
    """Add the panel (or `base`) once, with the inputs in `over` replaced. physical = (V, r) for the real-similar lookup."""
    b = (PANEL_BASE if base is None else base).copy()
    for k, v in over.items():
        b[k] = v
    b.insert(0, "step", step)
    b.insert(0, "variant", variant)
    b.insert(0, "test_name", name)
    b.insert(0, "test", test)
    m, n = real_similar(*physical) if physical else (np.nan, 0)
    b["real_similar_median"], b["real_similar_n"] = m, n
    b["expect"] = expect or ""
    ROWS.append(b)


# ---------------------------------------------------------------- the ten tests

def build():
    # T1 calm day: no storm anywhere near
    n1 = "calm day (no storm)"
    add("T1", n1, "dead calm: 11 mph gusts, no storm within 2,000 km", 1, storm(25, 2000, gust=5.0),
        expect="about the county's ordinary-day level; under 1%")
    add("T1", n1, "ordinary breezy day: 27 mph gusts, no storm within 2,000 km", 2,
        storm(25, 2000, gust=12.0), expect="about the county's ordinary-day level; under 1%")

    # T2 absurd wind: direct hit, beyond anything physical
    n2 = "absurd wind (direct hit)"
    add("T2", n2, "Cat 5, 160 mph (about the strongest in the data)", 1, storm(140, 0), physical=(140, 0),
        expect="very high; most customers out")
    for i, mph in enumerate((300, 1000, 10000), 2):
        V = mph * KT_PER_MPH
        over = {**storm(V, 0, gust=mph * MS_PER_MPH), "ge_h15": 48.0, "ge_h20": 48.0, "ge_h25": 48.0,
                "o_mslp_now": 500.0 if mph > 300 else 850.0, "o_p34": 1.0, "o_p50": 1.0, "o_p64": 1.0}
        add("T2", n2, f"{mph:,} mph winds, direct hit", i, over, expect="~100% out")

    # T3 category ladder: direct hit (15 km, right side), 20 km/h
    for i, (lab, V) in enumerate(CAT.items(), 1):
        add("T3", "category ladder (direct hit, 15 km right of track)", lab, i, storm(V, 15), physical=(V, 15),
            expect="rises with category")

    # T4 distance ladder: Cat 3, right side
    for i, r in enumerate((0, 25, 50, 100, 150, 200, 300, 500, 1000), 1):
        add("T4", "distance ladder (Cat 3, 120 mph)", f"track {r:,} km away", i, storm(105, r), physical=(105, r),
            expect="falls with distance; ~ordinary day beyond 300 km")

    # T5 right vs left side: Cat 3 at 60 km
    n5 = "right vs left of the track (Cat 3, 60 km)"
    g60 = gust_ms(105, 60)
    add("T5", n5, "right side (stronger winds, as in reality)", 1, storm(105, 60, side=1, gust=1.15 * g60), physical=(105, 60),
        expect="right side worse")
    add("T5", n5, "left side (weaker winds, as in reality)", 2, storm(105, 60, side=-1, gust=0.85 * g60), physical=(105, 60),
        expect="left side less bad")
    add("T5", n5, "right side, same gust as left (only the side input differs)", 3, storm(105, 60, side=1, gust=g60))
    add("T5", n5, "left side, same gust as right (only the side input differs)", 4, storm(105, 60, side=-1, gust=g60))

    # T6 slow vs fast: Cat 2 at 30 km; slower = more hours of strong wind
    for i, s in enumerate((5, 10, 20, 35, 60), 1):
        add("T6", "slow vs fast storm (Cat 2, 30 km)", f"moving {s} km/h ({s / 1.609:.0f} mph)", i, storm(90, 30, speed=s),
            physical=(90, 30), expect="slower is worse (longer strong winds); no rain input, so flooding is invisible")

    # T7 conflicting inputs: gust forecast vs our storm path
    n7 = "conflicting inputs (gust forecast vs storm path)"
    hit, calm = storm(125, 0), storm(25, 2000, gust=12.0)
    add("T7", n7, "both agree: Cat 4 direct hit", 1, hit, physical=(125, 0), expect="reference: full hit")
    add("T7", n7, "gust forecast says Cat 4 hit, path says no storm", 2, {**calm, **{k: hit[k] for k in GE}},
        expect="diagnostic: how much the gust forecast alone carries")
    add("T7", n7, "path says Cat 4 hit, gust forecast says breezy day", 3, {**hit, **{k: calm[k] for k in GE}},
        expect="diagnostic: how much our storm path alone carries")
    add("T7", n7, "both agree: no storm", 4, calm, expect="reference: calm")

    # T8 fragile vs sturdy: the same Cat 2 at 40 km; one county trait swapped at a time (whole block from a real county)
    n8 = "fragile vs sturdy county (same Cat 2, 40 km)"
    cat2 = storm(90, 40)
    t_lo = TABLE[TABLE.land_u_water_frac < 0.1]
    forest = t_lo.sort_values("land_u_tree_frac").iloc[int(0.95 * (len(t_lo) - 1))][LAND].to_dict()
    bare = t_lo.sort_values("land_u_tree_frac").iloc[int(0.05 * (len(t_lo) - 1))][LAND].to_dict()
    add("T8", n8, "county as it is", 1, cat2, physical=(90, 40), expect="reference")
    add("T8", n8, "land swapped for a heavily forested county (95th pct trees)", 2, {**cat2, **forest}, expect="worse than bare")
    add("T8", n8, "land swapped for a nearly treeless county (5th pct trees)", 3, {**cat2, **bare}, expect="less bad than forested")
    add("T8", n8, "outage history swapped for an outage-prone county (95th pct)", 4,
        {**cat2, **donor(HIST, "h2_evt_mean", 0.95).to_dict()}, expect="worse than reliable")
    add("T8", n8, "outage history swapped for a very reliable county (5th pct)", 5,
        {**cat2, **donor(HIST, "h2_evt_mean", 0.05).to_dict()}, expect="less bad than outage-prone")
    add("T8", n8, "soaked ground (soil moisture 95)", 6, {**cat2, "fc_soil_moisture": 95.0}, expect="worse than dry")
    add("T8", n8, "dry ground (soil moisture 5)", 7, {**cat2, "fc_soil_moisture": 5.0}, expect="less bad than soaked")

    # T9 a real storm scaled: every county of Michael 2018, our real forecast inputs, wind scaled by k
    sid, nm = SCALE_STORM
    g = TABLE[TABLE.storm_id == sid]
    mb = base_rows(g).reset_index(drop=True)
    n9 = f"real storm scaled ({nm}, all {len(g)} counties)"
    add("T9", n9, "x1: real inputs (replay)", 3, {}, base=mb, expect="close to what really happened")
    for step, k in ((1, 0.5), (2, 0.75), (4, 1.0), (5, 1.25), (6, 1.5), (7, 2.0)):
        b = mb.copy()
        V, r, s, gu = b.g_vmax_near * k, b.g_dist_km.to_numpy(), b.g_speed_kmh.fillna(20).to_numpy(), b.ge_gust_max * k
        over = {"ge_gust_max": gu, "ge_gust_max9": b.ge_gust_max9 * k, "g_vmax_near": V, "g_track_vmax": b.g_track_vmax * k,
                "o_vmax_now": b.o_vmax_now * k, "o_mslp_now": [pressure(v) for v in b.o_vmax_now * k]}
        for h in (15, 20, 25):
            over[f"ge_h{h}"] = [hours(a, c, h) for a, c in zip(gu, s)]
        for h in (34, 50, 64):
            over[f"o_p{h}"] = [chance(v, d, h) for v, d in zip(V, r)]
        if k == 1.0:          # the generator's own check: real wind, only hours and chances rebuilt
            over = {c: over[c] for c in ("ge_h15", "ge_h20", "ge_h25", "o_p34", "o_p50", "o_p64")}
        lab = "x1: real wind, hours and chances rebuilt by the generator" if k == 1.0 else f"x{k:g} wind"
        add("T9", n9, lab, step, over, base=b, expect="rises with k")

    # T10 broken inputs: missing and impossible values on a Cat 3 at 30 km
    n10 = "broken inputs (Cat 3, 30 km)"
    c3 = storm(105, 30)
    add("T10", n10, "all inputs fine (reference)", 1, c3, physical=(105, 30), expect="reference")
    add("T10", n10, "gust forecast missing", 2, {**c3, **{k: np.nan for k in GE}}, expect="no crash; between calm and the reference")
    add("T10", n10, "storm path and wind chances missing", 3, {**c3, **{k: np.nan for k in G + NOW + CHANCE}},
        expect="no crash; between calm and the reference")
    add("T10", n10, "every storm input missing", 4, {k: np.nan for k in STORM_INPUTS}, expect="no crash; a middle value")
    add("T10", n10, "impossible values (gust -30 m/s, chances 2.0, distance -500 km, speed 0)", 5,
        {**c3, "ge_gust_max": -30.0, "ge_gust_max9": -30.0, "o_p34": 2.0, "o_p50": 2.0, "o_p64": 2.0, "g_dist_km": -500.0,
         "g_signed_km": -500.0, "g_speed_kmh": 0.0}, expect="no crash; output still between 0 and 100%")
    add("T10", n10, "soil moisture missing", 6, {**c3, "fc_soil_moisture": np.nan}, expect="close to the reference")


if __name__ == "__main__":
    build()
    S = pd.concat(ROWS, ignore_index=True)
    meta = ["test", "test_name", "variant", "step", "template_storm", "template_storm_name", "fips", "state", "customers",
            "density_per_km2", "county_ordinary_day", "county_bad_ordinary_day", "actual_in_template_storm",
            "real_similar_median", "real_similar_n", "expect"]
    S = S[meta + INPUTS]
    S.loc[S.test != "T9", "actual_in_template_storm"] = np.nan        # only meaningful for the replay of a real storm
    S.loc[(S.test == "T9") & ~S.variant.str.startswith("x1: real inputs"), "actual_in_template_storm"] = np.nan
    S.insert(0, "row_id", np.arange(len(S)))
    S.to_csv(HERE / "scenarios.csv", index=False, float_format="%.6g")
    print(f"generator: gust = {GUST_P[0]:.2f} + {GUST_P[1]:.3f} * V * exp(-r / {GUST_P[2]:.0f} km);  "
          f"hours = {HOURS_P[0]:.0f} * (30 / speed)^{HOURS_P[2]:.2f} * (1 - k / gust)^{HOURS_P[1]:.2f};  gust9 = {GUST9:.3f} * gust")
    print(S.groupby(["test", "test_name"], sort=False).agg(variants=("variant", "nunique"), rows=("row_id", "size")))
    print(f"{len(S)} rows, {len(INPUTS)} model inputs -> {HERE / 'scenarios.csv'}")
