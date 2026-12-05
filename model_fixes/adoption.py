"""PLAN section 4 adoption table: every fix at A 36 h, A 3 h, B 3 h, C 3 h (+ the leads where a fix passed elsewhere).
    .venv/bin/python model_fixes/adoption.py      -> results/adoption.csv"""
import pandas as pd

from common import HERE

R = HERE / "results"
pick = [  # (fix, point, file, label)
    ("1 density weights", "A36", "fix1", "A 36 h, p chosen"), ("1 density weights", "A3", "fix1", "A 3 h, p chosen"),
    ("1 density weights", "B3", "fix1", "B 3 h, p chosen"), ("1 density weights", "C3", "fix1", "C 3 h, p chosen"),
    ("2 one model for all leads", "A36", "fix2", "2a A 36 h"), ("2 one model for all leads", "A3", "fix2", "2a A 3 h"),
    ("2 one model for all leads", "B3", "fix2", "2b B 3 h"), ("2 one model for all leads", "C3", "fix2", "2 stacked C 3 h"),
    ("2 one model for all leads", "C12 (extra)", "fix2", "2 stacked C 12 h"),
    ("3 fill missing GEFS gusts", "A36", "fix3", "fix3 A 36 h, all storms"),
    ("3 fill missing GEFS gusts", "A3", "fix3", "fix3 A 3 h, all storms"),
    ("3 fill missing GEFS gusts", "B3", "fix3", "fix3 B 3 h, all storms"),
    ("3 fill missing GEFS gusts", "C3", "fix3", "fix3 C 3 h, all storms"),
    ("4 station winds (ASOS)", "B3", "fix4", "fix4 B 3 h"), ("4 station winds (ASOS)", "C3", "fix4", "fix4 C 3 h"),
    ("4 station winds (ASOS)", "C12 (extra)", "fix4", "fix4 C 12 h"),
]
rows = []
for fix, pt, f, lab in pick:
    d = pd.read_csv(R / f"{f}.csv")
    r = d[d.label.str.startswith(lab)].iloc[0]
    why = []
    if not r.d_removed_w_lo > 0:
        why.append("error-removed CI includes 0")
    if r.d_hit_w < -1:
        why.append("hit down > 1 pt")
    if not (r.d_removed_w_1619 > 0 and r.d_removed_w_2025 > 0):
        why.append("not positive in both halves")
    if "placebo_d_removed_w" in r and pd.notna(r.get("placebo_d_removed_w")) and r.placebo_d_removed_w >= 0.5 * r.d_removed_w:
        why.append("placebo keeps the gain")
    rows.append(dict(fix=fix, point=pt, hit_ref=r.ref_hit_w, hit_new=r.hit_w, d_hit_w=r.d_hit_w,
                     d_removed_w=r.d_removed_w, lo=r.d_removed_w_lo, hi=r.d_removed_w_hi,
                     half_1619=r.d_removed_w_1619, half_2025=r.d_removed_w_2025,
                     placebo=r.get("placebo_d_removed_w"), storms_better=r.storms_better_maew,
                     passes=not why, why="; ".join(why) or "passes"))
t = pd.DataFrame(rows)
t.to_csv(R / "adoption.csv", index=False)
print(t.round(1).to_string(index=False))
