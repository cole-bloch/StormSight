"""Weather across many playthroughs: the CLIP probe trained on 282 hand labels, applied to every preview frame of
28 videos, summarised per video and per player, plus a ranked search for storm frames.
Usage: python weather_many.py <clip_frames.npz> <info_dir> <clip_frames2.npz> <info_dir2> <sprites_dir2> <out_dir> <sheet_dir>"""
import json, re, sys
from pathlib import Path
import numpy as np, pandas as pd, torch, open_clip
from PIL import Image, ImageDraw
from sklearn.linear_model import LogisticRegression

A, YA, B, YB, SP, OUT, SH = np.load(sys.argv[1]), Path(sys.argv[2]), np.load(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5]), Path(sys.argv[6]), Path(sys.argv[7])
HERE = Path(__file__).parent; SH.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)

# probe trained on the hand labels (frames of the first two videos)
log = pd.read_csv(HERE / "leonida_weather_log.csv")
row = [int(np.flatnonzero(A["video"] == v)[np.argmin(np.abs(A["t"][A["video"] == v] - ts))]) for v, ts in zip(log.video, log.t_s)]
y = np.where(log.code.isin(list("ORF")), "X", log.code)
clf = LogisticRegression(C=10, max_iter=3000, class_weight="balanced").fit(A["emb"][row], y)

E = np.concatenate([A["emb"], B["emb"]]); vid = np.concatenate([A["video"], B["video"]]); t = np.concatenate([A["t"], B["t"]])
idx = np.concatenate([A["idx"], B["idx"]])
pr = clf.predict_proba(E); pred = clf.classes_[pr.argmax(1)]
d = pd.DataFrame({"video": vid, "t_s": t.round(1), "idx": idx, "pred": pred, "conf": pr.max(1).round(3)})

meta = {}
for p in [*YA.glob("*.json"), *YB.glob("*.json")]:
    try: j = json.load(open(p))
    except Exception: continue
    if j["id"] in set(vid):
        meta[j["id"]] = {"channel": j["channel"], "upload_date": j.get("upload_date"), "title": j["title"], "hours": j["duration"] / 3600,
                         "kind": "free roam" if re.search(r"free.?roam|open world|driving", j["title"], re.I) else "story"}
d["channel"] = d.video.map(lambda v: meta[v]["channel"]); d["kind"] = d.video.map(lambda v: meta[v]["kind"])

def clear(g):
    g = g[g.pred.isin(["C", "X"])]
    return pd.Series({"n_day": len(g), "clear": (g.pred == "C").mean() if len(g) else np.nan})
pv = d.groupby("video").apply(clear, include_groups=False)
pv["n"] = d.groupby("video").size(); pv["night"] = d.groupby("video").pred.apply(lambda s: (s == "N").mean()); pv["indoor"] = d.groupby("video").pred.apply(lambda s: (s == "I").mean())
for k in ("channel", "upload_date", "kind", "hours"): pv[k] = [meta[v][k] for v in pv.index]
pv = pv.sort_values(["kind", "channel", "upload_date"])
pv.to_csv(OUT / "weather_many_videos.csv")
pd.set_option("display.width", 220); print(pv.round(3).to_string())

pc = d.groupby("channel").apply(clear, include_groups=False)
pc["hours"] = d.groupby("channel").size() / 360
print(pc.round(3).sort_values("clear").to_string())
day = d[d.pred.isin(["C", "X"])]
ch = pc.index.to_numpy(); boot = []
for _ in range(5000):                                   # cluster bootstrap: resample players, keep all their frames
    s = pc.loc[rng.choice(ch, len(ch))]
    boot.append((s.clear * s.n_day).sum() / s.n_day.sum())
res = {"n_videos": int(d.video.nunique()), "n_players": int(len(pc)), "hours": float(len(d) / 360), "n_frames": int(len(d)),
       "n_daylight": int(len(day)), "clear_share_pooled": float((day.pred == "C").mean()),
       "clear_share_ci95_players": [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))],
       "clear_share_mean_of_players": float(pc.clear.mean()), "clear_share_player_range": [float(pc.clear.min()), float(pc.clear.max())],
       "by_kind": {k: {"hours": float(len(g) / 360), "n_daylight": int(g.pred.isin(["C", "X"]).sum()),
                       "clear": float((g[g.pred.isin(["C", "X"])].pred == "C").mean()), "night": float((g.pred == "N").mean()),
                       "indoor": float((g.pred == "I").mean())} for k, g in d.groupby("kind")},
       "class_share": d.pred.value_counts(normalize=True).round(4).to_dict()}

# ---- stuck weather? share of each daylight hour-block that is clear: all-or-nothing blocks mean weather rarely changes
d["block"] = (d.t_s // 3600).astype(int)
blk = d[d.pred.isin(["C", "X"])].groupby(["video", "block"]).pred.agg(n="size", clear=lambda s: (s == "C").mean())
blk = blk[blk.n >= 60]                                   # at least 10 minutes of daylight in the hour
res["hour_blocks"] = {"n": int(len(blk)), "share_ge90_clear": float((blk.clear >= .9).mean()), "share_le10_clear": float((blk.clear <= .1).mean()),
                      "share_mixed_25_75": float(blk.clear.between(.25, .75).mean()), "sd_between_blocks": float(blk.clear.std())}
blk.reset_index().to_csv(OUT / "weather_many_blocks.csv", index=False)

# ---- storm hunt: zero-shot text prompts, ranked
model, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k"); tok = open_clip.get_tokenizer("ViT-B-32")
POS = ["a video game screenshot of a hurricane with palm trees bending in violent wind", "a video game screenshot of a thunderstorm with lightning in a dark sky",
       "a video game screenshot of heavy rain pouring on a street", "a video game screenshot of dark storm clouds over the ocean",
       "a video game screenshot of a flooded street", "a video game screenshot of thick fog outdoors"]
NEG = ["a video game screenshot outdoors on a sunny day", "a video game screenshot of an indoor room", "a video game screenshot of a city at night",
       "a game menu or map screen", "a close-up of a video game character", "a video game screenshot outdoors on a cloudy day"]
with torch.no_grad():
    T = torch.nn.functional.normalize(model.encode_text(tok(POS + NEG)), dim=-1).numpy()
S = E @ T.T
marg = S[:, :len(POS)] - S[:, len(POS):].max(1, keepdims=True)
d["storm_margin"] = marg.max(1); d["storm_prompt"] = marg.argmax(1)
res["storm_candidates_margin_gt0"] = int((d.storm_margin > 0).sum())
res["storm_candidates_by_prompt"] = {POS[k][28:]: int(((d.storm_margin > 0) & (d.storm_prompt == k)).sum()) for k in range(len(POS))}
top = d.sort_values("storm_margin", ascending=False)
picks, seen = [], {}
for r in top.itertuples():                               # at most one pick per 5 minutes of a video
    key = (r.video, int(r.t_s // 300))
    if key in seen: continue
    seen[key] = 1; picks.append(r)
    if len(picks) == 120: break
info = {p.stem: json.load(open(p)) for p in [*YA.glob("*.json"), *YB.glob("*.json")] if p.stem in set(vid)}
def tile(v, i):
    sb = next(f for f in info[v]["formats"] if f["format_id"] == "sb0"); W, H, R, C = sb["width"], sb["height"], sb["rows"], sb["columns"]
    k, j = divmod(int(i), R * C)
    for base in (SP, SP.parent / "ytsprites"):
        p = base / f"{v}_{k:04d}.jpg"
        if p.exists():
            return Image.open(p).convert("RGB").crop(((j % C) * W, (j // C) * H, (j % C + 1) * W, (j // C + 1) * H)).resize((320, 180))
for s in range(0, len(picks), 20):
    sheet = Image.new("RGB", (5 * 320, 4 * 180), "black"); dr = ImageDraw.Draw(sheet)
    for q, r in enumerate(picks[s:s + 20]):
        x, yy = (q % 5) * 320, (q // 5) * 180; sheet.paste(tile(r.video, r.idx), (x, yy))
        dr.rectangle((x, yy, x + 200, yy + 14), fill="black")
        dr.text((x + 3, yy + 1), f"{s+q:03d} {r.video[:6]} {int(r.t_s)//3600}:{int(r.t_s)%3600//60:02d} p{r.storm_prompt} {r.storm_margin:.3f}", fill="white")
    sheet.save(SH / f"storm_{s//20:02d}.jpg", quality=88)
pd.DataFrame([{"rank": i, "video": r.video, "t_s": r.t_s, "prompt": POS[r.storm_prompt], "margin": r.storm_margin, "channel": r.channel, "kind": r.kind} for i, r in enumerate(picks)]).to_csv(OUT / "storm_candidates.csv", index=False)
d.drop(columns=["block"]).to_parquet(OUT / "weather_many_frames.parquet", index=False)
json.dump(res, open(OUT / "weather_many.json", "w"), indent=1); print(json.dumps(res, indent=1))
