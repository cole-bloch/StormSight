"""Rank frames by similarity to one text prompt (relative to non-storm prompts) and write contact sheets for review.
Usage: python storm_hunt.py <clip_frames.npz> <info_dir> <sprites> <clip_frames2.npz> <info_dir2> <sprites2> <sheet_dir> <n>"""
import json, sys
from pathlib import Path
import numpy as np, torch, open_clip
from PIL import Image, ImageDraw
A, B = np.load(sys.argv[1]), np.load(sys.argv[4]); SH = Path(sys.argv[7]); N = int(sys.argv[8]); SH.mkdir(parents=True, exist_ok=True)
DIRS = [(Path(sys.argv[2]), Path(sys.argv[3])), (Path(sys.argv[5]), Path(sys.argv[6]))]
E = np.concatenate([A["emb"], B["emb"]]); vid = np.concatenate([A["video"], B["video"]]); t = np.concatenate([A["t"], B["t"]]); idx = np.concatenate([A["idx"], B["idx"]])
POS = {"hurricane": "a video game screenshot of a hurricane with palm trees bending in violent wind and flying debris",
       "lightning": "a video game screenshot of a thunderstorm with lightning in a dark sky",
       "rain": "a video game screenshot of heavy rain falling, rain streaks and a wet windshield",
       "stormsky": "a video game screenshot of a dark grey stormy sky with heavy black clouds",
       "fog": "a video game screenshot of thick fog outdoors"}
NEG = ["a video game screenshot outdoors on a sunny day", "a video game screenshot of an indoor room", "a video game screenshot of a city at night",
       "a game menu or map screen", "a close-up of a video game character", "a video game screenshot of a boat on calm water",
       "a black and white film title screen"]
model, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k"); tok = open_clip.get_tokenizer("ViT-B-32")
with torch.no_grad(): T = torch.nn.functional.normalize(model.encode_text(tok([*POS.values(), *NEG])), dim=-1).numpy()
S = E @ T.T; neg = S[:, len(POS):].max(1)
info = {}
for yd, sd in DIRS:
    for p in yd.glob("*.json"):
        try: info[p.stem] = (json.load(open(p)), sd)
        except Exception: pass
def tile(v, i):
    j_, sd = info[v]; sb = next(f for f in j_["formats"] if f["format_id"] == "sb0"); W, H, R, C = sb["width"], sb["height"], sb["rows"], sb["columns"]
    k, j = divmod(int(i), R * C)
    return Image.open(sd / f"{v}_{k:04d}.jpg").convert("RGB").crop(((j % C) * W, (j // C) * H, (j % C + 1) * W, (j // C + 1) * H)).resize((320, 180))
for q, name in enumerate(POS):
    m = S[:, q] - neg; picks, seen = [], set()
    for r in np.argsort(-m):
        key = (vid[r], int(t[r] // 600))
        if key in seen: continue
        seen.add(key); picks.append(r)
        if len(picks) == N: break
    sheet = Image.new("RGB", (5 * 320, (N // 5) * 180), "black"); dr = ImageDraw.Draw(sheet)
    for z, r in enumerate(picks):
        x, y = (z % 5) * 320, (z // 5) * 180; sheet.paste(tile(vid[r], idx[r]), (x, y))
        dr.rectangle((x, y, x + 170, y + 14), fill="black"); dr.text((x + 3, y + 1), f"{z:02d} {vid[r][:6]} {int(t[r])//3600}:{int(t[r])%3600//60:02d} {m[r]:.3f}", fill="white")
    sheet.save(SH / f"hunt_{name}.jpg", quality=88)
    print(name, [(vid[r][:6], f"{int(t[r])//3600}:{int(t[r])%3600//60:02d}") for r in picks[:10]])
