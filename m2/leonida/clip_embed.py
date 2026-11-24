"""Embed every storyboard frame (one per 10 s) of the two playthroughs with a pretrained CLIP image encoder,
and embed text prompts for zero-shot weather labels.
Usage: python clip_embed.py <sprites_dir> <yt_info_dir> <out.npz>"""
import json, sys
from pathlib import Path
import numpy as np, torch, open_clip
from PIL import Image

SP, YT, OUT = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
VIDS = sys.argv[4:] or ["gBLQ-t_tywk", "BGUTv2K_SWs"]
PROMPTS = {
    "I": ["a video game screenshot of an indoor room", "a video game screenshot inside a car", "a game menu, map or loading screen",
          "a close-up of a video game character's face", "a black screen with text"],
    "N": ["a video game screenshot of a city street at night", "a video game screenshot outdoors at night in the dark"],
    "C": ["a video game screenshot outdoors on a sunny day with a clear blue sky",
          "a video game screenshot outdoors on a bright day with a few white clouds"],
    "O": ["a video game screenshot outdoors on a grey overcast cloudy day"],
    "R": ["a video game screenshot outdoors in heavy rain", "a video game screenshot of dark storm clouds and a thunderstorm"],
    "F": ["a video game screenshot outdoors in thick fog", "a video game screenshot outdoors in haze and mist"],
}
dev = "mps" if torch.backends.mps.is_available() else "cpu"
model, _, prep = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
model = model.to(dev).eval(); tok = open_clip.get_tokenizer("ViT-B-32")

E_, vid_, idx_, t_, col_ = [], [], [], [], []
with torch.no_grad():
    for v in VIDS:
        info = json.load(open(YT / f"{v}.json")); sb = next(f for f in info["formats"] if f["format_id"] == "sb0")
        W, H, R, C = sb["width"], sb["height"], sb["rows"], sb["columns"]; per = 1 / sb["fps"]; n = int(info["duration"] / per)
        batch, meta = [], []
        def flush():
            if batch:
                e = model.encode_image(torch.stack(batch).to(dev)); E_.append(torch.nn.functional.normalize(e, dim=-1).cpu().numpy()); batch.clear()
        for k in range(len(sb["fragments"])):
            p = SP / f"{v}_{k:04d}.jpg"
            if not p.exists(): continue
            im = Image.open(p).convert("RGB")
            for j in range(R * C):
                i = k * R * C + j
                if i >= n or (j % C + 1) * W > im.width or (j // C + 1) * H > im.height: continue
                tile = im.crop(((j % C) * W, (j // C) * H, (j % C + 1) * W, (j // C + 1) * H))
                a = np.asarray(tile, np.float32)
                batch.append(prep(tile)); vid_.append(v); idx_.append(i); t_.append(i * per)
                col_.append([*a.mean((0, 1)), *a[: H // 3].mean((0, 1)), a.std()])       # mean RGB, top-third RGB, contrast
            if len(batch) >= 252: flush()
        flush(); print(v, sum(x == v for x in vid_), "frames", flush=True)
    T = {c: torch.nn.functional.normalize(model.encode_text(tok(ps).to(dev)), dim=-1).cpu().numpy() for c, ps in PROMPTS.items()}
np.savez_compressed(OUT, emb=np.concatenate(E_).astype(np.float32), video=np.array(vid_), idx=np.array(idx_), t=np.array(t_),
                    col=np.array(col_, np.float32), **{f"text_{c}": e for c, e in T.items()})
print("saved", np.concatenate(E_).shape)
