"""Sample one storyboard frame every STEP seconds from a YouTube video's sb0 sprites and build contact sheets.
Usage: python sb_sample.py <info.json> <frames_dir> <sheets_dir> [step_s]"""
import io, json, sys, urllib.request
from pathlib import Path
from PIL import Image, ImageDraw
info, FD, SD = json.load(open(sys.argv[1])), Path(sys.argv[2]), Path(sys.argv[3])
STEP = int(sys.argv[4]) if len(sys.argv) > 4 else 300
vid = info["id"]; FD.mkdir(parents=True, exist_ok=True); SD.mkdir(parents=True, exist_ok=True)
sb = next(f for f in info["formats"] if f["format_id"] == "sb0")
W, H, R, C = sb["width"], sb["height"], sb["rows"], sb["columns"]
per = 1 / sb["fps"]; n = int(info["duration"] / per)
cache = {}
def sprite(k):
    if k not in cache:
        cache.clear()
        req = urllib.request.Request(sb["fragments"][k]["url"], headers={"User-Agent": "Mozilla/5.0"})
        cache[k] = Image.open(io.BytesIO(urllib.request.urlopen(req, timeout=30).read())).convert("RGB")
    return cache[k]
tiles = []
for t in range(STEP // 2, int(info["duration"]), STEP):
    i = min(int(t / per), n - 1); k, j = divmod(i, R * C)
    if k >= len(sb["fragments"]): break
    try:
        im = sprite(k).crop(((j % C) * W, (j // C) * H, (j % C + 1) * W, (j // C + 1) * H))
    except Exception as e:
        print("skip", t, e); continue
    im.save(FD / f"{vid}_{t:06d}.jpg", quality=90); tiles.append((t, im))
for s in range(0, len(tiles), 20):
    sheet = Image.new("RGB", (5 * W, 4 * H), "black"); d = ImageDraw.Draw(sheet)
    for q, (t, im) in enumerate(tiles[s:s + 20]):
        x, y = (q % 5) * W, (q // 5) * H; sheet.paste(im, (x, y))
        d.rectangle((x, y, x + 78, y + 14), fill="black"); d.text((x + 3, y + 1), f"{s+q:03d} {t//3600}:{t%3600//60:02d}", fill="white")
    sheet.save(SD / f"{vid}_{s//20:02d}.jpg", quality=88)
print(vid, len(tiles), "frames")
