"""Download every sb0 storyboard sprite of a YouTube video (one 320x180 frame per 10 s, 3x3 per sprite).
Usage: python sb_all.py <info.json> <sprites_dir>"""
import json, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
info, D = json.load(open(sys.argv[1])), Path(sys.argv[2])
D.mkdir(parents=True, exist_ok=True)
sb = next(f for f in info["formats"] if f["format_id"] == "sb0")
def get(k):
    p = D / f"{info['id']}_{k:04d}.jpg"
    if p.exists() and p.stat().st_size > 0: return 1
    for _ in range(3):
        try:
            req = urllib.request.Request(sb["fragments"][k]["url"], headers={"User-Agent": "Mozilla/5.0"})
            p.write_bytes(urllib.request.urlopen(req, timeout=30).read()); return 1
        except Exception as e: err = e
    print("fail", k, err); return 0
with ThreadPoolExecutor(6) as ex: ok = sum(ex.map(get, range(len(sb["fragments"]))))
print(info["id"], ok, "of", len(sb["fragments"]), "sprites;", sb["rows"], sb["columns"], sb["fps"], info["duration"])
