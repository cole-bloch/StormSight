"""Preview the deck: screenshot the HTML and cut it into contact sheets (six slides each) for checking."""
import subprocess, sys
from pathlib import Path
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
HERE = Path(__file__).parent
out = Path(sys.argv[1]); n = int(sys.argv[2])
shot = out / "deck_full.png"
subprocess.run(["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "--headless=new", "--disable-gpu", "--hide-scrollbars",
                f"--window-size=1280,{720 * n}", f"--screenshot={shot}", (HERE / "deck.html").as_uri()], check=True, capture_output=True)
im = Image.open(shot)
for s in range(0, n, 4):
    sheet = Image.new("RGB", (1280 * 2 + 30, 720 * 2 + 30), "#888")
    for k in range(4):
        if s + k < n:
            sheet.paste(im.crop((0, 720 * (s + k), 1280, 720 * (s + k + 1))), ((k % 2) * 1290 + 10, (k // 2) * 730 + 10))
    sheet.resize((sheet.width * 3 // 5, sheet.height * 3 // 5)).save(out / f"sheet{s // 4}.png")
print(im.size)
