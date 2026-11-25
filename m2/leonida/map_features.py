"""Stage A: read land cover for each Leonida region from the colours of the state map.
Every land pixel is put in one class by colour (built-up = grey, forest = dark green, open = light or olive green,
wetland and inland water = pale teal, sand = tan), and assigned to the nearest of a few hand-placed region seeds.
Run from the repo root:  python -I m2/leonida/map_features.py data/raw/leonida/map/leonida_hd.jpg
Writes m2/leonida/map_features.csv and figures/leonida/map_classes.png. The map image itself is not kept in the repo."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from matplotlib.colors import rgb_to_hsv
from scipy import ndimage as ndi

HERE = Path(__file__).parent
W, H = 1100, 1536                        # working size; seeds below are in these pixel coordinates
PX_PER_KM = 123 / 1.609                  # the legend's 1-mile scale bar is 123 px long at this size
SEEDS = {"Vice City": [(760, 790), (940, 750), (620, 880), (800, 900), (830, 650), (760, 980)],
         "Leonida Keys": [(630, 1300), (290, 1350), (490, 1390), (690, 1200)],
         "Grassrivers": [(480, 1030), (520, 1110), (450, 920), (600, 1060)],
         "Ambrosia": [(610, 530), (700, 470), (760, 560), (740, 400)],
         "Port Gellhorn": [(320, 560), (380, 680), (250, 440), (300, 810)],
         "Mount Kalaga": [(540, 330), (470, 250), (650, 250), (480, 420)]}
CLASSES = ["built-up", "forest", "open", "wetland", "sand"]
COLORS = np.array([[150, 150, 160], [30, 100, 60], [150, 200, 120], [90, 200, 215], [235, 220, 150], [20, 110, 170]], np.uint8)


def main():
    Image.MAX_IMAGE_PIXELS = None
    im = Image.open(sys.argv[1]).convert("RGB").resize((W, H), Image.LANCZOS)
    hsv = rgb_to_hsv(np.asarray(im) / 255.0); h, s, v = hsv[..., 0] * 360, hsv[..., 1], hsv[..., 2]
    green = (h >= 85) & (h < 176) & (s >= 0.2)
    grey = s < 0.25
    tan = (h >= 25) & (h < 85) & (s >= 0.2)
    teal = (h >= 176) & (h < 215) & (s >= 0.2)
    # open sea = saturated teal connected to the image border; legend box and seal are masked out as sea
    sea_like = teal & (s >= 0.5) & (v >= 0.70)
    sea_like[30:270, 50:235] = True; sea_like[1210:1480, 760:1050] = True
    sea_like = sea_like | ndi.binary_closing(sea_like, iterations=2)       # bridge the thin grid lines printed over the sea
    lab, _ = ndi.label(sea_like)
    border = np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    sea = np.isin(lab, border[border > 0])
    land = ndi.binary_opening(~sea, iterations=1)
    cls = np.full((H, W), 5)                                  # 5 = sea
    cls[land & teal] = 3
    cls[land & tan] = 4
    cls[land & green & (v < 0.54)] = 1
    cls[land & green & (v >= 0.54)] = 2
    cls[land & grey] = 0
    cls[land & (cls == 5)] = 2                                # anything unclassified on land counts as open
    cls = np.where(land, ndi.median_filter(cls, 3), 5)        # remove label and road speckle

    names = list(SEEDS)
    pts = np.array([p for n in names for p in SEEDS[n]], float); owner = np.repeat(np.arange(6), [len(SEEDS[n]) for n in names])
    yy, xx = np.nonzero(land)
    reg = owner[np.argmin((xx[:, None] - pts[:, 0]) ** 2 + (yy[:, None] - pts[:, 1]) ** 2, 1)]
    c = cls[yy, xx]; cx0, cy0 = xx.mean(), yy.mean()
    dist_sea = ndi.distance_transform_edt(~sea)[yy, xx] / PX_PER_KM
    rec = []
    for i, n in enumerate(names):
        m = reg == i; share = {k: 100 * float((c[m] == j).mean()) for j, k in enumerate(CLASSES)}
        rec.append({"region": n, "area_km2": m.sum() / PX_PER_KM ** 2, "x_km": (xx[m].mean() - cx0) / PX_PER_KM, "y_km": -(yy[m].mean() - cy0) / PX_PER_KM,
                    **{f"{k}_pct": share[k] for k in CLASSES},
                    "nlcd_developed_pct": share["built-up"], "nlcd_forest_pct": share["forest"], "nlcd_wetland_pct": share["wetland"],
                    "tree_canopy_pct": share["forest"] + 0.25 * share["open"],            # assumption: a quarter of open green is tree-covered
                    "coastal": float(np.mean(dist_sea[m] < 1.0) > 0.05), "share_within_1km_of_sea": float(np.mean(dist_sea[m] < 1.0))})
    d = pd.DataFrame(rec)
    d.to_csv(HERE / "map_features.csv", index=False)
    out = COLORS[cls]
    regmap = np.full((H, W), -1); regmap[yy, xx] = reg
    edge = (ndi.maximum_filter(regmap, 3) != ndi.minimum_filter(regmap, 3)) & land
    out[edge] = (255, 255, 255)
    Path("figures/leonida").mkdir(parents=True, exist_ok=True)
    Image.fromarray(out).save("figures/leonida/map_classes.png")
    print(f"land {land.sum() / PX_PER_KM ** 2:.0f} km2, extent {np.ptp(xx) / PX_PER_KM:.1f} x {np.ptp(yy) / PX_PER_KM:.1f} km")
    pd.set_option("display.width", 250); print(d.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
