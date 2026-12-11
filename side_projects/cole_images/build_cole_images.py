"""Build "Cole Images.pdf": every figure Cole made (with Claude) for StormSight, Milestones 1-3 and after, one per page.

Images were chosen from git history: files added by Cole's commits, leaving out copies of teammates' work
(Cole_Milestone_2/anthony_code/ and M3/figures/boundary_ian.png, which are Anthony's). PNG versions are used; most
figures also exist as PDFs next to the PNGs.

Everything goes in this folder (cole_images/): "Cole Images.pdf", plus a copy of every image in figures/, named
<PDF page>_<milestone>_<original file name> so the folder lines up with the PDF.

    .venv/bin/python cole_images/build_cole_images.py                  -> PDF + figures/
    .venv/bin/python cole_images/build_cole_images.py --figures-only   -> figures/ only
"""
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                          # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages     # noqa: E402
from PIL import Image                                    # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT = HERE / "Cole Images.pdf"
FIG_DIR = HERE / "figures"
MAX_SIDE = 2600                       # downscale only the very largest images, to keep the file small
W, H = 11, 8.5                        # landscape letter, inches
INK, MUTED, RULE = "#1b1f24", "#5b6470", "#c9d1da"

SECTIONS = [
    ("Milestone 1: first look at the data", "Oct 2026",
     ["figures/fig1_storm_tracks.png", "figures/fig2_peak_frac_hist.png", "figures/fig3_peak_frac_vs_distance.png",
      "figures/fig4_ian_choropleth.png", "figures/fig5_sentinel2_preview.png", "figures/nightlights/*.png"]),
    ("Milestone 1: data sufficiency study", "Oct 2026", ["figures/data_sufficiency/*.png"]),
    ("Milestone 1: modeling inputs", "Oct 2026", ["figures/data_inputs/*.png"]),
    ("Milestone 1: report figures", "Oct 2026", ["figures/paper/*.png"]),
    ("Milestone 1: Sentinel-2 imagery preview (Lee County before Ian)", "Oct 2026", ["data/processed/imagery/*.png"]),
    ("Milestone 2: XGBoost vs. GRU prototype", "Nov 2026", ["Cole_Milestone_2/fig_*.png"]),
    ("Milestone 2: synthetic-data Monte Carlo study", "Nov 2026", ["Cole_Milestone_2/synthetic_study/figures/*.png"]),
    ("Milestone 3: joint method (Cole's XGBoost + Mark's simulation)", "Nov 2026",
     ["M3/figures/coverage_vs_auc.png", "M3/figures/hurricane_ian_example.png"]),
    ("After Milestone 3: XGBoost improvement study", "Dec 2026", ["xgb_selection/figures/*.png"]),
]


def files(patterns):
    out = []
    for p in patterns:
        hits = sorted(ROOT.glob(p)) if "*" in p else [ROOT / p]
        for h in hits:
            assert h.exists(), h
            out.append(h)
    return out


def title_of(path):
    words = path.stem.replace("_", " ").split()
    if len(words) > 1 and words[0].lower() == "fig":
        words = words[1:]
    if words and len(words[0]) <= 3 and any(c.isdigit() for c in words[0]):      # codes like B1, p3, fig1
        return words[0].upper() + " · " + " ".join(words[1:]).capitalize()
    return " ".join(words).capitalize()


def style():
    plt.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
                         "pdf.fonttype": 42})


def cover(pdf, plan):
    fig = plt.figure(figsize=(W, H))
    fig.text(0.07, 0.86, "Cole Images", fontsize=34, weight="bold", color=INK)
    fig.text(0.07, 0.81, "Every figure from Cole's StormSight work (STAT 4243), Milestones 1–3 and after, one per page",
             fontsize=12.5, color=MUTED)
    y = 0.72
    fig.text(0.07, y, "Contents", fontsize=14, weight="bold", color=INK)
    fig.text(0.86, y, "Page", fontsize=11, weight="bold", color=MUTED, ha="right")
    for name, when, page, n in plan:
        y -= 0.055
        fig.text(0.07, y, name, fontsize=12, color=INK)
        fig.text(0.70, y, f"{when} · {n} image{'s' if n != 1 else ''}", fontsize=10.5, color=MUTED)
        fig.text(0.86, y, str(page), fontsize=12, color=INK, ha="right")
    fig.text(0.07, 0.06, "Source file of each image is printed under it. Teammates' figures are not included.",
             fontsize=9.5, color=MUTED)
    pdf.savefig(fig)
    plt.close(fig)


def image_page(pdf, path, section, page, total):
    im = Image.open(path)
    if max(im.size) > MAX_SIDE:
        im.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
    fig = plt.figure(figsize=(W, H))
    fig.text(0.05, 0.955, section, fontsize=9.5, color=MUTED)
    fig.text(0.05, 0.915, title_of(path), fontsize=15, weight="bold", color=INK)
    fig.add_artist(plt.Line2D([0.05, 0.95], [0.9, 0.9], color=RULE, lw=0.8))
    # fit the image in the free box, keeping its shape
    bx, by, bw, bh = 0.05, 0.075, 0.90, 0.81
    iw, ih = im.size
    box_ratio = (bw * W) / (bh * H)
    if iw / ih > box_ratio:
        w, h = bw, bw * W / (iw / ih) / H
    else:
        w, h = bh * H * (iw / ih) / W, bh
    ax = fig.add_axes([bx + (bw - w) / 2, by + (bh - h) / 2, w, h])
    ax.imshow(im, interpolation="none")
    ax.axis("off")
    fig.text(0.05, 0.035, str(path.relative_to(ROOT)), fontsize=8.5, color=MUTED, family="monospace")
    fig.text(0.95, 0.035, f"{page} / {total}", fontsize=8.5, color=MUTED, ha="right")
    pdf.savefig(fig)
    plt.close(fig)


def copy_figures(groups):
    """Copy every image into figures/ as <PDF page>_<milestone>_<original name>, e.g. 02_M1_fig1_storm_tracks.png."""
    if FIG_DIR.exists():
        shutil.rmtree(FIG_DIR)
    FIG_DIR.mkdir()
    page = 2
    for name, _, f in groups:
        tag = name.split(":")[0].replace("Milestone ", "M").replace("After ", "after_")
        for p in f:
            shutil.copy2(p, FIG_DIR / f"{page:02d}_{tag}_{p.name}")
            page += 1
    print(f"copied {page - 2} images to {FIG_DIR}")


def main():
    style()
    groups = [(name, when, files(pats)) for name, when, pats in SECTIONS]
    copy_figures(groups)
    if "--figures-only" in sys.argv:
        return
    total = 1 + sum(len(f) for _, _, f in groups)
    plan, page = [], 2
    for name, when, f in groups:
        plan.append((name, when, page, len(f)))
        page += len(f)
    with PdfPages(OUT) as pdf:
        cover(pdf, plan)
        page = 2
        for name, _, f in groups:
            for p in f:
                image_page(pdf, p, name, page, total)
                page += 1
        d = pdf.infodict()
        d["Title"], d["Author"] = "Cole Images", "Cole Bloch"
    print(f"wrote {OUT} ({total} pages, {sum(len(f) for _, _, f in groups)} images)")


if __name__ == "__main__":
    main()
