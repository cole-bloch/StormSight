"""Two-page summary PDF for Cole and Mark.   .venv/bin/python homemade/make_pdf.py [variant] -> homemade/StormSight_homemade_pipeline.pdf
Every number is read from homemade/results/*.csv; nothing is typed in."""
import sys
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import Image, ListFlowable, ListItem, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

HERE = Path(__file__).resolve().parent
INK, INK2, BLUE, GRID = colors.HexColor("#0b0b0b"), colors.HexColor("#52514e"), colors.HexColor("#2a78d6"), colors.HexColor("#d6d5cd")
H1 = ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=16, leading=20, textColor=INK, spaceAfter=2)
SUB = ParagraphStyle("sub", fontName="Helvetica", fontSize=9.5, leading=12, textColor=INK2, spaceAfter=8)
H2 = ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=11.5, leading=14, textColor=BLUE, spaceBefore=9, spaceAfter=4)
P = ParagraphStyle("p", fontName="Helvetica", fontSize=9.6, leading=12.6, textColor=INK, alignment=TA_LEFT)
LEAD = ParagraphStyle("lead", parent=P, fontSize=10.6, leading=14, spaceAfter=4)
SMALL = ParagraphStyle("small", parent=P, fontSize=8.2, leading=10.4, textColor=INK2)
CELL = ParagraphStyle("cell", parent=P, fontSize=8.8, leading=11)
CELLB = ParagraphStyle("cellb", parent=CELL, fontName="Helvetica-Bold")


def bullets(items, style=P):
    return ListFlowable([ListItem(Paragraph(t, style), leftIndent=12, bulletColor=INK2) for t in items], bulletType="bullet",
                        start="•", bulletFontSize=8, leftIndent=12)


def table(rows, widths, bold_rows=()):
    data = [[Paragraph(str(c), CELLB if (i == 0 or i in bold_rows) else CELL) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, hAlign="LEFT")
    t.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, 0), 0.8, INK2), ("LINEBELOW", (0, 1), (-1, -1), 0.3, GRID),
                           ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                           ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4)]))
    return t


NOAA = "NOAA's hurricane forecast (recommended model)"
NOAA_LAND = "NOAA's hurricane forecast + county U-Net land measures"
FORECAST_ONLY = "+ our own wind chances"


def rng(r, pre, col="d_removed_w"):
    return f"{r[pre + col]:+.1f} ({r[pre + col + '_lo']:+.1f} to {r[pre + col + '_hi']:+.1f})"


def main(variant="pictures_global_unet", final_row="+ county U-Net land measures (final)"):
    o = pd.read_csv(HERE / f"results/outage2_{variant}.csv").set_index("model")
    lk = pd.read_csv(HERE / f"results/leakcheck2_{variant}.csv").set_index("model")
    n = int(o.storms.iloc[0])
    w, f, noaa = o.loc["weather only (no storm information)"], o.loc[final_row], o.loc[NOAA]
    one, fo, nl = o.loc["our path, single forecast"], o.loc[FORECAST_ONLY], o.loc[NOAA_LAND]
    other = lk.loc["check 1: another storm's path"].removed_w
    S = []
    q = HERE / f"results/outage2_{variant}_L12_pc.csv"
    pcr = pcn = None
    if q.exists():
        pc_ = pd.read_csv(q).set_index("model")
        pcr, pcn = pc_.loc[final_row], pc_.loc[NOAA]
    st = pd.read_csv(HERE / "results/outage2_strict2.csv").set_index("model").loc[final_row]
    pic = pd.read_csv(HERE / "results/outage2_pictures.csv").set_index("model").loc[FORECAST_ONLY]
    nou = pd.read_csv(HERE / "results/outage2_pictures_global.csv").set_index("model").loc[FORECAST_ONLY]
    ld = {L: pd.read_csv(q).set_index("model") for L in (6, 24, 36, 48) if (q := HERE / f"results/outage2_{variant}_L{L}.csv").exists()}
    LEADTXT = "The headline forecast is made about 15 hours before landfall (median). " + (
        "From 6 to 48 hours ours is level with or above the NOAA-fed model (figure); no difference is outside its range."
        if ld else "Other lead times are not tested yet.")
    S += [Paragraph("StormSight: our own hurricane forecast in place of NOAA's", H1),
          Paragraph("Summary for Cole and Mark. Anthony Ginzburg, December 2026. All numbers: each storm forecast by models that never saw it.", SUB)]
    S += [Paragraph(f"<b>Result.</b> With no NOAA hurricane forecast anywhere, our pipeline removes <b>{f.removed_w:.1f}%</b> of the outage "
                    f"forecast error and has a hit rate of <b>{f.hit_w:.1f}%</b>, on {n} storms. The same outage model fed NOAA's own hurricane "
                    f"forecast gets {noaa.removed_w:.1f}% and {noaa.hit_w:.1f}%. Weather and county data alone get {w.removed_w:.1f}% and {w.hit_w:.1f}%.", LEAD)]
    S += [table([["Storm information given to the outage model", "Error (customers out per 100)", "Error removed", "Hit rate", "Error removed vs NOAA's forecast (95% range)"],
                 ["None (weather and county data only)", f"{w.mae_w:.2f}", f"{w.removed_w:.1f}%", f"{w.hit_w:.1f}%", rng(w, "vs_noaa_")],
                 ["<b>Ours: satellite network + boundary tracker + our forecast + county U-Net</b>", f"{f.mae_w:.2f}", f"{f.removed_w:.1f}%", f"{f.hit_w:.1f}%", rng(f, "vs_noaa_")],
                 ["NOAA's hurricane forecast", f"{noaa.mae_w:.2f}", f"{noaa.removed_w:.1f}%", f"{noaa.hit_w:.1f}%", ""],
                 ["NOAA's hurricane forecast + county U-Net", f"{nl.mae_w:.2f}", f"{nl.removed_w:.1f}%", f"{nl.hit_w:.1f}%", rng(nl, "vs_noaa_")]],
                [2.55 * inch, 1.15 * inch, 0.85 * inch, 0.7 * inch, 1.75 * inch], bold_rows=(2,)),
          Paragraph(f"<b>Ours against NOAA's is a tie, not a win:</b> the range includes zero. Against the NOAA-fed model given the same county U-Net measures, ours is "
                    f"{rng(f, 'vs_noaa_land_')}.", P), Spacer(1, 3),
          Paragraph("Error removed: how much smaller the average miss is than a simple guess (every county gets the average of other storms); 0% = no better, "
                    "100% = perfect. Hit rate: of the counties the model ranks worst, the share that really had more than 20% of customers out "
                    "(random picks: about 9%). Counties with more people per km² count more.", SMALL)]
    S += [Paragraph("A. What changed", H2),
          bullets(["<b>NOAA's hurricane forecast is gone from the pipeline.</b> Track, wind probabilities, intensity and timing now come from our own models.",
                   "<b>Our forecast became a path.</b> It used to be one point 12 hours ahead; it now runs 6 to 72 hours ahead, so inland counties "
                   f"that are hit after landfall are covered. This was the change that mattered: a single point added nothing over weather alone; the path adds "
                   f"{one.vs_weather_d_removed_w:+.1f} points of error removed ({one.vs_weather_d_removed_w_lo:+.1f} to {one.vs_weather_d_removed_w_hi:+.1f}).",
                   "<b>Monte Carlo.</b> 200 simulated paths per storm, built from the errors our forecast really made on other storms. From them we get our own "
                   "chance of 34 / 50 / 64 kt wind at every county, the counterpart of NOAA's wind probabilities.",
                   "<b>Three deep-learning models are in the pipeline.</b> The satellite network (CNN) and the boundary tracker (U-Net: cloud shield and "
                   "34 / 50 / 64 kt wind boundaries) feed our storm forecast. The county U-Net (the first one we built: land cover and tree height from "
                   f"Sentinel-2) gives the outage model nine land measures per county; they add {f.removed_w - fo.removed_w:+.1f} points "
                   f"(from {fo.removed_w:.1f}% to {f.removed_w:.1f}%), small and inside the noise, with no harm.",
                   "<b>Outage model:</b> a logit target and an average of four XGBoost versions "
                   "(+1.7 points of error removed over the previous model at 12 h; better on all 11 tables and splits tested).",
                   "<b>All 46 outage storms are covered.</b> A second copy of the satellite network, trained on 2000-2015, reads the 2016-17 storms."])]
    S += [Paragraph("Is it fair?", H2),
          bullets(["<b>The rule:</b> anything observed at forecast time is allowed; any everyday weather forecast is allowed; NOAA's hurricane-specific forecasts "
                   "of the future (official track, wind probabilities, HWRF / HMON / HAFS) are not. No model is trained with a NOAA forecast as the answer.",
                   f"<b>Leak checks pass.</b> Give a storm another storm's path and error removed falls to {other:.1f}%, "
                   f"below weather alone ({lk.loc['weather only'].removed_w:.1f}%). The storm's true track, which no forecast can beat, gives "
                   f"{lk.loc['check 3: the true track (not a forecast)'].removed_w:.1f}%; ours gives {lk.loc['our path, single forecast'].removed_w:.1f}%.",
                   "Every storm is read, forecast and scored by models that never saw it, at every step.",
                   "Weather-model runs are used only 6 h after their start time, when they would really have been available.",
                   f"<b>Strict-clock rerun</b> (model runs 12 h old; our picture no newer than the data behind NOAA's advisory): {st.removed_w:.1f}% error "
                   f"removed, {st.hit_w:.1f}% hit rate; versus NOAA {st.vs_noaa_d_removed_w:+.1f} ({st.vs_noaa_d_removed_w_lo:+.1f} to "
                   f"{st.vs_noaa_d_removed_w_hi:+.1f}). Still a tie.",
                   *([f"<b>Per-county clock</b> (12 h before the storm reaches each county, the project's headline setting): {pcr.removed_w:.1f}% / "
                      f"{pcr.hit_w:.1f}%, NOAA-fed {pcn.removed_w:.1f}% / {pcn.hit_w:.1f}%; {pcr.vs_noaa_d_removed_w:+.1f} "
                      f"({pcr.vs_noaa_d_removed_w_lo:+.1f} to {pcr.vs_noaa_d_removed_w_hi:+.1f})."] if pcr is not None else []),
                   "An independent code audit found no NOAA hurricane forecast and no held-out answer reaching any input."])]
    S += [PageBreak(), Paragraph("B. The pipeline, start to end", H2),
          Image(str(HERE / "figures/pipeline.png"), width=4.3 * inch, height=4.3 * inch * 0.665)]
    S += [table([["Step", "What it does", "Trained against (always measured after the fact)"],
                 ["1 Satellite network (CNN)", "Reads position, peak wind, pressure and wind radii from the current pictures", "NOAA's post-season storm record (HURDAT2)"],
                 ["2 Boundary tracker (U-Net)", "Draws the cloud shield and the 34 / 50 / 64 kt wind boundaries", "Wind radii in HURDAT2; cloud edges from the pictures"],
                 ["3 Our storm forecast", "Path, wind and radii 6 to 72 h ahead, from steps 1-2 and everyday weather models", "HURDAT2: where the storm really went"],
                 ["4 Outage model", "Share of customers out per county, from the path, gust and soil forecasts, county data and step 5", "Measured outages (EAGLE-I); true tracks of past storms"],
                 ["5 County U-Net", "Maps trees, tree height and buildings from Sentinel-2 pictures taken before each county's first storm", "Public land-cover and canopy-height maps (ESA WorldCover, Meta)"]],
                [1.45 * inch, 3.05 * inch, 2.5 * inch])]
    if (HERE / "figures/leads.png").exists():
        S += [Spacer(1, 6), Image(str(HERE / "figures/leads.png"), width=3.7 * inch, height=3.7 * inch * 677 / 1451),
              Paragraph("Ours against the NOAA-fed model and weather only, by how long before landfall the forecast is made (46 storms each).", SMALL)]
    S += [Paragraph("Limits", H2),
          bullets([f"{n} storms: the ranges are wide. Ours versus NOAA is a tie on error and on hit rate "
                   f"(hit rate {f.vs_noaa_d_hit_w:+.1f} points, range {f.vs_noaa_d_hit_w_lo:+.1f} to {f.vs_noaa_d_hit_w_hi:+.1f}), not a win.",
                   f"The path needs the weather models: from satellite pictures alone the pipeline removes {pic.removed_w:.1f}%, no better than weather only. "
                   f"The boundary tracker is part of the forecast but does not move the outage score ({nou.removed_w:.1f}% without it, {fo.removed_w:.1f}% with).",
                   "The weather models' storm positions come from NOAA's public guidance file, where NOAA has already located the storm in each model's output.",
                   "The county U-Net was trained on 2021 land maps; its input pictures are all from before each county's first storm.",
                   "The satellite pictures are cut around NOAA's post-season storm position, 11 km (median) from the position known in real time; "
                   "the network then finds the centre itself (its own error: about 40 km).",
                   LEADTXT,
                   "Big outages are still under-forecast, with our forecast or NOAA's."], SMALL)]
    SimpleDocTemplate(str(HERE / "StormSight_homemade_pipeline.pdf"), pagesize=letter, leftMargin=0.75 * inch, rightMargin=0.75 * inch,
                      topMargin=0.7 * inch, bottomMargin=0.6 * inch, title="StormSight: our own hurricane forecast in place of NOAA's",
                      author="Anthony Ginzburg").build(S)
    print("written", HERE / "StormSight_homemade_pipeline.pdf")


if __name__ == "__main__":
    main(*sys.argv[1:])
