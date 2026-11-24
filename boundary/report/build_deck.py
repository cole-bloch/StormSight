"""Build the slide deck (HTML, then PDF through headless Chrome).

    .venv/bin/python boundary/report/build_deck.py
"""
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).parent
N = json.loads((HERE / "fig/numbers.json").read_text())
X = json.loads((HERE / "extra.json").read_text())      # facts that do not come from the metrics
S, W34, W50, W64, P = N["shield"], N["wind34"], N["wind50"], N["wind64"], N["path"]
pct = lambda v: f"{round(100 * v)}%"

CSS = """
@page { size: 13.333in 7.5in; margin: 0 }
* { box-sizing: border-box }
html, body { margin: 0; background: #fff }
body { font-family: "Avenir Next", "Helvetica Neue", Helvetica, Arial, sans-serif; color: #1b2733; -webkit-print-color-adjust: exact; print-color-adjust: exact }
.slide { width: 13.333in; height: 7.5in; padding: 0.62in 0.8in 0.5in; page-break-after: always; position: relative; overflow: hidden; display: flex; flex-direction: column }
.slide:last-child { page-break-after: auto }
.kicker { font-size: 13pt; letter-spacing: 0.09em; text-transform: uppercase; color: #2f6fb5; font-weight: 600; margin-bottom: 0.1in }
h1 { font-size: 33pt; line-height: 1.12; margin: 0 0 0.28in; font-weight: 600; letter-spacing: -0.01em; max-width: 11.3in }
p, li { font-size: 19.5pt; line-height: 1.42; margin: 0 0 0.2in; color: #2a3846 }
ul { margin: 0; padding-left: 0.3in } li { margin-bottom: 0.17in; padding-left: 0.05in }
.small { font-size: 14pt; color: #5c6b7a; line-height: 1.4 }
.foot { position: absolute; left: 0.8in; right: 0.8in; bottom: 0.3in; font-size: 10.5pt; color: #8795a3; display: flex; justify-content: space-between }
.cols { display: flex; gap: 0.5in; flex: 1; min-height: 0; align-items: flex-start }
.cols > div { flex: 1; min-width: 0 }
.card { background: #f3f6f9; border-radius: 0.14in; padding: 0.28in 0.32in }
.card h2 { font-size: 20pt; margin: 0 0 0.12in; font-weight: 600 }
.card p, .card li { font-size: 17pt; margin-bottom: 0.12in }
img { max-width: 100%; max-height: 100%; border-radius: 0.1in; display: block }
.fig { flex: 1; min-height: 0; min-width: 0; display: flex; align-items: flex-start; justify-content: center }
.fig img { width: 100%; height: 100%; object-fit: contain; object-position: top }
.note { border-left: 0.06in solid #2f6fb5; background: #eef4fb; padding: 0.18in 0.26in; border-radius: 0 0.1in 0.1in 0; font-size: 18pt; line-height: 1.4; color: #1b2733 }
table { border-collapse: collapse; width: 100%; font-size: 17.5pt }
th { text-align: left; font-weight: 600; color: #5c6b7a; font-size: 14pt; padding: 0.09in 0.14in; border-bottom: 2px solid #c9d3dc; vertical-align: bottom }
td { padding: 0.13in 0.14in; border-bottom: 1px solid #e3e8ed; vertical-align: top }
td.n, th.n { text-align: right; font-variant-numeric: tabular-nums }
.sw { display: inline-block; width: 0.34in; height: 0.07in; border-radius: 0.04in; vertical-align: middle; margin-right: 0.12in }
.big { font-size: 46pt; font-weight: 600; letter-spacing: -0.02em; line-height: 1; color: #2f6fb5 }
.stat { margin-bottom: 0.26in } .stat p { font-size: 16pt; margin: 0.06in 0 0 }
.title { justify-content: center; background: #0e1620; color: #fff; padding-left: 1in }
.title h1 { font-size: 46pt; color: #fff; max-width: 9.5in } .title p { color: #b8c6d4; font-size: 21pt; max-width: 8.5in }
.title .kicker { color: #35d0ff }
.flow { display: flex; align-items: stretch; gap: 0.16in; margin: 0.1in 0 0.3in }
.step { flex: 1; background: #f3f6f9; border-radius: 0.14in; padding: 0.24in 0.26in }
.step b { display: block; font-size: 18.5pt; margin-bottom: 0.08in } .step span { font-size: 15.5pt; line-height: 1.38; color: #3d4c5a; display: block }
.arrow { align-self: center; font-size: 26pt; color: #9aa8b5 }
.yes { color: #1a7f4b; font-weight: 600 } .no { color: #a04a2b; font-weight: 600 }
"""

slides = []


def slide(kicker, title, body, cls=""):
    slides.append((kicker, title, body, cls))


slide("StormSight", "Teaching a model to outline hurricanes from satellite pictures",
      "<p>What we built, how it works, how it compares with the National Oceanic and Atmospheric Administration's own analysis, and what we tried in order to improve it.</p><p class='small' style='color:#8fa3b5'>Boundary tracker report, 23 November 2026</p>", "title")

slide("Why we did this", "Where this fits in our project",
      f"""<div class="cols"><div>
      <p>Our project predicts how badly each county loses electricity when a hurricane makes landfall in the United States, using 46 storms from 2016 to 2025.</p>
      <p>Until now, everything our models knew about the storm itself came from tables published by the National Oceanic and Atmospheric Administration (NOAA).</p>
      </div><div><div class="note">This piece of work asks a different question. Can a model look at the satellite pictures and work out for itself where the storm is, how far its cloud reaches, and how far its damaging winds reach?</div>
      <p class="small" style="margin-top:0.25in">If it can, the same pictures could later feed our own forecasts and our power outage predictions directly.</p></div></div>""")

slide("The starting point", "The idea we borrowed from Google's wildfire tracker",
      """<div class="cols"><div class="card"><h2>What Google did for wildfires</h2>
      <p>A neural network reads satellite pictures that arrive every few minutes and decides, for every pixel, whether it is burning.</p>
      <p>The edge of the burning pixels is the fire boundary, redrawn every ten to fifteen minutes.</p></div>
      <div class="card"><h2>What we did for hurricanes</h2>
      <p>We kept the recipe: the most recent pictures in a row go in, and a decision for every pixel comes out.</p>
      <p>The difference is the target. A fire has one edge that the satellite can see. A hurricane has several edges, and the wind ones cannot be seen directly.</p></div></div>""")

slide("What we draw", "Four boundaries for every storm",
      """<div class="cols" style="align-items:stretch"><div class="fig" style="flex:1.25"><img src="fig/ian.png"></div><div>
      <p><span class="sw" style="background:#35d0ff"></span><b>Cloud shield.</b> The mass of cold, high cloud that belongs to the storm.</p>
      <p><span class="sw" style="background:#ffd24a"></span><b>34 knots or more.</b> About 39 miles per hour: tropical storm force.</p>
      <p><span class="sw" style="background:#ff8a3c"></span><b>50 knots or more.</b> About 58 miles per hour.</p>
      <p><span class="sw" style="background:#ff4d5e"></span><b>64 knots or more.</b> About 74 miles per hour: hurricane force.</p>
      <p class="small">Hurricane Ian, 28 September 2022. Solid lines are the model's outlines. Dashed white lines are the reference outlines it is scored against.</p></div></div>""")

slide("The data", "What the model is allowed to see",
      f"""<div class="cols"><div>
      <p>The model sees infrared satellite pictures and nothing else. Infrared measures the temperature of the cloud tops, so it works at night as well as in daylight.</p>
      <p>We used a NOAA archive that stitches the weather satellites into one consistent map. There is a picture every three hours, and each pixel covers about eight kilometres.</p></div>
      <div><div class="stat"><div class="big">{N['frames']:,}</div><p>scored pictures of our {N['storms']} storms, from three days before landfall to a day and a half after</p></div>
      <div class="stat"><div class="big">{X['extra_frames']:,}</div><p>additional pictures of {X['extra_storms']} other hurricanes, {X['extra_use']}</p></div></div></div>""")

slide("The data", "Where the answer key comes from",
      """<div class="cols"><div class="card"><h2>Cloud shield: we drew it ourselves</h2>
      <p>We used classical image processing. Starting from the coldest cloud at the storm's centre, the region grows outward until the cloud turns warm or meets a sharp edge.</p></div>
      <div class="card"><h2>Wind areas: from NOAA's record</h2>
      <p>After each season, NOAA publishes a "best track": the storm's position every six hours and how far each wind speed reached to the northeast, southeast, southwest and northwest.</p></div></div>
      <div class="note" style="margin-top:0.3in">NOAA's record is used only as the answer key, for training and for scoring. It is never given to the model as an input. The model's only input is the pictures.</div>""")

slide("The model", "How the model draws a boundary",
      """<div class="flow"><div class="step"><b>1. Three pictures in a row</b><span>The newest picture and the two before it, three hours apart. A sequence shows rotation and movement.</span></div><div class="arrow">&rarr;</div>
      <div class="step"><b>2. A neural network built for images</b><span>A design called a U-Net. It shrinks the picture to grasp the large pattern, then expands it again to place the details.</span></div><div class="arrow">&rarr;</div>
      <div class="step"><b>3. Five maps of probabilities</b><span>For every pixel: how likely is it to lie inside the cloud shield, inside each wind area, or at the centre of a storm?</span></div><div class="arrow">&rarr;</div>
      <div class="step"><b>4. Outlines</b><span>Each boundary is the line where the probability crosses one half.</span></div></div>
      <p>The model is never told where the storm is. It has to find the storm in a picture that stretches from the Pacific coast of Mexico to the middle of the Atlantic.</p>""")

slide("The model", "How it learned, and the lesson from the first attempt",
      f"""<div class="cols"><div>
      <p>During training the model draws, we compare its drawing with the answer key, and it adjusts itself to do better next time.</p>
      <p>At first we graded it one pixel at a time. The hurricane-force area is tiny, less than a tenth of one percent of the picture, so leaving it blank cost almost nothing. The model learned to leave it blank.</p></div>
      <div><div class="note">The fix was to also grade the overlap between the shape it drew and the true shape. A small shape then matters as much as a large one.</div>
      <div class="stat" style="margin-top:0.3in"><div class="big">{pct(X['v1_drew_nothing_64'])} &rarr; {pct(W64['drew_nothing'])}</div><p>share of pictures in which a hurricane-force area existed and the model drew nothing at all, in the first model and in the final one</p></div></div></div>""")

slide("The test", "A fair test: every storm is drawn by a model that never saw it",
      """<div class="cols"><div>
      <p>We split the 46 storms into five groups and trained five separate models. Each model learns from four groups and is tested on the fifth.</p>
      <p>Storms that happened within days of each other stay in the same group, because they appear in the same satellite pictures.</p></div>
      <div><div class="note">Every outline and every score in this report comes from the one model that had never seen that storm. The numbers describe how the method behaves on a new hurricane, which is the situation that matters.</div></div></div>""")

slide("The path", "Following the storm from picture to picture",
      f"""<div class="cols" style="align-items:stretch"><div class="fig" style="flex:1.5"><img src="fig/paths.png"></div><div>
      <p>The fifth map marks where the model thinks a storm's centre is. Linking those marks through time gives a path.</p>
      <p>The white line is NOAA's record and the green line is ours.</p>
      <p class="small">We tell the tracker once, at the first picture, which storm to follow. After that it relies on the pictures alone, and each position uses only the pictures available up to that moment. The path shows where the storm is now. It is not a forecast of where it will go.</p></div></div>""")

slide("Results", "How well the outlines match the answer key",
      f"""<div class="cols" style="align-items:stretch"><div class="fig" style="flex:1.5"><img src="fig/versions.png"></div><div>
      <p>The score is the area the two shapes share, divided by the area they cover together. One means identical and zero means no overlap.</p>
      <p>The cloud shield is drawn well. The wind areas are much harder, and the smaller the area, the lower the score.</p>
      <p class="small">For reference, simply outlining all cold cloud near the storm scores {N['cold_iou']:.2f} on the cloud shield.</p></div></div>""")

slide("Results", "How far apart the edges are",
      f"""<table><tr><th>Boundary</th><th class="n">Typical radius in NOAA's record</th><th class="n">Average gap between our edge and NOAA's</th><th class="n">NOAA's uncertainty about its own radius</th></tr>
      <tr><td style="white-space:nowrap"><span class="sw" style="background:#ffd24a"></span>34 knot winds</td><td class="n">{W34['radius_noaa_km']} km</td><td class="n">{W34['edge_km']} km</td><td class="n">about 74 km</td></tr>
      <tr><td style="white-space:nowrap"><span class="sw" style="background:#ff8a3c"></span>50 knot winds</td><td class="n">{W50['radius_noaa_km']} km</td><td class="n">{W50['edge_km']} km</td><td class="n">about 56 km</td></tr>
      <tr><td style="white-space:nowrap"><span class="sw" style="background:#ff4d5e"></span>64 knot winds</td><td class="n">{W64['radius_noaa_km']} km</td><td class="n">{W64['edge_km']} km</td><td class="n">about 46 km</td></tr></table>
      <p style="margin-top:0.25in;font-size:18pt">When the model does draw a wind area, the gap between its edge and NOAA's is comparable to NOAA's own uncertainty: a little larger for the widest area and smaller for the two inner ones. The low overlap scores come mostly from pictures where it draws the area in the wrong place or not at all.</p>
      <p class="small">The gap is measured only when both outlines exist. NOAA's uncertainty figures are for storms over open ocean, as quoted in a 2018 international workshop report that summarises Landsea and Franklin (2013).</p>""")

slide("Comparison", "How our approach compares with NOAA's",
      f"""<div class="cols"><div class="card"><h2>NOAA's analysis</h2>
      <p>Uses aircraft flown into the storm, satellites that sense ocean winds, radar, buoys and ships.</p>
      <p>Experienced forecasters weigh all of it, and the final record is settled months later.</p>
      <p>Also forecasts the storm five days ahead.</p></div>
      <div class="card"><h2>Our model</h2>
      <p>Uses infrared pictures only, with no human in the loop, and takes a few seconds per picture.</p>
      <p>Its storm centre is typically {P['median_km']} km from NOAA's: about {N['path_by_strength']['c35']} km for major hurricanes and {N['path_by_strength']['ts']} km for tropical storms.</p>
      <p>Describes the present only. It does not forecast.</p></div></div>
      <p class="small" style="margin-top:0.22in">NOAA is the reference here, not a competitor: our answer key is NOAA's record, so the model can at best learn to agree with it. The useful result is how much of that record can be recovered from pictures alone.</p>""")

slide("Assessment", "Strengths",
      f"""<ul><li><b>It needs very little.</b> Three infrared pictures are enough. There is no aircraft, no forecast and no hint about where the storm is.</li>
      <li><b>It finds and follows the storm.</b> It places a centre in {pct(P['found'])} of pictures, and {pct(P['within100'])} of those are within 100 km of NOAA's position.</li>
      <li><b>It is best when it matters most.</b> For hurricanes of category 3 and above, the cloud shield overlap is {N['strength']['Category 3 to 5']['shield']:.2f} and the hurricane-force area overlap is {N['strength']['Category 3 to 5']['wind64']:.2f}.</li>
      <li><b>It was tested honestly.</b> Every number comes from storms the model had never seen.</li></ul>""")

slide("Assessment", "Weaknesses",
      f"""<div class="cols" style="align-items:stretch"><div class="fig" style="flex:1.25"><img src="fig/strength.png"></div><div>
      <ul><li style="font-size:17.5pt"><b>Weak, lopsided storms.</b> Tropical storms such as {N['worst'][0][0]}, {N['worst'][1][0]} and {N['worst'][2][0]} have no clear centre in the cloud pattern, and the model struggles with them.</li>
      <li style="font-size:17.5pt"><b>Wind is inferred, not seen.</b> Infrared shows cloud tops. Two storms can look alike from above and have different winds at the surface.</li>
      <li style="font-size:17.5pt"><b>The answer key is imperfect.</b> NOAA's wind radii are uncertain, and our cloud shield key is our own construction.</li>
      <li style="font-size:17.5pt"><b>Coarse in time.</b> One picture every three hours.</li></ul></div></div>""")

slide("Beyond the 46", "A storm outside our set: Hurricane Melissa, October 2025",
      f"""<div class="cols" style="align-items:stretch"><div class="fig" style="flex:1.6"><img src="fig/melissa.png"></div><div>
      <p>Melissa is not one of our 46 storms. We gave the finished model three satellite pictures and nothing else.</p>
      <p>It found the hurricane south of Cuba and drew all four boundaries around the eye.</p>
      <p class="small">{X['melissa_note']}</p></div></div>""")

rows = "".join(f"<tr><td style='padding:6px 12px'>{a}</td><td style='white-space:nowrap;padding:6px 12px' class='{'yes' if c else 'no'}'>{'Helped' if c else 'Did not help'}</td><td style='padding:6px 12px'>{b}</td></tr>" for a, b, c in X["tried"])
slide("Improvement work", "What we tried in order to improve it",
      f"""<table style="font-size:14pt"><tr><th>What we tried</th><th>Outcome</th><th>What happened</th></tr>{rows}</table>
      <p class="small" style="margin-top:0.2in">Every attempt, including the ones that failed, is recorded with its numbers in boundary/IMPROVEMENTS_LOG.md.</p>""")

slide("Next steps", "What comes next",
      """<ul><li><b>Forecasting.</b> The model describes the storm now. The next stage is a model that reads the recent sequence and predicts the boundaries and the path hours ahead.</li>
      <li><b>Connecting to power outages.</b> Wind areas drawn on a map tell us which counties were inside which wind speed, and for how long. That is a natural input for our outage models.</li>
      <li><b>Better evidence about wind.</b> Microwave and ocean-wind satellites sense the surface more directly than infrared and should help most with the inner wind areas.</li>
      <li><b>More frequent pictures.</b> The newest satellites deliver a picture every ten minutes.</li></ul>""")

slide("Reference", "Where to find everything",
      f"""<table style="font-size:15.5pt"><tr><td style="white-space:nowrap"><b>Interactive viewer</b></td><td>All 46 storms, frame by frame, with the model's outlines, the answer key and both paths: {X['viewer']}</td></tr>
      <tr><td><b>Code</b></td><td>The boundary folder of the StormSight repository. Each script begins with a description of what it does.</td></tr>
      <tr><td><b>Improvement log</b></td><td>boundary/IMPROVEMENTS_LOG.md</td></tr>
      <tr><td><b>Google's wildfire work</b></td><td>"Real-time tracking of wildfire boundaries using satellite imagery", Google Research, 2023</td></tr>
      <tr><td><b>Satellite pictures</b></td><td>GridSat-B1, a NOAA climate data record</td></tr>
      <tr><td><b>Storm record</b></td><td>HURDAT2, the best track database of NOAA's National Hurricane Center</td></tr></table>""")

html = ["<!doctype html><html><head><meta charset='utf-8'><title>StormSight boundary tracker</title><style>", CSS, "</style></head><body>"]
for i, (k, t, b, cls) in enumerate(slides):
    foot = "" if cls == "title" else f"<div class='foot'><span>StormSight boundary tracker</span><span>{i + 1}</span></div>"
    html.append(f"<section class='slide {cls}'><div class='kicker'>{k}</div><h1>{t}</h1>{b}{foot}</section>")
html.append("</body></html>")
(HERE / "deck.html").write_text("\n".join(html))
pdf = HERE / "StormSight_boundary_tracker.pdf"
subprocess.run(["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                f"--print-to-pdf={pdf}", (HERE / "deck.html").as_uri()], check=True, capture_output=True)
print(pdf, len(slides), "slides")
