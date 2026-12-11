// Builds poster/StormSight_poster.pptx: one 36 x 24 in slide.   cd poster/build && npm install pptxgenjs && node build.js
// Figures come from ../make_figures.py (run that first). Text sizes are in points at print size.
const pptxgen = require("pptxgenjs");
const fs = require("fs");
const path = require("path");

const FIG = path.join(__dirname, "..", "figures");
const SIZES = JSON.parse(fs.readFileSync(path.join(FIG, "sizes.json")));
const HEAD = "1F5F8B", NAVY = "174A6E", BLUE = "2A78D6", INK = "1A1A1A", INK2 = "44433F", WHITE = "FFFFFF";
const FONT = "Times New Roman";
const W = 36, H = 24, M = 0.6, GAP = 0.35, TOP = 2.8, BOTTOM = 23.45, PAD = 0.3, BAR = 0.62;
const BODY = 18, CAP = 14.5, STEP = 15.5, C1 = 15.5, RES = 15;

const pres = new pptxgen();
pres.defineLayout({ name: "POSTER", width: W, height: H });
pres.layout = "POSTER";
pres.title = "StormSight poster";
const s = pres.addSlide();
s.background = { path: path.join(FIG, "bg.png") };
const ops = [];                                  // drawing is queued so a card's background can go under its content
const T = (t, o) => ops.push(() => s.addText(t, o));
const S = (k, o) => ops.push(() => s.addShape(k, o));
let figN = 0;
const fig = () => `**Figure ${++figN}.** `;

// ---------- helpers ----------
function runs(text, base) {            // "**bold** rest" -> runs
  return text.split(/(\*\*[^*]+\*\*|_[^_ ]+_)/).filter(Boolean).map((t) =>
    t.startsWith("**") ? { text: t.slice(2, -2), options: { ...base, bold: true, color: NAVY } }
      : /^_[^_ ]+_$/.test(t) ? { text: t.slice(1, -1), options: { ...base, italic: true } } : { text: t, options: { ...base } });
}
function lines(text, pt, w, k = 0.41) {
  const cpl = Math.floor(w / (k * pt / 72));
  let n = 0, cur = 0;
  for (const word of text.replace(/\*\*|_/g, "").split(" ")) {
    if (cur + word.length + (cur ? 1 : 0) > cpl) { n++; cur = word.length; } else cur += word.length + (cur ? 1 : 0);
  }
  return n + 1;
}
const LH = 1.17;
const textH = (text, pt, w, k) => lines(text, pt, w, k) * pt * LH / 72;

function bullets(c, items, o = {}) {
  const pt = o.pt || BODY, x = o.x ?? c.x, w = o.w ?? c.w, after = 5;
  let h = 0;
  const arr = [];
  items.forEach((t, i) => {
    h += textH(t, pt, w - 0.5, 0.385) + after / 72;
    const r = runs(t, { fontSize: pt, fontFace: FONT, color: INK });
    r[0].options.bullet = { indent: 18 };
    r[0].options.paraSpaceAfter = after;
    if (i < items.length - 1) r[r.length - 1].options.breakLine = true;
    arr.push(...r);
  });
  T(arr, { x: x + 0.14, y: o.y ?? c.y, w: w - 0.14, h, margin: 0, valign: "top", isTextBox: true, fit: "none" });
  if (o.y === undefined) c.y += h + 0.05;
  return h;
}
function para(c, t, o = {}) {
  const pt = o.pt || CAP, x = o.x ?? c.x, w = o.w ?? c.w;
  const h = textH(t, pt, w);
  T(runs(t, { fontSize: pt, fontFace: FONT, color: o.color || INK2 }), { x, y: o.y ?? c.y, w, h, margin: 0, valign: "top", align: o.align || "left", isTextBox: true, fit: "none" });
  if (o.y === undefined) c.y += h + 0.1;
  return h;
}
function img(c, name, o = {}) {
  const [pw, ph] = SIZES[name];
  let w = o.w ?? c.w, h = w * ph / pw;
  if (o.h) { h = o.h; w = h * pw / ph; }
  const x = o.x ?? (c.x + (c.w - w) / 2), y = o.y ?? c.y;
  ops.push(() => s.addImage({ path: path.join(FIG, name), x, y, w, h, altText: o.alt || name }));
  if (o.y === undefined) c.y += h + 0.1;
  return { w, h };
}
function pair(c, a, b, h, gap = 0.2) {            // two figures side by side, same height, centred
  const wa = h * SIZES[a][0] / SIZES[a][1], wb = h * SIZES[b][0] / SIZES[b][1];
  const k = Math.min(1, (c.w - gap) / (wa + wb)), x0 = c.x + (c.w - (wa + wb) * k - gap) / 2;
  img(c, a, { h: h * k, x: x0, y: c.y });
  img(c, b, { h: h * k, x: x0 + wa * k + gap, y: c.y });
  c.y += h * k + 0.1;
}
// A section card: coloured title bar, white rounded body. body(ctx) draws the content; returns the bottom edge.
function card(x, y, w, title, body, o = {}) {
  const at = ops.length, sub = o.sub;
  const bar = sub ? 0.5 : BAR, pad = sub ? 0.2 : PAD;
  const c = { x: x + pad, w: w - 2 * pad, y: y + bar + (sub ? 0.16 : 0.24) };
  body(c);
  const bottom = Math.max(o.bottom || 0, c.y + (sub ? 0.08 : 0.14));
  const bg = [
    () => s.addShape(pres.ShapeType.roundRect, { x, y, w, h: bottom - y, rectRadius: sub ? 0.1 : 0.16, fill: { color: WHITE }, line: { color: sub ? HEAD : WHITE, width: sub ? 1.5 : 0 } }),
    () => s.addText(title.toUpperCase(), { shape: pres.ShapeType.rect, x, y, w, h: bar, fill: { color: HEAD }, line: { color: HEAD, width: 0 }, color: WHITE, bold: true, fontSize: o.titlePt || (sub ? 19 : 26), fontFace: FONT, align: "center", valign: "middle", margin: 0 }),
  ];
  ops.splice(at, 0, ...bg);
  return bottom;
}
function stat(x, y, w, num, label) {
  T(num, { x, y, w, h: 0.6, fontSize: 38, bold: true, color: BLUE, fontFace: FONT, margin: 0, valign: "middle", isTextBox: true });
  T(label, { x, y: y + 0.62, w, h: 0.55, fontSize: 15, color: INK2, fontFace: FONT, margin: 0, valign: "top", isTextBox: true });
}
function step(c, n, title, kind, text, pic, cap, loss, expl) {
  const P = 2.0, tw = pic ? c.w - P - 0.25 : c.w, y0 = c.y;
  T(String(n), { shape: pres.ShapeType.ellipse, x: c.x, y: y0, w: 0.56, h: 0.56, fill: { color: HEAD }, color: WHITE, bold: true, fontSize: 22, fontFace: FONT, align: "center", valign: "middle", margin: 0 });
  T([{ text: title, options: { bold: true, color: NAVY, fontSize: 21, fontFace: FONT, breakLine: true } }, { text: kind, options: { color: INK2, fontSize: 14, italic: true, fontFace: FONT } }],
    { x: c.x + 0.7, y: y0 - 0.06, w: tw - 0.7, h: 0.66, margin: 0, valign: "top", isTextBox: true });
  let y = y0 + 0.72;
  y += para(c, text, { pt: STEP, color: INK, y, w: tw }) + 0.06;
  for (const name of [].concat(loss || [])) {                       // formula images at their drawn size
    let w = SIZES[name][0] / 300, h = SIZES[name][1] / 300;
    if (w > tw - 0.2) { h *= (tw - 0.2) / w; w = tw - 0.2; }
    img(c, name, { w, x: c.x + 0.2, y });
    y += h + 0.05;
  }
  if (expl) y += para(c, expl, { pt: 14, y, w: tw });
  let hh = y - y0;
  if (pic) {
    const r = img(c, pic, { w: P, x: c.x + c.w - P, y: y0 });
    const ch = para(c, cap, { pt: 13, y: y0 + r.h + 0.05, x: c.x + c.w - P, w: P });
    hh = Math.max(hh, r.h + 0.05 + ch);
  }
  c.y = y0 + hh + 0.03;
}
function triple(c, names, h, gap = 0.2) {         // figures side by side, same height, centred
  const ws = names.map((n) => h * SIZES[n][0] / SIZES[n][1]), tot = ws.reduce((a, b) => a + b, 0);
  const k = Math.min(1, (c.w - gap * (names.length - 1)) / tot);
  let x = c.x + (c.w - tot * k - gap * (names.length - 1)) / 2;
  names.forEach((n, i) => { img(c, n, { h: h * k, x, y: c.y }); x += ws[i] * k + gap; });
  c.y += h * k + 0.1;
}

// ---------- header ----------
S(pres.ShapeType.rect, { x: 0, y: 0, w: W, h: 2.35, fill: { color: HEAD }, line: { color: HEAD, width: 0 } });
T("StormSight: Predicting Hurricane Power Outages from Satellite Images and Deep Learning",
  { x: 1, y: 0.15, w: W - 2, h: 1.05, fontSize: 58, bold: true, color: WHITE, fontFace: FONT, margin: 0, align: "center", valign: "middle", isTextBox: true });
T("Anthony Ginzburg, Cole Bloch, and Mark Hrytchak",
  { x: 1, y: 1.2, w: W - 2, h: 0.6, fontSize: 30, bold: true, color: WHITE, fontFace: FONT, margin: 0, align: "center", valign: "middle", isTextBox: true });
T("STAT 4243  |  December 2026",
  { x: 1, y: 1.8, w: W - 2, h: 0.42, fontSize: 21, color: "DCE9F4", fontFace: FONT, margin: 0, align: "center", valign: "middle", isTextBox: true });

function hstat(x, num, label) {
  T(num, { x, y: 1.22, w: 2.6, h: 0.95, fontSize: 46, bold: true, color: WHITE, fontFace: FONT, margin: 0, align: "right", valign: "middle", isTextBox: true });
  T(label, { x: x + 2.75, y: 1.22, w: 2.7, h: 0.95, fontSize: 16, color: "DCE9F4", fontFace: FONT, margin: 0, align: "left", valign: "middle", isTextBox: true });
}
hstat(0.5, "69.3%", "of the outage error removed (NOAA-fed model: 68.5%)");
hstat(6.2, "71.2%", "hit rate on the hardest-hit counties (NOAA-fed model: 67.4%)");
hstat(24.0, "46", "storms, each predicted by models that never saw it");
hstat(29.9, "0", "NOAA hurricane forecasts used");

const X1 = M, W1 = 7.7, X2 = X1 + W1 + GAP, W2 = 10.0, X3 = X2 + W2 + GAP, W3 = W - M - X3;
const ends = {};

// ---------- column 1 ----------
const fimg = (c, name, pad = 0.2) => { img(c, name, { w: SIZES[name][0] / 300, x: c.x + pad }); c.y -= 0.02; };
let y = TOP;
y = card(X1, y, W1, "Introduction and data", (c) => {
  bullets(c, [
    "Hurricanes cut power to millions of people, and power companies must place repair crews before the storm arrives.",
    "**Goal:** about half a day before landfall, predict for each storm _s_ and county _c_ the peak share of customers without power:",
  ], { pt: C1 });
  fimg(c, "target.png", 0.6);
  para(c, "_W_ is the window from 1 day before landfall to 7 days after, and the customer count of a county is fixed.", { pt: 14, x: c.x + 0.4, w: c.w - 0.4 });
  bullets(c, [
    "**Question:** NOAA, the U.S. government's weather agency, forecasts hurricanes with supercomputer simulations, aircraft flights and expert forecasters. Can a much simpler model, built on satellite pictures and deep learning, match those methods?",
  ], { pt: C1 });
  img(c, "timeline.png");
  para(c, fig() + "The forecast timeline.");
  bullets(c, [
    "**Data:** 46 storms that hit the U.S. from 2016 to 2025, across 1,677 counties in 34 states: 10,567 storm-and-county cases. Hourly outage counts come from the government's EAGLE-I records, and the record of where each storm really went (HURDAT2) is used only to train and to grade.",
  ], { pt: C1 });
}) + GAP;
y = card(X1, y, W1, "Evaluation on 46 unseen storms", (c) => {
  bullets(c, [
    "**Leave-one-storm-out cross-validation:** each of the 46 storms is predicted by models trained only on the other 45, so every score comes from a storm the models never saw.",
    "**Error removed:** the model's average miss against that of a simple guess, the average outage in all the other storms. 0% is no better than the guess; 100% is perfect.",
  ], { pt: C1 });
  fimg(c, "metric1.png", 0.6);
  bullets(c, [
    "**Hit rate:** flag the counties with the highest predictions (the set _S_, as many as truly lost power for over 20% of customers). The hit rate is the share that truly did. Random picks score 8.7%.",
  ], { pt: C1 });
  fimg(c, "metric2.png", 0.6);
  para(c, "_y_ is the true outage share, the hat marks a prediction, and the weight _w_ is the county's population density, so crowded counties count for more.", { pt: 14, x: c.x + 0.4, w: c.w - 0.4 });
  bullets(c, [
    "**Three models are compared.** They share one outage model and differ only in what they are given:",
  ], { pt: C1 });
  img(c, "models_table.png");
  bullets(c, [
    "**95% confidence intervals** come from a bootstrap: the 46 storms are redrawn at random 4,000 times.",
    "**Not allowed as an input:** any NOAA hurricane forecast. Everyday weather forecasts are allowed, including NOAA's own GFS.",
  ], { pt: C1 });
}) + GAP;
ends.col1 = card(X1, y, W1, "Conclusions", (c) => {
  bullets(c, [
    "A much simpler storm forecast, built on satellite pictures and deep learning, scores higher than NOAA's official hurricane forecast when both feed the same outage model.",
    "The lead over NOAA is small (its 95% confidence interval includes zero). The lead over weather data alone is clear: a 12% smaller average miss. **Next step:** run the pipeline live through a hurricane season.",
  ], { pt: C1 });
  ends.col1content = c.y;
}, { bottom: BOTTOM });

// ---------- column 2 ----------
ends.col2 = card(X2, TOP, W2, "Methods: from pixels to county outages", (c) => {
  img(c, "diagram.png", { w: 8.0 });
  para(c, fig() + "No single model goes from a satellite picture to an outage forecast, so five are linked. Arrows show what each passes on.");
  c.y += 0.08;
  step(c, 1, "Satellite network", "deep learning: a convolutional neural network (CNN)",
    "Looks at a satellite picture of the storm and outputs 16 numbers: the center (2), peak wind, pressure, and how far 39, 58 and 74 mph winds reach in four directions (12). It trains on storms from 2000 to 2017. On later storms it never saw, it finds the center to within about 60 km and the peak wind to within 9 mph.",
    "sat_ir.png", fig() + "Hurricane Ian from space.", "loss1.png",
    "_H_ is the Huber loss (squared for small misses, linear for large ones). Hats mark the network's outputs for the center _c_, peak wind _v_, pressure _p_ and wind reach _r_.");
  step(c, 2, "Boundary tracker", "deep learning: a U-Net",
    "Colors in the storm pixel by pixel: the cloud shield and the zones where winds pass 39, 58 and 74 mph. It trains in 5 folds, so each storm is drawn by a network that never saw it. Held out, its cloud shield overlaps the true one by 69% and its far smaller wind zones by 18 to 34%.",
    "boundary_ian.png", fig() + "Ian: cloud shield (blue); 39, 58, 74 mph winds (yellow, orange, red).", ["loss2.png", "loss2b.png"],
    "_p_ is a pixel's predicted chance and _y_ its true label. Dice rewards overlap, so small zones count too.");
  step(c, 3, "Storm forecast", "gradient-boosted decision trees",
    "Predicts where the storm will be and how strong, from 6 hours to 3 days ahead. Everyday weather models carry the large-scale winds that steer a storm, so the trees start from the average of seven of them and learn to correct it using steps 1 and 2. Three days ahead the path is off by 229 km (807 km from pictures alone). Then 200 possible paths are drawn from its misses on other storms.",
    "paths_ian.png", fig() + "200 simulated paths for Ian.", "loss3.png",
    "_y_ is where the storm really went, _g_ the weather models' average, _f_ the trees' correction (10 folds by storm).");
  step(c, 4, "Outage model", "the average of four XGBoost models (300 trees each)",
    "Each of the 200 paths is turned into five numbers per county: distance to the path, which side of it, the storm's speed, the wind at closest approach and the peak wind. The model predicts the outage share on every path and the 200 answers are averaged. Each county also gets its chance of strong wind, for _v_ = 39, 58 and 74 mph:",
    null, null, ["chance.png", "loss4.png"],
    "_y_ is the true outage share, _f_ the model's output and _w_ a weight for crowded counties.");
  step(c, 5, "County U-Net", "deep learning: a U-Net",
    "Reads satellite photos of the land and labels every pixel with a land type (trees, buildings, crops, water) and a tree height. Trees matter: falling branches cut power lines. On held-out counties it labels 88% of pixels correctly and misses tree height by 2.4 m.",
    "unet_examples.png", fig() + "Photos and the U-Net's maps: trees green, buildings red, grass yellow, crops pink, water blue.", "loss5.png",
    "Cross-entropy over 11 land types plus Huber loss on tree height _h_.");
  ends.col2content = c.y;
}, { bottom: BOTTOM });

// ---------- results ----------
const PW = (W3 - 3 * PAD) / 2, XA = X3 + PAD, XB = XA + PW + PAD;
const resBottom = card(X3, TOP, W3, "Results", (c) => {
  const y1 = c.y;
  const a = card(XA, y1, PW, "StormSight scores higher than the NOAA-fed model", (p) => {
    img(p, "headline.png", { w: 5.45 });
    para(p, fig() + "Scores over 46 storms at the 12 h forecast time (in practice about 15 h before landfall). Black bars are 95% confidence intervals. NOAA-fed is the same outage model given NOAA's official forecast. Right: the gap on the same storms.");
    bullets(p, [
      "StormSight beats the NOAA-fed model on both measures: **69.3% vs 68.5%** of error removed and a **71.2% vs 67.4%** hit rate. It is the more accurate on 28 of the 46 storms.",
      "Knowing about the storm clearly helps: StormSight beats the model with no storm information by +4.3 points of error removed (95% interval +2.8 to +6.1): a 12% smaller average miss.",
      "The gap on the same storms is +0.8 points of error removed (95% interval −0.6 to +2.4) and +3.7 of hit rate (−1.2 to +8.4). Both intervals include zero, so 46 storms cannot yet prove the lead. Without the land maps the gaps are +0.5 and +3.0.",
    ], { pt: RES });
    p.y += 0.14;
  }, { sub: true, titlePt: 16.5 });
  const b = card(XB, y1, PW, "Example: Hurricane Ian, 2022", (p) => {
    img(p, "ian_maps.png");
    para(p, fig() + "Darker counties lost more power. The forecast was made 15 hours before landfall.");
    bullets(p, [
      "Ian was one of the most destructive storms in the study, so it shows what the forecasts look like on a map.",
      "StormSight finds the same hard-hit part of Florida as the NOAA-fed model.",
      "Both underestimate the outages farther north, in the Carolinas.",
      "Like every storm in the study, Ian was forecast under leave-one-storm-out cross-validation: by models trained only on the other 45 storms.",
    ], { pt: RES });
  }, { sub: true, bottom: a });
  const y2 = Math.max(a, b) + 0.25;
  const sanity = (bottom) => card(XB, y2, PW, "The score comes from the storm's path", (p) => {
    img(p, "checks.png", { w: 5.4 });
    para(p, fig() + "Accuracy when the storm path is swapped out. The swaps are made on one forecast path (69.1%); the full chain scores 69.3%.");
    bullets(p, [
      "These checks ask whether the score really comes from knowing the storm's path, or from a hidden leak of the answer.",
      "A wrong path should hurt, and it does: another storm's path, or a scrambled one, is worse than no storm information.",
      "The forecast path does almost as well as the storm's real path.",
    ], { pt: RES });
  }, { sub: true, bottom });
  const early = (bottom) => card(XA, y2, PW, "Ahead at every forecast time", (p) => {
    img(p, "leads.png", { w: 4.75 });
    para(p, fig() + "Earlier forecasts are harder for every model.");
    bullets(p, [
      "Repair crews need more than half a day of warning, so the test was repeated with forecasts made from 6 hours to 2 days before landfall.",
      "From two days out to six hours out, StormSight is at or above the NOAA-fed model at every forecast time.",
      "The small dip from 12 to 6 hours (−0.4 points) is noise: its 95% interval runs from −2.1 to +1.5.",
    ], { pt: RES });
  }, { sub: true, bottom });
  const n0 = ops.length, f0 = figN;
  const tall = Math.max(early(0), sanity(0));          // dry run to find the taller panel
  ops.length = n0; figN = f0;
  const e = early(tall), d = sanity(tall);
  c.y = Math.max(d, e) + 0.1;
});

// ---------- bottom row: overfitting and extensions ----------
const WO = 6.7, XE = X3 + WO + GAP, WE = W3 - WO - GAP;
ends.overfit = card(X3, resBottom + GAP, WO, "Overfitting and leakage checks", (c) => {
  img(c, "overfit.png", { w: 3.9 });
  para(c, fig() + "Error removed on training storms and under three ways of holding storms out.");
  bullets(c, [
    "A model is overfit when it memorizes the storms it trained on and then fails on new ones.",
    "It removes 76% of the error on storms it trained on and 69% on held-out storms (69.0% with whole seasons held out), which is why **every score on this poster is a held-out score**.",
    "**No leakage between steps:** each model's output for a storm comes from a copy that never trained on it (5 or 10 folds by storm). The 200 paths use misses from other storms only.",
  ], { pt: RES });
  ends.overfitcontent = c.y;
}, { bottom: BOTTOM, titlePt: 22 });
ends.right = card(XE, resBottom + GAP, WE, "Extension: forecast ranges and a Grand Theft Auto VI test", (c) => {
  triple(c, ["mark_coverage.png", "gta_map.jpg", "gta_league.png"], 1.45);
  para(c, fig() + "Left: how often the real outcome fell inside the range. Middle: Leonida. Right: outages forecast there for each replayed hurricane.");
  bullets(c, [
    "**Forecast ranges.** Simulating many possible storm paths gives each county a range, such as \"5% to 30% without power\", not one number. The ranges held the real outcome 75 to 82% of the time, close to the 80% promised; a standard method (quantile XGBoost) managed 67 to 74%.",
    "**Why Grand Theft Auto VI?** The game is set in Leonida, a fictional copy of Florida. It makes a playful test of a real question: can the range model forecast for a place with no outage records?",
    "**How:** Leonida was dropped where each of the 46 real hurricanes came ashore. Its six regions borrowed the trees, housing and grid data of the real Florida counties they imitate.",
    "**Result:** the forecasts behave sensibly, fading to 2 to 3% without power once a storm passes 300 km away. Over 20,000 simulated years, a once-in-a-decade storm cuts power to 38% of Leonida. None of this can be checked against real records.",
  ], { pt: 15 });
  ends.rightcontent = c.y;
}, { bottom: BOTTOM, titlePt: 19 });

ops.forEach((f) => f());
console.log(`results card ends ${resBottom.toFixed(2)}; ` + Object.entries(ends).map(([k, v]) => `${k} ${v.toFixed(2)}`).join(", ") + ` (limit ${BOTTOM})`);
pres.writeFile({ fileName: path.join(__dirname, "..", "StormSight_poster.pptx") }).then((f) => {
  require("child_process").spawnSync("zip", ["-dq", f, "*/"]);   // folder entries can stop the file opening from cloud drives
  console.log("wrote", f);
});
